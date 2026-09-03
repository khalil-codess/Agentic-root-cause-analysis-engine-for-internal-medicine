"""DDXPlus adapter -- real structured patient cases for the dyspnea presentation.

Scope, and why it is narrow
---------------------------
DDXPlus holds ~1M synthetic-but-clinically-derived cases over 49 pathologies. An
audit of the release files (2026-08-20) found:

- **No laboratory values at all.** All 223 evidences are symptom/antecedent
  questions ("Do you have a fever?"), typed B/M/C. Nothing numeric-clinical.
- **Dyspnea: well covered.** Five of the six ontology causes map onto DDXPlus
  pathologies (see PATHOLOGY_TO_CAUSE). Only "Metabolic (acidosis, etc.)" has no
  counterpart.
- **Anaemia: present but undifferentiated.** `Anemia` is a single flat label,
  while the ontology distinguishes six root causes (iron deficiency, B12/folate,
  haemolysis...). Without MCV or ferritin nothing could separate them, so DDXPlus
  cannot supply anaemia *root-cause* labels.
- **Hyponatremia: absent.** There is no electrolyte or endocrine condition among
  the 49. Hyponatremia is *defined* by a lab value, so a lab-free dataset cannot
  represent it.

Hence this adapter deliberately emits **dyspnea cases only**. Anaemia and
hyponatremia cases come from the synthetic vignette factory and clinician
curation instead. Emitting silently-degraded cases for the other two
presentations would poison the calibration set.

Consequence for the engine: these cases carry `labs=[]`. That is not a defect to
paper over -- it is a genuine robustness setting (symptom-only reasoning), and the
abstain gate should be expected to defer more often on them.
"""

from __future__ import annotations

import ast
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from rca.schemas import PatientCase

# DDXPlus pathology -> cause label in config/presentations.yaml (dyspnea).
# Every value here must exist in the ontology; `validate_mapping` enforces it.
PATHOLOGY_TO_CAUSE: dict[str, str] = {
    "Acute pulmonary edema": "Heart failure",
    "Pulmonary embolism": "Pulmonary embolism",
    "Acute COPD exacerbation / infection": "COPD / asthma exacerbation",
    "Bronchospasm / acute asthma exacerbation": "COPD / asthma exacerbation",
    "Pneumonia": "Pneumonia / infection",
    "Anemia": "Anaemia (haematological cause)",
}

PRESENTATION = "dyspnea"
# "Metabolic (acidosis, etc.)" is intentionally unmapped -- DDXPlus has no
# counterpart, so no case may claim it.
UNCOVERED_CAUSES = {"Metabolic (acidosis, etc.)"}


@dataclass
class DDXPlusFiles:
    """Locations of the three release files."""

    evidences: Path
    conditions: Path
    patients: Path

    @classmethod
    def under(cls, directory: Path, split: str = "validate") -> DDXPlusFiles:
        return cls(
            evidences=directory / "release_evidences.json",
            conditions=directory / "release_conditions.json",
            patients=directory / f"{split}.csv",
        )

    def missing(self) -> list[Path]:
        return [p for p in (self.evidences, self.conditions, self.patients) if not p.exists()]


# --------------------------------------------------------------------------- #
# Evidence decoding                                                            #
# --------------------------------------------------------------------------- #
def load_evidences(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def decode_evidence(token: str, evidences: dict) -> tuple[str, str | None, bool] | None:
    """Decode one DDXPlus evidence token into (question, value, is_antecedent).

    Three encodings appear in the data:
      ``E_91``            binary  -> the question is answered yes (value None)
      ``E_55_@_V_89``     multi   -> value looked up in `value_meaning`
      ``E_56_@_4``        categorical/numeric -> value used verbatim

    Returns None for unknown codes rather than guessing.
    """
    code, _, raw_value = token.partition("_@_")
    meta = evidences.get(code)
    if meta is None:
        return None

    question = (meta.get("question_en") or code).strip().rstrip("?:").strip()
    is_antecedent = bool(meta.get("is_antecedent"))

    if not raw_value:
        return question, None, is_antecedent

    meaning = (meta.get("value_meaning") or {}).get(raw_value, {})
    value = str(meaning.get("en", raw_value)).strip()
    # "NA" / "nowhere" style fillers carry no clinical signal.
    if value.upper() in {"NA", "N", "NOWHERE", ""}:
        return None
    return question, value, is_antecedent


def decode_evidences(tokens: list[str], evidences: dict) -> tuple[list[str], list[str]]:
    """Split decoded evidences into (present illness, antecedents).

    Multi-valued questions are collapsed into one line -- DDXPlus emits one token
    per selected value, so a naive decode repeats the question stem for every
    answer ("Do you feel pain somewhere: ankle(R)." five times over). Grouping
    keeps the clinical content identical while cutting the prompt size, which
    directly reduces the per-case cost of every downstream LLM call.
    """
    # question -> values, preserving first-appearance order.
    hpi_groups: dict[str, list[str]] = {}
    antecedent_groups: dict[str, list[str]] = {}

    for token in tokens:
        decoded = decode_evidence(token, evidences)
        if decoded is None:
            continue
        question, value, is_antecedent = decoded
        groups = antecedent_groups if is_antecedent else hpi_groups
        values = groups.setdefault(question, [])
        if value is not None and value not in values:
            values.append(value)

    def render(groups: dict[str, list[str]]) -> list[str]:
        return [
            f"{question}: {', '.join(values)}" if values else question
            for question, values in groups.items()
        ]

    return render(hpi_groups), render(antecedent_groups)


# --------------------------------------------------------------------------- #
# Case construction                                                            #
# --------------------------------------------------------------------------- #
def _parse_literal(raw: str, default):
    """DDXPlus stores lists as Python literals inside CSV cells."""
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return default


def map_differential(raw: str) -> list[str]:
    """Map DDXPlus's ranked differential onto ontology cause labels.

    The reference differential is `[[pathology, probability], ...]`, best first.
    Pathologies outside the dyspnea ontology are dropped -- they are real
    alternatives, but the engine can only be scored on causes it is allowed to
    propose. Duplicates collapse (two DDXPlus pathologies map to COPD/asthma).
    """
    ranked = _parse_literal(raw, [])
    out: list[str] = []
    for entry in ranked:
        if not isinstance(entry, (list, tuple)) or not entry:
            continue
        cause = PATHOLOGY_TO_CAUSE.get(entry[0])
        if cause and cause not in out:
            out.append(cause)
    return out


def row_to_case(row: dict, evidences: dict, index: int, split: str) -> PatientCase | None:
    """Convert one DDXPlus row into a PatientCase, or None if out of scope."""
    cause = PATHOLOGY_TO_CAUSE.get(row["PATHOLOGY"])
    if cause is None:
        return None

    tokens = _parse_literal(row["EVIDENCES"], [])
    hpi_items, antecedents = decode_evidences(tokens, evidences)

    sex = {"M": "male", "F": "female"}.get(row.get("SEX", ""), row.get("SEX", ""))
    hpi = ". ".join(hpi_items) + "." if hpi_items else ""

    return PatientCase(
        case_id=f"ddxplus_{split}_{index}",
        presentation=PRESENTATION,
        demographics={"age": int(row["AGE"]), "sex": sex},
        hpi=hpi,
        pmh=antecedents,
        labs=[],  # DDXPlus carries no laboratory values -- see module docstring.
        gold_root_cause=cause,
        gold_differential=map_differential(row.get("DIFFERENTIAL_DIAGNOSIS", "")),
        provenance=f"ddxplus:{split}",
    )


def iter_cases(files: DDXPlusFiles, split: str, limit: int | None = None):
    """Stream in-scope cases from the patients CSV (the file is ~90MB)."""
    evidences = load_evidences(files.evidences)
    csv.field_size_limit(min(sys.maxsize, 10**7))

    emitted = 0
    with open(files.patients, encoding="utf-8", newline="") as f:
        for index, row in enumerate(csv.DictReader(f)):
            case = row_to_case(row, evidences, index, split)
            if case is None:
                continue
            yield case
            emitted += 1
            if limit is not None and emitted >= limit:
                return


# --------------------------------------------------------------------------- #
# Integrity                                                                    #
# --------------------------------------------------------------------------- #
def validate_mapping() -> list[str]:
    """Check PATHOLOGY_TO_CAUSE against the live ontology.

    A typo in a cause label would silently produce cases whose gold answer the
    engine can never propose, quietly destroying the evaluation. Fail loudly.
    """
    from rca.ontology.build import load_ontology
    from rca.ontology.graph import causes_for

    known = set(causes_for(load_ontology(), PRESENTATION))
    problems = [
        f"cause '{cause}' (from pathology '{path}') is not in the {PRESENTATION} ontology"
        for path, cause in PATHOLOGY_TO_CAUSE.items()
        if cause not in known
    ]
    unmapped = known - set(PATHOLOGY_TO_CAUSE.values()) - UNCOVERED_CAUSES
    problems += [f"ontology cause '{c}' has no DDXPlus pathology and is not declared uncovered" for c in unmapped]
    return problems
