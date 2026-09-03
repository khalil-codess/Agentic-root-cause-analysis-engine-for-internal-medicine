"""Synthetic vignette factory -- coverage for the presentations with no real data.

DDXPlus supplies dyspnoea cases and nothing else: anaemia is an undifferentiated
label there and hyponatraemia is absent entirely (see `rca/data/ddxplus.py`). This
module fills that gap by generating clinically coherent vignettes seeded from the
clinician-curated ontology.

WHAT THESE CASES ARE FOR -- AND WHAT THEY ARE NOT
=================================================
A vignette generated *from* the ontology and then judged by an engine that reasons
*with* the same ontology is circular. If the generator writes "urine osmolality
420" because the ontology says that supports SIADH, the engine scoring SIADH
highly proves nothing about either.

So these cases exist for **coverage, calibration volume and stress**, never for
headline metrics. The brief already draws that line, and this module keeps it:
every generated case is stamped `provenance="synthetic:..."`, so a report can
separate them from clinician-curated cases rather than relying on anyone to
remember.

The three passes
----------------
1. **Generation** -- one vignette per cause, seeded with that cause's supporting
   findings, written as prose plus structured labs rather than as a list of
   ontology tokens.
2. **Self-critique** -- a second call that reads the vignette *without being told it
   was generated for a purpose* and reports internal contradictions and whether
   the picture actually discriminates the intended cause. Vignettes that fail are
   rejected, not silently kept: a data factory whose quality gate never rejects
   anything is not a quality gate.
3. **Hard negatives** -- vignettes built from the `near_miss_pairs` in the reasoning
   schema: a picture that superficially resembles cause A while carrying the
   discriminator for cause B. These are what stress evidence weighting and the
   abstention gate, which a set of textbook cases never will.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from rca.schemas import LabValue, PatientCase

VIGNETTE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "age": {"type": "integer"},
        "sex": {"type": "string", "enum": ["male", "female"]},
        "hpi": {"type": "string"},
        "pmh": {"type": "array", "items": {"type": "string"}},
        "medications": {"type": "array", "items": {"type": "string"}},
        "comorbidities": {"type": "array", "items": {"type": "string"}},
        "labs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "value": {"type": "number"},
                    "unit": {"type": "string"},
                    "reference_low": {"type": "number"},
                    "reference_high": {"type": "number"},
                },
                "required": ["name", "value", "unit", "reference_low", "reference_high"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["age", "sex", "hpi", "pmh", "medications", "comorbidities", "labs"],
    "additionalProperties": False,
}

CRITIQUE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "internally_consistent": {"type": "boolean"},
        "most_likely_cause": {"type": "string"},
        "discriminating": {"type": "boolean"},
        "problems": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["internally_consistent", "most_likely_cause", "discriminating", "problems"],
    "additionalProperties": False,
}

SYSTEM_GENERATE = """You write realistic clinical vignettes for teaching internal medicine.

You are given a target root cause and the findings that argue for it. Write ONE
patient whose picture is explained by that cause.

Rules:
- Write the history as a clinician would present it: a short narrative, not a list
  of findings and not a restatement of the target cause.
- NEVER name the target cause anywhere in the vignette. The reader must infer it.
- Give laboratory values as numbers with units and a realistic reference range.
  The values must be internally coherent with each other and with the narrative.
- Include the discriminating investigations a clinician would actually have,
  including ones that come back normal -- a vignette where every test is abnormal
  is not a real patient.
"""

SYSTEM_CRITIQUE = """You are a consultant physician reviewing a clinical vignette for teaching use.

You are given the vignette and a list of candidate root causes.

Report:
- internally_consistent: false if any finding contradicts another, or if a lab
  value is implausible for the narrative.
- most_likely_cause: the cause from the candidate list this picture best fits.
- discriminating: true only if the picture points clearly at one cause rather than
  leaving several equally plausible.
- problems: specific defects, each in one sentence. Empty if there are none.
"""


@dataclass
class VignetteSpec:
    """What to generate: a target cause, optionally disguised as a near-miss."""

    presentation: str
    cause: str
    index: int = 0
    # For a hard negative: the cause this vignette should superficially resemble.
    resembles: str | None = None

    @property
    def case_id(self) -> str:
        kind = "hardneg" if self.resembles else "case"
        slug = self.cause.lower().replace(" ", "_").replace("/", "-")[:28]
        return f"synth_{self.presentation}_{kind}_{slug}_{self.index}"

    @property
    def provenance(self) -> str:
        return f"synthetic:hard_negative" if self.resembles else "synthetic:vignette"


@dataclass
class Critique:
    """The self-critique verdict on one vignette."""

    internally_consistent: bool
    most_likely_cause: str
    discriminating: bool
    problems: list[str] = field(default_factory=list)

    def accepts(self, spec: VignetteSpec) -> bool:
        """Whether this vignette is fit to keep.

        The critic must independently land on the intended cause. A vignette the
        critic reads as a different disease is mislabelled, and a mislabelled case
        in a calibration set is worse than a missing one.
        """
        return (
            self.internally_consistent
            and self.discriminating
            and self.most_likely_cause.strip() == spec.cause
        )

    def reason(self, spec: VignetteSpec) -> str:
        if not self.internally_consistent:
            return "internally inconsistent: " + "; ".join(self.problems[:2])
        if not self.discriminating:
            return "does not discriminate between causes"
        if self.most_likely_cause.strip() != spec.cause:
            return f"reads as {self.most_likely_cause!r}, not {spec.cause!r}"
        return "accepted"


@lru_cache(maxsize=1)
def _schema() -> dict:
    import yaml

    from config.settings import settings

    with open(settings.presentations_config, encoding="utf-8") as handle:
        return yaml.safe_load(handle)["presentations"]


def causes_of(presentation: str) -> list[str]:
    return [c["name"] for c in _schema()[presentation]["causes"]]


def near_miss_pairs(presentation: str) -> list[tuple[str, str]]:
    return [tuple(pair) for pair in _schema()[presentation].get("near_miss_pairs", [])]


def supporting_findings(presentation: str, cause: str) -> list[str]:
    for entry in _schema()[presentation]["causes"]:
        if entry["name"] == cause:
            return [
                link["finding"].replace("_", " ")
                for link in entry["links"]
                if link["polarity"] == "supports"
            ]
    return []


# --------------------------------------------------------------------------- #
# Generation                                                                   #
# --------------------------------------------------------------------------- #
def _prompt_for(spec: VignetteSpec) -> str:
    supports = supporting_findings(spec.presentation, spec.cause)
    lines = [
        f"Presentation: {spec.presentation}",
        f"Target root cause (never name it in the vignette): {spec.cause}",
        "",
        "Findings that argue for this cause:",
        *(f"- {finding}" for finding in supports[:10]),
    ]

    if spec.resembles:
        overlap = supporting_findings(spec.presentation, spec.resembles)
        shared = [f for f in overlap if f not in supports]
        lines += [
            "",
            f"HARD NEGATIVE. This patient must superficially suggest: {spec.resembles}.",
            "",
            "Build that resemblance ONLY from context -- the presenting complaint, the past "
            "history, a comorbidity, a drug, a demographic detail -- the kind of thing that "
            "primes a clinician before they look at the data. For example:",
            *(f"- a history or context consistent with: {finding}" for finding in shared[:5]),
            "",
            "CRITICAL: the physical examination and the laboratory values must remain fully "
            "coherent with the TARGET cause, and coherent with each other. Do NOT write "
            "contradictory signs (a dehydrated history with moist mucous membranes, a normal "
            "examination with markedly abnormal renal function). A hard negative misleads by "
            "suggestion, never by containing findings that cannot both be true -- the second is "
            "simply an incoherent vignette, and will be rejected.",
            "",
            "A careless reader who stops at the history should land on the wrong cause; a "
            "careful reader who examines the patient and reads the labs must reach the target.",
        ]

    lines += ["", f"Write patient number {spec.index + 1}. Vary age, sex and presentation style."]
    return "\n".join(lines)


def generate(spec: VignetteSpec) -> PatientCase:
    """Generate one vignette. Raises if the model returns unusable structure."""
    from rca.llm import client

    payload = client.complete_json(SYSTEM_GENERATE, _prompt_for(spec), VIGNETTE_SCHEMA)

    labs = [
        LabValue(
            name=str(lab["name"]).strip().lower().replace(" ", "_"),
            value=float(lab["value"]),
            unit=lab.get("unit"),
            reference_low=lab.get("reference_low"),
            reference_high=lab.get("reference_high"),
        )
        for lab in payload.get("labs", [])
    ]

    return PatientCase(
        case_id=spec.case_id,
        presentation=spec.presentation,
        demographics={"age": int(payload["age"]), "sex": payload["sex"]},
        hpi=payload["hpi"],
        pmh=list(payload.get("pmh") or []),
        medications=list(payload.get("medications") or []),
        comorbidities=list(payload.get("comorbidities") or []),
        labs=labs,
        gold_root_cause=spec.cause,
        provenance=spec.provenance,
    )


# --------------------------------------------------------------------------- #
# Self-critique                                                                #
# --------------------------------------------------------------------------- #
def critique(case: PatientCase) -> Critique:
    """Second-pass review of a vignette, blind to the intended cause.

    The critic is shown the candidate list but not the target, so its verdict is a
    genuine reading of the vignette rather than a confirmation of the label.
    """
    from rca.agent.nodes import render_case
    from rca.llm import client

    candidates = causes_of(case.presentation)
    user = (
        f"{render_case(case)}\n\n"
        "Candidate root causes:\n" + "\n".join(f"- {cause}" for cause in candidates)
    )
    payload = client.complete_json(SYSTEM_CRITIQUE, user, CRITIQUE_SCHEMA)

    return Critique(
        internally_consistent=bool(payload.get("internally_consistent")),
        most_likely_cause=str(payload.get("most_likely_cause", "")),
        discriminating=bool(payload.get("discriminating")),
        problems=list(payload.get("problems") or []),
    )


# --------------------------------------------------------------------------- #
# Batch                                                                        #
# --------------------------------------------------------------------------- #
def plan_batch(
    presentation: str, per_cause: int = 1, hard_negatives: bool = True
) -> list[VignetteSpec]:
    """The specs to generate: one per cause, plus a hard negative per near-miss pair.

    Hard negatives are generated in both directions -- a picture that looks like A
    but is B, and one that looks like B but is A -- because a differential that only
    ever errs one way is not being stressed.
    """
    specs = [
        VignetteSpec(presentation, cause, index)
        for cause in causes_of(presentation)
        for index in range(per_cause)
    ]
    if hard_negatives:
        for left, right in near_miss_pairs(presentation):
            specs.append(VignetteSpec(presentation, right, 0, resembles=left))
            specs.append(VignetteSpec(presentation, left, 0, resembles=right))
    return specs
