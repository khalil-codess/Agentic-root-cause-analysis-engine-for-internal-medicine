"""Extract ontology finding ids from a structured PatientCase.

This is the missing link between the case schema and the causal ontology. Without
it the curated edge strengths in presentations.yaml are dead weight: nothing maps
a patient's labs onto the findings those edges are keyed by.

Two problems it solves
----------------------
1. **Vocabulary drift.** The ontology and the case schema were authored
   separately: `plasma_osmolality` vs `serum_osmolality`, `cortisol` vs
   `morning_cortisol`. Measured overlap before this module: **zero**. `ALIASES`
   reconciles them explicitly rather than by fuzzy matching, which would silently
   mismap.

2. **Context-free flags.** `LabValue.flag` compares a value to its own reference
   range, but clinical significance is contextual. Urine osmolality 420 mOsm/kg
   sits inside the physiological range 50-1200, so it flags `normal` — yet in a
   hyponatraemic patient it is *inappropriately concentrated*, which is the SIADH
   criterion. `CONTEXTUAL_RULES` encodes the clinically meaningful cut-offs, which
   is what the ontology's `urine_osmolality_high` actually means.

CLINICAL REVIEW REQUIRED
------------------------
Every threshold in `CONTEXTUAL_RULES` is a clinical assertion. The hyponatraemia
cut-offs are the Schwartz-Bartter criteria as stated in the KB (StatPearls,
SIADH, "Evaluation"); the others are conventional. **All of them need the
clinician's sign-off before any headline metric is computed** — they change which
causes the ontology supports, so an unreviewed threshold is an unreviewed
diagnosis. Treat this table as a draft for review, not as settled truth.
"""

from __future__ import annotations

from dataclasses import dataclass

from rca.schemas import PatientCase

# Case lab name -> ontology measurement name.
ALIASES: dict[str, str] = {
    "serum_osmolality": "plasma_osmolality",
    "morning_cortisol": "cortisol",
    "serum_sodium": "sodium",
    "hemoglobin": "haemoglobin",
    "haemoglobin": "haemoglobin",
}


@dataclass(frozen=True)
class Rule:
    """A clinically meaningful cut-off that the lab's own reference range misses."""

    finding: str  # ontology finding id this produces
    lab: str  # case lab name
    op: str  # "<" or ">"
    threshold: float
    source: str  # where the cut-off comes from, for the clinician's review

    def holds(self, value: float) -> bool:
        return value < self.threshold if self.op == "<" else value > self.threshold


# Thresholds that differ from a plain reference-range comparison, per presentation.
CONTEXTUAL_RULES: dict[str, list[Rule]] = {
    "hyponatremia": [
        # Schwartz-Bartter criteria (StatPearls, SIADH, "Evaluation").
        Rule("plasma_osmolality_low", "serum_osmolality", "<", 275, "Schwartz-Bartter"),
        Rule("urine_osmolality_high", "urine_osmolality", ">", 100, "Schwartz-Bartter"),
        Rule("urine_sodium_high", "urine_sodium", ">", 40, "Schwartz-Bartter"),
        Rule("urine_sodium_low", "urine_sodium", "<", 20, "conventional (volume depletion)"),
        Rule("urine_osmolality_low", "urine_osmolality", "<", 100, "Schwartz-Bartter (inverse)"),
    ],
    "anaemia": [
        Rule("mcv_low", "mcv", "<", 80, "conventional (microcytosis)"),
        Rule("mcv_high", "mcv", ">", 100, "conventional (macrocytosis)"),
        Rule("ferritin_very_low", "ferritin", "<", 15, "conventional (iron deficiency)"),
        Rule("ferritin_low", "ferritin", "<", 30, "conventional"),
    ],
    "dyspnea": [
        Rule("bnp_high", "bnp", ">", 100, "conventional (heart failure rule-in)"),
        Rule("bnp_normal", "bnp", "<", 100, "conventional (heart failure rule-out)"),
        Rule("d_dimer_high", "d_dimer", ">", 500, "conventional (PE rule-out cut-off)"),
        Rule("d_dimer_normal", "d_dimer", "<", 500, "conventional"),
    ],
}


def _canonical(lab_name: str) -> str:
    return ALIASES.get(lab_name, lab_name)


def findings_from_labs(case: PatientCase) -> set[str]:
    """Ontology finding ids implied by the case's laboratory values.

    Contextual rules take precedence: when a rule fires for a measurement, the
    reference-range flag for that same measurement is not emitted, so a value
    cannot claim to be both `normal` and `high` at once.
    """
    rules = CONTEXTUAL_RULES.get(case.presentation, [])
    found: set[str] = set()
    ruled: set[str] = set()

    for rule in rules:
        lab = case.lab(rule.lab)
        if lab is None:
            continue
        ruled.add(rule.lab)
        if rule.holds(lab.value):
            found.add(rule.finding)

    for lab in case.labs:
        if lab.name in ruled:
            continue  # a contextual rule already decided this measurement
        if lab.flag in ("low", "high"):
            found.add(f"{_canonical(lab.name)}_{lab.flag}")

    return found


def matched_findings(case: PatientCase, cause: str) -> list[tuple[str, str, float]]:
    """Ontology edges whose finding is actually present in this case.

    Returns (finding, polarity, strength) triples — the evidence the *ontology*
    contributes, independent of anything the model said.
    """
    from rca.ontology.build import load_ontology
    from rca.ontology.graph import edges_for_cause

    present = findings_from_labs(case)
    return [
        (finding, polarity, strength)
        for finding, polarity, strength in edges_for_cause(
            load_ontology(), case.presentation, cause
        )
        if finding in present
    ]
