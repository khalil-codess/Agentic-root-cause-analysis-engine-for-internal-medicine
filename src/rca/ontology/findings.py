"""Extract ontology finding ids from a structured PatientCase.

This is the missing link between the case schema and the causal ontology. Without
it the curated edge strengths in presentations.yaml are dead weight: nothing maps
a patient's labs onto the findings those edges are keyed by.

Three problems it solves
------------------------
0. **Fields the ontology keys on but nothing read.** `findings_for` is the entry
   point; `findings_from_labs` answers only about labs. The ontology also defines
   `diuretic_use`, whose curated edge was dead because `PatientCase.medications`
   was never mapped onto it. Note that `pmh`, `comorbidities` and `hpi` are still
   unmapped, so history and examination findings (`cardiac_history`, `oedema`,
   `smoking_history`, ...) remain unreachable — a known gap, not a solved one.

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

import re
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


# Medication classes the curated ontology actually keys on.
#
# `finding:diuretic_use` carries a clinician-assigned edge (supports
# Hypovolaemic hyponatraemia, strength 0.6) and was unreachable: `PatientCase`
# has carried `medications` all along, but nothing mapped it onto a finding, so
# a patient on hydrochlorothiazide -- the textbook drug cause of hyponatraemia --
# produced no diuretic finding and the edge never fired. Same defect as the one
# already fixed for labs: the clinician's weights sitting unused because the data
# never reached them.
#
# Only diuretics are listed because `diuretic_use` is the only medication finding
# the ontology defines. Adding drug classes here without a matching curated edge
# would emit findings that match nothing.
#
# LIMITATION, stated rather than half-solved: this is substring matching over
# free text and it does not read negation or tense. "stopped furosemide last
# month" matches. Medication lists in this corpus are drug names, not prose, so
# the trade is acceptable -- but a false positive here adds support for
# hypovolaemic hyponatraemia, so it is a clinical assertion like any threshold in
# CONTEXTUAL_RULES and belongs in the same clinician review.
MEDICATION_FINDINGS: dict[str, tuple[str, ...]] = {
    "diuretic_use": (
        "diuretic",
        # thiazide and thiazide-like
        "hydrochlorothiazide", "chlortalidone", "chlorthalidone", "indapamide",
        "bendroflumethiazide", "metolazone",
        # loop
        "furosemide", "frusemide", "bumetanide", "torasemide", "torsemide",
        # potassium-sparing / aldosterone antagonist
        "spironolactone", "eplerenone", "amiloride", "triamterene",
        # carbonic anhydrase inhibitor
        "acetazolamide",
    ),
}


# Findings that live in the history rather than in a measurement.
#
# Measured before this mapping existed: of the 35 findings the ontology links to
# a dyspnoea cause, exactly **four** were reachable -- bnp_high/normal and
# d_dimer_high/normal -- and all four are laboratory values. On a corpus without
# laboratory values the causal ontology therefore contributed nothing at all, and
# the engine met its baselines with its own differentiator switched off.
#
# The terms below are chosen for precision over coverage. A false finding injects
# a clinician-weighted edge that was never earned, which is worse than a missing
# one: a phrase is listed only when the phrase itself asserts the finding. "Do
# you have a cough" does not appear under `productive_cough`; "abundant sputum"
# does.
#
# Negation is handled, because it had to be: a first version of this mapping
# matched plain substrings, and on the reference hyponatraemia case the sentence
# "she is clinically euvolaemic: no oedema, normal skin turgor" produced the
# finding `oedema` -- which the ontology links to SIADH as *contradicting* at
# strength 0.6. The mapping would have argued against the correct cause using a
# phrase that says the opposite. See `_asserted`.
#
# Every term here is a clinical assertion and belongs in the same review as the
# CONTEXTUAL_RULES thresholds and the MEDICATION_FINDINGS classes.
HISTORY_FINDINGS: dict[str, tuple[str, ...]] = {
    # --- dyspnée -------------------------------------------------------------
    "cardiac_history": (
        "heart failure", "heart attack", "angina", "myocardial infarction",
        "fluid in your lungs", "cardiac history",
    ),
    "heart_failure_history": ("heart failure", "fluid in your lungs"),
    "orthopnoea": (
        "worse when lying down", "alleviated while sitting up", "orthopn",
        "wake you up at night", "sitting upright",
    ),
    "peripheral_oedema": (
        "swelling in one or more areas", "ankle swelling", "leg swelling",
        "peripheral oedema", "peripheral edema",
    ),
    "oedema": ("oedema", "edema", "swelling in one or more areas"),
    "productive_cough": (
        "abundant sputum", "colored or more abundant", "productive cough",
        "purulent sputum",
    ),
    "fever": ("have a fever", "chills or shivers", "febrile", "temperature of 38"),
    "smoking_history": ("smoke cigarettes", "smoker", "tobacco", "pack-year"),
    "wheeze": ("wheezing", "wheeze"),
    "risk_factor_vte": (
        "surgery within the last month", "traveled out of the country",
        "active cancer", "long flight", "long-haul", "immobilis", "immobiliz",
        "deep vein", "bed rest",
    ),
    "chronic_exertional_dyspnoea": (
        "increased with physical exertion", "worse on exertion",
        "exertional dyspnoea", "breathlessness climbing",
    ),
    "pallor_fatigue": ("pale conjunctivae", "pallor", "new fatigue", "generalized and vague discomfort"),
    # --- hyponatrémie --------------------------------------------------------
    "cirrhosis_history": ("cirrhosis", "liver failure", "chronic liver disease"),
    "nephrotic_history": ("nephrotic", "chronic kidney failure", "undergo dialysis"),
    "gi_losses_history": ("vomiting", "diarrhoea", "diarrhea", "gastroenteritis"),
    # --- anémie --------------------------------------------------------------
    "chronic_bleeding_history": (
        "dark stools", "melaena", "melena", "blood in the stool", "heavy periods",
        "menorrhagia", "coughing up blood",
    ),
    "known_inflammatory_disease": (
        "rheumatoid", "inflammatory bowel", "lupus", "chronic inflammatory",
        "active cancer",
    ),
    "nutritional_malabsorption": ("poor diet", "malabsorption", "coeliac", "celiac", "underweight"),
    "neuro_signs_b12": ("numbness", "paraesthesia", "paresthesia", "gait unsteadiness"),
}


def _canonical(lab_name: str) -> str:
    return ALIASES.get(lab_name, lab_name)


# A clause-bounded negation check, in the spirit of NegEx: a cue negates only
# what follows it within the same clause. The boundary set matters in both
# directions -- without it, the "no" in "no oedema, normal skin turgor" would
# also negate the turgor; with a boundary that is too aggressive, "no vomiting,
# no diarrhoea" would only negate the first.
_NEGATION_CUE = re.compile(
    r"\b(?:no|not|never|nor|without|denies|denied|neither)\b"
    r"|\bnegative for\b|\babsence of\b|\bfree of\b|\bruled out\b"
)
_CLAUSE_BOUNDARY = re.compile(r"[.;:,]|\bbut\b|\bhowever\b|\bexcept\b")


def _asserted(text: str, term: str) -> bool:
    """True when `term` occurs in `text` at least once without being negated.

    Any single affirmative mention is enough: a history that says "no cough on
    admission" and later "now has a productive cough" asserts the finding.
    """
    for match in re.finditer(re.escape(term), text):
        preceding = text[: match.start()]
        boundaries = [m.end() for m in _CLAUSE_BOUNDARY.finditer(preceding)]
        clause = preceding[boundaries[-1] :] if boundaries else preceding
        if not _NEGATION_CUE.search(clause):
            return True
    return False


def findings_from_history(case: PatientCase) -> set[str]:
    """Ontology finding ids implied by the history, comorbidities and narrative.

    Reads `pmh`, `comorbidities` and `hpi` together: the three carry the same
    kind of assertion and which field a given fact lands in varies by source.
    """
    # Joined on ". " rather than " ": the separator is also a clause boundary, so
    # a negation ending one history item cannot reach into the next.
    text = ". ".join([*case.pmh, *case.comorbidities, case.hpi or ""]).lower()
    return {
        finding
        for finding, terms in HISTORY_FINDINGS.items()
        if any(_asserted(text, term) for term in terms)
    }


def findings_from_medications(case: PatientCase) -> set[str]:
    """Ontology finding ids implied by the case's medication list."""
    text = " ".join(case.medications).lower()
    return {
        finding
        for finding, terms in MEDICATION_FINDINGS.items()
        if any(term in text for term in terms)
    }


def findings_for(case: PatientCase) -> set[str]:
    """Every ontology finding this case implies, across all its structured fields.

    This is what the ontology should be asked about. `findings_from_labs` answers
    only part of the question, and asking only part is what left the medication
    edges dead -- and then, on a corpus with no laboratory values at all, left
    the entire ontology inert.
    """
    found = (
        findings_from_labs(case)
        | findings_from_medications(case)
        | findings_from_history(case)
    )

    # `urine_sodium_high_no_diuretic` exists as a separate node precisely because
    # the plain finding does not mean the same thing on a diuretic: thiazides
    # raise urine sodium, so a high value stops being evidence of anything else.
    # It is derivable only now that diuretic status is known -- before this, the
    # node was unreachable and the "no_diuretic" half of its name was unchecked.
    if "urine_sodium_high" in found and "diuretic_use" not in found:
        found.add("urine_sodium_high_no_diuretic")

    return found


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

    present = findings_for(case)
    return [
        (finding, polarity, strength)
        for finding, polarity, strength in edges_for_cause(
            load_ontology(), case.presentation, cause
        )
        if finding in present
    ]
