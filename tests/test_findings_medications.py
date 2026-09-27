"""Medications must reach the ontology, not just the prompt.

`PatientCase.medications` was populated and shown to the model as free text, but
nothing mapped it onto a finding — so `finding:diuretic_use`, which the clinician
weighted at 0.6 towards hypovolaemic hyponatraemia, could never fire. A patient on
hydrochlorothiazide, the textbook drug cause of hyponatraemia, contributed nothing
through the ontology path.

This is the same defect already recorded for labs ("ontologie déconnectée des
données"): curated edge strengths sitting unused because the data never reached
them. These tests pin the medication half shut.
"""

from __future__ import annotations

import pytest

from rca.ontology.findings import (
    findings_for,
    findings_from_labs,
    findings_from_medications,
    matched_findings,
)
from rca.schemas import LabValue, PatientCase

HYPOVOLAEMIC = "Hypovolaemic hyponatraemia"


def _case(medications: list[str], *, urine_sodium: float = 55.0) -> PatientCase:
    return PatientCase(
        case_id="probe",
        presentation="hyponatremia",
        hpi="Elderly woman, three weeks of confusion.",
        medications=medications,
        labs=[
            LabValue(name="sodium", value=118, unit="mmol/L",
                     reference_low=135, reference_high=145),
            LabValue(name="urine_sodium", value=urine_sodium, unit="mmol/L",
                     reference_low=20, reference_high=40),
        ],
    )


# --------------------------------------------------------------------------- #
# The dead edge                                                                #
# --------------------------------------------------------------------------- #
def test_a_thiazide_fires_the_curated_diuretic_edge():
    """The regression this module exists for. Before: the edge was unreachable."""
    matched = matched_findings(_case(["hydrochlorothiazide 25 mg daily"]), HYPOVOLAEMIC)

    assert ("diuretic_use", "supports", pytest.approx(0.6)) in matched


def test_no_medications_means_no_diuretic_finding():
    assert "diuretic_use" not in findings_for(_case([]))
    assert matched_findings(_case([]), HYPOVOLAEMIC) == []


@pytest.mark.parametrize(
    "medication",
    ["furosemide 40 mg", "Spironolactone", "indapamide SR", "on a thiazide diuretic"],
)
def test_each_diuretic_class_is_recognised(medication):
    """Loop, potassium-sparing, thiazide-like, and the bare class word — case
    reports name the drug or the class interchangeably."""
    assert findings_from_medications(_case([medication])) == {"diuretic_use"}


def test_an_unrelated_medication_produces_no_finding():
    """Emitting `diuretic_use` for a drug that is not one would add 0.6 of
    support for hypovolaemic hyponatraemia out of nowhere."""
    assert findings_from_medications(_case(["amoxicillin 500 mg", "atorvastatin"])) == set()


# --------------------------------------------------------------------------- #
# The finding whose name asserts a medication fact                             #
# --------------------------------------------------------------------------- #
def test_high_urine_sodium_counts_as_no_diuretic_only_when_off_diuretics():
    """`urine_sodium_high_no_diuretic` is a separate ontology node because
    thiazides raise urine sodium: on a diuretic the value stops being evidence
    about anything else. Until medications were read, the "no_diuretic" half of
    its name was simply unchecked."""
    off = findings_for(_case([]))
    on = findings_for(_case(["hydrochlorothiazide 25 mg"]))

    assert "urine_sodium_high_no_diuretic" in off
    assert "urine_sodium_high_no_diuretic" not in on
    # The plain finding is unaffected either way — only the qualified one moves.
    assert "urine_sodium_high" in off and "urine_sodium_high" in on


def test_the_qualified_finding_needs_the_high_value_too():
    """It is a conjunction: absence of a diuretic alone says nothing."""
    assert "urine_sodium_high_no_diuretic" not in findings_for(_case([], urine_sodium=10))


# --------------------------------------------------------------------------- #
# The split stays honest                                                       #
# --------------------------------------------------------------------------- #
def test_findings_from_labs_still_answers_only_about_labs():
    """The two halves are kept separate deliberately. If the lab function quietly
    started returning medication findings, its name would lie and the next reader
    would not know which field a finding came from."""
    labs_only = findings_from_labs(_case(["furosemide 40 mg"]))

    assert "diuretic_use" not in labs_only
    assert "sodium_low" in labs_only
