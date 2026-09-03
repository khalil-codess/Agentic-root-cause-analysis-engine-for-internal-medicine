"""Tests for the synthetic vignette factory.

The factory's value is entirely in its quality gate. A generator that produces
cases is easy; one that *refuses* the cases a clinician would reject is the whole
point, because a mislabelled or incoherent vignette in a calibration set is worse
than a missing one.
"""

from __future__ import annotations

import pytest

from rca.data.synthetic import (
    Critique,
    VignetteSpec,
    causes_of,
    critique,
    generate,
    near_miss_pairs,
    plan_batch,
    supporting_findings,
)
from rca.schemas import PatientCase

VIGNETTE_REPLY = {
    "age": 68,
    "sex": "female",
    "hpi": "Three weeks of nausea and confusion; clinically euvolaemic on examination.",
    "pmh": ["small cell lung carcinoma"],
    "medications": ["amlodipine 5 mg daily"],
    "comorbidities": ["hypertension"],
    "labs": [
        {"name": "Serum Sodium", "value": 122, "unit": "mmol/L",
         "reference_low": 135, "reference_high": 145},
        {"name": "urine osmolality", "value": 420, "unit": "mOsm/kg",
         "reference_low": 50, "reference_high": 1200},
    ],
}


def _accepting_critique(cause: str) -> dict:
    return {
        "internally_consistent": True,
        "most_likely_cause": cause,
        "discriminating": True,
        "problems": [],
    }


@pytest.fixture
def spec() -> VignetteSpec:
    return VignetteSpec("hyponatremia", "SIADH", 0)


# --------------------------------------------------------------------------- #
# Seeding from the clinician-curated schema                                    #
# --------------------------------------------------------------------------- #
def test_specs_cover_every_cause_of_the_presentation():
    specs = plan_batch("hyponatremia", per_cause=1, hard_negatives=False)
    assert {s.cause for s in specs} == set(causes_of("hyponatremia"))


def test_hard_negatives_are_generated_in_both_directions():
    """A differential that only ever errs one way is not being stressed."""
    specs = plan_batch("hyponatremia", per_cause=1, hard_negatives=True)
    pairs = {(s.cause, s.resembles) for s in specs if s.resembles}

    for left, right in near_miss_pairs("hyponatremia"):
        assert (right, left) in pairs
        assert (left, right) in pairs


def test_seed_findings_come_from_the_supporting_edges_only():
    """Seeding a vignette with the findings that *contradict* its cause would ask
    the generator to write a patient who does not have the disease."""
    from rca.ontology.build import load_ontology
    from rca.ontology.graph import edges_for_cause

    against = {
        finding.replace("_", " ")
        for finding, polarity, _ in edges_for_cause(load_ontology(), "hyponatremia", "SIADH")
        if polarity == "contradicts"
    }
    assert against, "fixture assumes SIADH has contradicting findings in the ontology"

    supports = supporting_findings("hyponatremia", "SIADH")
    assert supports
    assert not (set(supports) & against), "contradicting findings leaked into the seed"


def test_seed_findings_are_spelled_out_for_the_generator():
    """The generator writes prose; snake_case identifiers would come back verbatim
    in the vignette instead of being turned into clinical description."""
    assert all("_" not in finding for finding in supporting_findings("hyponatremia", "SIADH"))


def test_case_ids_distinguish_hard_negatives_from_plain_vignettes():
    plain = VignetteSpec("hyponatremia", "SIADH", 0)
    hard = VignetteSpec("hyponatremia", "SIADH", 0, resembles="Hypovolaemic hyponatraemia")
    assert plain.case_id != hard.case_id
    assert "hardneg" in hard.case_id


def test_provenance_marks_synthetic_cases(spec):
    """Reports must be able to separate generated cases from clinician-curated
    ones without relying on anyone to remember which is which."""
    assert VignetteSpec("hyponatremia", "SIADH", 0).provenance.startswith("synthetic:")
    assert "hard_negative" in VignetteSpec(
        "hyponatremia", "SIADH", 0, resembles="Hypovolaemic hyponatraemia"
    ).provenance


# --------------------------------------------------------------------------- #
# Generation                                                                   #
# --------------------------------------------------------------------------- #
def test_generation_produces_a_labelled_case(monkeypatch, spec):
    from rca.llm import client

    monkeypatch.setattr(client, "complete_json", lambda *a, **k: VIGNETTE_REPLY)
    case = generate(spec)

    assert isinstance(case, PatientCase)
    assert case.gold_root_cause == "SIADH"
    assert case.presentation == "hyponatremia"
    assert case.provenance == "synthetic:vignette"


def test_lab_names_are_normalised_to_the_schema_convention(monkeypatch, spec):
    """"Serum Sodium" from the model must become `serum_sodium`, or the contextual
    finding rules in ontology/findings.py will never match it."""
    from rca.llm import client

    monkeypatch.setattr(client, "complete_json", lambda *a, **k: VIGNETTE_REPLY)
    case = generate(spec)

    names = {lab.name for lab in case.labs}
    assert names == {"serum_sodium", "urine_osmolality"}


def test_reference_ranges_survive_so_flags_can_be_computed(monkeypatch, spec):
    from rca.llm import client

    monkeypatch.setattr(client, "complete_json", lambda *a, **k: VIGNETTE_REPLY)
    case = generate(spec)
    assert case.lab("serum_sodium").flag == "low"


def test_the_target_cause_is_never_shown_to_the_critic(monkeypatch):
    """The critic must read the vignette, not confirm a label it was handed."""
    from rca.llm import client

    seen = {}

    def capture(system, user, schema, **kwargs):
        seen["user"] = user
        return _accepting_critique("SIADH")

    monkeypatch.setattr(client, "complete_json", capture)
    case = PatientCase(
        case_id="c", presentation="hyponatremia", hpi="euvolaemic", gold_root_cause="SIADH"
    )
    critique(case)

    assert "gold" not in seen["user"].lower()
    # The candidate list is shown, so "SIADH" appears — but only as one option
    # among all of them, never marked as the answer.
    for cause in causes_of("hyponatremia"):
        assert cause in seen["user"]


# --------------------------------------------------------------------------- #
# The quality gate                                                             #
# --------------------------------------------------------------------------- #
def test_a_clean_vignette_is_accepted(spec):
    verdict = Critique(True, "SIADH", True, [])
    assert verdict.accepts(spec)
    assert verdict.reason(spec) == "accepted"


def test_an_incoherent_vignette_is_rejected(spec):
    """Measured on a real run: the critic caught "moist mucous membranes" alongside
    a urea and creatinine indicating hypovolaemia — a badly written vignette, not a
    subtle hard negative."""
    verdict = Critique(False, "SIADH", True, ["moist mucous membranes contradict the raised urea"])
    assert not verdict.accepts(spec)
    assert "inconsistent" in verdict.reason(spec)


def test_a_mislabelled_vignette_is_rejected(spec):
    """If the critic independently reads a different disease, the label is unsafe —
    and a mislabelled case in a calibration set is worse than a missing one."""
    verdict = Critique(True, "Hypovolaemic hyponatraemia", True, [])
    assert not verdict.accepts(spec)
    assert "reads as" in verdict.reason(spec)


def test_an_ambiguous_vignette_is_rejected(spec):
    """A picture that fits several causes equally cannot score a differential."""
    verdict = Critique(True, "SIADH", False, [])
    assert not verdict.accepts(spec)
    assert "discriminate" in verdict.reason(spec)


def test_surrounding_whitespace_does_not_break_the_label_match(spec):
    assert Critique(True, "  SIADH  ", True, []).accepts(spec)
