"""Tests for verbalized confidence.

Elicited confidence is a *signal*, not a probability: language models are known to
be overconfident when asked how sure they are. So what these tests pin is not the
number itself but the discipline around it — that it is blended rather than
trusted, that it cannot override grounded evidence, and that it is bounded and
filtered before it reaches a score.
"""

from __future__ import annotations

import pytest

from rca.calibration.verbalized import (
    ELICITED_WEIGHT,
    SYSTEM,
    apply,
    blend,
    elicit,
    render_evidence,
)
from rca.schemas import Evidence, Hypothesis, PatientCase


def _evidence(weight: float, polarity: str = "supports") -> Evidence:
    return Evidence(
        text="finding", polarity=polarity, source_passage_id="p1", citation="src", weight=weight
    )


def _hypothesis(cause: str, score: float, *, supported: bool = True) -> Hypothesis:
    return Hypothesis(
        cause=cause,
        raw_score=score,
        supporting=[_evidence(0.8)] if supported else [],
        contradicting=[] if supported else [_evidence(0.8, "contradicts")],
    )


@pytest.fixture
def case() -> PatientCase:
    return PatientCase(case_id="v1", presentation="hyponatremia", hpi="euvolaemic")


def _reply(assessments):
    return {"assessments": assessments}


# --------------------------------------------------------------------------- #
# Blending, not trusting                                                       #
# --------------------------------------------------------------------------- #
def test_blend_lands_strictly_between_the_two_signals():
    """The defining property. Asserting only "the score moved" would pass equally
    for a blend and for the elicited value simply replacing the derived one."""
    derived, elicited = 0.2, 0.9
    result = blend(derived, elicited, weight=0.35)

    assert derived < result < elicited
    assert result == pytest.approx(0.65 * 0.2 + 0.35 * 0.9)


def test_blend_weights_the_auditable_signal_more_heavily():
    """The derived score is traceable to cited passages; the elicited one is not.
    The default must keep the auditable signal dominant."""
    assert ELICITED_WEIGHT < 0.5


def test_a_missing_assessment_leaves_the_derived_score_alone():
    """The model declining to score a cause is not evidence of low confidence."""
    assert blend(0.4, None) == 0.4


def test_elicited_confidence_cannot_lift_an_unsupported_cause():
    """`scoring.py` makes contradiction multiplicative so it cannot be argued away.
    Letting an unverifiable number raise a refuted cause would undo that."""
    assert blend(0.0, 0.9, has_grounded_support=False) == 0.0


def test_a_supported_cause_is_still_blended():
    assert blend(0.2, 0.9, has_grounded_support=True) > 0.2


# --------------------------------------------------------------------------- #
# Elicitation                                                                  #
# --------------------------------------------------------------------------- #
def test_causes_outside_the_differential_are_discarded(monkeypatch, case):
    """A cause the engine never proposed cannot be scored: it has no evidence
    chain, no ontology binding, and nothing for a reviewer to check."""
    from rca.llm import client

    monkeypatch.setattr(
        client, "complete_json",
        lambda *a, **k: _reply([
            {"cause": "SIADH", "confidence": 0.8, "would_change_my_mind": "x"},
            {"cause": "Cerebral salt wasting", "confidence": 0.9, "would_change_my_mind": "y"},
        ]),
    )

    confidences, _, _ = elicit(case, [_hypothesis("SIADH", 0.5)])
    assert set(confidences) == {"SIADH"}


def test_out_of_range_confidences_are_clamped(monkeypatch, case):
    from rca.llm import client

    monkeypatch.setattr(
        client, "complete_json",
        lambda *a, **k: _reply([
            {"cause": "SIADH", "confidence": 1.7, "would_change_my_mind": "x"},
            {"cause": "Hypovolaemic hyponatraemia", "confidence": -0.4, "would_change_my_mind": "y"},
        ]),
    )

    confidences, _, _ = elicit(
        case, [_hypothesis("SIADH", 0.5), _hypothesis("Hypovolaemic hyponatraemia", 0.2)]
    )
    assert confidences["SIADH"] == 1.0
    assert confidences["Hypovolaemic hyponatraemia"] == 0.0


def test_nothing_is_elicited_for_an_empty_differential(case):
    assert elicit(case, []) == ({}, {}, {})


def test_the_prompt_forbids_a_distribution():
    """Asking for numbers that sum to 1 invites the model to spread mass to satisfy
    the constraint rather than to state belief in each cause."""
    assert "INDEPENDENTLY" in SYSTEM
    assert "NOT sum to 1" in SYSTEM


def test_the_evidence_chain_is_what_the_model_is_shown(case):
    hypothesis = Hypothesis(
        cause="SIADH",
        raw_score=0.7,
        rationale="Euvolaemic hypotonic hyponatraemia.",
        supporting=[
            Evidence(text="urine osm 420", polarity="supports", source_passage_id="p1",
                     citation="StatPearls — SIADH", weight=0.9)
        ],
    )
    rendered = render_evidence(hypothesis)

    assert "urine osm 420" in rendered
    assert "StatPearls — SIADH" in rendered
    assert "+ [0.90]" in rendered


def test_a_hypothesis_with_no_evidence_says_so(case):
    assert "no grounded evidence" in render_evidence(Hypothesis(cause="SIADH"))


# --------------------------------------------------------------------------- #
# apply()                                                                      #
# --------------------------------------------------------------------------- #
def test_apply_reorders_when_the_model_disagrees_with_the_evidence(monkeypatch, case):
    """If eliciting confidence could never change the order, it would be a
    decorative field rather than part of the reasoning."""
    from rca.llm import client

    monkeypatch.setattr(
        client, "complete_json",
        lambda *a, **k: _reply([
            {"cause": "A", "confidence": 0.1, "would_change_my_mind": "x"},
            {"cause": "B", "confidence": 0.95, "would_change_my_mind": "y"},
        ]),
    )

    ranked, trace = apply(case, [_hypothesis("A", 0.50), _hypothesis("B", 0.45)], weight=0.9)

    assert [h.cause for h in ranked] == ["B", "A"]
    assert any("ranking changed" in line for line in trace)


def test_apply_records_what_would_change_the_models_mind(monkeypatch, case):
    from rca.llm import client

    monkeypatch.setattr(
        client, "complete_json",
        lambda *a, **k: _reply([
            {"cause": "SIADH", "confidence": 0.8,
             "would_change_my_mind": "A urine sodium below 20 mmol/L."}
        ]),
    )

    _, trace = apply(case, [_hypothesis("SIADH", 0.5)])
    assert any("urine sodium below 20" in line for line in trace)


def test_apply_leaves_the_differential_untouched_when_nothing_usable_comes_back(
    monkeypatch, case
):
    """A model that returns nothing scoreable must not silently zero the ranking."""
    from rca.llm import client

    monkeypatch.setattr(client, "complete_json", lambda *a, **k: _reply([]))

    original = [_hypothesis("SIADH", 0.5), _hypothesis("B", 0.2)]
    ranked, trace = apply(case, original)

    assert [h.raw_score for h in ranked] == [0.5, 0.2]
    assert any("no usable assessment" in line for line in trace)
