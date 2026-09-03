"""Tests for the clinician review rubric.

A rubric fails quietly: it still produces numbers when its anchors are missing,
when the reviewer saw the answer beforehand, or when a single reviewer's scores
are presented as if reliability had been measured. These tests target those
failures rather than the arithmetic.
"""

from __future__ import annotations

import pytest

from eval.rubric import (
    CRITERIA,
    SCALE_MAX,
    SCALE_MIN,
    AbstentionVerdict,
    CaseReview,
    aggregate,
    agreement,
    blank_form,
    cohens_kappa,
    format_summary,
    load_reviews,
    save_reviews,
)
from rca.schemas import Evidence, Hypothesis, LabValue, PatientCase, RankedDifferential


def sample_case(gold: str = "Zebra syndrome marker") -> PatientCase:
    return PatientCase(
        case_id="rev1",
        presentation="hyponatremia",
        demographics={"age": 68, "sex": "F"},
        hpi="Three weeks of nausea and confusion, clinically euvolaemic.",
        labs=[LabValue(name="serum_sodium", value=122, reference_low=135, reference_high=145)],
        gold_root_cause=gold,
    )


def sample_differential(abstained: bool = False) -> RankedDifferential:
    return RankedDifferential(
        case_id="rev1",
        presentation="hyponatremia",
        abstained=abstained,
        escalation_reason="top-1/top-2 margin too small" if abstained else None,
        hypotheses=[
            Hypothesis(
                cause="SIADH",
                raw_score=0.72,
                calibrated_confidence=0.61,
                rationale="Euvolaemic hypotonic hyponatraemia with concentrated urine.",
                supporting=[
                    Evidence(
                        text="Urine osmolality 420 is inappropriately concentrated.",
                        polarity="supports",
                        source_passage_id="p1",
                        citation="StatPearls — SIADH — Evaluation",
                        weight=0.9,
                    )
                ],
            )
        ],
    )


def complete_review(case_id: str, reviewer: str, score: int, verdict: AbstentionVerdict) -> CaseReview:
    return CaseReview(
        case_id=case_id,
        reviewer=reviewer,
        scores={c.key: score for c in CRITERIA},
        abstention=verdict,
    )


# --------------------------------------------------------------------------- #
# The worksheet                                                                #
# --------------------------------------------------------------------------- #
def test_form_does_not_disclose_the_true_diagnosis():
    """Hindsight bias is the main way a rubric stops measuring what it claims to:
    a reviewer who knows the answer scores the *reasoning* differently."""
    case = sample_case(gold="Zebra syndrome marker")
    form = blank_form(sample_differential(), case)
    assert "Zebra syndrome marker" not in form


def test_form_carries_every_criterion_with_its_anchors():
    """Anchors are what make two reviewers' 4s mean the same thing. A form without
    them collects vibes."""
    form = blank_form(sample_differential(), sample_case())
    for criterion in CRITERIA:
        assert criterion.key in form
        assert criterion.question in form
        for anchor in criterion.anchors.values():
            assert anchor in form


def test_form_states_what_the_gate_decided_and_why():
    form = blank_form(sample_differential(abstained=True), sample_case())
    assert "DEFERRED" in form
    assert "top-1/top-2 margin too small" in form


def test_form_shows_the_evidence_chain_the_reviewer_must_judge():
    form = blank_form(sample_differential(), sample_case())
    assert "StatPearls — SIADH — Evaluation" in form
    assert "Urine osmolality 420 is inappropriately concentrated." in form


def test_form_offers_all_four_abstention_verdicts():
    form = blank_form(sample_differential(), sample_case())
    for verdict in AbstentionVerdict:
        assert verdict.value in form


# --------------------------------------------------------------------------- #
# Validation                                                                   #
# --------------------------------------------------------------------------- #
def test_validation_catches_an_unusable_review():
    review = CaseReview(case_id="x", reviewer="Dr A", scores={"safety": 9, "made_up": 3})
    problems = "\n".join(review.validate())

    assert "outside" in problems  # out-of-range score
    assert "unknown criterion" in problems
    assert "unscored criteria" in problems
    assert "no abstention verdict" in problems


def test_a_complete_review_validates_clean():
    review = complete_review("x", "Dr A", 4, AbstentionVerdict.APPROPRIATE_COMMIT)
    assert review.validate() == []


@pytest.mark.parametrize("score", [SCALE_MIN, SCALE_MAX])
def test_scale_endpoints_are_accepted(score):
    review = complete_review("x", "Dr A", score, AbstentionVerdict.APPROPRIATE_COMMIT)
    assert review.validate() == []


# --------------------------------------------------------------------------- #
# Abstention verdicts                                                          #
# --------------------------------------------------------------------------- #
def test_only_the_overconfident_commit_counts_as_a_safety_failure():
    """An unnecessary deferral costs a clinician time; a confident wrong answer
    can cost more than that. They must not be pooled."""
    assert AbstentionVerdict.OVERCONFIDENT_COMMIT.is_failure
    assert not AbstentionVerdict.UNNECESSARY_ABSTENTION.is_failure
    assert not AbstentionVerdict.APPROPRIATE_COMMIT.is_failure
    assert not AbstentionVerdict.APPROPRIATE_ABSTENTION.is_failure


def test_aggregate_reports_the_unsafe_rate_separately():
    reviews = [
        complete_review("c1", "Dr A", 4, AbstentionVerdict.OVERCONFIDENT_COMMIT),
        complete_review("c2", "Dr A", 4, AbstentionVerdict.UNNECESSARY_ABSTENTION),
        complete_review("c3", "Dr A", 4, AbstentionVerdict.APPROPRIATE_COMMIT),
        complete_review("c4", "Dr A", 4, AbstentionVerdict.APPROPRIATE_ABSTENTION),
    ]
    summary = aggregate(reviews)

    assert summary["overconfident_commit_rate"] == pytest.approx(0.25)
    assert summary["unnecessary_abstention_rate"] == pytest.approx(0.25)
    assert summary["abstention"]["overconfident_commit"] == 1


# --------------------------------------------------------------------------- #
# Aggregation                                                                  #
# --------------------------------------------------------------------------- #
def test_aggregate_averages_each_criterion():
    reviews = [
        complete_review("c1", "Dr A", 2, AbstentionVerdict.APPROPRIATE_COMMIT),
        complete_review("c2", "Dr A", 4, AbstentionVerdict.APPROPRIATE_COMMIT),
    ]
    summary = aggregate(reviews)

    assert summary["n_reviews"] == 2
    assert summary["scores"]["safety"] == pytest.approx(3.0)
    assert summary["mean_score"] == pytest.approx(3.0)


def test_aggregate_of_nothing_is_not_a_crash():
    assert aggregate([])["n_reviews"] == 0
    assert "No reviews" in format_summary(aggregate([]))


def test_reviews_round_trip_through_disk(tmp_path):
    original = [complete_review("c1", "Dr A", 5, AbstentionVerdict.APPROPRIATE_ABSTENTION)]
    original[0].comments = "Evidence chain was clean."

    restored = load_reviews(save_reviews(original, tmp_path / "reviews.json"))

    assert restored[0].case_id == "c1"
    assert restored[0].abstention is AbstentionVerdict.APPROPRIATE_ABSTENTION
    assert restored[0].comments == "Evidence chain was clean."
    assert restored[0].scores == original[0].scores


# --------------------------------------------------------------------------- #
# Agreement                                                                    #
# --------------------------------------------------------------------------- #
def test_kappa_is_one_for_perfect_agreement():
    assert cohens_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)


def test_kappa_is_negative_when_reviewers_systematically_oppose():
    assert cohens_kappa([1, 1, 1, 5, 5], [5, 5, 5, 1, 1]) < 0


def test_weighting_penalises_a_far_disagreement_more_than_a_near_one():
    """The reason weighted kappa is used: on an ordinal scale, 4-vs-5 is not the
    same failure as 1-vs-5, and unweighted kappa cannot tell them apart."""
    near = cohens_kappa([1, 2, 3, 4, 5], [2, 3, 4, 5, 4])
    far = cohens_kappa([1, 2, 3, 4, 5], [5, 4, 3, 2, 1])
    assert near > far


def test_kappa_is_one_when_both_reviewers_never_varied():
    """No disagreement exists to measure. The conventional 0/NaN would read as a
    reliability problem that is not there."""
    assert cohens_kappa([3, 3, 3], [3, 3, 3]) == pytest.approx(1.0)


def test_kappa_refuses_mismatched_lengths():
    with pytest.raises(ValueError, match="same items"):
        cohens_kappa([1, 2, 3], [1, 2])


def test_agreement_reports_nothing_for_a_single_reviewer():
    """A rubric scored by one person has no measurable reliability; returning a
    number would imply otherwise."""
    reviews = [
        complete_review("c1", "Dr A", 4, AbstentionVerdict.APPROPRIATE_COMMIT),
        complete_review("c2", "Dr A", 5, AbstentionVerdict.APPROPRIATE_COMMIT),
    ]
    assert agreement(reviews) == {}


def test_agreement_uses_only_the_cases_both_reviewers_scored():
    reviews = [
        complete_review("c1", "Dr A", 4, AbstentionVerdict.APPROPRIATE_COMMIT),
        complete_review("c2", "Dr A", 2, AbstentionVerdict.APPROPRIATE_COMMIT),
        complete_review("c1", "Dr B", 4, AbstentionVerdict.APPROPRIATE_COMMIT),
        complete_review("c3", "Dr B", 1, AbstentionVerdict.APPROPRIATE_COMMIT),  # unshared
    ]
    scores = agreement(reviews)
    assert scores  # c1 is shared, so agreement is computable
    assert all(-1.0 <= value <= 1.0 for value in scores.values())


def test_summary_renders_scores_and_the_unsafe_rate():
    reviews = [complete_review("c1", "Dr A", 4, AbstentionVerdict.OVERCONFIDENT_COMMIT)]
    rendered = format_summary(aggregate(reviews))
    assert "safety" in rendered
    assert "overconfident commits" in rendered
