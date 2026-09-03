"""Tests for the evaluation metrics.

A metric that is quietly wrong is worse than a missing one: it produces a number
that goes into the report and nobody questions it. So these tests check the
metrics against inputs whose correct answer is known analytically — a perfectly
calibrated model must score ECE 0, a model claiming 0.95 while being right half
the time must score 0.45 — rather than merely checking the code runs.
"""

from __future__ import annotations

import random

import pytest

from eval.metrics import (
    EvalRecord,
    abstention_quality,
    area_under_risk_coverage,
    brier_score,
    ddx_recall,
    expected_calibration_error,
    risk_coverage_curve,
    summarise,
    top_k_accuracy,
)
from rca.schemas import Hypothesis, PatientCase, RankedDifferential


def record(
    ranked: list[str],
    confidences: dict[str, float],
    gold: str,
    *,
    gold_differential: list[str] | None = None,
    abstained: bool = False,
    case_id: str = "c",
) -> EvalRecord:
    return EvalRecord(
        case_id=case_id,
        presentation="dyspnea",
        ranked=ranked,
        confidences=confidences,
        gold_cause=gold,
        gold_differential=gold_differential or [],
        abstained=abstained,
    )


# --------------------------------------------------------------------------- #
# Accuracy                                                                     #
# --------------------------------------------------------------------------- #
def test_top_k_accuracy_counts_the_gold_anywhere_in_the_top_k():
    records = [record(["C", "A", "B"], {"C": 0.5, "A": 0.3, "B": 0.2}, "A")]
    assert top_k_accuracy(records, 1) == 0.0
    assert top_k_accuracy(records, 2) == 1.0
    assert top_k_accuracy(records, 3) == 1.0


def test_ddx_recall_measures_the_reconstructed_differential():
    """Top-1 rewards naming one cause; this rewards recovering the differential."""
    records = [record(["C", "A", "B"], {"C": 0.5, "A": 0.3, "B": 0.2}, "A", gold_differential=["A", "B"])]
    assert ddx_recall(records) == pytest.approx(1.0)
    assert ddx_recall(records, 1) == pytest.approx(0.0)
    assert ddx_recall(records, 2) == pytest.approx(0.5)


def test_ddx_recall_skips_cases_without_a_reference():
    """Absence of a reference differential is not an engine failure and must not
    be scored as zero — that would silently drag the metric down."""
    with_reference = record(["A"], {"A": 0.9}, "A", gold_differential=["A"])
    without = record(["A"], {"A": 0.9}, "A")
    assert ddx_recall([with_reference, without]) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Calibration                                                                  #
# --------------------------------------------------------------------------- #
def test_ece_is_near_zero_for_a_perfectly_calibrated_model():
    rng = random.Random(0)
    records = []
    for i in range(6000):
        confidence = rng.choice([0.55, 0.65, 0.75, 0.85, 0.95])
        correct = rng.random() < confidence  # right exactly `confidence` of the time
        records.append(
            record(["A", "B"], {"A": confidence, "B": 1 - confidence}, "A" if correct else "B",
                   case_id=str(i))
        )
    assert expected_calibration_error(records) < 0.02


def test_ece_measures_overconfidence_exactly():
    """Claims 0.95, right half the time -> ECE 0.45."""
    records = [
        record(["A", "B"], {"A": 0.95, "B": 0.05}, "A" if i % 2 else "B", case_id=str(i))
        for i in range(1000)
    ]
    assert expected_calibration_error(records) == pytest.approx(0.45, abs=0.01)


def test_ece_measures_underconfidence_too():
    """Claims 0.55, right 90% of the time -> ECE 0.35. Underconfidence is a
    calibration failure as much as overconfidence."""
    records = [
        record(["A", "B"], {"A": 0.55, "B": 0.45}, "A" if i % 10 else "B", case_id=str(i))
        for i in range(1000)
    ]
    assert expected_calibration_error(records) == pytest.approx(0.35, abs=0.01)


def test_confidence_is_read_from_the_top_1_cause_not_the_maximum():
    """Regression. Taking max(confidences) pairs the correctness of one cause with
    the confidence of another whenever the ranking is not sorted by confidence,
    reporting a calibration error for a prediction that was never made."""
    unsorted = record(["A", "B"], {"A": 0.2, "B": 0.9}, "A")
    assert unsorted.top == "A"
    assert unsorted.top_confidence == pytest.approx(0.2)


def test_brier_rewards_perfect_and_punishes_confident_error():
    perfect = [record(["A"], {"A": 1.0, "B": 0.0}, "A")]
    inverted = [record(["B"], {"A": 0.0, "B": 1.0}, "A")]
    assert brier_score(perfect) == pytest.approx(0.0)
    assert brier_score(inverted) == pytest.approx(2.0)


def test_brier_separates_confident_error_from_mere_miscalibration():
    """ECE can be low while the model confidently backs the wrong cause; Brier
    catches that, which is why both are reported."""
    hedged = [record(["A"], {"A": 0.5, "B": 0.5}, "B")]
    confident_wrong = [record(["A"], {"A": 1.0, "B": 0.0}, "B")]
    assert brier_score(confident_wrong) > brier_score(hedged)


# --------------------------------------------------------------------------- #
# Selectivity                                                                  #
# --------------------------------------------------------------------------- #
def _sweep(seed: int, informative: bool, n: int = 3000) -> list[EvalRecord]:
    rng = random.Random(seed)
    records = []
    for i in range(n):
        confidence = rng.uniform(0.5, 1.0)
        hit = rng.random() < (confidence if informative else 0.75)
        records.append(
            record(["A", "B"], {"A": confidence, "B": 1 - confidence}, "A" if hit else "B",
                   case_id=str(i))
        )
    return records


def test_risk_falls_as_coverage_shrinks_when_confidence_is_informative():
    curve = risk_coverage_curve(_sweep(1, informative=True), steps=11)
    high_coverage = max(curve, key=lambda p: p[0])
    low_coverage = min(curve, key=lambda p: p[0])
    assert low_coverage[1] < high_coverage[1]


def test_aurc_separates_informative_confidence_from_noise():
    """A flat risk-coverage curve means the confidence carries no usable signal,
    whatever its ECE. AURC is what makes that visible in one number."""
    assert area_under_risk_coverage(_sweep(1, informative=True)) < area_under_risk_coverage(
        _sweep(1, informative=False)
    )


# --------------------------------------------------------------------------- #
# Abstention                                                                   #
# --------------------------------------------------------------------------- #
def test_a_useful_gate_defers_on_the_cases_it_would_have_failed():
    records = [
        record(["A"], {"A": 0.9}, "A" if i % 10 else "B", abstained=(i % 10 == 0), case_id=str(i))
        for i in range(200)
    ]
    quality = abstention_quality(records)
    assert quality.risk_abstained == pytest.approx(1.0)
    assert quality.risk_committed == pytest.approx(0.0)
    assert quality.lift > 0.9


def test_an_indiscriminate_gate_shows_little_lift():
    """The metric that catches a lazy gate: deferring on half the cases at random
    drives risk_committed down but leaves the deferred group no more error-prone."""
    rng = random.Random(3)
    records = [
        record(["A"], {"A": 0.9}, "A" if rng.random() < 0.9 else "B",
               abstained=(i % 2 == 0), case_id=str(i))
        for i in range(400)
    ]
    assert abstention_quality(records).lift < 0.15


def test_gate_counts_add_up():
    records = [record(["A"], {"A": 0.9}, "A", abstained=(i < 3), case_id=str(i)) for i in range(10)]
    quality = abstention_quality(records)
    assert (quality.n_abstained, quality.n_committed) == (3, 7)
    assert quality.coverage == pytest.approx(0.7)


# --------------------------------------------------------------------------- #
# Plumbing                                                                     #
# --------------------------------------------------------------------------- #
def test_metrics_survive_an_empty_evaluation():
    assert top_k_accuracy([]) == 0.0
    assert expected_calibration_error([]) == 0.0
    assert brier_score([]) == 0.0
    assert risk_coverage_curve([]) == []
    assert area_under_risk_coverage([]) == 0.0


def test_record_is_built_from_a_differential_and_its_case():
    case = PatientCase(
        case_id="x",
        presentation="dyspnea",
        gold_root_cause="Heart failure",
        gold_differential=["Heart failure", "Pulmonary embolism"],
    )
    differential = RankedDifferential(
        case_id="x",
        presentation="dyspnea",
        hypotheses=[Hypothesis(cause="Heart failure", raw_score=0.8, calibrated_confidence=0.7)],
        abstained=False,
    )
    built = EvalRecord.build(differential, case)

    assert built.correct
    assert built.top_confidence == pytest.approx(0.7)
    assert built.gold_differential == ["Heart failure", "Pulmonary embolism"]


def test_building_a_record_without_a_gold_label_is_refused():
    """Scoring against a missing answer would quietly count as a failure."""
    case = PatientCase(case_id="x", presentation="dyspnea")
    differential = RankedDifferential(case_id="x", presentation="dyspnea")
    with pytest.raises(ValueError, match="gold_root_cause"):
        EvalRecord.build(differential, case)


def test_summary_reports_every_headline_metric():
    records = [record(["A"], {"A": 0.9}, "A", gold_differential=["A"], case_id=str(i)) for i in range(5)]
    summary = summarise(records)
    for key in ("top_1_accuracy", "ddx_recall", "ece", "brier", "aurc", "abstention_lift"):
        assert key in summary
    assert summary["n_cases"] == 5
