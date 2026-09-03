"""Tests for split conformal prediction.

The headline test is statistical: the whole point of conformal prediction is a
coverage guarantee, so the suite checks that coverage is actually delivered on
held-out data rather than only checking that the code runs.
"""

from __future__ import annotations

import math
import random

import pytest

from rca.calibration.conformal import (
    CalibrationRecord,
    ConformalCalibrator,
    conformal_quantile,
    nonconformity,
)
from rca.schemas import Hypothesis, RankedDifferential

CAUSES = ["A", "B", "C", "D", "E"]


def synthetic_records(n: int, seed: int, presentation: str = "dyspnea") -> list[CalibrationRecord]:
    """Records from a deliberately imperfect scorer: the true cause tends to score
    higher, but not reliably. Conformal must cover regardless of that quality."""
    rng = random.Random(seed)
    records = []
    for _ in range(n):
        gold = rng.choice(CAUSES)
        confidences = {
            cause: max(
                0.0,
                min(1.0, (rng.uniform(0.4, 0.9) if cause == gold else rng.uniform(0.0, 0.5))
                    + rng.gauss(0, 0.15)),
            )
            for cause in CAUSES
        }
        records.append(CalibrationRecord(presentation, confidences, gold))
    return records


# --------------------------------------------------------------------------- #
# The guarantee                                                                #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("alpha", [0.2, 0.1, 0.05])
def test_coverage_guarantee_holds_on_held_out_data(alpha):
    """Coverage on unseen records must reach 1 - alpha.

    Averaged over repeats so the assertion is not hostage to one lucky split.
    """
    coverages = []
    for trial in range(20):
        calibration = synthetic_records(400, seed=1000 + trial)
        held_out = synthetic_records(400, seed=5000 + trial)
        calibrator = ConformalCalibrator.fit(calibration, alpha=alpha)
        coverages.append(calibrator.empirical_coverage(held_out)["dyspnea"])

    mean_coverage = sum(coverages) / len(coverages)
    assert mean_coverage >= (1 - alpha) - 0.02, (
        f"coverage {mean_coverage:.3f} below target {1 - alpha:.3f}"
    )


def test_tighter_alpha_costs_larger_sets():
    """Coverage is bought with set size; that trade-off must be monotone."""
    calibration = synthetic_records(400, seed=7)
    held_out = synthetic_records(400, seed=8)

    loose = ConformalCalibrator.fit(calibration, alpha=0.3)
    tight = ConformalCalibrator.fit(calibration, alpha=0.05)

    assert (
        tight.average_set_size(held_out)["dyspnea"] > loose.average_set_size(held_out)["dyspnea"]
    )


# --------------------------------------------------------------------------- #
# The quantile                                                                 #
# --------------------------------------------------------------------------- #
def test_quantile_is_the_finite_sample_order_statistic():
    """ceil((n+1)(1-alpha))-th smallest, not the plain (1-alpha) quantile.

    n=9, alpha=0.1 -> ceil(10 * 0.9) = 9 -> the 9th smallest, i.e. the maximum.
    """
    scores = [i / 10 for i in range(9)]  # 0.0 .. 0.8
    assert conformal_quantile(scores, 0.1) == pytest.approx(0.8)


def test_quantile_is_infinite_when_the_set_is_too_small():
    """Fewer than ceil(1/alpha)-1 cases cannot deliver the requested coverage.
    Returning +inf (set = everything) is the honest answer, not an error."""
    assert math.isinf(conformal_quantile([0.1] * 5, 0.1))


def test_empty_calibration_is_degenerate_not_a_crash():
    assert math.isinf(conformal_quantile([], 0.1))


def test_minimum_n_matches_the_degeneracy_boundary():
    calibrator = ConformalCalibrator(alpha=0.1)
    n = calibrator.minimum_n()
    assert math.isinf(conformal_quantile([0.5] * (n - 1), 0.1))
    assert not math.isinf(conformal_quantile([0.5] * n, 0.1))


def test_degenerate_calibration_is_reported():
    calibrator = ConformalCalibrator.fit(synthetic_records(5, seed=1), alpha=0.1)
    assert calibrator.degenerate() == ["dyspnea"]


# --------------------------------------------------------------------------- #
# Nonconformity                                                                #
# --------------------------------------------------------------------------- #
def test_nonconformity_is_one_minus_the_true_cause_confidence():
    record = CalibrationRecord("dyspnea", {"A": 0.7, "B": 0.2}, "A")
    assert nonconformity(record) == pytest.approx(0.3)


def test_unproposed_true_cause_is_maximally_nonconforming():
    """If the engine never proposed the right answer, that is the worst case and
    must not be silently skipped — it is what forces the set to widen."""
    record = CalibrationRecord("dyspnea", {"B": 0.9}, "A")
    assert nonconformity(record) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Exchangeability                                                              #
# --------------------------------------------------------------------------- #
def test_unfitted_presentation_is_refused():
    """Applying a dyspnea calibration to hyponatraemia would output a number with
    no guarantee behind it. Refuse rather than mislead."""
    calibrator = ConformalCalibrator.fit(synthetic_records(100, seed=3), alpha=0.1)
    with pytest.raises(KeyError, match="hyponatremia"):
        calibrator.threshold("hyponatremia")


def test_presentations_are_calibrated_independently():
    records = synthetic_records(200, seed=4, presentation="dyspnea") + synthetic_records(
        200, seed=5, presentation="anaemia"
    )
    calibrator = ConformalCalibrator.fit(records, alpha=0.1)

    assert set(calibrator.qhat) == {"dyspnea", "anaemia"}
    assert calibrator.n == {"dyspnea": 200, "anaemia": 200}


# --------------------------------------------------------------------------- #
# Prediction sets & persistence                                                #
# --------------------------------------------------------------------------- #
def _differential(confidences: dict[str, float]) -> RankedDifferential:
    return RankedDifferential(
        case_id="c",
        presentation="dyspnea",
        hypotheses=[
            Hypothesis(cause=cause, calibrated_confidence=value)
            for cause, value in sorted(confidences.items(), key=lambda kv: -kv[1])
        ],
    )


def test_prediction_set_keeps_causes_above_the_threshold():
    calibrator = ConformalCalibrator(alpha=0.1, qhat={"dyspnea": 0.4}, n={"dyspnea": 100})
    # threshold = 1 - 0.4 = 0.6
    chosen = calibrator.prediction_set(_differential({"A": 0.8, "B": 0.6, "C": 0.59}))
    assert chosen == ["A", "B"]


def test_save_and_load_roundtrip_preserves_infinity(tmp_path):
    """JSON has no infinity literal; a degenerate threshold must survive anyway."""
    original = ConformalCalibrator(
        alpha=0.1, qhat={"dyspnea": 0.42, "anaemia": math.inf}, n={"dyspnea": 100, "anaemia": 3}
    )
    restored = ConformalCalibrator.load(original.save(tmp_path / "conformal.json"))

    assert restored.alpha == original.alpha
    assert restored.qhat["dyspnea"] == pytest.approx(0.42)
    assert math.isinf(restored.qhat["anaemia"])
    assert restored.n == original.n
