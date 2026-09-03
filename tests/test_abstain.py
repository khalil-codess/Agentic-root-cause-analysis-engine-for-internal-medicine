"""Tests for the abstain / escalate gate.

The gate is the engine's safety boundary, so these tests care as much about *why*
it deferred as about whether it did: a deferral whose reason is wrong or missing
is not auditable, and an unevaluated rule silently treated as passed is worse than
a deferral.
"""

from __future__ import annotations

import math
import random

import pytest

from rca.calibration.abstain import (
    R1_NO_GROUNDED,
    R2_NARROW_MARGIN,
    R3_THIN_EVIDENCE,
    R4_WIDE_SET,
    Thresholds,
    apply,
    decide,
    fit_margin_threshold,
    selective_risk,
)
from rca.calibration.conformal import CalibrationRecord, ConformalCalibrator
from rca.schemas import Hypothesis, RankedDifferential

LOOSE = Thresholds(top_margin=0.10, min_evidence=0.15, max_set_size=4, fitted=True)


def differential(scored: list[tuple[str, float, float]], presentation="dyspnea") -> RankedDifferential:
    """Build a differential from (cause, raw_score, confidence) triples."""
    return RankedDifferential(
        case_id="c1",
        presentation=presentation,
        hypotheses=[
            Hypothesis(cause=cause, raw_score=raw, calibrated_confidence=confidence)
            for cause, raw, confidence in scored
        ],
    )


# --------------------------------------------------------------------------- #
# The four rules                                                               #
# --------------------------------------------------------------------------- #
def test_r1_fires_when_nothing_survived_grounding():
    decision = decide(differential([]), thresholds=LOOSE)
    assert decision.abstain
    assert decision.triggered == [R1_NO_GROUNDED]


def test_r1_short_circuits_the_other_rules():
    """With no hypotheses the remaining rules have nothing to inspect; reporting
    them would be noise in the clinician's audit trail."""
    decision = decide(differential([]), thresholds=LOOSE)
    assert decision.triggered == [R1_NO_GROUNDED]
    assert len(decision.reasons) == 1


def test_r2_fires_when_the_top_two_are_inseparable():
    decision = decide(
        differential([("A", 0.8, 0.42), ("B", 0.7, 0.40)]), thresholds=LOOSE
    )
    assert R2_NARROW_MARGIN in decision.triggered
    assert decision.abstain


def test_r2_stays_quiet_on_a_clear_leader():
    decision = decide(
        differential([("A", 0.8, 0.70), ("B", 0.2, 0.10)]), thresholds=LOOSE
    )
    assert not decision.abstain
    assert decision.triggered == []


def test_r3_fires_on_thin_evidence():
    decision = decide(
        differential([("A", 0.05, 0.70), ("B", 0.01, 0.10)]), thresholds=LOOSE
    )
    assert R3_THIN_EVIDENCE in decision.triggered


def test_r4_fires_when_the_conformal_set_is_too_wide():
    calibrator = ConformalCalibrator(alpha=0.1, qhat={"dyspnea": 0.95}, n={"dyspnea": 200})
    wide = differential(
        [("A", 0.8, 0.30), ("B", 0.7, 0.20), ("C", 0.6, 0.15), ("D", 0.5, 0.12), ("E", 0.4, 0.11)]
    )
    decision = decide(wide, calibrator=calibrator, thresholds=LOOSE)

    assert R4_WIDE_SET in decision.triggered
    assert len(decision.prediction_set) == 5


def test_r4_stays_quiet_on_a_narrow_set():
    calibrator = ConformalCalibrator(alpha=0.1, qhat={"dyspnea": 0.4}, n={"dyspnea": 200})
    decision = decide(
        differential([("A", 0.9, 0.75), ("B", 0.2, 0.10)]),
        calibrator=calibrator,
        thresholds=LOOSE,
    )
    assert R4_WIDE_SET not in decision.triggered
    assert decision.prediction_set == ["A"]


# --------------------------------------------------------------------------- #
# Reporting                                                                    #
# --------------------------------------------------------------------------- #
def test_every_triggering_rule_is_reported():
    """"Inseparable *and* thinly evidenced" is a different clinical situation from
    either alone. Reporting only the first would hide that."""
    decision = decide(
        differential([("A", 0.02, 0.20), ("B", 0.01, 0.19)]), thresholds=LOOSE
    )
    assert set(decision.triggered) == {R2_NARROW_MARGIN, R3_THIN_EVIDENCE}
    assert len(decision.reasons) == 2


def test_reasons_stay_aligned_with_triggered_codes():
    decision = decide(
        differential([("A", 0.02, 0.20), ("B", 0.01, 0.19)]), thresholds=LOOSE
    )
    assert len(decision.triggered) == len(decision.reasons)


def test_commit_has_no_escalation_summary():
    decision = decide(differential([("A", 0.9, 0.8), ("B", 0.1, 0.05)]), thresholds=LOOSE)
    assert decision.summary is None


# --------------------------------------------------------------------------- #
# Rules that cannot be evaluated                                               #
# --------------------------------------------------------------------------- #
def test_missing_calibrator_is_noted_not_silently_passed():
    """"The coverage guarantee was never checked" must reach the reader."""
    decision = decide(differential([("A", 0.9, 0.8), ("B", 0.1, 0.05)]), thresholds=LOOSE)
    assert any("R4 not evaluated" in note for note in decision.notes)


def test_missing_calibrator_does_not_by_itself_force_a_deferral():
    """Deferring on every case merely because calibration does not exist yet would
    make the engine useless, which is not the same as being safe."""
    decision = decide(differential([("A", 0.9, 0.8), ("B", 0.1, 0.05)]), thresholds=LOOSE)
    assert not decision.abstain


def test_calibrator_for_another_presentation_is_noted_not_applied():
    """Exchangeability: a dyspnea calibration says nothing about hyponatraemia."""
    calibrator = ConformalCalibrator(alpha=0.1, qhat={"dyspnea": 0.4}, n={"dyspnea": 200})
    decision = decide(
        differential([("A", 0.9, 0.8), ("B", 0.1, 0.05)], presentation="hyponatremia"),
        calibrator=calibrator,
        thresholds=LOOSE,
    )
    assert any("no calibration fitted" in note for note in decision.notes)
    assert not decision.abstain


def test_single_hypothesis_does_not_trip_the_margin_rule():
    """With one hypothesis the margin is undefined, not zero — there is no rival to
    be ambiguous against. Comparing against 0.0 would fire the rule for reasons
    unrelated to ambiguity."""
    decision = decide(differential([("A", 0.9, 0.05)]), thresholds=LOOSE)
    assert R2_NARROW_MARGIN not in decision.triggered
    assert any("single hypothesis" in note for note in decision.notes)


def test_unfitted_thresholds_are_disclosed():
    decision = decide(differential([("A", 0.9, 0.8), ("B", 0.1, 0.05)]), thresholds=Thresholds())
    assert any("not fitted" in note for note in decision.notes)


# --------------------------------------------------------------------------- #
# apply()                                                                      #
# --------------------------------------------------------------------------- #
def test_apply_writes_the_verdict_and_extends_the_trace():
    original = differential([("A", 0.02, 0.20), ("B", 0.01, 0.19)])
    gated = apply(original, thresholds=LOOSE)

    assert gated.abstained
    assert gated.escalation_reason
    assert len(gated.reasoning_trace) > len(original.reasoning_trace)
    assert original.abstained is False, "apply must not mutate its input"


def test_apply_falls_back_to_the_ranked_causes_without_a_conformal_set():
    gated = apply(differential([("A", 0.9, 0.8), ("B", 0.1, 0.05)]), thresholds=LOOSE)
    assert gated.prediction_set == ["A", "B"]


# --------------------------------------------------------------------------- #
# Threshold fitting                                                            #
# --------------------------------------------------------------------------- #
def _records(n: int, seed: int, noise: float = 0.25) -> list[CalibrationRecord]:
    rng = random.Random(seed)
    causes = ["A", "B", "C", "D", "E"]
    out = []
    for _ in range(n):
        gold = rng.choice(causes)
        confidences = {
            c: max(0.0, min(1.0, (rng.uniform(0.45, 0.9) if c == gold else rng.uniform(0, 0.55))
                            + rng.gauss(0, noise)))
            for c in causes
        }
        out.append(CalibrationRecord("dyspnea", confidences, gold))
    return out


def test_deferred_cases_lower_coverage_not_risk():
    """The whole point of deferring: a case not answered cannot be answered wrongly."""
    records = _records(300, seed=11)
    risk_all, coverage_all = selective_risk(records, 0.0)
    risk_strict, coverage_strict = selective_risk(records, 0.4)

    assert coverage_all == 1.0
    assert coverage_strict < coverage_all
    assert risk_strict < risk_all


def test_risk_falls_as_the_margin_tightens():
    records = _records(400, seed=12)
    risks = [selective_risk(records, m)[0] for m in (0.0, 0.1, 0.2, 0.3, 0.4)]
    assert risks == sorted(risks, reverse=True)


def test_fitted_threshold_meets_its_target_on_held_out_data():
    """A threshold fitted on one split must still hold on another, or it is
    overfitted and worthless as a safety parameter."""
    calibration = _records(800, seed=1)
    held_out = _records(800, seed=2)

    for target in (0.30, 0.20):
        margin, _, _ = fit_margin_threshold(calibration, target)
        held_out_risk, _ = selective_risk(held_out, margin)
        assert held_out_risk <= target + 0.05, (
            f"target {target}: held-out risk {held_out_risk:.3f} overshoots"
        )


def test_fitting_prefers_the_loosest_threshold_meeting_the_target():
    """Every deferral costs a clinician's time, so among thresholds that satisfy
    the risk target we want the one that answers the most cases."""
    records = _records(600, seed=3)
    margin, risk, coverage = fit_margin_threshold(records, 0.30)

    assert risk <= 0.30
    tighter_coverage = selective_risk(records, min(1.0, margin + 0.15))[1]
    assert coverage > tighter_coverage


def _compressed_records(n: int, seed: int, noise: float = 0.45) -> list[CalibrationRecord]:
    """Six causes and reserved unexplained mass, so confidences — and therefore
    margins — are tightly bunched. This is what the real engine produces, and it
    is the regime where an unprotected fit degenerates."""
    rng = random.Random(seed)
    causes = [chr(65 + i) for i in range(6)]
    out = []
    for _ in range(n):
        gold = rng.choice(causes)
        raw = {
            c: max(0.0, min(1.0, (rng.uniform(0.3, 0.6) if c == gold else rng.uniform(0, 0.55))
                            + rng.gauss(0, noise)))
            for c in causes
        }
        total = sum(raw.values()) + 1.0
        out.append(CalibrationRecord("dyspnea", {c: v / total for c, v in raw.items()}, gold))
    return out


def test_fitting_refuses_thresholds_that_keep_too_few_cases():
    """Regression, found by running the harness on 300 real DDXPlus cases.

    Unprotected, the fitter returns a threshold retaining **one or two** cases and
    reports the risk measured on those — a number that is pure noise and that
    missed the target by a factor of two on held-out data. The floor forces it to
    report a risk it can actually measure, even though that number looks worse.
    """
    records = _compressed_records(300, seed=7)

    _, unprotected_risk, unprotected_coverage = fit_margin_threshold(
        records, 0.10, min_kept=1
    )
    _, floored_risk, floored_coverage = fit_margin_threshold(records, 0.10, min_kept=60)

    assert unprotected_coverage * len(records) < 10, "expected the degenerate fit"
    assert floored_coverage * len(records) >= 60
    assert floored_risk < unprotected_risk, "the honest estimate should be measurable"


def test_floor_also_guards_the_apparently_successful_fit():
    """The more dangerous half of the same bug.

    When the risk target *is* reachable at a tiny coverage, the unprotected fitter
    returns a threshold keeping a single case and reports risk 0.000 — which reads
    as a flawless fit rather than as a failure. The floor replaces that with a
    worse-looking but measurable number.
    """
    records = _compressed_records(300, seed=9, noise=0.15)

    _, unprotected_risk, unprotected_coverage = fit_margin_threshold(records, 0.30, min_kept=1)
    _, floored_risk, floored_coverage = fit_margin_threshold(records, 0.30, min_kept=60)

    assert unprotected_coverage * len(records) < 5
    assert unprotected_risk < 0.01, "expected the flattering, meaningless estimate"
    assert floored_coverage * len(records) >= 60
    assert floored_risk > unprotected_risk


def test_min_kept_never_demands_more_cases_than_exist():
    """A tiny calibration set must still yield a threshold rather than crash."""
    records = _records(8, seed=22)
    margin, risk, coverage = fit_margin_threshold(records, 0.2, min_kept=100)
    assert 0.0 <= margin <= 1.0
    assert coverage > 0.0


def test_unreachable_target_reports_the_risk_actually_achieved():
    """Returning a threshold that silently misses the target would be the one
    failure mode a safety parameter must not have."""
    records = _records(300, seed=4)
    margin, risk, coverage = fit_margin_threshold(records, 1e-9)

    assert 0.0 <= margin <= 1.0
    assert not math.isnan(risk)
    achieved, _ = selective_risk(records, margin)
    assert risk == pytest.approx(achieved)
