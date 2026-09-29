"""A higher accuracy is not a demonstrated difference.

The held-out campaign put the engine at 0.969 top-1 against 0.844 for
`single_prompt`, and that gap does not survive a significance test: at n=32 the
paired comparison cannot reach p<0.05 under *any* discordance pattern
compatible with those totals, because b-c is fixed at 4 and the most favourable
split (b=4, c=0) gives p=0.125. The number was about to be written into a report
as a win.

These tests pin the two instruments that prevent that, and the arithmetic of
the specific case that motivated them.
"""

from __future__ import annotations

import pytest

from eval.metrics import (
    EvalRecord,
    mcnemar_exact,
    paired_top1_comparison,
    summarise,
    wilson_interval,
)


def _record(case_id: str, correct: bool, gold: str = "Heart failure") -> EvalRecord:
    return EvalRecord(
        case_id=case_id,
        presentation="dyspnea",
        ranked=[gold if correct else "Pulmonary embolism"],
        confidences={(gold if correct else "Pulmonary embolism"): 0.8},
        gold_cause=gold,
        gold_differential=[gold],
    )


# --------------------------------------------------------------------------- #
# Wilson interval                                                              #
# --------------------------------------------------------------------------- #
def test_wilson_brackets_the_point_estimate():
    low, high = wilson_interval(31, 32)
    assert low < 31 / 32 < high


@pytest.mark.parametrize(
    ("k", "n", "low", "high"),
    [
        (31, 32, 0.842554, 0.994462),   # the holdout engine result
        (27, 32, 0.682455, 0.931357),   # single_prompt on the same cases
        (50, 100, 0.403830, 0.596170),  # symmetric case, checked by hand
        (1, 2, 0.094529, 0.905471),     # tiny n, where Wald is nonsense
    ],
)
def test_wilson_matches_the_published_formula(k, n, low, high):
    """Pinned to values computed from the closed form, not to the code's output.

    An earlier version of this file only asserted that the interval bracketed the
    estimate and stayed inside [0, 1] -- which a plain Wald half-width also
    satisfies at these counts. That test passed against a formula it was written
    to reject, so it was testing nothing.
    """
    got_low, got_high = wilson_interval(k, n)
    assert got_low == pytest.approx(low, abs=1e-6)
    assert got_high == pytest.approx(high, abs=1e-6)


def test_wilson_is_asymmetric_near_the_ceiling():
    """The property Wald lacks: at 31/32 the interval must reach further down
    than up, because there is almost no room above."""
    low, high = wilson_interval(31, 32)
    point = 31 / 32
    assert (point - low) > (high - point)
    assert high <= 1.0


def test_a_small_sample_gives_a_wide_interval():
    """The whole point. 0.969 on 32 cases is not 0.969 on 320."""
    narrow = wilson_interval(310, 320)
    wide = wilson_interval(31, 32)
    assert (wide[1] - wide[0]) > (narrow[1] - narrow[0])


def test_an_empty_sample_does_not_raise():
    assert wilson_interval(0, 0) == (0.0, 0.0)


# --------------------------------------------------------------------------- #
# McNemar                                                                      #
# --------------------------------------------------------------------------- #
def test_no_disagreement_is_no_evidence():
    assert mcnemar_exact(0, 0) == 1.0


def test_symmetric_in_its_arguments():
    """Which runner is named first must not change the p-value."""
    assert mcnemar_exact(7, 2) == mcnemar_exact(2, 7)


@pytest.mark.parametrize(("b", "c", "expected"), [(4, 0, 0.125), (6, 0, 0.03125), (5, 0, 0.0625)])
def test_exact_values(b, c, expected):
    """Checked against the closed form 2 * 0.5**n, not against the code."""
    assert mcnemar_exact(b, c) == pytest.approx(expected)


def test_the_holdout_gap_is_not_significant():
    """The finding this module exists for, in the form it must be reported.

    rca 31/32 against single_prompt 27/32 fixes b-c at 4; the most favourable
    compatible split is b=4, c=0.
    """
    assert mcnemar_exact(4, 0) > 0.05, "a gap that cannot reach significance was read as a win"


# --------------------------------------------------------------------------- #
# Pairing                                                                      #
# --------------------------------------------------------------------------- #
def test_only_disagreements_count():
    """Cases both runners get right carry no information about which is better;
    a test that counted them would dilute the very signal it looks for."""
    a = [_record("1", True), _record("2", True), _record("3", True)]
    b = [_record("1", True), _record("2", True), _record("3", False)]

    comp = paired_top1_comparison(a, b)
    assert comp["a_only"] == 1
    assert comp["b_only"] == 0
    assert comp["n_paired"] == 3


def test_cases_are_matched_by_id_not_by_position():
    """Unpaired ordering silently compares one runner's case to another's."""
    a = [_record("1", True), _record("2", False)]
    b = [_record("2", False), _record("1", True)]

    comp = paired_top1_comparison(a, b)
    assert comp["a_only"] == 0 and comp["b_only"] == 0
    assert comp["p_value"] == 1.0


def test_only_shared_cases_are_compared():
    """One runner crashing on a case must not count as the other winning it."""
    a = [_record("1", True), _record("2", True)]
    b = [_record("1", True)]

    comp = paired_top1_comparison(a, b)
    assert comp["n_paired"] == 1
    assert comp["a_only"] == 0


# --------------------------------------------------------------------------- #
# The summary carries the width                                                #
# --------------------------------------------------------------------------- #
def test_summarise_reports_the_interval_beside_the_accuracy():
    records = [_record(str(i), i > 0) for i in range(32)]  # 31/32
    summary = summarise(records)

    assert summary["top_1_ci_low"] < summary["top_1_accuracy"] <= summary["top_1_ci_high"]
    assert summary["top_1_ci_low"] < 0.95, "the interval is implausibly tight for n=32"
