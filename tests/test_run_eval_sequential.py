"""Tests for the AgentClinic consultation protocol's wiring into the harness.

The protocol itself is tested in `test_agentclinic.py`. What is pinned here is
the harness contract around it: that it is opt-in and costed, that skipping it is
stated in the report instead of leaving a silent gap, and that one failing
consultation does not take the whole evaluation down with it.

Every test stubs `consult`, so none of this touches a model.
"""

from __future__ import annotations

import pytest

import eval.agentclinic_adapter as adapter
from eval.run_eval import format_comparison, run_sequential
from rca.schemas import Hypothesis, LabValue, PatientCase, RankedDifferential


def _case(case_id: str, gold: str = "Heart failure") -> PatientCase:
    return PatientCase(
        case_id=case_id,
        presentation="dyspnea",
        hpi="Progressive exertional dyspnoea with orthopnoea.",
        labs=[LabValue(name="bnp", value=850, unit="pg/mL", reference_low=0, reference_high=100)],
        gold_root_cause=gold,
    )


def _differential(case_id: str, cause: str = "Heart failure") -> RankedDifferential:
    return RankedDifferential(
        case_id=case_id,
        presentation="dyspnea",
        hypotheses=[Hypothesis(cause=cause, raw_score=0.7, calibrated_confidence=0.6)],
        abstained=False,
    )


@pytest.fixture
def stub_consult(monkeypatch):
    """Replace `consult` with a recorder, and report which cases it was given."""
    seen: list[str] = []

    def fake(case, *, max_turns=4, runner=None):
        seen.append(case.case_id)
        return adapter.Consultation(
            case_id=case.case_id,
            turns=2,
            differential=_differential(case.case_id),
            transcript=[("What tests have you had?", "A chest X-ray.")],
            converged=True,
            stop_reason="committed",
        )

    monkeypatch.setattr(adapter, "consult", fake)
    return seen


# --------------------------------------------------------------------------- #
# Cost control                                                                 #
# --------------------------------------------------------------------------- #
def test_the_limit_caps_how_many_consultations_are_paid_for(stub_consult):
    """One consultation costs up to five engine runs. A limit that did not bind
    would turn a 30-case test split into 150 model runs without warning."""
    cases = [_case(f"c{i}") for i in range(10)]

    summary = run_sequential(cases, runner=lambda c: _differential(c.case_id), limit=3)

    assert stub_consult == ["c0", "c1", "c2"]
    assert summary["n"] == 3


def test_a_limit_of_zero_means_no_cap_not_no_cases(stub_consult):
    """`--limit 0` means "all" everywhere else in this harness; the consultation
    cap follows the same convention. Deciding *whether* to run is the caller's."""
    cases = [_case(f"c{i}") for i in range(4)]

    summary = run_sequential(cases, runner=lambda c: _differential(c.case_id), limit=0)

    assert summary["n"] == 4


def test_no_cases_reports_a_skip_rather_than_an_empty_score(stub_consult):
    summary = run_sequential([], runner=lambda c: _differential(c.case_id), limit=5)

    assert summary == {"n": 0, "skipped": True}
    assert stub_consult == []


# --------------------------------------------------------------------------- #
# Failure handling                                                             #
# --------------------------------------------------------------------------- #
def test_one_failed_consultation_is_recorded_not_fatal(monkeypatch):
    """A single provider hiccup must not discard the consultations that worked --
    the same policy the static runners already follow."""
    def flaky(case, *, max_turns=4, runner=None):
        if case.case_id == "c1":
            raise RuntimeError("provider exploded")
        return adapter.Consultation(
            case_id=case.case_id,
            turns=1,
            differential=_differential(case.case_id),
            transcript=[],
            converged=True,
            stop_reason="committed",
        )

    monkeypatch.setattr(adapter, "consult", flaky)
    cases = [_case("c0"), _case("c1"), _case("c2")]

    summary = run_sequential(cases, runner=lambda c: _differential(c.case_id), limit=0)

    assert summary["n"] == 2
    assert len(summary["failures"]) == 1
    assert "provider exploded" in summary["failures"][0]


# --------------------------------------------------------------------------- #
# Reporting                                                                    #
# --------------------------------------------------------------------------- #
def _report(sequential: dict) -> str:
    return format_comparison({
        "n_cases": 4,
        "seed": 42,
        "alpha": 0.1,
        "split": {"calibration": ["a", "b"], "test": ["c", "d"]},
        "model": {"provider": "google", "model": "gemini-3.6-flash", "is_mandated": False},
        "runners": {},
        "gate": {},
        "sequential": sequential,
    })


def test_a_skipped_protocol_is_stated_in_the_report():
    """A mandated component that produced nothing must say so. Omitting the
    section reads as though the protocol was run and scored zero."""
    assert "not run (--sequential 0)" in _report({"n": 0, "skipped": True})


def test_consultation_metrics_are_reported_apart_from_the_static_ones():
    """Reaching the right answer once handed everything is not the same as
    knowing what to ask for; merging the two would hide the difference."""
    text = _report({
        "n": 5,
        "converged": 0.8,
        "accuracy": 0.6,
        "accuracy_when_committed": 0.75,
        "mean_questions": 1.4,
        "max_turns": 4,
        "failures": [],
    })

    assert "AgentClinic consultation protocol (5 cases" in text
    assert "accuracy when committed          0.750" in text
    assert "mean questions asked             1.40" in text
