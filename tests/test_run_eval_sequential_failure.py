"""The consultation protocol must not be able to destroy the static results.

It runs last inside `evaluate`, and the JSON report is written only after that
function returns — so an exception escaping the protocol discards every runner
result behind it, which on a real corpus is hours of model calls. The protocol is
the optional extra; the static evaluation is the deliverable.
"""

from __future__ import annotations

import eval.run_eval as run_eval
from eval.run_eval import evaluate, format_comparison
from rca.schemas import Hypothesis, LabValue, PatientCase, RankedDifferential


#: Distinct wordings on purpose. The harness splits by connected components of a
#: near-duplicate graph, so six copies of one sentence form a single cluster, land
#: wholly in calibration, and leave the test split empty — which looks exactly
#: like the data loss this test is meant to detect.
_PRESENTATIONS = [
    "Progressive exertional dyspnoea with orthopnoea for two weeks.",
    "Sudden pleuritic chest pain and breathlessness after a long flight.",
    "Three days of fever, productive cough and rising respiratory rate.",
    "Chronic morning wheeze in a lifelong smoker, worse this winter.",
    "Rapid deep breathing, vomiting, and a history of poor glycaemic control.",
    "Night-time breathlessness relieved by sitting upright, ankles swollen.",
]


def _case(case_id: str, index: int = 0) -> PatientCase:
    return PatientCase(
        case_id=case_id,
        presentation="dyspnea",
        hpi=_PRESENTATIONS[index % len(_PRESENTATIONS)],
        labs=[LabValue(name="bnp", value=850, unit="pg/mL", reference_low=0, reference_high=100)],
        gold_root_cause="Heart failure",
    )


def _runner(case: PatientCase) -> RankedDifferential:
    return RankedDifferential(
        case_id=case.case_id,
        presentation="dyspnea",
        hypotheses=[Hypothesis(cause="Heart failure", raw_score=0.8, calibrated_confidence=0.7)],
        abstained=False,
    )


def test_a_broken_consultation_protocol_does_not_discard_the_static_results(monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError("consultation blew up")

    monkeypatch.setattr(run_eval, "run_sequential", explode)
    cases = [_case(f"c{i}", i) for i in range(6)]

    result = evaluate(cases, {"rca": _runner}, seed=42, sequential=3)

    # Guard the guard: with an empty test split the summary would be empty for a
    # reason unrelated to the crash, and this test would pass by accident.
    assert result["split"]["test"], "test split empty — fixture collapsed into one cluster"
    # The part that cost the model calls survived.
    assert result["runners"]["rca"]["summary"], "static results were lost"
    # And the failure is recorded rather than swallowed.
    assert "consultation blew up" in result["sequential"]["error"]


def test_a_failed_protocol_is_reported_as_failed_not_as_skipped():
    """"not run" and "crashed" are different facts. Printing the skip message for
    a crash tells the reader a deliberate omission happened instead of a bug."""
    text = format_comparison({
        "n_cases": 6,
        "seed": 42,
        "alpha": 0.1,
        "split": {"calibration": ["a"], "test": ["b"]},
        "model": {"provider": "google", "model": "gemini-3.5-flash-lite", "is_mandated": False},
        "runners": {},
        "gate": {},
        "sequential": {"n": 0, "error": "RuntimeError: consultation blew up"},
    })

    assert "FAILED -- RuntimeError: consultation blew up" in text
    assert "not run (--sequential 0)" not in text
