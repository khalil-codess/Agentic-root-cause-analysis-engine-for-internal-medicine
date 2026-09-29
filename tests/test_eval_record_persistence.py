"""An evaluation must keep its per-case predictions, not only the summary.

A run that stores only aggregates cannot answer a question it was not asked at
the time. Re-tuning a temperature, running a paired significance test between
runners, breaking errors down by presentation -- all of them need the individual
predictions, and without them the only way to get an answer is to execute every
case again.

That is not hypothetical: the holdout campaign's report held nothing but
aggregates, and the follow-up analysis had to be abandoned when the model's
daily quota ran out. These tests pin the records into the report so a single
metered run answers offline questions afterwards.

Nothing here touches a model: every runner is a stub.
"""

from __future__ import annotations

import json

import pytest

from eval.run_eval import evaluate
from rca.schemas import Hypothesis, PatientCase, RankedDifferential

CAUSES = ["Heart failure", "Pulmonary embolism", "Pneumonia / infection"]


def _cases(n: int = 24) -> list[PatientCase]:
    """Distinct enough that the duplicate detector keeps them apart."""
    return [
        PatientCase(
            case_id=f"c{i}",
            presentation="dyspnea",
            hpi=f"Case {i}: {'orthopnoea' if i % 2 else 'pleuritic pain'} for {i} days, "
                f"onset {'sudden' if i % 3 else 'gradual'}, severity {i % 7}.",
            gold_root_cause=CAUSES[i % len(CAUSES)],
            gold_differential=[CAUSES[i % len(CAUSES)]],
        )
        for i in range(n)
    ]


def _stub_runner(case: PatientCase) -> RankedDifferential:
    """Always right, with a fixed confidence -- the content is irrelevant here,
    only that it survives into the report."""
    return RankedDifferential(
        case_id=case.case_id,
        presentation=case.presentation,
        hypotheses=[
            Hypothesis(cause=case.gold_root_cause, raw_score=0.9, calibrated_confidence=0.8),
            Hypothesis(cause="Pulmonary embolism", raw_score=0.3, calibrated_confidence=0.2),
        ],
        abstained=False,
    )


@pytest.fixture
def report():
    return evaluate(
        _cases(),
        {"stub": _stub_runner},
        alpha=0.1,
        target_risk=0.2,
        seed=42,
        duplicate_threshold=0.85,
    )


def test_test_records_are_persisted(report):
    records = report["runners"]["stub"]["test_records"]
    assert records, "the report kept no per-case predictions"
    assert len(records) == len(report["split"]["test"])


def test_calibration_records_are_persisted(report):
    """Tuning must be done on the calibration half. Without these records that is
    impossible offline, and tuning on the test half is the leak the harness
    exists to prevent."""
    records = report["runners"]["stub"]["calibration_records"]
    assert records
    assert len(records) == len(report["split"]["calibration"])


def test_a_record_carries_what_offline_analysis_needs(report):
    record = report["runners"]["stub"]["test_records"][0]
    for field in ("case_id", "presentation", "ranked", "confidences",
                  "gold_cause", "abstained"):
        assert field in record, f"records cannot support offline analysis without {field!r}"
    assert record["ranked"], "the ranking was dropped"
    assert record["confidences"], "the confidences were dropped -- no recalibration is possible"


def test_records_identify_the_cases_the_split_assigned(report):
    """A record that cannot be traced to its case is useless for error analysis."""
    ids = {r["case_id"] for r in report["runners"]["stub"]["test_records"]}
    assert ids == set(report["split"]["test"])


def test_the_report_is_json_serialisable(report):
    """It is written to disk; a dataclass left unconverted fails only at the very
    end of a metered run, after the quota has been spent."""
    round_tripped = json.loads(json.dumps(report))
    assert round_tripped["runners"]["stub"]["test_records"]
