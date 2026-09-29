"""Supplying a result counts as answering.

The consultation reports "after N answer(s) from you", and badges the same N
during the encounter. Both read one counter, and `add_lab` was not touching it,
so a consultation driven entirely by entering results reported that the
clinician had answered nothing. Found by running a real case through the app:
ferritin was supplied, the engine committed on it, and the result still said
zero.

The app is driven through its own widgets here rather than by calling its
functions, because calling them outside `AppTest`'s runtime touches a different
session state and would pass while the app stayed broken. The engine is stubbed,
so none of this spends a request.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from rca.schemas import Evidence, Hypothesis, PatientCase, RankedDifferential

APP = str(Path(__file__).resolve().parent.parent / "demo" / "app.py")


def _abstaining(case: PatientCase) -> RankedDifferential:
    """Abstains, and names a finding that would change its mind -- which is where
    `next_question` takes the question it asks from."""
    return RankedDifferential(
        case_id=case.case_id,
        presentation=case.presentation,
        hypotheses=[Hypothesis(cause="Iron-deficiency anaemia", raw_score=0.2,
                               calibrated_confidence=0.2)],
        abstained=True,
        escalation_reason="not enough grounded evidence",
        reasoning_trace=["input: stub", "abstain_gate: abstained=True"],
    )


@pytest.fixture
def consulting(monkeypatch) -> AppTest:
    """An app that has been given a case and is mid-consultation."""
    import rca.pipeline

    monkeypatch.setattr(rca.pipeline, "run_rca", _abstaining)

    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.text_area[0].set_value("Three months of worsening fatigue.")
    at.button[0].click().run()          # Start the consultation

    assert at.session_state["phase"] == "consult", "did not reach the consultation"
    assert at.session_state["turns"] == 0
    return at


def _add_result(at: AppTest, name: str, value: float) -> AppTest:
    """Fill the "Add a result" form and submit it."""
    at.text_input[0].set_value(name)     # Test
    at.number_input[0].set_value(value)  # Value

    # By label, not by position: "Start over" and "Decide now" are rendered after
    # the form, so indexing from either end picks a button that resets or ends
    # the consultation, and the test passes for the wrong reason.
    submit = [b for b in at.button if b.label == "Add"]
    assert submit, [b.label for b in at.button]
    submit[0].click().run()
    return at


def test_adding_a_result_counts_as_an_answer(consulting: AppTest):
    """The bug: it did not, so a consultation driven by entering results
    reported "after 0 answers from you"."""
    _add_result(consulting, "ferritin", 6.0)

    assert consulting.session_state["turns"] == 1


def test_adding_a_result_reaches_the_ontology_not_just_the_transcript(consulting: AppTest):
    """A value typed as prose reaches the model only. Entered as a result it must
    land in `case.labs`, which is what the causal ontology is keyed on."""
    _add_result(consulting, "ferritin", 6.0)

    case: PatientCase = consulting.session_state["case"]

    assert [lab.name for lab in case.labs] == ["ferritin"]
    assert case.labs[-1].value == 6.0


def test_a_result_with_spaces_in_its_name_is_normalised(consulting: AppTest):
    """The ontology keys on `urine_sodium`; a clinician types "urine sodium"."""
    _add_result(consulting, "Urine Sodium", 45.0)

    assert consulting.session_state["case"].labs[-1].name == "urine_sodium"


# --------------------------------------------------------------------------- #
# The result page                                                              #
# --------------------------------------------------------------------------- #
def _committed(case: PatientCase) -> RankedDifferential:
    supporting = Evidence(
        text="Ferritin 6.0 ng/mL confirms iron deficiency.", weight=0.95,
        polarity="supports", citation="Wikipedia -- Iron-deficiency anemia [https://example/a]",
    )
    contradicting = Evidence(
        text="A very low ferritin argues against anaemia of chronic disease.",
        weight=0.70, polarity="contradicts", citation="StatPearls [https://example/b]",
    )
    return RankedDifferential(
        case_id=case.case_id, presentation=case.presentation,
        hypotheses=[
            Hypothesis(cause="Iron-deficiency anaemia", raw_score=0.8,
                       calibrated_confidence=0.41, supporting=[supporting]),
            Hypothesis(cause="Anaemia of chronic disease", raw_score=0.1,
                       calibrated_confidence=0.05, contradicting=[contradicting]),
        ],
        abstained=False,
        reasoning_trace=["input: stub", "abstain_gate: abstained=False"],
    )


def test_the_result_leads_with_the_cause_and_its_figures(monkeypatch):
    """The result page is the one a clinician reads. It has to name the cause as
    a headline and show what the number rests on -- how many causes were weighed
    and how many citations were produced -- not just a bare percentage."""
    import rca.pipeline

    monkeypatch.setattr(rca.pipeline, "run_rca", _committed)

    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.text_area[0].set_value("Three months of worsening fatigue.")
    at.button[0].click().run()

    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["phase"] == "result"
    assert "Iron-deficiency anaemia" in [t.value for t in at.title]

    # First occurrence wins: "Confidence" is rendered again in each cause's rail,
    # and a plain dict comprehension would silently read the last cause's number
    # instead of the headline one.
    figures: dict[str, str] = {}
    for metric in at.metric:
        figures.setdefault(metric.label, metric.value)

    assert figures["Confidence"] == "41%"
    assert figures["Causes weighed"] == "2"
    assert figures["Citations"] == "2", "evidence across all hypotheses should be counted"
