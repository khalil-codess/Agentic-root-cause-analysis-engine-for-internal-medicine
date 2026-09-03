"""Tests for the AgentClinic integration.

The consultation protocol is what is under test, not the benchmark's cases: the
audit found only 2 of its 107 scenarios fall inside this engine's clinical scope.
So these tests pin the protocol's integrity — that the doctor is not handed the
answer, that its questions come from its own stated uncertainty, and that failing
to converge is recorded rather than smoothed over.
"""

from __future__ import annotations

import pytest

from eval.agentclinic_adapter import (
    Consultation,
    PatientActor,
    consult,
    in_scope,
    map_diagnosis,
    next_question,
    opening_case,
    scenario_to_case,
    summarise,
)
from rca.schemas import Hypothesis, LabValue, PatientCase, RankedDifferential

SCENARIO = {
    "Correct_Diagnosis": "Asthma",
    "Patient_Actor": {
        "Demographics": "35-year-old female",
        "History": "One month of episodic cough. Worse at night and on climbing stairs.",
        "Past_Medical_History": "Childhood eczema",
    },
    "Physical_Examination_Findings": {
        "Chest": {"Auscultation": "Expiratory wheeze throughout"},
    },
    "Test_Results": {
        "Spirometry": {"FEV1_FVC_ratio": "65 %", "Reversibility": "Present after salbutamol"},
    },
}


@pytest.fixture
def full_case() -> PatientCase:
    return PatientCase(
        case_id="ac1",
        presentation="dyspnea",
        hpi="Progressive exertional dyspnoea. Orthopnoea and ankle swelling for two weeks.",
        labs=[LabValue(name="bnp", value=850, unit="pg/mL", reference_low=0, reference_high=100)],
        gold_root_cause="Heart failure",
    )


def _differential(*, abstained: bool, trace: list[str] | None = None) -> RankedDifferential:
    return RankedDifferential(
        case_id="ac1",
        presentation="dyspnea",
        hypotheses=[Hypothesis(cause="Heart failure", raw_score=0.5, calibrated_confidence=0.4)],
        abstained=abstained,
        escalation_reason="margin too small" if abstained else None,
        reasoning_trace=trace or [],
    )


# --------------------------------------------------------------------------- #
# Scope                                                                        #
# --------------------------------------------------------------------------- #
def test_only_scenarios_the_engine_can_answer_are_admitted():
    """Measured on the real file: 2 of 107 scenarios fall inside scope. Admitting
    the rest would depress every metric for a reason unrelated to the engine."""
    scenarios = [SCENARIO, {"Correct_Diagnosis": "Myasthenia gravis", "Patient_Actor": {}}]
    matched = in_scope(scenarios)

    assert len(matched) == 1
    assert matched[0][1] == "COPD / asthma exacerbation"


def test_a_neonatal_brain_bleed_is_not_anaemia_from_blood_loss():
    """Regression on a real false positive: a loose "haemorrhage" pattern matched
    "Intraventricular Hemorrhage", which is not a cause of anaemia."""
    assert map_diagnosis("Intraventricular Hemorrhage") is None


def test_unmapped_diagnoses_return_nothing_rather_than_a_guess():
    assert map_diagnosis("Scombroid food poisoning") is None


# --------------------------------------------------------------------------- #
# Conversion                                                                   #
# --------------------------------------------------------------------------- #
def test_numeric_results_become_labs_and_the_rest_stays_narrative():
    """"Present after salbutamol" has no number. Inventing one would fabricate data
    the scenario never gave."""
    case = scenario_to_case(SCENARIO, "COPD / asthma exacerbation")

    assert any(lab.name.endswith("fev1_fvc_ratio") and lab.value == 65 for lab in case.labs)
    assert "salbutamol" in case.hpi.lower()


def test_examination_findings_reach_the_narrative():
    case = scenario_to_case(SCENARIO, "COPD / asthma exacerbation")
    assert "wheeze" in case.hpi.lower()


def test_converted_cases_are_marked_as_benchmark_data():
    case = scenario_to_case(SCENARIO, "COPD / asthma exacerbation")
    assert case.provenance == "agentclinic:medqa"
    assert case.gold_root_cause == "COPD / asthma exacerbation"


# --------------------------------------------------------------------------- #
# The consultation protocol                                                    #
# --------------------------------------------------------------------------- #
def test_the_doctor_does_not_start_with_the_discriminating_investigation(full_case):
    """Being handed the BNP up front is exactly what the sequential protocol exists
    to prevent — it would test reading comprehension, not information-gathering."""
    opening = opening_case(full_case)

    assert opening.labs == []
    assert "orthopnoea" not in opening.hpi.lower()
    assert opening.gold_root_cause == full_case.gold_root_cause  # kept for scoring only


def test_the_next_question_comes_from_the_engines_own_uncertainty():
    """`verbalized.py` already elicits what would change the assessment. Deriving a
    question elsewhere would ignore the reasoning the engine actually did."""
    differential = _differential(
        abstained=True,
        trace=["  would change my mind on Heart failure: A BNP below 100 pg/mL."],
    )
    assert next_question(differential) == "A BNP below 100 pg/mL."


def test_the_patient_is_asked_the_question_written_for_them():
    """The caveat is written for a clinician and is often unaskable -- the measured
    failure was "a high fractional excretion of uric acid that normalizes with
    volume resuscitation", which the patient can only decline, leaving the
    differential unmoved and the next turn asking it again.

    `verbalized.py` elicits a patient-directed question alongside the caveat, and
    that is what the consultation must put to the patient.
    """
    differential = _differential(
        abstained=True,
        trace=[
            "  would change my mind on Heart failure: A high fractional excretion of urea.",
            "  ask the patient about Heart failure: Do you get short of breath lying flat?",
        ],
    )
    assert next_question(differential) == "Do you get short of breath lying flat?"


def test_a_question_is_still_asked_when_no_caveat_was_recorded():
    """The fallback fires when nothing survived grounding, so nothing was elicited.

    It used to ask which investigation would confirm the leading cause -- a question
    for a clinician, which the patient can only decline. It must ask for something
    the patient can actually supply, and must not name the suspected diagnosis:
    when this path fires there is usually no leading cause to name, and telling a
    patient which diagnosis is suspected invites the actor to tailor its answer.
    """
    question = next_question(_differential(abstained=True))

    assert question
    assert "Heart failure" not in question
    assert "what did they show" in question.lower()


def test_no_question_is_invented_once_the_engine_has_committed():
    assert next_question(_differential(abstained=False)) is None


def test_the_actor_is_asked_only_what_the_doctor_wanted(monkeypatch, full_case):
    from rca.llm import client

    seen = {}

    def capture(system, user, **kwargs):
        seen["user"] = user
        return "BNP was 850 pg/mL."

    monkeypatch.setattr(client, "complete", capture)
    actor = PatientActor(full_case)
    answer = actor.answer("What is the BNP?")

    assert "What is the BNP?" in seen["user"]
    assert actor.asked == ["What is the BNP?"]
    assert "850" in answer


def test_consultation_stops_as_soon_as_the_engine_commits(monkeypatch, full_case):
    from rca.llm import client

    monkeypatch.setattr(client, "complete", lambda *a, **k: "BNP 850 pg/mL.")
    calls = {"n": 0}

    def runner(case):
        calls["n"] += 1
        # Defers once, then commits when it has the answer.
        return _differential(
            abstained=calls["n"] == 1,
            trace=["  would change my mind on Heart failure: What is the BNP?"],
        )

    result = consult(full_case, max_turns=4, runner=runner)

    assert result.turns == 1, "must stop asking once it has enough"
    assert result.converged
    assert result.transcript[0][0] == "What is the BNP?"


def test_running_out_of_turns_is_recorded_not_smoothed_over(monkeypatch, full_case):
    """An engine that never stops asking has failed the consultation, even if its
    final ranking happens to be right.

    The questions have to differ turn to turn, or the repeat guard below ends the
    consultation first and this stops testing the budget at all.
    """
    from rca.llm import client

    monkeypatch.setattr(client, "complete", lambda *a, **k: "That has not been assessed.")
    asked = {"n": 0}

    def runner(case):
        asked["n"] += 1
        return _differential(
            abstained=True,
            trace=[f"  would change my mind on Heart failure: Question {asked['n']}?"],
        )

    result = consult(full_case, max_turns=2, runner=runner)

    assert result.turns == 2
    assert result.converged is False
    assert result.stop_reason == "budget"
    assert result.top == "Heart failure"  # right answer, failed consultation


def test_the_same_question_is_not_asked_twice(monkeypatch, full_case):
    """`next_question` reads the differential, so a differential that does not move
    regenerates the identical question. Re-asking it cannot add information -- it
    only spends the budget. Measured before the guard: four turns, one question,
    four "that has not been assessed".

    Stopping here is still a failed consultation, but a different failure from
    exhausting the budget, so it is recorded as its own reason rather than being
    folded into `converged=False`.
    """
    from rca.llm import client

    monkeypatch.setattr(client, "complete", lambda *a, **k: "That has not been assessed.")
    trace = ["  would change my mind on Heart failure: Anything at all?"]

    result = consult(
        full_case, max_turns=4, runner=lambda case: _differential(abstained=True, trace=trace)
    )

    assert result.turns == 1, "asking the identical question again cannot inform"
    assert result.converged is False
    assert result.stop_reason == "repeated"


def test_each_answer_is_carried_into_the_next_round(monkeypatch, full_case):
    from rca.llm import client

    monkeypatch.setattr(client, "complete", lambda *a, **k: "BNP 850 pg/mL.")
    seen: list[str] = []

    def runner(case):
        seen.append(case.hpi)
        return _differential(
            abstained=len(seen) < 2,
            trace=["  would change my mind on Heart failure: What is the BNP?"],
        )

    consult(full_case, max_turns=3, runner=runner)
    assert "850" in seen[-1], "the patient's answer must inform the next round"


# --------------------------------------------------------------------------- #
# Consultation metrics                                                         #
# --------------------------------------------------------------------------- #
def test_metrics_separate_converging_from_merely_being_right():
    """An engine that never commits scores 0 on accuracy_when_committed rather than
    hiding behind a lucky ranking."""
    never_commits = Consultation("a", 4, _differential(abstained=True), converged=False)
    commits = Consultation("b", 1, _differential(abstained=False), converged=True)
    gold = {"a": "Heart failure", "b": "Heart failure"}

    summary = summarise([never_commits, commits], gold)

    assert summary["accuracy"] == pytest.approx(1.0)  # both ranked it first
    assert summary["converged"] == pytest.approx(0.5)
    assert summary["accuracy_when_committed"] == pytest.approx(1.0)
    assert summary["mean_questions"] == pytest.approx(2.5)


def test_metrics_of_nothing_do_not_crash():
    assert summarise([], {})["n"] == 0
