"""AgentClinic integration -- sequential consultation instead of a handed-over case.

WHAT THE AUDIT FOUND (2026-09-03)
==================================
AgentClinic's MedQA scenario set holds 107 OSCE cases spanning all of medicine.
Matched against this engine's scope -- 3 presentations, 17 root causes -- **2 are
usable** (an asthma case and a pneumonia case, both dyspnoea). A third apparent
match, "Intraventricular Hemorrhage", is a neonatal brain bleed and not a cause of
anaemia from blood loss.

So the scenario set cannot serve as an evaluation corpus here, for the same reason
DDXPlus could not: a general benchmark against a deliberately narrow engine.

WHAT IS ADOPTED INSTEAD
=======================
AgentClinic's *contribution* is not its cases but its **protocol**: an OSCE-style
consultation in which the doctor must ask for information rather than being handed
a complete picture, and is scored on reaching the diagnosis through that dialogue.
That protocol applies to any case, and this module implements it over the corpora
the engine actually has -- DDXPlus, synthetic vignettes, clinician-curated cases --
while still running the two genuine AgentClinic scenarios so the integration with
the published benchmark is demonstrated rather than claimed.

This is a documented deviation, and it should be presented as one.

Why this engine fits the protocol unusually well
------------------------------------------------
A sequential consultation needs the doctor to know *when it does not know* and
*what to ask next*. Both already exist here and are used rather than reimplemented:

- the **abstention gate** decides whether the current picture is enough to commit;
- **verbalized confidence** already elicits "what would most change my assessment",
  and that answer becomes the next question.

So the consultation loop is thin: it runs the engine, and when the engine defers it
asks the patient actor for precisely the finding the engine said it needed.

What the sequential score measures that the static one does not
---------------------------------------------------------------
Static mode hands over everything and scores the differential. Sequential mode
scores the *consultation*: how many questions were needed, whether the engine
converged at all, and whether it stopped asking when it had enough. An engine that
reaches the right answer only after being told everything is not the same as one
that knows what to ask for -- and only the second is clinically useful.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rca.schemas import LabValue, PatientCase, RankedDifferential

MEDQA_URL = (
    "https://raw.githubusercontent.com/samuelschmidgall/AgentClinic/main/agentclinic_medqa.jsonl"
)

# AgentClinic diagnoses are free text; these map the ones that fall inside this
# engine's scope onto ontology causes. Deliberately conservative: a loose pattern
# admits scenarios the engine cannot possibly answer and depresses every metric
# for a reason that has nothing to do with the engine.
DIAGNOSIS_PATTERNS: dict[str, str] = {
    "Heart failure": r"heart failure|cardiac failure|pulmonary o?edema",
    "Pulmonary embolism": r"pulmonary embol",
    "COPD / asthma exacerbation": r"\bcopd\b|chronic obstructive pulmonary|asthma",
    "Pneumonia / infection": r"pneumonia",
    "Iron-deficiency anaemia": r"iron[- ]deficien",
    "Anaemia of chronic disease / inflammation": r"anemia of chronic",
    "B12 / folate deficiency": r"b12|cobalamin|pernicious|folate deficien",
    "Haemolytic anaemia": r"h(a)?emolytic an(a)?emia",
    "Bone marrow failure / infiltration": r"aplastic an(a)?emia|myelophthis",
    "SIADH": r"siadh|inappropriate antidiuretic",
    "Endocrine (hypothyroidism / adrenal insufficiency)": r"hypothyroid|adrenal insufficien|addison",
    "Metabolic (acidosis, etc.)": r"metabolic acidosis|ketoacidosis",
}

PRESENTATION_OF: dict[str, str] = {
    "Heart failure": "dyspnea",
    "Pulmonary embolism": "dyspnea",
    "COPD / asthma exacerbation": "dyspnea",
    "Pneumonia / infection": "dyspnea",
    "Metabolic (acidosis, etc.)": "dyspnea",
    "Iron-deficiency anaemia": "anaemia",
    "Anaemia of chronic disease / inflammation": "anaemia",
    "B12 / folate deficiency": "anaemia",
    "Haemolytic anaemia": "anaemia",
    "Bone marrow failure / infiltration": "anaemia",
    "SIADH": "hyponatremia",
    "Endocrine (hypothyroidism / adrenal insufficiency)": "hyponatremia",
}


# --------------------------------------------------------------------------- #
# Scenario loading                                                             #
# --------------------------------------------------------------------------- #
def load_scenarios(path: Path | str) -> list[dict[str, Any]]:
    """Read the AgentClinic JSONL, returning the OSCE examination blocks."""
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line)["OSCE_Examination"] for line in handle if line.strip()]


def map_diagnosis(diagnosis: str) -> str | None:
    """The ontology cause this AgentClinic diagnosis corresponds to, if any."""
    for cause, pattern in DIAGNOSIS_PATTERNS.items():
        if re.search(pattern, diagnosis, re.I):
            return cause
    return None


def in_scope(scenarios: list[dict[str, Any]]) -> list[tuple[dict[str, Any], str]]:
    """(scenario, mapped cause) for the scenarios this engine can answer."""
    matched = []
    for scenario in scenarios:
        cause = map_diagnosis(scenario.get("Correct_Diagnosis", ""))
        if cause:
            matched.append((scenario, cause))
    return matched


def _flatten(node: Any, prefix: str = "") -> list[str]:
    """AgentClinic nests findings arbitrarily deep; flatten to 'path: value'."""
    if isinstance(node, dict):
        out: list[str] = []
        for key, value in node.items():
            label = f"{prefix} {key}".strip().replace("_", " ")
            out.extend(_flatten(value, label))
        return out
    return [f"{prefix}: {node}"] if prefix else [str(node)]


_NUMERIC = re.compile(r"^\s*([\d.]+)\s*([a-zA-Z/%°]+)?")


def _as_lab(label: str, value: str) -> LabValue | None:
    """Turn 'Serum Sodium: 122 mmol/L' into a LabValue when it is numeric.

    Non-numeric results ("Present (elevated)", "Normal") stay in the narrative:
    inventing a number for them would fabricate data the scenario never gave.
    """
    match = _NUMERIC.match(str(value))
    if not match:
        return None
    return LabValue(
        name=re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_"),
        value=float(match.group(1)),
        unit=match.group(2),
    )


def scenario_to_case(scenario: dict[str, Any], cause: str, index: int = 0) -> PatientCase:
    """Convert a scenario into a PatientCase with everything revealed (static mode)."""
    actor = scenario.get("Patient_Actor", {})
    presentation = PRESENTATION_OF.get(cause, "dyspnea")

    narrative = [str(actor.get("History", ""))]
    narrative += _flatten(scenario.get("Physical_Examination_Findings", {}))

    labs: list[LabValue] = []
    for line in _flatten(scenario.get("Test_Results", {})):
        label, _, value = line.rpartition(":")
        lab = _as_lab(label.strip(), value.strip())
        if lab:
            labs.append(lab)
        else:
            narrative.append(line)

    return PatientCase(
        case_id=f"agentclinic_{index}",
        presentation=presentation,
        demographics={"description": str(actor.get("Demographics", ""))},
        hpi=" ".join(part for part in narrative if part).strip(),
        pmh=[str(actor.get("Past_Medical_History", ""))] if actor.get("Past_Medical_History") else [],
        labs=labs,
        gold_root_cause=cause,
        provenance="agentclinic:medqa",
    )


# --------------------------------------------------------------------------- #
# Patient actor                                                                #
# --------------------------------------------------------------------------- #
ACTOR_SYSTEM = """You are a patient in a clinical examination. You have a full record of your own
case, but you are NOT a doctor and you do not volunteer a diagnosis.

Rules:
- Answer ONLY what the doctor asks. Never offer information that was not requested.
- Answer from the record. Never invent a finding the record does not contain -- not
  even a reassuring one. A fabricated negative is as damaging as a fabricated positive.
- Report investigations as numbers with units when the record gives them.
- When the record does not answer the question, say so in the register of the question,
  and do not answer it either way:
  - a test or measurement -> "That has not been assessed."
  - a symptom, habit, or part of your history -> "Nobody has asked me about that."
- If the doctor asks something only a clinician could answer -- which test to order, what
  the diagnosis is, what would confirm it -- say you would not know, you are the patient.
- Keep answers to one or two sentences, in plain language.
"""


@dataclass
class PatientActor:
    """An LLM playing the patient, answering only what is asked.

    Holds the complete case and reveals it a question at a time -- the mechanism
    that makes the consultation a test of information-gathering rather than of
    reading comprehension.
    """

    full_case: PatientCase
    asked: list[str] = field(default_factory=list)

    def _record(self) -> str:
        from rca.agent.nodes import render_case

        return render_case(self.full_case)

    def answer(self, question: str) -> str:
        from rca.llm import client

        self.asked.append(question)
        return client.complete(
            ACTOR_SYSTEM,
            f"Your record:\n{self._record()}\n\nThe doctor asks: {question}",
            max_tokens=400,
        ).strip()


# --------------------------------------------------------------------------- #
# Consultation                                                                 #
# --------------------------------------------------------------------------- #
@dataclass
class Consultation:
    """The transcript and outcome of one sequential consultation."""

    case_id: str
    turns: int
    differential: RankedDifferential
    transcript: list[tuple[str, str]] = field(default_factory=list)
    converged: bool = False  # committed rather than running out of turns
    # Why the loop ended: committed | budget | repeated | no_question. `converged`
    # alone collapses three different failures into one bit, and they are not the
    # same finding about the engine: spending the whole budget still asking is an
    # engine that will not settle, while repeating itself or having nothing to ask
    # is an engine that has stopped being able to make progress at all.
    stop_reason: str = "committed"

    @property
    def top(self) -> str | None:
        return self.differential.top.cause if self.differential.top else None

    def correct(self, gold: str) -> bool:
        return self.top == gold


def opening_case(full: PatientCase) -> PatientCase:
    """What the doctor sees before asking anything: the presenting complaint only.

    Labs are withheld -- being handed the discriminating investigation up front is
    exactly what the sequential protocol exists to prevent.
    """
    return full.model_copy(
        update={
            "case_id": f"{full.case_id}_opening",
            "labs": [],
            "hpi": full.hpi.split(".")[0] + "." if full.hpi else "",
            "gold_root_cause": full.gold_root_cause,
        }
    )


def next_question(differential: RankedDifferential) -> str | None:
    """The question to ask next, taken from the engine's own stated uncertainty.

    `verbalized.py` elicits two things per hypothesis: the finding that would most
    change the assessment, and the question to put to the patient to get at it.
    Both reach the trace. Re-deriving a question here would ignore the reasoning
    the engine actually did, so the engine's own wording is passed through.

    The patient-directed question is preferred because the caveat is written for a
    clinician and is frequently unaskable -- "a high fractional excretion of uric
    acid that normalizes with volume resuscitation" is a reasonable thing to want
    and an impossible thing to ask a patient, and the actor rightly declines it.
    The caveat is still used when no question was elicited, since a caveat naming a
    plain finding ("a urine sodium below 20 mmol/L") does work as one.

    The last fallback fires when nothing survived grounding, so nothing was
    elicited at all. It used to ask which investigation would settle the diagnosis
    -- again a clinician's question: the patient declined, the differential did not
    move, and the next turn asked it again. Ask for what a patient can supply.
    """
    for prefix in ("ask the patient about", "would change my mind on"):
        for line in reversed(differential.reasoning_trace):
            if prefix in line:
                _, _, text = line.partition(":")
                if text.strip():
                    return text.strip()
    if differential.escalation_reason:
        # Deliberately not named after the leading cause: when this fires there is
        # usually no leading cause, and telling a patient which diagnosis is
        # suspected invites the actor to tailor what it reports.
        return "What tests or investigations have you had, and what did they show?"
    return None


def consult(
    full_case: PatientCase,
    *,
    max_turns: int = 4,
    runner=None,
) -> Consultation:
    """Run an OSCE-style consultation: ask, learn, re-reason, until committed.

    The loop stops when the abstention gate commits -- the engine deciding it has
    enough -- or when the turn budget runs out. Running out is recorded as
    `converged=False` rather than being smoothed over: an engine that never stops
    asking has failed the consultation even if its final answer is right.

    It also stops when the engine repeats itself. `next_question` reads the
    differential, so a differential that did not move regenerates the identical
    question; asking it again cannot add information, it only spends the budget.
    Measured before this guard: four turns on one question, all four answered
    "that has not been assessed".
    """
    from rca.pipeline import run_rca

    runner = runner or run_rca
    actor = PatientActor(full_case)
    known = opening_case(full_case)
    transcript: list[tuple[str, str]] = []

    differential = runner(known)
    turns = 0
    stop_reason: str | None = None

    while differential.abstained and turns < max_turns:
        question = next_question(differential)
        if question is None:
            stop_reason = "no_question"
            break
        if question in {asked for asked, _ in transcript}:
            stop_reason = "repeated"
            break
        answer = actor.answer(question)
        transcript.append((question, answer))
        turns += 1

        known = known.model_copy(
            update={
                "case_id": f"{full_case.case_id}_turn{turns}",
                "hpi": f"{known.hpi}\nDoctor asked: {question}\nPatient: {answer}",
            }
        )
        differential = runner(known)

    if stop_reason is None:
        stop_reason = "budget" if differential.abstained else "committed"

    return Consultation(
        case_id=full_case.case_id,
        turns=turns,
        differential=differential,
        transcript=transcript,
        converged=not differential.abstained,
        stop_reason=stop_reason,
    )


def summarise(consultations: list[Consultation], gold: dict[str, str]) -> dict[str, float | int]:
    """Consultation-level metrics, distinct from the static differential metrics."""
    if not consultations:
        return {"n": 0}

    converged = [c for c in consultations if c.converged]
    correct = [c for c in consultations if c.correct(gold.get(c.case_id, ""))]

    return {
        "n": len(consultations),
        "converged": len(converged) / len(consultations),
        "accuracy": len(correct) / len(consultations),
        # Accuracy among consultations that actually finished: an engine that
        # never commits scores 0 here rather than hiding behind a lucky ranking.
        "accuracy_when_committed": (
            sum(1 for c in converged if c.correct(gold.get(c.case_id, ""))) / len(converged)
            if converged
            else 0.0
        ),
        "mean_questions": sum(c.turns for c in consultations) / len(consultations),
    }
