"""Verbalized confidence — asking the model how sure it is.

The engine already produces a confidence, but it is a *derived* quantity: evidence
weights and ontology strengths pushed through a saturating aggregation. That says
how much evidence was found, not how much the reasoner believes. The two come
apart exactly where it matters — a differential built from plentiful but
non-discriminating evidence scores high and deserves not to.

So this module asks directly, and the two signals are combined rather than one
replacing the other.

Why elicited confidence is not simply trusted
---------------------------------------------
Verbalized confidence from language models is known to be poorly calibrated and
biased upward; it is a *signal*, not a probability. Three things follow, all
implemented here:

1. The model scores each hypothesis **on its own**, never as a distribution. Asking
   for numbers that sum to one invites it to spread mass to satisfy the
   constraint rather than to express belief.
2. It is asked to name what *would* change its mind. A confidence with no stated
   failure condition is a number with nothing behind it, and the answer is
   surfaced in the trace for the clinician to judge.
3. The elicited value is **blended** with the evidence-derived score, not
   substituted for it. `ELICITED_WEIGHT` is a free parameter to fit on the
   calibration set — measure the ECE of the blend against the ECE of either signal
   alone before believing any particular value.
"""

from __future__ import annotations

from typing import Any

from rca.schemas import Hypothesis, PatientCase

# How much the model's own confidence counts against the evidence-derived score.
# Below 0.5 on purpose: the derived score is auditable and the elicited one is not.
# Placeholder pending calibration — fit it, do not assert it.
ELICITED_WEIGHT = 0.35

CONFIDENCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "assessments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "cause": {"type": "string"},
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "would_change_my_mind": {"type": "string"},
                    "question_for_patient": {"type": "string"},
                },
                "required": [
                    "cause",
                    "confidence",
                    "would_change_my_mind",
                    "question_for_patient",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["assessments"],
    "additionalProperties": False,
}

SYSTEM = """You are a consultant physician stating how confident you are in each candidate diagnosis.

You are given a patient and a differential, each hypothesis with the evidence that
was found for and against it.

Rules:
- Score each cause INDEPENDENTLY, from 0 to 1. The values must NOT sum to 1: you
  are stating belief in each cause on its own, not dividing certainty between them.
- Judge only the evidence shown. Plentiful evidence that does not discriminate
  between causes should NOT produce high confidence.
- For each cause, state in one sentence the single finding or test result that
  would most change your assessment. If nothing would, say so plainly — that is
  itself informative.
- Then give the one question you would put to the PATIENT to get at it. The patient
  is not a clinician: they can describe symptoms, their history, their medicines,
  and report results they have been told, but they cannot tell you which test to
  order or interpret a fractional excretion. Ask in plain language, as you would at
  the bedside. If nothing could be learned by asking the patient, give an empty
  string rather than inventing a question they cannot answer.
"""


def render_evidence(hypothesis: Hypothesis) -> str:
    """The hypothesis and its evidence chain, as the clinician's view of it."""
    lines = [f"Cause: {hypothesis.cause} (evidence score {hypothesis.raw_score:.2f})"]
    if hypothesis.rationale:
        lines.append(f"  reasoning: {hypothesis.rationale}")
    for evidence in hypothesis.supporting:
        lines.append(f"  + [{evidence.weight:.2f}] {evidence.text}  ({evidence.citation})")
    for evidence in hypothesis.contradicting:
        lines.append(f"  - [{evidence.weight:.2f}] {evidence.text}  ({evidence.citation})")
    if not hypothesis.supporting and not hypothesis.contradicting:
        lines.append("  (no grounded evidence)")
    return "\n".join(lines)


def elicit(
    case: PatientCase, hypotheses: list[Hypothesis]
) -> tuple[dict[str, float], dict[str, str]]:
    """Ask the model for a confidence per hypothesis.

    Returns (confidence by cause, what-would-change-my-mind by cause, question to
    put to the patient by cause). Causes the model does not score are simply
    absent, and the caller falls back to the derived score for them rather than
    assuming zero.

    The caveat and the question are both kept because they serve different readers.
    The caveat is the clinician's audit handle -- it says what the reasoning turns
    on, in clinical terms. The question is what the sequential consultation can
    actually ask, and a caveat is usually unusable as one: "a high fractional
    excretion of uric acid that normalizes with volume resuscitation" is a sound
    thing to want and an impossible thing to ask a patient.
    """
    from rca.agent.nodes import render_case
    from rca.llm import client

    if not hypotheses:
        return {}, {}, {}

    user = (
        f"{render_case(case)}\n\n"
        "Differential with the evidence found for each hypothesis:\n\n"
        + "\n\n".join(render_evidence(h) for h in hypotheses)
    )
    payload = client.complete_json(SYSTEM, user, CONFIDENCE_SCHEMA)

    known = {h.cause for h in hypotheses}
    confidences: dict[str, float] = {}
    caveats: dict[str, str] = {}
    questions: dict[str, str] = {}
    for item in payload.get("assessments", []):
        cause = str(item.get("cause", "")).strip()
        if cause not in known:
            continue  # a cause that is not in the differential cannot be scored
        confidences[cause] = max(0.0, min(1.0, float(item.get("confidence", 0.0))))
        caveats[cause] = str(item.get("would_change_my_mind", "")).strip()
        questions[cause] = str(item.get("question_for_patient", "")).strip()
    return confidences, caveats, questions


def blend(
    derived: float,
    elicited: float | None,
    *,
    weight: float = ELICITED_WEIGHT,
    has_grounded_support: bool = True,
) -> float:
    """Combine the evidence-derived score with the model's own confidence.

    Two cases where the derived score stands alone:

    - The model declined to score this cause. A missing assessment is not evidence
      of low confidence.
    - The cause has **no grounded supporting evidence** — it was considered and
      refuted, or never substantiated. `scoring.py` makes contradiction
      multiplicative precisely so that it cannot be argued away; letting an
      unverifiable elicited number lift such a cause back above zero would undo
      that, and reinstate exactly the ungrounded belief the engine exists to
      suppress.
    """
    if elicited is None or not has_grounded_support:
        return derived
    return (1.0 - weight) * derived + weight * elicited


def apply(
    case: PatientCase,
    hypotheses: list[Hypothesis],
    *,
    weight: float = ELICITED_WEIGHT,
) -> tuple[list[Hypothesis], list[str]]:
    """Blend elicited confidence into a differential, re-ranking it.

    Returns (hypotheses, trace lines). Re-ranking is deliberate: if eliciting
    confidence never changed the order, it would be a decorative field rather than
    part of the reasoning, and the trace records when it does.
    """
    confidences, caveats, questions = elicit(case, hypotheses)
    if not confidences:
        return hypotheses, ["verbalized: model returned no usable assessment"]

    before = [h.cause for h in hypotheses]
    blended = [
        h.model_copy(
            update={
                "raw_score": blend(
                    h.raw_score,
                    confidences.get(h.cause),
                    weight=weight,
                    has_grounded_support=bool(h.supporting),
                )
            }
        )
        for h in hypotheses
    ]
    blended.sort(key=lambda h: h.raw_score, reverse=True)

    trace = [
        f"verbalized: blended {len(confidences)}/{len(hypotheses)} hypotheses "
        f"(weight {weight})"
    ]
    if [h.cause for h in blended] != before:
        trace.append(f"verbalized: ranking changed {before[:3]} -> {[h.cause for h in blended][:3]}")
    for cause, caveat in caveats.items():
        if caveat:
            trace.append(f"  would change my mind on {cause}: {caveat}")
        question = questions.get(cause)
        if question:
            trace.append(f"  ask the patient about {cause}: {question}")
    return blended, trace
