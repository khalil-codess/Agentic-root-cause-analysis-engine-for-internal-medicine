"""The 7 nodes of the RCA state machine.

Each node is a plain function ``(RCAState) -> dict`` returning only the state keys
it changes -- no langgraph import here, so nodes are unit-testable in isolation and
the wiring stays in graph.py.

Flow::

    hypothesis_generation -> evidence_retrieval -> evidence_weighting
      -> refinement -(loop back to retrieval, bounded)-> ranking
      -> calibration -> abstain_gate

Testability: the LLM and the retriever are reached through their *modules*
(``client.complete_json``, ``retriever.retrieve``) rather than imported as bare
functions, so a test can monkeypatch them and run the whole graph offline.

Scope note: `ranking`, `calibration` and `abstain_gate` are implemented here with
deliberately simple, honest aggregation so the graph runs end-to-end in Week 3.
Weeks 5-6 replace their internals with `calibration/scoring.py`,
`calibration/verbalized.py`, `calibration/conformal.py` and `calibration/abstain.py`
without changing the node boundaries.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from config.settings import settings
from rca.agent import citations
from rca.agent.state import RCAState
from rca.schemas import Evidence, Hypothesis, RankedDifferential

MAX_REFINEMENTS = 1  # bound on the conditional refinement loop

# Probability mass reserved for "none of the considered causes" when normalising
# raw scores into confidences (see node_calibration). Placeholder value: Week 5
# fits this on the calibration set instead of asserting it.
UNEXPLAINED_MASS = 1.0

# --------------------------------------------------------------------------- #
# Prompts (system prompts are stable -> cacheable prefix; per-case text goes    #
# in the user message, per llm/client.py)                                       #
# --------------------------------------------------------------------------- #
SYSTEM_HYPOTHESIS = """You are a careful internal-medicine diagnostician performing root-cause analysis.

You are given a structured patient picture and a CLOSED LIST of candidate root causes
that a clinician curated for this presentation.

Rules:
- Propose ONLY causes copied verbatim from the candidate list. Never invent a cause.
- Propose the plausible ones, ordered most plausible first. Do not pad the list with
  causes the picture gives no reason to consider.
- The rationale is a short clinical justification (one or two sentences). At this stage
  you have no sources yet, so do not fabricate citations.
"""

SYSTEM_WEIGHTING = """You are weighing retrieved medical evidence for one candidate root cause.

You receive numbered knowledge-base passages, each tagged [passage_id], and a patient case.

Rules:
- Every evidence item MUST set source_passage_id to the id of the passage that supports it,
  copied exactly from a [passage_id] tag above. Evidence citing an id that was not provided
  is discarded.
- polarity is "supports" if the passage plus the patient's findings argue FOR this cause,
  "contradicts" if they argue AGAINST it. Report both honestly -- contradicting evidence is
  as valuable as supporting evidence.
- text states the concrete clinical link, referring to the patient's actual findings
  (e.g. "urine osmolality 320 mOsm/kg is inappropriately concentrated for serum sodium 122").
- weight in [0,1] is how strongly this item moves belief. Reserve >0.8 for near-decisive findings.
- If the passages do not actually bear on this cause, return an empty evidence list.
"""

HYPOTHESIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "hypotheses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "cause": {"type": "string"},
                    "rationale": {"type": "string"},
                },
                "required": ["cause", "rationale"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["hypotheses"],
    "additionalProperties": False,
}

WEIGHTING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "evidence": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "polarity": {"type": "string", "enum": ["supports", "contradicts"]},
                    "source_passage_id": {"type": "string"},
                    "weight": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                },
                "required": ["text", "polarity", "source_passage_id", "weight"],
                "additionalProperties": False,
            },
        },
        "rationale": {"type": "string"},
    },
    "required": ["evidence", "rationale"],
    "additionalProperties": False,
}


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _ontology():
    """Load the pickled causal ontology once per process."""
    from rca.ontology.build import load_ontology

    return load_ontology()


def render_case(case) -> str:
    """Render a PatientCase as compact clinical text for the prompt."""
    lines = [f"Presentation: {case.presentation}"]
    if case.demographics:
        demo = ", ".join(f"{k}: {v}" for k, v in case.demographics.items())
        lines.append(f"Demographics: {demo}")
    if case.hpi:
        lines.append(f"History of present illness: {case.hpi}")
    if case.pmh:
        lines.append(f"Past medical history: {', '.join(case.pmh)}")
    if case.comorbidities:
        lines.append(f"Comorbidities: {', '.join(case.comorbidities)}")
    if case.medications:
        lines.append(f"Medications: {', '.join(case.medications)}")
    if case.labs:
        lines.append("Labs:")
        for lab in case.labs:
            unit = f" {lab.unit}" if lab.unit else ""
            lines.append(f"  - {lab.name}: {lab.value}{unit} ({lab.flag})")
    return "\n".join(lines)


def _humanize(term: str) -> str:
    """Turn an ontology identifier into natural language.

    Ontology findings are snake_case ids (`urine_osmolality_high`) while the KB is
    narrative prose ("inappropriately concentrated urine"). BGE-M3 matches prose,
    so the ids must be spelled out or the query silently misses the right passages.
    """
    return term.replace("_", " ")


def _abnormal_labs(case) -> str:
    """The abnormal labs, as natural-language query terms."""
    return " ".join(
        f"{_humanize(lab.name)} {lab.flag}" for lab in case.labs if lab.flag in ("low", "high")
    )


def retrieval_query(case, cause: str) -> str:
    """Build the KB query for one cause.

    Two things are deliberately *not* in the query:

    - The *contradicting* findings of the cause. Including them pulls retrieval
      toward the passages describing the rival causes -- querying SIADH with
      "hypovolaemia oedema" returns generic volume-status prose instead of the
      SIADH diagnostic criteria. The discriminating thresholds live in the
      supporting passages anyway, so the weighting node can still argue *against*
      the cause from them.
    - The presentation name. Retrieval is already filtered to the presentation in
      Qdrant, so the term carries no discriminative signal -- but it does add
      lexical mass matching the generic overview article, which crowds out the
      cause-specific passages. Measured on the demo case: dropping "hyponatremia"
      moved "SIADH / Diagnosis" from unretrieved (k=4) to rank 1.
    """
    from rca.ontology.graph import findings_for_cause

    try:
        findings = findings_for_cause(_ontology(), case.presentation, cause, polarity="supports")
    except Exception:
        findings = []
    parts = [
        _humanize(cause),
        " ".join(_humanize(f) for f in findings[:8]),
        _abnormal_labs(case),
    ]
    return " ".join(p for p in parts if p).strip()


# --------------------------------------------------------------------------- #
# 1. hypothesis_generation                                                     #
# --------------------------------------------------------------------------- #
def node_hypothesis_generation(state: RCAState) -> dict:
    """Ask the model for candidate causes, bounded by the presentation's ontology."""
    from rca.llm import client
    from rca.ontology.graph import causes_for

    case = state["case"]
    candidates = causes_for(_ontology(), case.presentation)

    user = (
        f"{render_case(case)}\n\n"
        f"Candidate root causes (closed list -- copy verbatim):\n"
        + "\n".join(f"- {c}" for c in candidates)
    )
    result = client.complete_json(SYSTEM_HYPOTHESIS, user, HYPOTHESIS_SCHEMA)

    allowed = set(candidates)
    hypotheses: list[Hypothesis] = []
    trace: list[str] = []
    for item in result.get("hypotheses", []):
        cause = item.get("cause", "").strip()
        if cause not in allowed:
            # Ontology bound is hard: an off-list cause is a hallucination.
            trace.append(f"hypothesis-reject: '{cause}' not in ontology for {case.presentation}")
            continue
        if any(h.cause == cause for h in hypotheses):
            continue  # de-duplicate
        hypotheses.append(Hypothesis(cause=cause, rationale=item.get("rationale", "")))

    trace.insert(
        0,
        f"hypothesis_generation: {len(hypotheses)} kept from {len(candidates)} ontology candidates",
    )
    return {"candidate_causes": candidates, "hypotheses": hypotheses, "reasoning_trace": trace}


# --------------------------------------------------------------------------- #
# 2. evidence_retrieval                                                        #
# --------------------------------------------------------------------------- #
def node_evidence_retrieval(state: RCAState) -> dict:
    """Hybrid-retrieve KB passages for every live hypothesis.

    On a refinement pass the depth is widened (`k` grows with the pass number):
    re-running the identical query at the identical depth would return the exact
    same passages, which would make the refinement loop a no-op.
    """
    from rca.kb import retriever

    case = state["case"]
    depth = settings.retrieval_k * (1 + state.get("refinement_count", 0))
    retrieved: dict[str, list] = dict(state.get("retrieved") or {})
    trace: list[str] = []

    for h in state.get("hypotheses", []):
        query = retrieval_query(case, h.cause)
        passages = retriever.retrieve(query, presentation=case.presentation, k=depth)
        retrieved[h.cause] = passages
        trace.append(f"evidence_retrieval: cause='{h.cause}' -> {len(passages)} passage(s) (k={depth})")

    return {"retrieved": retrieved, "reasoning_trace": trace}


# --------------------------------------------------------------------------- #
# 3. evidence_weighting                                                        #
# --------------------------------------------------------------------------- #
def node_evidence_weighting(state: RCAState) -> dict:
    """Classify each retrieved passage as supports/contradicts with a weight.

    Citation-constrained: whatever the model returns is then filtered by
    `citations.enforce`, which drops anything not traceable to a retrieved passage.
    """
    from rca.kb.retriever import format_context
    from rca.llm import client

    case = state["case"]
    retrieved = state.get("retrieved") or {}
    weighed: list[Hypothesis] = []
    trace: list[str] = []

    for h in state.get("hypotheses", []):
        passages = retrieved.get(h.cause, [])
        if not passages:
            trace.append(f"evidence_weighting: cause='{h.cause}' skipped (no passages)")
            continue

        user = (
            f"Candidate root cause under evaluation: {h.cause}\n\n"
            f"Patient case:\n{render_case(case)}\n\n"
            f"Knowledge-base passages:\n{format_context(passages)}"
        )
        result = client.complete_json(SYSTEM_WEIGHTING, user, WEIGHTING_SCHEMA)

        supporting: list[Evidence] = []
        contradicting: list[Evidence] = []
        for item in result.get("evidence", []):
            ev = Evidence(
                text=item.get("text", ""),
                polarity=item.get("polarity", "supports"),
                source_passage_id=item.get("source_passage_id"),
                weight=float(item.get("weight", 0.5)),
            )
            (supporting if ev.polarity == "supports" else contradicting).append(ev)

        weighed.append(
            h.model_copy(
                update={
                    "supporting": supporting,
                    "contradicting": contradicting,
                    "rationale": result.get("rationale", h.rationale),
                }
            )
        )

    # The hard grounding gate.
    kept, reject_trace = citations.enforce(weighed, retrieved)
    trace.append(f"evidence_weighting: {len(kept)}/{len(weighed)} hypotheses survived citation check")
    return {"hypotheses": kept, "reasoning_trace": trace + reject_trace}


# --------------------------------------------------------------------------- #
# 4. refinement                                                                #
# --------------------------------------------------------------------------- #
def node_refinement(state: RCAState) -> dict:
    """Decide whether the differential is thin enough to warrant another pass.

    Re-running retrieval is only useful while we have not exhausted the budget;
    the counter makes the conditional edge terminate.
    """
    hypotheses = state.get("hypotheses", [])
    count = state.get("refinement_count", 0)

    thin = len(hypotheses) < 2 or all(len(h.supporting) < 2 for h in hypotheses)
    needs = thin and count < MAX_REFINEMENTS

    reason = "thin evidence" if thin else "sufficient evidence"
    trace = [f"refinement: pass {count} -- {reason}, needs_refinement={needs}"]
    return {
        "needs_refinement": needs,
        "refinement_count": count + 1,
        "reasoning_trace": trace,
    }


# --------------------------------------------------------------------------- #
# 5. ranking                                                                   #
# --------------------------------------------------------------------------- #
def node_ranking(state: RCAState) -> dict:
    """Score and order the hypotheses, best first.

    Scoring lives in `calibration/scoring.py`: bounded in [0,1) and fed by both the
    retrieved evidence and the ontology edges whose findings the patient actually
    has.
    """
    from rca.calibration.scoring import score_all

    scored = score_all(state.get("hypotheses", []), state["case"])

    order = ", ".join(f"{h.cause}={h.raw_score:.2f}" for h in scored[:5])
    return {"hypotheses": scored, "reasoning_trace": [f"ranking: {order or '(none)'}"]}


# --------------------------------------------------------------------------- #
# 6. calibration                                                               #
# --------------------------------------------------------------------------- #
def node_calibration(state: RCAState) -> dict:
    """Turn raw scores into confidences in [0,1].

    Naive `raw / sum(raw)` normalisation is *structurally overconfident*: a single
    surviving hypothesis always scores 1.0 no matter how thin its evidence, which
    is precisely the failure mode the safety gate exists to catch. So the
    denominator reserves `UNEXPLAINED_MASS` for "none of the causes considered" --
    confidence can then only approach 1.0 when the evidence mass is genuinely
    large relative to that reserve.

    This is a structural fix, not a calibrated one: the mapping is still not fit to
    data. Week 5 replaces it with verbalized confidence elicitation plus split
    conformal prediction; the node boundary and output field stay the same.
    """
    hypotheses = state.get("hypotheses", [])
    trace: list[str] = []

    # Verbalized confidence (mandated): ask the model how sure it is, and blend
    # that with the evidence-derived score rather than replacing it. Costs one
    # extra call per case, so it is switchable for development runs.
    if settings.use_verbalized_confidence and hypotheses:
        from rca.calibration import verbalized

        try:
            hypotheses, verbal_trace = verbalized.apply(state["case"], hypotheses)
            trace += verbal_trace
        except Exception as exc:  # noqa: BLE001 -- the derived score still stands
            trace.append(f"verbalized: skipped ({type(exc).__name__}: {exc})")

    total = sum(h.raw_score for h in hypotheses) + UNEXPLAINED_MASS
    calibrated = [
        h.model_copy(update={"calibrated_confidence": h.raw_score / total})
        for h in hypotheses
    ]
    top = calibrated[0].calibrated_confidence if calibrated else 0.0
    trace.append(f"calibration: normalised over {len(calibrated)} hypotheses, top={top:.2f}")
    return {"hypotheses": calibrated, "reasoning_trace": trace}


# --------------------------------------------------------------------------- #
# 7. abstain_gate                                                              #
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _calibrator():
    """Load the fitted conformal calibrator, or None if none has been fitted yet.

    Missing calibration is a normal state before Week 5's fitting run, not an
    error: the gate records that rule R4 went unevaluated rather than pretending
    the coverage guarantee was checked.
    """
    from rca.calibration.conformal import ConformalCalibrator

    try:
        return ConformalCalibrator.load()
    except (FileNotFoundError, KeyError, ValueError):
        return None


def node_abstain_gate(state: RCAState) -> dict:
    """Decide commit vs defer/escalate, and assemble the final differential.

    The rules live in `calibration/abstain.py`; this node only assembles the
    differential and hands it to the gate.
    """
    from rca.calibration.abstain import apply

    case = state["case"]
    differential = RankedDifferential(
        case_id=case.case_id,
        presentation=case.presentation,
        hypotheses=state.get("hypotheses", []),
        reasoning_trace=list(state.get("reasoning_trace", [])),
    )
    gated = apply(differential, calibrator=_calibrator())

    # The gate appended its own lines; hand those back as this node's trace.
    new_trace = gated.reasoning_trace[len(differential.reasoning_trace) :]
    return {"differential": gated, "reasoning_trace": new_trace}
