"""Baseline 2 — retrieval plus one LLM call. Plain RAG, no agent.

One query built from the patient's picture, one pass of retrieval, one call with
the passages in context. No per-cause retrieval, no evidence weighting, **no
citation enforcement**, no refinement, no abstention.

What beating it would prove
---------------------------
This is the harder baseline and the one that matters. It has the same knowledge
base the engine has, so the gap between them is the contribution of the **agentic
loop itself**: retrieving separately for each hypothesis, weighing evidence for
and against, rejecting claims that cannot be traced to a passage, and looping when
the evidence is thin.

Deliberately weaker in one specific way
---------------------------------------
The model is *asked* to cite passages, and whatever it says is kept as written.
Nothing verifies that a cited id was retrieved, and nothing rewrites the citation
from the real passage. That is precisely the difference under test: the engine's
`agent/citations.py` rejects unverifiable claims, and this baseline shows what the
output looks like without that guard — including its hallucinated citations, which
are informative in their own right.
"""

from __future__ import annotations

from config.settings import settings
from rca.baselines.common import build_differential, candidate_causes, render_case
from rca.schemas import Evidence, Hypothesis, PatientCase, RankedDifferential

SYSTEM = """You are an experienced internal-medicine physician producing a differential diagnosis.

You are given a structured patient picture, a CLOSED LIST of candidate root causes,
and knowledge-base passages tagged [passage_id].

Rules:
- Use ONLY causes copied verbatim from the candidate list. Never invent a cause.
- Rank them most likely first, and include every cause you consider plausible.
- `confidence` is your belief in that cause for THIS patient, from 0 to 1. Do not
  make the values sum to 1: judge each cause on its own merits.
- In `rationale`, cite the passage ids you relied on, e.g. "[p_1a2b]".
"""

RAG_SCHEMA = {
    "type": "object",
    "properties": {
        "differential": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "cause": {"type": "string"},
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "rationale": {"type": "string"},
                    "cited_passages": {"type": "array", "items": {"type": "string"}},
                },
                # `cited_passages` is required: left optional, the model simply
                # omits it, and the baseline stops demonstrating the thing it
                # exists to demonstrate — what unverified citation looks like.
                "required": ["cause", "confidence", "rationale", "cited_passages"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["differential"],
    "additionalProperties": False,
}


def build_query(case: PatientCase) -> str:
    """One query for the whole case, from the presentation and abnormal labs.

    Deliberately *not* the engine's per-cause query: issuing one query per
    hypothesis is part of what the agentic loop contributes, and giving it to the
    baseline would hide that contribution.
    """
    from rca.agent.nodes import _abnormal_labs, _humanize

    parts = [_humanize(case.presentation), _abnormal_labs(case), case.hpi[:300]]
    return " ".join(part for part in parts if part).strip()


def run(case: PatientCase, k: int | None = None) -> RankedDifferential:
    """Produce a differential from retrieved context and a single model call."""
    from rca.kb import retriever
    from rca.kb.retriever import format_context
    from rca.llm import client

    depth = k or settings.retrieval_k * 2  # one shared pool instead of k per cause
    passages = retriever.retrieve(build_query(case), presentation=case.presentation, k=depth)
    candidates = candidate_causes(case.presentation)

    user = (
        f"{render_case(case)}\n\n"
        "Candidate root causes (closed list — copy verbatim):\n"
        + "\n".join(f"- {cause}" for cause in candidates)
        + f"\n\nKnowledge-base passages:\n{format_context(passages)}"
    )

    result = client.complete_json(SYSTEM, user, RAG_SCHEMA)
    items = result.get("differential", [])

    trace = [
        f"baseline=retrieval_only case={case.case_id}",
        f"retrieved {len(passages)} passage(s) with one shared query (k={depth})",
        "citations NOT verified — the engine's grounding guard is what is under test",
    ]
    differential = build_differential(case, items, trace=trace)

    # Attach the model's self-reported citations, unverified and unrewritten, so a
    # reviewer can see how many point at passages that were never retrieved.
    retrieved_ids = {p.passage_id for p in passages}
    by_cause = {item.get("cause"): item for item in items}
    unverifiable = 0
    enriched: list[Hypothesis] = []

    for hypothesis in differential.hypotheses:
        claimed = by_cause.get(hypothesis.cause, {}).get("cited_passages") or []
        evidence = []
        for passage_id in claimed:
            grounded = passage_id in retrieved_ids
            unverifiable += 0 if grounded else 1
            evidence.append(
                Evidence(
                    text=hypothesis.rationale,
                    polarity="supports",
                    source_passage_id=passage_id,
                    citation=passage_id if grounded else f"{passage_id} (UNVERIFIED)",
                    weight=hypothesis.raw_score,
                )
            )
        enriched.append(hypothesis.model_copy(update={"supporting": evidence}))

    if unverifiable:
        trace.append(f"{unverifiable} cited passage id(s) were never retrieved")

    return differential.model_copy(
        update={"hypotheses": enriched, "reasoning_trace": trace}
    )
