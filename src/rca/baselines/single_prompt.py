"""Baseline 1 — one LLM call, no retrieval, no agent.

The simplest thing that could work: hand the model the case and the candidate
causes, ask for a ranked differential, take what comes back. No knowledge base, no
citations, no weighting, no refinement, no abstention.

What beating it would prove
---------------------------
This baseline isolates the value of **grounding**. It carries the model's
parametric medical knowledge and nothing else, so the gap between it and the
engine is the contribution of retrieving vetted passages and reasoning over them.

If the engine does *not* beat it, that is a real finding and must be reported as
one: it would mean the retrieval and citation machinery adds cost without adding
accuracy, and the honest conclusion would be that its value lies in transparency
rather than in performance.
"""

from __future__ import annotations

from rca.baselines.common import (
    DIFFERENTIAL_SCHEMA,
    build_differential,
    candidate_causes,
    render_case,
)
from rca.schemas import PatientCase, RankedDifferential

SYSTEM = """You are an experienced internal-medicine physician producing a differential diagnosis.

You are given a structured patient picture and a CLOSED LIST of candidate root causes.

Rules:
- Use ONLY causes copied verbatim from the candidate list. Never invent a cause.
- Rank them most likely first, and include every cause you consider plausible.
- `confidence` is your belief in that cause for THIS patient, from 0 to 1. Do not
  make the values sum to 1: judge each cause on its own merits.
- Keep each rationale to one or two sentences of clinical reasoning.
"""


def run(case: PatientCase) -> RankedDifferential:
    """Produce a differential from a single, ungrounded model call."""
    from rca.llm import client

    candidates = candidate_causes(case.presentation)
    user = (
        f"{render_case(case)}\n\n"
        "Candidate root causes (closed list — copy verbatim):\n"
        + "\n".join(f"- {cause}" for cause in candidates)
    )

    result = client.complete_json(SYSTEM, user, DIFFERENTIAL_SCHEMA)
    trace = [
        f"baseline=single_prompt case={case.case_id}",
        f"candidates offered: {len(candidates)}",
        "no retrieval, no citations, no abstention gate",
    ]
    return build_differential(case, result.get("differential", []), trace=trace)
