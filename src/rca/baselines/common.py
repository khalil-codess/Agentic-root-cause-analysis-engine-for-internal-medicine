"""Shared scaffolding for the baselines.

Both baselines answer the same question as the engine and return the same
`RankedDifferential`, so the evaluation harness can score all three with one set
of metrics and no special-casing.

Why the baselines get the candidate list too
--------------------------------------------
A baseline left to invent its own cause names would produce free text
("hypovolaemia", "SIADH secondary to SCLC", "low sodium from diuretics") that
almost never string-matches a gold label. Its top-1 accuracy would then measure
*label formatting*, not diagnosis, and the engine would appear to win for the
wrong reason.

So every runner — engine and baselines alike — is bounded by the same closed list
of causes from the ontology. What remains different is exactly what is under test:

| | KB retrieval | per-cause weighting | citation enforced | refinement loop |
|---|---|---|---|---|
| `single_prompt`   | no  | no  | no  | no  |
| `retrieval_only`  | yes (one query) | no | no | no |
| RCA engine        | yes (per cause) | yes | **yes** | yes |

`single_prompt` therefore isolates the value of grounding; `retrieval_only`
isolates the value of the agentic loop *on top of* plain RAG.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from rca.schemas import Hypothesis, PatientCase, RankedDifferential

# Probability mass reserved for "none of the listed causes", mirroring the
# engine's calibration node so confidences are on a comparable scale.
UNEXPLAINED_MASS = 1.0

DIFFERENTIAL_SCHEMA: dict[str, Any] = {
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
                },
                "required": ["cause", "confidence", "rationale"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["differential"],
    "additionalProperties": False,
}


@lru_cache(maxsize=1)
def _ontology():
    from rca.ontology.build import load_ontology

    return load_ontology()


def candidate_causes(presentation: str) -> list[str]:
    from rca.ontology.graph import causes_for

    return causes_for(_ontology(), presentation)


def render_case(case: PatientCase) -> str:
    """The same case rendering the engine uses, so no runner sees a richer input."""
    from rca.agent.nodes import render_case as render

    return render(case)


def build_differential(
    case: PatientCase,
    items: list[dict[str, Any]],
    *,
    trace: list[str],
) -> RankedDifferential:
    """Turn a baseline's raw output into a scored, ordered differential.

    Off-list causes are dropped exactly as the engine drops them, and confidences
    are renormalised over the reserved mass — a baseline that returns a single
    cause at 1.0 would otherwise look perfectly calibrated by construction.
    """
    allowed = set(candidate_causes(case.presentation))
    hypotheses: list[Hypothesis] = []
    rejected: list[str] = []

    for item in items:
        cause = (item.get("cause") or "").strip()
        if cause not in allowed:
            rejected.append(cause)
            continue
        if any(h.cause == cause for h in hypotheses):
            continue
        hypotheses.append(
            Hypothesis(
                cause=cause,
                raw_score=float(item.get("confidence", 0.0)),
                rationale=item.get("rationale", ""),
            )
        )

    total = sum(h.raw_score for h in hypotheses) + UNEXPLAINED_MASS
    scored = [h.model_copy(update={"calibrated_confidence": h.raw_score / total}) for h in hypotheses]
    scored.sort(key=lambda h: h.raw_score, reverse=True)

    if rejected:
        trace.append(f"off-list causes rejected: {', '.join(repr(r) for r in rejected)}")
    trace.append(f"differential: {', '.join(h.cause for h in scored[:5]) or '(empty)'}")

    return RankedDifferential(
        case_id=case.case_id,
        presentation=case.presentation,
        hypotheses=scored,
        # Baselines have no safety gate. That is the point of comparing against
        # them, so the field is left false rather than faked.
        abstained=False,
        prediction_set=[h.cause for h in scored],
        reasoning_trace=trace,
    )
