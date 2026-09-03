"""High-level retrieval API used by the agent.

`retrieve(query, presentation, k)` hides the embed + Qdrant machinery and returns
citable passages. `format_context` renders them with [passage_id] tags so the LLM
can (and must) cite the passage id it grounds each claim on.
"""

from __future__ import annotations

from dataclasses import dataclass

from config.settings import settings


@dataclass
class RetrievedPassage:
    """A passage returned by retrieval, ready to ground evidence on."""

    passage_id: str
    presentation: str
    source: str
    section: str
    text: str
    citation: str
    score: float
    vetted: bool


def retrieve(query: str, presentation: str, k: int | None = None) -> list[RetrievedPassage]:
    """Hybrid-retrieve the top-k KB passages for `query`, scoped to `presentation`."""
    from rca.kb.embed import encode_query
    from rca.kb.qdrant_store import hybrid_search

    k = k or settings.retrieval_k
    encoded = encode_query(query)
    hits = hybrid_search(encoded, presentation=presentation, k=k)
    return [
        RetrievedPassage(
            passage_id=h.get("passage_id", ""),
            presentation=h.get("presentation", presentation),
            source=h.get("source", ""),
            section=h.get("section", ""),
            text=h.get("text", ""),
            citation=h.get("citation", ""),
            score=float(h.get("score", 0.0)),
            vetted=bool(h.get("vetted", True)),
        )
        for h in hits
    ]


def format_context(passages: list[RetrievedPassage]) -> str:
    """Render passages as a citable context block for the LLM prompt.

    Each passage is prefixed with its id so the model can cite it verbatim, e.g.
    "[p_1a2b] SIADH is characterised by ...".
    """
    lines: list[str] = []
    for p in passages:
        tag = f"[{p.passage_id}]"
        cite = f" ({p.citation})" if p.citation else ""
        lines.append(f"{tag}{cite} {p.text}")
    return "\n\n".join(lines)
