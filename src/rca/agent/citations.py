"""Citation-constrained generation guard.

The non-negotiable rule of the engine: **every claim about a cause must cite a
passage that was actually retrieved for that cause**. The LLM proposes evidence
with a `source_passage_id`; this module is what decides whether that evidence is
allowed to survive into the differential.

Two failure modes it catches:
  1. *Hallucinated id* — the model cites a passage id that was never retrieved.
  2. *Hallucinated citation text* — the model invents a plausible-looking source
     string. We never trust the model's citation: we overwrite it with the
     citation of the retrieved passage it points to.

Rejections are not silent — they are returned as trace lines so the reasoning
chain stays auditable (Step 3 requirement).
"""

from __future__ import annotations

from rca.kb.retriever import RetrievedPassage
from rca.schemas import Evidence, Hypothesis


def passage_index(passages: list[RetrievedPassage]) -> dict[str, RetrievedPassage]:
    """Map passage_id -> passage, for the passages retrieved for one cause."""
    return {p.passage_id: p for p in passages}


def ground_evidence(ev: Evidence, index: dict[str, RetrievedPassage]) -> Evidence | None:
    """Return `ev` re-grounded on the cited passage, or None if it isn't citable.

    The returned Evidence carries the *authoritative* citation string taken from
    the retrieved passage, not whatever the model wrote.
    """
    pid = (ev.source_passage_id or "").strip()
    passage = index.get(pid)
    if passage is None:
        return None
    return ev.model_copy(update={"source_passage_id": passage.passage_id, "citation": passage.citation})


def enforce(
    hypotheses: list[Hypothesis],
    retrieved: dict[str, list[RetrievedPassage]],
    *,
    drop_unevidenced: bool = False,
) -> tuple[list[Hypothesis], list[str]]:
    """Strip every ungrounded piece of evidence from `hypotheses`.

    A cause ends in one of three states, and all three are reported:

    - **grounded** — carries supporting evidence traceable to a retrieved passage;
    - **refuted** — carries only contradicting evidence. Kept deliberately:
      "considered and ruled out, here is why" is a first-class output, and
      dropping it would hide the reasoning a clinician most needs to audit;
    - **unsupported** — nothing traceable could be said about it either way.

    The third used to be deleted, and that was the one silent outcome of the
    three. It cost more than it protected: on a corpus the knowledge base cannot
    ground — DDXPlus carries no laboratory values — the correct cause was
    sometimes removed from the differential altogether, which shows up as a top-3
    of 0.906 where both baselines reach 1.000, and a DDx recall of 0.668 against
    0.964. A cause the engine never mentions is indistinguishable from one it
    never considered.

    It is now kept, scores 0 from the evidence channel and therefore ranks below
    every grounded cause, and is traced as `hypothesis-unsupported` so a reader
    can tell it apart from a cause that was actually argued against.

    Args:
        hypotheses: hypotheses as produced by the weighting node.
        retrieved: passages retrieved per cause (the grounding whitelist).
        drop_unevidenced: restores the old deleting behaviour. Kept so the
            ablation can be measured rather than asserted.

    Returns:
        (kept hypotheses, trace lines describing what was rejected and why)
    """
    kept: list[Hypothesis] = []
    trace: list[str] = []

    for h in hypotheses:
        index = passage_index(retrieved.get(h.cause, []))

        supporting: list[Evidence] = []
        contradicting: list[Evidence] = []
        rejected = 0
        for ev, bucket in [(e, supporting) for e in h.supporting] + [
            (e, contradicting) for e in h.contradicting
        ]:
            grounded = ground_evidence(ev, index)
            if grounded is None:
                rejected += 1
                trace.append(
                    f"citation-reject: cause='{h.cause}' polarity={ev.polarity} "
                    f"id='{ev.source_passage_id}' not in retrieved set"
                )
            else:
                bucket.append(grounded)

        if not supporting and not contradicting:
            if drop_unevidenced:
                trace.append(f"hypothesis-drop: cause='{h.cause}' has no grounded evidence at all")
                continue
            # Kept, but named differently from a refuted cause: one was argued
            # against, the other could not be argued about at all, and a reader
            # must be able to tell which.
            trace.append(
                f"hypothesis-unsupported: cause='{h.cause}' kept with no grounded "
                "evidence either way; scores 0 and ranks last"
            )

        if rejected:
            trace.append(f"citation-enforced: cause='{h.cause}' dropped {rejected} ungrounded item(s)")
        if not supporting:
            trace.append(f"hypothesis-refuted: cause='{h.cause}' kept with contradicting evidence only")

        kept.append(h.model_copy(update={"supporting": supporting, "contradicting": contradicting}))

    return kept, trace
