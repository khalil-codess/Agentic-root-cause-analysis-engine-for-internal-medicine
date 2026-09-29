"""A cause the engine cannot ground is kept, not deleted.

`enforce` ends each hypothesis in one of three states — grounded, refuted, or
unsupported — and the third used to be removed silently. That was the only one
of the three the reader never saw, and it cost real recall: on a corpus the
knowledge base cannot ground, the correct cause was sometimes removed from the
differential altogether.

The rule was previously not covered by any test at all: flipping the default
changed the engine's output and the whole suite stayed green. These tests pin all
three outcomes so that cannot happen again in either direction.
"""

from __future__ import annotations

from rca.agent.citations import enforce
from rca.kb.retriever import RetrievedPassage
from rca.schemas import Evidence, Hypothesis


def _passage(pid: str = "p1") -> RetrievedPassage:
    return RetrievedPassage(
        passage_id=pid,
        presentation="hyponatremia",
        source="StatPearls",
        section="Evaluation",
        text="Thiazide diuretics are a well-established cause of hypovolaemic hyponatraemia.",
        citation="StatPearls -- Hyponatremia -- Evaluation",
        score=0.9,
        vetted=True,
    )


def _evidence(polarity: str, pid: str | None) -> Evidence:
    return Evidence(
        text="Thiazide use supports hypovolaemic hyponatraemia.",
        weight=0.8,
        polarity=polarity,
        source_passage_id=pid,
    )


def _hypothesis(cause: str, supporting=(), contradicting=()) -> Hypothesis:
    return Hypothesis(
        cause=cause, raw_score=0.5,
        supporting=list(supporting), contradicting=list(contradicting),
    )


def _causes(kept) -> list[str]:
    return [h.cause for h in kept]


# --------------------------------------------------------------------------- #
# The three outcomes                                                           #
# --------------------------------------------------------------------------- #
def test_a_grounded_cause_is_kept_with_its_evidence():
    retrieved = {"SIADH": [_passage()]}
    kept, _ = enforce([_hypothesis("SIADH", supporting=[_evidence("supports", "p1")])], retrieved)

    assert _causes(kept) == ["SIADH"]
    assert len(kept[0].supporting) == 1


def test_a_refuted_cause_is_kept():
    """"Considered and ruled out, here is why" is a first-class output."""
    retrieved = {"SIADH": [_passage()]}
    kept, trace = enforce(
        [_hypothesis("SIADH", contradicting=[_evidence("contradicts", "p1")])], retrieved
    )

    assert _causes(kept) == ["SIADH"]
    assert any("hypothesis-refuted" in line for line in trace)


def test_an_unsupported_cause_is_kept_rather_than_deleted():
    """The regression this module exists for. The cause cited a passage that was
    never retrieved, so nothing traceable survives — and it used to vanish."""
    retrieved = {"SIADH": [_passage("p1")]}
    kept, trace = enforce(
        [_hypothesis("SIADH", supporting=[_evidence("supports", "does-not-exist")])], retrieved
    )

    assert _causes(kept) == ["SIADH"], "an ungroundable cause was deleted from the differential"
    assert kept[0].supporting == [] and kept[0].contradicting == []
    assert any("hypothesis-unsupported" in line for line in trace)


def test_unsupported_and_refuted_are_traced_differently():
    """One was argued against, the other could not be argued about at all. A
    reader who cannot tell them apart learns the wrong thing from the output."""
    retrieved = {"A": [_passage("p1")], "B": [_passage("p1")]}
    kept, trace = enforce(
        [
            _hypothesis("A", contradicting=[_evidence("contradicts", "p1")]),
            _hypothesis("B", supporting=[_evidence("supports", "missing")]),
        ],
        retrieved,
    )

    assert set(_causes(kept)) == {"A", "B"}
    joined = " ".join(trace)
    assert "hypothesis-refuted: cause='A'" in joined
    assert "hypothesis-unsupported: cause='B'" in joined


def test_the_old_deleting_behaviour_is_still_reachable_for_ablation():
    """Kept as a flag so the change can be measured rather than asserted."""
    retrieved = {"SIADH": [_passage("p1")]}
    kept, trace = enforce(
        [_hypothesis("SIADH", supporting=[_evidence("supports", "missing")])],
        retrieved,
        drop_unevidenced=True,
    )

    assert kept == []
    assert any("hypothesis-drop" in line for line in trace)


def test_ungrounded_evidence_is_stripped_even_from_a_kept_cause():
    """Retention must not smuggle unverifiable claims back in: the cause stays,
    the uncitable evidence does not."""
    retrieved = {"SIADH": [_passage("p1")]}
    kept, _ = enforce(
        [_hypothesis("SIADH",
                     supporting=[_evidence("supports", "p1"), _evidence("supports", "missing")])],
        retrieved,
    )

    assert len(kept[0].supporting) == 1
    assert kept[0].supporting[0].source_passage_id == "p1"


# --------------------------------------------------------------------------- #
# The distinction must survive to the reader                                   #
# --------------------------------------------------------------------------- #
def test_the_rendered_differential_distinguishes_all_three_states():
    """Keeping unsupported causes is only an improvement if the reader can tell
    what they are. The renderer previously labelled anything without supporting
    evidence "considered and ruled out" -- true of a refuted cause, false of one
    nothing could be said about."""
    from rca.pipeline import format_differential
    from rca.schemas import RankedDifferential

    grounded = _hypothesis("Grounded", supporting=[_evidence("supports", "p1")])
    refuted = _hypothesis("Refuted", contradicting=[_evidence("contradicts", "p1")])
    unsupported = _hypothesis("Unsupported")

    text = format_differential(
        RankedDifferential(
            case_id="t1",
            presentation="hyponatremia",
            hypotheses=[grounded, refuted, unsupported],
        )
    )

    lines = {h: next(l for l in text.splitlines() if h in l)
             for h in ("Grounded", "Refuted", "Unsupported")}
    assert "ruled out" not in lines["Grounded"]
    assert "ruled out" in lines["Refuted"]
    assert "ruled out" not in lines["Unsupported"], (
        "a cause with no evidence either way was reported as ruled out"
    )
    assert "no grounded evidence either way" in lines["Unsupported"]
