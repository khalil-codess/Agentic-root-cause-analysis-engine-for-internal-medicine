"""End-to-end tests of the LangGraph RCA loop, with the LLM and KB mocked.

These lock in the guarantees the engine is built on — the ontology bound, the
citation constraint, the survival of refuted causes, loop termination and the
absence of structural overconfidence. They are the regression net for Weeks 5-6,
when `ranking`/`calibration`/`abstain_gate` internals get replaced.
"""

from __future__ import annotations

import pytest

from rca.agent.graph import build_graph
from rca.agent.state import initial_state
from rca.schemas import PatientCase

from .conftest import HALLUCINATED_ID


def run(case: PatientCase, thread: str):
    """Invoke a freshly compiled graph (isolated checkpointer per test)."""
    graph = build_graph()
    config = {"configurable": {"thread_id": thread}}
    return graph, config, graph.invoke(initial_state(case), config=config)


@pytest.fixture
def result(mock_agent, case):
    _, _, final = run(case, "t_result")
    return final["differential"]


@pytest.fixture
def evidence_only(monkeypatch, mock_agent, case):
    """A run with verbalized confidence switched off.

    Blending the model's own confidence into the score is orthogonal to how
    evidence is aggregated. Tests that assert on the *evidence* arithmetic use this
    fixture so they measure one thing at a time.
    """
    from config.settings import settings

    monkeypatch.setattr(settings, "use_verbalized_confidence", False)
    _, _, final = run(case, "t_evidence_only")
    return final["differential"]


# --------------------------------------------------------------------------- #
# Grounding guarantees                                                         #
# --------------------------------------------------------------------------- #
def test_offlist_cause_is_rejected(result):
    """A cause the model invents outside the presentation's ontology never enters
    the differential."""
    causes = [h.cause for h in result.hypotheses]
    assert "Cerebral salt wasting" not in causes
    assert any("hypothesis-reject" in line for line in result.reasoning_trace)


def test_hallucinated_citation_is_rejected(result):
    """Evidence citing a passage that was never retrieved is dropped."""
    all_ids = [
        e.source_passage_id for h in result.hypotheses for e in h.supporting + h.contradicting
    ]
    assert HALLUCINATED_ID not in all_ids
    assert any("citation-reject" in line for line in result.reasoning_trace)


def test_hallucinated_evidence_does_not_reach_the_score(evidence_only, case):
    """The rejected item carried weight 0.99; the score must exclude it.

    Guards the ordering: citation enforcement runs before scoring, not after.
    Asserted against `scoring` itself rather than a hard-coded number, so the test
    survives recalibration of the scale but still fails if the ghost weight leaks.
    """
    from rca.calibration.scoring import score_hypothesis
    from rca.schemas import Evidence

    siadh = next(h for h in evidence_only.hypotheses if h.cause == "SIADH")
    assert siadh.raw_score == pytest.approx(score_hypothesis(siadh, case))

    # The same hypothesis, had the hallucinated item survived, must score higher —
    # proving the assertion above is actually sensitive to the ghost weight.
    ghost = siadh.model_copy(
        update={
            "supporting": [
                *siadh.supporting,
                Evidence(
                    text="ghost",
                    polarity="supports",
                    source_passage_id="p_siadh_dx",
                    citation="x",
                    weight=0.99,
                ),
            ]
        }
    )
    assert score_hypothesis(ghost, case) > siadh.raw_score


def test_every_surviving_evidence_is_grounded(result):
    assert result.hypotheses
    assert all(h.all_grounded for h in result.hypotheses)


def test_citation_comes_from_the_passage_not_the_model(result):
    """Citations are rewritten from the retrieved passage, so the model cannot
    invent a plausible-looking source string."""
    siadh = next(h for h in result.hypotheses if h.cause == "SIADH")
    citations = {e.citation for e in siadh.supporting}
    assert citations == {
        "Wikipedia — SIADH — Diagnosis [https://en.wikipedia.org/wiki/SIADH]",
        "Wikipedia — SIADH — Causes [https://en.wikipedia.org/wiki/SIADH]",
    }


# --------------------------------------------------------------------------- #
# Transparency                                                                 #
# --------------------------------------------------------------------------- #
def test_refuted_cause_is_kept_not_deleted(result):
    """A cause carrying only contradicting evidence stays in the differential:
    "considered and ruled out, here is why" is an output, not noise."""
    refuted = next(h for h in result.hypotheses if h.cause == "Hypovolaemic hyponatraemia")
    assert refuted.supporting == []
    assert len(refuted.contradicting) == 1
    assert refuted.raw_score == 0.0


def test_verbalized_confidence_is_blended_into_the_ranking(result):
    """The mandated elicitation must actually reach the score, not sit in a field
    nobody reads. The mock states 0.9 for SIADH, which lifts it above its
    evidence-only score."""
    from rca.calibration.scoring import score_hypothesis

    siadh = next(h for h in result.hypotheses if h.cause == "SIADH")
    assert siadh.raw_score > score_hypothesis(siadh, None)
    assert any("verbalized:" in line for line in result.reasoning_trace)


def test_elicited_confidence_cannot_revive_a_refuted_cause(result):
    """The model says it is 10% confident in the refuted cause. Letting that lift a
    hypothesis the evidence contradicts would undo the multiplicative contradiction
    handling in scoring.py, and reinstate exactly the ungrounded belief the engine
    exists to suppress."""
    refuted = next(h for h in result.hypotheses if h.cause == "Hypovolaemic hyponatraemia")
    assert refuted.raw_score == 0.0


def test_what_would_change_my_mind_reaches_the_trace(result):
    """A confidence with no stated failure condition is a number with nothing
    behind it; the caveat is what a clinician can actually audit."""
    joined = "\n".join(result.reasoning_trace)
    assert "would change my mind" in joined


def test_top_hypothesis_matches_gold(result, case):
    assert result.top is not None
    assert result.top.cause == case.gold_root_cause


def test_hypotheses_are_ordered_by_score(result):
    scores = [h.raw_score for h in result.hypotheses]
    assert scores == sorted(scores, reverse=True)


def test_trace_covers_every_node(result):
    """The reasoning chain must be auditable end to end."""
    joined = "\n".join(result.reasoning_trace)
    for node in (
        "hypothesis_generation",
        "evidence_retrieval",
        "evidence_weighting",
        "refinement",
        "ranking",
        "calibration",
        "abstain_gate",
    ):
        assert node in joined, f"no trace line for node {node}"


def test_state_is_checkpointed_per_node(mock_agent, case):
    """LangGraph persists intermediate state, so a reviewer can replay the run."""
    graph, config, _ = run(case, "t_checkpoint")
    history = list(graph.get_state_history(config))
    assert len(history) > 1
    assert graph.get_state(config).values["differential"] is not None


# --------------------------------------------------------------------------- #
# Control flow                                                                 #
# --------------------------------------------------------------------------- #
def test_refinement_loop_terminates_and_widens_retrieval(monkeypatch, case, passages):
    """A deliberately thin differential triggers refinement, which re-retrieves at
    a greater depth and then stops once the pass budget is spent."""
    from rca.agent import nodes
    from rca.kb import retriever as retriever_mod
    from rca.llm import client as client_mod

    depths: list[int] = []

    def thin_json(system, user, schema, **kwargs):
        if system is nodes.SYSTEM_HYPOTHESIS:
            return {"hypotheses": [{"cause": "SIADH", "rationale": "sole candidate"}]}
        return {
            "rationale": "weak",
            "evidence": [
                {
                    "text": "a single weak item",
                    "polarity": "supports",
                    "source_passage_id": "p_siadh_dx",
                    "weight": 0.2,
                }
            ],
        }

    def recording_retrieve(query, presentation, k=None):
        depths.append(k)
        return passages["SIADH"]

    monkeypatch.setattr(client_mod, "complete_json", thin_json)
    monkeypatch.setattr(retriever_mod, "retrieve", recording_retrieve)

    _, _, final = run(case, "t_refine")

    assert len(depths) == nodes.MAX_REFINEMENTS + 1, "refinement did not run exactly once"
    assert depths[1] > depths[0], "refinement pass must widen retrieval, else it is a no-op"
    assert final["differential"] is not None, "the loop must terminate"


# --------------------------------------------------------------------------- #
# Calibration sanity (regression guard)                                        #
# --------------------------------------------------------------------------- #
def test_lone_weak_hypothesis_is_not_reported_as_certain(monkeypatch, case, passages):
    """Regression: naive raw/sum normalisation gave a lone hypothesis confidence
    1.0 regardless of how thin its evidence was."""
    from rca.agent import nodes
    from rca.kb import retriever as retriever_mod
    from rca.llm import client as client_mod

    def thin_json(system, user, schema, **kwargs):
        if system is nodes.SYSTEM_HYPOTHESIS:
            return {"hypotheses": [{"cause": "SIADH", "rationale": "sole candidate"}]}
        return {
            "rationale": "weak",
            "evidence": [
                {
                    "text": "a single weak item",
                    "polarity": "supports",
                    "source_passage_id": "p_siadh_dx",
                    "weight": 0.2,
                }
            ],
        }

    monkeypatch.setattr(client_mod, "complete_json", thin_json)
    monkeypatch.setattr(
        retriever_mod, "retrieve", lambda query, presentation, k=None: passages["SIADH"]
    )

    _, _, final = run(case, "t_overconfident")
    top = final["differential"].top

    # Scores are bounded in [0,1) by calibration/scoring.py, so a single 0.2-weight
    # item can never approach certainty however it is aggregated.
    assert 0.0 < top.raw_score < 0.5
    assert top.calibrated_confidence < 0.5, "thin evidence must not read as high confidence"


def test_confidences_are_in_unit_interval(result):
    for h in result.hypotheses:
        assert 0.0 <= h.calibrated_confidence <= 1.0


def test_abstains_when_nothing_survives_grounding(monkeypatch, case):
    """If every claim is ungrounded, the engine must defer rather than guess."""
    from rca.agent import nodes
    from rca.kb import retriever as retriever_mod
    from rca.llm import client as client_mod

    def ungrounded_json(system, user, schema, **kwargs):
        if system is nodes.SYSTEM_HYPOTHESIS:
            return {"hypotheses": [{"cause": "SIADH", "rationale": "candidate"}]}
        return {
            "rationale": "all invented",
            "evidence": [
                {
                    "text": "invented",
                    "polarity": "supports",
                    "source_passage_id": HALLUCINATED_ID,
                    "weight": 0.9,
                }
            ],
        }

    monkeypatch.setattr(client_mod, "complete_json", ungrounded_json)
    monkeypatch.setattr(
        retriever_mod,
        "retrieve",
        lambda query, presentation, k=None: [
            p
            for p in []  # no passages -> nothing citable
        ],
    )

    _, _, final = run(case, "t_abstain")
    differential = final["differential"]

    assert differential.hypotheses == []
    assert differential.abstained is True
    assert differential.escalation_reason
