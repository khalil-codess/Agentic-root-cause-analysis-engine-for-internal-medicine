"""Assemble the RCA nodes into a LangGraph state machine.

Topology::

    START -> hypothesis_generation -> evidence_retrieval -> evidence_weighting
          -> refinement --(needs_refinement)--> evidence_retrieval   [bounded loop]
                        \\--(done)------------> ranking -> calibration
          -> abstain_gate -> END

The only conditional edge is after `refinement`: if the differential is still thin
and the pass budget is not spent, control returns to retrieval with a wider `k`;
otherwise it proceeds to ranking. `node_refinement` increments the pass counter
itself, so the loop is guaranteed to terminate after `MAX_REFINEMENTS` passes.

State is persisted through a checkpointer (`MemorySaver` by default), so every
intermediate state is inspectable after the run — that is the auditability
requirement of Step 3, not an optional nicety.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from rca.agent import nodes
from rca.agent.state import RCAState, initial_state
from rca.schemas import PatientCase, RankedDifferential

# Node names, kept as constants so the trace and the graph agree.
HYPOTHESIS_GENERATION = "hypothesis_generation"
EVIDENCE_RETRIEVAL = "evidence_retrieval"
EVIDENCE_WEIGHTING = "evidence_weighting"
REFINEMENT = "refinement"
RANKING = "ranking"
CALIBRATION = "calibration"
ABSTAIN_GATE = "abstain_gate"


def _route_after_refinement(state: RCAState) -> str:
    """Conditional edge: loop back for more evidence, or move on to ranking."""
    return EVIDENCE_RETRIEVAL if state.get("needs_refinement") else RANKING


def build_graph(checkpointer: Any | None = None):
    """Build and compile the RCA graph.

    Args:
        checkpointer: a LangGraph checkpointer. Defaults to an in-process
            `MemorySaver`. Pass a persistent one (e.g. SqliteSaver) to keep the
            reasoning state across runs. Pass `False` to compile without one.
    """
    from langgraph.graph import END, START, StateGraph

    if checkpointer is None:
        from langgraph.checkpoint.memory import MemorySaver

        checkpointer = MemorySaver()

    g = StateGraph(RCAState)

    g.add_node(HYPOTHESIS_GENERATION, nodes.node_hypothesis_generation)
    g.add_node(EVIDENCE_RETRIEVAL, nodes.node_evidence_retrieval)
    g.add_node(EVIDENCE_WEIGHTING, nodes.node_evidence_weighting)
    g.add_node(REFINEMENT, nodes.node_refinement)
    g.add_node(RANKING, nodes.node_ranking)
    g.add_node(CALIBRATION, nodes.node_calibration)
    g.add_node(ABSTAIN_GATE, nodes.node_abstain_gate)

    g.add_edge(START, HYPOTHESIS_GENERATION)
    g.add_edge(HYPOTHESIS_GENERATION, EVIDENCE_RETRIEVAL)
    g.add_edge(EVIDENCE_RETRIEVAL, EVIDENCE_WEIGHTING)
    g.add_edge(EVIDENCE_WEIGHTING, REFINEMENT)
    g.add_conditional_edges(
        REFINEMENT,
        _route_after_refinement,
        {EVIDENCE_RETRIEVAL: EVIDENCE_RETRIEVAL, RANKING: RANKING},
    )
    g.add_edge(RANKING, CALIBRATION)
    g.add_edge(CALIBRATION, ABSTAIN_GATE)
    g.add_edge(ABSTAIN_GATE, END)

    return g.compile(checkpointer=checkpointer or None)


@lru_cache(maxsize=1)
def _default_graph():
    """Compile once per process (compilation is not free)."""
    return build_graph()


def run_case(case: PatientCase, *, thread_id: str | None = None) -> RankedDifferential:
    """Run the full RCA loop on one case and return the ranked differential.

    `thread_id` scopes the checkpointed state; it defaults to the case id so each
    case's reasoning history is retrievable on its own thread.
    """
    graph = _default_graph()
    config = {"configurable": {"thread_id": thread_id or case.case_id}}
    final = graph.invoke(initial_state(case), config=config)
    return final["differential"]
