"""RCAState — the persisted state that flows through the LangGraph machine.

This is the single object every node reads from and writes to. LangGraph merges
the partial dict a node returns into the running state; for keys that should
*accumulate* across nodes (the inspectable reasoning trace) we attach a reducer
via `Annotated[..., operator.add]`, which is LangGraph's convention.

Design choices:
- Plain `TypedDict` (from `typing`), so this module imports with **no** langgraph
  dependency — it stays testable offline and the graph wiring lives in graph.py.
- `total=False`: nodes return only the keys they change; everything else is
  carried forward untouched.
- Rich, typed fields (not loose dicts) so the whole reasoning chain is auditable,
  which is the Step 3 requirement.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from rca.kb.retriever import RetrievedPassage
from rca.schemas import Hypothesis, PatientCase, RankedDifferential


class RCAState(TypedDict, total=False):
    """State passed between the 7 nodes of the RCA graph.

    The flow: ``hypothesis_generation -> evidence_retrieval -> evidence_weighting
    -> refinement -> ranking -> calibration -> abstain_gate``.
    """

    # --- input (set once at entry) --------------------------------------- #
    case: PatientCase

    # --- hypothesis_generation ------------------------------------------- #
    # Candidate causes allowed for this presentation (from the ontology) — the
    # generator may only propose causes drawn from this bounded list.
    candidate_causes: list[str]
    # The causes the LLM actually put forward, as typed Hypothesis objects.
    hypotheses: list[Hypothesis]

    # --- evidence_retrieval ---------------------------------------------- #
    # KB passages retrieved per cause, kept for citation grounding + audit.
    retrieved: dict[str, list[RetrievedPassage]]

    # --- refinement loop ------------------------------------------------- #
    # How many refinement passes have run, to bound the conditional loop.
    refinement_count: int
    # Whether the last refinement decided the differential still needs work.
    needs_refinement: bool

    # --- ranking / calibration / abstain --------------------------------- #
    # The engine's final output, assembled progressively by the later nodes.
    differential: RankedDifferential

    # --- audit ----------------------------------------------------------- #
    # Human-readable log, one line per node; accumulated (never overwritten).
    reasoning_trace: Annotated[list[str], operator.add]


def initial_state(case: PatientCase) -> RCAState:
    """Build the entry state for a case (only the input is set)."""
    return RCAState(
        case=case,
        refinement_count=0,
        reasoning_trace=[f"input: case={case.case_id} presentation={case.presentation}"],
    )
