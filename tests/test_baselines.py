"""Tests for the non-agentic baselines.

A baseline only means something if the comparison against it is fair. These tests
pin the two things that make it fair — both runners are bounded by the same
candidate list, and both produce confidences on the same scale as the engine — and
the two things that make it *informative*: the baselines really are weaker in the
specific ways under test, rather than accidentally weaker in others.
"""

from __future__ import annotations

import pytest

from rca.baselines import retrieval_only, single_prompt
from rca.baselines.common import UNEXPLAINED_MASS, build_differential, candidate_causes
from rca.kb.retriever import RetrievedPassage
from rca.schemas import PatientCase

DYSPNEA_CAUSES = None  # filled by the fixture below


@pytest.fixture
def case() -> PatientCase:
    from rca.schemas import LabValue

    return PatientCase(
        case_id="b1",
        presentation="hyponatremia",
        hpi="Euvolaemic, three weeks of nausea.",
        labs=[LabValue(name="serum_sodium", value=122, reference_low=135, reference_high=145)],
        gold_root_cause="SIADH",
    )


@pytest.fixture
def passages() -> list[RetrievedPassage]:
    return [
        RetrievedPassage(
            passage_id=f"p_{i}",
            presentation="hyponatremia",
            source="StatPearls — SIADH",
            section="Evaluation",
            text=f"passage {i}",
            citation=f"StatPearls — SIADH — Evaluation [{i}]",
            score=0.9 - i / 100,
            vetted=True,
        )
        for i in range(4)
    ]


def _reply(items):
    return {"differential": items}


# --------------------------------------------------------------------------- #
# Fair comparison                                                              #
# --------------------------------------------------------------------------- #
def test_off_list_causes_are_rejected(case):
    """Baselines are bounded by the same ontology the engine is. A baseline free to
    invent cause names would score near zero on string match alone, and the engine
    would appear to win for the wrong reason."""
    trace: list[str] = []
    differential = build_differential(
        case,
        [
            {"cause": "SIADH", "confidence": 0.9, "rationale": "r"},
            {"cause": "Cerebral salt wasting", "confidence": 0.8, "rationale": "off-list"},
        ],
        trace=trace,
    )
    assert [h.cause for h in differential.hypotheses] == ["SIADH"]
    assert any("off-list" in line for line in trace)


def test_confidences_reserve_mass_for_none_of_the_above(case):
    """Same normalisation as the engine's calibration node. Without the reserve, a
    baseline returning one cause at 1.0 would look perfectly calibrated by
    construction and beat the engine on ECE for free."""
    differential = build_differential(
        case, [{"cause": "SIADH", "confidence": 1.0, "rationale": "r"}], trace=[]
    )
    expected = 1.0 / (1.0 + UNEXPLAINED_MASS)
    assert differential.top.calibrated_confidence == pytest.approx(expected)
    assert differential.top.calibrated_confidence < 1.0


def test_differential_is_ordered_best_first(case):
    differential = build_differential(
        case,
        [
            {"cause": "Hypovolaemic hyponatraemia", "confidence": 0.2, "rationale": "r"},
            {"cause": "SIADH", "confidence": 0.9, "rationale": "r"},
        ],
        trace=[],
    )
    assert [h.cause for h in differential.hypotheses][0] == "SIADH"
    scores = [h.raw_score for h in differential.hypotheses]
    assert scores == sorted(scores, reverse=True)


def test_duplicate_causes_collapse(case):
    differential = build_differential(
        case,
        [
            {"cause": "SIADH", "confidence": 0.9, "rationale": "first"},
            {"cause": "SIADH", "confidence": 0.4, "rationale": "repeat"},
        ],
        trace=[],
    )
    assert len(differential.hypotheses) == 1


def test_baselines_do_not_claim_an_abstention_they_never_made(case):
    """Baselines have no safety gate; that is what the comparison is about. The
    field stays false rather than being faked to look comparable."""
    differential = build_differential(
        case, [{"cause": "SIADH", "confidence": 0.9, "rationale": "r"}], trace=[]
    )
    assert differential.abstained is False
    assert differential.escalation_reason is None


# --------------------------------------------------------------------------- #
# single_prompt — no grounding at all                                          #
# --------------------------------------------------------------------------- #
def test_single_prompt_never_touches_the_knowledge_base(monkeypatch, case):
    """The point of this baseline is the absence of retrieval. If it ever queried
    the KB it would stop isolating the value of grounding."""
    from rca.kb import retriever
    from rca.llm import client

    def explode(*_args, **_kwargs):
        raise AssertionError("single_prompt must not retrieve")

    monkeypatch.setattr(retriever, "retrieve", explode)
    monkeypatch.setattr(
        client, "complete_json",
        lambda *a, **k: _reply([{"cause": "SIADH", "confidence": 0.8, "rationale": "r"}]),
    )

    differential = single_prompt.run(case)
    assert differential.top.cause == "SIADH"
    assert all(h.supporting == [] for h in differential.hypotheses)


def test_single_prompt_offers_the_full_candidate_list(monkeypatch, case):
    seen = {}

    def capture(system, user, schema, **kwargs):
        seen["user"] = user
        return _reply([{"cause": "SIADH", "confidence": 0.8, "rationale": "r"}])

    from rca.llm import client

    monkeypatch.setattr(client, "complete_json", capture)
    single_prompt.run(case)

    for cause in candidate_causes("hyponatremia"):
        assert cause in seen["user"]


# --------------------------------------------------------------------------- #
# retrieval_only — RAG without the agent                                       #
# --------------------------------------------------------------------------- #
def test_retrieval_only_issues_one_shared_query_not_one_per_cause(monkeypatch, case, passages):
    """Per-hypothesis retrieval is part of what the agentic loop contributes.
    Giving it to the baseline would hide that contribution."""
    from rca.kb import retriever
    from rca.llm import client

    calls = {"n": 0}

    def counted(query, presentation, k=None):
        calls["n"] += 1
        return passages

    monkeypatch.setattr(retriever, "retrieve", counted)
    monkeypatch.setattr(
        client, "complete_json",
        lambda *a, **k: _reply(
            [{"cause": "SIADH", "confidence": 0.8, "rationale": "r", "cited_passages": ["p_0"]}]
        ),
    )

    retrieval_only.run(case)
    assert calls["n"] == 1, "one pooled query, not one per candidate cause"


def test_retrieval_only_keeps_unverifiable_citations_and_flags_them(monkeypatch, case, passages):
    """The difference under test: the engine rejects a claim it cannot trace, this
    baseline keeps it and marks it, so a reviewer can count what the guard would
    have caught."""
    from rca.kb import retriever
    from rca.llm import client

    monkeypatch.setattr(retriever, "retrieve", lambda *a, **k: passages)
    monkeypatch.setattr(
        client, "complete_json",
        lambda *a, **k: _reply(
            [
                {
                    "cause": "SIADH",
                    "confidence": 0.8,
                    "rationale": "r",
                    "cited_passages": ["p_0", "p_does_not_exist"],
                }
            ]
        ),
    )

    differential = retrieval_only.run(case)
    citations = [e.citation for e in differential.top.supporting]

    assert "p_0" in citations, "a real passage id survives unchanged"
    assert any("UNVERIFIED" in c for c in citations), "a fabricated id must be marked, not dropped"
    assert any("never retrieved" in line for line in differential.reasoning_trace)


def test_retrieval_only_query_uses_the_case_not_a_cause_name(case):
    query = retrieval_only.build_query(case)
    assert "serum sodium low" in query
    assert "SIADH" not in query


def test_retrieval_only_survives_a_model_that_cites_nothing(monkeypatch, case, passages):
    from rca.kb import retriever
    from rca.llm import client

    monkeypatch.setattr(retriever, "retrieve", lambda *a, **k: passages)
    monkeypatch.setattr(
        client, "complete_json",
        lambda *a, **k: _reply([{"cause": "SIADH", "confidence": 0.8, "rationale": "r"}]),
    )

    differential = retrieval_only.run(case)
    assert differential.top.cause == "SIADH"
    assert differential.top.supporting == []
