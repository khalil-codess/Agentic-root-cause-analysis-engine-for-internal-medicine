"""Shared fixtures: a mocked LLM and a mocked retriever, so the whole agent runs
offline (no Anthropic key, no Qdrant server) and deterministically.

The mocks are deliberately *adversarial*: the fake model emits one cause that is
not in the ontology and one piece of evidence citing a passage id that was never
retrieved. Tests then assert the guards catch both — a mock that only returns
well-behaved output would prove nothing.
"""

from __future__ import annotations

import pytest

from rca.kb.retriever import RetrievedPassage
from rca.schemas import LabValue, PatientCase

# Ids the fake model is allowed to cite; anything else must be rejected.
HALLUCINATED_ID = "p_does_not_exist"


@pytest.fixture(scope="session", autouse=True)
def _ontology_built():
    """Build the causal ontology once if it has not been serialised yet, so the
    suite is self-contained on a fresh clone."""
    from config.settings import settings

    if not settings.ontology_path.exists():
        from rca.ontology.build import build_and_save

        build_and_save()


@pytest.fixture
def case() -> PatientCase:
    """Textbook SIADH: euvolemic hypotonic hyponatremia with concentrated urine."""
    return PatientCase(
        case_id="hypo_001",
        presentation="hyponatremia",
        demographics={"age": 68, "sex": "F"},
        hpi="3 weeks of nausea and confusion, no oedema, normal skin turgor, euvolemic on exam.",
        pmh=["small cell lung carcinoma"],
        labs=[
            LabValue(name="serum_sodium", value=122, unit="mmol/L", reference_low=135, reference_high=145),
            LabValue(name="serum_osmolality", value=258, unit="mOsm/kg", reference_low=275, reference_high=295),
            LabValue(name="urine_osmolality", value=420, unit="mOsm/kg", reference_low=50, reference_high=1200),
            LabValue(name="urine_sodium", value=55, unit="mmol/L"),
        ],
        gold_root_cause="SIADH",
    )


@pytest.fixture
def passages() -> dict[str, list[RetrievedPassage]]:
    """KB passages the fake retriever returns, per cause."""
    return {
        "SIADH": [
            RetrievedPassage(
                passage_id="p_siadh_dx",
                presentation="hyponatremia",
                source="Wikipedia — SIADH",
                section="Diagnosis",
                text=(
                    "Diagnosis is based on low serum osmolality with inappropriately concentrated "
                    "urine (urine osmolality > 100 mOsm/kg) and urine sodium > 40 mmol/L in a "
                    "euvolemic patient."
                ),
                citation="Wikipedia — SIADH — Diagnosis [https://en.wikipedia.org/wiki/SIADH]",
                score=0.91,
                vetted=True,
            ),
            RetrievedPassage(
                passage_id="p_siadh_cause",
                presentation="hyponatremia",
                source="Wikipedia — SIADH",
                section="Causes",
                text="Small cell lung carcinoma is a classic cause of ectopic ADH secretion.",
                citation="Wikipedia — SIADH — Causes [https://en.wikipedia.org/wiki/SIADH]",
                score=0.84,
                vetted=True,
            ),
        ],
        "Hypovolaemic hyponatraemia": [
            RetrievedPassage(
                passage_id="p_hypovol",
                presentation="hyponatremia",
                source="Wikipedia — Hyponatremia",
                section="True hyponatremia",
                text=(
                    "Hypovolemic hyponatremia is accompanied by clinical signs of volume depletion "
                    "such as reduced skin turgor and low urine sodium (< 20 mmol/L)."
                ),
                citation="Wikipedia — Hyponatremia — True hyponatremia [https://en.wikipedia.org/wiki/Hyponatremia]",
                score=0.62,
                vetted=True,
            )
        ],
    }


@pytest.fixture
def mock_agent(monkeypatch, passages):
    """Patch the LLM and the retriever the agent nodes reach through.

    Nodes call `client.complete_json` / `retriever.retrieve` via their modules, so
    patching the module attribute intercepts every node.
    """
    from rca.agent import nodes
    from rca.calibration import verbalized
    from rca.kb import retriever as retriever_mod
    from rca.llm import client as client_mod

    def fake_complete_json(system, user, schema, **kwargs):
        # Verbalized confidence is elicited during calibration. Without a branch
        # for it the mock falls through to the weighting reply, `elicit` finds no
        # assessments, and the blending path is traversed but never exercised —
        # tests that pass while covering nothing.
        if system is verbalized.SYSTEM:
            return {
                "assessments": [
                    {
                        "cause": "SIADH",
                        "confidence": 0.9,
                        "would_change_my_mind": "A urine sodium below 20 mmol/L.",
                        "question_for_patient": "Have you had your urine tested, and were you told the result?",
                    },
                    {
                        "cause": "Hypovolaemic hyponatraemia",
                        "confidence": 0.1,
                        "would_change_my_mind": "Postural hypotension on examination.",
                        "question_for_patient": "Do you feel dizzy or light-headed when you stand up?",
                    },
                ]
            }

        if system is nodes.SYSTEM_HYPOTHESIS:
            return {
                "hypotheses": [
                    {"cause": "SIADH", "rationale": "Euvolemic hyponatremia with known SCLC."},
                    {"cause": "Hypovolaemic hyponatraemia", "rationale": "Consider volume depletion."},
                    # Not in the ontology for this presentation -> must be rejected.
                    {"cause": "Cerebral salt wasting", "rationale": "Off-list cause."},
                ]
            }

        cause = user.splitlines()[0].replace("Candidate root cause under evaluation: ", "").strip()
        if cause == "SIADH":
            return {
                "rationale": "Euvolemic hypotonic hyponatremia with concentrated urine and SCLC.",
                "evidence": [
                    {
                        "text": "Urine osmolality 420 mOsm/kg is inappropriately concentrated for serum osmolality 258.",
                        "polarity": "supports",
                        "source_passage_id": "p_siadh_dx",
                        "weight": 0.9,
                    },
                    {
                        "text": "Urine sodium 55 mmol/L (> 40) in a euvolemic patient.",
                        "polarity": "supports",
                        "source_passage_id": "p_siadh_dx",
                        "weight": 0.8,
                    },
                    {
                        "text": "Known small cell lung carcinoma, a classic ectopic ADH source.",
                        "polarity": "supports",
                        "source_passage_id": "p_siadh_cause",
                        "weight": 0.85,
                    },
                    {
                        # Cites a passage that was never retrieved -> must be rejected,
                        # and its large weight must not reach the score.
                        "text": "Fabricated claim with an invented source.",
                        "polarity": "supports",
                        "source_passage_id": HALLUCINATED_ID,
                        "weight": 0.99,
                    },
                ],
            }
        # Hypovolaemia: only contradicting evidence -> refuted but kept.
        return {
            "rationale": "Volume status argues against hypovolaemia.",
            "evidence": [
                {
                    "text": "Urine sodium 55 mmol/L far exceeds the < 20 expected in hypovolaemia; skin turgor normal.",
                    "polarity": "contradicts",
                    "source_passage_id": "p_hypovol",
                    "weight": 0.8,
                }
            ],
        }

    def fake_retrieve(query, presentation, k=None):
        for cause, items in passages.items():
            if query.startswith(cause):
                return items
        return []

    monkeypatch.setattr(client_mod, "complete_json", fake_complete_json)
    monkeypatch.setattr(retriever_mod, "retrieve", fake_retrieve)
