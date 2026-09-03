"""Tests for the published-case-report corpus builder.

The value of this corpus is that its gold labels come from clinicians who treated
the patients. That value evaporates if a record states its own diagnosis, if a
mislabelled article slips through, or if rejections are hidden — so those are what
these tests pin, not the fetching.
"""

from __future__ import annotations

import pytest

from rca.data.case_reports import (
    CAUSE_QUERIES,
    Article,
    collect,
    extract,
    leaks_diagnosis,
    search,
)
from rca.data.synthetic import Critique
from rca.schemas import PatientCase

ARTICLE = Article(
    pmcid="1234567",
    title="Severe Euvolemic Hyponatremia Consistent With SIADH",
    body="A 68-year-old woman presented with three weeks of nausea. " * 40,
    licence="https://creativecommons.org/licenses/by/4.0/",
)

EXTRACTED = {
    "usable": True,
    "age": 68,
    "sex": "female",
    "hpi": "Three weeks of nausea and confusion; euvolaemic on examination.",
    "pmh": ["small cell lung carcinoma"],
    "medications": ["amlodipine"],
    "labs": [
        {"name": "Serum Sodium", "value": 122, "unit": "mmol/L",
         "reference_low": 135, "reference_high": 145},
        {"name": "urine osmolality", "value": 420, "unit": "mOsm/kg",
         "reference_low": 50, "reference_high": 1200},
    ],
}


def _accepts(cause: str) -> Critique:
    return Critique(internally_consistent=True, most_likely_cause=cause,
                    discriminating=True, problems=[])


# --------------------------------------------------------------------------- #
# Query design                                                                 #
# --------------------------------------------------------------------------- #
def test_every_mapped_cause_exists_in_the_ontology():
    """A query keyed to a cause the engine cannot propose would build an
    evaluation set the engine is guaranteed to fail."""
    from rca.ontology.build import load_ontology
    from rca.ontology.graph import causes_for

    for presentation, cause in CAUSE_QUERIES:
        assert cause in causes_for(load_ontology(), presentation), f"{cause!r} not in ontology"


def test_queries_target_titles_not_free_text():
    """A term matched anywhere in the body retrieves articles that merely mention
    the condition. The label comes from the query, so the query must be specific."""
    for query in CAUSE_QUERIES.values():
        assert "[Title]" in query


def test_all_three_presentations_are_covered():
    """This corpus exists because DDXPlus covers only dyspnoea."""
    assert {presentation for presentation, _ in CAUSE_QUERIES} == {
        "hyponatremia", "anaemia", "dyspnea"
    }


def test_an_unmapped_cause_searches_for_nothing():
    assert search("hyponatremia", "Cause that does not exist") == []


# --------------------------------------------------------------------------- #
# Extraction                                                                   #
# --------------------------------------------------------------------------- #
def test_extraction_records_the_source_and_its_licence(monkeypatch):
    """Provenance must carry the article and its licence: the corpus is only usable
    because these are open-access, and a reader has to be able to check that."""
    from rca.llm import client

    monkeypatch.setattr(client, "complete_json", lambda *a, **k: EXTRACTED)
    case = extract(ARTICLE, "hyponatremia", "SIADH")

    assert "PMC1234567" in case.provenance
    assert "creativecommons.org" in case.provenance
    assert case.gold_root_cause == "SIADH"


def test_lab_names_are_normalised_to_the_schema_convention(monkeypatch):
    """"Serum Sodium" must become `serum_sodium`, or the contextual finding rules
    in ontology/findings.py will never match it."""
    from rca.llm import client

    monkeypatch.setattr(client, "complete_json", lambda *a, **k: EXTRACTED)
    case = extract(ARTICLE, "hyponatremia", "SIADH")

    assert {lab.name for lab in case.labs} == {"serum_sodium", "urine_osmolality"}
    assert case.lab("serum_sodium").flag == "low"


def test_an_article_without_an_individual_patient_is_skipped(monkeypatch):
    """Reviews and series have no single patient to reason about. Inventing one
    would put fabricated data in the evaluation set."""
    from rca.llm import client

    monkeypatch.setattr(client, "complete_json", lambda *a, **k: {**EXTRACTED, "usable": False})
    assert extract(ARTICLE, "hyponatremia", "SIADH") is None


# --------------------------------------------------------------------------- #
# The diagnosis must not leak                                                  #
# --------------------------------------------------------------------------- #
def test_a_record_naming_its_own_diagnosis_is_detected():
    """The article states the diagnosis throughout; only the prompt keeps it out of
    the record, and a prompt is an instruction rather than a guarantee. A record
    that answers itself makes both the critique and the evaluation meaningless."""
    leaking = PatientCase(
        case_id="c", presentation="anaemia",
        hpi="Fatigue and pallor consistent with haemolytic anaemia.",
        gold_root_cause="Haemolytic anaemia",
    )
    assert "haemolytic" in leaks_diagnosis(leaking, "Haemolytic anaemia")


def test_a_clean_record_does_not_trip_the_leak_check():
    clean = PatientCase(
        case_id="c", presentation="anaemia",
        hpi="Fatigue, pallor and dark urine for two weeks.",
        gold_root_cause="Haemolytic anaemia",
    )
    assert leaks_diagnosis(clean, "Haemolytic anaemia") == []


def test_common_words_in_a_cause_label_are_not_treated_as_leaks():
    """"Anaemia of chronic disease" shares "chronic" and "disease" with ordinary
    clinical prose; flagging those would reject every usable record."""
    case = PatientCase(
        case_id="c", presentation="anaemia",
        hpi="A patient with chronic kidney disease and progressive fatigue.",
        gold_root_cause="Anaemia of chronic disease / inflammation",
    )
    assert leaks_diagnosis(case, "Anaemia of chronic disease / inflammation") == []


# --------------------------------------------------------------------------- #
# The collection gate                                                          #
# --------------------------------------------------------------------------- #
@pytest.fixture
def patched(monkeypatch):
    """Stub the network so collection is testable offline."""

    def _apply(*, verdict_cause="SIADH", extracted=None, article=ARTICLE):
        from rca.data import case_reports, synthetic
        from rca.llm import client

        monkeypatch.setattr(case_reports, "search", lambda *a, **k: ["1234567", "7654321"])
        monkeypatch.setattr(case_reports, "fetch", lambda pmcid: article)
        monkeypatch.setattr(client, "complete_json", lambda *a, **k: extracted or EXTRACTED)
        monkeypatch.setattr(synthetic, "critique", lambda case: _accepts(verdict_cause))

    return _apply


def test_a_case_the_critique_reads_differently_is_rejected(patched):
    """Two independent signals: the query says SIADH, the blind critique reads the
    record. Disagreement means the label is unsafe."""
    patched(verdict_cause="Hypovolaemic hyponatraemia")
    kept, rejected = collect("hyponatremia", "SIADH", wanted=2, pool=2, delay=0)

    assert kept == []
    assert rejected and all("reads as" in reason for _, reason in rejected)


def test_agreement_between_the_two_signals_accepts_the_case(patched):
    patched(verdict_cause="SIADH")
    kept, _ = collect("hyponatremia", "SIADH", wanted=2, pool=2, delay=0)

    assert len(kept) == 2
    assert all(case.gold_root_cause == "SIADH" for case in kept)


def test_collection_stops_once_enough_cases_are_accepted(patched):
    patched(verdict_cause="SIADH")
    kept, _ = collect("hyponatremia", "SIADH", wanted=1, pool=2, delay=0)
    assert len(kept) == 1


def test_an_article_with_no_open_full_text_is_reported_not_skipped_silently(monkeypatch):
    """A corpus builder that quietly drops what it cannot handle hides exactly the
    bias a reader needs in order to judge the result."""
    from rca.data import case_reports

    monkeypatch.setattr(case_reports, "search", lambda *a, **k: ["1234567"])
    monkeypatch.setattr(case_reports, "fetch", lambda pmcid: None)

    kept, rejected = collect("hyponatremia", "SIADH", wanted=1, pool=1, delay=0)
    assert kept == []
    assert rejected == [("1234567", "no open full text")]


def test_a_leaking_record_is_rejected_before_the_critique_sees_it(patched):
    leaking = {**EXTRACTED, "hpi": "Presented with findings typical of SIADH."}
    patched(extracted=leaking, verdict_cause="SIADH")

    kept, rejected = collect("hyponatremia", "SIADH", wanted=1, pool=1, delay=0)
    assert kept == []
    assert any("names its own diagnosis" in reason for _, reason in rejected)
