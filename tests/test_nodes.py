"""Unit tests for node internals that no mocked end-to-end run can cover.

`retrieval_query` is the seam where the ontology (snake_case ids) meets the KB
(narrative prose). A query can be perfectly well-formed and still retrieve the
wrong passages, so these tests pin the properties that were measured against the
live index — they need neither Qdrant nor an API key.
"""

from __future__ import annotations

from rca.agent.nodes import _humanize, render_case, retrieval_query
from rca.ontology.build import load_ontology
from rca.ontology.graph import findings_for_cause


def test_humanize_spells_out_identifiers():
    assert _humanize("urine_osmolality_high") == "urine osmolality high"


def test_query_omits_the_presentation_name(case):
    """Regression: retrieval is already filtered to the presentation in Qdrant, so
    the term adds no signal but crowds out cause-specific passages with the generic
    overview article. Measured: including it dropped "SIADH / Diagnosis" out of the
    top 4; removing it moved that passage to rank 1."""
    query = retrieval_query(case, "SIADH")
    assert "hyponatremia" not in query.lower()


def test_query_excludes_contradicting_findings(case):
    """Findings that argue *against* the cause must not steer its retrieval."""
    graph = load_ontology()
    against = findings_for_cause(graph, case.presentation, "SIADH", polarity="contradicts")
    assert against, "fixture assumes SIADH has contradicting findings in the ontology"

    query = retrieval_query(case, "SIADH")
    for finding in against:
        assert _humanize(finding) not in query, f"contradicting finding '{finding}' leaked in"


def test_query_includes_supporting_findings_in_prose(case):
    graph = load_ontology()
    supports = findings_for_cause(graph, case.presentation, "SIADH", polarity="supports")
    query = retrieval_query(case, "SIADH")

    assert "SIADH" in query
    assert any(_humanize(f) in query for f in supports)
    # Identifiers must be spelled out, never left as snake_case.
    assert "_" not in query


def test_query_carries_the_patients_abnormal_labs(case):
    query = retrieval_query(case, "SIADH")
    assert "serum sodium low" in query
    assert "serum osmolality low" in query
    # Normal labs are not discriminative and must not dilute the query.
    assert "serum potassium" not in query


def test_render_case_reports_lab_flags(case):
    rendered = render_case(case)
    assert "serum_sodium: 122.0 mmol/L (low)" in rendered
    assert "small cell lung carcinoma" in rendered
    assert "Presentation: hyponatremia" in rendered
