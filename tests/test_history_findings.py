"""The history must reach the ontology, not just the laboratory panel.

Measured before `HISTORY_FINDINGS` existed: across all 300 DDXPlus cases the
engine derived **zero** ontology findings. Not few -- zero. Of the 35 findings
the ontology links to a dyspnoea cause, only four were reachable at all, and all
four were laboratory values that this corpus does not carry. The causal ontology,
the project's differentiator over a plain RAG baseline, was inert on the entire
corpus it was being benchmarked on.

These tests pin the mapping to the fields it reads and to the ontology it must
address, so a rename on either side fails here rather than silently going quiet
again.
"""

from __future__ import annotations

import json
import pathlib

import pytest

from rca.ontology.build import load_ontology
from rca.ontology.findings import (
    HISTORY_FINDINGS,
    findings_for,
    findings_from_history,
)
from rca.schemas import PatientCase


def _case(**kw) -> PatientCase:
    base = dict(
        case_id="t1",
        presentation="dyspnea",
        age=60,
        sex="F",
        hpi="",
        pmh=[],
        comorbidities=[],
        medications=[],
        labs=[],
    )
    base.update(kw)
    return PatientCase.model_validate(base)


# --------------------------------------------------------------------------- #
# The mapping addresses the real ontology                                      #
# --------------------------------------------------------------------------- #
def test_every_mapped_finding_exists_in_the_ontology():
    """A key that matches no node is a dead mapping -- the exact defect this
    module was written to repair, and it raises no error on its own."""
    graph = load_ontology()
    known = {
        node.split("finding:", 1)[1]
        for node, data in graph.nodes(data=True)
        if data.get("kind") == "finding"
    }
    unknown = sorted(set(HISTORY_FINDINGS) - known)
    assert unknown == [], f"mapped findings absent from the ontology: {unknown}"


# --------------------------------------------------------------------------- #
# All three fields are read                                                    #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("field", ["pmh", "comorbidities"])
def test_list_history_fields_are_read(field):
    case = _case(**{field: ["Do you have heart failure"]})
    assert "cardiac_history" in findings_from_history(case)


def test_the_narrative_is_read_too():
    case = _case(hpi="Patient reports wheezing on exhalation for three days.")
    assert "wheeze" in findings_from_history(case)


def test_findings_for_includes_the_history_channel():
    """The regression guard: the mapping can be correct and still contribute
    nothing if `findings_for` never calls it. That is how the medication edges
    stayed dead."""
    case = _case(pmh=["Do you smoke cigarettes"])
    assert "smoking_history" in findings_for(case)


# --------------------------------------------------------------------------- #
# Real DDXPlus phrasing resolves                                               #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("evidence", "expected"),
    [
        ("Do you have heart failure", "cardiac_history"),
        ("Have you ever had fluid in your lungs", "heart_failure_history"),
        ("Are your symptoms worse when lying down and alleviated while sitting up", "orthopnoea"),
        ("Do you have swelling in one or more areas of your body", "peripheral_oedema"),
        ("Do you have a cough that produces colored or more abundant sputum", "productive_cough"),
        ("Do you have a fever", "fever"),
        ("Do you smoke cigarettes", "smoking_history"),
        ("Have you noticed a wheezing sound when you exhale", "wheeze"),
        ("Have you had surgery within the last month", "risk_factor_vte"),
        ("Have you traveled out of the country in the last 4 weeks", "risk_factor_vte"),
        ("Do you have an active cancer", "risk_factor_vte"),
        ("Do you have chronic kidney failure", "nephrotic_history"),
    ],
)
def test_ddxplus_phrasing_resolves(evidence, expected):
    """Terms are pinned to the corpus's own wording, verbatim. Paraphrasing the
    corpus into the test would let the mapping pass here and match nothing in
    production."""
    assert expected in findings_from_history(_case(pmh=[evidence]))


def test_a_plain_cough_is_not_a_productive_cough():
    """Precision over coverage: a false finding injects a clinician-weighted edge
    that was never earned, which is worse than a missing one."""
    case = _case(pmh=["Do you have a cough"])
    assert "productive_cough" not in findings_from_history(case)


def test_an_empty_history_yields_nothing():
    assert findings_from_history(_case()) == set()


# --------------------------------------------------------------------------- #
# The corpus-level claim                                                       #
# --------------------------------------------------------------------------- #
def test_the_ontology_is_no_longer_inert_on_ddxplus():
    """The measurement this change exists for, asserted rather than remembered.

    The floor is deliberately far below the observed value (296/300 cases, 4.06
    findings each): this pins "the channel carries signal", not a specific tuning.
    """
    paths = sorted(pathlib.Path("data/ddxplus/cases").glob("*.json"))
    if len(paths) < 50:
        pytest.skip("DDXPlus corpus not present in this checkout")

    cases = [PatientCase.model_validate(json.loads(p.read_text(encoding="utf-8"))) for p in paths]
    with_findings = sum(1 for c in cases if findings_for(c))

    assert with_findings > len(cases) // 2, (
        f"only {with_findings}/{len(cases)} DDXPlus cases derive any ontology "
        "finding; the causal channel is inert on this corpus"
    )


# --------------------------------------------------------------------------- #
# Negation                                                                     #
# --------------------------------------------------------------------------- #
def test_a_negated_finding_is_not_asserted():
    """The defect that made this necessary, on the reference case's own wording.

    "no oedema" produced the finding `oedema`, which the ontology links to SIADH
    as *contradicting* at 0.6 -- the mapping argued against the correct cause
    using a phrase that says the opposite.
    """
    case = _case(hpi="She is clinically euvolaemic: no oedema, normal skin turgor.")
    assert "oedema" not in findings_from_history(case)


def test_negation_stops_at_the_clause_boundary():
    """Scope must be bounded in both directions: too wide and the turgor is
    negated too, too narrow and only the first of two negated items is caught."""
    case = _case(hpi="No vomiting, no diarrhoea, reports wheezing on exhalation.")
    found = findings_from_history(case)
    assert "gi_losses_history" not in found, "a negated item escaped the cue"
    assert "wheeze" in found, "negation leaked past the clause into an asserted finding"


def test_one_affirmative_mention_is_enough():
    """A history that denies a finding on admission and records it later still
    asserts it."""
    case = _case(hpi="No productive cough on admission. He now has purulent sputum.")
    assert "productive_cough" in findings_from_history(case)


@pytest.mark.parametrize(
    "phrasing",
    [
        "Patient denies wheezing.",
        "No wheezing noted.",
        "Chest is clear without wheezing.",
        "Negative for wheezing.",
    ],
)
def test_common_negation_phrasings_are_caught(phrasing):
    assert "wheeze" not in findings_from_history(_case(hpi=phrasing))


def test_a_negation_does_not_reach_across_history_items():
    """`pmh` entries are separate assertions; joining them must not let a denial
    in one silence the next."""
    case = _case(pmh=["No history of wheezing", "Do you smoke cigarettes"])
    found = findings_from_history(case)
    assert "wheeze" not in found
    assert "smoking_history" in found, "a negation leaked into the following history item"
