"""Tests for the DDXPlus adapter.

They run on inline evidence metadata, so the suite stays fast and does not need
the ~90MB release CSV. The one test that touches real data is the mapping
integrity check against the serialised ontology.
"""

from __future__ import annotations

import pytest

from rca.data.ddxplus import (
    PATHOLOGY_TO_CAUSE,
    PRESENTATION,
    decode_evidence,
    decode_evidences,
    map_differential,
    row_to_case,
    validate_mapping,
)

EVIDENCES = {
    # binary symptom
    "E_91": {
        "question_en": "Do you have a fever (either felt or measured with a thermometer)?",
        "is_antecedent": False,
        "data_type": "B",
        "value_meaning": {},
    },
    # multi-valued symptom
    "E_55": {
        "question_en": "Do you feel pain somewhere?",
        "is_antecedent": False,
        "data_type": "M",
        "value_meaning": {
            "V_89": {"en": "lower chest"},
            "V_90": {"en": "ankle(R)"},
            "V_123": {"en": "nowhere"},
        },
    },
    # numeric categorical
    "E_56": {
        "question_en": "How intense is the pain?",
        "is_antecedent": False,
        "data_type": "C",
        "value_meaning": {},
    },
    # antecedent
    "E_130": {
        "question_en": "Do you have heart failure?",
        "is_antecedent": True,
        "data_type": "B",
        "value_meaning": {},
    },
}


# --------------------------------------------------------------------------- #
# Evidence decoding                                                            #
# --------------------------------------------------------------------------- #
def test_binary_evidence_decodes_without_value():
    question, value, antecedent = decode_evidence("E_91", EVIDENCES)
    assert question.endswith("thermometer)")  # trailing '?' stripped
    assert value is None
    assert antecedent is False


def test_multi_valued_evidence_resolves_the_value_meaning():
    question, value, _ = decode_evidence("E_55_@_V_89", EVIDENCES)
    assert question == "Do you feel pain somewhere"
    assert value == "lower chest"


def test_numeric_value_is_kept_verbatim():
    _, value, _ = decode_evidence("E_56_@_4", EVIDENCES)
    assert value == "4"


def test_antecedent_flag_is_read_from_metadata():
    *_, antecedent = decode_evidence("E_130", EVIDENCES)
    assert antecedent is True


def test_filler_values_are_dropped():
    """'nowhere' answers carry no clinical signal and must not reach the prompt."""
    assert decode_evidence("E_55_@_V_123", EVIDENCES) is None


def test_unknown_code_returns_none_rather_than_guessing():
    assert decode_evidence("E_99999", EVIDENCES) is None


def test_multi_values_are_grouped_into_one_line():
    """Regression: DDXPlus emits one token per selected value, so an ungrouped
    decode repeats the question stem for each answer and inflates the prompt."""
    hpi, _ = decode_evidences(["E_55_@_V_89", "E_55_@_V_90", "E_91"], EVIDENCES)

    pain = [line for line in hpi if line.startswith("Do you feel pain")]
    assert len(pain) == 1, f"question stem repeated: {pain}"
    assert pain[0] == "Do you feel pain somewhere: lower chest, ankle(R)"


def test_antecedents_are_separated_from_present_illness():
    hpi, antecedents = decode_evidences(["E_91", "E_130"], EVIDENCES)
    assert any("fever" in line for line in hpi)
    assert any("heart failure" in line for line in antecedents)
    assert not any("heart failure" in line for line in hpi)


# --------------------------------------------------------------------------- #
# Case construction                                                            #
# --------------------------------------------------------------------------- #
def _row(pathology: str = "Acute pulmonary edema", differential: str = "[]") -> dict:
    return {
        "AGE": "21",
        "SEX": "F",
        "PATHOLOGY": pathology,
        "EVIDENCES": "['E_91', 'E_55_@_V_89', 'E_130']",
        "DIFFERENTIAL_DIAGNOSIS": differential,
    }


def test_out_of_scope_pathology_is_skipped():
    """Only the mapped dyspnea pathologies may produce cases; anything else
    (Anemia subtypes, URTI, ...) must be dropped, not degraded."""
    assert row_to_case(_row("Cluster headache"), EVIDENCES, 0, "validate") is None


def test_row_becomes_a_dyspnea_case_with_gold_label():
    case = row_to_case(_row(), EVIDENCES, 7, "validate")
    assert case.case_id == "ddxplus_validate_7"
    assert case.presentation == PRESENTATION
    assert case.gold_root_cause == "Heart failure"
    assert case.provenance == "ddxplus:validate"
    assert case.demographics == {"age": 21, "sex": "female"}


def test_cases_carry_no_labs():
    """DDXPlus has no laboratory values at all. The adapter must expose that
    honestly rather than invent plausible ones."""
    case = row_to_case(_row(), EVIDENCES, 0, "validate")
    assert case.labs == []


def test_differential_is_mapped_and_deduplicated():
    """Two DDXPlus pathologies map to COPD/asthma; the reference differential must
    collapse them instead of double-counting."""
    raw = (
        "[['Acute COPD exacerbation / infection', 0.4], "
        "['Bronchospasm / acute asthma exacerbation', 0.3], "
        "['Pulmonary embolism', 0.2], ['Cluster headache', 0.1]]"
    )
    assert map_differential(raw) == ["COPD / asthma exacerbation", "Pulmonary embolism"]


def test_differential_preserves_rank_order():
    raw = "[['Pneumonia', 0.6], ['Acute pulmonary edema', 0.4]]"
    assert map_differential(raw) == ["Pneumonia / infection", "Heart failure"]


def test_malformed_differential_does_not_crash():
    assert map_differential("not a python literal") == []


# --------------------------------------------------------------------------- #
# Integrity against the real ontology                                          #
# --------------------------------------------------------------------------- #
def test_mapping_matches_the_ontology():
    """A typo in a cause label would produce cases whose gold answer the engine
    can never propose, silently destroying the evaluation."""
    assert validate_mapping() == []


def test_every_mapped_cause_exists_in_the_ontology():
    from rca.ontology.build import load_ontology
    from rca.ontology.graph import causes_for

    known = set(causes_for(load_ontology(), PRESENTATION))
    assert set(PATHOLOGY_TO_CAUSE.values()) <= known


@pytest.mark.parametrize("pathology", sorted(PATHOLOGY_TO_CAUSE))
def test_each_mapped_pathology_produces_a_case(pathology):
    case = row_to_case(_row(pathology), EVIDENCES, 0, "validate")
    assert case is not None
    assert case.gold_root_cause == PATHOLOGY_TO_CAUSE[pathology]
