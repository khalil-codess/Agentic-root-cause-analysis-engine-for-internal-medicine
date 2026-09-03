"""Tests for finding extraction and bounded hypothesis scoring.

These cover the two Week-5 fixes: connecting the ontology to structured case data
(it was previously unreachable), and replacing the unbounded score that made the
abstention thresholds untunable.
"""

from __future__ import annotations

import pytest

from rca.calibration.scoring import (
    EVIDENCE_SCALE,
    evidence_mass,
    ontology_mass,
    saturate,
    score_all,
    score_hypothesis,
)
from rca.ontology.findings import CONTEXTUAL_RULES, findings_from_labs, matched_findings
from rca.schemas import Evidence, Hypothesis, LabValue, PatientCase


def _ev(weight: float, polarity: str = "supports") -> Evidence:
    return Evidence(
        text="x", polarity=polarity, source_passage_id="p", citation="c", weight=weight
    )


# --------------------------------------------------------------------------- #
# Finding extraction                                                           #
# --------------------------------------------------------------------------- #
def test_contextual_rule_beats_the_reference_range_flag(case):
    """Regression, and the reason this module exists.

    Urine osmolality 420 sits inside the physiological range 50-1200, so the
    LabValue flag says `normal`. Clinically, in a hyponatraemic patient, it is
    inappropriately concentrated — the SIADH criterion.
    """
    assert case.lab("urine_osmolality").flag == "normal"
    assert "urine_osmolality_high" in findings_from_labs(case)


def test_contextual_rule_suppresses_a_contradictory_flag():
    """Precedence must be real, not decorative.

    BNP 90 pg/mL against a reference ceiling of 50 flags `high`, while the
    clinical rule-out cut-off (<100) says `bnp_normal`. Without precedence the
    case would emit *both*, asserting the patient's BNP is simultaneously normal
    and high — and the ontology would then support and contradict heart failure
    at once.
    """
    case = PatientCase(
        case_id="bnp_conflict",
        presentation="dyspnea",
        labs=[LabValue(name="bnp", value=90, unit="pg/mL", reference_low=0, reference_high=50)],
    )
    findings = findings_from_labs(case)

    assert case.lab("bnp").flag == "high"
    assert "bnp_normal" in findings
    assert "bnp_high" not in findings, "reference-range flag leaked past the clinical rule"


def test_aliases_reconcile_the_two_vocabularies():
    """Ontology says `haemoglobin`, a case may spell it `hemoglobin`.

    Exercised on a measurement with **no** contextual rule, so the alias is the
    only thing that can produce the ontology's spelling.
    """
    case = PatientCase(
        case_id="alias",
        presentation="anaemia",
        labs=[
            LabValue(name="hemoglobin", value=8.0, unit="g/dL", reference_low=12, reference_high=16)
        ],
    )
    findings = findings_from_labs(case)

    assert "haemoglobin_low" in findings
    assert "hemoglobin_low" not in findings


def test_plasma_osmolality_alias_matches_the_ontology(case):
    """The ontology keys on `plasma_osmolality`; the case says `serum_osmolality`."""
    assert "plasma_osmolality_low" in findings_from_labs(case)


def test_schwartz_bartter_cutoffs_are_applied(case):
    """Urine sodium 55 mmol/L is above the >40 criterion."""
    assert "urine_sodium_high" in findings_from_labs(case)


def test_normal_labs_produce_no_finding(case):
    findings = findings_from_labs(case)
    assert not any(f.startswith("serum_potassium") for f in findings)
    assert not any(f.startswith("serum_creatinine") for f in findings)


def test_ontology_supports_siadh_for_this_case(case):
    matched = matched_findings(case, "SIADH")
    findings = {f for f, _, _ in matched}
    assert {"urine_osmolality_high", "urine_sodium_high"} <= findings
    assert all(polarity == "supports" for _, polarity, _ in matched)


def test_ontology_contradicts_pseudohyponatraemia_for_this_case(case):
    """Low plasma osmolality rules pseudohyponatraemia out — it is defined by a
    *normal* osmolality. The ontology must express that without any LLM."""
    matched = matched_findings(case, "Pseudohyponatraemia / translocational")
    assert any(
        finding == "plasma_osmolality_low" and polarity == "contradicts"
        for finding, polarity, _ in matched
    )


def test_every_contextual_rule_names_its_clinical_source():
    """Each threshold is a clinical assertion and must be traceable for review."""
    for rules in CONTEXTUAL_RULES.values():
        for rule in rules:
            assert rule.source, f"rule {rule.finding} has no documented source"


# --------------------------------------------------------------------------- #
# Bounded scoring                                                              #
# --------------------------------------------------------------------------- #
def test_saturate_is_bounded_and_monotone():
    assert saturate(0.0) == 0.0
    assert 0.0 < saturate(0.2) < saturate(2.0) < saturate(100.0) < 1.0


def test_score_never_leaves_the_unit_interval():
    """The Week-3 defect: an unbounded sum compared against thresholds in [0,1]."""
    huge = Hypothesis(cause="SIADH", supporting=[_ev(1.0) for _ in range(50)])
    assert 0.0 <= score_hypothesis(huge) < 1.0


def test_more_supporting_evidence_scores_higher():
    weak = Hypothesis(cause="SIADH", supporting=[_ev(0.2)])
    strong = Hypothesis(cause="SIADH", supporting=[_ev(0.9), _ev(0.8)])
    assert score_hypothesis(strong) > score_hypothesis(weak)


def test_contradiction_scales_the_score_rather_than_subtracting_from_it():
    """The defining property of the multiplicative form.

    Under ``support * (1 - contradiction)`` a fixed amount of contradiction removes
    a fixed *proportion* of the score, so the surviving fraction is identical
    whatever the support. Subtracting a saturated contradiction instead would hurt
    weakly supported hypotheses far more than strongly supported ones, and would
    clip to zero — this test fails under that formulation.
    """
    contradiction = [_ev(0.5, "contradicts")]
    weak = Hypothesis(cause="SIADH", supporting=[_ev(0.3)])
    strong = Hypothesis(cause="SIADH", supporting=[_ev(0.9), _ev(0.9), _ev(0.9)])

    weak_ratio = score_hypothesis(
        weak.model_copy(update={"contradicting": contradiction})
    ) / score_hypothesis(weak)
    strong_ratio = score_hypothesis(
        strong.model_copy(update={"contradicting": contradiction})
    ) / score_hypothesis(strong)

    assert weak_ratio == pytest.approx(strong_ratio)
    assert 0.0 < weak_ratio < 1.0


def test_heavy_contradiction_outweighs_heavy_support():
    supported = Hypothesis(cause="SIADH", supporting=[_ev(0.9), _ev(0.9)])
    refuted = supported.model_copy(update={"contradicting": [_ev(0.9, "contradicts")] * 3})
    assert score_hypothesis(refuted) < score_hypothesis(supported) / 2


def test_refuted_only_hypothesis_scores_zero():
    refuted = Hypothesis(cause="SIADH", contradicting=[_ev(0.8, "contradicts")])
    assert score_hypothesis(refuted) == 0.0


def test_scores_stay_distinguishable_rather_than_saturating(case):
    """Noisy-OR was rejected because three ~0.85 items collapse to ~0.997, which
    flattens the ranking. The chosen aggregation must keep hypotheses apart."""
    three = Hypothesis(cause="SIADH", supporting=[_ev(0.9), _ev(0.8), _ev(0.85)])
    assert score_hypothesis(three) < 0.9, "aggregation saturates too fast to rank"


def test_ontology_channel_works_without_any_evidence(case):
    """A hypothesis the model said nothing about still scores from the ontology
    alone — the curated edges are usable without an LLM."""
    bare = Hypothesis(cause="SIADH")
    assert evidence_mass(bare) == (0.0, 0.0)
    assert ontology_mass(case, "SIADH")[0] > 0.0
    assert score_hypothesis(bare, case) > 0.0


def test_case_context_changes_the_score(case):
    hypothesis = Hypothesis(cause="SIADH", supporting=[_ev(0.5)])
    assert score_hypothesis(hypothesis, case) > score_hypothesis(hypothesis, None)


def test_score_all_orders_best_first(case):
    hypotheses = [
        Hypothesis(cause="Hypovolaemic hyponatraemia", supporting=[_ev(0.2)]),
        Hypothesis(cause="SIADH", supporting=[_ev(0.9), _ev(0.8)]),
    ]
    ranked = score_all(hypotheses, case)
    assert [h.cause for h in ranked] == ["SIADH", "Hypovolaemic hyponatraemia"]
    assert ranked[0].raw_score > ranked[1].raw_score


def test_scale_is_the_half_way_point():
    """EVIDENCE_SCALE documents itself: that much mass scores 0.5."""
    assert saturate(EVIDENCE_SCALE) == pytest.approx(0.5)
