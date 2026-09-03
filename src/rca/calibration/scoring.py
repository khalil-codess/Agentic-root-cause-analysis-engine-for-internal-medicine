"""Bounded hypothesis scoring from two independent channels.

Replaces the Week-3 placeholder `sum(supporting) - sum(contradicting)`, which had
a units defect: an *unbounded* sum was being compared against thresholds written
as if they lived in [0,1], so `abstain_min_evidence` could never be tuned
meaningfully. Every score produced here is in [0, 1).

Two channels feed the score
---------------------------
1. **Retrieved evidence** — weights the model assigned to KB passages, already
   filtered by the citation guard, so only grounded items reach this point.
2. **The causal ontology** — clinician-curated edge strengths for the findings
   actually present in the patient's labs (see ontology/findings.py). This channel
   needs no LLM at all, which means a hypothesis keeps a defensible score even
   when the model contributes nothing.

Aggregation: saturating sum, `mass / (mass + scale)`
----------------------------------------------------
Noisy-OR is the textbook choice for pooling independent evidence, but it saturates
far too fast here: three items of weight ~0.85 give 1 - (0.15 x 0.2 x 0.1) = 0.997,
which flattens every well-evidenced hypothesis to ~1.0 and destroys the ranking
discrimination the differential exists to provide. The saturating sum stays
monotone in the evidence, remains bounded, and keeps hypotheses apart:
three such items give 2.55 / 4.55 = 0.56, a lone weak item 0.2 / 2.2 = 0.09.

`EVIDENCE_SCALE` is the evidence mass at which a hypothesis reaches 0.5. It is a
free parameter: **fit it on the calibration set, do not hand-tune it** to make a
particular case come out right.
"""

from __future__ import annotations

from rca.ontology.findings import matched_findings
from rca.schemas import Hypothesis, PatientCase

# Evidence mass at which support saturates to 0.5. Placeholder pending calibration.
EVIDENCE_SCALE = 2.0
# How much a curated ontology edge counts relative to a retrieved-evidence weight.
# < 1 because the ontology asserts a general association, while retrieved evidence
# is tied to this patient's findings. Also to be fit, not asserted.
ONTOLOGY_WEIGHT = 0.6


def saturate(mass: float, scale: float = EVIDENCE_SCALE) -> float:
    """Map an unbounded non-negative mass into [0, 1)."""
    if mass <= 0.0:
        return 0.0
    return mass / (mass + scale)


def evidence_mass(hypothesis: Hypothesis) -> tuple[float, float]:
    """(supporting, contradicting) mass from the model's grounded evidence."""
    return (
        sum(e.weight for e in hypothesis.supporting),
        sum(e.weight for e in hypothesis.contradicting),
    )


def ontology_mass(case: PatientCase, cause: str) -> tuple[float, float]:
    """(supporting, contradicting) mass from ontology edges whose finding is present.

    Independent of the LLM: derived from the patient's structured labs and the
    clinician-curated edge strengths.
    """
    supporting = contradicting = 0.0
    for _finding, polarity, strength in matched_findings(case, cause):
        if polarity == "supports":
            supporting += strength * ONTOLOGY_WEIGHT
        else:
            contradicting += strength * ONTOLOGY_WEIGHT
    return supporting, contradicting


def score_hypothesis(
    hypothesis: Hypothesis,
    case: PatientCase | None = None,
    *,
    scale: float = EVIDENCE_SCALE,
) -> float:
    """Score one hypothesis in [0, 1).

    Support and contradiction are saturated separately, then combined
    multiplicatively: ``support * (1 - contradiction)``. A strongly refuted cause
    is driven toward 0 however much supporting evidence it also carries, which is
    the behaviour a safety-critical differential needs — contradiction should not
    merely be subtracted away by piling on more support.

    `case` is optional so the function stays usable on a bare hypothesis (tests,
    baselines); without it only the evidence channel contributes.
    """
    support, against = evidence_mass(hypothesis)
    if case is not None:
        onto_support, onto_against = ontology_mass(case, hypothesis.cause)
        support += onto_support
        against += onto_against

    return saturate(support, scale) * (1.0 - saturate(against, scale))


def score_all(
    hypotheses: list[Hypothesis],
    case: PatientCase | None = None,
    *,
    scale: float = EVIDENCE_SCALE,
) -> list[Hypothesis]:
    """Return the hypotheses with `raw_score` filled in, ordered best first."""
    scored = [
        h.model_copy(update={"raw_score": score_hypothesis(h, case, scale=scale)})
        for h in hypotheses
    ]
    scored.sort(key=lambda h: h.raw_score, reverse=True)
    return scored
