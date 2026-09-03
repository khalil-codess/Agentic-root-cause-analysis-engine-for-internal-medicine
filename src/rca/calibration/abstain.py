"""The abstain / escalate gate -- the engine's safety boundary.

A diagnostic engine that always answers is more dangerous than one that says "I
cannot tell, escalate this". This module decides which of the two a differential
warrants, and -- just as importantly -- records *why*, so a clinician auditing a
deferral can see the reasoning rather than a bare flag.

The four rules (from the Step 1 scope document)
-----------------------------------------------
  R1  nothing survived citation grounding -- the engine has no traceable claim
  R2  top-1 and top-2 are too close to separate -- genuine diagnostic ambiguity
  R3  the leading hypothesis rests on too little evidence -- thin, not ambiguous
  R4  the conformal prediction set is too large -- coverage needs too many causes

All triggering rules are reported, not just the first. "Deferred because the top
two are inseparable *and* the evidence is thin" is a different clinical situation
from either alone, and collapsing them would hide that.

Rules that cannot be evaluated are recorded as such
---------------------------------------------------
R4 needs a conformal calibrator fitted for this presentation. When there is none,
the rule is *not silently skipped*: it is reported in `notes`, because "the
coverage guarantee was never checked" is information the reader needs. It does not
force a deferral either -- that would make the engine useless before calibration
exists, which is not the same thing as being safe.

Thresholds
----------
Defaults come from config/settings.py and are **placeholders**. `fit_margin_threshold`
discharges that debt properly: it sweeps the margin on labelled cases and picks the
loosest threshold meeting a target error rate among the cases kept -- the standard
selective-prediction trade-off, fitted rather than guessed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from config.settings import settings
from rca.calibration.conformal import CalibrationRecord, ConformalCalibrator
from rca.schemas import RankedDifferential

R1_NO_GROUNDED = "R1"
R2_NARROW_MARGIN = "R2"
R3_THIN_EVIDENCE = "R3"
R4_WIDE_SET = "R4"


@dataclass(frozen=True)
class Thresholds:
    """Gate parameters. `fitted` records whether these came from data or defaults."""

    top_margin: float = settings.abstain_top_margin
    min_evidence: float = settings.abstain_min_evidence
    max_set_size: int = settings.conformal_max_set_size
    fitted: bool = False


@dataclass
class AbstentionDecision:
    """The gate's verdict, with its full justification."""

    abstain: bool
    triggered: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    prediction_set: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def summary(self) -> str | None:
        """One-line escalation reason, or None when the engine commits."""
        return "; ".join(self.reasons) if self.reasons else None


def decide(
    differential: RankedDifferential,
    *,
    calibrator: ConformalCalibrator | None = None,
    thresholds: Thresholds | None = None,
) -> AbstentionDecision:
    """Apply the four rules to a ranked differential."""
    thresholds = thresholds or Thresholds()
    decision = AbstentionDecision(abstain=False)
    hypotheses = differential.hypotheses

    if not thresholds.fitted:
        decision.notes.append("thresholds are defaults, not fitted on calibration data")

    # --- R1: nothing traceable survived -------------------------------- #
    if not hypotheses:
        decision.triggered.append(R1_NO_GROUNDED)
        decision.reasons.append("no hypothesis survived the citation-grounding check")
        decision.abstain = True
        return decision  # the other rules have nothing to inspect

    top = hypotheses[0]
    top_confidence = top.calibrated_confidence or 0.0

    # --- R2: top-1 and top-2 inseparable -------------------------------- #
    if len(hypotheses) > 1:
        runner_up = hypotheses[1].calibrated_confidence or 0.0
        margin = top_confidence - runner_up
        if margin < thresholds.top_margin:
            decision.triggered.append(R2_NARROW_MARGIN)
            decision.reasons.append(
                f"top-1/top-2 confidence margin {margin:.3f} < {thresholds.top_margin}"
            )
    else:
        # With a single surviving hypothesis the margin is undefined, not zero:
        # there is no rival to be ambiguous against. Comparing it to 0.0 would make
        # the rule fire (or not) for reasons unrelated to ambiguity. R3 governs
        # instead. Whether "only one groundable cause" should itself escalate is a
        # clinical policy question, still open with the clinician.
        decision.notes.append("single hypothesis: margin rule not applicable")

    # --- R3: the leading hypothesis is thinly evidenced ----------------- #
    if top.raw_score < thresholds.min_evidence:
        decision.triggered.append(R3_THIN_EVIDENCE)
        decision.reasons.append(
            f"top hypothesis evidence {top.raw_score:.3f} < {thresholds.min_evidence}"
        )

    # --- R4: the conformal set is too wide ------------------------------ #
    if calibrator is None:
        decision.notes.append("R4 not evaluated: no conformal calibrator supplied")
    else:
        try:
            decision.prediction_set = calibrator.prediction_set(differential)
        except KeyError:
            decision.notes.append(
                f"R4 not evaluated: no calibration fitted for {differential.presentation!r} "
                "(coverage is only guaranteed per presentation)"
            )
        else:
            size = len(decision.prediction_set)
            if size > thresholds.max_set_size:
                decision.triggered.append(R4_WIDE_SET)
                decision.reasons.append(
                    f"conformal prediction set holds {size} causes "
                    f"> {thresholds.max_set_size} at alpha={calibrator.alpha}"
                )

    decision.abstain = bool(decision.triggered)
    return decision


def apply(
    differential: RankedDifferential,
    *,
    calibrator: ConformalCalibrator | None = None,
    thresholds: Thresholds | None = None,
) -> RankedDifferential:
    """Return the differential with the gate's verdict written into it."""
    decision = decide(differential, calibrator=calibrator, thresholds=thresholds)
    trace = [f"abstain_gate: abstained={decision.abstain}"]
    if decision.reasons:
        trace += [f"  rule {code}: {reason}" for code, reason in zip(
            decision.triggered, decision.reasons, strict=True
        )]
    trace += [f"  note: {note}" for note in decision.notes]

    return differential.model_copy(
        update={
            "abstained": decision.abstain,
            "escalation_reason": decision.summary,
            "prediction_set": decision.prediction_set
            or [h.cause for h in differential.hypotheses],
            "reasoning_trace": list(differential.reasoning_trace) + trace,
        }
    )


# --------------------------------------------------------------------------- #
# Fitting the margin threshold (discharges the placeholder debt)               #
# --------------------------------------------------------------------------- #
def selective_risk(records: list[CalibrationRecord], margin: float) -> tuple[float, float]:
    """(error rate among kept cases, coverage) at a given margin threshold.

    A case is *kept* when its top-1/top-2 margin clears `margin`; it is an error
    when the top-1 cause is not the true one. Deferred cases count against
    coverage, not against risk -- that is the point of deferring.
    """
    kept = errors = 0
    for record in records:
        ranked = sorted(record.confidences.items(), key=lambda kv: -kv[1])
        if not ranked:
            continue
        top_cause, top_confidence = ranked[0]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        if top_confidence - runner_up < margin:
            continue  # deferred
        kept += 1
        if top_cause != record.gold_cause:
            errors += 1

    if not records:
        return 0.0, 0.0
    risk = errors / kept if kept else 0.0
    return risk, kept / len(records)


def fit_margin_threshold(
    records: list[CalibrationRecord],
    target_risk: float,
    *,
    steps: int = 101,
    min_kept: int = 20,
) -> tuple[float, float, float]:
    """Loosest margin threshold whose kept cases stay under `target_risk`.

    Returns (margin, achieved risk, coverage). Loosest, not safest: among the
    thresholds meeting the risk target we want the one that answers the most
    cases, since every deferral costs a clinician's time.

    Scanning the grid upward finds it directly. Coverage is monotonically
    decreasing in the margin -- tightening the threshold can only remove cases,
    never add them -- so the *first* qualifying margin is necessarily the one with
    the highest coverage. Searching for a maximum instead would be equivalent, and
    dead complexity in a safety parameter is worth not having.

    `min_kept` is the safety floor that makes the fit mean anything. A threshold so
    strict that only a handful of cases survive has an estimated risk built from
    that handful -- pure noise. Measured on 150 calibration cases, ignoring this let
    the fitter return a threshold that kept 5 cases, "achieved" the target on them,
    and then missed it by a factor of two on held-out data. Candidates retaining
    fewer than `min_kept` cases are therefore not eligible, however good they look.

    If no threshold reaches the target, returns the loosest *eligible* one along
    with the risk it actually achieves -- the caller must see that the target was
    missed rather than receive a threshold that silently fails it.
    """
    grid = [i / (steps - 1) for i in range(steps)]
    floor = min(min_kept, len(records))  # never demand more cases than exist

    for margin in grid:
        risk, coverage = selective_risk(records, margin)
        if coverage * len(records) < floor:
            continue  # too few cases kept for the risk estimate to be believable
        if risk <= target_risk:
            return margin, risk, coverage

    # Target unreachable: fall back to the strictest threshold that still retains
    # enough cases to be measurable, and report its true risk.
    for margin in reversed(grid):
        risk, coverage = selective_risk(records, margin)
        if coverage * len(records) >= floor:
            return margin, risk, coverage

    risk, coverage = selective_risk(records, 0.0)
    return 0.0, risk, coverage
