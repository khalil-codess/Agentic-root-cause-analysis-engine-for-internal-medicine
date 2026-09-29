"""Evaluation metrics for the RCA engine.

Four families, because a diagnostic engine can fail in four different ways:

  **Accuracy**    -- is the right cause on the list at all? (top-k, DDx recall)
  **Calibration** -- when it says 0.8, is it right 80% of the time? (ECE, Brier)
  **Selectivity** -- does answering less make it wronger less? (risk-coverage, AURC)
  **Abstention**  -- does it defer on the cases it would have got *wrong*?

The last one is the safety metric and the easiest to fake: an engine that defers
on everything has zero risk and zero value. `abstention_quality` compares the two
groups directly, so a gate that defers indiscriminately is visibly no better than
chance.

Pure Python on purpose: these run on tens-to-hundreds of curated cases, and a
metric a reviewer can read line by line is worth more here than a vectorised one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import comb, sqrt

from rca.schemas import PatientCase, RankedDifferential


@dataclass(frozen=True)
class EvalRecord:
    """One evaluated case: what the engine said, and what was true."""

    case_id: str
    presentation: str
    ranked: list[str]  # causes, best first
    confidences: dict[str, float]
    gold_cause: str
    gold_differential: list[str] = field(default_factory=list)
    abstained: bool = False

    @classmethod
    def build(cls, differential: RankedDifferential, case: PatientCase) -> EvalRecord:
        if not case.gold_root_cause:
            raise ValueError(f"case {case.case_id} has no gold_root_cause to score against")
        return cls(
            case_id=case.case_id,
            presentation=case.presentation,
            ranked=[h.cause for h in differential.hypotheses],
            confidences={
                h.cause: (h.calibrated_confidence or 0.0) for h in differential.hypotheses
            },
            gold_cause=case.gold_root_cause,
            gold_differential=case.gold_differential,
            abstained=differential.abstained,
        )

    @property
    def top(self) -> str | None:
        return self.ranked[0] if self.ranked else None

    @property
    def correct(self) -> bool:
        """Whether top-1 is the true cause, *ignoring* whether the engine deferred."""
        return self.top == self.gold_cause

    @property
    def top_confidence(self) -> float:
        """Confidence attached to the *top-1 cause*, not the largest confidence.

        These coincide only while the ranking is sorted by confidence. Taking the
        maximum instead would pair the correctness of one cause with the
        confidence of another whenever it is not -- silently reporting a calibration
        error for a prediction that was never made.
        """
        return self.confidences.get(self.top, 0.0) if self.top else 0.0


# --------------------------------------------------------------------------- #
# Accuracy                                                                     #
# --------------------------------------------------------------------------- #
def top_k_accuracy(records: list[EvalRecord], k: int = 1) -> float:
    """Fraction of cases whose true cause appears in the top k."""
    if not records:
        return 0.0
    return sum(r.gold_cause in r.ranked[:k] for r in records) / len(records)


def ddx_recall(records: list[EvalRecord], k: int | None = None) -> float:
    """Mean fraction of the reference differential recovered in the top k.

    Top-1 accuracy rewards naming one cause; this rewards *reconstructing the
    differential*, which is what a clinician actually reasons over. Cases without
    a reference differential are skipped rather than scored as 0 -- absence of a
    reference is not a failure of the engine.

    Pass a `k`. With `k=None` the metric scores the engine's whole output, and an
    engine that proposes every candidate cause scores a trivial 1.0 -- measured on
    the 300 DDXPlus cases, both a competent and a deliberately weak runner scored
    1.000 unbounded while `k=3` separated them (0.613 vs 0.505). Unbounded recall
    is reported only as a sanity check that the gold causes were reachable at all.
    """
    scored = [r for r in records if r.gold_differential]
    if not scored:
        return 0.0
    total = 0.0
    for record in scored:
        predicted = set(record.ranked[:k] if k else record.ranked)
        reference = set(record.gold_differential)
        total += len(predicted & reference) / len(reference)
    return total / len(scored)


# --------------------------------------------------------------------------- #
# Calibration                                                                  #
# --------------------------------------------------------------------------- #
def expected_calibration_error(records: list[EvalRecord], bins: int = 10) -> float:
    """ECE over the top-1 confidence, equal-width bins.

    Each bin contributes |accuracy - mean confidence| weighted by its share of
    cases. 0 means the stated confidence matches the observed hit rate.
    """
    if not records:
        return 0.0

    buckets: list[list[EvalRecord]] = [[] for _ in range(bins)]
    for record in records:
        index = min(int(record.top_confidence * bins), bins - 1)
        buckets[index].append(record)

    error = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        accuracy = sum(r.correct for r in bucket) / len(bucket)
        confidence = sum(r.top_confidence for r in bucket) / len(bucket)
        error += (len(bucket) / len(records)) * abs(accuracy - confidence)
    return error


def brier_score(records: list[EvalRecord], labels: list[str] | None = None) -> float:
    """Multiclass Brier score -- mean squared error over the full label vector.

    Unlike ECE this punishes confidently backing the *wrong* cause, not just
    miscalibration, so the two are reported together. Lower is better; 0 is a
    perfect, perfectly confident prediction.
    """
    if not records:
        return 0.0

    if labels is None:
        labels = sorted({c for r in records for c in r.confidences} | {r.gold_cause for r in records})

    total = 0.0
    for record in records:
        for label in labels:
            predicted = record.confidences.get(label, 0.0)
            actual = 1.0 if label == record.gold_cause else 0.0
            total += (predicted - actual) ** 2
    return total / len(records)


# --------------------------------------------------------------------------- #
# Selectivity                                                                  #
# --------------------------------------------------------------------------- #
def risk_coverage_curve(records: list[EvalRecord], steps: int = 21) -> list[tuple[float, float]]:
    """[(coverage, selective risk)] as the confidence threshold sweeps upward.

    Answering only the confident cases should lower the error among those kept. A
    flat curve means the confidence carries no usable signal, whatever its ECE.
    """
    if not records:
        return []

    points: list[tuple[float, float]] = []
    for step in range(steps):
        threshold = step / (steps - 1)
        kept = [r for r in records if r.top_confidence >= threshold]
        if not kept:
            continue
        coverage = len(kept) / len(records)
        risk = sum(not r.correct for r in kept) / len(kept)
        points.append((coverage, risk))
    return points


def area_under_risk_coverage(records: list[EvalRecord], steps: int = 21) -> float:
    """AURC -- the risk-coverage curve as one number. Lower is better.

    Trapezoidal over coverage, so it summarises the whole selective-prediction
    trade-off instead of one arbitrary operating point.
    """
    curve = sorted(risk_coverage_curve(records, steps))
    if len(curve) < 2:
        return curve[0][1] if curve else 0.0

    area = span = 0.0
    for (c0, r0), (c1, r1) in zip(curve, curve[1:], strict=False):
        width = c1 - c0
        area += width * (r0 + r1) / 2
        span += width
    return area / span if span else curve[0][1]


# --------------------------------------------------------------------------- #
# Abstention                                                                   #
# --------------------------------------------------------------------------- #
@dataclass
class AbstentionQuality:
    """How well the gate separated the cases it could answer from the rest."""

    coverage: float  # share of cases answered
    risk_committed: float  # error rate among answered cases
    risk_abstained: float  # error rate the engine *would* have had on deferred cases
    lift: float  # risk_abstained - risk_committed; > 0 means the gate is useful
    n_committed: int
    n_abstained: int


def abstention_quality(records: list[EvalRecord]) -> AbstentionQuality:
    """Compare error rates on either side of the gate's decision.

    The metric that catches a lazy gate: deferring on everything drives
    `risk_committed` to zero but leaves `lift` at zero too, because the deferred
    group is no more error-prone than the answered one. A gate is only earning its
    keep when `lift` is clearly positive.
    """
    committed = [r for r in records if not r.abstained]
    abstained = [r for r in records if r.abstained]

    risk_committed = sum(not r.correct for r in committed) / len(committed) if committed else 0.0
    risk_abstained = sum(not r.correct for r in abstained) / len(abstained) if abstained else 0.0

    return AbstentionQuality(
        coverage=len(committed) / len(records) if records else 0.0,
        risk_committed=risk_committed,
        risk_abstained=risk_abstained,
        lift=risk_abstained - risk_committed,
        n_committed=len(committed),
        n_abstained=len(abstained),
    )


# --------------------------------------------------------------------------- #
# Report                                                                       #
# --------------------------------------------------------------------------- #
def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion -- the honest width of an accuracy.

    A bare "top-1 = 0.969" invites the reader to treat it as a settled fact. At
    n=32 that figure carries a 95% interval of roughly [0.84, 0.99], which is a
    different claim entirely. The normal approximation is not usable at these
    sample sizes or near 1.0, hence Wilson rather than Wald.
    """
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value on discordant pairs.

    The correct instrument for "is runner A better than runner B", because both
    runners answer the *same* cases: a paired test conditions on the cases both
    got right or both got wrong, which are uninformative, and looks only at the
    disagreements. Comparing two independent confidence intervals instead throws
    that pairing away and is markedly less powerful.

    Exact rather than chi-square: the discordant counts here are single digits,
    where the asymptotic approximation is not trustworthy.
    """
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_top1_comparison(
    a: list[EvalRecord], b: list[EvalRecord]
) -> dict[str, float | int]:
    """Compare two runners' top-1 accuracy on the cases they both answered.

    Returns the discordant counts and the exact p-value. `b_wins` counts cases
    the first runner got right and the second did not.
    """
    by_id_a = {r.case_id: r for r in a}
    by_id_b = {r.case_id: r for r in b}
    shared = sorted(set(by_id_a) & set(by_id_b))

    a_only = sum(1 for cid in shared if by_id_a[cid].correct and not by_id_b[cid].correct)
    b_only = sum(1 for cid in shared if by_id_b[cid].correct and not by_id_a[cid].correct)
    return {
        "n_paired": len(shared),
        "a_only": a_only,
        "b_only": b_only,
        "p_value": mcnemar_exact(a_only, b_only),
    }


def summarise(records: list[EvalRecord], *, bins: int = 10) -> dict[str, float | int]:
    """Every headline metric in one dict, ready to serialise into a report."""
    gate = abstention_quality(records)
    return {
        "n_cases": len(records),
        "top_1_accuracy": top_k_accuracy(records, 1),
        # Reported beside the point estimate, not on request: an accuracy quoted
        # without its width reads as more settled than the sample supports.
        "top_1_ci_low": wilson_interval(
            round(top_k_accuracy(records, 1) * len(records)), len(records)
        )[0],
        "top_1_ci_high": wilson_interval(
            round(top_k_accuracy(records, 1) * len(records)), len(records)
        )[1],
        "top_3_accuracy": top_k_accuracy(records, 3),
        "top_5_accuracy": top_k_accuracy(records, 5),
        "ddx_recall": ddx_recall(records),
        "ddx_recall_at_3": ddx_recall(records, 3),
        "ece": expected_calibration_error(records, bins),
        "brier": brier_score(records),
        "aurc": area_under_risk_coverage(records),
        "coverage": gate.coverage,
        "risk_committed": gate.risk_committed,
        "risk_abstained": gate.risk_abstained,
        "abstention_lift": gate.lift,
    }


def format_report(summary: dict[str, float | int], title: str = "RCA") -> str:
    """Render a summary as a fixed-width block for the terminal or the write-up."""
    lines = [title, "=" * max(len(title), 46)]
    order = [
        ("n_cases", "cases", "{:d}"),
        ("top_1_accuracy", "top-1 accuracy", "{:.3f}"),
        ("top_3_accuracy", "top-3 accuracy", "{:.3f}"),
        ("top_5_accuracy", "top-5 accuracy", "{:.3f}"),
        ("ddx_recall", "DDx recall", "{:.3f}"),
        ("ddx_recall_at_3", "DDx recall @3", "{:.3f}"),
        ("ece", "ECE (lower better)", "{:.3f}"),
        ("brier", "Brier (lower better)", "{:.3f}"),
        ("aurc", "AURC (lower better)", "{:.3f}"),
        ("coverage", "coverage (answered)", "{:.3f}"),
        ("risk_committed", "risk when answering", "{:.3f}"),
        ("risk_abstained", "risk if it had answered", "{:.3f}"),
        ("abstention_lift", "abstention lift (>0 good)", "{:+.3f}"),
    ]
    for key, label, fmt in order:
        if key in summary:
            lines.append(f"  {label:<28} {fmt.format(summary[key]):>8}")
    return "\n".join(lines)
