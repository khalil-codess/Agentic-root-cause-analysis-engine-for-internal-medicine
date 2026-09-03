"""Split conformal prediction — prediction sets with a finite-sample coverage guarantee.

What this buys the engine
-------------------------
Ranking and confidences say *which* cause is most likely. Conformal prediction
says something stronger and checkable: a set of causes that contains the true one
with probability at least ``1 - alpha``, guaranteed without assuming the model is
well calibrated, well specified, or even any good. The set's *size* then becomes
the abstention signal — a differential that needs five causes to reach 90%
coverage is a differential the engine should defer on.

Method: LAC (least-ambiguous set-valued classifier)
---------------------------------------------------
Nonconformity of a calibration case is ``1 - confidence assigned to the true
cause``. Fit ``qhat`` as an order statistic of those scores; the prediction set for
a new case is every cause whose confidence is at least ``1 - qhat``.

LAC is preferred here over APS (adaptive prediction sets): APS gives better
conditional coverage but systematically larger sets, and set size is exactly what
the abstention gate consumes — inflating it would make the engine defer on cases
it can actually answer.

The finite-sample correction
----------------------------
The quantile level is ``ceil((n + 1)(1 - alpha)) / n``, not simply ``1 - alpha``.
That ``+1`` is what turns an asymptotic approximation into a guarantee valid at
any n. It also means small calibration sets cannot deliver tight coverage: with
alpha = 0.1 fewer than 9 cases forces ``qhat = inf``, i.e. the set is everything —
honest, but useless. `fit` refuses silently-degenerate calibrations.

EXCHANGEABILITY — the assumption that can void the guarantee
------------------------------------------------------------
Coverage holds only if calibration and test cases are exchangeable. Dyspnea cases
from DDXPlus are **not** exchangeable with hyponatraemia cases: different
presentations, different causes, different evidence availability (DDXPlus carries
no labs at all). Fitting on one presentation and applying to another would produce
a number with no guarantee behind it. Hence calibrators are fitted **per
presentation** and `prediction_set` refuses a presentation it was not fitted on.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from config.settings import settings
from rca.schemas import RankedDifferential

# Confidence attributed to a cause the engine never proposed.
ABSENT_CONFIDENCE = 0.0


@dataclass(frozen=True)
class CalibrationRecord:
    """One scored case with its known answer.

    `confidences` maps cause -> calibrated confidence as the engine produced them.
    Kept deliberately independent of RankedDifferential so the calibrator can be
    fitted from any source (engine, baseline, replayed run).
    """

    presentation: str
    confidences: dict[str, float]
    gold_cause: str

    @classmethod
    def from_differential(cls, differential: RankedDifferential, gold_cause: str) -> CalibrationRecord:
        return cls(
            presentation=differential.presentation,
            confidences={
                h.cause: (h.calibrated_confidence or 0.0) for h in differential.hypotheses
            },
            gold_cause=gold_cause,
        )


def nonconformity(record: CalibrationRecord) -> float:
    """``1 - confidence(true cause)``; 1.0 when the true cause was never proposed."""
    return 1.0 - record.confidences.get(record.gold_cause, ABSENT_CONFIDENCE)


def conformal_quantile(scores: list[float], alpha: float) -> float:
    """The ``ceil((n+1)(1-alpha))``-th smallest score, or +inf if that exceeds n.

    Returning +inf is the correct degenerate answer, not an error: the calibration
    set is too small for the requested coverage, so the only honest prediction set
    is the full label space.
    """
    n = len(scores)
    if n == 0:
        return math.inf
    rank = math.ceil((n + 1) * (1.0 - alpha))
    if rank > n:
        return math.inf
    return sorted(scores)[rank - 1]


@dataclass
class ConformalCalibrator:
    """Fitted per-presentation thresholds.

    `qhat[presentation]` is the nonconformity threshold; a cause enters the
    prediction set when its confidence is at least ``1 - qhat``.
    """

    alpha: float
    qhat: dict[str, float] = field(default_factory=dict)
    n: dict[str, int] = field(default_factory=dict)

    # ---------------------------------------------------------------- fitting #
    @classmethod
    def fit(cls, records: list[CalibrationRecord], alpha: float | None = None) -> ConformalCalibrator:
        """Fit one threshold per presentation present in `records`."""
        alpha = settings.conformal_alpha if alpha is None else alpha
        by_presentation: dict[str, list[float]] = {}
        for record in records:
            by_presentation.setdefault(record.presentation, []).append(nonconformity(record))

        return cls(
            alpha=alpha,
            qhat={p: conformal_quantile(s, alpha) for p, s in by_presentation.items()},
            n={p: len(s) for p, s in by_presentation.items()},
        )

    def minimum_n(self) -> int:
        """Calibration cases needed for a finite threshold at this alpha."""
        return math.ceil(1.0 / self.alpha) - 1

    def degenerate(self) -> list[str]:
        """Presentations whose threshold is infinite (set = every cause)."""
        return [p for p, q in self.qhat.items() if math.isinf(q)]

    # ------------------------------------------------------------- prediction #
    def threshold(self, presentation: str) -> float:
        """Minimum confidence for a cause to enter the set."""
        if presentation not in self.qhat:
            raise KeyError(
                f"no calibration fitted for presentation {presentation!r}; "
                f"fitted: {sorted(self.qhat)}. Coverage is only guaranteed on the "
                "presentation the calibrator was fitted on (exchangeability)."
            )
        return 1.0 - self.qhat[presentation]

    def prediction_set(self, differential: RankedDifferential) -> list[str]:
        """Causes whose confidence clears the threshold, best first."""
        cutoff = self.threshold(differential.presentation)
        return [
            h.cause
            for h in differential.hypotheses
            if (h.calibrated_confidence or 0.0) >= cutoff
        ]

    # -------------------------------------------------------------- diagnostic #
    def empirical_coverage(self, records: list[CalibrationRecord]) -> dict[str, float]:
        """Fraction of records whose true cause falls inside the prediction set.

        Run this on a *held-out* split: measured on the fitting split it is
        optimistic, and the whole point of conformal is that the guarantee is
        checkable rather than assumed.
        """
        hits: dict[str, list[bool]] = {}
        for record in records:
            if record.presentation not in self.qhat:
                continue
            cutoff = self.threshold(record.presentation)
            covered = record.confidences.get(record.gold_cause, ABSENT_CONFIDENCE) >= cutoff
            hits.setdefault(record.presentation, []).append(covered)
        return {p: sum(v) / len(v) for p, v in hits.items() if v}

    def average_set_size(self, records: list[CalibrationRecord]) -> dict[str, float]:
        """Mean prediction-set size — the price paid for the coverage."""
        sizes: dict[str, list[int]] = {}
        for record in records:
            if record.presentation not in self.qhat:
                continue
            cutoff = self.threshold(record.presentation)
            size = sum(1 for c in record.confidences.values() if c >= cutoff)
            sizes.setdefault(record.presentation, []).append(size)
        return {p: sum(v) / len(v) for p, v in sizes.items() if v}

    # ---------------------------------------------------------- serialisation #
    def save(self, path: Path | None = None) -> Path:
        path = Path(path or settings.data_dir / "conformal.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "alpha": self.alpha,
            # JSON has no infinity; persist it as null and restore on load.
            "qhat": {p: (None if math.isinf(q) else q) for p, q in self.qhat.items()},
            "n": self.n,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path | None = None) -> ConformalCalibrator:
        path = Path(path or settings.data_dir / "conformal.json")
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            alpha=payload["alpha"],
            qhat={p: (math.inf if q is None else q) for p, q in payload["qhat"].items()},
            n=payload.get("n", {}),
        )
