"""Shared data contracts (pydantic v2).

Single source of truth for the objects that flow through the whole pipeline:
structured patient input -> retrieved evidence -> weighed hypotheses -> ranked
differential with calibrated confidence and an abstain/escalate decision.

Every downstream module (kb, ontology, agent, calibration, eval) imports these
types rather than passing around loose dicts, so the reasoning chain stays typed
and auditable.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# The 3 target presentations fixed with the clinician (must match presentations.yaml keys).
Presentation = Literal["hyponatremia", "anaemia", "dyspnea"]
Polarity = Literal["supports", "contradicts"]


# --------------------------------------------------------------------------- #
# Patient input                                                               #
# --------------------------------------------------------------------------- #
class LabValue(BaseModel):
    """A single structured laboratory result."""

    name: str  # e.g. "serum_sodium", "mcv", "bnp"
    value: float
    unit: str | None = None
    reference_low: float | None = None
    reference_high: float | None = None

    @property
    def flag(self) -> Literal["low", "normal", "high", "unknown"]:
        """Coarse abnormality flag used by feature extraction."""
        if self.reference_low is not None and self.value < self.reference_low:
            return "low"
        if self.reference_high is not None and self.value > self.reference_high:
            return "high"
        if self.reference_low is None and self.reference_high is None:
            return "unknown"
        return "normal"


class PatientCase(BaseModel):
    """Structured clinical picture — the input to the RCA engine."""

    case_id: str
    presentation: Presentation
    demographics: dict[str, str | int | float] = Field(default_factory=dict)
    hpi: str = ""  # history of present illness (free text)
    pmh: list[str] = Field(default_factory=list)  # past medical history
    labs: list[LabValue] = Field(default_factory=list)
    medications: list[str] = Field(default_factory=list)
    comorbidities: list[str] = Field(default_factory=list)
    # Optional gold labels for evaluation cases (never shown to the agent).
    gold_root_cause: str | None = None
    # Reference differential, best-first — the causes a clinician (or the dataset)
    # considers plausible. Enables DDx recall, not just top-1 accuracy.
    gold_differential: list[str] = Field(default_factory=list)
    # Where the case came from, e.g. "ddxplus:validate" or "clinician-curated".
    provenance: str | None = None

    def lab(self, name: str) -> LabValue | None:
        """Convenience lookup by lab name."""
        return next((l for l in self.labs if l.name == name), None)


# --------------------------------------------------------------------------- #
# Evidence & hypotheses                                                       #
# --------------------------------------------------------------------------- #
class Evidence(BaseModel):
    """One piece of evidence for/against a candidate cause, grounded in the KB.

    `source_passage_id` and `citation` are mandatory for grounded evidence:
    the citation-constrained agent rejects any evidence that cannot point back
    to a retrieved passage (see agent/citations.py).
    """

    text: str  # the finding/claim, e.g. "urine osmolality 320 mOsm/kg (elevated)"
    polarity: Polarity
    source_passage_id: str | None = None  # retrieved KB passage id
    citation: str | None = None  # human-readable citation (source + section)
    weight: float = Field(default=0.5, ge=0.0, le=1.0)  # strength of this evidence

    @property
    def is_grounded(self) -> bool:
        return self.source_passage_id is not None and self.citation is not None


class Hypothesis(BaseModel):
    """A candidate root cause with its evidence chain and scores."""

    cause: str  # cause name (must exist in the presentation's ontology)
    cui: str | None = None  # UMLS/SNOMED concept id, filled by ontology resolution
    supporting: list[Evidence] = Field(default_factory=list)
    contradicting: list[Evidence] = Field(default_factory=list)
    raw_score: float = 0.0  # aggregated supports - contradicts (calibration/scoring.py)
    calibrated_confidence: float | None = None  # in [0,1] after calibration
    rationale: str = ""  # short natural-language justification (cited)

    @property
    def all_grounded(self) -> bool:
        """True if every piece of evidence is grounded in a KB passage."""
        return all(e.is_grounded for e in self.supporting + self.contradicting)


# --------------------------------------------------------------------------- #
# Output                                                                       #
# --------------------------------------------------------------------------- #
class RankedDifferential(BaseModel):
    """The engine's output: ranked causes + calibration + safety-gate decision."""

    case_id: str
    presentation: Presentation
    hypotheses: list[Hypothesis] = Field(default_factory=list)  # sorted best-first
    abstained: bool = False
    escalation_reason: str | None = None  # why the system deferred, if it did
    # Conformal prediction set (cause names) at the configured coverage level.
    prediction_set: list[str] = Field(default_factory=list)
    reasoning_trace: list[str] = Field(default_factory=list)  # inspectable node log

    @property
    def top(self) -> Hypothesis | None:
        return self.hypotheses[0] if self.hypotheses else None

    def top_k(self, k: int) -> list[Hypothesis]:
        return self.hypotheses[:k]
