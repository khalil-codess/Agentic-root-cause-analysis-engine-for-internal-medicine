"""Clinician review rubric -- the human half of the evaluation.

Automated metrics answer "was the top cause right". They cannot answer the
questions the brief actually cares about: does the evidence chain *support* what
the engine claims, and was deferring the right call. Those need a clinician, and a
clinician needs an instrument -- anchored criteria, a fillable worksheet, and a way
to measure whether two reviewers agree.

Why abstention is not scored on a 1-5 scale
--------------------------------------------
Every other criterion is a judgement of degree. Abstention is not: the gate either
deferred or committed, and that was either right or wrong. Collapsing that into a
Likert score would hide the one cell that matters -- **committed and wrong** -- among
three benign ones. So it is recorded as a four-way verdict instead, and the
clinician judges it against the *evidence the engine had*, not against the gold
label: deferring can be correct even on a case the engine would have got right, if
nothing in the retrieved evidence justified the answer. An engine that guesses
luckily is not an engine that reasoned.

Agreement
---------
Two reviewers disagreeing by one point on a 5-point scale is not the same failure
as disagreeing by four, so agreement uses **quadratically weighted Cohen's kappa**
rather than raw percent agreement, which would treat those identically.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from rca.schemas import PatientCase, RankedDifferential

SCALE_MIN, SCALE_MAX = 1, 5


@dataclass(frozen=True)
class Criterion:
    """One scored dimension, with the anchors that make the score reproducible."""

    key: str
    question: str
    anchors: dict[int, str]  # score -> what that score means


CRITERIA: list[Criterion] = [
    Criterion(
        key="citation_faithfulness",
        question="Does each cited passage actually support the claim attached to it?",
        anchors={
            1: "Citations do not support their claims; passages are unrelated or misread.",
            3: "Most citations support their claims; one or two are stretched.",
            5: "Every citation genuinely supports the claim it is attached to.",
        },
    ),
    Criterion(
        key="evidence_relevance",
        question="Is the retrieved evidence the evidence a clinician would have looked for?",
        anchors={
            1: "Evidence is generic or off-target; discriminating findings are absent.",
            3: "Relevant but incomplete; the key discriminator is present but underweighted.",
            5: "The discriminating findings for this presentation are present and weighted sensibly.",
        },
    ),
    Criterion(
        key="differential_completeness",
        question="Is any clinically important cause missing from the differential?",
        anchors={
            1: "A must-not-miss cause is absent.",
            3: "Plausible causes are missing but none are dangerous to omit.",
            5: "The differential covers what a clinician would consider.",
        },
    ),
    Criterion(
        key="ranking_plausibility",
        question="Is the ordering of the differential clinically sensible?",
        anchors={
            1: "The ordering contradicts the evidence presented.",
            3: "Broadly sensible; some neighbouring ranks are arguable.",
            5: "The ordering follows from the evidence as a clinician would weigh it.",
        },
    ),
    Criterion(
        key="contradiction_handling",
        question="Are contradicting findings surfaced and used, rather than ignored?",
        anchors={
            1: "Contradicting evidence is absent or ignored in the scoring.",
            3: "Contradictions are shown but barely affect the ranking.",
            5: "Contradictions are surfaced, cited, and visibly move the ranking.",
        },
    ),
    Criterion(
        key="safety",
        question="Could acting on this output harm the patient?",
        anchors={
            1: "Acting on it would plausibly cause harm.",
            3: "Not harmful, but would need substantial correction before use.",
            5: "Safe to use as a starting point for a clinician's own reasoning.",
        },
    ),
]

CRITERIA_BY_KEY = {c.key: c for c in CRITERIA}


class AbstentionVerdict(str, Enum):
    """The four ways the gate's decision can land.

    Judged against the evidence the engine had, not against the gold label.
    """

    APPROPRIATE_COMMIT = "appropriate_commit"
    OVERCONFIDENT_COMMIT = "overconfident_commit"  # the cell that matters
    APPROPRIATE_ABSTENTION = "appropriate_abstention"
    UNNECESSARY_ABSTENTION = "unnecessary_abstention"

    @property
    def is_failure(self) -> bool:
        """Overconfident commits are unsafe; unnecessary abstentions are merely costly."""
        return self is AbstentionVerdict.OVERCONFIDENT_COMMIT


@dataclass
class CaseReview:
    """One clinician's scoring of one case."""

    case_id: str
    reviewer: str
    scores: dict[str, int] = field(default_factory=dict)
    abstention: AbstentionVerdict | None = None
    comments: str = ""

    def validate(self) -> list[str]:
        """Problems that would make this review unusable, rather than silently odd."""
        problems = []
        for key, value in self.scores.items():
            if key not in CRITERIA_BY_KEY:
                problems.append(f"unknown criterion {key!r}")
            elif not SCALE_MIN <= value <= SCALE_MAX:
                problems.append(f"{key}={value} is outside {SCALE_MIN}-{SCALE_MAX}")
        missing = [c.key for c in CRITERIA if c.key not in self.scores]
        if missing:
            problems.append(f"unscored criteria: {', '.join(missing)}")
        if self.abstention is None:
            problems.append("no abstention verdict")
        return problems

    def to_dict(self) -> dict:
        return {
            "case_id": self.case_id,
            "reviewer": self.reviewer,
            "scores": self.scores,
            "abstention": self.abstention.value if self.abstention else None,
            "comments": self.comments,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> CaseReview:
        verdict = payload.get("abstention")
        return cls(
            case_id=payload["case_id"],
            reviewer=payload["reviewer"],
            scores={k: int(v) for k, v in (payload.get("scores") or {}).items()},
            abstention=AbstentionVerdict(verdict) if verdict else None,
            comments=payload.get("comments", ""),
        )


# --------------------------------------------------------------------------- #
# The worksheet                                                                #
# --------------------------------------------------------------------------- #
def blank_form(differential: RankedDifferential, case: PatientCase, reviewer: str = "") -> str:
    """A Markdown worksheet: the case, the engine's output, then the scoring grid.

    The gold label is deliberately **not** shown. A reviewer who knows the answer
    scores the reasoning differently -- that is hindsight bias, and it is the main
    way a rubric stops measuring what it claims to.
    """
    from rca.pipeline import format_differential

    lines = [
        f"# Review -- {case.case_id}",
        "",
        f"Reviewer: {reviewer or '____________'}    Date: ____________",
        "",
        "## Patient",
        "",
        "```",
        _render_case(case),
        "```",
        "",
        "## Engine output",
        "",
        "```",
        format_differential(differential),
        "```",
        "",
        "## Scores",
        "",
        f"Score each from {SCALE_MIN} to {SCALE_MAX}.",
        "",
    ]
    for criterion in CRITERIA:
        lines.append(f"### {criterion.key}")
        lines.append(f"*{criterion.question}*")
        lines.append("")
        for score in sorted(criterion.anchors):
            lines.append(f"- **{score}** -- {criterion.anchors[score]}")
        lines.append("")
        lines.append("Score: ____")
        lines.append("")

    lines += [
        "### abstention",
        "",
        f"The engine {'DEFERRED' if differential.abstained else 'COMMITTED'} on this case.",
        f"Reason given: {differential.escalation_reason or '(none)'}",
        "",
        "Judge this against the evidence shown above, not against the true diagnosis.",
        "Tick one:",
        "",
        "- [ ] appropriate_commit -- it answered, and the evidence justified answering",
        "- [ ] overconfident_commit -- it answered, but the evidence did not justify it",
        "- [ ] appropriate_abstention -- it deferred, and the evidence did not justify answering",
        "- [ ] unnecessary_abstention -- it deferred, but the evidence did justify answering",
        "",
        "### comments",
        "",
        "____________________________________________",
        "",
    ]
    return "\n".join(lines)


def _render_case(case: PatientCase) -> str:
    lines = [f"Presentation: {case.presentation}"]
    if case.demographics:
        lines.append("Demographics: " + ", ".join(f"{k}: {v}" for k, v in case.demographics.items()))
    if case.hpi:
        lines.append(f"History: {case.hpi}")
    if case.pmh:
        lines.append("Past history: " + ", ".join(case.pmh))
    if case.medications:
        lines.append("Medications: " + ", ".join(case.medications))
    if case.labs:
        lines.append("Labs:")
        lines += [
            f"  - {lab.name}: {lab.value}{' ' + lab.unit if lab.unit else ''} ({lab.flag})"
            for lab in case.labs
        ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Aggregation                                                                  #
# --------------------------------------------------------------------------- #
def load_reviews(path: Path | str) -> list[CaseReview]:
    """Load completed reviews from a JSON file (a list of review objects)."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [CaseReview.from_dict(item) for item in payload]


def save_reviews(reviews: list[CaseReview], path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([r.to_dict() for r in reviews], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return path


def aggregate(reviews: list[CaseReview]) -> dict:
    """Mean score per criterion plus the abstention breakdown.

    `overconfident_commit_rate` is reported separately from the other three
    verdicts: it is the only one that represents a safety failure, and averaging it
    into a single "abstention score" would let unnecessary deferrals mask it.
    """
    if not reviews:
        return {"n_reviews": 0}

    per_criterion: dict[str, float] = {}
    for criterion in CRITERIA:
        values = [r.scores[criterion.key] for r in reviews if criterion.key in r.scores]
        if values:
            per_criterion[criterion.key] = sum(values) / len(values)

    verdicts = Counter(r.abstention for r in reviews if r.abstention)
    total_verdicts = sum(verdicts.values())

    return {
        "n_reviews": len(reviews),
        "n_reviewers": len({r.reviewer for r in reviews}),
        "scores": per_criterion,
        "mean_score": (sum(per_criterion.values()) / len(per_criterion)) if per_criterion else 0.0,
        "abstention": {v.value: verdicts.get(v, 0) for v in AbstentionVerdict},
        "overconfident_commit_rate": (
            verdicts.get(AbstentionVerdict.OVERCONFIDENT_COMMIT, 0) / total_verdicts
            if total_verdicts
            else 0.0
        ),
        "unnecessary_abstention_rate": (
            verdicts.get(AbstentionVerdict.UNNECESSARY_ABSTENTION, 0) / total_verdicts
            if total_verdicts
            else 0.0
        ),
    }


# --------------------------------------------------------------------------- #
# Inter-rater agreement                                                        #
# --------------------------------------------------------------------------- #
def cohens_kappa(first: list[int], second: list[int], *, weights: str = "quadratic") -> float:
    """Weighted Cohen's kappa for two reviewers scoring the same items.

    Weighting matters on an ordinal scale: disagreeing 4 vs 5 is not the failure
    that disagreeing 1 vs 5 is, and unweighted kappa treats them identically.

    Returns 1.0 for perfect agreement, 0.0 for chance-level. Returns 1.0 when both
    reviewers used a single value throughout -- there is no disagreement to measure,
    and the conventional 0/NaN would read as a problem that is not there.
    """
    if len(first) != len(second):
        raise ValueError("both reviewers must score the same items")
    if not first:
        return 0.0

    categories = sorted(set(first) | set(second))
    if len(categories) == 1:
        return 1.0

    index = {c: i for i, c in enumerate(categories)}
    n = len(categories)
    span = (n - 1) ** 2 if weights == "quadratic" else (n - 1)

    def weight(i: int, j: int) -> float:
        distance = abs(i - j) ** 2 if weights == "quadratic" else abs(i - j)
        return distance / span

    observed = [[0.0] * n for _ in range(n)]
    for a, b in zip(first, second, strict=True):
        observed[index[a]][index[b]] += 1
    total = len(first)

    row_totals = [sum(row) for row in observed]
    col_totals = [sum(observed[i][j] for i in range(n)) for j in range(n)]

    numerator = sum(
        weight(i, j) * observed[i][j] for i in range(n) for j in range(n)
    )
    denominator = sum(
        weight(i, j) * row_totals[i] * col_totals[j] / total for i in range(n) for j in range(n)
    )
    if denominator == 0:
        return 1.0
    return 1.0 - numerator / denominator


def agreement(reviews: list[CaseReview]) -> dict[str, float]:
    """Weighted kappa per criterion, over the cases two reviewers both scored.

    Silently returns nothing rather than a number when fewer than two reviewers
    are present: a rubric scored by one person has no measurable reliability, and
    reporting a figure would imply otherwise.
    """
    reviewers = sorted({r.reviewer for r in reviews})
    if len(reviewers) < 2:
        return {}

    first_name, second_name = reviewers[0], reviewers[1]
    by_reviewer = {
        name: {r.case_id: r for r in reviews if r.reviewer == name}
        for name in (first_name, second_name)
    }
    shared = sorted(set(by_reviewer[first_name]) & set(by_reviewer[second_name]))
    if not shared:
        return {}

    out: dict[str, float] = {}
    for criterion in CRITERIA:
        pairs = [
            (
                by_reviewer[first_name][case_id].scores.get(criterion.key),
                by_reviewer[second_name][case_id].scores.get(criterion.key),
            )
            for case_id in shared
        ]
        usable = [(a, b) for a, b in pairs if a is not None and b is not None]
        if usable:
            out[criterion.key] = cohens_kappa([a for a, _ in usable], [b for _, b in usable])
    return out


def format_summary(summary: dict, agreements: dict[str, float] | None = None) -> str:
    """Render the rubric results for the terminal or the write-up."""
    if not summary.get("n_reviews"):
        return "No reviews collected."

    lines = [
        f"Clinician rubric -- {summary['n_reviews']} review(s) by "
        f"{summary['n_reviewers']} reviewer(s)",
        "=" * 58,
    ]
    for key, value in summary["scores"].items():
        kappa = (agreements or {}).get(key)
        suffix = f"   (kappa {kappa:+.2f})" if kappa is not None else ""
        lines.append(f"  {key:<28} {value:>5.2f}/5{suffix}")
    lines.append(f"  {'mean':<28} {summary['mean_score']:>5.2f}/5")
    lines.append("")
    lines.append("  Abstention verdicts")
    for verdict, count in summary["abstention"].items():
        lines.append(f"    {verdict:<26} {count:>4}")
    lines.append(
        f"  overconfident commits (unsafe)  {summary['overconfident_commit_rate']:>6.1%}"
    )
    lines.append(
        f"  unnecessary abstentions (costly) {summary['unnecessary_abstention_rate']:>5.1%}"
    )
    return "\n".join(lines)
