"""Public entrypoint of the RCA engine.

Everything outside the package (scripts, eval harness, notebooks, a future API)
goes through `run_rca` rather than reaching into `agent.graph`, so the orchestration
can be swapped without breaking callers.

    from rca.pipeline import run_rca
    differential = run_rca(case)
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from config.settings import settings
from rca.schemas import PatientCase, RankedDifferential


def seed_everything(seed: int | None = None) -> int:
    """Seed the RNGs we control, for reproducible runs.

    Note: the model itself is not deterministic, so this makes *our* sampling
    (case selection, any shuffling) reproducible -- not the LLM's output. Runs are
    logged with the seed so an experiment can be re-identified.
    """
    seed = settings.seed if seed is None else seed
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    return seed


def run_rca(case: PatientCase, *, thread_id: str | None = None) -> RankedDifferential:
    """Run the agentic RCA loop on one structured patient case.

    Returns a ranked differential where every hypothesis carries its cited
    evidence chain, a confidence, and the abstain/escalate decision.
    """
    from rca.agent.graph import run_case

    seed_everything()
    return run_case(case, thread_id=thread_id)


def run_rca_batch(cases: list[PatientCase]) -> list[RankedDifferential]:
    """Run the engine over several cases (used by the evaluation harness).

    A failure on one case must not abort the batch, so errors are surfaced as an
    abstention carrying the reason -- that is also the clinically correct default:
    when the engine cannot reason, it defers.
    """
    results: list[RankedDifferential] = []
    for case in cases:
        try:
            results.append(run_rca(case))
        except Exception as exc:  # noqa: BLE001 -- recorded, not swallowed
            results.append(
                RankedDifferential(
                    case_id=case.case_id,
                    presentation=case.presentation,
                    abstained=True,
                    escalation_reason=f"pipeline error: {type(exc).__name__}: {exc}",
                    reasoning_trace=[f"error: {type(exc).__name__}: {exc}"],
                )
            )
    return results


# --------------------------------------------------------------------------- #
# Case I/O                                                                     #
# --------------------------------------------------------------------------- #
def load_case(path: str | Path) -> PatientCase:
    """Load one PatientCase from a JSON file."""
    with open(path, encoding="utf-8") as f:
        return PatientCase.model_validate(json.load(f))


def load_cases(directory: str | Path | None = None) -> list[PatientCase]:
    """Load every `*.json` case in a directory (default: `data/eval_cases`)."""
    directory = Path(directory or settings.eval_cases_dir)
    if not directory.exists():
        return []
    return [load_case(p) for p in sorted(directory.glob("*.json"))]


# --------------------------------------------------------------------------- #
# Rendering                                                                    #
# --------------------------------------------------------------------------- #
def format_differential(d: RankedDifferential, *, show_trace: bool = False) -> str:
    """Render a differential as the transparent, citable report a clinician reads."""
    lines = [
        f"Case {d.case_id} -- {d.presentation}",
        "=" * 72,
    ]
    if d.abstained:
        lines.append(f"DECISION: ABSTAIN / ESCALATE -- {d.escalation_reason}")
    else:
        lines.append("DECISION: commit")
    lines.append("")

    if not d.hypotheses:
        lines.append("(no grounded hypothesis)")

    for i, h in enumerate(d.hypotheses, 1):
        conf = h.calibrated_confidence
        conf_str = f"{conf:.2f}" if conf is not None else "n/a"
        # Three states, three labels. A cause that was argued against and a
        # cause nothing could be said about are not the same finding, and
        # calling both "ruled out" tells the reader something untrue about
        # the second.
        if h.supporting:
            status = ""
        elif h.contradicting:
            status = "   [considered and ruled out]"
        else:
            status = "   [no grounded evidence either way]"
        lines.append(f"{i}. {h.cause}  (confidence {conf_str}, score {h.raw_score:.2f}){status}")
        if h.rationale:
            lines.append(f"   {h.rationale}")
        for e in h.supporting:
            lines.append(f"   + [{e.weight:.2f}] {e.text}")
            lines.append(f"          -> {e.citation}")
        for e in h.contradicting:
            lines.append(f"   - [{e.weight:.2f}] {e.text}")
            lines.append(f"          -> {e.citation}")
        lines.append("")

    if show_trace:
        lines.append("Reasoning trace")
        lines.append("-" * 72)
        lines.extend(f"  {t}" for t in d.reasoning_trace)

    return "\n".join(lines)
