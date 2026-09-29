"""Evaluation harness -- RCA engine versus baselines, on a reproducible split.

    python eval/run_eval.py --cases data/ddxplus/cases --limit 100
    python eval/run_eval.py --cases data/eval_cases --runners rca,single_prompt

Why a split, and why fitting happens inside it
-----------------------------------------------
Conformal thresholds and the abstention margin are *fitted parameters*. Fitting
them on the same cases the headline numbers come from inflates every one of those
numbers. So the harness splits first, fits on the calibration half only, and
reports on the test half -- and it records which cases went where, so a reviewer
can check that the split was not chosen after seeing the results.

Runners
-------
A runner is any `PatientCase -> RankedDifferential`. The engine is one; the
baselines the brief requires (single-prompt LLM, retrieval-only RAG) are others.
Keeping the harness runner-agnostic means it can be exercised end to end with a
stub before any API key exists -- which is how it was validated.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from config.settings import settings  # noqa: E402
from eval.metrics import (  # noqa: E402
    EvalRecord,
    format_report,
    paired_top1_comparison,
    summarise,
)
from rca.calibration.abstain import Thresholds, apply, fit_margin_threshold  # noqa: E402
from rca.calibration.conformal import CalibrationRecord, ConformalCalibrator  # noqa: E402
from rca.llm.client import model_signature  # noqa: E402
from rca.schemas import PatientCase, RankedDifferential  # noqa: E402

Runner = Callable[[PatientCase], RankedDifferential]

# Below this many test cases the metrics are reported but flagged as
# uninterpretable: the differences between runners are smaller than the
# resolution of the measurement.
MIN_INTERPRETABLE_TEST_CASES = 30


@dataclass
class Split:
    """Calibration / test partition, recorded so it can be audited."""

    calibration: list[PatientCase]
    test: list[PatientCase]

    @property
    def manifest(self) -> dict[str, list[str]]:
        return {
            "calibration": [c.case_id for c in self.calibration],
            "test": [c.case_id for c in self.test],
        }


@dataclass
class RunnerReport:
    """One runner's results on the test split.

    `test_records` and `calibration_records` are kept, not just the summary that
    is derived from them. A run that stores only aggregates cannot be asked a
    question it was not asked at the time -- re-tuning a temperature, a paired
    significance test between runners, an error breakdown -- without executing
    every case again. On a metered API that turns a five-minute offline analysis
    into a day of waiting for quota, which is exactly what happened here.

    Tuning must read `calibration_records`; `test_records` are for reporting.
    Fitting anything on the test half is the leak this harness exists to prevent.
    """

    name: str
    summary: dict[str, float | int] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)
    test_records: list[dict] = field(default_factory=list)
    calibration_records: list[dict] = field(default_factory=list)


def duplicate_groups(cases: Sequence[PatientCase], threshold: float) -> list[list[PatientCase]]:
    """Cluster near-duplicate cases into groups (connected components).

    Two cases linked by a duplicate pair land in the same group, and transitively
    so: if A~B and B~C then A, B and C move together even when A and C are not
    themselves similar enough to be paired.
    """
    from rca.data.deidentify import find_near_duplicates

    parent = {case.case_id: case.case_id for case in cases}

    def find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for pair in find_near_duplicates(list(cases), threshold=threshold):
        left, right = find(pair.left_id), find(pair.right_id)
        if left != right:
            parent[left] = right

    grouped: dict[str, list[PatientCase]] = {}
    for case in cases:
        grouped.setdefault(find(case.case_id), []).append(case)
    return list(grouped.values())


def split_cases(
    cases: Sequence[PatientCase],
    calibration_fraction: float,
    seed: int,
    *,
    duplicate_threshold: float | None = 0.85,
) -> Split:
    """Shuffle with a fixed seed, then cut -- by *duplicate group*, not by case.

    Near-duplicate cases must not straddle the split. Measured on the 300 DDXPlus
    cases, 110 of them sit in near-duplicate clusters at Jaccard 0.85 (some pairs
    are textually identical), so a naive per-case split puts near-copies of
    calibration cases into the test set. The thresholds fitted on one side would
    then be evaluated on the other side's copies, and every reported number would
    be optimistic.

    Stratification by presentation is deliberately *not* applied: conformal is
    fitted per presentation anyway, and stratifying a handful of curated cases
    would leave strata too small to fit.

    Pass `duplicate_threshold=None` to split per case, e.g. for a corpus already
    known to be deduplicated.
    """
    if duplicate_threshold is None:
        units: list[list[PatientCase]] = [[case] for case in cases]
    else:
        units = duplicate_groups(cases, duplicate_threshold)

    random.Random(seed).shuffle(units)

    target = len(cases) * calibration_fraction
    calibration: list[PatientCase] = []
    test: list[PatientCase] = []
    for group in units:
        # Whole groups only -- splitting one would reintroduce the leak.
        (calibration if len(calibration) < target else test).extend(group)
    return Split(calibration=calibration, test=test)


def run(
    cases: Sequence[PatientCase], runner: Runner, *, label: str = ""
) -> tuple[list[EvalRecord], list[str]]:
    """Apply a runner to every case. Failures are collected, never swallowed.

    Progress is printed per case. A run that reports nothing until it finishes is
    unmanageable: with several model calls per case it lasts tens of minutes, and
    there is no way to tell a slow run from a stuck one.
    """
    records: list[EvalRecord] = []
    failures: list[str] = []
    total = len(cases)
    for index, case in enumerate(cases, 1):
        started = time.monotonic()
        try:
            records.append(EvalRecord.build(runner(case), case))
            status = "ok"
        except Exception as exc:  # noqa: BLE001 -- reported in the run report
            failures.append(f"{case.case_id}: {type(exc).__name__}: {exc}")
            status = type(exc).__name__
        print(
            f"    {label}{index}/{total} {case.case_id[:34]:<36} "
            f"{status:<18} {time.monotonic() - started:5.1f}s",
            flush=True,
        )
    return records, failures


def fit_gate(
    records: Sequence[EvalRecord],
    *,
    alpha: float,
    target_risk: float,
) -> tuple[ConformalCalibrator, Thresholds]:
    """Fit the conformal calibrator and the abstention margin on calibration data."""
    calibration_records = [
        CalibrationRecord(r.presentation, r.confidences, r.gold_cause) for r in records
    ]
    calibrator = ConformalCalibrator.fit(calibration_records, alpha=alpha)
    margin, _, _ = fit_margin_threshold(calibration_records, target_risk)
    return calibrator, Thresholds(
        top_margin=margin,
        min_evidence=settings.abstain_min_evidence,
        max_set_size=settings.conformal_max_set_size,
        fitted=True,
    )


def regate(
    cases: Sequence[PatientCase],
    runner: Runner,
    calibrator: ConformalCalibrator,
    thresholds: Thresholds,
) -> tuple[list[EvalRecord], list[str]]:
    """Run the test split with the *fitted* gate applied to each differential."""
    records: list[EvalRecord] = []
    failures: list[str] = []
    total = len(cases)
    for index, case in enumerate(cases, 1):
        started = time.monotonic()
        try:
            gated = apply(runner(case), calibrator=calibrator, thresholds=thresholds)
            records.append(EvalRecord.build(gated, case))
            status = "abstained" if gated.abstained else "committed"
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{case.case_id}: {type(exc).__name__}: {exc}")
            status = type(exc).__name__
        print(
            f"    test {index}/{total} {case.case_id[:34]:<36} "
            f"{status:<18} {time.monotonic() - started:5.1f}s",
            flush=True,
        )
    return records, failures


def run_sequential(
    cases: Sequence[PatientCase],
    runner: Runner,
    *,
    limit: int = 0,
    max_turns: int = 4,
) -> dict:
    """Score the AgentClinic consultation protocol on the test split.

    The static metrics hand the engine a complete picture and score the
    differential. This scores the *consultation*: the engine starts from the
    opening presentation only and must ask for what it needs, which is the
    contribution the brief takes from AgentClinic.

    It is billed separately because it is expensive -- one consultation costs up
    to `max_turns + 1` full engine runs -- so `limit` caps how many test cases it
    is spent on, with 0 meaning no cap (the `--limit` convention used elsewhere
    in this harness). Whether to run the protocol at all is decided by the caller:
    `evaluate` skips it on `sequential=0` and the report says so explicitly,
    rather than silently omitting the section.
    """
    from eval.agentclinic_adapter import consult, summarise as summarise_consultations

    selected = list(cases)[:limit] if limit else list(cases)
    if not selected:
        return {"n": 0, "skipped": True}

    gold = {c.case_id: c.gold_root_cause for c in selected}
    consultations = []
    failures: list[str] = []

    for index, case in enumerate(selected, 1):
        print(f"    consult {index}/{len(selected)} {case.case_id[:38]:<40}", end=" ", flush=True)
        started = time.time()
        try:
            consultation = consult(case, max_turns=max_turns, runner=runner)
        except Exception as exc:  # noqa: BLE001 -- one case failing must not end the protocol
            failures.append(f"{case.case_id}: {type(exc).__name__}: {exc}")
            print(f"FAILED -- {type(exc).__name__}")
            continue
        consultations.append(consultation)
        print(f"{consultation.stop_reason:<12} {consultation.turns} q  "
              f"{time.time() - started:>6.1f}s")

    summary = summarise_consultations(consultations, gold)
    summary["failures"] = failures
    summary["max_turns"] = max_turns
    return summary


def evaluate(
    cases: Sequence[PatientCase],
    runners: dict[str, Runner],
    *,
    calibration_fraction: float = 0.5,
    alpha: float | None = None,
    target_risk: float = 0.2,
    seed: int | None = None,
    duplicate_threshold: float | None = 0.85,
    sequential: int = 0,
) -> dict:
    """Fit on the calibration split, report on the test split, for every runner."""
    alpha = settings.conformal_alpha if alpha is None else alpha
    seed = settings.seed if seed is None else seed
    split = split_cases(cases, calibration_fraction, seed, duplicate_threshold=duplicate_threshold)

    reports: list[RunnerReport] = []
    gate_info: dict[str, dict] = {}
    records_by_runner: dict[str, list] = {}

    for name, runner in runners.items():
        print(f"\n[{name}] calibration split ({len(split.calibration)} cases)", flush=True)
        calibration_records, calibration_failures = run(split.calibration, runner, label="cal ")
        if not calibration_records:
            reports.append(
                RunnerReport(name=name, failures=calibration_failures or ["no calibration records"])
            )
            continue

        calibrator, thresholds = fit_gate(
            calibration_records, alpha=alpha, target_risk=target_risk
        )
        gate_info[name] = {
            "margin": thresholds.top_margin,
            "alpha": alpha,
            "qhat": {p: (None if q == float("inf") else q) for p, q in calibrator.qhat.items()},
            "degenerate_presentations": calibrator.degenerate(),
            "n_calibration": calibrator.n,
        }

        print(f"[{name}] test split ({len(split.test)} cases), margin={thresholds.top_margin:.2f}",
              flush=True)
        test_records, test_failures = regate(split.test, runner, calibrator, thresholds)
        reports.append(
            RunnerReport(
                name=name,
                summary=summarise(test_records) if test_records else {},
                failures=calibration_failures + test_failures,
                test_records=[asdict(r) for r in test_records],
                calibration_records=[asdict(r) for r in calibration_records],
            )
        )
        records_by_runner[name] = test_records

    # The consultation protocol runs on the engine only. The baselines have no
    # abstention-driven question loop to exercise, so running them here would
    # measure the same static differential twice at four times the cost.
    consultation_summary: dict = {"n": 0, "skipped": True}
    if sequential and "rca" in runners:
        print(f"\n[rca] AgentClinic consultation protocol "
              f"({min(sequential, len(split.test))} of {len(split.test)} test cases)", flush=True)
        # The protocol runs last and the JSON report is written only after this
        # function returns, so an exception escaping here would throw away every
        # static result behind it -- potentially hours of calls. The protocol is
        # the optional extra; it is not allowed to take the mandatory part down.
        try:
            consultation_summary = run_sequential(split.test, runners["rca"], limit=sequential)
        except Exception as exc:  # noqa: BLE001 -- recorded, static results preserved
            print(f"    consultation protocol FAILED -- {type(exc).__name__}: {exc}")
            consultation_summary = {"n": 0, "error": f"{type(exc).__name__}: {exc}"}

    model = model_signature()
    return {
        "seed": seed,
        "alpha": alpha,
        "target_risk": target_risk,
        "n_cases": len(cases),
        "duplicate_threshold": duplicate_threshold,
        # Stamped into every report: a development run on a free backend and a
        # mandated run on Opus otherwise produce indistinguishable numbers.
        "model": {
            "provider": model.provider,
            "model": model.model,
            "is_mandated": model.is_mandated,
        },
        "split": split.manifest,
        "gate": gate_info,
        "runners": {
            r.name: {
                "summary": r.summary,
                "failures": r.failures,
                "test_records": r.test_records,
                "calibration_records": r.calibration_records,
            }
            for r in reports
        },
        "sequential": consultation_summary,
        # A point estimate on 32 cases is not a verdict. The paired test is
        # reported beside the accuracies so a reader cannot take a higher
        # number as a demonstrated difference without seeing its p-value.
        "comparisons": paired_comparisons(records_by_runner),
    }


def paired_comparisons(records_by_runner: dict[str, list]) -> dict[str, dict]:
    """Every baseline compared against the engine on the cases they both answered.

    Only pairs involving `rca` are computed: baseline-versus-baseline is not a
    question this project asks, and reporting every pair would invite reading
    whichever one happens to look best.
    """
    if "rca" not in records_by_runner:
        return {}
    return {
        f"rca_vs_{name}": paired_top1_comparison(records_by_runner["rca"], records)
        for name, records in records_by_runner.items()
        if name != "rca"
    }


def format_comparison(result: dict) -> str:
    """Side-by-side text report -- the RCA engine against its baselines."""
    model = result.get("model", {})
    lines = [
        f"Evaluation -- {result['n_cases']} cases "
        f"(calibration {len(result['split']['calibration'])} / test {len(result['split']['test'])}), "
        f"seed {result['seed']}, alpha {result['alpha']}",
        f"Model: {model.get('provider', '?')}:{model.get('model', '?')}",
    ]
    if model and not model.get("is_mandated"):
        lines.append(
            "*** DEVELOPMENT RUN -- not the mandated model (Claude Opus 4.x). "
            "These numbers must not be reported as headline results. ***"
        )

    # A small test split produces metrics that look precise and are not. Top-1
    # accuracy on 4 cases moves in steps of 0.25, and ECE over that many points is
    # noise -- say so next to the numbers rather than leaving the reader to notice.
    n_test = len(result["split"]["test"])
    if n_test < MIN_INTERPRETABLE_TEST_CASES:
        lines.append(
            f"*** UNDERPOWERED -- {n_test} test cases. Differences between runners are "
            f"not interpretable below ~{MIN_INTERPRETABLE_TEST_CASES}; "
            f"top-1 alone moves in steps of {1 / n_test:.2f}. ***"
        )
    lines.append("")
    for name, payload in result["runners"].items():
        if payload["summary"]:
            lines.append(format_report(payload["summary"], title=name))
        else:
            lines.append(f"{name}\n{'=' * 46}\n  (no results)")
        if payload["failures"]:
            lines.append(f"  failures: {len(payload['failures'])} (first: {payload['failures'][0]})")
        lines.append("")

    for name, gate in result.get("gate", {}).items():
        lines.append(f"gate fitted for {name}: margin={gate['margin']:.2f}, qhat={gate['qhat']}")
        if gate["degenerate_presentations"]:
            lines.append(
                f"  WARNING: calibration set too small for alpha={gate['alpha']} on "
                f"{gate['degenerate_presentations']} -- prediction sets contain every cause"
            )

    # Reported apart from the static metrics on purpose: reaching the right
    # answer once handed everything is not the same as knowing what to ask for.
    sequential = result.get("sequential") or {}
    lines.append("")
    if sequential.get("error"):
        # Distinct from "not run": the protocol was asked for and broke. Printing
        # the skip message here would report a failure as a deliberate omission.
        lines.append(f"AgentClinic consultation protocol: FAILED -- {sequential['error']}")
    elif sequential.get("skipped") or not sequential.get("n"):
        lines.append("AgentClinic consultation protocol: not run (--sequential 0)")
    else:
        lines.append(f"AgentClinic consultation protocol ({sequential['n']} cases, "
                     f"budget {sequential.get('max_turns', '?')} questions)")
        lines.append(f"  converged (engine committed)     {sequential['converged']:.3f}")
        lines.append(f"  accuracy                         {sequential['accuracy']:.3f}")
        lines.append(f"  accuracy when committed          {sequential['accuracy_when_committed']:.3f}")
        lines.append(f"  mean questions asked             {sequential['mean_questions']:.2f}")
        if sequential.get("failures"):
            lines.append(f"  failures: {len(sequential['failures'])} "
                         f"(first: {sequential['failures'][0]})")
    return "\n".join(lines)


def build_runners(names: Sequence[str]) -> dict[str, Runner]:
    """Resolve runner names to callables, importing lazily so a missing baseline
    does not stop the runners that are available."""
    runners: dict[str, Runner] = {}
    for name in names:
        if name == "rca":
            from rca.pipeline import run_rca

            runners[name] = run_rca
        elif name == "single_prompt":
            from rca.baselines.single_prompt import run as single_prompt  # noqa: F401

            runners[name] = single_prompt
        elif name == "retrieval_only":
            from rca.baselines.retrieval_only import run as retrieval_only  # noqa: F401

            runners[name] = retrieval_only
        else:
            raise ValueError(f"unknown runner {name!r}")
    return runners


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the RCA engine against baselines.")
    parser.add_argument("--cases", type=Path, default=settings.eval_cases_dir)
    parser.add_argument("--runners", default="rca", help="comma-separated: rca,single_prompt,retrieval_only")
    parser.add_argument("--limit", type=int, default=0, help="cap the number of cases (0 = all)")
    parser.add_argument("--calibration-fraction", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--target-risk", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--sequential", type=int, default=0,
                        help="run the AgentClinic consultation protocol on this many test cases "
                             "(0 = skip; costs up to 5 engine runs per case)")
    parser.add_argument("--out", type=Path, default=None, help="write the full report as JSON")
    args = parser.parse_args()

    from rca.pipeline import load_cases

    cases = load_cases(args.cases)
    if not cases:
        print(f"No cases found in {args.cases}", file=sys.stderr)
        return 1
    if args.limit:
        cases = cases[: args.limit]

    try:
        runners = build_runners([n.strip() for n in args.runners.split(",") if n.strip()])
    except (ValueError, ImportError) as exc:
        print(f"Cannot build runners: {exc}", file=sys.stderr)
        return 1

    result = evaluate(
        cases,
        runners,
        calibration_fraction=args.calibration_fraction,
        alpha=args.alpha,
        target_risk=args.target_risk,
        seed=args.seed,
        sequential=args.sequential,
    )
    print(format_comparison(result))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nFull report written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
