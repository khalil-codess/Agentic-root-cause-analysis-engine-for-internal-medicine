"""Build an evaluation corpus from published open-access case reports.

    python scripts/fetch_case_reports.py --dry-run
    python scripts/fetch_case_reports.py --per-cause 3
    python scripts/fetch_case_reports.py --presentation hyponatremia --per-cause 4

Two model calls per candidate article: one to extract the patient record, one to
critique it blind. Articles that fail either step are reported, never silently
dropped.

The diagnosis in a published case report is the one the treating clinicians
reached, and it has been peer-reviewed -- clinician-established truth, from real
patients with real laboratory values.

⚠️ Case reports are published *because they are unusual*. Any metric computed on
this corpus must be reported with that bias stated.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from config.settings import settings  # noqa: E402
from rca.data.case_reports import CAUSE_QUERIES, collect, search  # noqa: E402
from rca.llm.client import model_signature  # noqa: E402

PRESENTATIONS = ("hyponatremia", "anaemia", "dyspnea")


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect vetted cases from PMC case reports.")
    parser.add_argument("--presentation", choices=PRESENTATIONS, default=None,
                        help="restrict to one presentation (default: all three)")
    parser.add_argument("--per-cause", type=int, default=3, help="cases wanted per cause")
    parser.add_argument("--pool", type=int, default=8,
                        help="candidate articles examined per cause before giving up")
    parser.add_argument("--delay", type=float, default=0.5)
    parser.add_argument("--dry-run", action="store_true", help="show availability, call nothing")
    parser.add_argument("--out", type=Path, default=settings.data_dir / "case_reports")
    args = parser.parse_args()

    targets = [
        (presentation, cause)
        for (presentation, cause) in CAUSE_QUERIES
        if args.presentation is None or presentation == args.presentation
    ]

    if args.dry_run:
        print(f"{len(targets)} cause(s), up to {args.per_cause} case(s) each\n")
        total = 0
        for presentation, cause in targets:
            found = len(search(presentation, cause, retmax=args.pool))
            total += found
            warning = "  <-- thin" if found < args.per_cause else ""
            print(f"  {presentation:<13} {cause[:44]:<46} {found:>3} candidate(s){warning}")
        print(f"\n{total} candidate articles; up to {2 * total} model calls in the worst case.")
        return 0

    print(f"Model: {model_signature()}")
    print(f"{len(targets)} cause(s), {args.per_cause} case(s) wanted each\n")

    args.out.mkdir(parents=True, exist_ok=True)
    kept: list = []
    all_rejected: list[tuple[str, str, str]] = []

    def write(case) -> None:
        path = args.out / f"{case.case_id}.json"
        path.write_text(
            json.dumps(case.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8"
        )

    for presentation, cause in targets:
        print(f"  {presentation:<13} {cause[:44]:<46}", end=" ", flush=True)
        try:
            cases, rejected = collect(
                presentation, cause, wanted=args.per_cause, pool=args.pool, delay=args.delay
            )
        except Exception as exc:  # noqa: BLE001 -- one cause failing must not end the run
            print(f"FAILED -- {type(exc).__name__}: {exc}")
            continue

        # Written per cause, not once at the end. This run costs two model calls
        # per candidate across sixteen causes; batching every write until the
        # last one means a stall, a quota wall or a Ctrl-C at cause fifteen
        # throws away an hour of extraction that had already succeeded.
        for case in cases:
            write(case)

        kept.extend(cases)
        all_rejected.extend((presentation, cause, f"PMC{pmcid}: {why}") for pmcid, why in rejected)
        print(f"{len(cases)} kept, {len(rejected)} rejected")

    print(f"\nKept {len(kept)} case(s); wrote to {args.out}")

    if kept:
        print("\nCoverage:")
        for cause, count in Counter(c.gold_root_cause for c in kept).most_common():
            print(f"  {count:3d}  {cause}")
        missing = {cause for _, cause in targets} - {c.gold_root_cause for c in kept}
        if missing:
            print(f"\nNo accepted case for: {sorted(missing)}")

    if all_rejected:
        print(f"\nRejected {len(all_rejected)} candidate(s):")
        reasons = Counter(reason.split(": ", 1)[-1][:60] for _, _, reason in all_rejected)
        for reason, count in reasons.most_common(8):
            print(f"  {count:3d}  {reason}")

    print("\nNext: python scripts/deidentify.py --cases", args.out, "--check-only --allow-regex")
    print("Then: python eval/run_eval.py --cases", args.out, "--runners rca,single_prompt,retrieval_only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
