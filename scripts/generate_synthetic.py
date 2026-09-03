"""Generate synthetic vignettes for the presentations with no real data.

    python scripts/generate_synthetic.py --presentation hyponatremia --per-cause 2
    python scripts/generate_synthetic.py --presentation anaemia --dry-run

Two calls per vignette: one to write it, one to critique it. Vignettes the critic
rejects are reported and discarded.

These cases are for coverage, calibration volume and stress -- never for headline
metrics. Each is stamped `provenance="synthetic:..."` so a report can tell them
apart from clinician-curated cases.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from config.settings import settings  # noqa: E402
from rca.data.synthetic import critique, generate, plan_batch  # noqa: E402
from rca.llm.client import model_signature  # noqa: E402

PRESENTATIONS = ("hyponatremia", "anaemia", "dyspnea")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and vet synthetic clinical vignettes.")
    parser.add_argument("--presentation", choices=PRESENTATIONS, required=True)
    parser.add_argument("--per-cause", type=int, default=1)
    parser.add_argument("--no-hard-negatives", action="store_true")
    parser.add_argument("--no-critique", action="store_true", help="skip the quality gate (not advised)")
    parser.add_argument("--retries", type=int, default=1,
                        help="extra attempts when the critic rejects a vignette")
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between calls")
    parser.add_argument("--dry-run", action="store_true", help="list what would be generated")
    parser.add_argument("--out", type=Path, default=settings.data_dir / "synthetic")
    args = parser.parse_args()

    specs = plan_batch(
        args.presentation, per_cause=args.per_cause, hard_negatives=not args.no_hard_negatives
    )

    if args.dry_run:
        print(f"{len(specs)} vignette(s) planned for {args.presentation}:")
        for spec in specs:
            tag = f"  [looks like {spec.resembles}]" if spec.resembles else ""
            print(f"  {spec.case_id:<58} -> {spec.cause}{tag}")
        per_vignette = 1 if args.no_critique else 2
        least = len(specs) * per_vignette
        most = least * (args.retries + 1)
        print(
            f"\n{least}-{most} model call(s), depending on how many the critic rejects "
            "-- mind the free-tier daily quota."
        )
        return 0

    print(f"Model: {model_signature()}")
    print(f"{len(specs)} vignette(s) to generate for {args.presentation}\n")

    args.out.mkdir(parents=True, exist_ok=True)
    kept: list = []
    rejected: list[tuple[str, str]] = []

    for spec in specs:
        label = f"{spec.cause}{' (hard negative)' if spec.resembles else ''}"
        print(f"  {label} ...", end=" ", flush=True)
        last_reason = "not attempted"

        # Retry on rejection: a discarded vignette otherwise leaves its cause with
        # no case at all, which is a worse outcome than spending another call --
        # hard negatives in particular are rejected often enough that one attempt
        # regularly leaves gaps in the stress set.
        for attempt in range(args.retries + 1):
            time.sleep(args.delay)
            try:
                case = generate(spec)
            except Exception as exc:  # noqa: BLE001 -- reported, run continues
                last_reason = f"{type(exc).__name__}: {exc}"
                continue

            if args.no_critique:
                kept.append(case)
                print("written (unvetted)")
                break

            time.sleep(args.delay)
            try:
                verdict = critique(case)
            except Exception as exc:  # noqa: BLE001
                last_reason = f"critique: {type(exc).__name__}: {exc}"
                continue

            if verdict.accepts(spec):
                kept.append(case)
                print("accepted" if attempt == 0 else f"accepted (attempt {attempt + 1})")
                break

            last_reason = verdict.reason(spec)
            if attempt < args.retries:
                print(f"\n    rejected ({last_reason[:70]}), retrying ...", end=" ", flush=True)
        else:
            rejected.append((spec.case_id, last_reason))
            print(f"REJECTED after {args.retries + 1} attempt(s) -- {last_reason}")

    for case in kept:
        path = args.out / f"{case.case_id}.json"
        path.write_text(
            json.dumps(case.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8"
        )

    print(f"\nKept {len(kept)}/{len(specs)}; wrote to {args.out}")
    if rejected:
        print(f"\nRejected {len(rejected)}:")
        for case_id, reason in rejected:
            print(f"  {case_id}: {reason}")

    if kept:
        by_cause = Counter(c.gold_root_cause for c in kept)
        print("\nCoverage:")
        for cause, count in by_cause.most_common():
            print(f"  {count:3d}  {cause}")
        missing = set(spec.cause for spec in specs) - set(by_cause)
        if missing:
            print(f"\nCauses with no accepted vignette: {sorted(missing)}")

    print("\nNext: python scripts/deidentify.py --cases", args.out, "--check-only --allow-regex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
