"""Scrub PHI from case files and report near-duplicates.

    python scripts/deidentify.py --cases data/synthetic --check-only
    python scripts/deidentify.py --cases data/synthetic --out data/synthetic_clean

Presidio is the real engine. Without it the script refuses to write scrubbed files
unless `--allow-regex` is passed, because regex cannot detect names.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from rca.data.deidentify import (  # noqa: E402
    DeidentificationUnavailable,
    deidentify_case,
    engine_name,
    find_near_duplicates,
    presidio_available,
)
from rca.pipeline import load_cases  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="De-identify case files and flag near-duplicates.")
    parser.add_argument("--cases", type=Path, required=True, help="directory of PatientCase JSON")
    parser.add_argument("--out", type=Path, default=None, help="write scrubbed cases here")
    parser.add_argument("--check-only", action="store_true", help="report, write nothing")
    parser.add_argument(
        "--allow-regex",
        action="store_true",
        help="accept structured-identifier matching when Presidio is unavailable "
        "(cannot detect names -- only safe for machine-generated text)",
    )
    parser.add_argument("--duplicate-threshold", type=float, default=0.8)
    parser.add_argument("--language", default="en")
    args = parser.parse_args()

    cases = load_cases(args.cases)
    if not cases:
        print(f"No cases found in {args.cases}", file=sys.stderr)
        return 1

    engine = engine_name(args.allow_regex)
    print(f"{len(cases)} cases · PHI engine: {engine}")
    if engine == "regex":
        print("  WARNING: regex engine cannot detect names. Structured identifiers only.")
    elif engine == "none":
        print(
            "  presidio-analyzer is not installed. Install it, or pass --allow-regex\n"
            "  to accept structured-identifier matching only:\n"
            "    pip install presidio-analyzer\n"
            "    python -m spacy download en_core_web_lg",
            file=sys.stderr,
        )
        return 1

    # --- PHI ---------------------------------------------------------------- #
    flagged = 0
    scrubbed_cases = []
    entity_counts: dict[str, int] = {}
    for case in cases:
        try:
            scrubbed, findings = deidentify_case(
                case, allow_regex=args.allow_regex, language=args.language
            )
        except DeidentificationUnavailable as exc:
            print(f"  {exc}", file=sys.stderr)
            return 1
        scrubbed_cases.append(scrubbed)
        if findings:
            flagged += 1
            for finding in findings:
                entity_counts[finding.entity] = entity_counts.get(finding.entity, 0) + 1

    print(f"\nPHI: {flagged}/{len(cases)} case(s) carried at least one span")
    for entity, count in sorted(entity_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {count:5d}  {entity}")
    if not entity_counts:
        print("  (nothing detected)")

    # --- near-duplicates ---------------------------------------------------- #
    duplicates = find_near_duplicates(cases, threshold=args.duplicate_threshold)
    print(f"\nNear-duplicates at Jaccard >= {args.duplicate_threshold}: {len(duplicates)} pair(s)")
    for pair in duplicates[:15]:
        print(f"  {pair.similarity:.3f}  {pair.left_id}  <->  {pair.right_id}")
    if len(duplicates) > 15:
        print(f"  ... and {len(duplicates) - 15} more")

    # --- write -------------------------------------------------------------- #
    if args.check_only or args.out is None:
        print("\nNothing written (use --out to persist scrubbed cases).")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    for case in scrubbed_cases:
        path = args.out / f"{case.case_id}.json"
        path.write_text(
            json.dumps(case.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(f"\nWrote {len(scrubbed_cases)} scrubbed case(s) to {args.out}")
    if not presidio_available():
        print("Reminder: these were scrubbed with the regex engine -- names were NOT checked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
