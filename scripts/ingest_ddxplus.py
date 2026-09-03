"""Convert DDXPlus release files into PatientCase JSON files (dyspnea only).

    python scripts/ingest_ddxplus.py --limit 300 --split validate

Expects the release files under data/ddxplus/ (see --help for the URLs).
Idempotent: rerunning overwrites the same case ids.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config.settings import settings  # noqa: E402
from rca.data.ddxplus import (  # noqa: E402
    PATHOLOGY_TO_CAUSE,
    DDXPlusFiles,
    iter_cases,
    validate_mapping,
)

BASE_URL = "https://huggingface.co/datasets/aai530-group6/ddxplus/resolve/main"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ingest DDXPlus into PatientCase JSON (dyspnea presentation only).",
        epilog=(
            f"Download the release files first:\n"
            f"  curl -L -o data/ddxplus/release_evidences.json {BASE_URL}/release_evidences.json\n"
            f"  curl -L -o data/ddxplus/release_conditions.json {BASE_URL}/release_conditions.json\n"
            f"  curl -L -o data/ddxplus/validate.csv {BASE_URL}/validate.csv"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--split", default="validate", choices=["train", "validate", "test"])
    parser.add_argument("--limit", type=int, default=300, help="max cases to emit (0 = all)")
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="sample evenly across root causes instead of taking the first N",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=settings.data_dir / "ddxplus" / "cases",
        help="output directory for the case JSON files",
    )
    args = parser.parse_args()

    source = settings.data_dir / "ddxplus"
    files = DDXPlusFiles.under(source, args.split)
    if missing := files.missing():
        print("Missing DDXPlus release files:", file=sys.stderr)
        for path in missing:
            print(f"  {path}", file=sys.stderr)
        print("\nSee --help for the download commands.", file=sys.stderr)
        return 1

    # Fail loudly if the mapping drifted away from the ontology.
    if problems := validate_mapping():
        print("Mapping is inconsistent with the ontology:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    limit = None if args.limit == 0 else args.limit

    if args.balanced and limit:
        per_cause = max(1, limit // len(set(PATHOLOGY_TO_CAUSE.values())))
        buckets: dict[str, list] = {}
        for case in iter_cases(files, args.split, limit=None):
            bucket = buckets.setdefault(case.gold_root_cause, [])
            if len(bucket) < per_cause:
                bucket.append(case)
            if all(len(b) >= per_cause for b in buckets.values()) and len(buckets) >= len(
                set(PATHOLOGY_TO_CAUSE.values())
            ):
                break
        cases = [c for bucket in buckets.values() for c in bucket]
        random.Random(settings.seed).shuffle(cases)
    else:
        cases = list(iter_cases(files, args.split, limit=limit))

    args.out.mkdir(parents=True, exist_ok=True)
    for case in cases:
        path = args.out / f"{case.case_id}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(case.model_dump(), f, indent=2, ensure_ascii=False)

    counts = Counter(c.gold_root_cause for c in cases)
    print(f"Wrote {len(cases)} dyspnea cases to {args.out}")
    for cause, n in counts.most_common():
        print(f"  {n:5d}  {cause}")

    with_ddx = sum(1 for c in cases if len(c.gold_differential) > 1)
    print(f"\ncases with a reference differential of 2+ in-scope causes: {with_ddx}/{len(cases)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
