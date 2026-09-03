"""Run the RCA engine on a case file -- the end-to-end smoke test against the real
Anthropic API and a live Qdrant.

    python scripts/run_rca.py data/eval_cases/demo_hyponatremia.json --trace

Requires ANTHROPIC_API_KEY and a running Qdrant with the KB indexed
(`python scripts/build_kb.py`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rca.pipeline import format_differential, load_case, run_rca  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the agentic RCA engine on one case.")
    parser.add_argument("case", type=Path, help="path to a PatientCase JSON file")
    parser.add_argument("--trace", action="store_true", help="print the full reasoning trace")
    parser.add_argument("--json", action="store_true", help="print the differential as JSON")
    args = parser.parse_args()

    case = load_case(args.case)
    differential = run_rca(case)

    if args.json:
        print(differential.model_dump_json(indent=2))
    else:
        print(format_differential(differential, show_trace=args.trace))

    if case.gold_root_cause:
        top = differential.top.cause if differential.top else None
        verdict = "HIT" if top == case.gold_root_cause else "MISS"
        print(f"\ngold={case.gold_root_cause}  top1={top}  -> {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
