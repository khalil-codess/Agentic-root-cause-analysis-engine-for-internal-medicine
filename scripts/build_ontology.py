"""Build the causal ontology from config/presentations.yaml and serialize it.

Usage:
    python scripts/build_ontology.py           # build, cui=None (no UTS needed)
    python scripts/build_ontology.py --resolve # also resolve UMLS/SNOMED CUIs (needs UMLS_API_KEY)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make `rca` and `config` importable when run as a script (before editable install).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import settings  # noqa: E402
from rca.ontology.build import build_and_save  # noqa: E402
from rca.ontology.graph import causes_for  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the RCA causal ontology.")
    parser.add_argument(
        "--resolve",
        action="store_true",
        help="Resolve UMLS/SNOMED CUIs for cause nodes (requires UMLS_API_KEY).",
    )
    args = parser.parse_args()

    g = build_and_save(resolve=args.resolve)

    kinds: dict[str, int] = {}
    for _, data in g.nodes(data=True):
        kinds[data["kind"]] = kinds.get(data["kind"], 0) + 1

    print(f"Ontology saved to {settings.ontology_path}")
    print(f"Nodes: {g.number_of_nodes()}  Edges: {g.number_of_edges()}")
    print(f"  by kind: {kinds}")
    for pres in ("hyponatremia", "anaemia", "dyspnea"):
        print(f"  {pres}: {causes_for(g, pres)}")


if __name__ == "__main__":
    main()
