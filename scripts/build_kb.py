"""Build the knowledge base: ingest -> BGE-M3 embed -> Qdrant index.

Idempotent: passage ids (and their point UUIDs) are content-derived, so re-running
upserts in place rather than duplicating.

Prerequisites:
  - Qdrant running (docker run -p 6333:6333 qdrant/qdrant), QDRANT_URL set.
  - BGE-M3 downloads (~2GB) on first run.

Usage:
    python scripts/build_kb.py                 # ingest vetted sources or dev seed
    python scripts/build_kb.py --recreate      # drop & recreate the collection
    python scripts/build_kb.py --no-seed       # fail instead of using the dev seed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import settings  # noqa: E402
from rca.kb.embed import encode_passages  # noqa: E402
from rca.kb.ingest import load_passages  # noqa: E402
from rca.kb.qdrant_store import ensure_collection, upsert_passages  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the RCA knowledge base into Qdrant.")
    parser.add_argument("--recreate", action="store_true", help="Drop & recreate the collection.")
    parser.add_argument("--no-seed", action="store_true", help="Do not fall back to the dev seed.")
    parser.add_argument("--batch", type=int, default=32, help="Embedding batch size.")
    args = parser.parse_args()

    passages = load_passages(allow_seed=not args.no_seed)
    if not passages:
        raise SystemExit(
            "No passages found. Add vetted sources under data/kb_sources/<presentation>/ "
            "or drop --no-seed to use the schema-derived dev seed."
        )

    vetted = sum(p.vetted for p in passages)
    print(f"Loaded {len(passages)} passages ({vetted} vetted, {len(passages) - vetted} dev-seed).")

    ensure_collection(recreate=args.recreate)

    total = 0
    for i in range(0, len(passages), args.batch):
        chunk = passages[i : i + args.batch]
        encoded = encode_passages([p.text for p in chunk])
        total += upsert_passages(chunk, encoded)
        print(f"  indexed {total}/{len(passages)}")

    print(f"Done. Collection '{settings.qdrant_collection}' now holds {total} passages.")


if __name__ == "__main__":
    main()
