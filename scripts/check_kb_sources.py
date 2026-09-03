"""Validate KB source curation offline (no Qdrant, no model download).

Reports, per presentation:
  - source files found and how many passages each yields
  - a preview of the citations that will be produced
  - presentations with no vetted sources (only the dev seed would be used)
  - cause coverage: causes from presentations.yaml not yet mentioned in any text

Usage:
    python scripts/check_kb_sources.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml  # noqa: E402

from config.settings import settings  # noqa: E402
from rca.kb.ingest import ingest_sources  # noqa: E402


def _keywords(cause_name: str) -> list[str]:
    """Meaningful lowercase tokens from a cause label (drop parentheticals/short words)."""
    name = re.sub(r"\(.*?\)", " ", cause_name)  # drop "(...)"
    name = re.sub(r"[/,]", " ", name)
    stop = {"of", "and", "or", "the", "a", "disease", "anaemia"}
    return [w for w in re.findall(r"[a-zA-Z0-9]+", name.lower()) if len(w) > 3 and w not in stop]


def main() -> None:
    root = settings.kb_sources_dir
    presentations = yaml.safe_load(settings.presentations_config.read_text(encoding="utf-8"))[
        "presentations"
    ]

    passages = ingest_sources(root)  # vetted only (no seed)
    by_pres: dict[str, list] = {}
    for p in passages:
        by_pres.setdefault(p.presentation, []).append(p)

    print(f"KB sources root: {root}")
    print(f"Total vetted passages: {len(passages)}\n")

    for pres_key, pres in presentations.items():
        items = by_pres.get(pres_key, [])
        print(f"== {pres_key} ({pres.get('label', pres_key)}) ==")
        if not items:
            print("  [!] no vetted sources yet -> build_kb would fall back to the dev seed\n")
            _report_coverage(pres, "")
            continue

        # per-file counts
        per_file: dict[str, int] = {}
        for p in items:
            per_file[p.source] = per_file.get(p.source, 0) + 1
        for src, cnt in sorted(per_file.items()):
            print(f"  {cnt:3d} passages  <- {src}")

        # citation preview (first 2)
        print("  citations preview:")
        for p in items[:2]:
            print(f"    - {p.citation}")

        _report_coverage(pres, " ".join(p.text.lower() for p in items))
        print()


def _report_coverage(pres: dict, corpus: str) -> None:
    missing = []
    for cause in pres["causes"]:
        kws = _keywords(cause["name"])
        if kws and not any(kw in corpus for kw in kws):
            missing.append(cause["name"])
    covered = len(pres["causes"]) - len(missing)
    print(f"  cause coverage: {covered}/{len(pres['causes'])}")
    if missing:
        print(f"  [!] not yet covered by any text: {missing}")


if __name__ == "__main__":
    main()
