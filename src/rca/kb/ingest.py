"""Ingest vetted source texts into citable passages.

A `Passage` is the atomic unit of retrieval. It carries a stable `id` and a
human-readable `citation` so the agent's evidence can be grounded (agent rejects
any claim it cannot tie back to a passage).

Sources are organized on disk as:

    data/kb_sources/<presentation>/<source-file>.md|.txt

e.g. data/kb_sources/hyponatremia/msd_hyponatremia.md. Each file is chunked into
passages; the presentation is taken from the folder name, the source from the file
name, and the section from the nearest preceding Markdown heading.

Until the licensed MSD/Merck text is available, `seed_from_schema()` produces a
small DEV-ONLY passage set derived from presentations.yaml so the retriever returns
something during early development. These dev passages are marked as non-vetted and
must never be used for headline evaluation.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from config.settings import settings

DEV_SOURCE = "DEV_SEED (schema-derived, NOT for evaluation)"


class Passage(BaseModel):
    """One citable knowledge-base passage."""

    id: str
    presentation: str
    source: str
    section: str = ""
    text: str
    url: str = ""  # provenance link (from source-file front-matter)
    vetted: bool = True  # False for schema-derived dev seed passages

    @property
    def citation(self) -> str:
        """Human-readable citation shown inline with evidence."""
        parts = [self.source]
        if self.section:
            parts.append(self.section)
        base = " -- ".join(parts)
        return f"{base} [{self.url}]" if self.url else base


def _passage_id(presentation: str, source: str, text: str) -> str:
    """Deterministic id (stable across runs -> idempotent indexing)."""
    h = hashlib.sha1(f"{presentation}|{source}|{text}".encode()).hexdigest()[:16]
    return f"p_{h}"


def parse_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """Split an optional leading YAML front-matter block from the body.

    A source file may start with:

        ---
        source: MSD Manual Professional — Hyponatremia
        url: https://www.msdmanuals.com/professional/...
        ---
        # Etiology
        ...

    Returns (metadata dict, body). No front-matter -> ({}, original text).
    """
    if not text.lstrip().startswith("---"):
        return {}, text
    stripped = text.lstrip()
    end = stripped.find("\n---", 3)
    if end == -1:
        return {}, text
    block = stripped[3:end].strip()
    body = stripped[end + 4 :].lstrip("\n")
    try:
        meta = yaml.safe_load(block) or {}
        if not isinstance(meta, dict):
            meta = {}
    except yaml.YAMLError:
        meta = {}
    return meta, body


def chunk_text(text: str, max_chars: int = 900, overlap: int = 120) -> list[tuple[str, str]]:
    """Split text into (section, chunk) pairs.

    Sections are tracked from Markdown headings (`#`, `##`, ...). Within a section,
    paragraphs are packed into chunks up to `max_chars`, with a small character
    overlap so a fact split across a boundary is still retrievable.
    """
    chunks: list[tuple[str, str]] = []
    section = ""
    buffer = ""

    def flush() -> None:
        nonlocal buffer
        if buffer.strip():
            chunks.append((section, buffer.strip()))
            buffer = buffer[-overlap:] if overlap else ""

    for line in text.splitlines():
        heading = re.match(r"^#{1,6}\s+(.*)$", line.strip())
        if heading:
            flush()
            section = heading.group(1).strip()
            buffer = ""
            continue
        if len(buffer) + len(line) + 1 > max_chars:
            flush()
        buffer += line + "\n"
    flush()
    return chunks


def ingest_sources(root: Path | None = None) -> list[Passage]:
    """Read and chunk all vetted source files under data/kb_sources/<presentation>/."""
    root = root or settings.kb_sources_dir
    passages: list[Passage] = []
    if not root.exists():
        return passages
    for pres_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        presentation = pres_dir.name
        for file in sorted(pres_dir.glob("*")):
            if file.suffix.lower() not in (".md", ".txt"):
                continue
            raw = file.read_text(encoding="utf-8")
            meta, body = parse_front_matter(raw)
            source = str(meta.get("source") or file.stem)
            url = str(meta.get("url") or "")
            for section, chunk in chunk_text(body):
                passages.append(
                    Passage(
                        id=_passage_id(presentation, source, chunk),
                        presentation=presentation,
                        source=source,
                        section=section,
                        text=chunk,
                        url=url,
                        vetted=True,
                    )
                )
    return passages


def seed_from_schema(path: Path | None = None) -> list[Passage]:
    """DEV-ONLY passages derived from presentations.yaml (one per cause).

    Lets the retriever return grounded-looking passages before the licensed KB is
    in place. Marked vetted=False; excluded from evaluation.
    """
    path = path or settings.presentations_config
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))["presentations"]
    passages: list[Passage] = []
    for pres_key, pres in data.items():
        for cause in pres["causes"]:
            supports = [x["finding"] for x in cause["links"] if x["polarity"] == "supports"]
            contradicts = [x["finding"] for x in cause["links"] if x["polarity"] == "contradicts"]
            text = (
                f"{cause['name']} — a candidate root cause of {pres.get('label', pres_key)}. "
                f"Findings that raise its probability: {', '.join(supports) or 'n/a'}. "
                f"Findings that lower its probability: {', '.join(contradicts) or 'n/a'}."
            )
            passages.append(
                Passage(
                    id=_passage_id(pres_key, DEV_SOURCE, text),
                    presentation=pres_key,
                    source=DEV_SOURCE,
                    section=cause["name"],
                    text=text,
                    vetted=False,
                )
            )
    return passages


def load_passages(*, allow_seed: bool = True) -> list[Passage]:
    """Vetted source passages if present, else fall back to the dev seed."""
    passages = ingest_sources()
    if passages:
        return passages
    return seed_from_schema() if allow_seed else []
