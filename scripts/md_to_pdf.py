"""Lightweight Markdown -> PDF renderer (pure reportlab, no native deps).

Handles the subset used by the project's docs: ATX headings (#..####), tables
(| a | b |), bullet lists (- / *), horizontal rules (---), paragraphs, and inline
**bold** / `code`. Not a full CommonMark implementation — enough for readable docs.

Usage:
    python scripts/md_to_pdf.py docs/journal_de_bord.md
    python scripts/md_to_pdf.py docs/journal_de_bord.md docs/journal_de_bord.pdf
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

TEAL = colors.HexColor("#0f766e")
HEAD_BG = colors.HexColor("#0f766e")
ROW_ALT = colors.HexColor("#f1f5f9")
GRID = colors.HexColor("#cbd5e1")


# Stands in for a hard line break until after escaping, which would otherwise turn
# a literal <br/> into visible markup.
BREAK = "\x00BR\x00"


def _inline(text: str) -> str:
    """Convert inline markdown to reportlab mini-HTML (after escaping)."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = text.replace(BREAK, "<br/>")
    text = re.sub(r"`([^`]+)`", r"<font face='Courier'>\1</font>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    # Bold is consumed first, so any asterisk pair left is emphasis. Without this
    # the docs rendered "*et*" with its asterisks showing.
    text = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)  # links -> text (url)
    return text


def _split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _is_sep_row(line: str) -> bool:
    return bool(re.match(r"^\s*\|?\s*:?-{2,}", line)) and set(line) <= set("|-: \t")


def _starts_new_block(line: str, nxt: str | None) -> bool:
    """Whether `line` begins a new block rather than continuing a paragraph.

    Markdown folds consecutive non-blank lines into one paragraph. Rendering each
    source line as its own Paragraph instead splits every inline span that wraps
    across a line break -- `**porte d'abstention**` came out with its asterisks
    showing. Measured across docs/: 98 such spans in the project's own documents.
    """
    stripped = line.strip()
    if not stripped or stripped in ("---", "***", "___"):
        return True
    if re.match(r"^#{1,4}\s+", stripped) or re.match(r"^[-*]\s+", stripped):
        return True
    return stripped.startswith("|") and nxt is not None and _is_sep_row(nxt)


def convert(md_path: Path, pdf_path: Path) -> None:
    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=9.3, leading=13)
    cell = ParagraphStyle("cell", parent=body, fontSize=8.2, leading=10.5)
    cell_h = ParagraphStyle("cellh", parent=cell, textColor=colors.white)
    hstyles = {
        1: ParagraphStyle("h1", parent=styles["Heading1"], textColor=TEAL, fontSize=17, spaceAfter=6),
        2: ParagraphStyle("h2", parent=styles["Heading2"], textColor=TEAL, fontSize=13, spaceBefore=10, spaceAfter=4),
        3: ParagraphStyle("h3", parent=styles["Heading3"], textColor=colors.HexColor("#334155"), fontSize=11, spaceBefore=8, spaceAfter=3),
        4: ParagraphStyle("h4", parent=styles["Heading4"], textColor=colors.HexColor("#334155"), fontSize=10, spaceBefore=6, spaceAfter=2),
    }

    lines = md_path.read_text(encoding="utf-8").splitlines()
    story: list = []
    i = 0
    n = len(lines)
    bullets: list = []

    def flush_bullets() -> None:
        nonlocal bullets
        if bullets:
            story.append(
                ListFlowable(
                    [ListItem(Paragraph(_inline(b), body), leftIndent=6) for b in bullets],
                    bulletType="bullet",
                    start="•",
                    leftIndent=12,
                )
            )
            story.append(Spacer(1, 3))
            bullets = []

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # blank
        if not stripped:
            flush_bullets()
            i += 1
            continue

        # horizontal rule
        if stripped in ("---", "***", "___"):
            flush_bullets()
            story.append(HRFlowable(width="100%", color=GRID, thickness=0.8, spaceBefore=4, spaceAfter=6))
            i += 1
            continue

        # heading
        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            flush_bullets()
            level = len(m.group(1))
            story.append(Paragraph(_inline(m.group(2)), hstyles[level]))
            i += 1
            continue

        # table (line with | and next line is a separator)
        if stripped.startswith("|") and i + 1 < n and _is_sep_row(lines[i + 1]):
            flush_bullets()
            header = _split_row(stripped)
            rows = [[Paragraph(_inline(c), cell_h) for c in header]]
            i += 2  # skip header + separator
            while i < n and lines[i].strip().startswith("|"):
                rows.append([Paragraph(_inline(c), cell) for c in _split_row(lines[i].strip())])
                i += 1
            ncols = len(header)
            avail = A4[0] - 36 * mm
            tbl = Table(rows, colWidths=[avail / ncols] * ncols, repeatRows=1)
            style = [
                ("BACKGROUND", (0, 0), (-1, 0), HEAD_BG),
                ("GRID", (0, 0), (-1, -1), 0.4, GRID),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
            for r in range(1, len(rows)):
                if r % 2 == 0:
                    style.append(("BACKGROUND", (0, r), (-1, r), ROW_ALT))
            tbl.setStyle(TableStyle(style))
            story.append(tbl)
            story.append(Spacer(1, 6))
            continue

        def gather(first: str, first_raw: str, start: int) -> tuple[str, int]:
            """Fold a block's continuation lines into it (see `_starts_new_block`).

            A line ending in two or more spaces keeps its break, per markdown's hard
            line break. Title blocks rely on it: without it the author line is run
            onto the end of the subtitle above it.
            """
            texts = [first]
            raws = [first_raw]
            j = start
            while j < n and not _starts_new_block(lines[j], lines[j + 1] if j + 1 < n else None):
                texts.append(lines[j].strip())
                raws.append(lines[j])
                j += 1

            last = len(texts) - 1
            joined = [
                text + (BREAK if k < last and raws[k].endswith("  ") else "")
                for k, text in enumerate(texts)
            ]
            return " ".join(joined), j

        # bullet
        mb = re.match(r"^[-*]\s+(.*)$", stripped)
        if mb:
            text, i = gather(mb.group(1), line, i + 1)
            bullets.append(text)
            continue

        # paragraph
        flush_bullets()
        text, i = gather(stripped, line, i + 1)
        story.append(Paragraph(_inline(text), body))

    flush_bullets()

    SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=md_path.stem,
    ).build(story)
    print(f"PDF written: {pdf_path}")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python scripts/md_to_pdf.py <input.md> [output.pdf]")
    md = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else md.with_suffix(".pdf")
    convert(md, out)


if __name__ == "__main__":
    main()
