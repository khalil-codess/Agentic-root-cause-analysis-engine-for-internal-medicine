"""Lightweight Markdown -> PDF renderer (pure reportlab, no native deps).

Handles the subset used by the project's docs: ATX headings (#..####), tables
(| a | b |), bullet lists (- / *), ordered lists (1. 2. 3.), horizontal rules,
paragraphs, and inline **bold** / *emphasis* / `code`. Not a full CommonMark
implementation — enough for readable docs.

Usage:
    python scripts/md_to_pdf.py docs/journal_de_bord.md
    python scripts/md_to_pdf.py docs/journal_de_bord.md docs/journal_de_bord.pdf

Typography matches the slide deck (`gen_slides.py`): a serif display against a
humanist sans body, registered from the system faces and falling back to the
built-ins so the repo still builds on a machine that lacks them.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

FONT_DIR = Path("C:/Windows/Fonts")
_FACES = {
    "Doc-Display": "GeorgiaPro-Semibold.ttf",
    "Doc-Body": "calibri.ttf",
    "Doc-Body-Bold": "calibrib.ttf",
    "Doc-Body-Italic": "calibrii.ttf",
    "Doc-Mono": "consola.ttf",
}
_FALLBACK = {
    "Doc-Display": "Helvetica-Bold",
    "Doc-Body": "Helvetica",
    "Doc-Body-Bold": "Helvetica-Bold",
    "Doc-Body-Italic": "Helvetica-Oblique",
    "Doc-Mono": "Courier",
}


def _register_fonts() -> dict[str, str]:
    resolved: dict[str, str] = {}
    for name, filename in _FACES.items():
        try:
            pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / filename)))
            resolved[name] = name
        except Exception:  # noqa: BLE001 -- any failure means "use the built-in"
            resolved[name] = _FALLBACK[name]
    if resolved["Doc-Body"] != _FALLBACK["Doc-Body"]:
        pdfmetrics.registerFontFamily(
            "Doc-Body", normal="Doc-Body", bold="Doc-Body-Bold", italic="Doc-Body-Italic"
        )
    return resolved


FONT = _register_fonts()

TEAL = colors.HexColor("#0F766E")
TEAL_DEEP = colors.HexColor("#0B4F4A")
INK = colors.HexColor("#132A26")
MUTED = colors.HexColor("#5F7370")
HEAD_BG = TEAL_DEEP
ROW_ALT = colors.HexColor("#F4F8F7")
GRID = colors.HexColor("#D3DEDB")

# Wider than the old 18 mm: at 10pt the previous measure ran past a comfortable
# line length, which matters most in the prose-heavy notes.
MARGIN_X = 22 * mm


# Stands in for a hard line break until after escaping, which would otherwise turn
# a literal <br/> into visible markup.
BREAK = "\x00BR\x00"


def _inline(text: str) -> str:
    """Convert inline markdown to reportlab mini-HTML (after escaping)."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = text.replace(BREAK, "<br/>")
    text = re.sub(r"`([^`]+)`", rf"<font face='{FONT['Doc-Mono']}' size='8.4'>\1</font>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    # Bold is consumed first, so any asterisk pair left is emphasis. Without this
    # the docs rendered "*et*" with its asterisks showing.
    text = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)  # links -> text (url)
    return text


ORDERED = re.compile(r"^(\d{1,3})[.)]\s+(.*)$")


def _breakable(text: str) -> str:
    """Give slash-joined runs somewhere to wrap.

    ReportLab chops an oversized token at whatever character reaches the margin,
    so "Hypothesis/Test-Chooser/Challenger/Stewardship/Checklist" came out ending
    "...Checklis / t)". A zero-width space is ignored by its splitter, so the break
    has to be a real one; a space after a slash is the least intrusive place for it,
    and only long tokens are touched.
    """
    return re.sub(r"(?<=/)(?=\S)", " ", text) if len(max(text.split(), key=len, default="")) > 22 else text


def _split_row(line: str) -> list[str]:
    return [_breakable(c.strip()) for c in line.strip().strip("|").split("|")]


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
    # Ordered items too, or a reference list folds into one running paragraph --
    # which is exactly what happened to the ten references in sota_note.md.
    if ORDERED.match(stripped):
        return True
    return stripped.startswith("|") and nxt is not None and _is_sep_row(nxt)


def convert(md_path: Path, pdf_path: Path) -> None:
    body = ParagraphStyle(
        "body", fontName=FONT["Doc-Body"], fontSize=10, leading=14.6,
        textColor=INK, spaceAfter=1,
    )
    cell = ParagraphStyle("cell", parent=body, fontSize=8.6, leading=11.4, spaceAfter=0)
    cell_h = ParagraphStyle(
        "cellh", parent=cell, fontName=FONT["Doc-Body-Bold"], textColor=colors.white
    )
    # keepWithNext everywhere: a heading stranded at the foot of a page, with its
    # section starting overleaf, is the most visible flaw a long document can have.
    hstyles = {
        1: ParagraphStyle("h1", fontName=FONT["Doc-Display"], fontSize=19, leading=23,
                          textColor=TEAL_DEEP, spaceAfter=7, keepWithNext=1),
        2: ParagraphStyle("h2", fontName=FONT["Doc-Display"], fontSize=13.5, leading=17,
                          textColor=TEAL, spaceBefore=13, spaceAfter=5, keepWithNext=1),
        3: ParagraphStyle("h3", fontName=FONT["Doc-Display"], fontSize=11, leading=14,
                          textColor=TEAL_DEEP, spaceBefore=9, spaceAfter=3, keepWithNext=1),
        4: ParagraphStyle("h4", fontName=FONT["Doc-Body-Bold"], fontSize=10, leading=13,
                          textColor=MUTED, spaceBefore=7, spaceAfter=2, keepWithNext=1),
    }

    lines = md_path.read_text(encoding="utf-8").splitlines()
    story: list = []
    i = 0
    n = len(lines)
    bullets: list = []
    ordered: list = []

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

    def flush_ordered() -> None:
        nonlocal ordered
        if ordered:
            story.append(
                ListFlowable(
                    [ListItem(Paragraph(_inline(t), body), leftIndent=8) for _, t in ordered],
                    bulletType="1",
                    start=ordered[0][0],
                    bulletFontName=FONT["Doc-Body-Bold"],
                    bulletFontSize=9.5,
                    bulletColor=TEAL,
                    bulletFormat="%s.",
                    leftIndent=16,
                )
            )
            story.append(Spacer(1, 3))
            ordered = []

    def flush() -> None:
        flush_bullets()
        flush_ordered()

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # blank
        if not stripped:
            flush()
            i += 1
            continue

        # horizontal rule
        if stripped in ("---", "***", "___"):
            flush()
            story.append(HRFlowable(width="100%", color=GRID, thickness=0.8, spaceBefore=4, spaceAfter=6))
            i += 1
            continue

        # heading
        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            flush()
            level = len(m.group(1))
            story.append(Paragraph(_inline(m.group(2)), hstyles[level]))
            i += 1
            continue

        # table (line with | and next line is a separator)
        if stripped.startswith("|") and i + 1 < n and _is_sep_row(lines[i + 1]):
            flush()
            header = _split_row(stripped)
            rows = [[Paragraph(_inline(c), cell_h) for c in header]]
            raw_rows: list[str] = []
            i += 2  # skip header + separator
            while i < n and lines[i].strip().startswith("|"):
                raw_rows.append(lines[i].strip())
                rows.append([Paragraph(_inline(c), cell) for c in _split_row(lines[i].strip())])
                i += 1
            avail = A4[0] - 2 * MARGIN_X
            cols = list(zip(*([header] + [_split_row(r) for r in raw_rows]), strict=False))
            pad = 10  # the table's own left+right padding

            def _widest_token(col: tuple[str, ...]) -> float:
                """No column may be narrower than its longest unbreakable word --
                otherwise reportlab chops it, and 'MedAgent-Pro' came out as
                'MedAgent-Pr / o'. Measured on the real face, not a character count."""
                words = [w for c in col for w in re.sub(r"[*`]", "", c).split()] or [""]
                return max(pdfmetrics.stringWidth(w, cell.fontName, cell.fontSize) for w in words)

            floors = [min(_widest_token(col) + pad, avail / 2) for col in cols]
            weights = [max(len(c) for c in col) ** 0.75 for col in cols]
            slack = max(avail - sum(floors), 0.0)
            total = sum(weights) or 1.0
            widths = [f + slack * w / total for f, w in zip(floors, weights, strict=True)]
            scale = avail / sum(widths)
            tbl = Table(rows, colWidths=[w * scale for w in widths], repeatRows=1)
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

        # ordered list item
        mo = ORDERED.match(stripped)
        if mo:
            flush_bullets()
            text, i = gather(mo.group(2), line, i + 1)
            ordered.append((int(mo.group(1)), text))
            continue

        # bullet
        mb = re.match(r"^[-*]\s+(.*)$", stripped)
        if mb:
            flush_ordered()
            text, i = gather(mb.group(1), line, i + 1)
            bullets.append(text)
            continue

        # paragraph
        flush()
        text, i = gather(stripped, line, i + 1)
        story.append(Paragraph(_inline(text), body))

    flush()

    # `keepWithNext` binds a heading to a following paragraph but not to a list or
    # a table, so "8. Références" was left stranded at the foot of its page. Bind
    # those two cases explicitly.
    bound: list = []
    skip = False
    for idx, flowable in enumerate(story):
        if skip:
            skip = False
            continue
        follower = story[idx + 1] if idx + 1 < len(story) else None
        if (
            isinstance(flowable, Paragraph)
            and getattr(flowable.style, "keepWithNext", 0)
            and isinstance(follower, (ListFlowable, Table))
        ):
            bound.append(KeepTogether([flowable, follower]))
            skip = True
        else:
            bound.append(flowable)
    story = bound

    # The running title comes from the document's own H1 rather than the filename,
    # so the footer says what the reader is holding.
    heading = next((ln.strip()[2:] for ln in lines if ln.startswith("# ")), md_path.stem)
    running = re.sub(r"[*`]", "", heading)

    def furniture(canvas, doc) -> None:
        canvas.saveState()
        canvas.setStrokeColor(GRID)
        canvas.setLineWidth(0.4)
        canvas.line(MARGIN_X, 13 * mm, A4[0] - MARGIN_X, 13 * mm)
        canvas.setFillColor(MUTED)
        canvas.setFont(FONT["Doc-Body"], 8)
        canvas.drawString(MARGIN_X, 9 * mm, running)
        canvas.drawRightString(A4[0] - MARGIN_X, 9 * mm, str(canvas.getPageNumber()))
        canvas.restoreState()

    SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=MARGIN_X,
        rightMargin=MARGIN_X,
        topMargin=18 * mm,
        bottomMargin=20 * mm,
        title=running,
    ).build(story, onFirstPage=furniture, onLaterPages=furniture)
    faces = "system" if FONT["Doc-Body"] == "Doc-Body" else "fallback (built-in)"
    print(f"PDF written: {pdf_path}  ({faces} fonts)")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python scripts/md_to_pdf.py <input.md> [output.pdf]")
    md = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else md.with_suffix(".pdf")
    convert(md, out)


if __name__ == "__main__":
    main()
