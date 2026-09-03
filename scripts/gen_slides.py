"""Slide-deck renderer (pure reportlab, no native deps) -- 16:9, for projection.

`md_to_pdf.py` renders flowing document pages; a deck needs fixed-size slides with
large type and one idea per page, so the two do not share a renderer.

Input is a slide file: slides separated by `---`, `#` title, optional `##` kicker,
`-` bullets (two-space indent for sub-bullets), `>` callout, and pipe tables.

    python scripts/gen_slides.py docs/slides_validation.md

Overflowing content raises rather than being silently clipped: a slide that runs
past its frame loses the end of the argument, and on a projector nobody can tell.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas as canvas_mod
from reportlab.platypus import Paragraph, Table, TableStyle

PAGE = (338.7 * mm, 190.5 * mm)  # 16:9

TEAL = colors.HexColor("#0f766e")
TEAL_DARK = colors.HexColor("#134e4a")
INK = colors.HexColor("#1e293b")
MUTED = colors.HexColor("#64748b")
RULE = colors.HexColor("#cbd5e1")
CALLOUT_BG = colors.HexColor("#f0fdfa")
ROW_ALT = colors.HexColor("#f1f5f9")

MARGIN_X = 24 * mm
TOP = PAGE[1] - 22 * mm
BOTTOM = 16 * mm
WIDTH = PAGE[0] - 2 * MARGIN_X

TITLE = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=23, leading=27, textColor=TEAL)
KICKER = ParagraphStyle("kicker", fontName="Helvetica", fontSize=12, leading=15, textColor=MUTED)
BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=13.5, leading=19, textColor=INK)
SUB = ParagraphStyle("sub", parent=BODY, fontSize=11.5, leading=16, textColor=MUTED)
CALL = ParagraphStyle("call", fontName="Helvetica-Bold", fontSize=13, leading=18, textColor=TEAL_DARK)
CELL = ParagraphStyle("cell", fontName="Helvetica", fontSize=10.5, leading=13.5, textColor=INK)
CELL_H = ParagraphStyle("cellh", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)


def inline(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"`([^`]+)`", r"<font face='Courier'>\1</font>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", text)
    return text


def _row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _is_sep(line: str) -> bool:
    return bool(re.match(r"^\s*\|?\s*:?-{2,}", line)) and set(line) <= set("|-: \t")


def parse(path: Path) -> list[dict]:
    """Split the source into slides, each a title plus a list of blocks."""
    slides: list[dict] = []
    current: dict = {"title": "", "kicker": "", "blocks": []}
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()

        if line == "---":
            slides.append(current)
            current = {"title": "", "kicker": "", "blocks": []}
            i += 1
            continue
        if not line:
            i += 1
            continue
        if line.startswith("## "):
            current["kicker"] = line[3:]
            i += 1
            continue
        if line.startswith("# "):
            current["title"] = line[2:]
            i += 1
            continue
        if line.startswith("> "):
            current["blocks"].append(("callout", line[2:]))
            i += 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and _is_sep(lines[i + 1]):
            rows = [_row(line)]
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(_row(lines[i].strip()))
                i += 1
            current["blocks"].append(("table", rows))
            continue
        m = re.match(r"^(\s*)[-*]\s+(.*)$", raw)
        if m:
            kind = "sub" if len(m.group(1)) >= 2 else "bullet"
            current["blocks"].append((kind, m.group(2)))
            i += 1
            continue
        current["blocks"].append(("text", line))
        i += 1

    slides.append(current)
    return [s for s in slides if s["title"] or s["blocks"]]


def draw_title_slide(c: canvas_mod.Canvas, slide: dict) -> None:
    c.setFillColor(TEAL)
    c.rect(0, 0, PAGE[0], PAGE[1], stroke=0, fill=1)

    style = ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=34, leading=41, textColor=colors.white)
    p = Paragraph(inline(slide["title"]), style)
    w, h = p.wrapOn(c, WIDTH, PAGE[1])
    p.drawOn(c, MARGIN_X, PAGE[1] / 2 - h / 2 + 14 * mm)

    c.setStrokeColor(colors.Color(1, 1, 1, alpha=0.45))
    c.setLineWidth(1.2)
    y = PAGE[1] / 2 - h / 2 + 6 * mm
    c.line(MARGIN_X, y, MARGIN_X + 70 * mm, y)

    sub = ParagraphStyle("s", fontName="Helvetica", fontSize=14, leading=20,
                         textColor=colors.Color(1, 1, 1, alpha=0.9))
    for block in slide["blocks"]:
        if block[0] in ("bullet", "text"):
            q = Paragraph(inline(block[1]), sub)
            qw, qh = q.wrapOn(c, WIDTH, PAGE[1])
            y -= qh + 3 * mm
            q.drawOn(c, MARGIN_X, y)


def draw_slide(c: canvas_mod.Canvas, slide: dict, number: int, total: int) -> None:
    y = TOP

    title = Paragraph(inline(slide["title"]), TITLE)
    _, h = title.wrapOn(c, WIDTH, PAGE[1])
    title.drawOn(c, MARGIN_X, y - h)
    y -= h + 3 * mm

    if slide["kicker"]:
        k = Paragraph(inline(slide["kicker"]), KICKER)
        _, kh = k.wrapOn(c, WIDTH, PAGE[1])
        k.drawOn(c, MARGIN_X, y - kh)
        y -= kh + 2 * mm

    c.setStrokeColor(TEAL)
    c.setLineWidth(2)
    c.line(MARGIN_X, y, MARGIN_X + 34 * mm, y)
    y -= 8 * mm

    for kind, payload in slide["blocks"]:
        if kind == "table":
            header, *rest = payload
            rows = [[Paragraph(inline(x), CELL_H) for x in header]]
            rows += [[Paragraph(inline(x), CELL) for x in r] for r in rest]
            ncols = len(header)
            tbl = Table(rows, colWidths=[WIDTH / ncols] * ncols)
            style = [
                ("BACKGROUND", (0, 0), (-1, 0), TEAL),
                ("GRID", (0, 0), (-1, -1), 0.4, RULE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ]
            for r in range(1, len(rows)):
                if r % 2 == 0:
                    style.append(("BACKGROUND", (0, r), (-1, r), ROW_ALT))
            tbl.setStyle(TableStyle(style))
            _, th = tbl.wrapOn(c, WIDTH, PAGE[1])
            y -= th
            tbl.drawOn(c, MARGIN_X, y)
            y -= 5 * mm
            continue

        if kind == "callout":
            p = Paragraph(inline(payload), CALL)
            pad = 4 * mm
            _, ph = p.wrapOn(c, WIDTH - 2 * pad, PAGE[1])
            box_h = ph + 2 * pad
            y -= box_h
            c.setFillColor(CALLOUT_BG)
            c.setStrokeColor(TEAL)
            c.setLineWidth(0)
            c.rect(MARGIN_X, y, WIDTH, box_h, stroke=0, fill=1)
            c.setFillColor(TEAL)
            c.rect(MARGIN_X, y, 1.6 * mm, box_h, stroke=0, fill=1)
            p.drawOn(c, MARGIN_X + pad + 1.6 * mm, y + pad)
            y -= 5 * mm
            continue

        indent = 8 * mm if kind == "sub" else 0
        style = SUB if kind == "sub" else BODY
        avail = WIDTH - indent - (6 * mm if kind in ("bullet", "sub") else 0)
        p = Paragraph(inline(payload), style)
        _, ph = p.wrapOn(c, avail, PAGE[1])
        y -= ph
        if kind in ("bullet", "sub"):
            c.setFillColor(TEAL if kind == "bullet" else MUTED)
            size = 1.7 * mm if kind == "bullet" else 1.2 * mm
            c.rect(MARGIN_X + indent, y + ph - 4.6 * mm, size, size, stroke=0, fill=1)
            p.drawOn(c, MARGIN_X + indent + 6 * mm, y)
        else:
            p.drawOn(c, MARGIN_X + indent, y)
        y -= 3.4 * mm

    if y < BOTTOM:
        raise SystemExit(
            f"Slide {number} ('{slide['title']}') overflows its frame by "
            f"{(BOTTOM - y) / mm:.1f} mm. Cut content rather than shipping a clipped slide."
        )

    c.setFillColor(MUTED)
    c.setFont("Helvetica", 8.5)
    c.drawString(MARGIN_X, 9 * mm, "Moteur RCA — Médecine interne  |  DeepShift AI  |  M. K. Kouki")
    c.drawRightString(PAGE[0] - MARGIN_X, 9 * mm, f"{number} / {total}")


def build(src: Path, out: Path) -> None:
    slides = parse(src)
    c = canvas_mod.Canvas(str(out), pagesize=PAGE)
    c.setTitle(src.stem)
    total = len(slides) - 1  # the title slide is not numbered
    for idx, slide in enumerate(slides):
        if idx == 0:
            draw_title_slide(c, slide)
        else:
            draw_slide(c, slide, idx, total)
        c.showPage()
    c.save()
    print(f"Deck written: {out}  ({len(slides)} slides)")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python scripts/gen_slides.py <slides.md> [out.pdf]")
    src = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".pdf")
    build(src, out)


if __name__ == "__main__":
    main()
