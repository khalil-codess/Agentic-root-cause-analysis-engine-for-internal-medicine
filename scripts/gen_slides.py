"""Slide-deck renderer (pure reportlab, no native deps) -- 16:9, for projection.

`md_to_pdf.py` renders flowing document pages; a deck needs fixed-size slides with
large type and one idea per page, so the two do not share a renderer.

Input is a slide file: slides separated by `---`, `#` title, optional `##` kicker,
`-` bullets (two-space indent for sub-bullets), `>` callout, pipe tables, and two
drawing directives, `@diagram pipeline` and `@chart results`.

    python scripts/gen_slides.py docs/presentation.md

Two things are enforced rather than left to chance. Content is measured before it
is drawn, so a slide that overflows its frame raises instead of being silently
clipped -- on a projector a truncated argument is invisible. And the fonts are
resolved at import: if the system faces are missing the deck falls back to the
built-ins rather than failing, since the repo has to build on another machine.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as canvas_mod
from reportlab.platypus import Paragraph, Table, TableStyle

# --------------------------------------------------------------------------- #
# Typography                                                                   #
# --------------------------------------------------------------------------- #
# A serif display against a humanist sans body: the pairing reads as considered
# where a single grotesque reads as a default. Registration is best-effort so the
# deck still builds where these faces are absent.
FONT_DIR = Path("C:/Windows/Fonts")
_FACES = {
    "Display": "GeorgiaPro-Semibold.ttf",
    "Display-Bold": "GeorgiaPro-Bold.ttf",
    "Body": "calibri.ttf",
    "Body-Bold": "calibrib.ttf",
    "Body-Italic": "calibrii.ttf",
    "Mono": "consola.ttf",
}
_FALLBACK = {
    "Display": "Helvetica-Bold",
    "Display-Bold": "Helvetica-Bold",
    "Body": "Helvetica",
    "Body-Bold": "Helvetica-Bold",
    "Body-Italic": "Helvetica-Oblique",
    "Mono": "Courier",
}


def _register_fonts() -> dict[str, str]:
    resolved: dict[str, str] = {}
    for name, filename in _FACES.items():
        path = FONT_DIR / filename
        try:
            pdfmetrics.registerFont(TTFont(name, str(path)))
            resolved[name] = name
        except Exception:  # noqa: BLE001 -- any failure means "use the built-in"
            resolved[name] = _FALLBACK[name]
    if resolved["Body"] != _FALLBACK["Body"]:
        pdfmetrics.registerFontFamily(
            "Body", normal="Body", bold="Body-Bold", italic="Body-Italic"
        )
    return resolved


FONT = _register_fonts()

# --------------------------------------------------------------------------- #
# Palette                                                                      #
# --------------------------------------------------------------------------- #
# Neutrals carry a slight green bias toward the accent rather than sitting at a
# dead grey, and the amber is semantic: it marks only what is missing or unproven.
INK = colors.HexColor("#132A26")
TEAL = colors.HexColor("#0F766E")
TEAL_DEEP = colors.HexColor("#0B4F4A")
TEAL_PALE = colors.HexColor("#EAF5F3")
AMBER = colors.HexColor("#A2560C")
MUTED = colors.HexColor("#5F7370")
RULE = colors.HexColor("#D3DEDB")
ROW_ALT = colors.HexColor("#F4F8F7")
PAPER = colors.HexColor("#FDFEFE")

PAGE = (338.7 * mm, 190.5 * mm)  # 16:9
MARGIN_X = 26 * mm
WIDTH = PAGE[0] - 2 * MARGIN_X
HEAD_TOP = PAGE[1] - 24 * mm
BODY_BOTTOM = 20 * mm

TITLE = ParagraphStyle("title", fontName=FONT["Display"], fontSize=24, leading=29, textColor=TEAL_DEEP)
KICKER = ParagraphStyle("kicker", fontName=FONT["Body"], fontSize=12.5, leading=16, textColor=MUTED)
BODY = ParagraphStyle("body", fontName=FONT["Body"], fontSize=14.5, leading=20, textColor=INK)
SUB = ParagraphStyle("sub", parent=BODY, fontSize=12.5, leading=17, textColor=MUTED)
CALL = ParagraphStyle("call", fontName=FONT["Body-Bold"], fontSize=13.5, leading=19, textColor=TEAL_DEEP)
CELL = ParagraphStyle("cell", fontName=FONT["Body"], fontSize=11.5, leading=15, textColor=INK)
CELL_H = ParagraphStyle("cellh", parent=CELL, fontName=FONT["Body-Bold"], textColor=colors.white)

GAP = 4.2 * mm


def inline(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"`([^`]+)`", rf"<font face='{FONT['Mono']}' size='12'>\1</font>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", text)
    return text


def _row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _is_sep(line: str) -> bool:
    return bool(re.match(r"^\s*\|?\s*:?-{2,}", line)) and set(line) <= set("|-: \t")


# --------------------------------------------------------------------------- #
# Parsing                                                                      #
# --------------------------------------------------------------------------- #
def parse(path: Path) -> list[dict]:
    slides: list[dict] = []
    current: dict = {"title": "", "kicker": "", "kind": "content", "blocks": []}
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()

        if line == "---":
            slides.append(current)
            current = {"title": "", "kicker": "", "kind": "content", "blocks": []}
            i += 1
            continue
        if not line:
            i += 1
            continue
        if line.startswith("@section"):
            current["kind"] = "section"
            i += 1
            continue
        if line.startswith("@diagram") or line.startswith("@chart"):
            directive, _, arg = line[1:].partition(" ")
            current["blocks"].append((directive, arg.strip()))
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
            current["blocks"].append(("sub" if len(m.group(1)) >= 2 else "bullet", m.group(2)))
            i += 1
            continue
        current["blocks"].append(("text", line))
        i += 1

    slides.append(current)
    return [s for s in slides if s["title"] or s["blocks"]]


# --------------------------------------------------------------------------- #
# Drawings                                                                     #
# --------------------------------------------------------------------------- #
PIPELINE = [
    ("Hypothèses", "bornées par\nl'ontologie"),
    ("Récupération", "BGE-M3 +\nQdrant"),
    ("Pondération", "pour / contre,\ncitation obligatoire"),
    ("Raffinement", "boucle bornée"),
    ("Classement", "score borné"),
    ("Calibration", "conforme +\nverbalisée"),
    ("Décision", "s'engager ou\nescalader"),
]


def draw_pipeline(c: canvas_mod.Canvas, top: float) -> float:
    """The seven nodes as a flow, with the refinement loop drawn as a loop."""
    n = len(PIPELINE)
    gap = 3.4 * mm
    bw = (WIDTH - gap * (n - 1)) / n
    bh = 26 * mm
    y = top - bh

    for idx, (name, detail) in enumerate(PIPELINE):
        x = MARGIN_X + idx * (bw + gap)
        active = idx <= 2  # the grounding half of the pipeline
        c.setFillColor(TEAL if active else TEAL_PALE)
        c.setStrokeColor(TEAL if active else RULE)
        c.setLineWidth(0.9)
        c.roundRect(x, y, bw, bh, 2.4 * mm, stroke=1, fill=1)

        c.setFillColor(colors.white if active else TEAL_DEEP)
        c.setFont(FONT["Body-Bold"], 10.5)
        c.drawCentredString(x + bw / 2, y + bh - 9.5 * mm, name)

        c.setFillColor(colors.Color(1, 1, 1, 0.85) if active else MUTED)
        c.setFont(FONT["Body"], 8.2)
        for k, part in enumerate(detail.split("\n")):
            c.drawCentredString(x + bw / 2, y + bh - 14.5 * mm - k * 3.6 * mm, part)

        if idx < n - 1:
            ax = x + bw + gap / 2
            c.setStrokeColor(MUTED)
            c.setLineWidth(0.9)
            c.line(ax - gap / 2 + 0.6 * mm, y + bh / 2, ax + gap / 2 - 1.4 * mm, y + bh / 2)
            c.setFillColor(MUTED)
            p = c.beginPath()
            p.moveTo(ax + gap / 2 - 0.2 * mm, y + bh / 2)
            p.lineTo(ax + gap / 2 - 2.2 * mm, y + bh / 2 + 1.0 * mm)
            p.lineTo(ax + gap / 2 - 2.2 * mm, y + bh / 2 - 1.0 * mm)
            p.close()
            c.drawPath(p, stroke=0, fill=1)

    # Refinement loops back to retrieval.
    loop_y = y - 6.5 * mm
    x_from = MARGIN_X + 3 * (bw + gap) + bw / 2
    x_to = MARGIN_X + 1 * (bw + gap) + bw / 2
    c.setStrokeColor(TEAL)
    c.setLineWidth(0.9)
    c.setDash(2, 2)
    c.line(x_from, y, x_from, loop_y)
    c.line(x_from, loop_y, x_to, loop_y)
    c.line(x_to, loop_y, x_to, y)
    c.setDash()
    c.setFillColor(TEAL)
    p = c.beginPath()
    p.moveTo(x_to, y - 0.3 * mm)
    p.lineTo(x_to - 1.1 * mm, y - 2.3 * mm)
    p.lineTo(x_to + 1.1 * mm, y - 2.3 * mm)
    p.close()
    c.drawPath(p, stroke=0, fill=1)
    c.setFont(FONT["Body-Italic"], 8.4)
    c.setFillColor(TEAL)
    c.drawCentredString((x_from + x_to) / 2, loop_y - 4 * mm, "si les preuves sont trop minces")

    return loop_y - 9 * mm


PHASES = [
    ("S1-2", "Fondations", ["Périmètre signé clinicien", "Ontologie + base indexée"]),
    ("S3-4", "Agent et données", ["7 nœuds LangGraph", "Audits, corpus, déidentification"]),
    ("S5-6", "Calibration", ["Score borné, conforme", "Porte d'abstention"]),
    ("S7-8", "Évaluation", ["3 runners, métriques", "Rapport et démonstration"]),
]


def draw_timeline(c: canvas_mod.Canvas, top: float) -> float:
    """The eight weeks as four phases. Grouping beats a week-by-week strip: the
    phases are what the work actually divided into, and eight labels do not read."""
    n = len(PHASES)
    gap = 6 * mm
    bw = (WIDTH - gap * (n - 1)) / n
    bh = 30 * mm
    y = top - bh - 8 * mm

    c.setStrokeColor(RULE)
    c.setLineWidth(1.1)
    c.line(MARGIN_X, y + bh + 4 * mm, MARGIN_X + WIDTH, y + bh + 4 * mm)

    for idx, (weeks, title, detail) in enumerate(PHASES):
        x = MARGIN_X + idx * (bw + gap)
        cx = x + bw / 2

        c.setFillColor(TEAL)
        c.circle(cx, y + bh + 4 * mm, 1.9 * mm, stroke=0, fill=1)

        c.setFillColor(TEAL_PALE)
        c.setStrokeColor(RULE)
        c.setLineWidth(0.8)
        c.roundRect(x, y, bw, bh, 2.4 * mm, stroke=1, fill=1)

        c.setFillColor(TEAL)
        c.setFont(FONT["Body-Bold"], 10)
        c.drawCentredString(cx, y + bh - 7.5 * mm, weeks)
        c.setFillColor(TEAL_DEEP)
        c.setFont(FONT["Display"], 12)
        c.drawCentredString(cx, y + bh - 14 * mm, title)
        c.setFillColor(MUTED)
        c.setFont(FONT["Body"], 8.6)
        for k, part in enumerate(detail):
            c.drawCentredString(cx, y + bh - 20 * mm - k * 4 * mm, part)

    return y - 4 * mm


CHARTS = {
    # Two panels per chart: the pairing is the argument. Accuracy beside coverage
    # shows they cannot be read apart; ECE beside Brier shows the miscalibration is
    # shared across runners rather than particular to the engine.
    "results": {
        "left": "Top-1 accuracy",
        "right": "Couverture (le système répond)",
        "note": "",
        "series": [("RCA", 1.000, 1.000), ("single_prompt", 1.000, 0.571), ("retrieval_only", 0.857, 0.429)],
    },
    "calibration": {
        "left": "ECE — erreur de calibration",
        "right": "Brier",
        "note": "plus bas = meilleur",
        "series": [("RCA", 0.634, 0.419), ("single_prompt", 0.597, 0.376), ("retrieval_only", 0.587, 0.470)],
    },
}


def draw_results_chart(c: canvas_mod.Canvas, top: float, name: str = "results") -> float:
    """Two panels of bars per runner. The point is visual: on `results` the
    accuracies are level while the coverages are not, so comparing the accuracies
    alone means nothing."""
    spec = CHARTS[name]
    col_w = WIDTH / 2 - 8 * mm
    bar_h = 7.5 * mm
    row_h = 20 * mm
    label_w = 34 * mm

    if spec["note"]:
        c.setFillColor(MUTED)
        c.setFont(FONT["Body-Italic"], 10)
        c.drawRightString(MARGIN_X + WIDTH, top - 4 * mm, spec["note"])

    for col, (heading, value_index, colour) in enumerate(
        [(spec["left"], 1, TEAL), (spec["right"], 2, AMBER)]
    ):
        x0 = MARGIN_X + col * (col_w + 16 * mm)
        c.setFillColor(TEAL_DEEP)
        c.setFont(FONT["Body-Bold"], 11.5)
        c.drawString(x0, top - 4 * mm, heading)

        track_x = x0 + label_w
        track_w = col_w - label_w
        for row, entry in enumerate(spec["series"]):
            name = entry[0]
            value = entry[value_index]
            y = top - 12 * mm - row * row_h

            c.setFillColor(INK)
            c.setFont(FONT["Body"], 10.5)
            c.drawString(x0, y + 2.4 * mm, name)

            c.setFillColor(ROW_ALT)
            c.rect(track_x, y, track_w, bar_h, stroke=0, fill=1)
            c.setFillColor(colour)
            c.rect(track_x, y, track_w * value, bar_h, stroke=0, fill=1)

            c.setFillColor(colors.white if value > 0.25 else INK)
            c.setFont(FONT["Body-Bold"], 9.5)
            c.drawRightString(track_x + track_w * value - 2 * mm, y + 2.1 * mm, f"{value:.3f}".replace(".", ","))

    return top - 12 * mm - len(spec["series"]) * row_h - 4 * mm


# --------------------------------------------------------------------------- #
# Slide painters                                                               #
# --------------------------------------------------------------------------- #
def draw_title_slide(c: canvas_mod.Canvas, slide: dict) -> None:
    c.setFillColor(TEAL_DEEP)
    c.rect(0, 0, PAGE[0], PAGE[1], stroke=0, fill=1)
    c.setFillColor(TEAL)
    c.rect(0, 0, 3.5 * mm, PAGE[1], stroke=0, fill=1)

    style = ParagraphStyle("t", fontName=FONT["Display"], fontSize=36, leading=44, textColor=colors.white)
    p = Paragraph(inline(slide["title"]), style)
    _, h = p.wrapOn(c, WIDTH - 30 * mm, PAGE[1])
    y = PAGE[1] / 2 - h / 2 + 16 * mm
    p.drawOn(c, MARGIN_X, y)

    c.setStrokeColor(colors.Color(0.6, 0.9, 0.86, 0.7))
    c.setLineWidth(1.4)
    y -= 8 * mm
    c.line(MARGIN_X, y, MARGIN_X + 62 * mm, y)

    sub = ParagraphStyle("s", fontName=FONT["Body"], fontSize=14.5, leading=21,
                         textColor=colors.Color(1, 1, 1, 0.88))
    for kind, payload in slide["blocks"]:
        if kind in ("bullet", "text"):
            q = Paragraph(inline(payload), sub)
            _, qh = q.wrapOn(c, WIDTH, PAGE[1])
            y -= qh + 2.6 * mm
            q.drawOn(c, MARGIN_X, y)


def draw_section_slide(c: canvas_mod.Canvas, slide: dict, number: int) -> None:
    c.setFillColor(TEAL_DEEP)
    c.rect(0, 0, PAGE[0], PAGE[1], stroke=0, fill=1)

    c.setFillColor(colors.Color(0.6, 0.9, 0.86, 0.45))
    c.setFont(FONT["Display"], 15)
    c.drawString(MARGIN_X, PAGE[1] / 2 + 16 * mm, f"{number:02d}")

    style = ParagraphStyle("sec", fontName=FONT["Display"], fontSize=30, leading=37, textColor=colors.white)
    p = Paragraph(inline(slide["title"]), style)
    _, h = p.wrapOn(c, WIDTH - 40 * mm, PAGE[1])
    p.drawOn(c, MARGIN_X, PAGE[1] / 2 - h / 2)

    if slide["kicker"]:
        k = Paragraph(
            inline(slide["kicker"]),
            ParagraphStyle("sk", fontName=FONT["Body"], fontSize=13.5, leading=19,
                           textColor=colors.Color(1, 1, 1, 0.8)),
        )
        _, kh = k.wrapOn(c, WIDTH - 40 * mm, PAGE[1])
        k.drawOn(c, MARGIN_X, PAGE[1] / 2 - h / 2 - kh - 5 * mm)


def _measure(c: canvas_mod.Canvas, blocks: list[tuple[str, object]]) -> list[tuple]:
    """Measure every block before drawing, so the slide can be balanced vertically
    and an overflow can be reported instead of clipped."""
    items = []
    for kind, payload in blocks:
        if kind == "diagram":
            items.append((kind, payload, 46 * mm if payload == "timeline" else 48 * mm))
        elif kind == "chart":
            items.append((kind, payload, 74 * mm))
        elif kind == "table":
            header, *rest = payload
            rows = [[Paragraph(inline(x), CELL_H) for x in header]]
            rows += [[Paragraph(inline(x), CELL) for x in r] for r in rest]
            ncols = len(header)
            tbl = Table(rows, colWidths=[WIDTH / ncols] * ncols)
            style = [
                ("BACKGROUND", (0, 0), (-1, 0), TEAL_DEEP),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]
            for r in range(2, len(rows), 2):
                style.append(("BACKGROUND", (0, r), (-1, r), ROW_ALT))
            tbl.setStyle(TableStyle(style))
            _, th = tbl.wrapOn(c, WIDTH, PAGE[1])
            items.append((kind, tbl, th))
        elif kind == "callout":
            p = Paragraph(inline(payload), CALL)
            _, ph = p.wrapOn(c, WIDTH - 12 * mm, PAGE[1])
            items.append((kind, p, ph + 9 * mm))
        else:
            indent = 9 * mm if kind == "sub" else 0
            style = SUB if kind == "sub" else BODY
            avail = WIDTH - indent - (7 * mm if kind in ("bullet", "sub") else 0)
            p = Paragraph(inline(payload), style)
            _, ph = p.wrapOn(c, avail, PAGE[1])
            items.append((kind, p, ph))
    return items


def draw_content_slide(c: canvas_mod.Canvas, slide: dict, number: int, total: int) -> None:
    c.setFillColor(PAPER)
    c.rect(0, 0, PAGE[0], PAGE[1], stroke=0, fill=1)

    y = HEAD_TOP
    title = Paragraph(inline(slide["title"]), TITLE)
    _, h = title.wrapOn(c, WIDTH, PAGE[1])
    title.drawOn(c, MARGIN_X, y - h)
    y -= h + 2.4 * mm

    if slide["kicker"]:
        k = Paragraph(inline(slide["kicker"]), KICKER)
        _, kh = k.wrapOn(c, WIDTH, PAGE[1])
        k.drawOn(c, MARGIN_X, y - kh)
        y -= kh + 2.4 * mm

    c.setStrokeColor(TEAL)
    c.setLineWidth(2.2)
    c.line(MARGIN_X, y, MARGIN_X + 30 * mm, y)
    frame_top = y - 9 * mm

    items = _measure(c, slide["blocks"])
    content_h = sum(h for _, _, h in items) + GAP * max(len(items) - 1, 0)
    free = (frame_top - BODY_BOTTOM) - content_h
    if free < 0:
        raise SystemExit(
            f"Slide {number} ('{slide['title']}') overflows by {-free / mm:.1f} mm. "
            "Cut content rather than shipping a clipped slide."
        )
    # Sit the block a little above true centre -- optically centred, not stranded.
    y = frame_top - min(free * 0.45, 26 * mm)

    for kind, payload, h in items:
        if kind == "diagram":
            y = draw_timeline(c, y) if payload == "timeline" else draw_pipeline(c, y)
            continue
        if kind == "chart":
            y = draw_results_chart(c, y, payload or "results")
            continue
        if kind == "table":
            y -= h
            payload.drawOn(c, MARGIN_X, y)
        elif kind == "callout":
            y -= h
            c.setFillColor(TEAL_PALE)
            c.rect(MARGIN_X, y, WIDTH, h, stroke=0, fill=1)
            c.setFillColor(TEAL)
            c.rect(MARGIN_X, y, 1.8 * mm, h, stroke=0, fill=1)
            payload.drawOn(c, MARGIN_X + 7 * mm, y + 4.5 * mm)
        else:
            indent = 9 * mm if kind == "sub" else 0
            y -= h
            if kind in ("bullet", "sub"):
                c.setFillColor(TEAL if kind == "bullet" else MUTED)
                size = 1.8 * mm if kind == "bullet" else 1.3 * mm
                # Derived from the line's leading, not a constant: the sub-bullet
                # sets tighter, so a fixed offset drops its marker below the text.
                drop = (SUB if kind == "sub" else BODY).leading * 0.62
                c.circle(MARGIN_X + indent + size / 2, y + h - drop, size / 2, stroke=0, fill=1)
                payload.drawOn(c, MARGIN_X + indent + 7 * mm, y)
            else:
                payload.drawOn(c, MARGIN_X + indent, y)
        y -= GAP

    # Footer, plus a hairline progress bar.
    c.setFillColor(MUTED)
    c.setFont(FONT["Body"], 8.8)
    c.drawString(MARGIN_X, 10 * mm, "Moteur RCA — Médecine interne  ·  DeepShift AI  ·  M. K. Kouki")
    c.drawRightString(PAGE[0] - MARGIN_X, 10 * mm, f"{number} / {total}")
    c.setFillColor(RULE)
    c.rect(MARGIN_X, 14.5 * mm, WIDTH, 0.5 * mm, stroke=0, fill=1)
    c.setFillColor(TEAL)
    c.rect(MARGIN_X, 14.5 * mm, WIDTH * number / total, 0.5 * mm, stroke=0, fill=1)


def build(src: Path, out: Path) -> None:
    slides = parse(src)
    c = canvas_mod.Canvas(str(out), pagesize=PAGE)
    c.setTitle(src.stem)
    total = sum(1 for s in slides[1:] if s["kind"] == "content")
    number = 0
    section = 0
    for idx, slide in enumerate(slides):
        if idx == 0:
            draw_title_slide(c, slide)
        elif slide["kind"] == "section":
            section += 1
            draw_section_slide(c, slide, section)
        else:
            number += 1
            draw_content_slide(c, slide, number, total)
        c.showPage()
    c.save()
    faces = "system" if FONT["Body"] == "Body" else "fallback (built-in)"
    print(f"Deck written: {out}  ({len(slides)} slides, {faces} fonts)")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python scripts/gen_slides.py <slides.md> [out.pdf]")
    src = Path(sys.argv[1])
    build(src, Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
