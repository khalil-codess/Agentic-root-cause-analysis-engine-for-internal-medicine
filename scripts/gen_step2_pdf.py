"""Generate docs/step2_ontology_kb.pdf — diagrams + detailed explanations of
Step 2 (causal ontology + knowledge base). Pure reportlab (no native deps).

Usage:
    python scripts/gen_step2_pdf.py
"""

from __future__ import annotations

import math
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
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
)

OUT = Path(__file__).resolve().parent.parent / "docs" / "step2_ontology_kb.pdf"

TEAL = colors.HexColor("#0f766e")
INK = colors.HexColor("#1f2937")
BLUE = colors.HexColor("#dbeafe")
BLUE_EDGE = colors.HexColor("#3b82f6")
GRAY = colors.HexColor("#f1f5f9")
GRAY_EDGE = colors.HexColor("#94a3b8")
GREEN = colors.HexColor("#16a34a")
RED = colors.HexColor("#dc2626")
AMBER = colors.HexColor("#f59e0b")


# --------------------------------------------------------------------------- #
# Diagram primitives                                                          #
# --------------------------------------------------------------------------- #
def box(dwg, x, y, w, h, text, fill, edge, tsize=8, tcolor=INK):
    dwg.add(Rect(x, y, w, h, rx=4, ry=4, fillColor=fill, strokeColor=edge, strokeWidth=1))
    for i, line in enumerate(text.split("\n")):
        cy = y + h / 2 + (len(text.split("\n")) - 1) * (tsize + 1) / 2 - i * (tsize + 1) - tsize / 2 + 1
        dwg.add(String(x + w / 2, cy, line, fontSize=tsize, textAnchor="middle", fillColor=tcolor))


def arrow(dwg, x1, y1, x2, y2, color=INK, width=1, label="", lcolor=INK):
    dwg.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=width))
    ang = math.atan2(y2 - y1, x2 - x1)
    a = 6
    p1 = (x2, y2)
    p2 = (x2 - a * math.cos(ang - 0.5), y2 - a * math.sin(ang - 0.5))
    p3 = (x2 - a * math.cos(ang + 0.5), y2 - a * math.sin(ang + 0.5))
    dwg.add(Polygon([*p1, *p2, *p3], fillColor=color, strokeColor=color))
    if label:
        dwg.add(
            String(
                (x1 + x2) / 2, (y1 + y2) / 2 + 3, label, fontSize=6.5, textAnchor="middle", fillColor=lcolor
            )
        )


def ontology_diagram() -> Drawing:
    """Presentation -> causes -> shared findings (supports/contradicts)."""
    d = Drawing(470, 250)
    # Presentation node
    box(d, 175, 220, 120, 24, "presentation:\nhyponatremia", BLUE, TEAL, 8, INK)
    # Cause nodes
    box(d, 70, 150, 90, 26, "cause: SIADH", colors.HexColor("#e0f2fe"), BLUE_EDGE, 8)
    box(d, 300, 150, 110, 26, "cause:\nHypovolaemic", colors.HexColor("#e0f2fe"), BLUE_EDGE, 8)
    arrow(d, 220, 220, 130, 176, GRAY_EDGE, 1, "has_cause")
    arrow(d, 250, 220, 350, 176, GRAY_EDGE, 1, "has_cause")
    # Finding nodes
    box(d, 20, 60, 95, 22, "finding:\neuvolaemia", GRAY, GRAY_EDGE, 7.5)
    box(d, 130, 60, 110, 22, "finding:\nurine_osm_high", GRAY, GRAY_EDGE, 7.5)
    box(d, 260, 60, 110, 22, "finding:\nhypovolaemia", GRAY, GRAY_EDGE, 7.5)
    # Edges to SIADH
    arrow(d, 70, 82, 100, 150, GREEN, 1.3, "supports", GREEN)
    arrow(d, 175, 82, 120, 150, GREEN, 1.3, "supports", GREEN)
    arrow(d, 300, 82, 150, 150, RED, 1.3, "contradicts", RED)
    # Shared finding hypovolaemia -> Hypovolaemic cause (supports)
    arrow(d, 340, 82, 350, 150, GREEN, 1.3, "supports", GREEN)
    # Legend
    d.add(String(20, 30, "Legend:", fontSize=7.5, fillColor=INK))
    d.add(Line(60, 32, 78, 32, strokeColor=GREEN, strokeWidth=1.3))
    d.add(String(82, 30, "supports (strength in [0,1])", fontSize=7, fillColor=INK))
    d.add(Line(230, 32, 248, 32, strokeColor=RED, strokeWidth=1.3))
    d.add(String(252, 30, "contradicts", fontSize=7, fillColor=INK))
    d.add(
        String(
            20,
            14,
            "'hypovolaemia' is a SHARED finding: contradicts SIADH but supports Hypovolaemic -> expresses near-miss.",
            fontSize=6.8,
            fillColor=colors.HexColor("#6b7280"),
        )
    )
    return d


def kb_pipeline_diagram() -> Drawing:
    """Sources -> ingest -> BGE-M3 -> Qdrant hybrid -> retriever -> citations."""
    d = Drawing(470, 210)
    y = 150
    box(d, 8, y, 78, 40, "Sources\nMSD / Merck\n(or dev seed)", GRAY, GRAY_EDGE, 7)
    box(d, 100, y, 84, 40, "ingest.py\nchunk ->\nPassage\n[id, citation]", BLUE, BLUE_EDGE, 7)
    box(d, 198, y, 84, 40, "embed.py\nBGE-M3\ndense + sparse", colors.HexColor("#fef9c3"), AMBER, 7)
    box(d, 296, y, 84, 40, "qdrant_store\ndense + sparse\nRRF fusion", colors.HexColor("#dcfce7"), GREEN, 7)
    box(d, 394, y, 70, 40, "retriever\nretrieve()\nformat_context", BLUE, BLUE_EDGE, 7)
    for x in (86, 184, 282, 380):
        arrow(d, x, y + 20, x + 14, y + 20, INK, 1.2)
    # Filter note
    box(d, 296, 95, 84, 26, "filter:\npresentation", colors.HexColor("#fee2e2"), RED, 7)
    arrow(d, 338, 121, 338, y, RED, 1, "")
    # Output
    box(d, 150, 40, 200, 30, "Evidence grounded on [passage_id]\n(citation-constrained generation)", colors.HexColor("#eef2ff"), BLUE_EDGE, 7.5, INK)
    arrow(d, 429, y, 380, 70, INK, 1.2)
    d.add(
        String(
            8,
            18,
            "Idempotent: content-derived ids -> re-running build_kb upserts in place, no duplicates.",
            fontSize=6.8,
            fillColor=colors.HexColor("#6b7280"),
        )
    )
    return d


# --------------------------------------------------------------------------- #
# Document                                                                    #
# --------------------------------------------------------------------------- #
def build() -> None:
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], textColor=TEAL, fontSize=16, spaceAfter=6)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], textColor=TEAL, fontSize=12, spaceBefore=10, spaceAfter=4)
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=9.2, leading=13, alignment=TA_LEFT)
    cap = ParagraphStyle("cap", parent=styles["BodyText"], fontSize=8, textColor=colors.HexColor("#6b7280"), spaceBefore=2, spaceAfter=8)

    def bullets(items):
        return ListFlowable(
            [ListItem(Paragraph(t, body), leftIndent=6) for t in items],
            bulletType="bullet",
            start="•",
            leftIndent=12,
        )

    story = []
    story.append(Paragraph("Étape 2 — Ontologie causale &amp; Base de connaissances", h1))
    story.append(Paragraph("Moteur RCA agentique pour la médecine interne · DeepShift AI — Projet 1", cap))
    story.append(HRFlowable(width="100%", color=TEAL, thickness=1.2, spaceAfter=8))
    story.append(
        Paragraph(
            "Le Step 2 fournit les deux fondations sur lesquelles raisonne l'agent : une "
            "<b>ontologie causale</b> qui discipline le raisonnement (quelles causes proposer, quelles "
            "preuves les augmentent/diminuent) et une <b>base de connaissances</b> vétée qui permet la "
            "<b>génération contrainte par citation</b> (toute affirmation doit pointer vers un passage "
            "source). Les deux se construisent depuis le schéma de raisonnement clinicien "
            "(<font face='Courier'>config/presentations.yaml</font>).",
            body,
        )
    )

    # --- Ontology ---
    story.append(Paragraph("1. Ontologie causale (src/rca/ontology/)", h2))
    story.append(
        Paragraph(
            "Rôle : borner et rendre auditable le raisonnement. Le nœud de génération d'hypothèses ne "
            "peut proposer que des causes présentes dans l'ontologie ; la pondération consulte les "
            "arêtes typées pour orienter la recherche de preuves.",
            body,
        )
    )
    story.append(ontology_diagram())
    story.append(Paragraph("Fig. 1 — Structure du graphe : présentation → causes → findings, arêtes supports/contradicts pondérées.", cap))
    story.append(
        Paragraph(
            "<b>Structure du graphe</b> (DiGraph networkx). Trois types de nœuds : "
            "<font face='Courier'>presentation</font>, <font face='Courier'>cause</font> "
            "(attributs : présentation, label, cui), <font face='Courier'>finding</font>. Deux types "
            "d'arêtes : <font face='Courier'>has_cause</font> (présentation→cause) et "
            "<font face='Courier'>supports</font>/<font face='Courier'>contradicts</font> "
            "(finding→cause, avec <font face='Courier'>strength</font> ∈ [0,1]).",
            body,
        )
    )
    story.append(
        bullets(
            [
                "<b>Findings partagés</b> : un même finding relie plusieurs causes (ex. "
                "<font face='Courier'>mcv_low</font> <i>supports</i> la carence martiale mais "
                "<i>contradicts</i> la carence B12) — c'est ce qui encode les cas near-miss.",
                "<b>API de requête</b> : <font face='Courier'>causes_for()</font> (whitelist de "
                "génération), <font face='Courier'>edges_for_cause()</font> et "
                "<font face='Courier'>findings_for_cause()</font> (preuves discriminantes typées).",
                "<b>UMLS/SNOMED offline-safe</b> : <font face='Courier'>umls.resolve_concept()</font> "
                "renvoie le CUI si la clé UTS est configurée, sinon <font face='Courier'>None</font> — "
                "l'ontologie se construit sans bloquer avant l'accès licencié.",
                "<b>Sérialisation</b> via <font face='Courier'>pickle</font> (networkx ≥3 a retiré "
                "<font face='Courier'>write_gpickle</font>) → <font face='Courier'>data/ontology.gpickle</font>.",
                "<b>Vérifié (run réel)</b> : 3 présentations, 17 causes, 89 findings, "
                "<b>109 nœuds / 118 arêtes</b> ; roundtrip pickle ; requêtes SIADH = 5 supports + 4 "
                "contradicts ; cause inconnue → liste vide.",
            ]
        )
    )

    # --- KB ---
    story.append(Paragraph("2. Base de connaissances (src/rca/kb/)", h2))
    story.append(
        Paragraph(
            "Rôle : fournir des <b>passages citables</b> et une <b>recherche hybride</b> (sémantique + "
            "lexicale). La recherche hybride est cruciale en médecine, où les termes exacts "
            "(« ferritine », « BNP ») pèsent autant que le sens.",
            body,
        )
    )
    story.append(kb_pipeline_diagram())
    story.append(Paragraph("Fig. 2 — Pipeline KB : ingestion → embeddings BGE-M3 → index Qdrant hybride → retriever citable.", cap))
    story.append(
        bullets(
            [
                "<b>ingest.py</b> — modèle <font face='Courier'>Passage</font> (id déterministe + "
                "<font face='Courier'>citation</font>), chunker par section Markdown, ingestion de "
                "<font face='Courier'>data/kb_sources/&lt;présentation&gt;/</font>. Un <b>seed de dev</b> "
                "dérivé du schéma (marqué <font face='Courier'>vetted=False</font>, exclu de l'éval) "
                "débloque le retriever avant les textes MSD.",
                "<b>embed.py</b> — <b>BGE-M3</b> produit en un passage un vecteur dense (1024-d, "
                "sémantique) et des poids sparse (lexicaux). Modèle chargé en lazy (~2 Go).",
                "<b>qdrant_store.py</b> — collection à vecteurs nommés (dense cosinus + sparse) ; "
                "recherche par <b>fusion RRF</b> des deux classements en une requête, <b>filtrée par "
                "présentation</b> (index payload). Id de point = UUID déterministe du passage.",
                "<b>retriever.py</b> — API <font face='Courier'>retrieve(query, presentation, k)</font> ; "
                "<font face='Courier'>format_context()</font> rend les passages avec des balises "
                "<font face='Courier'>[passage_id]</font> que le LLM doit reprendre pour citer.",
                "<b>scripts/build_kb.py</b> — pipeline <i>ingest → embed → upsert</i>, idempotent "
                "(<font face='Courier'>--recreate/--no-seed/--batch</font>).",
                "<b>Vérifié</b> : chunker et seed (17 passages) en run réel ; embed/qdrant testés hors "
                "services (import lazy) — run bout-en-bout au démarrage de Qdrant + download BGE-M3.",
            ]
        )
    )

    # --- Link to agent ---
    story.append(Paragraph("3. Comment ces deux briques alimentent l'agent (Step 3)", h2))
    story.append(
        Paragraph(
            "L'<b>ontologie</b> fournit la whitelist de causes et les arêtes typées → elle borne la "
            "génération d'hypothèses et guide la pondération. La <b>KB</b> fournit les passages cités → "
            "chaque preuve <font face='Courier'>Evidence</font> reçoit un "
            "<font face='Courier'>source_passage_id</font> + <font face='Courier'>citation</font>. "
            "Ensemble, elles rendent possible le différenciateur du projet : un différentiel "
            "<b>transparent, ancré et auditable</b>, que ni MAI-DxO ni AMIE n'exposent.",
            body,
        )
    )

    SimpleDocTemplate(
        str(OUT),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="Étape 2 — Ontologie & Base de connaissances",
    ).build(story)
    print(f"PDF written: {OUT}")


if __name__ == "__main__":
    build()
