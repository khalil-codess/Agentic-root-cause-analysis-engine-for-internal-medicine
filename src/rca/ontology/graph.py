"""Build and query the causal ontology as a directed networkx graph.

Graph shape
-----------
Nodes carry a ``kind`` attribute:
  - ``kind="presentation"``  one per target presentation (hyponatremia, ...)
  - ``kind="cause"``         a candidate root cause, attrs: presentation, label, cui
  - ``kind="finding"``       a discriminating finding (lab/history feature)

Edges:
  - presentation --"has_cause"--> cause
  - finding --"supports"|"contradicts"--> cause   (attr: strength in [0,1])

Finding nodes are shared across presentations (a finding like ``mcv_low`` may link
to several causes), which is what lets the ontology express near-miss overlaps.
"""

from __future__ import annotations

from typing import Any

import networkx as nx


def build_graph(presentations: dict[str, Any]) -> nx.DiGraph:
    """Build the ontology from the parsed presentations.yaml `presentations` block."""
    g = nx.DiGraph()

    for pres_key, pres in presentations.items():
        pres_node = f"presentation:{pres_key}"
        g.add_node(pres_node, kind="presentation", key=pres_key, label=pres.get("label", pres_key))

        for cause in pres["causes"]:
            cause_node = f"cause:{pres_key}:{cause['name']}"
            g.add_node(
                cause_node,
                kind="cause",
                presentation=pres_key,
                label=cause["name"],
                cui=cause.get("cui"),
            )
            g.add_edge(pres_node, cause_node, kind="has_cause")

            for link in cause["links"]:
                finding_node = f"finding:{link['finding']}"
                if finding_node not in g:
                    g.add_node(finding_node, kind="finding", name=link["finding"])
                g.add_edge(
                    finding_node,
                    cause_node,
                    kind=link["polarity"],  # "supports" | "contradicts"
                    strength=float(link["strength"]),
                )

    return g


def causes_for(g: nx.DiGraph, presentation: str) -> list[str]:
    """Candidate cause labels for a presentation (the hypothesis-generation whitelist)."""
    pres_node = f"presentation:{presentation}"
    if pres_node not in g:
        return []
    return [
        g.nodes[c]["label"]
        for _, c, d in g.out_edges(pres_node, data=True)
        if d.get("kind") == "has_cause"
    ]


def _cause_node(g: nx.DiGraph, presentation: str, cause_label: str) -> str | None:
    node = f"cause:{presentation}:{cause_label}"
    return node if node in g else None


def edges_for_cause(
    g: nx.DiGraph, presentation: str, cause_label: str
) -> list[tuple[str, str, float]]:
    """Return (finding_name, polarity, strength) for a cause. Empty if unknown."""
    node = _cause_node(g, presentation, cause_label)
    if node is None:
        return []
    out: list[tuple[str, str, float]] = []
    for finding_node, _, d in g.in_edges(node, data=True):
        if d.get("kind") in ("supports", "contradicts"):
            out.append((g.nodes[finding_node]["name"], d["kind"], d["strength"]))
    return out


def findings_for_cause(
    g: nx.DiGraph, presentation: str, cause_label: str, polarity: str | None = None
) -> list[str]:
    """Finding names linked to a cause, optionally filtered by polarity."""
    return [
        name
        for name, pol, _ in edges_for_cause(g, presentation, cause_label)
        if polarity is None or pol == polarity
    ]
