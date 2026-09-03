"""Build the causal ontology from presentations.yaml and (de)serialize it.

networkx >= 3 removed read_gpickle/write_gpickle, so we serialize the graph with
the standard library `pickle` directly.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import networkx as nx
import yaml

from config.settings import settings
from rca.ontology.graph import build_graph


def load_presentations(path: Path | None = None) -> dict[str, Any]:
    path = path or settings.presentations_config
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["presentations"]


def resolve_cuis(g: nx.DiGraph) -> nx.DiGraph:
    """Fill `cui` on cause nodes via UMLS/SNOMED when UTS access is configured.

    Imported lazily so the ontology builds even without the `requests` dependency
    or a UTS key (cause nodes keep `cui=None`).
    """
    from rca.ontology.umls import resolve_concept

    for node, data in g.nodes(data=True):
        if data.get("kind") == "cause" and not data.get("cui"):
            data["cui"] = resolve_concept(data["label"])
    return g


def build_and_save(
    path: Path | None = None,
    *,
    resolve: bool = False,
) -> nx.DiGraph:
    """Build the ontology and pickle it to `path` (default: settings.ontology_path)."""
    path = path or settings.ontology_path
    g = build_graph(load_presentations())
    if resolve:
        g = resolve_cuis(g)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(g, f)
    return g


def load_ontology(path: Path | None = None) -> nx.DiGraph:
    """Load a previously built ontology from disk."""
    path = path or settings.ontology_path
    with open(path, "rb") as f:
        return pickle.load(f)
