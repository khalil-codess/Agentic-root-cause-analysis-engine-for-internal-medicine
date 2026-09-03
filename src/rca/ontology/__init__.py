"""Symptom/causal ontology — nodes = findings/causes, edges = supports/contradicts.

Built from config/presentations.yaml (the clinician-signed reasoning schema). Keeps
the agent's reasoning disciplined and auditable: hypothesis generation may only
propose causes present in the ontology, and evidence weighting consults the typed
edges.
"""

from rca.ontology.graph import (
    build_graph,
    causes_for,
    edges_for_cause,
    findings_for_cause,
)

__all__ = ["build_graph", "causes_for", "edges_for_cause", "findings_for_cause"]
