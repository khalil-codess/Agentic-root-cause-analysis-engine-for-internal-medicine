"""Grounded knowledge base — BGE-M3 embeddings indexed in Qdrant.

Provides the citation-grounded retrieval the agent needs: every retrieved unit is
a `Passage` carrying a stable id + human-readable citation, so any claim the agent
makes about a cause can point back to a source passage.
"""

from rca.kb.ingest import Passage

__all__ = ["Passage"]
