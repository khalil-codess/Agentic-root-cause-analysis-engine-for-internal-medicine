"""Qdrant vector store — hybrid (dense + sparse) index over KB passages.

Each passage is stored as one point with two named vectors ("dense", "sparse") and
a payload holding everything needed to cite it (presentation, source, section,
text, vetted). Retrieval fuses the dense and sparse rankings with RRF in a single
`query_points` call, filtered to the requested presentation.

The qdrant client is imported lazily and cached, so this module imports without the
package installed and connects only on first real call.
"""

from __future__ import annotations

import uuid
from functools import lru_cache

from config.settings import settings
from rca.kb.embed import DENSE_DIM, Encoded
from rca.kb.ingest import Passage

DENSE = "dense"
SPARSE = "sparse"
# Fixed namespace so passage_id -> point UUID is stable across runs (idempotent).
_UUID_NS = uuid.NAMESPACE_DNS


@lru_cache(maxsize=1)
def _client():
    from qdrant_client import QdrantClient

    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
        timeout=120,  # generous: writes can be slow on first init / slow disks
    )


def _point_id(passage_id: str) -> str:
    """Deterministic UUID for a passage id (Qdrant needs int/UUID point ids)."""
    return str(uuid.uuid5(_UUID_NS, passage_id))


def ensure_collection(recreate: bool = False) -> None:
    """Create the collection with named dense + sparse vectors (idempotent)."""
    from qdrant_client import models

    client = _client()
    name = settings.qdrant_collection
    exists = client.collection_exists(name)
    if exists and not recreate:
        return
    if exists and recreate:
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config={DENSE: models.VectorParams(size=DENSE_DIM, distance=models.Distance.COSINE)},
        sparse_vectors_config={SPARSE: models.SparseVectorParams()},
    )
    # Payload index on `presentation` makes the per-presentation filter fast.
    client.create_payload_index(
        collection_name=name,
        field_name="presentation",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )


def upsert_passages(passages: list[Passage], encoded: list[Encoded]) -> int:
    """Upsert passages with their dense+sparse vectors. Returns the count."""
    from qdrant_client import models

    points = []
    for p, e in zip(passages, encoded, strict=True):
        points.append(
            models.PointStruct(
                id=_point_id(p.id),
                vector={
                    DENSE: e.dense,
                    SPARSE: models.SparseVector(indices=e.sparse_indices, values=e.sparse_values),
                },
                payload={
                    "passage_id": p.id,
                    "presentation": p.presentation,
                    "source": p.source,
                    "section": p.section,
                    "text": p.text,
                    "vetted": p.vetted,
                    "citation": p.citation,
                },
            )
        )
    _client().upsert(collection_name=settings.qdrant_collection, points=points)
    return len(points)


def hybrid_search(query: Encoded, presentation: str, k: int) -> list[dict]:
    """RRF-fused dense+sparse search, filtered to `presentation`.

    Returns a list of payload dicts, each with an added `score` key, best first.
    """
    from qdrant_client import models

    flt = models.Filter(
        must=[models.FieldCondition(key="presentation", match=models.MatchValue(value=presentation))]
    )
    prefetch = [
        models.Prefetch(query=query.dense, using=DENSE, filter=flt, limit=k * 4),
        models.Prefetch(
            query=models.SparseVector(indices=query.sparse_indices, values=query.sparse_values),
            using=SPARSE,
            filter=flt,
            limit=k * 4,
        ),
    ]
    res = _client().query_points(
        collection_name=settings.qdrant_collection,
        prefetch=prefetch,
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        query_filter=flt,
        limit=k,
        with_payload=True,
    )
    out: list[dict] = []
    for point in res.points:
        payload = dict(point.payload or {})
        payload["score"] = point.score
        out.append(payload)
    return out
