"""BGE-M3 embeddings (dense + sparse) for hybrid retrieval.

BGE-M3 returns, in a single forward pass, a dense semantic vector (1024-d) and
lexical (sparse) weights per token. We use both: dense for semantic recall, sparse
for exact medical-term matching (e.g. "ferritin", "BNP"). Qdrant then fuses them.

The model (~2GB) is loaded lazily and cached as a module singleton, so importing
this module is cheap and the download happens only on first real encode.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from config.settings import settings

DENSE_DIM = 1024  # BGE-M3 dense embedding dimension


@dataclass
class Encoded:
    """Dense + sparse representation of one text."""

    dense: list[float]
    sparse_indices: list[int]
    sparse_values: list[float]


@lru_cache(maxsize=1)
def _model():
    """Lazily construct and cache the BGE-M3 model.

    fp16 is a GPU optimization; on CPU it is slow/unsupported, so enable it only
    when CUDA is available.
    """
    from FlagEmbedding import BGEM3FlagModel

    try:
        import torch

        use_fp16 = torch.cuda.is_available()
    except Exception:
        use_fp16 = False
    return BGEM3FlagModel(settings.embedding_model, use_fp16=use_fp16)


def _to_sparse(lexical_weights: dict[str, float]) -> tuple[list[int], list[float]]:
    """Convert BGE-M3 lexical weights (token_id -> weight) to Qdrant sparse arrays."""
    indices: list[int] = []
    values: list[float] = []
    for token_id, weight in lexical_weights.items():
        indices.append(int(token_id))
        values.append(float(weight))
    return indices, values


def _encode(texts: list[str]) -> list[Encoded]:
    out = _model().encode(
        texts,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )
    dense = out["dense_vecs"]
    lexical = out["lexical_weights"]
    encoded: list[Encoded] = []
    for i in range(len(texts)):
        idx, val = _to_sparse(lexical[i])
        encoded.append(Encoded(dense=list(map(float, dense[i])), sparse_indices=idx, sparse_values=val))
    return encoded


def encode_passages(texts: list[str]) -> list[Encoded]:
    """Encode KB passages for indexing."""
    return _encode(texts)


def encode_query(text: str) -> Encoded:
    """Encode a single query for retrieval."""
    return _encode([text])[0]
