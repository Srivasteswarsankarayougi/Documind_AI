"""FAISS vector index management per document."""

from collections import OrderedDict
import json
import os
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from backend.core.config import get_settings
from backend.core.logging import get_logger

logger = get_logger("services.vector")


class VectorIndexError(Exception):
    """Raised when a FAISS vector index cannot be created, loaded, or searched."""


# Bounded in-memory cache: doc_id -> (mtime_ns, faiss.Index, chunk_records)
_INDEX_CACHE: OrderedDict[int, tuple[int, faiss.Index, list[dict[str, Any]]]] = OrderedDict()
_MAX_CACHED_INDEXES = 16


def _index_paths(document_id: int) -> tuple[Path, Path]:
    settings = get_settings()
    settings.ensure_directories()
    base = settings.faiss_index_path
    return base / f"doc_{document_id}.faiss", base / f"doc_{document_id}.meta.json"


def build_and_save_index(
    document_id: int,
    embeddings: np.ndarray,
    chunk_records: list[dict[str, Any]],
) -> None:
    """Build a FAISS IndexFlatIP (cosine similarity on normalized vectors) and persist it."""
    if embeddings.size == 0 or len(chunk_records) == 0:
        raise VectorIndexError("Cannot build FAISS index with zero embeddings.")
    if embeddings.shape[0] != len(chunk_records):
        raise VectorIndexError("Embeddings count does not match chunk records count.")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(np.ascontiguousarray(embeddings, dtype=np.float32))

    index_path, meta_path = _index_paths(document_id)
    tmp_index = index_path.with_suffix(".faiss.tmp")
    tmp_meta = meta_path.with_suffix(".meta.json.tmp")

    faiss.write_index(index, str(tmp_index))
    tmp_meta.write_text(json.dumps(chunk_records), encoding="utf-8")

    os.replace(tmp_index, index_path)
    os.replace(tmp_meta, meta_path)
    _INDEX_CACHE.pop(document_id, None)

    # Verify persisted index integrity
    verified = faiss.read_index(str(index_path))
    if verified.ntotal != len(chunk_records):
        raise VectorIndexError(
            f"FAISS index verification failed: expected {len(chunk_records)} vectors, found {verified.ntotal}."
        )

    logger.info(
        "Saved and verified FAISS index for document_id=%s (%d vectors, dim=%d)",
        document_id,
        len(chunk_records),
        dim,
    )


def search_index(
    document_id: int,
    query_vector: np.ndarray,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Search a document's FAISS index and return ranked chunk metadata with scores."""
    index_path, meta_path = _index_paths(document_id)
    if not index_path.exists() or not meta_path.exists():
        _INDEX_CACHE.pop(document_id, None)
        raise VectorIndexError(
            f"Vector index for document {document_id} is missing. Please re-process the document."
        )

    mtime_ns = index_path.stat().st_mtime_ns
    cached = _INDEX_CACHE.get(document_id)
    if cached is not None and cached[0] == mtime_ns:
        _INDEX_CACHE.move_to_end(document_id)
        _, index, chunk_records = cached
    else:
        index = faiss.read_index(str(index_path))
        chunk_records = json.loads(meta_path.read_text(encoding="utf-8"))
        _INDEX_CACHE[document_id] = (mtime_ns, index, chunk_records)
        if len(_INDEX_CACHE) > _MAX_CACHED_INDEXES:
            _INDEX_CACHE.popitem(last=False)

    k = min(top_k, index.ntotal)
    if k <= 0:
        return []

    q = np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32)
    scores, indices = index.search(q, k)

    results: list[dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(chunk_records):
            continue
        record = dict(chunk_records[idx])
        record["score"] = float(score)
        results.append(record)

    return results


def delete_index(document_id: int) -> None:
    """Remove a document's FAISS index, metadata, and any checkpoint files."""
    _INDEX_CACHE.pop(document_id, None)
    index_path, meta_path = _index_paths(document_id)
    base = index_path.parent
    ckpt_npz = base / f"doc_{document_id}.ckpt.npz"
    ckpt_json = base / f"doc_{document_id}.ckpt.json"
    for p in (index_path, meta_path, ckpt_npz, ckpt_json):
        if p.exists():
            p.unlink()
