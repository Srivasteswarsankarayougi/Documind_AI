"""Hybrid retrieval combining FAISS semantic search, BM25 keyword search, configurable RRF, and deduplicating reranker."""

from collections import Counter
import json
import math
import re
from typing import Any, Optional

import numpy as np
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.core.logging import get_logger
from backend.database.models import Document, DocumentChunk
from backend.services.vector_service import VectorIndexError, search_index

logger = get_logger("services.hybrid_search")

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "and", "or", "with", "by", "from",
    "this", "that", "these", "those", "it", "its", "as", "if", "what", "which",
    "who", "whom", "when", "where", "why", "how", "do", "does", "did", "can",
    "could", "would", "should", "will", "about", "into", "all", "any",
}


def tokenize(text: str) -> list[str]:
    """Tokenize text preserving technical compound terms (e.g. '30-day', '99.95') and sub-tokens."""
    lower = text.lower()
    raw_tokens = re.findall(r"[a-z0-9]+(?:[-./][a-z0-9]+)*", lower)
    tokens: list[str] = []
    for tok in raw_tokens:
        if len(tok) > 1 and tok not in _STOPWORDS:
            tokens.append(tok)
        if "-" in tok or "." in tok or "/" in tok:
            for sub in re.split(r"[-./]", tok):
                if len(sub) > 1 and sub not in _STOPWORDS:
                    tokens.append(sub)
    return tokens


def _token_jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def deduplicate_chunks(
    chunks: list[dict[str, Any]],
    similarity_threshold: float = 0.82,
) -> list[dict[str, Any]]:
    """Remove exact duplicate chunk IDs and near-identical overlapping chunks on the same page."""
    kept: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    kept_tokens: list[tuple[int, int, set[str]]] = []

    for c in chunks:
        cid = int(c["chunk_id"])
        if cid in seen_ids:
            continue
        doc_id = int(c["document_id"])
        page_num = int(c["page_number"])
        toks = set(tokenize(c["text"]))

        is_near_dup = False
        for k_doc, k_page, k_toks in kept_tokens:
            if k_doc == doc_id and k_page == page_num:
                if _token_jaccard(toks, k_toks) >= similarity_threshold:
                    is_near_dup = True
                    break

        if not is_near_dup:
            seen_ids.add(cid)
            kept_tokens.append((doc_id, page_num, toks))
            kept.append(c)

    return kept


def bm25_search_chunks(
    db: Session,
    documents: list[Document],
    query: str,
    top_k: int = 10,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict[str, Any]]:
    """Run BM25Okapi keyword search with exact-phrase boosting over DocumentChunk records."""
    query_terms = tokenize(query)
    if not query_terms or not documents:
        return []

    query_lower = " ".join(query.lower().split())
    doc_map = {d.id: d for d in documents}
    chunks = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id.in_(list(doc_map.keys())))
        .all()
    )
    if not chunks:
        return []

    tokenized_docs: list[list[str]] = []
    doc_freqs: Counter[str] = Counter()
    for ch in chunks:
        toks = tokenize(ch.chunk_text)
        tokenized_docs.append(toks)
        for term in set(toks):
            doc_freqs[term] += 1

    n_docs = len(chunks)
    avgdl = sum(len(t) for t in tokenized_docs) / max(n_docs, 1)

    scored: list[dict[str, Any]] = []
    for ch, toks in zip(chunks, tokenized_docs):
        if not toks:
            continue
        tf_map = Counter(toks)
        dl = len(toks)
        score = 0.0
        for q_term in query_terms:
            tf = tf_map.get(q_term, 0)
            if tf == 0:
                continue
            df = doc_freqs.get(q_term, 0)
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = tf + k1 * (1.0 - b + b * (dl / max(avgdl, 1.0)))
            score += idf * ((tf * (k1 + 1.0)) / denom)

        if score > 0.0:
            # Exact multi-word phrase boost
            if len(query_lower) > 5 and query_lower in " ".join(ch.chunk_text.lower().split()):
                score *= 1.25

            doc_obj = doc_map[ch.document_id]
            meta = json.loads(ch.chunk_metadata or "{}")
            scored.append(
                {
                    "chunk_id": ch.id,
                    "chunk_index": ch.chunk_index,
                    "document_id": ch.document_id,
                    "document_name": doc_obj.original_filename,
                    "page_number": ch.page_number,
                    "section_heading": meta.get("section_heading"),
                    "text": ch.chunk_text,
                    "bm25_score": score,
                    "score": score,
                }
            )

    scored.sort(key=lambda x: x["bm25_score"], reverse=True)
    return scored[:top_k]


def reciprocal_rank_fusion(
    semantic_hits: list[dict[str, Any]],
    keyword_hits: list[dict[str, Any]],
    k_rrf: Optional[int] = None,
    semantic_weight: Optional[float] = None,
    bm25_weight: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Fuse semantic and keyword ranked lists via weighted Reciprocal Rank Fusion (RRF)."""
    settings = get_settings()
    k = k_rrf if k_rrf is not None else settings.rrf_k
    w_sem = semantic_weight if semantic_weight is not None else settings.semantic_weight
    w_bm25 = bm25_weight if bm25_weight is not None else settings.bm25_weight

    fused: dict[int, dict[str, Any]] = {}

    for rank, item in enumerate(semantic_hits, start=1):
        cid = int(item["chunk_id"])
        entry = fused.setdefault(cid, dict(item))
        entry["semantic_score"] = float(item.get("score", 0.0))
        entry["rrf_score"] = entry.get("rrf_score", 0.0) + w_sem * (1.0 / (k + rank))

    for rank, item in enumerate(keyword_hits, start=1):
        cid = int(item["chunk_id"])
        entry = fused.setdefault(cid, dict(item))
        entry["bm25_score"] = float(item.get("bm25_score", 0.0))
        entry["rrf_score"] = entry.get("rrf_score", 0.0) + w_bm25 * (1.0 / (k + rank))

    results = list(fused.values())
    for r in results:
        r.setdefault("semantic_score", 0.0)
        r.setdefault("bm25_score", 0.0)
        r["score"] = round(float(r["rrf_score"]), 6)

    results.sort(key=lambda x: x["rrf_score"], reverse=True)
    return results


def rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    top_k: int,
    provider: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Rerank fused candidate chunks, deduplicate overlapping chunks, and select Top-K."""
    if not candidates:
        return []

    deduped = deduplicate_chunks(candidates)
    settings = get_settings()
    active_provider = (provider or settings.rerank_provider).lower()
    query_terms = set(tokenize(query))
    query_lower = " ".join(query.strip().lower().split())

    if active_provider == "gemini" and len(deduped) > 1:
        try:
            from backend.services.llm_service import generate_json

            passages = [
                f"[{idx}] {c['text'][:450]}"
                for idx, c in enumerate(deduped[:15])
            ]
            prompt = (
                f"Query: {query}\n\n"
                "Rank the following passages from most relevant to least relevant for answering the query. "
                'Return JSON: {"ranked_indices": [0, 2, ...]}\n\n'
                + "\n---\n".join(passages)
            )
            data = generate_json(prompt=prompt, temperature=0.0)
            ranked_indices = [
                int(i)
                for i in (data.get("ranked_indices") or [])
                if isinstance(i, int) and 0 <= i < len(deduped)
            ]
            seen = set()
            ordered: list[dict[str, Any]] = []
            for idx in ranked_indices:
                if idx not in seen:
                    seen.add(idx)
                    ordered.append(deduped[idx])
            for idx, c in enumerate(deduped):
                if idx not in seen:
                    ordered.append(c)
            return ordered[:top_k]
        except Exception as exc:
            logger.warning("Gemini reranker failed, falling back to lexical_fusion: %s", exc)

    # Default: deterministic lexical_fusion reranker with heading & phrase boosts
    max_rrf = max((c.get("rrf_score", c.get("score", 0.0)) for c in deduped), default=1.0) or 1.0
    for c in deduped:
        chunk_terms = set(tokenize(c["text"]))
        overlap = len(query_terms & chunk_terms) / max(len(query_terms), 1)
        heading_terms = set(tokenize(c.get("section_heading") or ""))
        heading_bonus = 0.08 * (len(query_terms & heading_terms) / max(len(query_terms), 1)) if heading_terms else 0.0
        exact_phrase_bonus = (
            0.15
            if (len(query_lower) > 4 and query_lower in " ".join(c["text"].lower().split()))
            else 0.0
        )
        norm_rrf = c.get("rrf_score", c.get("score", 0.0)) / max_rrf
        sem_score = max(0.0, float(c.get("semantic_score", 0.0)))
        c["rerank_score"] = round(
            0.50 * norm_rrf + 0.25 * overlap + 0.20 * sem_score + heading_bonus + exact_phrase_bonus,
            4,
        )

    deduped.sort(key=lambda x: x["rerank_score"], reverse=True)
    # Apply relative rerank score cutoff to filter weakly relevant tail chunks
    if deduped and settings.rerank_relative_score_ratio > 0:
        top_rr = deduped[0]["rerank_score"]
        cutoff = top_rr * settings.rerank_relative_score_ratio
        filtered = [c for c in deduped if c["rerank_score"] >= cutoff]
        if filtered:
            deduped = filtered
    return deduped[:top_k]


def hybrid_retrieve(
    db: Session,
    documents: list[Document],
    query: str,
    query_vector: Optional[np.ndarray],
    top_k: int = 5,
    use_hybrid: bool = True,
    use_rerank: bool = True,
    min_semantic_score: Optional[float] = None,
    retrieval_mode: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Retrieve top-k chunks using 'faiss_only', 'bm25_only', or 'hybrid' (FAISS + BM25 + RRF)."""
    settings = get_settings()
    floor_score = settings.rag_min_similarity if min_semantic_score is None else min_semantic_score
    mode = (retrieval_mode or ("hybrid" if use_hybrid else "faiss_only")).lower()
    candidate_k = max(top_k * 3, 12)
    semantic_hits: list[dict[str, Any]] = []
    keyword_hits: list[dict[str, Any]] = []

    if mode in ("hybrid", "faiss_only") and query_vector is not None:
        for doc in documents:
            try:
                hits = search_index(doc.id, query_vector, top_k=candidate_k)
                for h in hits:
                    if float(h.get("score", 0.0)) >= floor_score:
                        semantic_hits.append(h)
            except VectorIndexError:
                continue
        semantic_hits.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        # Apply relative score cutoff to suppress irrelevant high-floor semantic noise
        if semantic_hits and settings.rag_relative_score_ratio > 0:
            top_sem = float(semantic_hits[0].get("score", 0.0))
            rel_cutoff = max(floor_score, top_sem * settings.rag_relative_score_ratio)
            semantic_hits = [
                h for h in semantic_hits if float(h.get("score", 0.0)) >= rel_cutoff
            ]
        semantic_hits = semantic_hits[:candidate_k]

    if mode in ("hybrid", "bm25_only"):
        keyword_hits = bm25_search_chunks(db, documents, query, top_k=candidate_k)

    if mode == "hybrid":
        fused = reciprocal_rank_fusion(semantic_hits, keyword_hits)
    elif mode == "bm25_only":
        for item in keyword_hits:
            item["semantic_score"] = 0.0
            item["rrf_score"] = float(item.get("bm25_score", 0.0))
        fused = keyword_hits
    else:  # faiss_only
        for item in semantic_hits:
            item["semantic_score"] = float(item.get("score", 0.0))
            item["rrf_score"] = float(item.get("score", 0.0))
        fused = semantic_hits

    if not fused:
        return []

    if use_rerank:
        return rerank_candidates(query, fused, top_k=top_k)
    return deduplicate_chunks(fused)[:top_k]
