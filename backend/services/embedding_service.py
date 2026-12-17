"""Configurable Gemini embedding service with proactive quota pacing, retries, and query cache."""

from collections import OrderedDict, deque
from functools import lru_cache
import re
import threading
import time
from typing import Callable, Optional, Sequence

from google import genai
from google.genai import types
import numpy as np

from backend.core.config import get_settings
from backend.core.logging import get_logger

logger = get_logger("services.embedding")


class EmbeddingServiceError(Exception):
    """Raised when embedding generation fails or is misconfigured."""


# Thread-safe sliding-window rate limiter state: deque of (timestamp, item_count)
_RATE_LOCK = threading.Lock()
_EMBED_WINDOW: deque[tuple[float, int]] = deque()

# Thread-safe bounded LRU query embedding cache
_CACHE_LOCK = threading.Lock()
_QUERY_EMB_CACHE: OrderedDict[tuple[str, str, str], np.ndarray] = OrderedDict()
_CACHE_STATS = {"hits": 0, "misses": 0, "evictions": 0}


@lru_cache(maxsize=2)
def _cached_genai_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def _get_client() -> genai.Client:
    settings = get_settings()
    if not settings.gemini_api_key or settings.gemini_api_key == "your_gemini_api_key_here":
        raise EmbeddingServiceError(
            "GEMINI_API_KEY is not configured. Please set a valid Gemini API key."
        )
    return _cached_genai_client(settings.gemini_api_key)


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize embedding vectors so inner product equals cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


def _is_transient_embed_error(exc: Exception) -> tuple[bool, str]:
    msg = str(exc)
    upper = msg.upper()
    if "429" in msg or "RESOURCE_EXHAUSTED" in upper:
        return True, "429 RESOURCE_EXHAUSTED"
    if "503" in msg or "UNAVAILABLE" in upper:
        return True, "503 UNAVAILABLE"
    if any(c in msg for c in ("500", "502", "504")) or "DEADLINE_EXCEEDED" in upper:
        return True, "TRANSIENT_SERVER_ERROR"
    return False, ""


def _extract_retry_delay(exc: Exception, default: float = 30.0, cap: float = 90.0) -> float:
    """Parse Retry-After or 'retry in Xs' from a Gemini error message if present."""
    msg = str(exc)
    match = re.search(
        r"(?:retry[- ]after[:\s]+|retry in )(\d+(?:\.\d+)?)\s*s?",
        msg,
        re.IGNORECASE,
    )
    if match:
        return min(max(float(match.group(1)) + 1.5, 0.5), cap)
    resp = getattr(exc, "response", None)
    if resp is not None and hasattr(resp, "headers"):
        ra = resp.headers.get("Retry-After")
        if ra:
            try:
                return min(max(float(ra), 0.5), cap)
            except ValueError:
                pass
    return min(default, cap)


def _wait_for_quota(item_count: int) -> None:
    """Proactively pace embedding requests/items using a 60s sliding window when configured."""
    settings = get_settings()
    if settings.app_env == "test":
        return
    rpm_limit = settings.embedding_rpm_limit
    ipm_limit = settings.embedding_items_per_minute
    if rpm_limit <= 0 and ipm_limit <= 0:
        return

    while True:
        sleep_for = 0.0
        with _RATE_LOCK:
            now = time.monotonic()
            cutoff = now - 60.0
            while _EMBED_WINDOW and _EMBED_WINDOW[0][0] <= cutoff:
                _EMBED_WINDOW.popleft()

            cur_reqs = len(_EMBED_WINDOW)
            cur_items = sum(cnt for _, cnt in _EMBED_WINDOW)

            rpm_exceeded = rpm_limit > 0 and (cur_reqs + 1) > rpm_limit
            ipm_exceeded = ipm_limit > 0 and cur_items > 0 and (cur_items + item_count) > ipm_limit

            if not rpm_exceeded and not ipm_exceeded:
                _EMBED_WINDOW.append((now, item_count))
                return

            oldest_ts = _EMBED_WINDOW[0][0]
            sleep_for = max(0.2, (oldest_ts + 60.2) - now)

        logger.info(
            "Proactive embedding quota pacing: sleeping %.1fs before next batch (%d items)",
            sleep_for,
            item_count,
        )
        time.sleep(sleep_for)


def embed_texts(
    texts: Sequence[str],
    batch_size: Optional[int] = None,
    task_type: str = "RETRIEVAL_DOCUMENT",
    max_retries: Optional[int] = None,
    on_batch_complete: Optional[Callable[[int, np.ndarray], None]] = None,
) -> np.ndarray:
    """Generate L2-normalized embeddings in batches with proactive quota pacing and retries."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    settings = get_settings()
    b_size = batch_size if batch_size is not None else max(1, settings.embedding_batch_size)
    retries = settings.embedding_max_retries if max_retries is None else max_retries
    base_delay = settings.embedding_retry_base_delay
    client = _get_client()
    all_vectors: list[list[float]] = []

    try:
        for i in range(0, len(texts), b_size):
            batch = list(texts[i : i + b_size])
            _wait_for_quota(len(batch))
            response = None
            for attempt in range(retries + 1):
                try:
                    response = client.models.embed_content(
                        model=settings.gemini_embedding_model,
                        contents=batch,
                        config=types.EmbedContentConfig(task_type=task_type),
                    )
                    break
                except Exception as exc:
                    is_transient, label = _is_transient_embed_error(exc)
                    if is_transient and attempt < retries:
                        if "429" in label:
                            default_wait = max(30.0 * (attempt + 1), base_delay * (2 ** attempt))
                            delay = _extract_retry_delay(exc, default=default_wait, cap=90.0)
                        else:
                            default_wait = base_delay * (2 ** attempt)
                            delay = _extract_retry_delay(exc, default=default_wait, cap=30.0)
                        logger.warning(
                            "Gemini embedding transient error (%s, attempt %d/%d); retrying in %.1fs",
                            label,
                            attempt + 1,
                            retries,
                            delay,
                        )
                        time.sleep(delay)
                        continue
                    raise

            if response is None or not getattr(response, "embeddings", None):
                raise EmbeddingServiceError("Gemini returned empty embeddings response.")

            batch_vecs = [list(emb.values) for emb in response.embeddings]
            all_vectors.extend(batch_vecs)

            if on_batch_complete is not None:
                norm_batch = _normalize_vectors(np.array(batch_vecs, dtype=np.float32))
                on_batch_complete(i + len(batch_vecs), norm_batch)
    except EmbeddingServiceError:
        raise
    except Exception as exc:
        logger.error("Gemini embedding API call failed: %s", exc)
        raise EmbeddingServiceError(
            f"Failed to generate embeddings via Gemini API: {exc}"
        ) from exc

    matrix = np.array(all_vectors, dtype=np.float32)
    return _normalize_vectors(matrix)


def get_query_cache_stats() -> dict[str, int]:
    """Return bounded query embedding cache statistics."""
    with _CACHE_LOCK:
        return {**_CACHE_STATS, "size": len(_QUERY_EMB_CACHE)}


def clear_query_embedding_cache() -> None:
    """Clear the query embedding cache and reset hit/miss counters."""
    with _CACHE_LOCK:
        _QUERY_EMB_CACHE.clear()
        _CACHE_STATS["hits"] = 0
        _CACHE_STATS["misses"] = 0
        _CACHE_STATS["evictions"] = 0


def embed_query(query: str, use_cache: bool = True) -> np.ndarray:
    """Generate (or return cached) L2-normalized embedding vector for a search query."""
    cleaned = " ".join(query.strip().split())
    if not cleaned:
        raise EmbeddingServiceError("Cannot embed an empty query.")

    settings = get_settings()
    max_size = settings.query_embedding_cache_size
    cache_key = (settings.gemini_embedding_model, "RETRIEVAL_QUERY", cleaned)

    if use_cache and max_size > 0:
        with _CACHE_LOCK:
            cached = _QUERY_EMB_CACHE.get(cache_key)
            if cached is not None:
                _QUERY_EMB_CACHE.move_to_end(cache_key)
                _CACHE_STATS["hits"] += 1
                return cached.copy()
            _CACHE_STATS["misses"] += 1

    matrix = embed_texts([cleaned], task_type="RETRIEVAL_QUERY")
    vec = matrix[0]

    if use_cache and max_size > 0:
        with _CACHE_LOCK:
            _QUERY_EMB_CACHE[cache_key] = vec.copy()
            _QUERY_EMB_CACHE.move_to_end(cache_key)
            while len(_QUERY_EMB_CACHE) > max_size:
                _QUERY_EMB_CACHE.popitem(last=False)
                _CACHE_STATS["evictions"] += 1

    return vec.copy()
