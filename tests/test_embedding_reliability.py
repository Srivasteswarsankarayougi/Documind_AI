"""Tests for embedding checkpoints, resume, corruption recovery, 429/503 retries, query cache, and single-pass eval."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.core.config import get_settings
from backend.services.document_service import _checkpoint_paths, process_document_pipeline
from backend.services.embedding_service import (
    EmbeddingServiceError,
    clear_query_embedding_cache,
    embed_query,
    embed_texts,
    get_query_cache_stats,
)
from backend.services.evaluation_service import EvalCase, compare_retrieval_modes
from backend.services.vector_service import search_index
from tests.conftest import (
    TestingSessionLocal,
    deterministic_embed_texts,
    make_pdf_bytes,
    register_and_login,
    set_user_role,
)


def test_checkpoint_resume_after_partial_batch_failure(client: TestClient) -> None:
    headers = register_and_login(client, "ckpt_user", "ckpt@example.com")
    pdf_bytes = make_pdf_bytes(
        [
            "Page 1: Alpha section on cloud architecture.",
            "Page 2: Beta section on database sharding.",
            "Page 3: Gamma section on vector indexing.",
            "Page 4: Delta section on zero-trust security.",
        ]
    )

    # Upload without processing first
    up = client.post(
        "/api/documents/upload?sync=false",
        headers=headers,
        files={"files": ("multi.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()[0]["id"]

    # First run: succeed on batch 1 (2 chunks), fail on batch 2
    call_texts: list[list[str]] = []

    def _flaky_embed(texts, **_kwargs):
        call_texts.append(list(texts))
        # Simulate batch_size=2 via on_batch_complete
        on_batch = _kwargs.get("on_batch_complete")
        vecs = deterministic_embed_texts(texts[:2])
        if on_batch:
            on_batch(2, vecs)
        raise EmbeddingServiceError("Simulated transient failure on batch 2")

    db = TestingSessionLocal()
    try:
        with patch("backend.services.document_service.embed_texts", side_effect=_flaky_embed):
            doc = process_document_pipeline(db, doc_id)
        assert doc.processing_status == "failed"

        npz_path, json_path = _checkpoint_paths(doc_id)
        assert npz_path.exists()
        assert json_path.exists()

        # Second run (resume after restart): must only embed remaining 2 chunks!
        resumed_inputs: list[list[str]] = []

        def _resume_embed(texts, **_kwargs):
            resumed_inputs.append(list(texts))
            vecs = deterministic_embed_texts(texts)
            on_batch = _kwargs.get("on_batch_complete")
            if on_batch:
                on_batch(len(texts), vecs)
            return vecs

        with patch("backend.services.document_service.embed_texts", side_effect=_resume_embed):
            doc2 = process_document_pipeline(db, doc_id)

        assert doc2.processing_status == "processed"
        assert doc2.chunk_count == 4
        assert len(resumed_inputs) == 1
        assert len(resumed_inputs[0]) == 2  # Only the remaining 2 chunks!
        assert not npz_path.exists()
        assert not json_path.exists()

        # Verify all 4 vectors are searchable in FAISS
        q_vec = deterministic_embed_texts(["zero-trust security"])[0]
        hits = search_index(doc_id, q_vec, top_k=4)
        assert len(hits) == 4
    finally:
        db.close()


def test_corrupted_checkpoint_recovery(client: TestClient) -> None:
    headers = register_and_login(client, "corrupt_u", "corrupt@example.com")
    pdf_bytes = make_pdf_bytes(["Page 1: Recovery test.", "Page 2: Second page."])
    up = client.post(
        "/api/documents/upload?sync=false",
        headers=headers,
        files={"files": ("corrupt.pdf", pdf_bytes, "application/pdf")},
    )
    doc_id = up.json()[0]["id"]

    npz_path, json_path = _checkpoint_paths(doc_id)
    npz_path.write_bytes(b"corrupted-not-a-valid-npz")
    json_path.write_text("{bad json", encoding="utf-8")

    db = TestingSessionLocal()
    try:
        with patch(
            "backend.services.document_service.embed_texts",
            side_effect=lambda texts, **kw: (
                kw["on_batch_complete"](len(texts), deterministic_embed_texts(texts))
                if kw.get("on_batch_complete")
                else None
            )
            or deterministic_embed_texts(texts),
        ):
            doc = process_document_pipeline(db, doc_id)
        assert doc.processing_status == "processed"
        assert not npz_path.exists()
    finally:
        db.close()


def test_embedding_429_and_503_retries() -> None:
    calls = {"n": 0}

    def _flaky_embed_api(**_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("429 RESOURCE_EXHAUSTED. retry in 0.5s")
        if calls["n"] == 2:
            raise RuntimeError("503 UNAVAILABLE. Retry-After: 0.5")
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0, 0.0])])

    mock_client = SimpleNamespace(models=SimpleNamespace(embed_content=_flaky_embed_api))
    with (
        patch("backend.services.embedding_service._get_client", return_value=mock_client),
        patch("backend.services.embedding_service.time.sleep") as sleep_mock,
    ):
        vecs = embed_texts(["hello world"])
    assert vecs.shape == (1, 3)
    assert calls["n"] == 3
    assert sleep_mock.call_count == 2

    # Non-transient 400 fails immediately
    mock_400 = SimpleNamespace(
        models=SimpleNamespace(
            embed_content=lambda **_kw: (_ for _ in ()).throw(RuntimeError("400 INVALID_ARGUMENT"))
        )
    )
    with (
        patch("backend.services.embedding_service._get_client", return_value=mock_400),
        patch("backend.services.embedding_service.time.sleep") as sleep_mock2,
        pytest.raises(EmbeddingServiceError),
    ):
        embed_texts(["hello"])
    assert sleep_mock2.call_count == 0


def test_query_embedding_cache_hit_miss_eviction_and_model_invalidation(monkeypatch) -> None:
    clear_query_embedding_cache()
    api_calls = {"n": 0}

    def _mock_embed(texts, **_kwargs):
        api_calls["n"] += 1
        return deterministic_embed_texts(texts)

    with patch("backend.services.embedding_service.embed_texts", side_effect=_mock_embed):
        v1 = embed_query("What is   the SLA? ")
        v2 = embed_query("What is the SLA?")
        assert np.allclose(v1, v2)
        assert api_calls["n"] == 1
        stats = get_query_cache_stats()
        assert stats["hits"] == 1
        assert stats["misses"] == 1

        # Mutating returned vector must not corrupt cached copy
        v1[0] = 999.0
        v3 = embed_query("What is the SLA?")
        assert v3[0] != 999.0

        # Model change must invalidate (cache miss)
        settings = get_settings()
        monkeypatch.setattr(settings, "gemini_embedding_model", "gemini-embedding-2")
        embed_query("What is the SLA?")
        assert api_calls["n"] == 2

        # Disabled cache (use_cache=False) produces identical vector
        v_nocache = embed_query("What is the SLA?", use_cache=False)
        assert np.allclose(v3, v_nocache)


def test_compare_retrieval_modes_uses_single_query_embedding(client: TestClient) -> None:
    clear_query_embedding_cache()
    headers = register_and_login(client, "singlepass_u", "singlepass@example.com")
    set_user_role("singlepass_u", "developer")

    pdf_bytes = make_pdf_bytes(["Page 1: Network uptime 99.95%.", "Page 2: 30-day termination notice."])
    with patch(
        "backend.services.document_service.embed_texts",
        side_effect=lambda texts, **kw: (
            kw["on_batch_complete"](len(texts), deterministic_embed_texts(texts))
            if kw.get("on_batch_complete")
            else None
        )
        or deterministic_embed_texts(texts),
    ):
        up = client.post(
            "/api/documents/upload?sync=true",
            headers=headers,
            files={"files": ("sla.pdf", pdf_bytes, "application/pdf")},
        )
    doc_id = up.json()[0]["id"]

    db = TestingSessionLocal()
    try:
        user_id = client.get("/api/auth/me", headers=headers).json()["id"]
        embed_calls = {"n": 0}

        def _count_embed_query(q: str):
            embed_calls["n"] += 1
            return deterministic_embed_texts([q])[0]

        cases = [
            EvalCase(question="uptime 99.95%", expected_pages=[1]),
            EvalCase(question="30-day termination", expected_pages=[2]),
        ]
        with patch(
            "backend.services.evaluation_service.embed_query",
            side_effect=_count_embed_query,
        ):
            res = compare_retrieval_modes(db, user_id, doc_id, cases, top_k=2)

        # 2 unique questions -> exactly 2 embed_query calls across all 4 modes!
        assert embed_calls["n"] == 2
        assert set(res["modes"].keys()) == {"faiss_only", "bm25_only", "hybrid", "hybrid_rerank"}
    finally:
        db.close()
