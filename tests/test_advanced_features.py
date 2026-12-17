"""Tests for hybrid search, table extraction, multi-doc chat, page viewer, and RAG evaluation."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from tests.conftest import (
    deterministic_embed_query,
    deterministic_embed_texts,
    make_docx_bytes,
    make_pdf_bytes,
    register_and_login,
    set_user_role,
)


def test_docx_table_extraction_and_page_viewer(client: TestClient) -> None:
    headers = register_and_login(client, "advuser1", "adv1@example.com")
    pdf_bytes = make_pdf_bytes(
        [
            "SECTION 1: TERMINATION POLICY\nNotice period is 30-day written notice prior to termination.",
            "SECTION 2: COMPENSATION\nBase salary is paid monthly on the last business day.",
        ]
    )

    with patch(
        "backend.services.document_service.embed_texts",
        side_effect=deterministic_embed_texts,
    ):
        up = client.post(
            "/api/documents/upload?sync=true&category=Legal",
            headers=headers,
            files={"files": ("contract.pdf", pdf_bytes, "application/pdf")},
        )
    assert up.status_code == 201
    doc = up.json()[0]
    assert doc["category"] == "Legal"

    # Page viewer with highlight
    page_resp = client.get(
        f"/api/documents/{doc['id']}/page/1?highlight=30-day+written+notice",
        headers=headers,
    )
    assert page_resp.status_code == 200
    pdata = page_resp.json()
    assert pdata["page_number"] == 1
    assert "30-day written notice" in pdata["page_text"]
    assert pdata["image_base64"] is not None
    assert pdata["highlight_matched"] is True


def test_hybrid_search_with_filters_and_multi_doc_chat(client: TestClient) -> None:
    headers = register_and_login(client, "advuser2", "adv2@example.com")
    pdf_bytes = make_pdf_bytes(["Vendor SLA requires 99.95% uptime and 30-day termination notice."])
    docx_bytes = make_docx_bytes(["HR Onboarding Guide: New hires complete security training in week 1."])

    with patch(
        "backend.services.document_service.embed_texts",
        side_effect=deterministic_embed_texts,
    ):
        r1 = client.post(
            "/api/documents/upload?sync=true&category=Contracts",
            headers=headers,
            files={"files": ("vendor_sla.pdf", pdf_bytes, "application/pdf")},
        )
        r2 = client.post(
            "/api/documents/upload?sync=true&category=HR",
            headers=headers,
            files={
                "files": (
                    "onboarding.docx",
                    docx_bytes,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
    doc1_id = r1.json()[0]["id"]
    doc2_id = r2.json()[0]["id"]

    # Hybrid filtered search
    with patch(
        "backend.services.rag_service.embed_query",
        side_effect=deterministic_embed_query,
    ):
        s_resp = client.get(
            "/api/documents/search?q=30-day+termination+notice&file_type=pdf&category=Contracts",
            headers=headers,
        )
    assert s_resp.status_code == 200
    hits = s_resp.json()["results"]
    assert len(hits) >= 1
    assert hits[0]["document_name"] == "vendor_sla.pdf"

    # Multi-doc chat
    with (
        patch(
            "backend.services.rag_service.embed_query",
            side_effect=deterministic_embed_query,
        ),
        patch(
            "backend.services.rag_service.generate_json",
            return_value={
                "sufficient_evidence": True,
                "short_answer": "Vendor SLA requires 99.95% uptime [S1].",
                "detailed_explanation": "Both SLA [S1] and HR onboarding [S2] are referenced.",
                "direct_findings": ["99.95% uptime [S1]"],
                "ai_interpretations": [],
                "limitations": "",
                "cited_source_ids": ["S1"],
            },
        ),
    ):
        chat_resp = client.post(
            "/api/chat/ask",
            headers=headers,
            json={
                "mode": "multi",
                "document_ids": [doc1_id, doc2_id],
                "question": "What are the SLA uptime and onboarding rules?",
            },
        )
    assert chat_resp.status_code == 200
    cdata = chat_resp.json()
    assert cdata["mode"] == "multi"
    assert set(cdata["document_ids"]) == {doc1_id, doc2_id}
    assert len(cdata["citations"]) == 1

    # Clear conversation
    del_resp = client.delete(
        f"/api/chat/history/{cdata['conversation_id']}", headers=headers
    )
    assert del_resp.status_code == 204


def test_rag_evaluation_endpoint(client: TestClient) -> None:
    headers = register_and_login(client, "evaluser", "eval@example.com")
    set_user_role("evaluser", "developer")
    pdf_bytes = make_pdf_bytes(
        [
            "Page 1: Project Alpha budget is $250,000.",
            "Page 2: Project Beta deadline is December 15, 2026.",
        ]
    )
    with patch(
        "backend.services.document_service.embed_texts",
        side_effect=deterministic_embed_texts,
    ):
        up = client.post(
            "/api/documents/upload?sync=true",
            headers=headers,
            files={"files": ("projects.pdf", pdf_bytes, "application/pdf")},
        )
    doc_id = up.json()[0]["id"]

    with patch(
        "backend.services.evaluation_service.embed_query",
        side_effect=deterministic_embed_query,
    ):
        ev_resp = client.post(
            "/api/evaluation/run",
            headers=headers,
            json={
                "document_id": doc_id,
                "retrieval_only": True,
                "top_k": 2,
                "cases": [
                    {
                        "question": "What is the Project Alpha budget?",
                        "expected_pages": [1],
                        "expected_keywords": ["250,000"],
                        "expected_answerable": True,
                    },
                    {
                        "question": "When is the Project Beta deadline?",
                        "expected_pages": [2],
                        "expected_keywords": ["December 15"],
                        "expected_answerable": True,
                    },
                ],
            },
        )
    assert ev_resp.status_code == 200, ev_resp.text
    metrics = ev_resp.json()["metrics"]
    assert metrics["recall_at_k"] == 1.0
    assert metrics["mean_reciprocal_rank"] == 1.0
    assert metrics["page_precision_at_k"] > 0.0
    assert ev_resp.json()["run_id"] is not None


def test_eval_dataset_crud_import_export_and_history(client: TestClient) -> None:
    headers = register_and_login(client, "evalcrud", "evalcrud@example.com")
    other = register_and_login(client, "evalother", "evalother@example.com")
    set_user_role("evalcrud", "researcher")
    set_user_role("evalother", "researcher")

    pdf_bytes = make_pdf_bytes(
        [
            "Title Page: Cybersecurity Handbook",
            "Chapter 1: Network scanning with Nmap discovers open ports.",
            "Chapter 2: Metasploit framework tests known vulnerabilities.",
        ]
    )
    with patch(
        "backend.services.document_service.embed_texts",
        side_effect=deterministic_embed_texts,
    ):
        up = client.post(
            "/api/documents/upload?sync=true",
            headers=headers,
            files={"files": ("cyber.pdf", pdf_bytes, "application/pdf")},
        )
    doc_id = up.json()[0]["id"]

    # Create case
    c_resp = client.post(
        "/api/evaluation/cases",
        headers=headers,
        json={
            "document_id": doc_id,
            "question": "Which tool discovers open ports?",
            "expected_answer": "Nmap",
            "expected_pages": [2],
            "expected_keywords": ["Nmap"],
            "category": "factual",
            "difficulty": "easy",
            "expected_answerable": True,
        },
    )
    assert c_resp.status_code == 201, c_resp.text
    case_id = c_resp.json()["id"]

    # Other user cannot update or delete
    assert client.put(f"/api/evaluation/cases/{case_id}", headers=other, json={"question": "hack"}).status_code == 403
    assert client.delete(f"/api/evaluation/cases/{case_id}", headers=other).status_code == 403

    # Update case
    u_resp = client.put(
        f"/api/evaluation/cases/{case_id}",
        headers=headers,
        json={"difficulty": "medium"},
    )
    assert u_resp.status_code == 200
    assert u_resp.json()["difficulty"] == "medium"

    # CSV Import
    csv_body = (
        "question,expected_answer,expected_pages,expected_keywords,category,difficulty,expected_answerable\n"
        '"What tests known vulnerabilities?",Metasploit,"3","Metasploit",conceptual,medium,true\n'
    )
    imp = client.post(
        "/api/evaluation/cases/import",
        headers=headers,
        json={"document_id": doc_id, "format": "csv", "content": csv_body},
    )
    assert imp.status_code == 201
    assert len(imp.json()) == 1

    # Export dataset CSV
    exp_csv = client.get(f"/api/evaluation/cases/export?document_id={doc_id}&format=csv", headers=headers)
    assert exp_csv.status_code == 200
    assert "Nmap" in exp_csv.text

    # Run evaluation directly from saved dataset (no inline cases)
    with patch(
        "backend.services.evaluation_service.embed_query",
        side_effect=deterministic_embed_query,
    ):
        run_resp = client.post(
            "/api/evaluation/run",
            headers=headers,
            json={"document_id": doc_id, "retrieval_only": True, "top_k": 3},
        )
    assert run_resp.status_code == 200, run_resp.text
    run_id = run_resp.json()["run_id"]
    assert run_resp.json()["metrics"]["evaluated_cases"] == 2
    assert run_resp.json()["metrics"]["recall_at_k"] == 1.0

    # History & PDF export
    hist = client.get(f"/api/evaluation/history?document_id={doc_id}", headers=headers)
    assert hist.status_code == 200
    assert len(hist.json()) == 1

    pdf_rep = client.get(f"/api/evaluation/history/{run_id}/export?format=pdf", headers=headers)
    assert pdf_rep.status_code == 200
    assert pdf_rep.content[:4] == b"%PDF"

    # Delete case
    assert client.delete(f"/api/evaluation/cases/{case_id}", headers=headers).status_code == 204


def test_chunking_deduplication_and_4way_retrieval_comparison(client: TestClient) -> None:
    from backend.services.chunking_service import chunk_document
    from backend.services.extraction_service import ExtractedDocument, ExtractedPage
    from backend.services.hybrid_search_service import deduplicate_chunks, tokenize

    # Technical compound tokens preserved alongside sub-tokens
    toks = tokenize("SLA requires 99.95% uptime and 30-day notice per CVE-2024-1234.")
    assert "99.95" in toks
    assert "30-day" in toks
    assert "cve-2024-1234" in toks

    # Paragraph-aware chunking preserves document_id, page_number, and section_heading
    extracted = ExtractedDocument(
        page_count=1,
        pages=[
            ExtractedPage(
                page_number=1,
                section_heading="1. Service Levels",
                text=("First paragraph on uptime.\n\n" * 3) + "Second paragraph on 30-day notice.",
            )
        ],
    )
    chunks = chunk_document(extracted, chunk_size=120, chunk_overlap=20, document_id=42)
    assert len(chunks) >= 1
    assert all(c.document_id == 42 and c.page_number == 1 for c in chunks)
    assert all(c.section_heading == "1. Service Levels" for c in chunks)

    # Deduplication drops near-identical overlapping chunks on same doc & page
    dup_list = [
        {"chunk_id": 1, "document_id": 42, "page_number": 1, "text": "Vendor SLA requires 99.95 percent uptime and 30 day notice."},
        {"chunk_id": 2, "document_id": 42, "page_number": 1, "text": "Vendor SLA requires 99.95 percent uptime and 30 day notice."},
        {"chunk_id": 3, "document_id": 42, "page_number": 2, "text": "Billing is monthly Net 30."},
    ]
    deduped = deduplicate_chunks(dup_list)
    assert [c["chunk_id"] for c in deduped] == [1, 3]

    # 4-way retrieval ablation comparison endpoint
    headers = register_and_login(client, "ablation_u", "ablation@example.com")
    set_user_role("ablation_u", "developer")

    pdf_bytes = make_pdf_bytes(
        [
            "Page 1: Introduction to network security.",
            "Page 2: The 30-day termination notice and CVE-2024-1234 patch policy.",
            "Page 3: Annual audit schedule and compliance checklist.",
        ]
    )
    with patch(
        "backend.services.document_service.embed_texts",
        side_effect=deterministic_embed_texts,
    ):
        up = client.post(
            "/api/documents/upload?sync=true",
            headers=headers,
            files={"files": ("ablation.pdf", pdf_bytes, "application/pdf")},
        )
    doc_id = up.json()[0]["id"]

    with patch(
        "backend.services.evaluation_service.embed_query",
        side_effect=deterministic_embed_query,
    ):
        comp = client.post(
            "/api/evaluation/compare-modes",
            headers=headers,
            json={
                "document_id": doc_id,
                "top_k": 2,
                "cases": [
                    {
                        "question": "30-day termination notice CVE-2024-1234",
                        "expected_pages": [2],
                        "expected_keywords": ["30-day"],
                    }
                ],
            },
        )
    assert comp.status_code == 200, comp.text
    modes = comp.json()["modes"]
    assert set(modes.keys()) == {"faiss_only", "bm25_only", "hybrid", "hybrid_rerank"}
    assert modes["bm25_only"]["recall_at_k"] == 1.0
    assert modes["hybrid"]["recall_at_k"] == 1.0
    assert modes["hybrid_rerank"]["recall_at_k"] == 1.0


def test_llm_503_retry_success_exhaustion_and_non_transient() -> None:
    from types import SimpleNamespace
    import pytest
    from backend.services.llm_service import LLMServiceError, generate_json

    # 1. Succeeds after two transient 503 UNAVAILABLE errors
    calls = {"n": 0}

    def _flaky_generate(**_kwargs):
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("503 UNAVAILABLE. Retry-After: 0.5")
        return SimpleNamespace(text='{"ok": true}')

    mock_client = SimpleNamespace(models=SimpleNamespace(generate_content=_flaky_generate))
    with (
        patch("backend.services.llm_service._get_client", return_value=mock_client),
        patch("backend.services.llm_service.time.sleep") as sleep_mock,
    ):
        res = generate_json("test prompt")
    assert res == {"ok": True}
    assert calls["n"] == 3
    assert sleep_mock.call_count == 2

    # 2. Exhausts max retries and raises clear LLMServiceError
    def _always_503(**_kwargs):
        raise RuntimeError("503 UNAVAILABLE. Model overloaded.")

    mock_fail = SimpleNamespace(models=SimpleNamespace(generate_content=_always_503))
    with (
        patch("backend.services.llm_service._get_client", return_value=mock_fail),
        patch("backend.services.llm_service.time.sleep") as sleep_mock2,
        pytest.raises(LLMServiceError, match="503 UNAVAILABLE"),
    ):
        generate_json("test prompt")
    assert sleep_mock2.call_count == 3  # default llm_max_retries=3

    # 3. Non-transient 400 INVALID_ARGUMENT fails immediately without retrying
    def _bad_req(**_kwargs):
        raise RuntimeError("400 INVALID_ARGUMENT")

    mock_400 = SimpleNamespace(models=SimpleNamespace(generate_content=_bad_req))
    with (
        patch("backend.services.llm_service._get_client", return_value=mock_400),
        patch("backend.services.llm_service.time.sleep") as sleep_mock3,
        pytest.raises(LLMServiceError),
    ):
        generate_json("test prompt")
    assert sleep_mock3.call_count == 0


def test_reranker_reorders_relevant_above_irrelevant_and_filters_tail() -> None:
    from backend.services.hybrid_search_service import rerank_candidates

    candidates = [
        {
            "chunk_id": 10,
            "document_id": 1,
            "page_number": 1,
            "section_heading": "Overview",
            "text": "General introduction to enterprise software.",
            "rrf_score": 0.016,
            "semantic_score": 0.35,
        },
        {
            "chunk_id": 11,
            "document_id": 1,
            "page_number": 3,
            "section_heading": "30-day Termination Policy",
            "text": "Contract requires 30-day written termination notice before renewal.",
            "rrf_score": 0.015,
            "semantic_score": 0.72,
        },
    ]
    ranked = rerank_candidates("30-day written termination notice", candidates, top_k=2)
    assert len(ranked) == 1
    assert ranked[0]["chunk_id"] == 11
    assert ranked[0]["rerank_score"] > 0.65
