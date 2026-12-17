"""RAG chat, citation accuracy, summarization, insights, and export tests."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from tests.conftest import (
    deterministic_embed_query,
    deterministic_embed_texts,
    make_pdf_bytes,
    register_and_login,
)


def _upload_sample_pdf(client: TestClient, headers: dict[str, str]) -> int:
    pdf_bytes = make_pdf_bytes(
        [
            "Employee Handbook Section 1: Annual paid time off is 22 days per calendar year.",
            "Employee Handbook Section 2: Reimbursement for home office equipment is up to $750.",
        ]
    )
    with patch(
        "backend.services.document_service.embed_texts",
        side_effect=deterministic_embed_texts,
    ):
        resp = client.post(
            "/api/documents/upload?sync=true",
            headers=headers,
            files={"files": ("handbook.pdf", pdf_bytes, "application/pdf")},
        )
    assert resp.status_code == 201
    return resp.json()[0]["id"]


def test_rag_chat_grounded_citations_and_history(client: TestClient) -> None:
    headers = register_and_login(client, "raguser", "rag@example.com")
    doc_id = _upload_sample_pdf(client, headers)

    mock_rag_json = {
        "sufficient_evidence": True,
        "short_answer": "Employees receive 22 days of annual paid time off [S1].",
        "detailed_explanation": "Per the Employee Handbook, annual paid time off is 22 days per calendar year [S1].",
        "direct_findings": ["Annual paid time off is 22 days per calendar year [S1]."],
        "ai_interpretations": [],
        "limitations": "",
        "cited_source_ids": ["S1", "S99"],  # S99 is invalid and must be rejected by backend
    }

    with (
        patch(
            "backend.services.rag_service.embed_query",
            side_effect=deterministic_embed_query,
        ),
        patch(
            "backend.services.rag_service.generate_json",
            return_value=mock_rag_json,
        ),
    ):
        ask_resp = client.post(
            "/api/chat/ask",
            headers=headers,
            json={
                "document_id": doc_id,
                "mode": "single",
                "question": "How many days of annual paid time off do employees get?",
            },
        )

    assert ask_resp.status_code == 200, ask_resp.text
    body = ask_resp.json()
    assert body["sufficient_evidence"] is True
    assert "22 days" in body["answer"]
    assert len(body["citations"]) == 1  # S99 rejected, only verified S1 kept
    assert body["citations"][0]["source_id"] == "S1"
    assert body["citations"][0]["verified"] is True

    # Verify citations are constructed from real retrieved chunks
    top_cit = body["citations"][0]
    assert top_cit["document_id"] == doc_id
    assert top_cit["document_name"] == "handbook.pdf"
    assert top_cit["page_number"] in (1, 2)
    assert top_cit["chunk_id"] > 0
    assert len(top_cit["excerpt"]) > 10

    conv_id = body["conversation_id"]
    hist = client.get(f"/api/chat/history/{conv_id}", headers=headers)
    assert hist.status_code == 200
    assert len(hist.json()["messages"]) == 2

    # Export chat as PDF and DOCX
    pdf_exp = client.get(f"/api/chat/history/{conv_id}/export?format=pdf", headers=headers)
    assert pdf_exp.status_code == 200
    assert pdf_exp.content[:4] == b"%PDF"

    docx_exp = client.get(f"/api/chat/history/{conv_id}/export?format=docx", headers=headers)
    assert docx_exp.status_code == 200
    assert docx_exp.content[:2] == b"PK"


def test_rag_insufficient_evidence_fallback(client: TestClient) -> None:
    headers = register_and_login(client, "raguser2", "rag2@example.com")
    doc_id = _upload_sample_pdf(client, headers)

    with (
        patch(
            "backend.services.rag_service.embed_query",
            side_effect=deterministic_embed_query,
        ),
        patch(
            "backend.services.rag_service.hybrid_retrieve",
            return_value=[],
        ),
    ):
        resp = client.post(
            "/api/chat/ask",
            headers=headers,
            json={
                "document_id": doc_id,
                "question": "What is the CEO's favorite color?",
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["sufficient_evidence"] is False
    assert (
        body["answer"]
        == "I could not find sufficient evidence in the uploaded document to answer this question."
    )
    assert body["citations"] == []


def test_summarization_insights_and_exports(client: TestClient) -> None:
    headers = register_and_login(client, "sumuser", "sum@example.com")
    doc_id = _upload_sample_pdf(client, headers)

    mock_summary_json = {
        "short_summary": "Handbook covering PTO and home office reimbursement.",
        "detailed_summary": "The handbook specifies 22 days PTO and $750 home office support.",
        "section_wise_summary": [
            {"section_title": "PTO", "summary": "22 days PTO", "page_range": "Page 1"}
        ],
        "key_points": ["22 days PTO", "$750 reimbursement"],
        "important_dates_and_entities": ["Annual calendar year"],
        "important_findings": ["Clear benefit limits"],
        "action_items": ["Submit equipment receipts"],
    }
    with patch(
        "backend.services.summary_service.generate_json",
        return_value=mock_summary_json,
    ):
        s_resp = client.post(
            f"/api/documents/{doc_id}/summarize",
            headers=headers,
        )
    assert s_resp.status_code == 200, s_resp.text
    assert s_resp.json()["short_summary"] == mock_summary_json["short_summary"]

    # Export summary PDF
    exp = client.get(
        f"/api/documents/{doc_id}/export/summary?format=pdf", headers=headers
    )
    assert exp.status_code == 200
    assert exp.content[:4] == b"%PDF"

    mock_insights_json = {
        "main_topics": ["Paid Time Off", "Home Office Policy"],
        "key_findings_from_document": ["22 days PTO", "$750 equipment cap"],
        "extracted_entities": {"people": [], "organizations": [], "locations": []},
        "important_dates_and_deadlines": ["Calendar year"],
        "important_amounts_and_terms": ["$750"],
        "risks_mentioned": [],
        "obligations_mentioned": ["Receipts required for reimbursement"],
        "ai_recommendations": ["Clarify rollover policy for unused PTO."],
    }
    with patch(
        "backend.services.summary_service.generate_json",
        return_value=mock_insights_json,
    ):
        i_resp = client.get(f"/api/documents/{doc_id}/insights", headers=headers)
    assert i_resp.status_code == 200, i_resp.text
    assert i_resp.json()["important_amounts_and_terms"] == ["$750"]


def test_duplicate_request_id_deduplicated_and_consecutive_questions_allowed(
    client: TestClient,
) -> None:
    from backend.api.chat import clear_chat_request_cache

    clear_chat_request_cache()
    headers = register_and_login(client, "dedupuser", "dedup@example.com")
    doc_id = _upload_sample_pdf(client, headers)

    mock_llm_json = {
        "sufficient_evidence": True,
        "short_answer": "Full-time employees receive 22 days of paid time off per year [S1].",
        "detailed_explanation": "The handbook states 22 days of PTO per year [S1].",
        "direct_findings": ["Full-time employees receive 22 days of PTO per year [S1]."],
        "ai_interpretations": [],
        "limitations": "",
        "cited_source_ids": ["S1"],
    }
    with (
        patch("backend.services.rag_service.embed_query", side_effect=deterministic_embed_query),
        patch("backend.services.rag_service.generate_json", return_value=mock_llm_json) as mock_gen,
    ):
        r1 = client.post(
            "/api/chat/ask",
            headers=headers,
            json={
                "document_id": doc_id,
                "question": "How many days of PTO do employees get?",
                "request_id": "req-abc-123",
            },
        )
        assert r1.status_code == 200, r1.text
        conv_id = r1.json()["conversation_id"]

        # Duplicate submission with the same request_id must NOT call LLM or insert duplicate DB rows
        r1_dup = client.post(
            "/api/chat/ask",
            headers=headers,
            json={
                "document_id": doc_id,
                "question": "How many days of PTO do employees get?",
                "conversation_id": conv_id,
                "request_id": "req-abc-123",
            },
        )
        assert r1_dup.status_code == 200, r1_dup.text
        assert r1_dup.json() == r1.json()
        assert mock_gen.call_count == 1

        # Legitimate consecutive submission with a new request_id must execute normally
        r2 = client.post(
            "/api/chat/ask",
            headers=headers,
            json={
                "document_id": doc_id,
                "question": "How many days of PTO do employees get?",
                "conversation_id": conv_id,
                "request_id": "req-abc-456",
            },
        )
        assert r2.status_code == 200, r2.text
        assert mock_gen.call_count == 2

    hist = client.get(f"/api/chat/history/{conv_id}", headers=headers)
    assert hist.status_code == 200
    # 2 turns * (user + assistant) = 4 messages (no duplicate from r1_dup)
    assert len(hist.json()["messages"]) == 4
