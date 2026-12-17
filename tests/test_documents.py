"""Document upload, extraction, chunking, validation, and user isolation tests."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.database.models import DocumentChunk
from tests.conftest import (
    TestingSessionLocal,
    deterministic_embed_texts,
    make_docx_bytes,
    make_pdf_bytes,
    register_and_login,
)


def test_pdf_upload_extraction_chunking_and_page_metadata(client: TestClient) -> None:
    headers = register_and_login(client, "docuser", "docuser@example.com")
    pdf_bytes = make_pdf_bytes(
        [
            "Page one covers the annual financial budget and revenue targets for Q1.",
            "Page two covers employee remote work policy and security compliance.",
        ]
    )

    with patch(
        "backend.services.document_service.embed_texts",
        side_effect=deterministic_embed_texts,
    ):
        resp = client.post(
            "/api/documents/upload?sync=true",
            headers=headers,
            files={"files": ("annual_report.pdf", pdf_bytes, "application/pdf")},
        )

    assert resp.status_code == 201, resp.text
    doc = resp.json()[0]
    assert doc["processing_status"] == "processed"
    assert doc["page_count"] == 2
    assert doc["chunk_count"] >= 2

    # Verify page numbers preserved in DocumentChunk
    db = TestingSessionLocal()
    try:
        chunks = (
            db.query(DocumentChunk)
            .filter(DocumentChunk.document_id == doc["id"])
            .order_by(DocumentChunk.chunk_index.asc())
            .all()
        )
        assert len(chunks) == 2
        assert chunks[0].page_number == 1
        assert "financial budget" in chunks[0].chunk_text
        assert chunks[1].page_number == 2
        assert "remote work policy" in chunks[1].chunk_text
    finally:
        db.close()


def test_docx_upload_and_duplicate_detection(client: TestClient) -> None:
    headers = register_and_login(client, "docxuser", "docxuser@example.com")
    docx_bytes = make_docx_bytes(
        [
            "Master Services Agreement between Acme Corp and Beta LLC.",
            "Payment terms are Net 30 days from invoice receipt.",
        ]
    )

    with patch(
        "backend.services.document_service.embed_texts",
        side_effect=deterministic_embed_texts,
    ):
        resp = client.post(
            "/api/documents/upload?sync=true",
            headers=headers,
            files={
                "files": (
                    "agreement.docx",
                    docx_bytes,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert resp.status_code == 201, resp.text
        assert resp.json()[0]["processing_status"] == "processed"

        # Duplicate upload must be rejected with 409
        dup = client.post(
            "/api/documents/upload?sync=true",
            headers=headers,
            files={
                "files": (
                    "agreement_copy.docx",
                    docx_bytes,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert dup.status_code == 409


def test_invalid_file_type_and_spoofed_magic_bytes(client: TestClient) -> None:
    headers = register_and_login(client, "secuser", "secuser@example.com")

    # Disallowed extension
    r1 = client.post(
        "/api/documents/upload?sync=true",
        headers=headers,
        files={"files": ("script.exe", b"MZ\x90\x00", "application/octet-stream")},
    )
    assert r1.status_code == 400

    # Spoofed .pdf extension with non-PDF bytes
    r2 = client.post(
        "/api/documents/upload?sync=true",
        headers=headers,
        files={"files": ("fake.pdf", b"not a real pdf header", "application/pdf")},
    )
    assert r2.status_code == 400


def test_document_ownership_isolation_and_deletion(client: TestClient) -> None:
    user_a = register_and_login(client, "owner_a", "a@example.com")
    user_b = register_and_login(client, "intruder_b", "b@example.com")

    pdf_bytes = make_pdf_bytes(["Confidential roadmap for Project Apollo."])
    with patch(
        "backend.services.document_service.embed_texts",
        side_effect=deterministic_embed_texts,
    ):
        up = client.post(
            "/api/documents/upload?sync=true",
            headers=user_a,
            files={"files": ("roadmap.pdf", pdf_bytes, "application/pdf")},
        )
    assert up.status_code == 201
    doc_id = up.json()[0]["id"]

    # User B cannot see it in listing
    b_list = client.get("/api/documents", headers=user_b).json()
    assert b_list["total"] == 0

    # User B cannot read, check status, or delete User A's document
    assert client.get(f"/api/documents/{doc_id}", headers=user_b).status_code == 403
    assert client.get(f"/api/documents/{doc_id}/status", headers=user_b).status_code == 403
    assert client.delete(f"/api/documents/{doc_id}", headers=user_b).status_code == 403

    # User A can delete it
    assert client.delete(f"/api/documents/{doc_id}", headers=user_a).status_code == 204
    assert client.get(f"/api/documents/{doc_id}", headers=user_a).status_code == 404
