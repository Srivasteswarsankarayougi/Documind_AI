"""Role-Based Access Control (RBAC) tests for RAG Evaluation and Role Management."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from tests.conftest import (
    deterministic_embed_query,
    deterministic_embed_texts,
    make_pdf_bytes,
    register_and_login,
    set_user_role,
)


def _upload_doc_for_user(client: TestClient, headers: dict[str, str], name: str) -> int:
    pdf_bytes = make_pdf_bytes(["Page 1: Role-based access control test content."])
    with patch(
        "backend.services.document_service.embed_texts",
        side_effect=deterministic_embed_texts,
    ):
        resp = client.post(
            "/api/documents/upload?sync=true",
            headers=headers,
            files={"files": (name, pdf_bytes, "application/pdf")},
        )
    assert resp.status_code == 201
    return resp.json()[0]["id"]


def test_default_registration_is_normal_user_and_blocked_from_evaluation(client: TestClient) -> None:
    user_headers = register_and_login(client, "normaluser", "normal@example.com")
    me = client.get("/api/auth/me", headers=user_headers)
    assert me.status_code == 200
    assert me.json()["role"] == "user"

    doc_id = _upload_doc_for_user(client, user_headers, "normal_doc.pdf")

    # Every RAG Evaluation endpoint must return 403 Forbidden for normal user
    assert client.get("/api/evaluation/cases", headers=user_headers).status_code == 403
    assert (
        client.post(
            "/api/evaluation/cases",
            headers=user_headers,
            json={"document_id": doc_id, "question": "What is on page 1?", "expected_pages": [1]},
        ).status_code
        == 403
    )
    assert client.put("/api/evaluation/cases/1", headers=user_headers, json={"question": "Edit"}).status_code == 403
    assert client.delete("/api/evaluation/cases/1", headers=user_headers).status_code == 403
    assert (
        client.post(
            "/api/evaluation/cases/import",
            headers=user_headers,
            json={"document_id": doc_id, "format": "json", "content": "[]"},
        ).status_code
        == 403
    )
    assert client.get("/api/evaluation/cases/export", headers=user_headers).status_code == 403
    assert client.get(f"/api/evaluation/chunks/{doc_id}", headers=user_headers).status_code == 403
    assert (
        client.post(
            "/api/evaluation/run",
            headers=user_headers,
            json={
                "document_id": doc_id,
                "retrieval_only": True,
                "cases": [{"question": "What is on page 1?", "expected_pages": [1]}],
            },
        ).status_code
        == 403
    )
    assert client.get("/api/evaluation/history", headers=user_headers).status_code == 403
    assert client.get("/api/evaluation/history/1/export", headers=user_headers).status_code == 403


def test_privileged_roles_can_access_rag_evaluation(client: TestClient) -> None:
    for role in ("developer", "administrator", "researcher"):
        uname = f"role_{role}"
        headers = register_and_login(client, uname, f"{uname}@example.com")
        set_user_role(uname, role)
        assert client.get("/api/auth/me", headers=headers).json()["role"] == role

        doc_id = _upload_doc_for_user(client, headers, f"{role}_doc.pdf")

        assert client.get("/api/evaluation/cases", headers=headers).status_code == 200
        with patch(
            "backend.services.evaluation_service.embed_query",
            side_effect=deterministic_embed_query,
        ):
            run_resp = client.post(
                "/api/evaluation/run",
                headers=headers,
                json={
                    "document_id": doc_id,
                    "retrieval_only": True,
                    "cases": [{"question": "access control", "expected_pages": [1]}],
                },
            )
        assert run_resp.status_code == 200
        run_id = run_resp.json()["run_id"]
        assert client.get("/api/evaluation/history", headers=headers).status_code == 200
        assert (
            client.get(f"/api/evaluation/history/{run_id}/export?format=json", headers=headers).status_code
            == 200
        )


def test_only_administrator_can_assign_roles(client: TestClient) -> None:
    admin_headers = register_and_login(client, "admin_u", "admin_u@example.com")
    set_user_role("admin_u", "administrator")

    dev_headers = register_and_login(client, "dev_u", "dev_u@example.com")
    set_user_role("dev_u", "developer")

    norm_headers = register_and_login(client, "norm_u", "norm_u@example.com")
    norm_id = client.get("/api/auth/me", headers=norm_headers).json()["id"]

    # Normal user & developer cannot list users or assign roles
    assert client.get("/api/auth/users", headers=norm_headers).status_code == 403
    assert client.get("/api/auth/users", headers=dev_headers).status_code == 403
    assert (
        client.patch(
            f"/api/auth/users/{norm_id}/role",
            headers=norm_headers,
            json={"role": "administrator"},
        ).status_code
        == 403
    )
    assert (
        client.patch(
            f"/api/auth/users/{norm_id}/role",
            headers=dev_headers,
            json={"role": "researcher"},
        ).status_code
        == 403
    )

    # Administrator can list users and promote norm_u to researcher
    assert client.get("/api/auth/users", headers=admin_headers).status_code == 200
    promote = client.patch(
        f"/api/auth/users/{norm_id}/role",
        headers=admin_headers,
        json={"role": "researcher"},
    )
    assert promote.status_code == 200
    assert promote.json()["role"] == "researcher"

    # Now norm_u can access RAG Evaluation
    assert client.get("/api/evaluation/cases", headers=norm_headers).status_code == 200
