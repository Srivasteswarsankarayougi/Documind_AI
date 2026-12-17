"""HTTP REST client communicating with the DocuMind FastAPI backend."""

import hashlib
import os
from typing import Any, Optional

import requests
from requests.adapters import HTTPAdapter
import streamlit as st


@st.cache_resource
def _get_http_session() -> requests.Session:
    """Shared HTTP keep-alive connection pool for FastAPI calls."""
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=16, pool_maxsize=32)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


class APIError(Exception):
    """Raised when the FastAPI backend returns an error or is unreachable."""

    def __init__(self, message: str, status_code: int = 500):
        super().__init__(message)
        self.status_code = status_code


class DocuMindClient:
    """Thin HTTP client for DocuMind FastAPI endpoints."""

    def __init__(self, base_url: Optional[str] = None, token: Optional[str] = None):
        self.base_url = (
            base_url or os.getenv("BACKEND_URL", "http://localhost:8000")
        ).rstrip("/")
        self.token = token

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _request(
        self,
        method: str,
        path: str,
        timeout: int = 60,
        **kwargs: Any,
    ) -> Any:
        url = f"{self.base_url}{path}"
        headers = {**self._headers(), **kwargs.pop("headers", {})}
        try:
            resp = _get_http_session().request(
                method, url, headers=headers, timeout=timeout, **kwargs
            )
        except requests.RequestException as exc:
            raise APIError(f"Could not connect to DocuMind backend: {exc}", 503) from exc

        if resp.status_code >= 400:
            detail = f"Request failed ({resp.status_code})"
            try:
                body = resp.json()
                if isinstance(body, dict) and "detail" in body:
                    detail = str(body["detail"])
            except Exception:
                pass
            raise APIError(detail, resp.status_code)

        if resp.status_code == 204:
            return None
        return resp

    # Health & Dashboard
    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health", timeout=10).json()

    def get_dashboard_summary(self) -> dict[str, Any]:
        return self._request("GET", "/api/dashboard/summary", timeout=15).json()

    # Auth
    def register(self, username: str, email: str, password: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/auth/register",
            json={"username": username, "email": email, "password": password},
        ).json()

    def login(self, username_or_email: str, password: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/auth/login",
            json={"username_or_email": username_or_email, "password": password},
        ).json()

    def get_me(self) -> dict[str, Any]:
        return self._request("GET", "/api/auth/me").json()

    def list_users(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/auth/users").json()

    def update_user_role(self, user_id: int, role: str) -> dict[str, Any]:
        return self._request(
            "PATCH", f"/api/auth/users/{user_id}/role", json={"role": role}
        ).json()

    # Documents
    def upload_documents(
        self,
        files: list[tuple[str, bytes, str]],
        sync: bool = False,
        category: str = "General",
    ) -> list[dict[str, Any]]:
        multipart = [("files", (name, data, mime)) for name, data, mime in files]
        return self._request(
            "POST",
            f"/api/documents/upload?sync={'true' if sync else 'false'}&category={category}",
            files=multipart,
            timeout=120,
        ).json()

    def list_documents(self, page: int = 1, page_size: int = 50) -> dict[str, Any]:
        return self._request(
            "GET", f"/api/documents?page={page}&page_size={page_size}"
        ).json()

    def get_document_status(self, document_id: int) -> dict[str, Any]:
        return self._request("GET", f"/api/documents/{document_id}/status").json()

    def reprocess_document(self, document_id: int) -> dict[str, Any]:
        return self._request(
            "POST", f"/api/documents/{document_id}/process", timeout=120
        ).json()

    def delete_document(self, document_id: int) -> None:
        self._request("DELETE", f"/api/documents/{document_id}")

    def search_documents(
        self,
        query: str,
        top_k: int = 8,
        file_type: Optional[str] = None,
        category: Optional[str] = None,
        use_hybrid: bool = True,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "q": query,
            "top_k": top_k,
            "use_hybrid": str(use_hybrid).lower(),
        }
        if file_type and file_type.lower() != "all":
            params["file_type"] = file_type.lower()
        if category and category.lower() != "all":
            params["category"] = category
        return self._request("GET", "/api/documents/search", params=params).json()

    def get_page_view(
        self, document_id: int, page_number: int, highlight: Optional[str] = None
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if highlight:
            params["highlight"] = highlight[:280]
        return self._request(
            "GET", f"/api/documents/{document_id}/page/{page_number}", params=params
        ).json()

    # Summaries & Insights
    def summarize_document(
        self, document_id: int, force_refresh: bool = False
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/documents/{document_id}/summarize",
            json={"level": "all", "force_refresh": force_refresh},
            timeout=120,
        ).json()

    def get_insights(
        self, document_id: int, force_refresh: bool = False
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/api/documents/{document_id}/insights",
            params={"force_refresh": str(force_refresh).lower()},
            timeout=120,
        ).json()

    def export_summary(self, document_id: int, fmt: str = "pdf") -> bytes:
        return self._request(
            "GET", f"/api/documents/{document_id}/export/summary?format={fmt}"
        ).content

    def export_insights(self, document_id: int, fmt: str = "pdf") -> bytes:
        return self._request(
            "GET", f"/api/documents/{document_id}/insights/export?format={fmt}"
        ).content

    # Chat & RAG
    def ask_question(
        self,
        question: str,
        document_id: Optional[int] = None,
        document_ids: Optional[list[int]] = None,
        mode: str = "single",
        conversation_id: Optional[int] = None,
        request_id: Optional[str] = None,
        top_k: int = 5,
        use_hybrid: bool = True,
        use_rerank: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "mode": mode,
            "question": question,
            "top_k": top_k,
            "use_hybrid": use_hybrid,
            "use_rerank": use_rerank,
        }
        if document_id is not None:
            payload["document_id"] = document_id
        if document_ids is not None:
            payload["document_ids"] = document_ids
        if conversation_id is not None:
            payload["conversation_id"] = conversation_id
        if request_id:
            payload["request_id"] = request_id
        return self._request("POST", "/api/chat/ask", json=payload, timeout=90).json()

    def delete_conversation(self, conversation_id: int) -> None:
        self._request("DELETE", f"/api/chat/history/{conversation_id}")

    def list_conversations(self, document_id: Optional[int] = None) -> list[dict[str, Any]]:
        params = {"document_id": document_id} if document_id is not None else {}
        return self._request("GET", "/api/chat/conversations", params=params).json()

    def get_conversation_history(self, conversation_id: int) -> dict[str, Any]:
        return self._request("GET", f"/api/chat/history/{conversation_id}").json()

    def export_chat(self, conversation_id: int, fmt: str = "pdf") -> bytes:
        return self._request(
            "GET", f"/api/chat/history/{conversation_id}/export?format={fmt}"
        ).content

    # Comparison
    def compare_documents(
        self,
        document_ids: list[int],
        comparison_title: Optional[str] = None,
        question: Optional[str] = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/comparison",
            json={
                "document_ids": document_ids,
                "comparison_title": comparison_title,
                "question": question,
            },
            timeout=120,
        ).json()

    def list_comparisons(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/comparison").json()

    def export_comparison(self, comparison_id: int, fmt: str = "pdf") -> bytes:
        return self._request(
            "GET", f"/api/comparison/{comparison_id}/export?format={fmt}"
        ).content

    # Evaluation
    def list_eval_cases(self, document_id: Optional[int] = None) -> list[dict[str, Any]]:
        params = {"document_id": document_id} if document_id is not None else {}
        return self._request("GET", "/api/evaluation/cases", params=params).json()

    def create_eval_case(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/evaluation/cases", json=payload).json()

    def update_eval_case(self, case_id: int, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("PUT", f"/api/evaluation/cases/{case_id}", json=payload).json()

    def delete_eval_case(self, case_id: int) -> None:
        self._request("DELETE", f"/api/evaluation/cases/{case_id}")

    def import_eval_cases(
        self, document_id: int, fmt: str, content: str
    ) -> list[dict[str, Any]]:
        return self._request(
            "POST",
            "/api/evaluation/cases/import",
            json={"document_id": document_id, "format": fmt, "content": content},
        ).json()

    def export_eval_cases(
        self, document_id: Optional[int] = None, fmt: str = "json"
    ) -> bytes:
        params: dict[str, Any] = {"format": fmt}
        if document_id is not None:
            params["document_id"] = document_id
        return self._request("GET", "/api/evaluation/cases/export", params=params).content

    def preview_eval_chunks(
        self, document_id: int, page_number: Optional[int] = None
    ) -> list[dict[str, Any]]:
        params = {"page_number": page_number} if page_number is not None else {}
        return self._request(
            "GET", f"/api/evaluation/chunks/{document_id}", params=params
        ).json()

    def list_eval_history(self, document_id: Optional[int] = None) -> list[dict[str, Any]]:
        params = {"document_id": document_id} if document_id is not None else {}
        return self._request("GET", "/api/evaluation/history", params=params).json()

    def export_eval_run(self, run_id: int, fmt: str = "pdf") -> bytes:
        return self._request(
            "GET", f"/api/evaluation/history/{run_id}/export", params={"format": fmt}
        ).content

    def run_evaluation(
        self,
        document_id: int,
        cases: Optional[list[dict[str, Any]]] = None,
        case_ids: Optional[list[int]] = None,
        top_k: int = 5,
        use_hybrid: bool = True,
        use_rerank: bool = True,
        retrieval_only: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "document_id": document_id,
            "top_k": top_k,
            "use_hybrid": use_hybrid,
            "use_rerank": use_rerank,
            "retrieval_only": retrieval_only,
        }
        if cases is not None:
            payload["cases"] = cases
        if case_ids is not None:
            payload["case_ids"] = case_ids
        return self._request(
            "POST",
            "/api/evaluation/run",
            json=payload,
            timeout=120,
        ).json()


def _user_cache_key(client: DocuMindClient) -> str:
    """Return a user-specific cache key derived from the JWT token so users never share cache."""
    tok = client.token or ""
    return hashlib.sha256(tok.encode("utf-8")).hexdigest()[:16]


@st.cache_data(ttl=20, show_spinner=False)
def cached_dashboard_summary(user_sig: str, base_url: str, token: str) -> dict[str, Any]:
    return DocuMindClient(base_url=base_url, token=token).get_dashboard_summary()


@st.cache_data(ttl=20, show_spinner=False)
def cached_list_documents(
    user_sig: str, base_url: str, token: str, page: int = 1, page_size: int = 100
) -> dict[str, Any]:
    return DocuMindClient(base_url=base_url, token=token).list_documents(
        page=page, page_size=page_size
    )


@st.cache_data(ttl=20, show_spinner=False)
def cached_list_conversations(
    user_sig: str, base_url: str, token: str, document_id: Optional[int] = None
) -> list[dict[str, Any]]:
    return DocuMindClient(base_url=base_url, token=token).list_conversations(
        document_id=document_id
    )


@st.cache_data(ttl=20, show_spinner=False)
def cached_list_comparisons(user_sig: str, base_url: str, token: str) -> list[dict[str, Any]]:
    return DocuMindClient(base_url=base_url, token=token).list_comparisons()


@st.cache_data(ttl=30, show_spinner=False)
def cached_health(base_url: str) -> dict[str, Any]:
    return DocuMindClient(base_url=base_url).health()


def invalidate_user_cache() -> None:
    """Clear cached read data after mutations or sign out."""
    st.cache_data.clear()
