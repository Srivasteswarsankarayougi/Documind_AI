# DocuMind Testing Guide

## Running the Test Suite

Execute all automated tests from the repository root:

```powershell
.\.venv\Scripts\pytest.exe -v
```

All unit and integration tests use an isolated temporary SQLite database and mock external Gemini LLM/embedding API calls (`tests/conftest.py`) so the suite runs deterministically without consuming API quota or touching local `documind.db` / `storage/`.

## Test Modules

| Test File | Coverage |
| :--- | :--- |
| `tests/test_auth.py` | Registration, login, `/api/auth/me`, duplicate users, invalid/expired JWTs |
| `tests/test_rbac.py` | Default `user` role, `403 Forbidden` on `/api/evaluation/*`, privileged roles, admin role assignment |
| `tests/test_documents.py` | PDF/DOCX upload, chunking, page metadata, duplicate detection, invalid file/magic-byte rejection, ownership isolation & deletion |
| `tests/test_embedding_reliability.py` | Per-batch checkpoint resume, corrupted checkpoint recovery, 429/503 retries, query embedding cache hit/miss/eviction/invalidation |
| `tests/test_rag.py` | Grounded RAG chat, citation history, insufficient-evidence fallback, summarization/insights/exports, `request_id` deduplication |
| `tests/test_citation_grounding.py` | Claim-level citation verification, Page 78 excerpt centering, printed vs. physical PDF pages, Page 97 code expressions, limitations validation, orphan evidence filtering, `st.html` scroll handler, PDF page viewer |
| `tests/test_comparison.py` | Identical/added/removed/modified/unrelated docs, renumbered rules, false same-number rejection, Fourth Schedule table row isolation, OCR normalization, reversed direction, DOCX/PDF exports |
| `tests/test_advanced_features.py` | DOCX table extraction, hybrid search filters, multi-doc chat, evaluation dataset CRUD/import/export, 4-way retrieval comparison, LLM 503 retries, reranker ordering |
