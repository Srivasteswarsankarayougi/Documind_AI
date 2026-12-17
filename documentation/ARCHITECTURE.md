# DocuMind Architecture

## System Boundaries

DocuMind enforces strict separation between presentation, API orchestration, AI/retrieval services, and persistence:

1. **Frontend (`frontend/`)**:
   - Streamlit (`frontend/app.py`, `frontend/pages/*`) renders UI state and calls FastAPI exclusively over HTTP REST via `DocuMindClient` (`frontend/services/api_client.py`).
   - Streamlit never accesses Gemini API keys, local FAISS index files, or the database directly.

2. **Backend API (`backend/api/`)**:
   - FastAPI routers (`auth.py`, `dashboard.py`, `documents.py`, `chat.py`, `comparison.py`, `insights.py`, `evaluation.py`) validate inputs with Pydantic (`backend/database/schemas.py`), enforce JWT + RBAC (`backend/api/deps.py`), and delegate to `backend/services/`.

3. **Core Services (`backend/services/`)**:
   - **Ingestion (`extraction_service.py`, `chunking_service.py`, `embedding_service.py`, `vector_service.py`, `document_service.py`)**: Validates file extensions/magic bytes, extracts PDF/DOCX text & tables (with optional Tesseract OCR fallback), chunks text with `page_number` preservation, generates batched Gemini embeddings with resumable checkpoints and rate-limit/retry handling, and persists per-document FAISS `IndexFlatIP` indexes (`storage/vector_indexes/doc_{id}.faiss` + `.meta.json`).
   - **RAG & Grounding (`hybrid_search_service.py`, `rag_service.py`, `llm_service.py`)**: Combines FAISS semantic search and `BM25Okapi` via Reciprocal Rank Fusion (RRF), applies lexical-fusion reranking, includes requested physical/printed pages when asked, validates `[Si]` citations at claim level (including verbatim code expressions), and prunes unreferenced/unverified citations.
   - **Comparison (`comparison_service.py`)**: Reconstructs cross-page provisions, normalizes harmless OCR/formatting differences, parses markdown table rows without header leakage, matches renumbered rules semantically, separates `Unchanged`, `Modified`, `Added`, `Removed`, `Uncertain`, and `Unrelated` classifications, and sanitizes AI executive summaries against verified rule IDs.
   - **Summarization, Insights & Export (`summary_service.py`, `export_service.py`)**: Generates structured summaries/insights and exports PDF (ReportLab) and DOCX (`python-docx`) reports.
   - **Evaluation (`evaluation_service.py`)**: Computes Precision@K, Recall@K, MRR, Hit Rate@K, Faithfulness, and Citation Accuracy for authorized roles (`developer`, `administrator`, `researcher`).

4. **Database (`backend/database/`, `migrations/`)**:
   - SQLAlchemy ORM (`users`, `documents`, `document_chunks`, `conversations`, `messages`, `document_comparisons`, `comparison_documents`, `evaluation_cases`, `evaluation_runs`) with Alembic migrations (`0001`–`0004`).
