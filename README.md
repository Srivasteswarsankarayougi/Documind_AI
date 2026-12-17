# DocuMind – AI Document Intelligence Platform

> **Turn Documents Into Intelligence.**

DocuMind is a modular, evidence-based AI Document Intelligence and Research Platform built with **FastAPI**, **Streamlit**, **Google Gemini**, **FAISS**, **BM25**, **PyMuPDF**, **python-docx**, and **SQLAlchemy** (SQLite / MySQL).

---

## Project Overview

DocuMind helps users upload, parse, search, summarize, question, and compare complex PDF and DOCX documents using Retrieval-Augmented Generation (RAG) and structure-aware textual comparison. Every AI-generated answer is grounded in retrieved document chunks with backend-verified, page-level citations and an interactive Source Evidence Panel.

---

## Problem Statement

Traditional keyword search struggles to answer conceptual or multi-section questions across large documents, while naive LLM chatbots frequently hallucinate facts, mix unrelated sections, or fabricate page numbers. DocuMind addresses both gaps by combining hybrid retrieval (FAISS semantic search + BM25 keyword search + Reciprocal Rank Fusion + lexical reranking), claim-level citation verification, and structure-aware document comparison so every claim remains traceable to its source page.

---

## Key Features

1. **Document Upload & Processing:** Drag-and-drop PDF/DOCX upload with extension and magic-byte validation, file-size limits, SHA-256 duplicate detection, and resumable per-batch embedding checkpoints.
2. **PDF & DOCX Text/Table Extraction:** Page-preserving extraction via PyMuPDF and `python-docx`, optional Tesseract OCR fallback for scanned PDFs, and structured markdown table extraction.
3. **Document Question Answering (RAG):** Single-document, multi-document, and entire-library Q&A with persistent conversation history and `request_id` idempotency protection.
4. **Hybrid Retrieval & Reranking:** Combines FAISS `IndexFlatIP` semantic search and `BM25Okapi` keyword retrieval via Reciprocal Rank Fusion (RRF), followed by configurable lexical-fusion reranking and duplicate-chunk removal.
5. **Verified Source Citations & Evidence Panel:** Claim-level citation validation (including inline code expression matching), clickable inline `[Source N · Page X]` badges that scroll to and auto-expand evidence cards, and printed vs. physical PDF page distinction.
6. **Interactive PDF Page Viewer:** Renders the cited physical PDF page image with highlighted supporting excerpts, extracted page text, and Previous/Next/Close controls.
7. **Document Summarization & Insights:** Multi-level summaries (short, detailed, section-wise, key points, findings, action items) and structured entity/date/risk/obligation extraction.
8. **Multi-Document Comparison:** Explicit Original vs. Updated selection, rule/schedule-aware provision matching, table-row comparison, safe OCR/formatting normalization, and six classifications (`Unchanged`, `Modified`, `Added`, `Removed`, `Uncertain`, `Unrelated`) with grounded AI executive summaries.
9. **RAG Evaluation Workspace (RBAC-Protected):** Precision@K, Recall@K, MRR, Hit Rate@K, Faithfulness, Citation Accuracy, 4-way retrieval mode comparison, and evaluation dataset CRUD/CSV/JSON import-export restricted to `developer`, `administrator`, and `researcher` roles.
10. **Authentication & Role-Based Access Control:** Argon2 password hashing, JWT Bearer authentication, strict per-user document/conversation/comparison ownership isolation, and admin-managed role assignment.
11. **PDF & DOCX Report Export:** Export document summaries, chat histories, and multi-document comparisons to formatted PDF and DOCX reports.

---

## Technology Stack

| Layer | Technology (Observed Version) |
| :--- | :--- |
| **Language** | Python `3.13.1` |
| **Frontend** | Streamlit `1.68.0`, Plotly `7.2.0`, custom CSS (Light & Dark themes) |
| **Backend API** | FastAPI `0.166.0`, Uvicorn `0.56.0`, Pydantic `2.14.4` |
| **AI & Embeddings** | Google Gemini API via `google-genai` `3.8.0` (`gemini-2.5-flash`, `gemini-embedding-001`) |
| **Retrieval & Vector Store** | `faiss-cpu` `1.16.1` (`IndexFlatIP`), custom `BM25Okapi`, Reciprocal Rank Fusion, lexical reranker |
| **Document Parsing & Export** | PyMuPDF `2.2`, `python-docx` `1.2.0`, ReportLab, Tesseract OCR (optional) |
| **Database & Migrations** | SQLAlchemy `2.1.10`, Alembic `1.20.1` (SQLite local / MySQL via PyMySQL) |
| **Security & Testing** | Argon2 (`argon2-cffi`), PyJWT, Pytest `9.2.0` |

---

## Architecture

```mermaid
flowchart LR
    User["User (Browser)"] --> UI["Streamlit Frontend (frontend/)"]
    UI -->|HTTP REST + JWT| API["FastAPI Backend (backend/)"]

    API --> Auth["Auth & RBAC (Argon2 + JWT)"]
    API --> DocSvc["Document Service (PyMuPDF / python-docx / Chunking)"]
    API --> RAGSvc["RAG Service (Hybrid Search + Reranking)"]
    API --> CompSvc["Comparison Service (Rule & Table Diff)"]
    API --> EvalSvc["Evaluation Service (RBAC-Protected)"]

    DocSvc --> EmbSvc["Embedding Service (Batched + Checkpoints)"]
    EmbSvc --> FAISS["FAISS IndexFlatIP (storage/vector_indexes/)"]
    RAGSvc --> FAISS
    RAGSvc --> BM25["BM25 Keyword Search"]
    RAGSvc --> Gemini["Google Gemini LLM"]
    CompSvc --> Gemini

    RAGSvc --> Verify["Claim-Level Citation Verification"]
    Verify --> Panel["Source Evidence Panel & PDF Viewer"]

    DocSvc --> DB["SQLAlchemy DB (SQLite / MySQL)"]
    RAGSvc --> DB
    CompSvc --> DB
    Auth --> DB
```

---

## Project Structure

```text
DocuMind/
├── backend/
│   ├── main.py                     # FastAPI app entrypoint & /health
│   ├── api/                        # auth, chat, comparison, dashboard, deps, documents, evaluation, insights
│   ├── core/                       # config, logging, security
│   ├── database/                   # connection, models, schemas
│   └── services/                   # chunking, comparison, document, embedding, evaluation, export, extraction, hybrid_search, llm, rag, summary, vector
├── frontend/
│   ├── app.py                      # Streamlit entrypoint, auth & RBAC navigation
│   ├── components/                 # page_viewer.py, styles.py, ui.py
│   ├── pages/                      # chat, comparison, dashboard, documents, evaluation, insights, settings
│   └── services/                   # api_client.py (cached REST client)
├── migrations/                     # Alembic schema migrations
├── documentation/                  # Detailed architecture, setup, testing, and feature docs
├── screenshots/                    # Screenshot capture guide & placeholders
├── storage/                        # Local uploads and FAISS indexes (gitignored)
├── tests/                          # Pytest suite (46 automated tests)
├── .env.example                    # Safe environment variable template
├── .gitignore
├── alembic.ini
├── docker-compose.yml
└── requirements.txt
```

---

## Installation and Setup (Windows PowerShell)

1. **Clone the repository:**
   ```powershell
   git clone <your-repository-url>
   cd DocuMind
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` and set your `GEMINI_API_KEY`, a strong random `JWT_SECRET_KEY`, and your `DATABASE_URL` (for local SQLite use `sqlite:///./documind.db`, or configure MySQL).

5. **Run database migrations (if using Alembic/MySQL):**
   ```powershell
   .\.venv\Scripts\alembic.exe upgrade head
   ```

6. **Start the FastAPI backend (Terminal 1):**
   ```powershell
   .\.venv\Scripts\uvicorn.exe backend.main:app --host 0.0.0.0 --port 8000 --reload
   ```

7. **Start the Streamlit frontend (Terminal 2):**
   ```powershell
   .\.venv\Scripts\streamlit.exe run frontend/app.py --server.port 8501
   ```

8. **Verify health check:**
   ```powershell
   Invoke-RestMethod http://127.0.0.1:8000/health
   ```
   Open `http://localhost:8501` in your browser.

---

## Environment Variables

All required and optional configuration variables are documented in [.env.example](.env.example), including:
- `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_EMBEDDING_MODEL`
- `DATABASE_URL`
- `JWT_SECRET_KEY`, `JWT_ALGORITHM`, `JWT_ACCESS_TOKEN_EXPIRE_MINUTES`
- `UPLOAD_DIRECTORY`, `FAISS_INDEX_DIRECTORY`, `MAX_UPLOAD_SIZE_MB`
- `CHUNK_SIZE`, `CHUNK_OVERLAP`, `RAG_TOP_K`, `RERANK_PROVIDER`, `RAG_MIN_SIMILARITY`
- `COMPARISON_MODIFIED_MIN_SIMILARITY`, `COMPARISON_UNRELATED_DOC_THRESHOLD`

Never commit `.env` or real credentials to version control.

---

## Testing

Run the full automated test suite (with mocked Gemini API calls):

```powershell
.\.venv\Scripts\pytest.exe -v
```

See [documentation/TESTING.md](documentation/TESTING.md) for the test suite breakdown and latest verified run results.

---

## Screenshots and Demo

Screenshots are not yet included in the repository. Planned captures (see [screenshots/README.md](screenshots/README.md)):
- Dashboard (`screenshots/dashboard.png`)
- Document Upload & Library (`screenshots/document_library.png`)
- AI Document Chat (`screenshots/document_chat.png`)
- Source Evidence Panel & PDF Page Viewer (`screenshots/source_evidence_panel.png`)
- Multi-Document Comparison (`screenshots/document_comparison.png`)
- RAG Evaluation Workspace (`screenshots/rag_evaluation.png`)

---

## Limitations

- Live interactive browser verification across all UI workflows depends on running the local Streamlit/FastAPI servers and was not executed via headless browser automation in this environment.
- Live LLM Q&A, summarization, insights, and comparison summaries require a valid `GEMINI_API_KEY` and are subject to Gemini API quotas/rate limits.
- Borderless PDF tables that PyMuPDF does not detect as structured tables fall back to numbered-item/paragraph segmentation.
- AI-generated summaries, insights, and legal/policy comparisons are decision-support aids and require human review for high-stakes or legal use.

---

## Future Improvements

- Background task queue (e.g., Celery/Redis) for large-scale multi-document batch ingestion.
- Cloud object storage adapter (S3/GCS) in `document_service.py` for multi-instance deployments.
- Cross-encoder reranker option alongside the existing lexical-fusion reranker.
- Automated Playwright/Selenium browser E2E suite for UI regression testing.

---

## Documentation

- [Architecture Overview](documentation/ARCHITECTURE.md)
- [Setup Guide](documentation/SETUP.md)
- [Feature Reference](documentation/FEATURES.md)
- [Testing Guide](documentation/TESTING.md)

---

## License

This repository does not currently declare an open-source license. All rights are reserved by the project owner until a `LICENSE` file is selected and added.
