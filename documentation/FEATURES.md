# DocuMind Features Reference

## Workspace Pages & Capabilities

1. **Dashboard (`frontend/pages/dashboard.py`)**
   - Displays live document, processed, failed, conversation, and comparison metrics from `/api/dashboard`.
   - Provides Hybrid Semantic + BM25 knowledge search across authorized documents with file-type and category filters.

2. **Document Library (`frontend/pages/documents.py`)**
   - Upload PDF and DOCX files with validation, category tagging, and duplicate detection.
   - Search, filter, sort, preview pages, jump directly to chat, or delete documents.

3. **AI Document Chat (`frontend/pages/chat.py`)**
   - Modes: Single Document, Multiple Documents, and Entire Document Library.
   - Displays a **Direct Answer** card, numbered **Explained in Document** findings with inline code formatting and clickable `[Source N · Page X]` links, **Mentioned / Analytical Notes**, **Not Found / Evidence Limitations**, an expandable **Supporting Evidence** panel, and the **Source Document Viewer** (`View Page`, `Previous Page`, `Next Page`, `Close Viewer`).
   - Supports PDF and DOCX conversation export.

4. **Document Comparison (`frontend/pages/comparison.py`)**
   - Explicit **Original Document (Base)** and **Updated Document (Target)** selection.
   - Rule/schedule-aware + semantic matching with `Unchanged`, `Modified`, `Added`, `Removed`, `Uncertain`, and `Unrelated` classifications, change summaries, and PDF/DOCX export.

5. **Document Insights (`frontend/pages/insights.py`)**
   - Generates multi-level summaries and extracts entities, dates, financial amounts, risks, obligations, and recommendations with PDF/DOCX export.

6. **RAG Evaluation (`frontend/pages/evaluation.py`)** *(Restricted to `developer`, `administrator`, `researcher`)*
   - Evaluation dataset management (CRUD, CSV/JSON import/export), 4-way retrieval comparison (FAISS, BM25, Hybrid RRF, Hybrid + Reranking), Precision@K, Recall@K, MRR, Hit Rate@K, Faithfulness, and Citation Accuracy.

7. **Settings (`frontend/pages/settings.py`)**
   - User profile, Light/Dark theme toggle, model configuration status, and administrator user-role management.
