# DocuMind Setup Guide

## Prerequisites

- Python `3.11+` (verified on Python `3.13.1`)
- Google Gemini API key (`GEMINI_API_KEY`)
- Optional: MySQL 8+ (for production; SQLite works out of the box for local development)
- Optional: Tesseract OCR (only required for scanned image-only PDFs)

## Local Development Setup (Windows PowerShell)

1. **Create and activate virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Create `.env` from `.env.example`:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Update `.env`:
   - Set `GEMINI_API_KEY=<your-real-key>`
   - Set `JWT_SECRET_KEY=<random-32+-char-secret>`
   - For SQLite: `DATABASE_URL=sqlite:///./documind.db`
   - For MySQL: `DATABASE_URL=mysql+pymysql://documind:documind_pass@localhost:3306/documind`

3. **Initialize database tables:**
   ```powershell
   .\.venv\Scripts\alembic.exe upgrade head
   ```
   *(On startup, `backend/main.py` also initializes SQLAlchemy metadata if using SQLite.)*

4. **Run Backend and Frontend:**
   - Backend: `.\.venv\Scripts\uvicorn.exe backend.main:app --host 0.0.0.0 --port 8000 --reload`
   - Frontend: `.\.venv\Scripts\streamlit.exe run frontend/app.py --server.port 8501`

5. **Optional Docker Compose:**
   `docker-compose.yml` is provided for containerized MySQL/app orchestration.
