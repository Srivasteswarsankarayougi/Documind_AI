"""DocuMind FastAPI Application Entrypoint."""

from collections import defaultdict
from contextlib import asynccontextmanager
import time

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from backend.api import auth, chat, comparison, dashboard, documents, evaluation, insights
from backend.core.config import get_settings
from backend.core.logging import get_logger, setup_logging
from backend.database.connection import Base, engine

settings = get_settings()
setup_logging(settings.log_level)
logger = get_logger("main")

# In-memory per-IP sliding window rate limiter
_rate_limit_buckets: dict[str, list[float]] = defaultdict(list)


def _ensure_sqlite_columns() -> None:
    """Safely add new columns to an existing SQLite database without losing records."""
    migrations = [
        ("users", "role", "VARCHAR(32) NOT NULL DEFAULT 'user'"),
        ("documents", "category", "VARCHAR(64) DEFAULT 'General'"),
        ("documents", "ocr_used", "INTEGER NOT NULL DEFAULT 0"),
        ("documents", "table_count", "INTEGER NOT NULL DEFAULT 0"),
        ("conversations", "mode", "VARCHAR(32) NOT NULL DEFAULT 'single'"),
        ("conversations", "document_ids_json", "TEXT"),
    ]
    with engine.begin() as conn:
        for table, col, ddl in migrations:
            existing = {
                row[1]
                for row in conn.execute(text(f"PRAGMA table_info({table})")).fetchall()
            }
            if existing and col not in existing:
                conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle hooks."""
    settings.ensure_directories()
    warnings = settings.validate_startup()
    for w in warnings:
        logger.warning("Configuration warning: %s", w)

    # Create tables automatically in development/SQLite; use Alembic in production MySQL
    if settings.database_url.startswith("sqlite") or settings.app_env == "development":
        try:
            Base.metadata.create_all(bind=engine)
            if settings.database_url.startswith("sqlite"):
                _ensure_sqlite_columns()
        except Exception as exc:
            logger.warning("Database auto-init skipped/failed: %s", exc)

    logger.info("%s backend started (env=%s)", settings.app_name, settings.app_env)
    yield
    logger.info("%s backend shutting down", settings.app_name)


app = FastAPI(
    title="DocuMind – AI Document Intelligence Platform",
    description="Evidence-based RAG, summarization, insights, and multi-document comparison API.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    """Basic sliding-window per-IP rate limiter."""
    if request.url.path == "/health" or settings.app_env == "test":
        return await call_next(request)

    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    window = 60.0
    limit = settings.rate_limit_requests_per_minute

    bucket = _rate_limit_buckets[client_ip]
    _rate_limit_buckets[client_ip] = [t for t in bucket if now - t < window]
    if len(_rate_limit_buckets[client_ip]) >= limit:
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"detail": "Rate limit exceeded. Please try again shortly."},
        )
    _rate_limit_buckets[client_ip].append(now)
    start_ts = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    if elapsed_ms > 500.0:
        logger.warning(
            "Slow request: %s %s took %.2fms (status=%s)",
            request.method,
            request.url.path,
            elapsed_ms,
            response.status_code,
        )
    else:
        logger.debug(
            "%s %s completed in %.2fms (status=%s)",
            request.method,
            request.url.path,
            elapsed_ms,
            response.status_code,
        )
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Ensure unhandled exceptions never leak internal paths or secrets."""
    logger.exception("Unhandled server error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An internal server error occurred. Please try again later."},
    )


app.include_router(auth.router)
app.include_router(dashboard.router)
app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(comparison.router)
app.include_router(insights.router)
app.include_router(evaluation.router)


@app.get("/health", tags=["Health"])
def health_check() -> dict:
    """Health check reporting API, database, and model configuration status."""
    db_ok = False
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        db_ok = True
    except Exception as exc:
        logger.warning("Health check DB ping failed: %s", exc)

    ai_configured = bool(
        settings.gemini_api_key
        and settings.gemini_api_key != "your_gemini_api_key_here"
    )
    return {
        "status": "ok" if db_ok else "degraded",
        "app": settings.app_name,
        "database": "connected" if db_ok else "unavailable",
        "gemini_configured": ai_configured,
        "gemini_model": settings.gemini_model,
        "embedding_model": settings.gemini_embedding_model,
    }
