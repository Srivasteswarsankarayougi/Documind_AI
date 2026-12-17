"""Application configuration and environment validation."""

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = Field(default="DocuMind", alias="APP_NAME")
    app_env: str = Field(default="development", alias="APP_ENV")
    debug: bool = Field(default=True, alias="DEBUG")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    backend_url: str = Field(default="http://localhost:8000", alias="BACKEND_URL")

    # Gemini AI
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")
    gemini_embedding_model: str = Field(
        default="gemini-embedding-001", alias="GEMINI_EMBEDDING_MODEL"
    )

    # Database
    database_url: str = Field(
        default="mysql+pymysql://documind:documind_pass@localhost:3306/documind",
        alias="DATABASE_URL",
    )

    # JWT Security
    jwt_secret_key: str = Field(
        default="dev_secret_key_change_in_production_min_32_chars",
        alias="JWT_SECRET_KEY",
    )
    jwt_algorithm: str = Field(default="HS256", alias="JWT_ALGORITHM")
    jwt_access_token_expire_minutes: int = Field(
        default=60, alias="JWT_ACCESS_TOKEN_EXPIRE_MINUTES"
    )

    # Storage
    upload_directory: str = Field(default="./storage/uploads", alias="UPLOAD_DIRECTORY")
    faiss_index_directory: str = Field(
        default="./storage/vector_indexes", alias="FAISS_INDEX_DIRECTORY"
    )
    max_upload_size_mb: int = Field(default=25, alias="MAX_UPLOAD_SIZE_MB")

    # Processing & RAG
    chunk_size: int = Field(default=1000, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=150, alias="CHUNK_OVERLAP")
    rag_top_k: int = Field(default=5, alias="RAG_TOP_K")
    rerank_provider: str = Field(default="lexical_fusion", alias="RERANK_PROVIDER")
    rrf_k: int = Field(default=60, alias="RRF_K")
    semantic_weight: float = Field(default=1.0, alias="SEMANTIC_WEIGHT")
    bm25_weight: float = Field(default=1.0, alias="BM25_WEIGHT")
    rag_max_context_chars: int = Field(default=16000, alias="RAG_MAX_CONTEXT_CHARS")
    rag_min_similarity: float = Field(default=0.30, alias="RAG_MIN_SIMILARITY")
    rag_relative_score_ratio: float = Field(default=0.86, alias="RAG_RELATIVE_SCORE_RATIO")
    rerank_relative_score_ratio: float = Field(default=0.65, alias="RERANK_RELATIVE_SCORE_RATIO")
    comparison_modified_min_similarity: float = Field(
        default=0.55, gt=0.0, le=1.0, alias="COMPARISON_MODIFIED_MIN_SIMILARITY"
    )
    comparison_unrelated_doc_threshold: float = Field(
        default=0.22, ge=0.0, le=1.0, alias="COMPARISON_UNRELATED_DOC_THRESHOLD"
    )
    llm_max_retries: int = Field(default=3, alias="LLM_MAX_RETRIES")
    llm_retry_base_delay: float = Field(default=1.5, alias="LLM_RETRY_BASE_DELAY")
    embedding_batch_size: int = Field(default=25, alias="EMBEDDING_BATCH_SIZE")
    embedding_rpm_limit: int = Field(default=0, alias="EMBEDDING_RPM_LIMIT")
    embedding_items_per_minute: int = Field(default=80, alias="EMBEDDING_ITEMS_PER_MINUTE")
    embedding_max_retries: int = Field(default=3, alias="EMBEDDING_MAX_RETRIES")
    embedding_retry_base_delay: float = Field(default=2.0, alias="EMBEDDING_RETRY_BASE_DELAY")
    query_embedding_cache_size: int = Field(default=256, alias="QUERY_EMBEDDING_CACHE_SIZE")

    # Rate limiting
    rate_limit_requests_per_minute: int = Field(
        default=60, alias="RATE_LIMIT_REQUESTS_PER_MINUTE"
    )

    @field_validator("chunk_overlap")
    @classmethod
    def validate_chunk_overlap(cls, v: int, info) -> int:
        chunk_size = info.data.get("chunk_size", 1000)
        if v < 0:
            raise ValueError("CHUNK_OVERLAP must be non-negative")
        if v >= chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return v

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def upload_path(self) -> Path:
        return Path(self.upload_directory).resolve()

    @property
    def faiss_index_path(self) -> Path:
        return Path(self.faiss_index_directory).resolve()

    def ensure_directories(self) -> None:
        """Create required local storage directories if they do not exist."""
        self.upload_path.mkdir(parents=True, exist_ok=True)
        self.faiss_index_path.mkdir(parents=True, exist_ok=True)

    def validate_startup(self) -> list[str]:
        """Return configuration warnings (or raise for fatal misconfigurations in prod)."""
        warnings: list[str] = []
        if not self.gemini_api_key or self.gemini_api_key == "your_gemini_api_key_here":
            warnings.append(
                "GEMINI_API_KEY is not configured. AI summarization, embeddings, and RAG chat will fail until set."
            )
        if (
            self.app_env.lower() == "production"
            and "change" in self.jwt_secret_key.lower()
        ):
            raise ValueError(
                "JWT_SECRET_KEY must be changed to a secure random value in production."
            )
        if not self.database_url:
            raise ValueError("DATABASE_URL must be configured.")
        return warnings


@lru_cache()
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
