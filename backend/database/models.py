"""Normalized SQLAlchemy ORM models for DocuMind."""

from datetime import datetime, timezone

from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship

from backend.database.connection import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    """Registered platform user."""

    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(32), nullable=False, default="user")
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    documents = relationship(
        "Document", back_populates="owner", cascade="all, delete-orphan"
    )
    conversations = relationship(
        "Conversation", back_populates="user", cascade="all, delete-orphan"
    )
    comparisons = relationship(
        "DocumentComparison", back_populates="user", cascade="all, delete-orphan"
    )


class Document(Base):
    """Uploaded PDF or DOCX document metadata."""

    __tablename__ = "documents"
    __table_args__ = (
        Index("ix_documents_user_hash", "user_id", "file_hash"),
        Index("ix_documents_user_status", "user_id", "processing_status"),
    )

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    filename = Column(String(255), unique=True, nullable=False)
    original_filename = Column(String(255), nullable=False)
    file_type = Column(String(16), nullable=False)
    file_size = Column(Integer, nullable=False)
    file_hash = Column(String(64), nullable=False)
    storage_path = Column(String(512), nullable=False)
    processing_status = Column(String(32), default="pending", nullable=False)
    error_message = Column(Text, nullable=True)
    page_count = Column(Integer, default=0, nullable=False)
    chunk_count = Column(Integer, default=0, nullable=False)
    category = Column(String(64), default="General", nullable=True)
    ocr_used = Column(Integer, default=0, nullable=False)
    table_count = Column(Integer, default=0, nullable=False)
    summary_cache = Column(Text, nullable=True)
    insights_cache = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at = Column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    owner = relationship("User", back_populates="documents")
    chunks = relationship(
        "DocumentChunk", back_populates="document", cascade="all, delete-orphan"
    )
    conversations = relationship(
        "Conversation", back_populates="document", cascade="all, delete-orphan"
    )
    comparison_links = relationship(
        "ComparisonDocument", back_populates="document", cascade="all, delete-orphan"
    )


class DocumentChunk(Base):
    """Extracted and chunked text segment with preserved page metadata."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index", name="uq_doc_chunk_idx"),
        Index("ix_chunks_doc_page", "document_id", "page_number"),
    )

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(
        Integer,
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chunk_index = Column(Integer, nullable=False)
    page_number = Column(Integer, nullable=False, default=1)
    chunk_text = Column(Text, nullable=False)
    chunk_metadata = Column("metadata", Text, nullable=True)

    document = relationship("Document", back_populates="chunks")


class Conversation(Base):
    """Document-specific chat conversation."""

    __tablename__ = "conversations"
    __table_args__ = (Index("ix_conv_user_doc", "user_id", "document_id"),)

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    document_id = Column(
        Integer,
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    mode = Column(String(32), default="single", nullable=False)
    document_ids_json = Column(Text, nullable=True)
    title = Column(String(255), nullable=False, default="Document Chat")
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at = Column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    user = relationship("User", back_populates="conversations")
    document = relationship("Document", back_populates="conversations")
    messages = relationship(
        "Message",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.created_at",
    )


class Message(Base):
    """Individual chat message with optional grounded citations."""

    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, index=True)
    conversation_id = Column(
        Integer,
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role = Column(String(16), nullable=False)  # "user" or "assistant"
    message_text = Column(Text, nullable=False)
    citations_json = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    conversation = relationship("Conversation", back_populates="messages")


class DocumentComparison(Base):
    """Saved multi-document comparison report."""

    __tablename__ = "document_comparisons"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    comparison_title = Column(String(255), nullable=False)
    result_json = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user = relationship("User", back_populates="comparisons")
    documents = relationship(
        "ComparisonDocument",
        back_populates="comparison",
        cascade="all, delete-orphan",
    )


class ComparisonDocument(Base):
    """Association between a comparison and its compared documents."""

    __tablename__ = "comparison_documents"
    __table_args__ = (
        UniqueConstraint("comparison_id", "document_id", name="uq_comp_doc"),
    )

    id = Column(Integer, primary_key=True, index=True)
    comparison_id = Column(
        Integer,
        ForeignKey("document_comparisons.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    document_id = Column(
        Integer,
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role_label = Column(String(32), nullable=False, default="document")

    comparison = relationship("DocumentComparison", back_populates="documents")
    document = relationship("Document", back_populates="comparison_links")


class EvaluationCase(Base):
    """Persistent RAG evaluation ground-truth test case."""

    __tablename__ = "evaluation_cases"
    __table_args__ = (
        Index("ix_eval_cases_user_doc", "user_id", "document_id"),
    )

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    document_id = Column(
        Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    question = Column(Text, nullable=False)
    expected_answer = Column(Text, nullable=True)
    expected_pages_json = Column(Text, nullable=False, default="[]")
    expected_chunk_ids_json = Column(Text, nullable=False, default="[]")
    expected_keywords_json = Column(Text, nullable=False, default="[]")
    expected_evidence = Column(Text, nullable=True)
    category = Column(String(32), nullable=False, default="factual")
    difficulty = Column(String(16), nullable=False, default="medium")
    expected_answerable = Column(Integer, nullable=False, default=1)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at = Column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class EvaluationRun(Base):
    """Persisted RAG evaluation run with computed metrics and per-case diagnostics."""

    __tablename__ = "evaluation_runs"
    __table_args__ = (
        Index("ix_eval_runs_user_doc", "user_id", "document_id"),
    )

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    document_id = Column(
        Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    mode = Column(String(32), nullable=False, default="retrieval_only")
    top_k = Column(Integer, nullable=False, default=5)
    use_hybrid = Column(Integer, nullable=False, default=1)
    use_rerank = Column(Integer, nullable=False, default=1)
    metrics_json = Column(Text, nullable=False)
    cases_result_json = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
