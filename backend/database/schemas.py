"""Pydantic request and response schemas for DocuMind API."""

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field


# ---------------------------------------------------------------------------
# Auth Schemas
# ---------------------------------------------------------------------------


class UserRegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)


class UserLoginRequest(BaseModel):
    username_or_email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=1, max_length=128)


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    email: str
    role: str = "user"
    created_at: datetime


class UserRoleUpdateRequest(BaseModel):
    role: str = Field(
        ...,
        pattern="^(user|developer|administrator|researcher)$",
        description="Allowed roles: user, developer, administrator, researcher",
    )


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


# ---------------------------------------------------------------------------
# Document Schemas
# ---------------------------------------------------------------------------


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    filename: str
    original_filename: str
    file_type: str
    file_size: int
    processing_status: str
    error_message: Optional[str] = None
    page_count: int
    chunk_count: int
    category: Optional[str] = "General"
    ocr_used: bool = False
    table_count: int = 0
    created_at: datetime
    updated_at: datetime


class DocumentListResponse(BaseModel):
    items: list[DocumentResponse]
    total: int
    page: int
    page_size: int


class DocumentStatusResponse(BaseModel):
    id: int
    original_filename: str
    processing_status: str
    error_message: Optional[str] = None
    page_count: int
    chunk_count: int
    ocr_used: bool = False
    table_count: int = 0


# ---------------------------------------------------------------------------
# Summarization & Insights Schemas
# ---------------------------------------------------------------------------


class SummarizeRequest(BaseModel):
    level: str = Field(
        default="all",
        description="Summary level: short, detailed, section_wise, key_points, all",
    )
    force_refresh: bool = False


class SectionSummary(BaseModel):
    section_title: str
    summary: str
    page_range: Optional[str] = None


class DocumentSummaryResponse(BaseModel):
    document_id: int
    document_name: str
    short_summary: str
    detailed_summary: str
    section_wise_summary: list[SectionSummary] = Field(default_factory=list)
    key_points: list[str] = Field(default_factory=list)
    important_dates_and_entities: list[str] = Field(default_factory=list)
    important_findings: list[str] = Field(default_factory=list)
    action_items: list[str] = Field(default_factory=list)


class DocumentInsightsResponse(BaseModel):
    document_id: int
    document_name: str
    main_topics: list[str] = Field(default_factory=list)
    key_findings_from_document: list[str] = Field(default_factory=list)
    extracted_entities: dict[str, list[str]] = Field(default_factory=dict)
    important_dates_and_deadlines: list[str] = Field(default_factory=list)
    important_amounts_and_terms: list[str] = Field(default_factory=list)
    risks_mentioned: list[str] = Field(default_factory=list)
    obligations_mentioned: list[str] = Field(default_factory=list)
    ai_recommendations: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Chat & RAG Schemas
# ---------------------------------------------------------------------------


class Citation(BaseModel):
    source_id: str = ""
    document_id: int
    document_name: str
    page_number: int
    printed_page_number: Optional[int] = None
    chunk_id: int
    chunk_index: int
    section_heading: Optional[str] = None
    excerpt: str
    relevance_score: float
    verified: bool = True


class AnswerSection(BaseModel):
    short_answer: str = ""
    detailed_explanation: str = ""
    direct_findings: list[str] = Field(default_factory=list)
    ai_interpretations: list[str] = Field(default_factory=list)
    limitations: str = ""


class ChatAskRequest(BaseModel):
    document_id: Optional[int] = None
    document_ids: Optional[list[int]] = None
    mode: str = Field(default="single", pattern="^(single|multi|library)$")
    question: str = Field(..., min_length=1, max_length=2000)
    conversation_id: Optional[int] = None
    request_id: Optional[str] = Field(default=None, max_length=64)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    use_hybrid: bool = True
    use_rerank: bool = True


class ChatMessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    conversation_id: int
    role: str
    message_text: str
    citations: list[Citation] = Field(default_factory=list)
    structured_answer: Optional[AnswerSection] = None
    created_at: datetime


class ChatAskResponse(BaseModel):
    conversation_id: int
    document_id: Optional[int] = None
    document_ids: list[int] = Field(default_factory=list)
    mode: str = "single"
    question: str
    answer: str
    structured_answer: Optional[AnswerSection] = None
    citations: list[Citation] = Field(default_factory=list)
    sufficient_evidence: bool = True


class ConversationSummaryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    document_id: Optional[int] = None
    mode: str = "single"
    title: str
    created_at: datetime
    updated_at: datetime


class ConversationHistoryResponse(BaseModel):
    conversation: ConversationSummaryResponse
    messages: list[ChatMessageResponse]


class SearchResultItem(BaseModel):
    document_id: int
    document_name: str
    page_number: int
    chunk_id: int
    chunk_index: int
    excerpt: str
    score: float


class DocumentSearchResponse(BaseModel):
    query: str
    results: list[SearchResultItem]


# ---------------------------------------------------------------------------
# Comparison Schemas
# ---------------------------------------------------------------------------


class ComparisonRequest(BaseModel):
    document_ids: list[int] = Field(..., min_length=2, max_length=5)
    comparison_title: Optional[str] = Field(default=None, max_length=255)
    question: Optional[str] = Field(default=None, max_length=1000)


class TextDiffEntry(BaseModel):
    change_type: str  # "added", "removed", "modified", "unrelated", "uncertain"
    text: str
    source_document: str
    page_number: Optional[int] = None
    target_document: Optional[str] = None
    target_page_number: Optional[int] = None
    rule_number: Optional[str] = None
    confidence: Optional[str] = None
    change_summary: Optional[str] = None


class ComparisonResponse(BaseModel):
    id: int
    comparison_title: str
    document_ids: list[int]
    document_names: list[str]
    executive_summary: str
    added_clauses: list[TextDiffEntry] = Field(default_factory=list)
    removed_clauses: list[TextDiffEntry] = Field(default_factory=list)
    modified_clauses: list[TextDiffEntry] = Field(default_factory=list)
    unrelated_clauses: list[TextDiffEntry] = Field(default_factory=list)
    uncertain_clauses: list[TextDiffEntry] = Field(default_factory=list)
    documents_unrelated: bool = False
    ai_implications: list[str] = Field(default_factory=list)
    created_at: datetime
    raw_metadata: Optional[dict[str, Any]] = None
