"""RAG Document Chat API endpoints."""

import json
import threading
from collections import OrderedDict
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import Response
from sqlalchemy.orm import Session

from backend.api.deps import get_current_user
from backend.database.connection import get_db
from backend.database.models import Conversation, Message, User
from backend.database.schemas import (
    AnswerSection,
    ChatAskRequest,
    ChatAskResponse,
    ChatMessageResponse,
    Citation,
    ConversationHistoryResponse,
    ConversationSummaryResponse,
)
from backend.services.export_service import (
    export_sections_to_docx,
    export_sections_to_pdf,
)
from backend.services.rag_service import ask_document_question

router = APIRouter(prefix="/api/chat", tags=["RAG Chat"])

_REQUEST_CACHE_LOCK = threading.Lock()
_REQUEST_CACHE: OrderedDict[tuple[int, str], ChatAskResponse] = OrderedDict()
_REQUEST_CACHE_MAX = 256


def clear_chat_request_cache() -> None:
    """Clear the chat request idempotency cache (useful in tests)."""
    with _REQUEST_CACHE_LOCK:
        _REQUEST_CACHE.clear()


@router.post(
    "/ask",
    response_model=ChatAskResponse,
    summary="Ask a question about one, multiple, or all uploaded documents using Hybrid RAG",
)
def ask_question(
    payload: ChatAskRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ChatAskResponse:
    """Run hybrid retrieval (FAISS + BM25 + RRF + reranking) and verified citation generation."""
    req_id = (payload.request_id or "").strip()
    cache_key = (current_user.id, req_id) if req_id else None
    if cache_key is not None:
        with _REQUEST_CACHE_LOCK:
            cached = _REQUEST_CACHE.get(cache_key)
            if cached is not None:
                _REQUEST_CACHE.move_to_end(cache_key)
                return cached

    response = ask_document_question(
        db=db,
        user_id=current_user.id,
        question=payload.question,
        document_id=payload.document_id,
        document_ids=payload.document_ids,
        mode=payload.mode,
        conversation_id=payload.conversation_id,
        top_k=payload.top_k,
        use_hybrid=payload.use_hybrid,
        use_rerank=payload.use_rerank,
    )
    if cache_key is not None:
        with _REQUEST_CACHE_LOCK:
            _REQUEST_CACHE[cache_key] = response
            _REQUEST_CACHE.move_to_end(cache_key)
            while len(_REQUEST_CACHE) > _REQUEST_CACHE_MAX:
                _REQUEST_CACHE.popitem(last=False)
    return response


@router.get(
    "/conversations",
    response_model=list[ConversationSummaryResponse],
    summary="List user conversations",
)
def list_conversations(
    document_id: Optional[int] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[ConversationSummaryResponse]:
    """List conversations owned by the authenticated user."""
    query = db.query(Conversation).filter(Conversation.user_id == current_user.id)
    if document_id is not None:
        query = query.filter(Conversation.document_id == document_id)
    convs = (
        query.order_by(Conversation.updated_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return [ConversationSummaryResponse.model_validate(c) for c in convs]


def _load_conversation_messages(
    db: Session, user_id: int, conversation_id: int
) -> tuple[Conversation, list[ChatMessageResponse]]:
    conv = db.query(Conversation).filter(Conversation.id == conversation_id).first()
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    if conv.user_id != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this conversation.",
        )

    raw_msgs = (
        db.query(Message)
        .filter(Message.conversation_id == conv.id)
        .order_by(Message.created_at.asc())
        .all()
    )
    parsed_msgs: list[ChatMessageResponse] = []
    for m in raw_msgs:
        cits: list[Citation] = []
        struct_ans: Optional[AnswerSection] = None
        if m.citations_json:
            try:
                loaded = json.loads(m.citations_json)
                if isinstance(loaded, list):
                    cits = [Citation(**c) for c in loaded]
                elif isinstance(loaded, dict):
                    cits = [Citation(**c) for c in (loaded.get("citations") or [])]
                    if loaded.get("structured_answer"):
                        struct_ans = AnswerSection(**loaded["structured_answer"])
            except Exception:
                cits = []
        parsed_msgs.append(
            ChatMessageResponse(
                id=m.id,
                conversation_id=m.conversation_id,
                role=m.role,
                message_text=m.message_text,
                citations=cits,
                structured_answer=struct_ans,
                created_at=m.created_at,
            )
        )
    return conv, parsed_msgs


@router.get(
    "/history/{conversation_id}",
    response_model=ConversationHistoryResponse,
    summary="Get conversation message history with citations",
)
def get_conversation_history(
    conversation_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ConversationHistoryResponse:
    """Return full message history for a user-owned conversation."""
    conv, msgs = _load_conversation_messages(db, current_user.id, conversation_id)
    return ConversationHistoryResponse(
        conversation=ConversationSummaryResponse.model_validate(conv),
        messages=msgs,
    )


@router.delete(
    "/history/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Clear/delete a conversation",
)
def delete_conversation(
    conversation_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    """Delete a user-owned conversation and its messages."""
    conv = db.query(Conversation).filter(Conversation.id == conversation_id).first()
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    if conv.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to delete this conversation.",
        )
    db.delete(conv)
    db.commit()


@router.get(
    "/history/{conversation_id}/export",
    summary="Export conversation Q&A transcript as PDF or DOCX",
)
def export_conversation(
    conversation_id: int,
    format: str = Query(default="pdf", pattern="^(pdf|docx)$"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    """Export a document Q&A conversation including citations."""
    conv, msgs = _load_conversation_messages(db, current_user.id, conversation_id)
    lines: list[str] = []
    for m in msgs:
        lines.append(f"[{m.role.upper()}] {m.message_text}")
        if m.citations:
            cit_str = "; ".join(
                f"{c.document_name} (Page {c.page_number}, score {c.relevance_score})"
                for c in m.citations
            )
            lines.append(f"  Citations: {cit_str}")

    sections = [("Conversation Transcript", lines or ["No messages yet."])]
    title = f"DocuMind Chat Export: {conv.title}"

    if format == "docx":
        data = export_sections_to_docx(title, sections)
        return Response(
            content=data,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={
                "Content-Disposition": f'attachment; filename="chat_{conversation_id}.docx"'
            },
        )
    data = export_sections_to_pdf(title, sections)
    return Response(
        content=data,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="chat_{conversation_id}.pdf"'
        },
    )
