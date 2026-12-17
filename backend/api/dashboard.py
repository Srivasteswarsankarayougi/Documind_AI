"""Lightweight SQL-aggregated dashboard summary endpoint."""

from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session, defer

from backend.api.deps import get_current_user
from backend.database.connection import get_db
from backend.database.models import (
    Conversation,
    Document,
    DocumentComparison,
    User,
)
from backend.database.schemas import DocumentResponse

router = APIRouter(prefix="/api/dashboard", tags=["Dashboard"])


@router.get("/summary", summary="Get aggregated workspace metrics and recent documents")
def get_dashboard_summary(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Return workspace counts and top 5 recent documents using fast SQL aggregates."""
    status_rows = (
        db.query(Document.processing_status, func.count(Document.id))
        .filter(Document.user_id == current_user.id)
        .group_by(Document.processing_status)
        .all()
    )
    status_counts = {str(s): int(c) for s, c in status_rows}
    total_documents = sum(status_counts.values())
    processed_documents = status_counts.get("processed", 0)
    failed_documents = status_counts.get("failed", 0)

    total_conversations = (
        db.query(func.count(Conversation.id))
        .filter(Conversation.user_id == current_user.id)
        .scalar()
        or 0
    )
    total_comparisons = (
        db.query(func.count(DocumentComparison.id))
        .filter(DocumentComparison.user_id == current_user.id)
        .scalar()
        or 0
    )

    recent_docs = (
        db.query(Document)
        .options(defer(Document.summary_cache), defer(Document.insights_cache))
        .filter(Document.user_id == current_user.id)
        .order_by(Document.created_at.desc())
        .limit(5)
        .all()
    )
    categories = [
        str(c[0])
        for c in db.query(Document.category)
        .filter(Document.user_id == current_user.id, Document.category.isnot(None))
        .distinct()
        .all()
    ]

    return {
        "total_documents": total_documents,
        "processed_documents": processed_documents,
        "failed_documents": failed_documents,
        "total_conversations": int(total_conversations),
        "total_comparisons": int(total_comparisons),
        "status_counts": status_counts,
        "categories": sorted(set(categories)),
        "recent_documents": [
            DocumentResponse.model_validate(d).model_dump() for d in recent_docs
        ],
    }
