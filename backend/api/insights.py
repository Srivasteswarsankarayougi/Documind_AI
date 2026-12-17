"""Document insights and key information extraction API endpoints."""

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from sqlalchemy.orm import Session

from backend.api.deps import get_current_user
from backend.database.connection import get_db
from backend.database.models import User
from backend.database.schemas import DocumentInsightsResponse
from backend.services.export_service import (
    export_sections_to_docx,
    export_sections_to_pdf,
)
from backend.services.summary_service import generate_document_insights

router = APIRouter(prefix="/api/documents", tags=["Insights"])


@router.get(
    "/{document_id}/insights",
    response_model=DocumentInsightsResponse,
    summary="Extract structured insights, entities, dates, risks, and recommendations",
)
def get_document_insights(
    document_id: int,
    force_refresh: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentInsightsResponse:
    """Extract key information and structured insights for a processed document."""
    return generate_document_insights(
        db, current_user.id, document_id, force_refresh=force_refresh
    )


@router.get(
    "/{document_id}/insights/export",
    summary="Export document insights as PDF or DOCX",
)
def export_document_insights(
    document_id: int,
    format: str = Query(default="pdf", pattern="^(pdf|docx)$"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    """Export extracted document insights to PDF or DOCX."""
    ins = generate_document_insights(db, current_user.id, document_id)
    entity_lines = [
        f"{cat.title()}: {', '.join(vals) if vals else 'None'}"
        for cat, vals in ins.extracted_entities.items()
    ]
    sections: list[tuple[str, list[str]]] = [
        ("Main Topics", [f"- {t}" for t in ins.main_topics] or ["None"]),
        (
            "Key Findings (From Document)",
            [f"- {f}" for f in ins.key_findings_from_document] or ["None"],
        ),
        ("Extracted Entities", entity_lines or ["None"]),
        (
            "Important Dates & Deadlines",
            [f"- {d}" for d in ins.important_dates_and_deadlines] or ["None"],
        ),
        (
            "Important Amounts & Terms",
            [f"- {a}" for a in ins.important_amounts_and_terms] or ["None"],
        ),
        ("Risks Mentioned", [f"- {r}" for r in ins.risks_mentioned] or ["None"]),
        (
            "Obligations Mentioned",
            [f"- {o}" for o in ins.obligations_mentioned] or ["None"],
        ),
        (
            "AI-Generated Recommendations",
            [f"- {rec}" for rec in ins.ai_recommendations] or ["None"],
        ),
    ]
    title = f"DocuMind Insights: {ins.document_name}"

    if format == "docx":
        data = export_sections_to_docx(title, sections)
        return Response(
            content=data,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={
                "Content-Disposition": f'attachment; filename="insights_{document_id}.docx"'
            },
        )
    data = export_sections_to_pdf(title, sections)
    return Response(
        content=data,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="insights_{document_id}.pdf"'
        },
    )
