"""Multi-document comparison API endpoints."""

import json

from fastapi import APIRouter, Depends, Query, status
from fastapi.responses import Response
from sqlalchemy.orm import Session

from backend.api.deps import get_current_user
from backend.database.connection import get_db
from backend.database.models import DocumentComparison, User
from backend.database.schemas import ComparisonRequest, ComparisonResponse, TextDiffEntry
from backend.services.comparison_service import compare_documents, get_comparison_by_id
from backend.services.export_service import (
    export_sections_to_docx,
    export_sections_to_pdf,
)

router = APIRouter(prefix="/api/comparison", tags=["Comparison"])


@router.post(
    "",
    response_model=ComparisonResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Compare two or more documents",
)
def create_comparison(
    payload: ComparisonRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ComparisonResponse:
    """Run deterministic diff + Gemini semantic analysis across selected documents."""
    return compare_documents(
        db=db,
        user_id=current_user.id,
        document_ids=payload.document_ids,
        comparison_title=payload.comparison_title,
        question=payload.question,
    )


@router.get(
    "",
    response_model=list[ComparisonResponse],
    summary="List saved document comparisons for current user",
)
def list_comparisons(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[ComparisonResponse]:
    """Return comparisons created by the authenticated user in a single query (no N+1)."""
    rows = (
        db.query(DocumentComparison)
        .filter(DocumentComparison.user_id == current_user.id)
        .order_by(DocumentComparison.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    results: list[ComparisonResponse] = []
    for comp in rows:
        data = json.loads(comp.result_json or "{}")
        results.append(
            ComparisonResponse(
                id=comp.id,
                comparison_title=comp.comparison_title,
                document_ids=data.get("document_ids", []),
                document_names=data.get("document_names", []),
                executive_summary=data.get("executive_summary", ""),
                added_clauses=[TextDiffEntry(**x) for x in data.get("added_clauses", [])],
                removed_clauses=[TextDiffEntry(**x) for x in data.get("removed_clauses", [])],
                modified_clauses=[TextDiffEntry(**x) for x in data.get("modified_clauses", [])],
                unrelated_clauses=[TextDiffEntry(**x) for x in data.get("unrelated_clauses", [])],
                uncertain_clauses=[TextDiffEntry(**x) for x in data.get("uncertain_clauses", [])],
                documents_unrelated=bool(data.get("documents_unrelated", False)),
                ai_implications=data.get("ai_implications", []),
                created_at=comp.created_at,
                raw_metadata=data.get("raw_metadata"),
            )
        )
    return results


@router.get(
    "/{comparison_id}",
    response_model=ComparisonResponse,
    summary="Get a saved comparison report",
)
def get_comparison(
    comparison_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ComparisonResponse:
    """Fetch a saved comparison report verifying ownership."""
    return get_comparison_by_id(db, current_user.id, comparison_id)


@router.get(
    "/{comparison_id}/export",
    summary="Export comparison report as PDF or DOCX",
)
def export_comparison(
    comparison_id: int,
    format: str = Query(default="pdf", pattern="^(pdf|docx)$"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    """Export a multi-document comparison report to PDF or DOCX."""
    comp = get_comparison_by_id(db, current_user.id, comparison_id)
    meta = comp.raw_metadata or {}
    total_added = int(meta.get("total_added", len(comp.added_clauses)))
    total_removed = int(meta.get("total_removed", len(comp.removed_clauses)))
    total_modified = int(meta.get("total_modified", len(comp.modified_clauses)))
    total_uncertain = int(meta.get("total_uncertain", len(comp.uncertain_clauses)))
    total_unrelated = int(meta.get("total_unrelated", len(comp.unrelated_clauses)))
    total_unchanged = int(meta.get("total_unchanged", 0))
    total_compared = int(
        meta.get(
            "total_compared_provisions",
            total_unchanged + total_modified + total_added + total_removed + total_uncertain + total_unrelated,
        )
    )

    sections: list[tuple[str, list[str]]] = [
        ("Compared Documents", [f"- {name}" for name in comp.document_names]),
        (
            "Summary Counts",
            [
                f"Total Compared Provisions: {total_compared}",
                f"Unchanged: {total_unchanged} | Modified: {total_modified} | Added: {total_added} | "
                f"Removed: {total_removed} | Uncertain: {total_uncertain} | Unrelated: {total_unrelated}",
            ],
        ),
        ("Executive Summary (AI Analysis)", [comp.executive_summary]),
        (
            "Added Clauses (Verified Text Diff)",
            [
                f"[{c.source_document} p.{c.page_number}"
                + (f" | {c.rule_number}" if c.rule_number else "")
                + f"] {c.text}"
                for c in comp.added_clauses
            ]
            or ["None"],
        ),
        (
            "Removed Clauses (Verified Text Diff)",
            [
                f"[{c.source_document} p.{c.page_number}"
                + (f" | {c.rule_number}" if c.rule_number else "")
                + f"] {c.text}"
                for c in comp.removed_clauses
            ]
            or ["None"],
        ),
        (
            "Modified Clauses (Verified Text Diff)",
            [
                f"[{c.source_document} p.{c.page_number} -> {c.target_document} p.{c.target_page_number}"
                + (f" | {c.rule_number}" if c.rule_number else "")
                + f"] {c.text}"
                + (f" (Change: {c.change_summary})" if c.change_summary else "")
                for c in comp.modified_clauses
            ]
            or ["None"],
        ),
        (
            "Uncertain Matches",
            [
                f"[{c.source_document} p.{c.page_number} -> {c.target_document} p.{c.target_page_number}"
                + (f" | {c.rule_number}" if c.rule_number else "")
                + f"] {c.text}"
                for c in comp.uncertain_clauses
            ]
            or ["None"],
        ),
        (
            "Unrelated Content",
            [
                f"[{c.source_document} p.{c.page_number}] {c.text}"
                for c in comp.unrelated_clauses
            ]
            or ["None"],
        ),
        (
            "AI-Identified Implications",
            [f"- {imp}" for imp in comp.ai_implications] or ["None"],
        ),
    ]

    if format == "docx":
        data = export_sections_to_docx(comp.comparison_title, sections)
        return Response(
            content=data,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={
                "Content-Disposition": f'attachment; filename="comparison_{comparison_id}.docx"'
            },
        )
    data = export_sections_to_pdf(comp.comparison_title, sections)
    return Response(
        content=data,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="comparison_{comparison_id}.pdf"'
        },
    )
