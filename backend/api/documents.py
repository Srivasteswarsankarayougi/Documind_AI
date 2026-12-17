"""Document upload, listing, processing status, summarization, search, and export endpoints."""

import base64
from pathlib import Path
from typing import Optional

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import Response
import pymupdf
from sqlalchemy.orm import Session, defer

from backend.api.deps import get_current_user
from backend.database.connection import SessionLocal, get_db
from backend.database.models import Document, DocumentChunk, User
from backend.database.schemas import (
    DocumentListResponse,
    DocumentResponse,
    DocumentSearchResponse,
    DocumentStatusResponse,
    DocumentSummaryResponse,
    SummarizeRequest,
)
from backend.services.document_service import (
    delete_user_document,
    get_user_document,
    process_document_pipeline,
    save_uploaded_document,
)
from backend.services.export_service import (
    export_sections_to_docx,
    export_sections_to_pdf,
)
from backend.services.rag_service import search_user_documents
from backend.services.summary_service import generate_document_summary

router = APIRouter(prefix="/api/documents", tags=["Documents"])


def _run_background_processing(document_id: int) -> None:
    """Execute document processing in a dedicated DB session."""
    db = SessionLocal()
    try:
        process_document_pipeline(db, document_id)
    finally:
        db.close()


@router.post(
    "/upload",
    response_model=list[DocumentResponse],
    status_code=status.HTTP_201_CREATED,
    summary="Upload one or more PDF/DOCX documents",
)
async def upload_documents(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    sync: bool = Query(default=False, description="Process synchronously before returning"),
    category: str = Query(default="General", max_length=64),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[DocumentResponse]:
    """Validate, store, and queue (or synchronously run) processing for uploaded documents."""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files were provided.",
        )

    created_docs: list[Document] = []
    for file in files:
        doc = await save_uploaded_document(db, current_user.id, file)
        doc.category = category or "General"
        db.commit()
        db.refresh(doc)
        if sync:
            doc = process_document_pipeline(db, doc.id)
        else:
            background_tasks.add_task(_run_background_processing, doc.id)
        created_docs.append(doc)

    return [DocumentResponse.model_validate(d) for d in created_docs]


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List uploaded documents for current user",
)
def list_documents(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentListResponse:
    """Return paginated documents belonging to the authenticated user."""
    query = (
        db.query(Document)
        .options(defer(Document.summary_cache), defer(Document.insights_cache))
        .filter(Document.user_id == current_user.id)
    )
    total = query.count()
    items = (
        query.order_by(Document.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return DocumentListResponse(
        items=[DocumentResponse.model_validate(d) for d in items],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get(
    "/search",
    response_model=DocumentSearchResponse,
    summary="Hybrid semantic + keyword search across all processed user documents",
)
def search_documents(
    q: str = Query(..., min_length=2, max_length=500),
    top_k: int = Query(default=8, ge=1, le=25),
    file_type: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    use_hybrid: bool = Query(default=True),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentSearchResponse:
    """Search across all authorized processed documents using hybrid FAISS + BM25 retrieval."""
    results = search_user_documents(
        db,
        current_user.id,
        q,
        top_k=top_k,
        file_type=file_type,
        category=category,
        use_hybrid=use_hybrid,
    )
    return DocumentSearchResponse(query=q, results=results)


@router.get(
    "/{document_id}/page/{page_number}",
    summary="View a specific document page with optional highlighted excerpt",
)
def get_document_page_view(
    document_id: int,
    page_number: int,
    highlight: Optional[str] = Query(default=None, max_length=300),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Return extracted text and (for PDFs) a rendered base64 PNG page with highlighted evidence."""
    doc = get_user_document(db, current_user.id, document_id)
    if page_number < 1:
        raise HTTPException(status_code=400, detail="Page number must be >= 1.")

    chunks = (
        db.query(DocumentChunk)
        .filter(
            DocumentChunk.document_id == doc.id,
            DocumentChunk.page_number == page_number,
        )
        .order_by(DocumentChunk.chunk_index.asc())
        .all()
    )
    page_text = "\n\n".join(c.chunk_text for c in chunks)

    image_base64: Optional[str] = None
    highlight_matched = False

    if doc.file_type.lower() == "pdf" and Path(doc.storage_path).exists():
        try:
            pdf = pymupdf.open(doc.storage_path)
            if 1 <= page_number <= len(pdf):
                page = pdf[page_number - 1]
                if highlight:
                    snippet = " ".join(highlight.split())[:120]
                    for probe in (snippet, snippet[:60]):
                        if len(probe) >= 6:
                            rects = page.search_for(probe)
                            if rects:
                                for r in rects:
                                    page.add_highlight_annot(r)
                                highlight_matched = True
                                break
                pix = page.get_pixmap(dpi=140)
                image_base64 = base64.b64encode(pix.tobytes("png")).decode("ascii")
            pdf.close()
        except Exception:
            image_base64 = None

    return {
        "document_id": doc.id,
        "document_name": doc.original_filename,
        "file_type": doc.file_type,
        "page_number": page_number,
        "page_count": doc.page_count,
        "page_text": page_text,
        "image_base64": image_base64,
        "highlight_matched": highlight_matched,
    }


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    summary="Get document metadata",
)
def get_document(
    document_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentResponse:
    """Fetch metadata for a single user-owned document."""
    doc = get_user_document(db, current_user.id, document_id)
    return DocumentResponse.model_validate(doc)


@router.get(
    "/{document_id}/status",
    response_model=DocumentStatusResponse,
    summary="Get document processing status",
)
def get_document_status(
    document_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentStatusResponse:
    """Return current processing status for a user-owned document."""
    doc = get_user_document(db, current_user.id, document_id)
    return DocumentStatusResponse(
        id=doc.id,
        original_filename=doc.original_filename,
        processing_status=doc.processing_status,
        error_message=doc.error_message,
        page_count=doc.page_count,
        chunk_count=doc.chunk_count,
        ocr_used=bool(doc.ocr_used),
        table_count=doc.table_count,
    )


@router.post(
    "/{document_id}/process",
    response_model=DocumentResponse,
    summary="Trigger or retry document processing",
)
def reprocess_document(
    document_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentResponse:
    """Synchronously run the document processing pipeline for a user-owned document."""
    doc = get_user_document(db, current_user.id, document_id)
    updated = process_document_pipeline(db, doc.id)
    return DocumentResponse.model_validate(updated)


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document and its vector index",
)
def delete_document(
    document_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    """Delete a user-owned document, stored file, FAISS index, and DB records."""
    delete_user_document(db, current_user.id, document_id)


@router.post(
    "/{document_id}/summarize",
    response_model=DocumentSummaryResponse,
    summary="Generate multi-level grounded document summary",
)
def summarize_document(
    document_id: int,
    payload: Optional[SummarizeRequest] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentSummaryResponse:
    """Generate or retrieve cached multi-level summary for a processed document."""
    force_refresh = payload.force_refresh if payload else False
    return generate_document_summary(
        db, current_user.id, document_id, force_refresh=force_refresh
    )


@router.get(
    "/{document_id}/export/summary",
    summary="Export document summary as PDF or DOCX",
)
def export_summary(
    document_id: int,
    format: str = Query(default="pdf", pattern="^(pdf|docx)$"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    """Export the document summary to PDF or DOCX."""
    summary = generate_document_summary(db, current_user.id, document_id)
    sections: list[tuple[str, list[str]]] = [
        ("Short Summary", [summary.short_summary]),
        ("Detailed Summary", [summary.detailed_summary]),
        ("Key Points", [f"- {p}" for p in summary.key_points] or ["None"]),
        (
            "Important Dates & Entities",
            [f"- {d}" for d in summary.important_dates_and_entities] or ["None"],
        ),
        ("Important Findings", [f"- {f}" for f in summary.important_findings] or ["None"]),
        ("Action Items", [f"- {a}" for a in summary.action_items] or ["None"]),
    ]
    if summary.section_wise_summary:
        sec_lines = [
            f"{s.section_title} ({s.page_range or 'N/A'}): {s.summary}"
            for s in summary.section_wise_summary
        ]
        sections.insert(2, ("Section-Wise Summary", sec_lines))

    title = f"DocuMind Summary: {summary.document_name}"
    if format == "docx":
        data = export_sections_to_docx(title, sections)
        return Response(
            content=data,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={
                "Content-Disposition": f'attachment; filename="summary_{document_id}.docx"'
            },
        )
    data = export_sections_to_pdf(title, sections)
    return Response(
        content=data,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="summary_{document_id}.pdf"'
        },
    )
