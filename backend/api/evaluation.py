"""RAG Evaluation API endpoints: dataset CRUD, import/export, evaluation execution, and history."""

import csv
from io import StringIO
import json
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.api.deps import get_current_user, require_roles
from backend.database.connection import get_db
from backend.database.models import EvaluationCase, EvaluationRun, User
from backend.services.evaluation_service import (
    EvalCase,
    compare_retrieval_modes,
    create_eval_case,
    delete_eval_case,
    evaluate_end_to_end_rag,
    evaluate_retrieval_only,
    get_document_chunks_preview,
    import_eval_cases,
    list_eval_cases,
    list_eval_runs,
    update_eval_case,
)
from backend.services.export_service import export_sections_to_pdf

EVALUATION_ALLOWED_ROLES = ("developer", "administrator", "researcher")

router = APIRouter(
    prefix="/api/evaluation",
    tags=["RAG Evaluation"],
    dependencies=[Depends(require_roles(*EVALUATION_ALLOWED_ROLES))],
)


class EvalCaseInput(BaseModel):
    case_id: Optional[int] = None
    question: str = Field(..., min_length=2, max_length=1000)
    expected_answer: Optional[str] = None
    expected_pages: list[int] = Field(default_factory=list)
    expected_chunk_ids: list[int] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)
    expected_evidence: Optional[str] = None
    category: str = Field(default="factual")
    difficulty: str = Field(default="medium")
    expected_answerable: bool = True


class EvalCaseCreateRequest(BaseModel):
    document_id: int
    question: str = Field(..., min_length=2, max_length=1000)
    expected_answer: Optional[str] = None
    expected_pages: list[int] = Field(default_factory=list)
    expected_chunk_ids: list[int] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)
    expected_evidence: Optional[str] = None
    category: str = Field(default="factual")
    difficulty: str = Field(default="medium")
    expected_answerable: bool = True


class EvalCaseUpdateRequest(BaseModel):
    question: Optional[str] = Field(default=None, min_length=2, max_length=1000)
    expected_answer: Optional[str] = None
    expected_pages: Optional[list[int]] = None
    expected_chunk_ids: Optional[list[int]] = None
    expected_keywords: Optional[list[str]] = None
    expected_evidence: Optional[str] = None
    category: Optional[str] = None
    difficulty: Optional[str] = None
    expected_answerable: Optional[bool] = None


class EvalImportRequest(BaseModel):
    document_id: int
    format: str = Field(..., pattern="^(json|csv)$")
    content: str = Field(..., min_length=2)


class EvaluationRequest(BaseModel):
    document_id: int
    cases: Optional[list[EvalCaseInput]] = None
    case_ids: Optional[list[int]] = None
    top_k: int = Field(default=5, ge=1, le=20)
    use_hybrid: bool = True
    use_rerank: bool = True
    retrieval_only: bool = False
    retrieval_mode: Optional[str] = Field(default=None, pattern="^(faiss_only|bm25_only|hybrid)$")


@router.get("/cases", summary="List saved evaluation cases")
def get_cases(
    document_id: Optional[int] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict]:
    return list_eval_cases(db, current_user.id, document_id=document_id)


@router.post("/cases", status_code=status.HTTP_201_CREATED, summary="Create an evaluation case")
def add_case(
    payload: EvalCaseCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    return create_eval_case(db, current_user.id, payload.document_id, payload.model_dump())


@router.put("/cases/{case_id}", summary="Update an evaluation case")
def edit_case(
    case_id: int,
    payload: EvalCaseUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    return update_eval_case(
        db, current_user.id, case_id, payload.model_dump(exclude_unset=True)
    )


@router.delete(
    "/cases/{case_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete an evaluation case",
)
def remove_case(
    case_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> None:
    delete_eval_case(db, current_user.id, case_id)


@router.post("/cases/import", status_code=status.HTTP_201_CREATED, summary="Import evaluation dataset (JSON or CSV)")
def import_cases(
    payload: EvalImportRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict]:
    return import_eval_cases(
        db, current_user.id, payload.document_id, payload.content, payload.format
    )


@router.get("/cases/export", summary="Export evaluation dataset as JSON or CSV")
def export_cases(
    document_id: Optional[int] = Query(default=None),
    format: str = Query(default="json", pattern="^(json|csv)$"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    cases = list_eval_cases(db, current_user.id, document_id=document_id)
    if format == "json":
        return Response(
            content=json.dumps(cases, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="eval_dataset.json"'},
        )
    buf = StringIO()
    fieldnames = [
        "id",
        "document_id",
        "document_name",
        "question",
        "expected_answer",
        "expected_pages",
        "expected_chunk_ids",
        "expected_keywords",
        "expected_evidence",
        "category",
        "difficulty",
        "expected_answerable",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for c in cases:
        writer.writerow(
            {
                "id": c["id"],
                "document_id": c["document_id"],
                "document_name": c["document_name"],
                "question": c["question"],
                "expected_answer": c["expected_answer"],
                "expected_pages": ",".join(str(p) for p in c["expected_pages"]),
                "expected_chunk_ids": ",".join(str(x) for x in c["expected_chunk_ids"]),
                "expected_keywords": ";".join(c["expected_keywords"]),
                "expected_evidence": c["expected_evidence"],
                "category": c["category"],
                "difficulty": c["difficulty"],
                "expected_answerable": c["expected_answerable"],
            }
        )
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="eval_dataset.csv"'},
    )


@router.get("/chunks/{document_id}", summary="Preview document chunks and page numbers for ground-truth annotation")
def preview_chunks(
    document_id: int,
    page_number: Optional[int] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict]:
    return get_document_chunks_preview(db, current_user.id, document_id, page_number=page_number)


@router.post(
    "/run",
    summary="Run RAG retrieval or end-to-end evaluation metrics on a processed document",
)
def run_evaluation(
    payload: EvaluationRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Compute Precision@K, Recall@K, MRR, Citation Accuracy, and No-Evidence Handling."""
    eval_cases: list[EvalCase] = []

    if payload.cases:
        eval_cases = [
            EvalCase(
                case_id=c.case_id,
                question=c.question,
                expected_answer=c.expected_answer,
                expected_pages=c.expected_pages,
                expected_chunk_ids=c.expected_chunk_ids,
                expected_keywords=c.expected_keywords,
                expected_evidence=c.expected_evidence,
                category=c.category,
                difficulty=c.difficulty,
                expected_answerable=c.expected_answerable,
            )
            for c in payload.cases
        ]
    else:
        q = db.query(EvaluationCase).filter(
            EvaluationCase.user_id == current_user.id,
            EvaluationCase.document_id == payload.document_id,
        )
        if payload.case_ids:
            q = q.filter(EvaluationCase.id.in_(payload.case_ids))
        rows = q.all()
        if not rows:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No evaluation cases found for this document. Add cases in the Dataset Manager first.",
            )
        eval_cases = [
            EvalCase(
                case_id=r.id,
                question=r.question,
                expected_answer=r.expected_answer,
                expected_pages=json.loads(r.expected_pages_json or "[]"),
                expected_chunk_ids=json.loads(r.expected_chunk_ids_json or "[]"),
                expected_keywords=json.loads(r.expected_keywords_json or "[]"),
                expected_evidence=r.expected_evidence,
                category=r.category,
                difficulty=r.difficulty,
                expected_answerable=bool(r.expected_answerable),
            )
            for r in rows
        ]

    if payload.retrieval_only:
        return evaluate_retrieval_only(
            db=db,
            user_id=current_user.id,
            document_id=payload.document_id,
            cases=eval_cases,
            top_k=payload.top_k,
            use_hybrid=payload.use_hybrid,
            use_rerank=payload.use_rerank,
            retrieval_mode=payload.retrieval_mode,
        )
    return evaluate_end_to_end_rag(
        db=db,
        user_id=current_user.id,
        document_id=payload.document_id,
        cases=eval_cases,
        top_k=payload.top_k,
        use_hybrid=payload.use_hybrid,
        use_rerank=payload.use_rerank,
    )


@router.post(
    "/compare-modes",
    summary="Compare FAISS-only, BM25-only, Hybrid, and Hybrid+Rerank on identical cases",
)
def run_mode_comparison(
    payload: EvaluationRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Fairly benchmark all 4 retrieval modes on the same evaluation dataset."""
    if payload.cases:
        eval_cases = [
            EvalCase(
                case_id=c.case_id,
                question=c.question,
                expected_answer=c.expected_answer,
                expected_pages=c.expected_pages,
                expected_chunk_ids=c.expected_chunk_ids,
                expected_keywords=c.expected_keywords,
                expected_evidence=c.expected_evidence,
                category=c.category,
                difficulty=c.difficulty,
                expected_answerable=c.expected_answerable,
            )
            for c in payload.cases
        ]
    else:
        rows = (
            db.query(EvaluationCase)
            .filter(
                EvaluationCase.user_id == current_user.id,
                EvaluationCase.document_id == payload.document_id,
            )
            .all()
        )
        if not rows:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No evaluation cases found for this document.",
            )
        eval_cases = [
            EvalCase(
                case_id=r.id,
                question=r.question,
                expected_pages=json.loads(r.expected_pages_json or "[]"),
                expected_chunk_ids=json.loads(r.expected_chunk_ids_json or "[]"),
                expected_keywords=json.loads(r.expected_keywords_json or "[]"),
                expected_evidence=r.expected_evidence,
                category=r.category,
                difficulty=r.difficulty,
                expected_answerable=bool(r.expected_answerable),
            )
            for r in rows
        ]
    return compare_retrieval_modes(
        db=db,
        user_id=current_user.id,
        document_id=payload.document_id,
        cases=eval_cases,
        top_k=payload.top_k,
    )


@router.get("/history", summary="List past RAG evaluation runs")
def get_history(
    document_id: Optional[int] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict]:
    return list_eval_runs(db, current_user.id, document_id=document_id)


@router.get("/history/{run_id}/export", summary="Export an evaluation run report (JSON, CSV, PDF)")
def export_run(
    run_id: int,
    format: str = Query(default="pdf", pattern="^(json|csv|pdf)$"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    run = db.query(EvaluationRun).filter(EvaluationRun.id == run_id).first()
    if run is None:
        raise HTTPException(status_code=404, detail="Evaluation run not found.")
    if run.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Access denied.")

    metrics = json.loads(run.metrics_json or "{}")
    cases = json.loads(run.cases_result_json or "[]")

    if format == "json":
        return Response(
            content=json.dumps({"run_id": run.id, "mode": run.mode, "metrics": metrics, "cases": cases}, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="eval_run_{run_id}.json"'},
        )
    if format == "csv":
        buf = StringIO()
        keys = ["question", "category", "expected_answerable", "precision_at_k", "page_precision_at_k", "recall_at_k", "reciprocal_rank", "citation_accuracy", "grounded", "retrieved_pages", "expected_pages"]
        writer = csv.DictWriter(buf, fieldnames=keys)
        writer.writeheader()
        for c in cases:
            writer.writerow({k: c.get(k, "") for k in keys})
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="eval_run_{run_id}.csv"'},
        )

    metric_lines = [f"- {k.replace('_', ' ').title()}: {v}" for k, v in metrics.items()]
    case_lines = [
        f"Q: {c.get('question')} | Expected Pages: {c.get('expected_pages')} | Retrieved/Cited: {c.get('retrieved_pages') or c.get('cited_pages')}"
        for c in cases
    ]
    pdf_bytes = export_sections_to_pdf(
        f"DocuMind RAG Evaluation Report (Run #{run_id})",
        [("Summary Metrics", metric_lines), ("Per-Case Results", case_lines)],
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="eval_run_{run_id}.pdf"'},
    )
