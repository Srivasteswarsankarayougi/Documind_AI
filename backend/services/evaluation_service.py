"""RAG Evaluation Service: dataset management, mathematically sound metrics, and run history."""

import csv
from dataclasses import dataclass, field
from io import StringIO
import json
import re
from typing import Any, Optional

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from backend.database.models import Document, DocumentChunk, EvaluationCase, EvaluationRun
from backend.services.document_service import get_user_document
from backend.services.embedding_service import embed_query
from backend.services.hybrid_search_service import hybrid_retrieve, tokenize
from backend.services.rag_service import ask_document_question

VALID_CATEGORIES = {
    "factual",
    "conceptual",
    "summary",
    "multi_page",
    "comparative",
    "unanswerable",
}
VALID_DIFFICULTIES = {"easy", "medium", "hard"}


@dataclass
class EvalCase:
    """Single RAG evaluation test case."""

    question: str
    expected_pages: list[int] = field(default_factory=list)
    expected_chunk_ids: list[int] = field(default_factory=list)
    expected_keywords: list[str] = field(default_factory=list)
    expected_answer: Optional[str] = None
    expected_evidence: Optional[str] = None
    category: str = "factual"
    difficulty: str = "medium"
    expected_answerable: bool = True
    case_id: Optional[int] = None


def _evidence_matches(chunk_text: str, expected_evidence: str) -> bool:
    norm_chunk = " ".join(chunk_text.lower().split())
    norm_ev = " ".join(expected_evidence.lower().split())
    if not norm_ev:
        return False
    if norm_ev in norm_chunk:
        return True
    ev_tokens = set(tokenize(norm_ev))
    if not ev_tokens:
        return False
    ch_tokens = set(tokenize(norm_chunk))
    return (len(ev_tokens & ch_tokens) / len(ev_tokens)) >= 0.55


def _is_chunk_relevant(chunk: dict[str, Any], case: EvalCase) -> bool:
    if case.expected_chunk_ids and int(chunk["chunk_id"]) in case.expected_chunk_ids:
        return True
    if case.expected_pages and int(chunk["page_number"]) in case.expected_pages:
        return True
    if case.expected_keywords:
        lower = chunk["text"].lower()
        if any(kw.lower() in lower for kw in case.expected_keywords):
            return True
    if case.expected_evidence and _evidence_matches(chunk["text"], case.expected_evidence):
        return True
    return False


def _serialize_case(row: EvaluationCase, doc_name: str) -> dict[str, Any]:
    return {
        "id": row.id,
        "document_id": row.document_id,
        "document_name": doc_name,
        "question": row.question,
        "expected_answer": row.expected_answer or "",
        "expected_pages": json.loads(row.expected_pages_json or "[]"),
        "expected_chunk_ids": json.loads(row.expected_chunk_ids_json or "[]"),
        "expected_keywords": json.loads(row.expected_keywords_json or "[]"),
        "expected_evidence": row.expected_evidence or "",
        "category": row.category,
        "difficulty": row.difficulty,
        "expected_answerable": bool(row.expected_answerable),
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }


def list_eval_cases(
    db: Session,
    user_id: int,
    document_id: Optional[int] = None,
) -> list[dict[str, Any]]:
    """List saved evaluation cases owned by the user."""
    query = db.query(EvaluationCase).filter(EvaluationCase.user_id == user_id)
    if document_id is not None:
        get_user_document(db, user_id, document_id)
        query = query.filter(EvaluationCase.document_id == document_id)

    rows = query.order_by(EvaluationCase.created_at.desc()).all()
    doc_ids = {r.document_id for r in rows}
    doc_names = (
        {
            d.id: d.original_filename
            for d in db.query(Document).filter(Document.id.in_(doc_ids)).all()
        }
        if doc_ids
        else {}
    )
    return [_serialize_case(r, doc_names.get(r.document_id, f"Doc #{r.document_id}")) for r in rows]


def create_eval_case(
    db: Session,
    user_id: int,
    document_id: int,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Create and persist a ground-truth evaluation case."""
    doc = get_user_document(db, user_id, document_id)
    category = str(payload.get("category", "factual")).lower()
    if category not in VALID_CATEGORIES:
        category = "factual"
    difficulty = str(payload.get("difficulty", "medium")).lower()
    if difficulty not in VALID_DIFFICULTIES:
        difficulty = "medium"

    expected_answerable = bool(payload.get("expected_answerable", category != "unanswerable"))
    if category == "unanswerable":
        expected_answerable = False

    row = EvaluationCase(
        user_id=user_id,
        document_id=doc.id,
        question=str(payload["question"]).strip(),
        expected_answer=(payload.get("expected_answer") or "").strip() or None,
        expected_pages_json=json.dumps([int(p) for p in (payload.get("expected_pages") or [])]),
        expected_chunk_ids_json=json.dumps([int(c) for c in (payload.get("expected_chunk_ids") or [])]),
        expected_keywords_json=json.dumps([str(k).strip() for k in (payload.get("expected_keywords") or []) if str(k).strip()]),
        expected_evidence=(payload.get("expected_evidence") or "").strip() or None,
        category=category,
        difficulty=difficulty,
        expected_answerable=1 if expected_answerable else 0,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return _serialize_case(row, doc.original_filename)


def update_eval_case(
    db: Session,
    user_id: int,
    case_id: int,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Edit an existing evaluation case."""
    row = db.query(EvaluationCase).filter(EvaluationCase.id == case_id).first()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evaluation case not found.")
    if row.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")

    doc = get_user_document(db, user_id, row.document_id)
    if "question" in payload and payload["question"]:
        row.question = str(payload["question"]).strip()
    if "expected_answer" in payload:
        row.expected_answer = (payload["expected_answer"] or "").strip() or None
    if "expected_pages" in payload and payload["expected_pages"] is not None:
        row.expected_pages_json = json.dumps([int(p) for p in payload["expected_pages"]])
    if "expected_chunk_ids" in payload and payload["expected_chunk_ids"] is not None:
        row.expected_chunk_ids_json = json.dumps([int(c) for c in payload["expected_chunk_ids"]])
    if "expected_keywords" in payload and payload["expected_keywords"] is not None:
        row.expected_keywords_json = json.dumps([str(k).strip() for k in payload["expected_keywords"] if str(k).strip()])
    if "expected_evidence" in payload:
        row.expected_evidence = (payload["expected_evidence"] or "").strip() or None
    if "category" in payload and payload["category"] in VALID_CATEGORIES:
        row.category = payload["category"]
    if "difficulty" in payload and payload["difficulty"] in VALID_DIFFICULTIES:
        row.difficulty = payload["difficulty"]
    if "expected_answerable" in payload and payload["expected_answerable"] is not None:
        row.expected_answerable = 1 if payload["expected_answerable"] else 0

    db.commit()
    db.refresh(row)
    return _serialize_case(row, doc.original_filename)


def delete_eval_case(db: Session, user_id: int, case_id: int) -> None:
    """Delete a saved evaluation case."""
    row = db.query(EvaluationCase).filter(EvaluationCase.id == case_id).first()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evaluation case not found.")
    if row.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
    db.delete(row)
    db.commit()


def import_eval_cases(
    db: Session,
    user_id: int,
    document_id: int,
    raw_content: str,
    fmt: str,
) -> list[dict[str, Any]]:
    """Import evaluation cases from JSON or CSV text."""
    get_user_document(db, user_id, document_id)
    created: list[dict[str, Any]] = []

    if fmt == "json":
        try:
            items = json.loads(raw_content)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(items, list):
            raise HTTPException(status_code=400, detail="JSON dataset must be a list of case objects.")
        for item in items:
            if isinstance(item, dict) and item.get("question"):
                created.append(create_eval_case(db, user_id, document_id, item))
        return created

    if fmt == "csv":
        reader = csv.DictReader(StringIO(raw_content))
        for row in reader:
            q = (row.get("question") or "").strip()
            if not q:
                continue
            pages_raw = row.get("expected_pages") or ""
            pages = [int(x) for x in re.findall(r"\d+", pages_raw)]
            chunks_raw = row.get("expected_chunk_ids") or ""
            chunk_ids = [int(x) for x in re.findall(r"\d+", chunks_raw)]
            kw_raw = row.get("expected_keywords") or ""
            keywords = [k.strip() for k in kw_raw.split(";") if k.strip()] if ";" in kw_raw else [k.strip() for k in kw_raw.split(",") if k.strip()]
            ans_flag = str(row.get("expected_answerable", "true")).strip().lower() not in ("false", "0", "no")
            created.append(
                create_eval_case(
                    db,
                    user_id,
                    document_id,
                    {
                        "question": q,
                        "expected_answer": row.get("expected_answer") or "",
                        "expected_pages": pages,
                        "expected_chunk_ids": chunk_ids,
                        "expected_keywords": keywords,
                        "expected_evidence": row.get("expected_evidence") or "",
                        "category": (row.get("category") or "factual").strip().lower(),
                        "difficulty": (row.get("difficulty") or "medium").strip().lower(),
                        "expected_answerable": ans_flag,
                    },
                )
            )
        return created

    raise HTTPException(status_code=400, detail="Format must be 'json' or 'csv'.")


def _save_eval_run(
    db: Session,
    user_id: int,
    document_id: int,
    mode: str,
    top_k: int,
    use_hybrid: bool,
    use_rerank: bool,
    metrics: dict[str, Any],
    cases_result: list[dict[str, Any]],
) -> int:
    run = EvaluationRun(
        user_id=user_id,
        document_id=document_id,
        mode=mode,
        top_k=top_k,
        use_hybrid=1 if use_hybrid else 0,
        use_rerank=1 if use_rerank else 0,
        metrics_json=json.dumps(metrics),
        cases_result_json=json.dumps(cases_result),
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run.id


def evaluate_retrieval_only(
    db: Session,
    user_id: int,
    document_id: int,
    cases: list[EvalCase],
    top_k: int = 5,
    use_hybrid: bool = True,
    use_rerank: bool = True,
    save_run: bool = True,
    retrieval_mode: Optional[str] = None,
    precomputed_query_vectors: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Evaluate retrieval metrics (Chunk/Page Precision@K, Recall@K, MRR, Hit Rate@K)."""
    doc = get_user_document(db, user_id, document_id)
    active_mode = (retrieval_mode or ("hybrid" if use_hybrid else "faiss_only")).lower()
    per_case: list[dict[str, Any]] = []
    chunk_precisions: list[float] = []
    page_precisions: list[float] = []
    recalls: list[float] = []
    rrs: list[float] = []
    hits_at_k: list[float] = []
    unanswerable_count = 0

    for case in cases:
        if not case.expected_answerable:
            unanswerable_count += 1
            per_case.append(
                {
                    "case_id": case.case_id,
                    "question": case.question,
                    "category": case.category,
                    "expected_answerable": False,
                    "note": "Unanswerable case skipped in retrieval-only mode (requires LLM no-evidence check).",
                    "retrieved_pages": [],
                    "expected_pages": [],
                }
            )
            continue

        if active_mode == "bm25_only":
            q_vec = None
        elif precomputed_query_vectors is not None and case.question in precomputed_query_vectors:
            q_vec = precomputed_query_vectors[case.question]
        else:
            q_vec = embed_query(case.question)
        hits = hybrid_retrieve(
            db=db,
            documents=[doc],
            query=case.question,
            query_vector=q_vec,
            top_k=top_k,
            use_hybrid=use_hybrid,
            use_rerank=use_rerank,
            retrieval_mode=active_mode,
        )
        rel_flags = [_is_chunk_relevant(h, case) for h in hits]
        rel_count = sum(1 for f in rel_flags if f)

        # Chunk-level Precision@K
        chunk_p = rel_count / max(len(hits), 1) if hits else 0.0

        # Page-level Precision@K (deduplicated pages so multiple chunks from same page don't skew)
        unique_retrieved_pages = list(dict.fromkeys(int(h["page_number"]) for h in hits))
        matched_pages = {int(h["page_number"]) for h, f in zip(hits, rel_flags) if f}
        page_p = (
            len(matched_pages) / len(unique_retrieved_pages)
            if unique_retrieved_pages
            else 0.0
        )

        # Recall@K
        matched_chunk_ids = {int(h["chunk_id"]) for h, f in zip(hits, rel_flags) if f}
        if case.expected_chunk_ids:
            r_at_k = len(matched_chunk_ids & set(case.expected_chunk_ids)) / len(
                set(case.expected_chunk_ids)
            )
        elif case.expected_pages:
            r_at_k = len(matched_pages & set(case.expected_pages)) / len(
                set(case.expected_pages)
            )
        else:
            r_at_k = 1.0 if rel_count > 0 else 0.0

        # Reciprocal Rank
        rr = 0.0
        for rank, f in enumerate(rel_flags, start=1):
            if f:
                rr = 1.0 / rank
                break

        hit_flag = 1.0 if rel_count > 0 else 0.0

        chunk_precisions.append(chunk_p)
        page_precisions.append(page_p)
        recalls.append(r_at_k)
        rrs.append(rr)
        hits_at_k.append(hit_flag)

        per_case.append(
            {
                "case_id": case.case_id,
                "question": case.question,
                "category": case.category,
                "expected_answerable": True,
                "precision_at_k": round(chunk_p, 4),
                "page_precision_at_k": round(page_p, 4),
                "recall_at_k": round(r_at_k, 4),
                "reciprocal_rank": round(rr, 4),
                "hit_at_k": bool(hit_flag),
                "retrieved_pages": [int(h["page_number"]) for h in hits],
                "unique_retrieved_pages": unique_retrieved_pages,
                "expected_pages": case.expected_pages,
                "retrieved_chunks": [
                    {
                        "chunk_id": int(h["chunk_id"]),
                        "page_number": int(h["page_number"]),
                        "score": round(float(h.get("rerank_score", h.get("score", 0.0))), 4),
                        "relevant": f,
                        "text_preview": h["text"][:220],
                    }
                    for h, f in zip(hits, rel_flags)
                ],
            }
        )

    n = max(len(chunk_precisions), 1)
    metrics = {
        "precision_at_k": round(sum(chunk_precisions) / n, 4),
        "page_precision_at_k": round(sum(page_precisions) / n, 4),
        "recall_at_k": round(sum(recalls) / n, 4),
        "mean_reciprocal_rank": round(sum(rrs) / n, 4),
        "hit_rate_at_k": round(sum(hits_at_k) / n, 4),
        "evaluated_cases": len(chunk_precisions),
        "unanswerable_skipped": unanswerable_count,
    }
    run_id = (
        _save_eval_run(
            db, user_id, doc.id, "retrieval_only", top_k, use_hybrid, use_rerank, metrics, per_case
        )
        if save_run
        else None
    )
    return {
        "run_id": run_id,
        "document_id": doc.id,
        "document_name": doc.original_filename,
        "mode": f"retrieval_only:{active_mode}",
        "top_k": top_k,
        "use_hybrid": use_hybrid,
        "use_rerank": use_rerank,
        "metrics": metrics,
        "cases": per_case,
    }


def compare_retrieval_modes(
    db: Session,
    user_id: int,
    document_id: int,
    cases: list[EvalCase],
    top_k: int = 5,
) -> dict[str, Any]:
    """Compare FAISS-only, BM25-only, Hybrid, and Hybrid+Rerank using single-pass query embeddings."""
    query_vectors: dict[str, Any] = {}
    for case in cases:
        if case.expected_answerable and case.question not in query_vectors:
            query_vectors[case.question] = embed_query(case.question)

    configs = [
        ("faiss_only", "faiss_only", False),
        ("bm25_only", "bm25_only", False),
        ("hybrid", "hybrid", False),
        ("hybrid_rerank", "hybrid", True),
    ]
    comparison: dict[str, Any] = {}
    for label, r_mode, rerank_flag in configs:
        res = evaluate_retrieval_only(
            db=db,
            user_id=user_id,
            document_id=document_id,
            cases=cases,
            top_k=top_k,
            use_hybrid=(r_mode == "hybrid"),
            use_rerank=rerank_flag,
            save_run=False,
            retrieval_mode=r_mode,
            precomputed_query_vectors=query_vectors,
        )
        comparison[label] = res["metrics"]

    return {
        "document_id": document_id,
        "top_k": top_k,
        "modes": comparison,
    }


def evaluate_end_to_end_rag(
    db: Session,
    user_id: int,
    document_id: int,
    cases: list[EvalCase],
    top_k: int = 5,
    use_hybrid: bool = True,
    use_rerank: bool = True,
    save_run: bool = True,
) -> dict[str, Any]:
    """Evaluate full RAG pipeline: retrieval, citation accuracy, faithfulness, and no-evidence handling."""
    doc = get_user_document(db, user_id, document_id)
    results: list[dict[str, Any]] = []
    cit_accs: list[float] = []
    no_ev_scores: list[float] = []
    faithful_scores: list[float] = []

    for case in cases:
        resp = ask_document_question(
            db=db,
            user_id=user_id,
            question=case.question,
            document_id=doc.id,
            mode="single",
            top_k=top_k,
            use_hybrid=use_hybrid,
            use_rerank=use_rerank,
        )
        cited_pages = [c.page_number for c in resp.citations]
        if case.expected_answerable:
            if resp.citations and case.expected_pages:
                valid = sum(1 for p in cited_pages if p in case.expected_pages)
                cit_acc = valid / len(resp.citations)
            elif resp.citations:
                cit_acc = 1.0
            else:
                cit_acc = 0.0
            cit_accs.append(cit_acc)

            kw_ok = True
            if case.expected_keywords:
                ans_lower = resp.answer.lower()
                kw_ok = any(kw.lower() in ans_lower for kw in case.expected_keywords)
            faithful = 1.0 if (resp.sufficient_evidence and resp.citations and kw_ok) else 0.0
            faithful_scores.append(faithful)
        else:
            no_ev_ok = 1.0 if (not resp.sufficient_evidence and len(resp.citations) == 0) else 0.0
            no_ev_scores.append(no_ev_ok)
            cit_acc = no_ev_ok
            faithful = no_ev_ok

        results.append(
            {
                "case_id": case.case_id,
                "question": case.question,
                "category": case.category,
                "expected_answerable": case.expected_answerable,
                "sufficient_evidence": resp.sufficient_evidence,
                "cited_pages": cited_pages,
                "expected_pages": case.expected_pages,
                "citation_accuracy": round(cit_acc, 4),
                "grounded": bool(faithful),
                "answer_preview": resp.answer[:300],
            }
        )

    metrics = {
        "citation_accuracy": round(sum(cit_accs) / max(len(cit_accs), 1), 4) if cit_accs else None,
        "faithfulness_rate": round(sum(faithful_scores) / max(len(faithful_scores), 1), 4) if faithful_scores else None,
        "no_evidence_handling_accuracy": round(
            sum(no_ev_scores) / max(len(no_ev_scores), 1), 4
        )
        if no_ev_scores
        else None,
        "total_cases": len(cases),
    }
    run_id = (
        _save_eval_run(
            db, user_id, doc.id, "end_to_end", top_k, use_hybrid, use_rerank, metrics, results
        )
        if save_run
        else None
    )
    return {
        "run_id": run_id,
        "document_id": doc.id,
        "document_name": doc.original_filename,
        "mode": "end_to_end",
        "top_k": top_k,
        "use_hybrid": use_hybrid,
        "use_rerank": use_rerank,
        "metrics": metrics,
        "cases": results,
    }


def list_eval_runs(
    db: Session,
    user_id: int,
    document_id: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Return past evaluation runs owned by the user."""
    query = db.query(EvaluationRun).filter(EvaluationRun.user_id == user_id)
    if document_id is not None:
        get_user_document(db, user_id, document_id)
        query = query.filter(EvaluationRun.document_id == document_id)
    rows = query.order_by(EvaluationRun.created_at.desc()).limit(50).all()
    doc_ids = {r.document_id for r in rows}
    doc_names = (
        {
            d.id: d.original_filename
            for d in db.query(Document).filter(Document.id.in_(doc_ids)).all()
        }
        if doc_ids
        else {}
    )
    return [
        {
            "run_id": r.id,
            "document_id": r.document_id,
            "document_name": doc_names.get(r.document_id, f"Doc #{r.document_id}"),
            "mode": r.mode,
            "top_k": r.top_k,
            "use_hybrid": bool(r.use_hybrid),
            "use_rerank": bool(r.use_rerank),
            "metrics": json.loads(r.metrics_json or "{}"),
            "cases": json.loads(r.cases_result_json or "[]"),
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


def get_document_chunks_preview(
    db: Session,
    user_id: int,
    document_id: int,
    page_number: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Return chunk IDs, page numbers, and previews to help users annotate ground truth."""
    doc = get_user_document(db, user_id, document_id)
    q = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id)
    if page_number is not None:
        q = q.filter(DocumentChunk.page_number == page_number)
    chunks = q.order_by(DocumentChunk.chunk_index.asc()).limit(100).all()
    return [
        {
            "chunk_id": c.id,
            "chunk_index": c.chunk_index,
            "page_number": c.page_number,
            "text_preview": c.chunk_text[:260],
        }
        for c in chunks
    ]
