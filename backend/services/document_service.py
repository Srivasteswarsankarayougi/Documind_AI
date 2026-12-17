"""Document upload, validation, secure storage, processing pipeline, and deletion."""

import hashlib
import json
import os
from pathlib import Path
import threading
import uuid

from fastapi import HTTPException, UploadFile, status
import numpy as np
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.core.logging import get_logger
from backend.database.models import Document, DocumentChunk
from backend.services.chunking_service import chunk_document
from backend.services.embedding_service import EmbeddingServiceError, embed_texts
from backend.services.extraction_service import (
    DocumentExtractionError,
    extract_document,
)
from backend.services.vector_service import VectorIndexError, build_and_save_index, delete_index

logger = get_logger("services.document")

_DOC_LOCKS_GUARD = threading.Lock()
_DOC_LOCKS: dict[int, threading.Lock] = {}


def _get_doc_lock(document_id: int) -> threading.Lock:
    with _DOC_LOCKS_GUARD:
        lock = _DOC_LOCKS.get(document_id)
        if lock is None:
            lock = threading.Lock()
            _DOC_LOCKS[document_id] = lock
        return lock


def _checkpoint_paths(document_id: int) -> tuple[Path, Path]:
    settings = get_settings()
    settings.ensure_directories()
    base = settings.faiss_index_path
    return base / f"doc_{document_id}.ckpt.npz", base / f"doc_{document_id}.ckpt.json"


def _compute_chunks_sha256(texts: list[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _clear_checkpoint(document_id: int) -> None:
    npz_path, json_path = _checkpoint_paths(document_id)
    for p in (npz_path, json_path, npz_path.with_suffix(".npz.tmp"), json_path.with_suffix(".json.tmp")):
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass


def _save_checkpoint_atomic(
    doc: Document,
    chunks_hash: str,
    chunk_count: int,
    vectors: np.ndarray,
) -> None:
    settings = get_settings()
    npz_path, json_path = _checkpoint_paths(doc.id)
    tmp_npz = npz_path.with_suffix(".npz.tmp")
    tmp_json = json_path.with_suffix(".json.tmp")

    with open(tmp_npz, "wb") as f:
        np.savez(f, vectors=vectors.astype(np.float32))
    os.replace(tmp_npz, npz_path)

    meta = {
        "document_id": doc.id,
        "file_hash": doc.file_hash,
        "embedding_model": settings.gemini_embedding_model,
        "dimension": int(vectors.shape[1]),
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "chunk_count": chunk_count,
        "chunks_sha256": chunks_hash,
        "completed_count": int(vectors.shape[0]),
    }
    tmp_json.write_text(json.dumps(meta), encoding="utf-8")
    os.replace(tmp_json, json_path)


def _load_valid_checkpoint(
    doc: Document,
    chunks_hash: str,
    chunk_count: int,
) -> np.ndarray | None:
    """Load and validate an existing embedding checkpoint, or clean up if stale/corrupted."""
    settings = get_settings()
    npz_path, json_path = _checkpoint_paths(doc.id)
    if not npz_path.exists() or not json_path.exists():
        _clear_checkpoint(doc.id)
        return None

    try:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        if (
            meta.get("document_id") != doc.id
            or meta.get("file_hash") != doc.file_hash
            or meta.get("embedding_model") != settings.gemini_embedding_model
            or meta.get("chunk_size") != settings.chunk_size
            or meta.get("chunk_overlap") != settings.chunk_overlap
            or meta.get("chunk_count") != chunk_count
            or meta.get("chunks_sha256") != chunks_hash
        ):
            logger.info("Stale embedding checkpoint for document_id=%s; resetting.", doc.id)
            _clear_checkpoint(doc.id)
            return None

        completed = int(meta.get("completed_count", 0))
        dim = int(meta.get("dimension", 0))
        if completed <= 0 or completed > chunk_count or dim <= 0:
            _clear_checkpoint(doc.id)
            return None

        with np.load(npz_path, allow_pickle=False) as data:
            vectors = np.array(data["vectors"], dtype=np.float32)

        if vectors.shape != (completed, dim):
            logger.warning("Corrupted checkpoint shape for document_id=%s; resetting.", doc.id)
            _clear_checkpoint(doc.id)
            return None

        logger.info(
            "Resuming document_id=%s from checkpoint (%d/%d chunks already embedded).",
            doc.id,
            completed,
            chunk_count,
        )
        return vectors
    except Exception as exc:
        logger.warning("Failed to load checkpoint for document_id=%s (%s); resetting.", doc.id, exc)
        _clear_checkpoint(doc.id)
        return None

ALLOWED_EXTENSIONS = {"pdf", "docx"}
ALLOWED_MIME_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/octet-stream",  # Some clients send generic MIME for valid files; magic bytes check protects us
}


def _sanitize_original_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    base = Path(filename or "document").name
    cleaned = "".join(ch for ch in base if ch.isalnum() or ch in (" ", ".", "_", "-")).strip()
    return cleaned[:200] or "document"


def _validate_magic_bytes(content: bytes, ext: str) -> bool:
    """Verify file header magic bytes match the claimed extension."""
    if ext == "pdf":
        return content.lstrip()[:5] == b"%PDF-"
    if ext == "docx":
        # DOCX is a ZIP container starting with PK\x03\x04
        return content[:4] == b"PK\x03\x04"
    return False


async def save_uploaded_document(
    db: Session,
    user_id: int,
    file: UploadFile,
) -> Document:
    """Validate, deduplicate, and securely store an uploaded PDF or DOCX file."""
    settings = get_settings()
    settings.ensure_directories()

    original_name = _sanitize_original_filename(file.filename or "document")
    ext = Path(original_name).suffix.lower().lstrip(".")

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '.{ext}'. Only PDF and DOCX files are allowed.",
        )

    if file.content_type and file.content_type.lower() not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid MIME type '{file.content_type}'. Only PDF and DOCX files are allowed.",
        )

    content = await file.read()
    file_size = len(content)

    if file_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    if file_size > settings.max_upload_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB.",
        )

    if not _validate_magic_bytes(content, ext):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File content does not match a valid {ext.upper()} document.",
        )

    file_hash = hashlib.sha256(content).hexdigest()
    duplicate = (
        db.query(Document)
        .filter(Document.user_id == user_id, Document.file_hash == file_hash)
        .first()
    )
    if duplicate:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Duplicate document detected: '{duplicate.original_filename}' has identical content (document id={duplicate.id}).",
        )

    unique_name = f"u{user_id}_{uuid.uuid4().hex}.{ext}"
    target_path = (settings.upload_path / unique_name).resolve()

    # Path traversal guard
    if settings.upload_path not in target_path.parents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid storage path.",
        )

    target_path.write_bytes(content)

    doc = Document(
        user_id=user_id,
        filename=unique_name,
        original_filename=original_name,
        file_type=ext,
        file_size=file_size,
        file_hash=file_hash,
        storage_path=str(target_path),
        processing_status="pending",
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    logger.info(
        "Stored uploaded document id=%s user_id=%s name=%s size=%d",
        doc.id,
        user_id,
        original_name,
        file_size,
    )
    return doc


def process_document_pipeline(db: Session, document_id: int) -> Document:
    """Run extraction, chunking, checkpointed embedding, and atomic FAISS indexing."""
    lock = _get_doc_lock(document_id)
    if not lock.acquire(blocking=False):
        logger.info("Document id=%s is already being processed concurrently; skipping duplicate.", document_id)
        doc = db.query(Document).filter(Document.id == document_id).first()
        if doc is None:
            raise ValueError(f"Document {document_id} not found")
        return doc

    try:
        return _process_document_locked(db, document_id)
    finally:
        lock.release()


def _process_document_locked(db: Session, document_id: int) -> Document:
    doc = db.query(Document).filter(Document.id == document_id).first()
    if doc is None:
        raise ValueError(f"Document {document_id} not found")

    if doc.processing_status == "processed" and doc.chunk_count > 0:
        logger.info("Document id=%s already processed; skipping.", doc.id)
        return doc

    doc.processing_status = "processing"
    doc.error_message = None
    db.commit()

    try:
        extracted = extract_document(Path(doc.storage_path), doc.file_type)
        chunks = chunk_document(extracted, document_id=doc.id)
        if not chunks:
            raise DocumentExtractionError(
                "No text chunks could be created from the document."
            )

        texts = [ch.text for ch in chunks]
        chunks_hash = _compute_chunks_sha256(texts)

        # Clear any partial chunks from a prior failed attempt
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).delete()
        db.flush()

        chunk_models: list[DocumentChunk] = []
        for ch in chunks:
            model = DocumentChunk(
                document_id=doc.id,
                chunk_index=ch.chunk_index,
                page_number=ch.page_number,
                chunk_text=ch.text,
                chunk_metadata=json.dumps(ch.metadata),
            )
            db.add(model)
            chunk_models.append(model)

        db.flush()  # Assign primary keys to chunk_models

        # Check for valid per-batch embedding checkpoint
        prior_vectors = _load_valid_checkpoint(doc, chunks_hash, len(chunk_models))
        completed_count = int(prior_vectors.shape[0]) if prior_vectors is not None else 0

        if completed_count >= len(texts):
            embeddings = prior_vectors  # All batches already embedded in checkpoint!
        else:
            accumulated: list[np.ndarray] = [prior_vectors] if prior_vectors is not None else []

            def _on_batch(_batch_end: int, batch_vecs: np.ndarray) -> None:
                accumulated.append(batch_vecs)
                merged = np.vstack(accumulated) if len(accumulated) > 1 else accumulated[0]
                _save_checkpoint_atomic(doc, chunks_hash, len(chunk_models), merged)

            try:
                new_vecs = embed_texts(texts[completed_count:], on_batch_complete=_on_batch)
            except TypeError:
                new_vecs = embed_texts(texts[completed_count:])
            if accumulated:
                embeddings = np.vstack(accumulated) if len(accumulated) > 1 else accumulated[0]
            elif prior_vectors is not None:
                embeddings = np.vstack([prior_vectors, new_vecs])
            else:
                embeddings = new_vecs

        chunk_records = [
            {
                "chunk_id": c.id,
                "chunk_index": c.chunk_index,
                "document_id": doc.id,
                "document_name": doc.original_filename,
                "page_number": c.page_number,
                "section_heading": json.loads(c.chunk_metadata or "{}").get("section_heading"),
                "has_table": json.loads(c.chunk_metadata or "{}").get("has_table", False),
                "text": c.chunk_text,
            }
            for c in chunk_models
        ]
        build_and_save_index(doc.id, embeddings, chunk_records)
        _clear_checkpoint(doc.id)

        doc.page_count = extracted.page_count
        doc.chunk_count = len(chunk_models)
        doc.ocr_used = 1 if extracted.metadata.get("ocr_used") else 0
        doc.table_count = int(extracted.metadata.get("table_count", 0))
        doc.processing_status = "processed"
        doc.error_message = None
        db.commit()
        db.refresh(doc)
        logger.info(
            "Successfully processed document id=%s pages=%d chunks=%d",
            doc.id,
            doc.page_count,
            doc.chunk_count,
        )
        return doc

    except (DocumentExtractionError, EmbeddingServiceError, VectorIndexError) as exc:
        db.rollback()
        doc = db.query(Document).filter(Document.id == document_id).first()
        if doc:
            doc.processing_status = "failed"
            doc.error_message = str(exc)
            db.commit()
            db.refresh(doc)
        logger.warning("Document processing failed for id=%s: %s", document_id, exc)
        return doc  # type: ignore[return-value]
    except Exception as exc:
        db.rollback()
        doc = db.query(Document).filter(Document.id == document_id).first()
        if doc:
            doc.processing_status = "failed"
            doc.error_message = f"Unexpected processing error: {exc}"
            db.commit()
            db.refresh(doc)
        logger.exception("Unexpected error processing document id=%s", document_id)
        return doc  # type: ignore[return-value]


def get_user_document(db: Session, user_id: int, document_id: int) -> Document:
    """Fetch a document verifying ownership, raising 404/403 appropriately."""
    doc = db.query(Document).filter(Document.id == document_id).first()
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    if doc.user_id != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this document.",
        )
    return doc


def delete_user_document(db: Session, user_id: int, document_id: int) -> None:
    """Delete a user's document, its stored file, FAISS index, and DB records."""
    doc = get_user_document(db, user_id, document_id)

    file_path = Path(doc.storage_path)
    if file_path.exists():
        try:
            file_path.unlink()
        except OSError as exc:
            logger.warning("Failed to delete file %s: %s", file_path, exc)

    delete_index(doc.id)
    db.delete(doc)
    db.commit()
    logger.info("Deleted document id=%s for user_id=%s", document_id, user_id)
