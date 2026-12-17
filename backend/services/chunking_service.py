"""Page-aware and paragraph/section-aware text chunking service preserving source metadata."""

from dataclasses import dataclass, field
import re
from typing import Any, Optional

from backend.core.config import get_settings
from backend.services.extraction_service import ExtractedDocument


@dataclass
class TextChunk:
    """A single text chunk with preserved document/page/section metadata."""

    chunk_index: int
    page_number: int
    text: str
    document_id: Optional[int] = None
    section_heading: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _split_long_paragraph(para: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split a single oversized paragraph on sentence or word boundaries."""
    cleaned = para.strip()
    if len(cleaned) <= chunk_size:
        return [cleaned] if cleaned else []

    pieces: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            split_pos = -1
            for sep in ("\n", ". ", "! ", "? ", "; ", " "):
                pos = cleaned.rfind(sep, start + max(1, chunk_size // 3), end)
                if pos != -1:
                    split_pos = pos + len(sep)
                    break
            if split_pos != -1 and split_pos > start:
                end = split_pos

        piece = cleaned[start:end].strip()
        if piece:
            pieces.append(piece)

        if end >= text_len:
            break

        next_start = end - chunk_overlap
        if next_start <= start:
            next_start = end
        start = next_start

    return pieces


def _split_text_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Assemble chunks along paragraph and table boundaries before falling back to sentence splits."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    # Split into logical paragraphs while keeping [TABLE ...] blocks intact
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for para in paragraphs:
        if len(para) > chunk_size:
            if current_parts:
                chunks.append("\n\n".join(current_parts))
                current_parts = []
                current_len = 0
            chunks.extend(_split_long_paragraph(para, chunk_size, chunk_overlap))
            continue

        added_len = len(para) + (2 if current_parts else 0)
        if current_parts and current_len + added_len > chunk_size:
            chunks.append("\n\n".join(current_parts))
            # Carry trailing overlap sentence/tail from previous chunk when it fits
            overlap_tail = ""
            if chunk_overlap > 0:
                prev_text = current_parts[-1]
                if len(prev_text) <= chunk_overlap:
                    overlap_tail = prev_text
                else:
                    tail = prev_text[-chunk_overlap:]
                    space_idx = tail.find(" ")
                    overlap_tail = tail[space_idx + 1 :] if space_idx != -1 else tail
            current_parts = [overlap_tail, para] if overlap_tail else [para]
            current_len = sum(len(x) for x in current_parts) + (2 if len(current_parts) > 1 else 0)
        else:
            current_parts.append(para)
            current_len += added_len

    if current_parts:
        chunks.append("\n\n".join(current_parts))

    return chunks


def chunk_document(
    extracted: ExtractedDocument,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    document_id: Optional[int] = None,
) -> list[TextChunk]:
    """Chunk an ExtractedDocument page-by-page, preserving page_number, section_heading, and document_id."""
    settings = get_settings()
    size = chunk_size if chunk_size is not None else settings.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    if size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    result: list[TextChunk] = []
    chunk_idx = 0
    active_heading: Optional[str] = None

    for page in extracted.pages:
        if not page.text.strip():
            continue
        if page.section_heading:
            active_heading = page.section_heading

        pieces = _split_text_with_overlap(page.text, size, overlap)
        for piece in pieces:
            has_table = "[TABLE " in piece
            result.append(
                TextChunk(
                    chunk_index=chunk_idx,
                    page_number=page.page_number,
                    text=piece,
                    document_id=document_id,
                    section_heading=active_heading,
                    metadata={
                        "document_id": document_id,
                        "page_number": page.page_number,
                        "section_heading": active_heading,
                        "ocr_used": page.ocr_used,
                        "has_table": has_table,
                        "char_length": len(piece),
                    },
                )
            )
            chunk_idx += 1

    return result
