"""PDF and DOCX text, table, and section extraction service with OCR fallback."""

from dataclasses import dataclass, field
from pathlib import Path
import re
import shutil
from typing import Any, Optional

import docx
import pymupdf

from backend.core.logging import get_logger

logger = get_logger("services.extraction")


class DocumentExtractionError(Exception):
    """Raised when a document cannot be extracted or is unsupported."""


@dataclass
class ExtractedPage:
    """Extracted text, tables, and metadata for a single page."""

    page_number: int
    text: str
    ocr_used: bool = False
    section_heading: Optional[str] = None
    tables: list[str] = field(default_factory=list)


@dataclass
class ExtractedDocument:
    """Complete extracted document content with page-level granularity."""

    pages: list[ExtractedPage]
    page_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return "\n\n".join(
            f"[Page {p.page_number}]\n{p.text}" for p in self.pages if p.text.strip()
        )


def _is_tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def _ocr_pdf_page(page: pymupdf.Page) -> str:
    """Render a PDF page to an image and run Tesseract OCR if available."""
    import io
    from PIL import Image
    import pytesseract

    pix = page.get_pixmap(dpi=200)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(img) or ""


def _detect_heading_from_text(text: str) -> Optional[str]:
    """Heuristically identify a leading section heading on a page."""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or len(stripped) > 100:
            continue
        if (
            re.match(r"^(?:section|chapter|part|\d+(?:\.\d+)*\.?)\s+[A-Z0-9]", stripped, re.IGNORECASE)
            or (stripped.isupper() and len(stripped.split()) <= 10)
        ):
            return stripped
    return None


def _extract_pdf_tables(page: pymupdf.Page, page_number: int) -> list[str]:
    """Extract tables from a PDF page using PyMuPDF find_tables(), returning Markdown tables."""
    formatted_tables: list[str] = []
    try:
        finder = page.find_tables()
        tables = getattr(finder, "tables", []) or []
    except Exception as exc:
        logger.debug("Table extraction skipped on page %d: %s", page_number, exc)
        return []

    for t_idx, tbl in enumerate(tables, start=1):
        try:
            rows = tbl.extract()
            if not rows or len(rows) < 1:
                continue
            cleaned_rows: list[list[str]] = []
            for row in rows:
                cells = [
                    " ".join(str(c or "").split())
                    for c in row
                ]
                if any(cells):
                    cleaned_rows.append(cells)
            if not cleaned_rows:
                continue

            header = cleaned_rows[0]
            md_lines = [
                f"[TABLE {t_idx} - Page {page_number}]",
                "| " + " | ".join(header) + " |",
                "| " + " | ".join("---" for _ in header) + " |",
            ]
            for r in cleaned_rows[1:]:
                # Pad or trim row to header length
                padded = (r + [""] * len(header))[: len(header)]
                md_lines.append("| " + " | ".join(padded) + " |")
            formatted_tables.append("\n".join(md_lines))
        except Exception:
            continue

    return formatted_tables


def extract_pdf(file_path: Path) -> ExtractedDocument:
    """Extract text, tables, and headings page-by-page from a PDF file using PyMuPDF."""
    try:
        doc = pymupdf.open(str(file_path))
    except Exception as exc:
        logger.warning("Failed to open PDF %s: %s", file_path.name, exc)
        raise DocumentExtractionError(
            "The uploaded PDF file appears to be corrupted or unreadable."
        ) from exc

    try:
        if doc.needs_pass:
            raise DocumentExtractionError(
                "This PDF is password-protected. Please upload an unlocked PDF."
            )

        page_count = len(doc)
        if page_count == 0:
            raise DocumentExtractionError("The uploaded PDF contains no pages.")

        pages: list[ExtractedPage] = []
        total_chars = 0
        total_tables = 0
        ocr_used = False

        for idx in range(page_count):
            page = doc[idx]
            page_num = idx + 1
            text = (page.get_text("text") or "").strip()
            tables = _extract_pdf_tables(page, page_num)
            total_tables += len(tables)

            combined = text
            if tables:
                combined = (combined + "\n\n" + "\n\n".join(tables)).strip()

            total_chars += len(combined)
            pages.append(
                ExtractedPage(
                    page_number=page_num,
                    text=combined,
                    ocr_used=False,
                    section_heading=_detect_heading_from_text(text),
                    tables=tables,
                )
            )

        # Scanned PDF detection and optional OCR fallback
        if total_chars < 30:
            if _is_tesseract_available():
                logger.info(
                    "PDF %s has minimal selectable text (%d chars); attempting OCR.",
                    file_path.name,
                    total_chars,
                )
                ocr_pages: list[ExtractedPage] = []
                ocr_chars = 0
                for idx in range(page_count):
                    ocr_text = _ocr_pdf_page(doc[idx]).strip()
                    ocr_chars += len(ocr_text)
                    ocr_pages.append(
                        ExtractedPage(
                            page_number=idx + 1,
                            text=ocr_text,
                            ocr_used=True,
                            section_heading=_detect_heading_from_text(ocr_text),
                        )
                    )
                if ocr_chars < 15:
                    raise DocumentExtractionError(
                        "No readable text could be extracted from this scanned PDF even after OCR."
                    )
                pages = ocr_pages
                ocr_used = True
            else:
                raise DocumentExtractionError(
                    "This PDF appears to be scanned or image-based with no selectable text, "
                    "and Tesseract OCR is not installed on the server."
                )

        raw_meta = doc.metadata or {}
        metadata = {
            "title": raw_meta.get("title") or "",
            "author": raw_meta.get("author") or "",
            "subject": raw_meta.get("subject") or "",
            "page_count": page_count,
            "ocr_used": ocr_used,
            "table_count": total_tables,
        }
        return ExtractedDocument(pages=pages, page_count=page_count, metadata=metadata)
    finally:
        doc.close()


def _has_explicit_page_break(paragraph: docx.text.paragraph.Paragraph) -> bool:
    """Check if a DOCX paragraph XML contains an explicit page break."""
    xml = paragraph._p.xml
    return 'w:type="page"' in xml or "<w:lastRenderedPageBreak" in xml


def extract_docx(file_path: Path) -> ExtractedDocument:
    """Extract text, headings, and tables from a DOCX file, preserving page numbers."""
    try:
        document = docx.Document(str(file_path))
    except Exception as exc:
        logger.warning("Failed to open DOCX %s: %s", file_path.name, exc)
        raise DocumentExtractionError(
            "The uploaded DOCX file appears to be corrupted or invalid."
        ) from exc

    pages_buffer: list[list[str]] = [[]]
    page_headings: list[Optional[str]] = [None]
    current_char_count = 0
    logical_page_chars = 2800

    for para in document.paragraphs:
        if _has_explicit_page_break(para) and pages_buffer[-1]:
            pages_buffer.append([])
            page_headings.append(None)
            current_char_count = 0

        text = para.text.strip()
        if text:
            style_name = (para.style.name or "").lower() if para.style else ""
            if "heading" in style_name and page_headings[-1] is None:
                page_headings[-1] = text[:120]

            pages_buffer[-1].append(text)
            current_char_count += len(text)
            if current_char_count >= logical_page_chars:
                pages_buffer.append([])
                page_headings.append(None)
                current_char_count = 0

    total_tables = 0
    for t_idx, table in enumerate(document.tables, start=1):
        cleaned_rows: list[list[str]] = []
        for row in table.rows:
            cells = [" ".join(c.text.split()) for c in row.cells]
            if any(cells):
                cleaned_rows.append(cells)
        if cleaned_rows:
            total_tables += 1
            header = cleaned_rows[0]
            md_lines = [
                f"[TABLE {t_idx}]",
                "| " + " | ".join(header) + " |",
                "| " + " | ".join("---" for _ in header) + " |",
            ]
            for r in cleaned_rows[1:]:
                padded = (r + [""] * len(header))[: len(header)]
                md_lines.append("| " + " | ".join(padded) + " |")
            table_block = "\n".join(md_lines)
            pages_buffer[-1].append(table_block)
            current_char_count += len(table_block)
            if current_char_count >= logical_page_chars:
                pages_buffer.append([])
                page_headings.append(None)
                current_char_count = 0

    pages: list[ExtractedPage] = []
    for idx, blocks in enumerate(pages_buffer):
        joined = "\n\n".join(blocks).strip()
        if joined:
            pages.append(
                ExtractedPage(
                    page_number=len(pages) + 1,
                    text=joined,
                    section_heading=page_headings[idx] or _detect_heading_from_text(joined),
                )
            )

    if not pages:
        raise DocumentExtractionError(
            "The uploaded DOCX document is empty or contains no readable text."
        )

    core = document.core_properties
    metadata = {
        "title": core.title or "",
        "author": core.author or "",
        "subject": core.subject or "",
        "page_count": len(pages),
        "ocr_used": False,
        "table_count": total_tables,
    }
    return ExtractedDocument(pages=pages, page_count=len(pages), metadata=metadata)


def extract_document(file_path: Path, file_type: str) -> ExtractedDocument:
    """Dispatch extraction based on validated file type ('pdf' or 'docx')."""
    ft = file_type.lower().lstrip(".")
    if ft == "pdf":
        return extract_pdf(file_path)
    if ft == "docx":
        return extract_docx(file_path)
    raise DocumentExtractionError(f"Unsupported document type: {file_type}")
