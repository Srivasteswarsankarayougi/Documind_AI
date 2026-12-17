"""Regression tests for citation grounding, claim-to-evidence validation, and unsupported claims."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.services.rag_service import INSUFFICIENT_EVIDENCE_MSG
from tests.conftest import (
    deterministic_embed_query,
    deterministic_embed_texts,
    make_pdf_bytes,
    register_and_login,
)


def _upload_python_notes(client: TestClient, headers: dict[str, str]) -> int:
    pdf_bytes = make_pdf_bytes(
        [
            "Lists are mutable ordered sequences in Python used to store collections of items.",
            "The Python String Module provides ascii_letters, digits, and punctuation constants.",
            "Unit IV covers Lists, Tuples, and Dictionaries in Python programming.",
        ]
    )
    with patch(
        "backend.services.document_service.embed_texts",
        side_effect=deterministic_embed_texts,
    ):
        resp = client.post(
            "/api/documents/upload?sync=true",
            headers=headers,
            files={"files": ("python_notes.pdf", pdf_bytes, "application/pdf")},
        )
    assert resp.status_code == 201
    return resp.json()[0]["id"]


def test_unrelated_citation_rejected_and_unverified_claim_flagged(client: TestClient) -> None:
    headers = register_and_login(client, "ground_u1", "ground1@example.com")
    doc_id = _upload_python_notes(client, headers)

    retrieved_chunks = [
        {
            "chunk_id": 101,
            "chunk_index": 1,
            "document_id": doc_id,
            "document_name": "python_notes.pdf",
            "page_number": 2,
            "section_heading": "String Module",
            "text": "The Python String Module provides ascii_letters, digits, and punctuation constants.",
            "rerank_score": 0.72,
        },
        {
            "chunk_id": 102,
            "chunk_index": 2,
            "document_id": doc_id,
            "document_name": "python_notes.pdf",
            "page_number": 3,
            "section_heading": "Unit IV",
            "text": "Unit IV covers Lists, Tuples, and Dictionaries in Python programming.",
            "rerank_score": 0.70,
        },
        {
            "chunk_id": 103,
            "chunk_index": 0,
            "document_id": doc_id,
            "document_name": "python_notes.pdf",
            "page_number": 1,
            "section_heading": "Lists",
            "text": "Lists are mutable ordered sequences in Python used to store collections of items.",
            "rerank_score": 0.68,
        },
    ]

    llm_payload = {
        "sufficient_evidence": True,
        "short_answer": "Python data structures include lists, tuples, and dictionaries [S2] [S3].",
        "detailed_explanation": "Lists are mutable ordered sequences [S3], and Unit IV covers lists, tuples, and dictionaries [S2].",
        "direct_findings": [
            "Lists are mutable ordered sequences [S3].",
            "Arrays require importing numpy ndarray buffers for vectorized math.",  # Not in any chunk!
        ],
        "ai_interpretations": [],
        "limitations": "",
        "cited_source_ids": ["S1", "S2", "S3", "S99"],  # S1 is String Module (unrelated), S99 is invalid
    }

    with (
        patch("backend.services.rag_service.embed_query", side_effect=deterministic_embed_query),
        patch("backend.services.rag_service.hybrid_retrieve", return_value=retrieved_chunks),
        patch("backend.services.rag_service.generate_json", return_value=llm_payload),
    ):
        resp = client.post(
            "/api/chat/ask",
            headers=headers,
            json={
                "document_id": doc_id,
                "question": "What are the different types of data structures in Python discussed in this document?",
            },
        )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["sufficient_evidence"] is True

    # S1 (String Module, page 2) and S99 (invalid) must BOTH be rejected
    cited_pages = [c["page_number"] for c in body["citations"]]
    assert cited_pages == [3, 1]
    assert 2 not in cited_pages

    # Unverified finding about numpy ndarray must be moved out of direct_findings into limitations
    sa = body["structured_answer"]
    assert len(sa["direct_findings"]) == 1
    assert "mutable ordered sequences" in sa["direct_findings"][0]
    assert "numpy ndarray" in sa["limitations"]


def test_all_ungrounded_citations_trigger_insufficient_evidence(client: TestClient) -> None:
    headers = register_and_login(client, "ground_u2", "ground2@example.com")
    doc_id = _upload_python_notes(client, headers)

    retrieved_chunks = [
        {
            "chunk_id": 101,
            "chunk_index": 1,
            "document_id": doc_id,
            "document_name": "python_notes.pdf",
            "page_number": 2,
            "section_heading": "String Module",
            "text": "The Python String Module provides ascii_letters, digits, and punctuation constants.",
            "rerank_score": 0.55,
        }
    ]
    llm_payload = {
        "sufficient_evidence": True,
        "short_answer": "Quantum computing uses superconducting qubits for entanglement [S1].",
        "detailed_explanation": "Qubits enable superposition [S1].",
        "direct_findings": [],
        "ai_interpretations": [],
        "limitations": "",
        "cited_source_ids": ["S1"],
    }

    with (
        patch("backend.services.rag_service.embed_query", side_effect=deterministic_embed_query),
        patch("backend.services.rag_service.hybrid_retrieve", return_value=retrieved_chunks),
        patch("backend.services.rag_service.generate_json", return_value=llm_payload),
    ):
        resp = client.post(
            "/api/chat/ask",
            headers=headers,
            json={"document_id": doc_id, "question": "Explain quantum computing qubits."},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["sufficient_evidence"] is False
    assert body["answer"] == INSUFFICIENT_EVIDENCE_MSG
    assert body["citations"] == []


def test_page78_string_module_excerpt_rejected_for_arrays_claim(client: TestClient) -> None:
    """Reproduces the real S1/S3/S4 failure: S1 (Page 78 String Module) must be rejected when it lacks arrays."""
    headers = register_and_login(client, "ground_u3", "ground3@example.com")
    doc_id = _upload_python_notes(client, headers)

    page78_string_module_only = (
        "abcdefghijklmnopqrstuvwxyz\nABCDEFGHIJKLMNOPQRSTUVWXYZ\n0123456789\n"
        "Python String Module Classes\n"
        "Python string module contains two classes - Formatter and Template.\n"
        "Formatter\nIt behaves exactly same as str.format() function. "
        "This class becomes useful if you want to subclass it and define your own format string syntax.\n"
        "Syntax: from string import Formatter\n"
        "Template\nThis class is used to create a string template for simpler string substitutions.\n"
        "Syntax: from string import Template"
    )
    page83_unit4 = (
        "UNIT - IV LISTS, TUPLES, DICTIONARIES\n"
        "Lists: list operations, list slices, list methods, list loop, mutability, aliasing, cloning lists, "
        "list parameters, list comprehension; Tuples: tuple assignment, tuple as return value; "
        "Dictionaries: operations and methods, comprehension."
    )
    page15_lists = (
        "List:\n"
        "It is a general purpose most widely used in data structures.\n"
        "List is a collection which is ordered and changeable and allows duplicate members."
    )

    retrieved_chunks = [
        {
            "chunk_id": 589,
            "chunk_index": 131,
            "document_id": doc_id,
            "document_name": "PYTHON PROGRAMMING NOTES.pdf",
            "page_number": 78,
            "section_heading": "String Module",
            "text": page78_string_module_only,
            "rerank_score": 0.74,
        },
        {
            "chunk_id": 599,
            "chunk_index": 141,
            "document_id": doc_id,
            "document_name": "PYTHON PROGRAMMING NOTES.pdf",
            "page_number": 83,
            "section_heading": "UNIT - IV",
            "text": page83_unit4,
            "rerank_score": 0.71,
        },
        {
            "chunk_id": 485,
            "chunk_index": 27,
            "document_id": doc_id,
            "document_name": "PYTHON PROGRAMMING NOTES.pdf",
            "page_number": 15,
            "section_heading": "List",
            "text": page15_lists,
            "rerank_score": 0.69,
        },
    ]

    llm_payload = {
        "sufficient_evidence": True,
        "short_answer": "The document discusses lists, tuples, dictionaries [S2], and lists as ordered collections [S3].",
        "detailed_explanation": (
            "Arrays are containers which can hold a fixed number of items of the same type [S1]. "
            "Unit IV covers Lists, Tuples, and Dictionaries [S2], and a List is an ordered and changeable collection [S3]."
        ),
        "direct_findings": [
            "Arrays are containers which can hold a fixed number of items of the same type [S1].",
            "Unit IV covers Lists, Tuples, and Dictionaries [S2].",
            "List is a collection which is ordered and changeable and allows duplicate members [S3].",
        ],
        "ai_interpretations": [],
        "limitations": "",
        "cited_source_ids": ["S1", "S2", "S3"],
    }

    with (
        patch("backend.services.rag_service.embed_query", side_effect=deterministic_embed_query),
        patch("backend.services.rag_service.hybrid_retrieve", return_value=retrieved_chunks),
        patch("backend.services.rag_service.generate_json", return_value=llm_payload),
    ):
        resp = client.post(
            "/api/chat/ask",
            headers=headers,
            json={
                "document_id": doc_id,
                "question": "What are the different types of data structures in Python discussed in this document?",
            },
        )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["sufficient_evidence"] is True

    # S1 (Page 78 String Module) must be rejected because it does not support the arrays claim
    cited_pages = [c["page_number"] for c in body["citations"]]
    assert 78 not in cited_pages
    assert cited_pages == [83, 15]

    # The arrays finding citing [S1] must be moved out of direct_findings into limitations
    sa = body["structured_answer"]
    assert all("Arrays are containers" not in f for f in sa["direct_findings"])
    assert "Arrays are containers" in sa["limitations"]


def test_page78_full_chunk_surfaces_arrays_excerpt_instead_of_top_450_chars(client: TestClient) -> None:
    """When a chunk has String Module at the top and Python arrays at char ~580, excerpt centers on arrays."""
    headers = register_and_login(client, "ground_u4", "ground4@example.com")
    doc_id = _upload_python_notes(client, headers)

    full_chunk_589 = (
        "abcdefghijklmnopqrstuvwxyz\nABCDEFGHIJKLMNOPQRSTUVWXYZ\n0123456789\n"
        "0123456789abcdefABCDEF\n!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~\n\n"
        "Python String Module Classes\n"
        "Python string module contains two classes - Formatter and Template.\n"
        "Formatter\nIt behaves exactly same as str.format() function. "
        "This class becomes useful if you want to subclass it and define your own format string syntax.\n"
        "Syntax: from string import Formatter\n"
        "Template\nThis class is used to create a string template for simpler string substitutions.\n"
        "Syntax: from string import Template\n\n"
        "Python arrays:\n"
        "Array is a container which can hold a fix number of items and these items should be of the same type. "
        "Most of the data structures make use of arrays to implement their algorithms."
    )

    retrieved_chunks = [
        {
            "chunk_id": 589,
            "chunk_index": 131,
            "document_id": doc_id,
            "document_name": "PYTHON PROGRAMMING NOTES.pdf",
            "page_number": 78,
            "section_heading": "Python arrays",
            "text": full_chunk_589,
            "rerank_score": 0.78,
        }
    ]
    llm_payload = {
        "sufficient_evidence": True,
        "short_answer": "Arrays are containers which can hold a fixed number of items of the same type [S1].",
        "detailed_explanation": "Arrays hold a fixed number of items of the same type [S1].",
        "direct_findings": ["Array is a container which can hold a fix number of items of the same type [S1]."],
        "ai_interpretations": [],
        "limitations": "",
        "cited_source_ids": ["S1"],
    }

    with (
        patch("backend.services.rag_service.embed_query", side_effect=deterministic_embed_query),
        patch("backend.services.rag_service.hybrid_retrieve", return_value=retrieved_chunks),
        patch("backend.services.rag_service.generate_json", return_value=llm_payload),
    ):
        resp = client.post(
            "/api/chat/ask",
            headers=headers,
            json={"document_id": doc_id, "question": "What are arrays in Python?"},
        )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["sufficient_evidence"] is True
    assert len(body["citations"]) == 1
    assert "Array is a container" in body["citations"][0]["excerpt"]


def test_answer_presentation_inline_citations_and_no_repeated_sections() -> None:
    from frontend.pages.chat import (
        _build_answer_presentation,
        _evidence_preview_text,
        _format_inline_citations,
        _highlight_excerpt_html,
    )

    citations = [
        {
            "source_id": "S1",
            "document_id": 1,
            "page_number": 78,
            "document_name": "notes.pdf",
            "chunk_id": 589,
            "excerpt": "...",
            "verified": True,
        },
        {
            "source_id": "S2",
            "document_id": 1,
            "page_number": 15,
            "document_name": "notes.pdf",
            "chunk_id": 485,
            "excerpt": "...",
            "verified": True,
        },
    ]
    # Unverified [S99] must be stripped; verified [S1], [S2] must show inline page numbers
    formatted = _format_inline_citations(
        "Arrays hold fixed items [S1] and lists are mutable [S2] [S99].", citations
    )
    assert "`[Source 1 · Page 78]`" in formatted
    assert "`[Source 2 · Page 15]`" in formatted
    assert "S99" not in formatted

    pres = _build_answer_presentation(
        {
            "structured_answer": {
                "short_answer": "The document covers arrays [S1] and lists [S2].",
                "detailed_explanation": "Repeated long paragraph that should not duplicate the summary.",
                "direct_findings": ["Arrays hold fixed items [S1].", "Lists are mutable [S2]."],
                "ai_interpretations": ["Tuples are mentioned in the syllabus heading."],
                "limitations": "Sets are not detailed in the retrieved excerpts.",
            },
            "citations": citations,
        }
    )
    assert pres["summary"] == "The document covers arrays `[Source 1 · Page 78]` and lists `[Source 2 · Page 15]`."
    assert len(pres["findings"]) == 2
    assert "`[Source 1 · Page 78]`" in pres["findings"][0]
    assert "`[Source 2 · Page 15]`" in pres["findings"][1]
    assert pres["mentioned_notes"] == ["Tuples are mentioned in the syllabus heading."]
    assert pres["limitations"] == "Sets are not detailed in the retrieved excerpts."

    hl = _highlight_excerpt_html("Tuples are ordered and unchangeable.", "Explain tuples ordered.")
    assert '<mark class="dm-highlight">Tuples</mark>' in hl
    assert '<mark class="dm-highlight">ordered</mark>' in hl
    assert len(_evidence_preview_text("A " * 120, max_len=140)) <= 143

    from frontend.pages.chat import _clean_ocr_passage, _format_code_blocks

    # OCR Wingdings bullet glyphs & HTML entities cleaned without altering wording
    cleaned_ocr = _clean_ocr_passage("\uf0b7 Immutable &amp; ordered\n\n\n\nLine 2")
    assert cleaned_ocr == "• Immutable & ordered\n\nLine 2"

    # Multi-line >>> Python snippets wrapped in ```python code fence
    fenced = _format_code_blocks("Example:\n>>> x=(1,2,3)\n>>> print(x)")
    assert "```python\n>>> x=(1,2,3)\n>>> print(x)\n```" in fenced

    # Clickable anchor links generated when anchor_prefix is provided (multi-citation support)
    anchored = _format_inline_citations("See [S1] and [S2].", citations, anchor_prefix="hist_15_0")
    assert "[`[Source 1 · Page 78]`](#src-hist_15_0-1)" in anchored
    assert "[`[Source 2 · Page 15]`](#src-hist_15_0-2)" in anchored


def test_unverified_and_legacy_citation_handling_and_pdf_viewer(client: TestClient) -> None:
    """Verify unverified citations are never presented, legacy records are handled safely, and PDF viewer works."""
    from frontend.pages.chat import _format_inline_citations, _is_verified_citation

    unverified_explicit = {
        "source_id": "S1",
        "document_id": 1,
        "page_number": 10,
        "document_name": "notes.pdf",
        "chunk_id": 100,
        "excerpt": "Some text",
        "verified": False,
    }
    legacy_complete = {
        "source_id": "S2",
        "document_id": 1,
        "page_number": 11,
        "document_name": "notes.pdf",
        "chunk_id": 101,
        "excerpt": "Legacy text",
    }
    legacy_incomplete = {
        "source_id": "S3",
        "document_id": 1,
        "page_number": 12,
        "document_name": "notes.pdf",
        "excerpt": "Missing chunk_id",
    }

    assert _is_verified_citation(unverified_explicit, allow_legacy=False) is False
    assert _is_verified_citation(unverified_explicit, allow_legacy=True) is False
    assert _is_verified_citation(legacy_complete, allow_legacy=False) is False
    assert _is_verified_citation(legacy_complete, allow_legacy=True) is True
    assert _is_verified_citation(legacy_incomplete, allow_legacy=True) is False

    # Unverified citation must not appear in inline citations either
    inline_strict = _format_inline_citations(
        "Claim A [S1] and Claim B [S2].",
        [unverified_explicit, legacy_complete],
        allow_legacy=False,
    )
    assert "Source 1" not in inline_strict
    assert "Source 2" not in inline_strict

    inline_legacy = _format_inline_citations(
        "Claim A [S1] and Claim B [S2].",
        [unverified_explicit, legacy_complete],
        anchor_prefix="hist_1_0",
        allow_legacy=True,
    )
    assert "Source 1" not in inline_legacy
    assert "[`[Source 2 · Page 11]`](#src-hist_1_0-2)" in inline_legacy

    # Verify PDF page viewer endpoint navigates across physical pages and highlights text
    headers = register_and_login(client, "pv_user", "pv@example.com")
    doc_id = _upload_python_notes(client, headers)

    p1 = client.get(f"/api/documents/{doc_id}/page/1", params={"highlight": "mutable ordered"}, headers=headers)
    assert p1.status_code == 200, p1.text
    d1 = p1.json()
    assert d1["page_number"] == 1
    assert d1["page_count"] == 3
    assert d1["highlight_matched"] is True
    assert d1["image_base64"]

    p2 = client.get(f"/api/documents/{doc_id}/page/2", headers=headers)
    assert p2.status_code == 200
    assert p2.json()["page_number"] == 2
    assert "String Module" in p2.json()["page_text"]

    p_oob = client.get(f"/api/documents/{doc_id}/page/99", headers=headers)
    assert p_oob.status_code == 200
    assert p_oob.json()["page_count"] == 3
    assert not p_oob.json().get("image_base64")


def test_no_deprecated_components_html_and_scroll_handler_uses_st_html() -> None:
    """Ensure st.components.v1.html is not used and _inject_citation_scroll_handler uses st.html."""
    import pathlib
    import warnings
    from frontend.pages import chat as chat_page

    chat_src = pathlib.Path("frontend/pages/chat.py").read_text(encoding="utf-8")
    assert "components.v1" not in chat_src
    assert "components.html" not in chat_src

    with patch.object(chat_page.st, "html") as mock_st_html, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        chat_page._inject_citation_scroll_handler()
        assert mock_st_html.call_count == 1
        _args, kwargs = mock_st_html.call_args
        assert kwargs.get("unsafe_allow_javascript") is True
        assert "activateSource" in _args[0]
        assert "#src-" in _args[0]
        assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]


def test_printed_vs_pdf_page_90_and_tuple_page_91_handling(client: TestClient) -> None:
    """Tests printed page 90 vs PDF page 90, printed page 91 tuples, and absent-topic mismatch."""
    from backend.database.connection import SessionLocal
    from backend.database.models import DocumentChunk
    from backend.services.rag_service import (
        _build_printed_page_map,
        _extract_requested_pages,
        _fetch_requested_page_chunks,
    )

    assert _extract_requested_pages("Explain tuples in Python based on page 90.") == [90]
    assert _extract_requested_pages("What are tuples in Python?") == []

    headers = register_and_login(client, "page_u1", "page1@example.com")
    # Upload a 3-page PDF, then insert synthetic page 89..96 chunks to simulate front-matter offset (+5)
    doc_id = _upload_python_notes(client, headers)

    db = SessionLocal()
    try:
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).delete()
        synthetic = [
            (89, 0, "PYTHON PROGRAMMING\nMRCET\n84\nList iteration examples."),
            (90, 1, "PYTHON PROGRAMMING\nMRCET\n85\nList Mutability and Append methods."),
            (94, 2, "PYTHON PROGRAMMING\nMRCET\n89\nList aliasing and cloning."),
            (95, 3, "PYTHON PROGRAMMING\nMRCET\n90\nList comprehension: concise way to create lists."),
            (96, 4, "PYTHON PROGRAMMING\nMRCET\n91\nTuples:\nA tuple is a collection which is ordered and unchangeable."),
        ]
        for pno, cidx, txt in synthetic:
            db.add(
                DocumentChunk(
                    document_id=doc_id,
                    chunk_index=cidx,
                    page_number=pno,
                    chunk_text=txt,
                )
            )
        db.commit()

        from backend.database.models import Document

        doc = db.query(Document).filter(Document.id == doc_id).first()
        pmap = _build_printed_page_map(db, [doc])
        # Offset +5 detected dynamically without hardcoding
        assert pmap[(doc_id, 90)] == 85
        assert pmap[(doc_id, 95)] == 90
        assert pmap[(doc_id, 96)] == 91

        # Simulate hybrid_retrieve returning PDF page 96 (tuples) while user asked about page 90
        tuple_chunk = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id, DocumentChunk.page_number == 96).first()
        existing = [
            {
                "chunk_id": tuple_chunk.id,
                "chunk_index": tuple_chunk.chunk_index,
                "document_id": doc_id,
                "document_name": doc.original_filename,
                "page_number": 96,
                "section_heading": None,
                "text": tuple_chunk.chunk_text,
                "rerank_score": 0.74,
            }
        ]
        merged, _ = _fetch_requested_page_chunks(db, [doc], [90], existing)
        merged_pages = [(m["page_number"], m.get("printed_page_number"), m.get("requested_page_tag")) for m in merged]
        # Both PDF page 90 (printed 85) and PDF page 95 (printed 90) are fetched alongside PDF page 96 (printed 91)
        assert (90, 85, "REQUESTED PDF PAGE") in merged_pages
        assert (95, 90, "REQUESTED PRINTED PAGE") in merged_pages
        assert (96, 91, None) in merged_pages
    finally:
        db.close()

    # End-to-end /api/chat/ask: topic absent on page 90, present on PDF page 96 (printed 91)
    llm_payload = {
        "sufficient_evidence": True,
        "short_answer": "Tuples are ordered and unchangeable collections [S3].",
        "detailed_explanation": "A tuple is a collection which is ordered and unchangeable [S3].",
        "direct_findings": ["A tuple is a collection which is ordered and unchangeable [S3]."],
        "ai_interpretations": [],
        "limitations": "Printed page 90 (PDF page 95) covers List comprehension and PDF page 90 (printed page 85) covers List mutability, not Tuples. Tuple definitions appear on printed page 91 (PDF page 96).",
        "cited_source_ids": ["S3"],
    }
    with (
        patch("backend.services.rag_service.embed_query", side_effect=deterministic_embed_query),
        patch("backend.services.rag_service.hybrid_retrieve", return_value=existing),
        patch("backend.services.rag_service.generate_json", return_value=llm_payload),
    ):
        resp = client.post(
            "/api/chat/ask",
            headers=headers,
            json={
                "document_id": doc_id,
                "question": "Explain tuples in Python based on page 90 of this document.",
            },
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["sufficient_evidence"] is True
    assert len(body["citations"]) == 1
    assert body["citations"][0]["page_number"] == 96
    assert body["citations"][0]["printed_page_number"] == 91
    assert "Printed page 90" in body["structured_answer"]["limitations"]


def test_unreliable_printed_page_numbers_not_fabricated(client: TestClient) -> None:
    """When a PDF has no consistent printed page headers/footers, printed_page_number must remain None."""
    from backend.database.connection import SessionLocal
    from backend.database.models import Document, DocumentChunk
    from backend.services.rag_service import _build_printed_page_map

    headers = register_and_login(client, "page_u2", "page2@example.com")
    doc_id = _upload_python_notes(client, headers)

    db = SessionLocal()
    try:
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc_id).delete()
        # Random numbers / years that do NOT form a consistent page sequence
        for pno, txt in [
            (1, "2025 Annual Report\nIntroduction to financial policies."),
            (2, "42\nSummary of quarterly targets."),
            (3, "99\nAppendix and references."),
        ]:
            db.add(DocumentChunk(document_id=doc_id, chunk_index=pno - 1, page_number=pno, chunk_text=txt))
        db.commit()
        doc = db.query(Document).filter(Document.id == doc_id).first()
        assert _build_printed_page_map(db, [doc]) == {}
    finally:
        db.close()


def test_page97_code_expressions_supported_and_unsupported_rejected(client: TestClient) -> None:
    """Page 97 tuple code expressions (X=(), X=(1,2,3), X=tuple(list1), X=1,2,3,4) must be verified; fabricated code expressions must be rejected."""
    from backend.services.rag_service import _filter_supported_findings

    page97_text = (
        "PYTHON PROGRAMMING\nMRCET\n92\n"
        "We can construct tuple in many ways:\n"
        "X=() #no item tuple\n"
        "X=(1,2,3)\n"
        "X=tuple(list1)\n"
        "X=1,2,3,4\n"
    )
    source_lookup = {
        "S1": {
            "chunk_id": 615,
            "chunk_index": 157,
            "document_id": 3,
            "document_name": "PYTHON PROGRAMMING NOTES.pdf",
            "page_number": 97,
            "text": page97_text,
        }
    }

    supported_inputs = [
        "A tuple can be constructed with no items using X=() [S1]",
        "A tuple can be created with items using X=(1,2,3) [S1]",
        "A tuple can be constructed from a list using X=tuple(list1) [S1]",
        "A tuple can be written using comma-separated values like X=1,2,3,4 [S1]",
        "X=()",
        "X=(1,2,3)",
        "X=tuple(list1)",
        "X=1,2,3,4",
    ]
    unsupported_inputs = [
        "A tuple can be created using set syntax X={1,2,3} [S1]",
        "Y=set([1,2,3])",
    ]

    sup, unv = _filter_supported_findings(supported_inputs + unsupported_inputs, source_lookup)
    assert sup == supported_inputs
    assert unv == unsupported_inputs


def test_supported_limitations_removed_and_unsupported_kept(client: TestClient) -> None:
    """Live bug regression: 'Comma-separated values: X=1,2,3,4 [S1]' and supported limitations must not stay in Not Found."""
    from backend.services.rag_service import _filter_supported_findings, _validate_limitations

    page97_text = (
        "PYTHON PROGRAMMING\nMRCET\n92\n"
        "Tuples are ordered and unchangeable.\n"
        "We can construct tuple in many ways:\n"
        "X=() #no item tuple\n"
        "X=(1,2,3)\n"
        "X=tuple(list1)\n"
        "X=1,2,3,4\n"
    )
    verified_lookup = {
        "S1": {
            "chunk_id": 615,
            "chunk_index": 157,
            "document_id": 3,
            "document_name": "PYTHON PROGRAMMING NOTES.pdf",
            "page_number": 97,
            "text": page97_text,
        }
    }

    live_findings = [
        "No-item tuple: X=() [S1]",
        "Tuple with items in round brackets: X=(1,2,3) [S1]",
        "Using tuple() constructor: X=tuple(list1) [S1]",
        "Comma-separated values: X=1,2,3,4 [S1]",
    ]
    sup, unv = _filter_supported_findings(live_findings, verified_lookup)
    assert sup == live_findings
    assert unv == []

    raw_limitations = (
        "Tuple creation using X=1,2,3,4 is not shown [S1]. "
        "Tuples are ordered and unchangeable [S1]. "
        "Sets and dictionaries are not covered in the retrieved excerpts. "
        "Y=set([1,2,3]) is not in the document."
    )
    cleaned = _validate_limitations(raw_limitations, verified_lookup)
    assert "X=1,2,3,4" not in cleaned
    assert "Tuples are ordered and unchangeable" not in cleaned
    assert "Sets and dictionaries are not covered in the retrieved excerpts." in cleaned
    assert "Y=set([1,2,3]) is not in the document." in cleaned


def test_multi_tag_irrelevant_source3_rejected_and_inline_code_formatted(client: TestClient) -> None:
    """Reproduces live Source 3 Page 96 table-iteration false citation via [S1, S3] and verifies inline code formatting."""
    from frontend.pages.chat import _build_answer_presentation, _format_inline_code_expressions

    headers = register_and_login(client, "tup_s3", "tups3@example.com")
    doc_id = _upload_python_notes(client, headers)

    retrieved_chunks = [
        {
            "chunk_id": 615,
            "chunk_index": 157,
            "document_id": doc_id,
            "document_name": "PYTHON PROGRAMMING NOTES.pdf",
            "page_number": 97,
            "section_heading": "Tuples",
            "text": (
                "We can construct tuple in many ways:\n"
                "X=() #no item tuple\n"
                "X=(1,2,3)\n"
                "X=tuple(list1)\n"
                "X=1,2,3,4\n"
            ),
            "rerank_score": 0.94,
        },
        {
            "chunk_id": 599,
            "chunk_index": 141,
            "document_id": doc_id,
            "document_name": "PYTHON PROGRAMMING NOTES.pdf",
            "page_number": 83,
            "section_heading": "Unit IV",
            "text": "UNIT IV LISTS, TUPLES, DICTIONARIES",
            "rerank_score": 0.92,
        },
        {
            "chunk_id": 614,
            "chunk_index": 156,
            "document_id": doc_id,
            "document_name": "PYTHON PROGRAMMING NOTES.pdf",
            "page_number": 96,
            "section_heading": "List comprehension",
            "text": (
                ">>> a=5\n>>> table = [[a, b, a * b] for b in range(1, 11)]\n"
                ">>> for i in table:\nprint(i)\n[5, 1, 5]\n[5, 2, 10]\n"
                "Tuples:\nA tuple is a collection which is ordered and unchangeable. "
                "In Python tuples are written with round brackets."
            ),
            "rerank_score": 0.91,
        },
        {
            "chunk_id": 616,
            "chunk_index": 158,
            "document_id": doc_id,
            "document_name": "PYTHON PROGRAMMING NOTES.pdf",
            "page_number": 98,
            "section_heading": "Access tuple items",
            "text": "Access tuple items by referring to index number inside square brackets.",
            "rerank_score": 0.89,
        },
        {
            "chunk_id": 618,
            "chunk_index": 160,
            "document_id": doc_id,
            "document_name": "PYTHON PROGRAMMING NOTES.pdf",
            "page_number": 100,
            "section_heading": "Tuple as return values",
            "text": "A Tuple is a comma separated sequence of items. It is created with or without ().",
            "rerank_score": 0.88,
        },
    ]

    llm_payload = {
        "sufficient_evidence": True,
        "short_answer": "Tuples can be created using empty parentheses, round brackets, tuple(), or comma-separated items [S1, S5].",
        "detailed_explanation": (
            "1. No-item tuple: X=() [S1].\n"
            "2. By enclosing values in round brackets (e.g., X=(1,2,3)) [S1, S3].\n"
            "3. Using X=tuple(list1) [S1].\n"
            "4. Using comma-separated values X=1,2,3,4 [S1, S5]."
        ),
        "direct_findings": [
            "Tuples can be constructed as a no-item tuple using X=() [S1]",
            "Tuples can be constructed using round brackets such as X=(1,2,3) [S1]",
            "Tuples can be constructed using the tuple() constructor with a list like X=tuple(list1) [S1]",
            "Tuples can be constructed using comma-separated values without parentheses like X=1,2,3,4 [S1]",
            "Tuples can be created with or without parentheses as a comma-separated sequence of items [S5]",
        ],
        "ai_interpretations": [],
        "limitations": "",
        "cited_source_ids": ["S1", "S3", "S5"],
    }

    with (
        patch("backend.services.rag_service.embed_query", side_effect=deterministic_embed_query),
        patch("backend.services.rag_service.hybrid_retrieve", return_value=retrieved_chunks),
        patch("backend.services.rag_service.generate_json", return_value=llm_payload),
    ):
        resp = client.post(
            "/api/chat/ask",
            headers=headers,
            json={"document_id": doc_id, "question": "How are tuples created in Python?"},
        )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["sufficient_evidence"] is True

    # S3 (Page 96) does NOT contain X=(1,2,3), so it must be rejected; S1 (97) and S5 (100) must remain
    cited_sids = [c["source_id"] for c in body["citations"]]
    cited_pages = [c["page_number"] for c in body["citations"]]
    assert cited_sids == ["S1", "S5"]
    assert cited_pages == [97, 100]
    assert 96 not in cited_pages

    # Verify inline code formatting for short Python expressions and multi-tag citation cleanup
    pres = _build_answer_presentation(body, anchor_prefix="live_1")
    assert "`X=()`" in pres["findings"][0]
    assert "`X=(1,2,3)`" in pres["findings"][1]
    assert "`X=tuple(list1)`" in pres["findings"][2]
    assert "`X=1,2,3,4`" in pres["findings"][3]
    assert "Source 3" not in pres["summary"]
    assert _format_inline_code_expressions("Use X=1,2,3,4 or `X=()`") == "Use `X=1,2,3,4` or `X=()`"


def test_orphan_source3_excluded_while_cited_second_and_third_retained() -> None:
    """Orphan citations not referenced in displayed findings/summary must not appear in Supporting Evidence."""
    from frontend.pages.chat import _build_answer_presentation, _filter_referenced_citations

    all_cits = [
        {
            "source_id": "S1",
            "document_id": 3,
            "document_name": "PYTHON PROGRAMMING NOTES.pdf",
            "page_number": 97,
            "chunk_id": 615,
            "excerpt": "We can construct tuple in many ways: X=() X=(1,2,3) X=tuple(list1) X=1,2,3,4",
            "verified": True,
        },
        {
            "source_id": "S3",
            "document_id": 3,
            "document_name": "PYTHON PROGRAMMING NOTES.pdf",
            "page_number": 96,
            "chunk_id": 614,
            "excerpt": "for i in table: print(i)",
            "verified": True,
        },
        {
            "source_id": "S5",
            "document_id": 3,
            "document_name": "PYTHON PROGRAMMING NOTES.pdf",
            "page_number": 100,
            "chunk_id": 618,
            "excerpt": "A Tuple is a comma separated sequence of items.",
            "verified": True,
        },
    ]

    # Case 1: Findings cite only S1 and S5 (S3 is orphan, e.g. only in unrendered detailed_explanation)
    msg_orphan = {
        "structured_answer": {
            "short_answer": "Tuples can be created in multiple ways.",
            "detailed_explanation": "Round brackets [S1, S3].",
            "direct_findings": [
                "No-item tuple: X=() [S1]",
                "Comma-separated sequence of items [S5]",
            ],
            "ai_interpretations": [],
            "limitations": "",
        },
        "citations": all_cits,
    }
    pres = _build_answer_presentation(msg_orphan, anchor_prefix="hist_18_0")
    displayed_cits = _filter_referenced_citations(pres, all_cits)
    assert [c["source_id"] for c in displayed_cits] == ["S1", "S5"]
    assert all(c["source_id"] != "S3" for c in displayed_cits)

    # Case 2: When a second/third source IS actually cited in a finding, it must be retained
    msg_all_cited = {
        "structured_answer": {
            "short_answer": "Tuples are ordered and unchangeable [S3].",
            "detailed_explanation": "",
            "direct_findings": [
                "No-item tuple: X=() [S1]",
                "Comma-separated sequence of items [S5]",
            ],
            "ai_interpretations": [],
            "limitations": "",
        },
        "citations": all_cits,
    }
    pres2 = _build_answer_presentation(msg_all_cited, anchor_prefix="hist_18_1")
    displayed_cits2 = _filter_referenced_citations(pres2, all_cits)
    assert [c["source_id"] for c in displayed_cits2] == ["S1", "S3", "S5"]
