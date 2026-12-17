"""AI Document Chat page: clean RAG assistant with mode selector, citations, and page viewer."""

import html
import re
import uuid

import streamlit as st

from frontend.components.page_viewer import render_page_viewer
from frontend.components.ui import render_empty_state, render_page_header
from frontend.services.api_client import (
    APIError,
    DocuMindClient,
    _user_cache_key,
    cached_list_conversations,
    cached_list_documents,
    invalidate_user_cache,
)

SUGGESTED_QUESTIONS = [
    "What is the main purpose of this document?",
    "What are the key requirements or obligations?",
    "Find all deadlines, dates, and timelines.",
    "What major risks or limitations are discussed?",
]


def _clean_ocr_passage(text: str) -> str:
    """Decode HTML entities and clean obvious PDF/OCR glyph artifacts while preserving wording."""
    if not text:
        return ""
    cleaned = html.unescape(text)
    for glyph in ("\uf0b7", "\uf0a7", "\uf0d8", "\uf076", "\uf0fc"):
        cleaned = cleaned.replace(glyph, "• ")
    lines = [re.sub(r"•\s+", "• ", ln.rstrip()) for ln in cleaned.splitlines()]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _format_code_blocks(text: str) -> str:
    """Wrap multi-line interactive Python snippets (>>> ...) in syntax-highlighted code fences."""
    if not text or "```" in text:
        return text
    lines = text.splitlines()
    out: list[str] = []
    code_buf: list[str] = []
    for ln in lines:
        if ln.lstrip().startswith(">>>"):
            code_buf.append(ln)
        else:
            if len(code_buf) >= 2:
                out.append("```python\n" + "\n".join(code_buf) + "\n```")
            else:
                out.extend(code_buf)
            code_buf = []
            out.append(ln)
    if len(code_buf) >= 2:
        out.append("```python\n" + "\n".join(code_buf) + "\n```")
    else:
        out.extend(code_buf)
    return "\n".join(out)


def _is_verified_citation(cit: dict, allow_legacy: bool = False) -> bool:
    """Return True only if citation is explicitly verified (or a valid complete legacy record when allowed)."""
    if not isinstance(cit, dict):
        return False
    verified_flag = cit.get("verified")
    if verified_flag is False:
        return False

    has_core_fields = (
        isinstance(cit.get("document_id"), int)
        and isinstance(cit.get("page_number"), int)
        and cit["page_number"] >= 1
        and isinstance(cit.get("chunk_id"), int)
        and bool(str(cit.get("document_name") or "").strip())
        and bool(str(cit.get("excerpt") or "").strip())
    )
    if verified_flag is True:
        return has_core_fields
    # Missing 'verified' key: only allow for persisted legacy records with complete chunk metadata
    return allow_legacy and has_core_fields


_INLINE_PY_EXPR_RE = re.compile(
    r"\b[a-z_][a-z0-9_]*\s*=\s*(?:"
    r"\([^\n)]*\)"
    r"|\[[^\n\]]*\]"
    r"|\{[^\n}]*\}"
    r"|[a-z_][a-z0-9_]*\([^\n)]*\)"
    r"|[a-z0-9_]+(?:\s*,\s*[a-z0-9_]+)+"
    r")",
    flags=re.IGNORECASE,
)


def _format_inline_code_expressions(text: str) -> str:
    """Wrap short Python assignment expressions in inline code backticks without touching existing code/links."""
    if not text:
        return ""
    # Split on existing fenced code blocks, inline backticks, or markdown links so we never double-wrap
    parts = re.split(r"(```[\s\S]*?```|`[^`\n]+`|\[[^\]]+\]\([^)]+\))", text)
    for i in range(0, len(parts), 2):
        parts[i] = _INLINE_PY_EXPR_RE.sub(lambda m: f"`{m.group(0)}`", parts[i])
    return "".join(parts)


def _format_inline_citations(
    text: str,
    citations: list[dict],
    anchor_prefix: str = "",
    allow_legacy: bool = False,
) -> str:
    """Resolve [S1] or [S1, S3] tags into inline citations using verified citations only."""
    if not text:
        return ""
    label_by_sid: dict[str, tuple[str, str]] = {}
    for idx, cit in enumerate(citations, start=1):
        if not _is_verified_citation(cit, allow_legacy=allow_legacy):
            continue
        sid = str(cit.get("source_id") or f"S{idx}").upper()
        num_match = re.search(r"(\d+)$", sid)
        src_num = num_match.group(1) if num_match else str(idx)
        if cit.get("page_number") is not None:
            pdf_p = int(cit["page_number"])
            pr_p = cit.get("printed_page_number")
            if pr_p is not None and int(pr_p) != pdf_p:
                lbl = f"Source {src_num} · PDF Page {pdf_p} (Printed {int(pr_p)})"
            else:
                lbl = f"Source {src_num} · Page {pdf_p}"
            label_by_sid[sid] = (lbl, src_num)

    def _replace_group(match: re.Match) -> str:
        inner = match.group(1)
        sids = [s.upper() for s in re.findall(r"S\d+", inner, flags=re.IGNORECASE)]
        rendered: list[str] = []
        for sid in sids:
            if sid in label_by_sid:
                lbl, src_num = label_by_sid[sid]
                if anchor_prefix:
                    rendered.append(f"[`[{lbl}]`](#src-{anchor_prefix}-{src_num})")
                else:
                    rendered.append(f"`[{lbl}]`")
        return " ".join(rendered)

    cleaned = re.sub(
        r"\[\s*(S\d+(?:\s*[,;/]\s*S\d+)*)\s*\]",
        _replace_group,
        text,
        flags=re.IGNORECASE,
    )
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def _highlight_excerpt_html(excerpt: str, focus_text: str) -> str:
    """Escape excerpt HTML and highlight matching substantive terms from the answer/claims."""
    safe = html.escape(_clean_ocr_passage(excerpt or ""))
    if not focus_text or not safe:
        return safe
    terms = sorted(
        {t for t in re.findall(r"[A-Za-z0-9_]{4,}", focus_text) if t.lower() not in {"source", "page", "printed", "document"}},
        key=len,
        reverse=True,
    )[:12]
    if not terms:
        return safe
    pattern = re.compile(r"\b(" + "|".join(re.escape(t) for t in terms) + r")\b", flags=re.IGNORECASE)
    return pattern.sub(r'<mark class="dm-highlight">\1</mark>', safe)


def _evidence_preview_text(excerpt: str, max_len: int = 140) -> str:
    """Return a clean single-line preview of an evidence excerpt."""
    compact = " ".join(_clean_ocr_passage(excerpt or "").split())
    if len(compact) <= max_len:
        return compact
    return compact[:max_len].rstrip() + "..."


def _inject_citation_scroll_handler() -> None:
    """Attach a lightweight DOM listener via st.html to scroll to and auto-expand clicked inline citations."""
    st.html(
        """
        <script>
        (function() {
            const doc = document;
            if (doc.__dmCitationHandlerAttached) return;
            doc.__dmCitationHandlerAttached = true;

            function activateSource(hash) {
                if (!hash || !hash.startsWith('#src-')) return;
                const card = doc.getElementById(hash.slice(1));
                if (!card) return;
                card.scrollIntoView({ behavior: 'smooth', block: 'center' });
                card.classList.add('dm-evidence-card-active');
                setTimeout(() => card.classList.remove('dm-evidence-card-active'), 2200);

                // Find the expander immediately following this source card's row container
                let container = card.closest('[data-testid="stHorizontalBlock"]') || card.parentElement;
                let sibling = container ? container.nextElementSibling : null;
                for (let i = 0; i < 4 && sibling; i++) {
                    const expander = sibling.matches('[data-testid="stExpander"]')
                        ? sibling
                        : sibling.querySelector('[data-testid="stExpander"]');
                    if (expander) {
                        const details = expander.querySelector('details') || expander;
                        const summary = expander.querySelector('summary');
                        if (details && !details.hasAttribute('open') && summary) {
                            summary.click();
                        }
                        break;
                    }
                    sibling = sibling.nextElementSibling;
                }
            }

            doc.addEventListener('click', function(ev) {
                const link = ev.target && ev.target.closest('a[href^="#src-"]');
                if (!link) return;
                ev.preventDefault();
                const href = link.getAttribute('href');
                try { window.history.replaceState(null, '', href); } catch (e) {}
                activateSource(href);
            }, true);

            if (window.location.hash && window.location.hash.startsWith('#src-')) {
                setTimeout(() => activateSource(window.location.hash), 200);
            }
        })();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def _render_evidence_panel(
    citations: list[dict],
    msg_key: str,
    claim_focus_text: str,
    show_diagnostics: bool = False,
    allow_legacy: bool = False,
) -> None:
    """Render the expandable Supporting Evidence Panel with zero-rerun expanders and View Page actions."""
    verified_cits = [c for c in citations if _is_verified_citation(c, allow_legacy=allow_legacy)]
    if not verified_cits:
        return

    all_key = f"ev_all_{msg_key}"
    all_expanded = bool(st.session_state.get(all_key, False))

    hdr_col, toggle_col = st.columns([3.5, 1.5])
    with hdr_col:
        st.markdown('<div class="dm-evidence-tag">Supporting Evidence</div>', unsafe_allow_html=True)
    if len(verified_cits) > 1:
        with toggle_col:
            toggle_label = "Collapse All" if all_expanded else "Show All"
            if st.button(toggle_label, key=f"ev_toggle_all_{msg_key}", width="stretch"):
                st.session_state[all_key] = not all_expanded
                st.rerun()

    for idx, cit in enumerate(verified_cits, start=1):
        sid = str(cit.get("source_id") or f"S{idx}").upper()
        num_match = re.search(r"(\d+)$", sid)
        src_num = num_match.group(1) if num_match else str(idx)
        doc_name = html.escape(str(cit.get("document_name", "Document")))
        pdf_p = int(cit["page_number"])
        pr_p = cit.get("printed_page_number")
        page_label = (
            f"PDF Page {pdf_p} (Printed {int(pr_p)})"
            if pr_p is not None and int(pr_p) != pdf_p
            else f"Page {pdf_p}"
        )
        diag_suffix = (
            f" &bull; Relevance {cit.get('relevance_score', '')}"
            if show_diagnostics and cit.get("relevance_score") is not None
            else ""
        )

        excerpt_full = str(cit.get("excerpt") or "")
        preview_html = html.escape(_evidence_preview_text(excerpt_full))

        card_col, view_col = st.columns([4.2, 1.0])
        with card_col:
            st.markdown(
                f'<div id="src-{msg_key}-{src_num}" class="dm-evidence-card">'
                f'<div class="dm-evidence-card-title">Source {src_num} &bull; {doc_name} &bull; {page_label}{diag_suffix}</div>'
                f'<div class="dm-evidence-preview">{preview_html}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with view_col:
            if st.button("View Page", key=f"cit_btn_{msg_key}_{idx}_{cit['chunk_id']}", width="stretch"):
                st.session_state["active_page_view"] = {
                    "document_id": cit["document_id"],
                    "page_number": cit["page_number"],
                    "highlight": _clean_ocr_passage(excerpt_full)[:120],
                }
                st.rerun()

        with st.expander(f"Source {src_num} Passage (Page {pdf_p})", expanded=all_expanded):
            highlighted = _highlight_excerpt_html(excerpt_full, claim_focus_text)
            sec = html.escape(str(cit["section_heading"])) if cit.get("section_heading") else None
            meta_parts = [f"Document: {doc_name}", f"Physical PDF Page: {pdf_p}"]
            if pr_p is not None:
                meta_parts.append(f"Printed Page: {int(pr_p)}")
            if sec:
                meta_parts.append(f"Section: {sec}")
            st.markdown(
                f'<div class="dm-evidence-passage">{highlighted}</div>'
                f'<div class="dm-evidence-meta-row">{" &bull; ".join(meta_parts)}</div>',
                unsafe_allow_html=True,
            )


def _build_answer_presentation(
    msg_or_res: dict,
    anchor_prefix: str = "",
    allow_legacy: bool = False,
) -> dict:
    """Structure an assistant response into concise summary, numbered findings, notes, and limitations."""
    citations = msg_or_res.get("citations") or []
    sa = msg_or_res.get("structured_answer")
    if not sa:
        raw_text = msg_or_res.get("message_text") or msg_or_res.get("answer", "")
        return {
            "summary": _format_inline_code_expressions(
                _format_code_blocks(
                    _format_inline_citations(raw_text, citations, anchor_prefix, allow_legacy=allow_legacy)
                )
            ),
            "findings": [],
            "mentioned_notes": [],
            "limitations": "",
        }

    short_ans = (sa.get("short_answer") or "").strip()
    detailed_exp = (sa.get("detailed_explanation") or "").strip()
    summary_raw = short_ans or detailed_exp
    findings_raw = [str(f).strip() for f in (sa.get("direct_findings") or []) if str(f).strip()]
    notes_raw = [str(n).strip() for n in (sa.get("ai_interpretations") or []) if str(n).strip()]
    limitations_raw = (sa.get("limitations") or "").strip()

    return {
        "summary": _format_inline_code_expressions(
            _format_code_blocks(
                _format_inline_citations(summary_raw, citations, anchor_prefix, allow_legacy=allow_legacy)
            )
        ),
        "findings": [
            _format_inline_code_expressions(
                _format_code_blocks(
                    _format_inline_citations(f, citations, anchor_prefix, allow_legacy=allow_legacy)
                )
            )
            for f in findings_raw
        ],
        "mentioned_notes": [
            _format_inline_citations(n, citations, anchor_prefix, allow_legacy=allow_legacy)
            for n in notes_raw
        ],
        "limitations": _format_inline_citations(limitations_raw, citations, anchor_prefix, allow_legacy=allow_legacy),
    }


def _citation_source_num(cit: dict, fallback_idx: int) -> str:
    sid = str(cit.get("source_id") or f"S{fallback_idx}").upper()
    m = re.search(r"(\d+)$", sid)
    return m.group(1) if m else str(fallback_idx)


def _filter_referenced_citations(
    pres: dict,
    citations: list[dict],
    allow_legacy: bool = False,
) -> list[dict]:
    """Return only verified citations actually referenced by the rendered answer's inline citations."""
    verified = [c for c in citations if _is_verified_citation(c, allow_legacy=allow_legacy)]
    if not verified:
        return []
    displayed_text = " ".join(
        [pres.get("summary", ""), *(pres.get("findings") or []), *(pres.get("mentioned_notes") or [])]
    )
    referenced_nums = set(re.findall(r"\[Source\s+(\d+)\s+·", displayed_text, flags=re.IGNORECASE))
    if not referenced_nums:
        return verified
    return [
        c for idx, c in enumerate(verified, start=1)
        if _citation_source_num(c, idx) in referenced_nums
    ]


def _render_structured_answer(
    msg_or_res: dict,
    client: DocuMindClient,
    msg_key: str,
    allow_legacy: bool = False,
) -> None:
    pres = _build_answer_presentation(msg_or_res, anchor_prefix=msg_key, allow_legacy=allow_legacy)
    if pres["summary"]:
        if "```" in pres["summary"]:
            st.markdown('<div class="dm-direct-answer-label">Direct Answer</div>', unsafe_allow_html=True)
            st.markdown(pres["summary"])
        else:
            st.markdown(
                f'<div class="dm-direct-answer"><div class="dm-direct-answer-label">Direct Answer</div>{pres["summary"]}</div>',
                unsafe_allow_html=True,
            )

    if pres["findings"]:
        st.markdown('<div class="dm-evidence-tag">Explained in Document</div>', unsafe_allow_html=True)
        numbered = "\n".join(f"{idx}. {item}" for idx, item in enumerate(pres["findings"], start=1))
        st.markdown(numbered)

    if pres["mentioned_notes"]:
        st.markdown('<div class="dm-evidence-tag">Mentioned / Analytical Notes</div>', unsafe_allow_html=True)
        bullets = "\n".join(f"- {note}" for note in pres["mentioned_notes"])
        st.markdown(bullets)

    if pres["limitations"]:
        safe_lim = html.escape(pres["limitations"])
        st.markdown(
            f'<div class="dm-limitations"><strong>Not Found / Evidence Limitations:</strong> {safe_lim}</div>',
            unsafe_allow_html=True,
        )

    citations = _filter_referenced_citations(
        pres,
        msg_or_res.get("citations") or [],
        allow_legacy=allow_legacy,
    )
    user_role = ((st.session_state.get("user") or {}).get("role") or "user").lower()
    show_diagnostics = user_role in {"developer", "administrator", "researcher"}
    claim_focus = " ".join([pres["summary"], *pres["findings"]])
    _render_evidence_panel(
        citations=citations,
        msg_key=msg_key,
        claim_focus_text=claim_focus,
        show_diagnostics=show_diagnostics,
        allow_legacy=allow_legacy,
    )


def render(client: DocuMindClient) -> None:
    render_page_header(
        "AI Document Chat",
        "Ask questions grounded in your documents with verified page-level citations.",
    )

    try:
        user_sig = _user_cache_key(client)
        docs = [
            d
            for d in cached_list_documents(
                user_sig, client.base_url, client.token or "", page=1, page_size=100
            ).get("items", [])
            if d["processing_status"] == "processed"
        ]
    except APIError as exc:
        st.error(str(exc))
        return

    if not docs:
        render_empty_state(
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
            "No processed documents ready",
            "Upload and process a PDF or DOCX in Document Library before starting a chat.",
        )
        return

    doc_map = {d["original_filename"]: d["id"] for d in docs}
    doc_names = list(doc_map.keys())

    # Document Selection & Mode Bar
    with st.container():
        mode_label = st.radio(
            "Chat Mode",
            ["Single Document", "Multiple Documents", "Entire Document Library"],
            horizontal=True,
        )
        mode = {
            "Single Document": "single",
            "Multiple Documents": "multi",
            "Entire Document Library": "library",
        }[mode_label]

        selected_doc_id = None
        selected_doc_ids = None

        c_sel, c_conv, c_topk = st.columns([3, 2.5, 1])
        with c_sel:
            if mode == "single":
                default_idx = 0
                preselected = st.session_state.get("selected_chat_doc_id")
                if preselected:
                    for i, d in enumerate(docs):
                        if d["id"] == preselected:
                            default_idx = i
                            break
                selected_name = st.selectbox("Document", doc_names, index=default_idx)
                selected_doc_id = doc_map[selected_name]
            elif mode == "multi":
                chosen = st.multiselect(
                    "Documents",
                    doc_names,
                    default=doc_names[: min(2, len(doc_names))],
                )
                selected_doc_ids = [doc_map[n] for n in chosen]
            else:
                st.info(f"Searching across all {len(docs)} processed documents.")

        with c_topk:
            top_k = st.number_input("Top-K", min_value=1, max_value=15, value=5)

        try:
            convs = cached_list_conversations(
                user_sig,
                client.base_url,
                client.token or "",
                document_id=selected_doc_id if mode == "single" else None,
            )
        except APIError:
            convs = []

        with c_conv:
            conv_options = ["+ New Conversation"] + [
                f"#{c['id']}: {c['title']}" for c in convs
            ]
            pending_conv_id = st.session_state.pop("pending_chat_conv_id", None)
            if pending_conv_id is not None:
                for opt in conv_options:
                    if opt.startswith(f"#{pending_conv_id}:"):
                        st.session_state["chat_conv_select"] = opt
                        break
            if st.session_state.get("chat_conv_select") not in conv_options:
                st.session_state["chat_conv_select"] = "+ New Conversation"
            selected_conv_label = st.selectbox(
                "Conversation", conv_options, key="chat_conv_select"
            )
            conv_id = (
                None
                if selected_conv_label == "+ New Conversation"
                else int(selected_conv_label.split(":")[0].lstrip("#"))
            )

        opt1, opt2, opt3, opt4, opt5 = st.columns([1.3, 1.1, 1, 1, 1])
        with opt1:
            use_hybrid = st.checkbox("Hybrid Search (BM25 + FAISS)", value=True)
        with opt2:
            use_rerank = st.checkbox("Reranking", value=True)
        if conv_id is not None:
            with opt3:
                try:
                    st.download_button(
                        "Export PDF",
                        data=client.export_chat(conv_id, "pdf"),
                        file_name=f"chat_{conv_id}.pdf",
                        mime="application/pdf",
                        width="stretch",
                    )
                except APIError:
                    pass
            with opt4:
                try:
                    st.download_button(
                        "Export DOCX",
                        data=client.export_chat(conv_id, "docx"),
                        file_name=f"chat_{conv_id}.docx",
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        width="stretch",
                    )
                except APIError:
                    pass
            with opt5:
                if st.button("Clear Chat", width="stretch"):
                    try:
                        client.delete_conversation(conv_id)
                        st.session_state["chat_conv_select"] = "+ New Conversation"
                        invalidate_user_cache()
                        st.rerun()
                    except APIError as exc:
                        st.error(str(exc))

    st.divider()

    # Load history if active conversation
    messages = []
    if conv_id is not None:
        try:
            hist = client.get_conversation_history(conv_id)
            messages = hist.get("messages", [])
        except APIError as exc:
            st.error(str(exc))

    # Show Suggested Questions cleanly before first message
    suggested_clicked = None
    if not messages:
        st.caption("Suggested questions to get started:")
        sq_cols = st.columns(len(SUGGESTED_QUESTIONS))
        for idx, sq in enumerate(SUGGESTED_QUESTIONS):
            with sq_cols[idx]:
                if st.button(sq, key=f"sq_{idx}", width="stretch"):
                    suggested_clicked = sq
    else:
        for m_idx, msg in enumerate(messages):
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant":
                    _render_structured_answer(msg, client, f"hist_{conv_id}_{m_idx}", allow_legacy=True)
                else:
                    st.markdown(msg["message_text"])

    question = st.chat_input("Ask a question grounded in your documents...") or suggested_clicked
    if question:
        if mode == "multi" and not selected_doc_ids:
            st.warning("Please select at least one document.")
            return
        req_id = uuid.uuid4().hex
        if st.session_state.get("last_chat_request_id") == req_id:
            return
        st.session_state["last_chat_request_id"] = req_id
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving evidence and verifying citations..."):
                try:
                    res = client.ask_question(
                        question=question,
                        document_id=selected_doc_id,
                        document_ids=selected_doc_ids,
                        mode=mode,
                        conversation_id=conv_id,
                        request_id=req_id,
                        top_k=int(top_k),
                        use_hybrid=use_hybrid,
                        use_rerank=use_rerank,
                    )
                    st.session_state["pending_chat_conv_id"] = res["conversation_id"]
                    invalidate_user_cache()
                    st.rerun()
                except APIError as exc:
                    st.error(str(exc))

    _inject_citation_scroll_handler()

    if st.session_state.get("active_page_view"):
        st.divider()
        st.subheader("Source Document Viewer")
        pv = st.session_state["active_page_view"]
        render_page_viewer(
            client,
            pv["document_id"],
            pv["page_number"],
            highlight=pv.get("highlight"),
            key_prefix="chat_pv",
        )
