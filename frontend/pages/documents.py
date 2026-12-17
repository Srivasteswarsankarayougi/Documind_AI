"""Document Library page: SaaS upload card, search/filter/sort, preview, and delete confirmation."""

import time

import streamlit as st

from frontend.components.page_viewer import render_page_viewer
from frontend.components.styles import status_badge
from frontend.components.ui import file_type_badge, render_empty_state, render_page_header
from frontend.services.api_client import (
    APIError,
    DocuMindClient,
    _user_cache_key,
    cached_list_documents,
    invalidate_user_cache,
)

CATEGORIES = ["General", "Legal", "Contracts", "HR", "Finance", "Technical", "Research"]


def render(client: DocuMindClient) -> None:
    render_page_header(
        "Document Library",
        "Manage, search and explore your knowledge base.",
    )

    # Upload Card
    with st.expander("Upload Documents (PDF / DOCX)", expanded=True):
        st.markdown(
            '<div class="dm-upload-hero">'
            '<svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="#818CF8" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>'
            '<div class="dm-upload-title">Drag and drop your files here</div>'
            '<div class="dm-upload-sub">Supported formats: PDF and DOCX &bull; Maximum file size: 200 MB</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        u_col, cat_col = st.columns([3, 1])
        with u_col:
            uploaded_files = st.file_uploader(
                "Choose PDF or DOCX files",
                type=["pdf", "docx"],
                accept_multiple_files=True,
                label_visibility="collapsed",
            )
        with cat_col:
            category = st.selectbox("Category", CATEGORIES)

        if uploaded_files and st.button("Upload & Index Documents", type="primary"):
            payload = [
                (f.name, f.getvalue(), f.type or "application/octet-stream")
                for f in uploaded_files
            ]
            with st.spinner("Uploading and indexing documents..."):
                try:
                    created = client.upload_documents(payload, sync=False, category=category)
                    st.success(f"Uploaded {len(created)} document(s). Indexing in progress...")
                    progress = st.progress(0)
                    for step in range(1, 6):
                        time.sleep(0.7)
                        progress.progress(step * 20)
                        statuses = [
                            client.get_document_status(d["id"])["processing_status"]
                            for d in created
                        ]
                        if all(s in ("processed", "failed") for s in statuses):
                            progress.progress(100)
                            break
                    invalidate_user_cache()
                    st.rerun()
                except APIError as exc:
                    st.error(str(exc))

    # Library Controls
    try:
        data = cached_list_documents(
            _user_cache_key(client), client.base_url, client.token or "", page=1, page_size=100
        )
        docs = data.get("items", [])
    except APIError as exc:
        st.error(str(exc))
        return

    head_l, head_r = st.columns([5, 1])
    with head_l:
        st.subheader(f"Knowledge Base ({len(docs)})")
    with head_r:
        if st.button("Refresh", icon=":material/refresh:", width="stretch"):
            invalidate_user_cache()
            st.rerun()

    if not docs:
        render_empty_state(
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg>',
            "No documents yet",
            "Upload a PDF or DOCX above to start extracting intelligence and chatting with your files.",
        )
        return

    f1, f2, f3, f4 = st.columns([2.4, 1.3, 1.3, 1.3])
    with f1:
        name_filter = st.text_input("Search", placeholder="Search documents by filename...", label_visibility="collapsed")
    with f2:
        cat_options = ["All Categories"] + sorted({d.get("category") or "General" for d in docs})
        cat_filter = st.selectbox("Category Filter", cat_options, label_visibility="collapsed")
    with f3:
        status_filter = st.selectbox(
            "Status Filter",
            ["All Statuses", "processed", "pending", "processing", "failed"],
            label_visibility="collapsed",
        )
    with f4:
        sort_by = st.selectbox(
            "Sort",
            ["Newest", "Oldest", "Filename (A-Z)"],
            label_visibility="collapsed",
        )

    filtered = [
        d
        for d in docs
        if (not name_filter.strip() or name_filter.strip().lower() in d["original_filename"].lower())
        and (cat_filter == "All Categories" or (d.get("category") or "General") == cat_filter)
        and (status_filter == "All Statuses" or d["processing_status"] == status_filter)
    ]

    if sort_by == "Oldest":
        filtered.sort(key=lambda x: x["created_at"])
    elif sort_by == "Filename (A-Z)":
        filtered.sort(key=lambda x: x["original_filename"].lower())
    else:
        filtered.sort(key=lambda x: x["created_at"], reverse=True)

    if not filtered:
        render_empty_state(
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>',
            "No matching documents",
            "Try adjusting your search or filter criteria.",
        )
        return

    page_size = 15
    total_pages = max(1, (len(filtered) + page_size - 1) // page_size)
    cur_page = st.number_input("Page", min_value=1, max_value=total_pages, value=1) if total_pages > 1 else 1
    start_i = (int(cur_page) - 1) * page_size
    page_docs = filtered[start_i : start_i + page_size]

    for doc in page_docs:
        size_kb = round(doc["file_size"] / 1024, 1)
        ocr_pill = '<span class="dm-badge dm-badge-info">OCR</span>' if doc.get("ocr_used") else ""
        tbl_pill = (
            f'<span class="dm-badge dm-badge-info">{doc.get("table_count")} Tables</span>'
            if doc.get("table_count")
            else ""
        )
        cat_pill = f'<span class="dm-badge dm-badge-neutral">{doc.get("category") or "General"}</span>'

        c1, c2, c3, c4 = st.columns([4.6, 1.1, 1.1, 1.1])
        with c1:
            st.markdown(
                f'<div style="padding:0.25rem 0;">'
                f'{file_type_badge(doc["file_type"])} &nbsp; '
                f'<strong style="font-size:0.95rem;color:var(--dm-text);">{doc["original_filename"]}</strong> &nbsp; '
                f'{status_badge(doc["processing_status"])} {cat_pill} {ocr_pill} {tbl_pill}'
                f'<div style="font-size:0.8rem;color:var(--dm-muted);margin-top:0.2rem;">'
                f'{size_kb} KB &bull; {doc["page_count"]} pages &bull; {doc["chunk_count"]} chunks &bull; Uploaded {doc["created_at"][:10]}'
                f"</div></div>",
                unsafe_allow_html=True,
            )
            if doc.get("error_message"):
                st.error(doc["error_message"])
            elif doc["processing_status"] == "processing":
                st.caption("Indexing in background — large PDFs may take 1–2 min on Gemini Free Tier. Click Refresh to check.")

        with c2:
            if doc["processing_status"] == "processed":
                if st.button("Preview", icon=":material/visibility:", key=f"prev_{doc['id']}", width="stretch"):
                    st.session_state["lib_preview"] = {"document_id": doc["id"], "page_number": 1}
            elif doc["processing_status"] in ("pending", "failed", "processing"):
                btn_lbl = "Retry" if doc["processing_status"] == "processing" else "Process"
                if st.button(btn_lbl, icon=":material/play_arrow:", key=f"proc_{doc['id']}", width="stretch"):
                    with st.spinner("Processing..."):
                        try:
                            client.reprocess_document(doc["id"])
                            invalidate_user_cache()
                            st.rerun()
                        except APIError as exc:
                            st.error(str(exc))

        with c3:
            if doc["processing_status"] == "processed":
                if st.button("Chat", icon=":material/chat:", key=f"chat_{doc['id']}", width="stretch"):
                    st.session_state["selected_chat_doc_id"] = doc["id"]
                    st.session_state["nav_page"] = "AI Document Chat"
                    st.rerun()

        with c4:
            if st.button("Delete", icon=":material/delete:", key=f"del_req_{doc['id']}", width="stretch"):
                st.session_state[f"confirm_del_{doc['id']}"] = True

        # Inline confirmation dialog before deletion
        if st.session_state.get(f"confirm_del_{doc['id']}"):
            conf_l, conf_y, conf_n = st.columns([4, 1, 1])
            with conf_l:
                st.warning(f"Confirm deletion of **{doc['original_filename']}**? This removes the file, chunks, and vector index.")
            with conf_y:
                if st.button("Confirm", key=f"del_yes_{doc['id']}", type="primary", width="stretch"):
                    try:
                        client.delete_document(doc["id"])
                        st.session_state.pop(f"confirm_del_{doc['id']}", None)
                        invalidate_user_cache()
                        st.success(f"Deleted '{doc['original_filename']}'.")
                        st.rerun()
                    except APIError as exc:
                        st.error(str(exc))
            with conf_n:
                if st.button("Cancel", key=f"del_no_{doc['id']}", width="stretch"):
                    st.session_state.pop(f"confirm_del_{doc['id']}", None)
                    st.rerun()

        st.markdown("<hr style='margin:0.35rem 0;border-color:var(--dm-border);'/>", unsafe_allow_html=True)

    if st.session_state.get("lib_preview"):
        st.divider()
        pv = st.session_state["lib_preview"]
        render_page_viewer(
            client,
            pv["document_id"],
            pv["page_number"],
            key_prefix="lib_pv",
        )
