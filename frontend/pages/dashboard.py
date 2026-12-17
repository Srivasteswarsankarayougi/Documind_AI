"""Dashboard page: clean SaaS overview, real DB metrics, status chart, and hybrid search."""

import plotly.express as px
import streamlit as st

from frontend.components.page_viewer import render_page_viewer
from frontend.components.styles import status_badge
from frontend.components.ui import (
    dark_plotly_layout,
    file_type_badge,
    render_empty_state,
    render_metric_card,
    render_page_header,
)
from frontend.services.api_client import (
    APIError,
    DocuMindClient,
    _user_cache_key,
    cached_dashboard_summary,
    cached_list_conversations,
)


def render(client: DocuMindClient) -> None:
    user = st.session_state.get("user") or {}
    username = user.get("username", "User")
    role = (user.get("role") or "user").title()

    render_page_header(
        f"Welcome back, {username}",
        "Monitor your knowledge base, recent activity, and search across all documents.",
        badge_text=role,
    )

    try:
        user_sig = _user_cache_key(client)
        summary = cached_dashboard_summary(user_sig, client.base_url, client.token or "")
        recent_convs = cached_list_conversations(user_sig, client.base_url, client.token or "")
    except APIError as exc:
        st.error(str(exc))
        return

    status_counts = summary.get("status_counts") or {}
    total_docs = summary.get("total_documents", 0)
    processed_docs = summary.get("processed_documents", 0)
    pending_docs = status_counts.get("pending", 0) + status_counts.get("processing", 0)
    total_convs = summary.get("total_conversations", 0)
    failed_docs = summary.get("failed_documents", 0)
    recent_docs = summary.get("recent_documents", [])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Total Documents", total_docs, "Uploaded files", "#6366F1")
    with c2:
        render_metric_card("Processed", processed_docs, "Ready for RAG & insights", "#22C55E")
    with c3:
        render_metric_card(
            "Pending",
            pending_docs,
            f"{failed_docs} failed" if failed_docs else "Queue clear",
            "#F59E0B",
        )
    with c4:
        render_metric_card(
            "Conversations",
            total_convs,
            f"{summary.get('total_comparisons', 0)} comparisons",
            "#818CF8",
        )

    qa1, qa2, qa3 = st.columns(3)
    with qa1:
        if st.button("Upload Documents", icon=":material/upload_file:", width="stretch", type="primary"):
            st.session_state["nav_page"] = "Document Library"
            st.rerun()
    with qa2:
        if st.button("Ask AI Document Chat", icon=":material/chat:", width="stretch"):
            st.session_state["nav_page"] = "AI Document Chat"
            st.rerun()
    with qa3:
        if st.button("Compare Documents", icon=":material/compare_arrows:", width="stretch"):
            st.session_state["nav_page"] = "Document Comparison"
            st.rerun()

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    # Global Hybrid Knowledge Search
    with st.container():
        st.subheader("Global Knowledge Search")
        s_col, f_type, f_cat, f_hyb = st.columns([4, 1.1, 1.3, 1.1])
        with s_col:
            search_query = st.text_input(
                "Search query",
                placeholder="Search across all authorized documents (semantic + BM25)...",
                label_visibility="collapsed",
            )
        with f_type:
            file_type_filter = st.selectbox("Type", ["All", "PDF", "DOCX"], label_visibility="collapsed")
        with f_cat:
            categories = ["All"] + (summary.get("categories") or ["General"])
            cat_filter = st.selectbox("Category", categories, label_visibility="collapsed")
        with f_hyb:
            use_hybrid = st.checkbox("Hybrid RRF", value=True)

        if search_query.strip():
            with st.spinner("Searching across your knowledge base..."):
                try:
                    res = client.search_documents(
                        search_query.strip(),
                        top_k=8,
                        file_type=file_type_filter,
                        category=cat_filter,
                        use_hybrid=use_hybrid,
                    )
                    hits = res.get("results", [])
                    if not hits:
                        st.info("No matching passages found for your query and filters.")
                    else:
                        for idx, hit in enumerate(hits):
                            st.markdown(
                                f'<div class="dm-citation">'
                                f'<div class="dm-citation-meta">{hit["document_name"]} &bull; Page {hit["page_number"]} &bull; Score {hit["score"]}</div>'
                                f'{hit["excerpt"]}</div>',
                                unsafe_allow_html=True,
                            )
                            if st.button(
                                f"Open Page {hit['page_number']} in {hit['document_name']}",
                                key=f"dash_open_{idx}_{hit['chunk_id']}",
                            ):
                                st.session_state["active_page_view"] = {
                                    "document_id": hit["document_id"],
                                    "page_number": hit["page_number"],
                                    "highlight": hit["excerpt"][:120],
                                }
                except APIError as exc:
                    st.error(str(exc))

    if st.session_state.get("active_page_view"):
        st.divider()
        pv = st.session_state["active_page_view"]
        render_page_viewer(
            client,
            pv["document_id"],
            pv["page_number"],
            highlight=pv.get("highlight"),
            key_prefix="dash_pv",
        )

    st.divider()
    col_status, col_docs, col_act = st.columns([1.1, 1.3, 1.1])

    with col_status:
        st.subheader("Processing Status")
        if status_counts:
            fig = px.pie(
                names=[s.title() for s in status_counts.keys()],
                values=list(status_counts.values()),
                hole=0.55,
                color_discrete_sequence=["#22C55E", "#6366F1", "#F59E0B", "#EF4444"],
            )
            dark_plotly_layout(fig, height=240)
            st.plotly_chart(fig, width="stretch")
        else:
            render_empty_state(
                '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/></svg>',
                "No status data",
                "Upload documents to view processing status.",
            )

    with col_docs:
        st.subheader("Recent Documents")
        if recent_docs:
            for d in recent_docs[:5]:
                st.markdown(
                    f'<div class="dm-card" style="padding:0.75rem 0.95rem;margin-bottom:0.55rem;">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;">'
                    f'<span style="font-weight:600;font-size:0.88rem;">{file_type_badge(d["file_type"])} {d["original_filename"]}</span>'
                    f'{status_badge(d["processing_status"])}'
                    f"</div>"
                    f'<div style="font-size:0.78rem;color:var(--dm-muted);margin-top:0.25rem;">'
                    f'{d.get("category") or "General"} &bull; {d["page_count"]} pages &bull; {d["chunk_count"]} chunks</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
        else:
            render_empty_state(
                '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>',
                "No recent documents",
                "Your uploaded files will appear here.",
            )

    with col_act:
        st.subheader("Recent Activity")
        if recent_convs:
            for conv in recent_convs[:5]:
                st.markdown(
                    f'<div class="dm-card" style="padding:0.75rem 0.95rem;margin-bottom:0.55rem;">'
                    f'<div style="font-weight:600;font-size:0.86rem;">{conv["title"]}</div>'
                    f'<div style="font-size:0.76rem;color:var(--dm-muted);margin-top:0.2rem;">'
                    f'Mode: {conv.get("mode", "single").title()} &bull; {str(conv["updated_at"])[:10]}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
        else:
            render_empty_state(
                '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
                "No chat activity",
                "Start a conversation in AI Document Chat.",
            )
