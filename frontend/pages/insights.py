"""Document Insights & Multi-Level Summarization page."""

import streamlit as st

from frontend.components.ui import (
    render_empty_state,
    render_metric_card,
    render_page_header,
)
from frontend.services.api_client import (
    APIError,
    DocuMindClient,
    _user_cache_key,
    cached_list_documents,
)


def render(client: DocuMindClient) -> None:
    render_page_header(
        "Document Insights & Summaries",
        "Extract entities, dates, financial amounts, key findings, obligations, and exportable reports.",
    )

    try:
        docs = [
            d
            for d in cached_list_documents(
                _user_cache_key(client), client.base_url, client.token or "", page=1, page_size=100
            ).get("items", [])
            if d["processing_status"] == "processed"
        ]
    except APIError as exc:
        st.error(str(exc))
        return

    if not docs:
        render_empty_state(
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2L15 8.5L22 9.3L17 14L18.2 21L12 17.5L5.8 21L7 14L2 9.3L9 8.5L12 2Z"/></svg>',
            "No processed documents available",
            "Upload and process a PDF or DOCX in Document Library to generate summaries and insights.",
        )
        return

    doc_map = {d["original_filename"]: d["id"] for d in docs}
    selected_name = st.selectbox("Select Document", list(doc_map.keys()))
    doc_id = doc_map[selected_name]

    tab_ins, tab_sum = st.tabs(["Structured Insights & Entities", "Multi-Level Summary"])

    with tab_ins:
        col_btn2, col_ref2, col_pdf2, col_docx2 = st.columns([2, 1.5, 1, 1])
        with col_btn2:
            run_ins = st.button("Extract Insights", type="primary", width="stretch")
        with col_ref2:
            force_ins = st.checkbox("Force Refresh", key="force_ins")

        if run_ins:
            with st.spinner("Extracting entities, dates, amounts, risks, and obligations..."):
                try:
                    insights = client.get_insights(doc_id, force_refresh=force_ins)
                    st.session_state[f"insights_{doc_id}"] = insights
                except APIError as exc:
                    st.error(str(exc))

        insights = st.session_state.get(f"insights_{doc_id}")
        if insights:
            with col_pdf2:
                try:
                    st.download_button(
                        "PDF",
                        data=client.export_insights(doc_id, "pdf"),
                        file_name=f"insights_{doc_id}.pdf",
                        mime="application/pdf",
                        width="stretch",
                    )
                except APIError:
                    pass
            with col_docx2:
                try:
                    st.download_button(
                        "DOCX",
                        data=client.export_insights(doc_id, "docx"),
                        file_name=f"insights_{doc_id}.docx",
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        width="stretch",
                    )
                except APIError:
                    pass

            entities_dict = insights.get("extracted_entities", {})
            total_entities = sum(len(v) for v in entities_dict.values())
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                render_metric_card("Key Topics", len(insights.get("main_topics", [])), accent_color="#4F46E5")
            with m2:
                render_metric_card("Entities", total_entities, accent_color="#2563EB")
            with m3:
                render_metric_card("Dates & Deadlines", len(insights.get("important_dates_and_deadlines", [])), accent_color="#D97706")
            with m4:
                render_metric_card("Risks & Obligations", len(insights.get("risks_mentioned", [])) + len(insights.get("obligations_mentioned", [])), accent_color="#DC2626")

            st.markdown("#### Main Topics")
            topics = insights.get("main_topics", [])
            if topics:
                pills = " ".join(f'<span class="dm-badge dm-badge-info">{t}</span>' for t in topics)
                st.markdown(pills, unsafe_allow_html=True)
            else:
                st.write("None identified.")

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### Key Findings (From Document)")
                for f in insights.get("key_findings_from_document", []):
                    st.markdown(f"- {f}")
                st.markdown("#### Important Dates & Deadlines")
                for d in insights.get("important_dates_and_deadlines", []):
                    st.markdown(f"- {d}")
                st.markdown("#### Financial Amounts & Terms")
                for a in insights.get("important_amounts_and_terms", []):
                    st.markdown(f"- {a}")
            with c2:
                st.markdown("#### Extracted Entities")
                for cat, vals in entities_dict.items():
                    st.markdown(f"**{cat.title()}:** {', '.join(vals) if vals else 'None'}")
                st.markdown("#### Risks Mentioned")
                for r in insights.get("risks_mentioned", []):
                    st.markdown(f"- {r}")
                st.markdown("#### Obligations Mentioned")
                for o in insights.get("obligations_mentioned", []):
                    st.markdown(f"- {o}")

            st.divider()
            st.markdown("#### AI-Generated Recommendations")
            for rec in insights.get("ai_recommendations", []):
                st.info(rec)

    with tab_sum:
        col_btn, col_ref, col_pdf, col_docx = st.columns([2, 1.5, 1, 1])
        with col_btn:
            run_sum = st.button("Generate Summary", type="primary", width="stretch")
        with col_ref:
            force_sum = st.checkbox("Force Refresh", key="force_sum")

        if run_sum:
            with st.spinner("Generating grounded multi-level summary..."):
                try:
                    summary = client.summarize_document(doc_id, force_refresh=force_sum)
                    st.session_state[f"summary_{doc_id}"] = summary
                except APIError as exc:
                    st.error(str(exc))

        summary = st.session_state.get(f"summary_{doc_id}")
        if summary:
            with col_pdf:
                try:
                    st.download_button(
                        "PDF",
                        data=client.export_summary(doc_id, "pdf"),
                        file_name=f"summary_{doc_id}.pdf",
                        mime="application/pdf",
                        width="stretch",
                    )
                except APIError:
                    pass
            with col_docx:
                try:
                    st.download_button(
                        "DOCX",
                        data=client.export_summary(doc_id, "docx"),
                        file_name=f"summary_{doc_id}.docx",
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        width="stretch",
                    )
                except APIError:
                    pass

            st.subheader("Executive Summary")
            st.info(summary.get("short_summary", ""))

            st.subheader("Detailed Summary")
            st.write(summary.get("detailed_summary", ""))

            if summary.get("section_wise_summary"):
                st.subheader("Section-Wise Summary")
                for sec in summary["section_wise_summary"]:
                    st.markdown(
                        f'<div class="dm-card"><strong>{sec["section_title"]}</strong> '
                        f'<span class="dm-badge dm-badge-neutral">{sec.get("page_range") or "N/A"}</span><br/>'
                        f'<div style="margin-top:0.35rem;">{sec["summary"]}</div></div>',
                        unsafe_allow_html=True,
                    )

            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Key Points")
                for p in summary.get("key_points", []):
                    st.markdown(f"- {p}")
                st.subheader("Important Findings")
                for f in summary.get("important_findings", []):
                    st.markdown(f"- {f}")
            with c2:
                st.subheader("Important Dates & Entities")
                for d in summary.get("important_dates_and_entities", []):
                    st.markdown(f"- {d}")
                st.subheader("Action Items")
                for a in summary.get("action_items", []):
                    st.markdown(f"- {a}")
