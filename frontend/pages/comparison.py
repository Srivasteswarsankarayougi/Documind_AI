"""Document Comparison page: selected document cards, side-by-side diffs, and AI summary."""

import plotly.express as px
import streamlit as st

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
    cached_list_comparisons,
    cached_list_documents,
    invalidate_user_cache,
)


def _render_comparison_result(comp: dict, client: DocuMindClient) -> None:
    st.subheader(comp["comparison_title"])
    st.caption(f"Compared: {', '.join(comp.get('document_names', []))}")

    added = comp.get("added_clauses", [])
    removed = comp.get("removed_clauses", [])
    modified = comp.get("modified_clauses", [])
    unrelated = comp.get("unrelated_clauses", [])
    uncertain = comp.get("uncertain_clauses", [])
    raw_meta = comp.get("raw_metadata") or {}
    total_added = int(raw_meta.get("total_added", len(added)))
    total_removed = int(raw_meta.get("total_removed", len(removed)))
    total_modified = int(raw_meta.get("total_modified", len(modified)))
    total_unrelated = int(raw_meta.get("total_unrelated", len(unrelated)))
    total_uncertain = int(raw_meta.get("total_uncertain", len(uncertain)))
    total_unchanged = int(raw_meta.get("total_unchanged", 0))
    total_compared = int(
        raw_meta.get(
            "total_compared_provisions",
            total_unchanged + total_modified + total_added + total_removed + total_uncertain + total_unrelated,
        )
    )

    if comp.get("documents_unrelated"):
        dom_sim = raw_meta.get("domain_similarity", 0.0)
        st.warning(
            f"Different Subject Domains Detected (domain similarity: {dom_sim}). "
            "These documents cover unrelated topics and have no corresponding modified clauses."
        )

    st.caption(
        f"Compared Provisions: **{total_compared}** "
        f"(Unchanged: {total_unchanged} · Modified: {total_modified} · Added: {total_added} · "
        f"Removed: {total_removed} · Uncertain: {total_uncertain} · Unrelated: {total_unrelated})"
    )

    m1, m2, m3 = st.columns(3)
    with m1:
        render_metric_card("Added Clauses", total_added, "New content", "#16A34A")
    with m2:
        render_metric_card("Removed Clauses", total_removed, "Deleted content", "#DC2626")
    with m3:
        render_metric_card("Modified Clauses", total_modified, "Changed statements", "#D97706")

    e1, e2, _ = st.columns([1, 1, 4])
    with e1:
        try:
            st.download_button(
                "Export PDF",
                data=client.export_comparison(comp["id"], "pdf"),
                file_name=f"comparison_{comp['id']}.pdf",
                mime="application/pdf",
                width="stretch",
            )
        except APIError:
            pass
    with e2:
        try:
            st.download_button(
                "Export DOCX",
                data=client.export_comparison(comp["id"], "docx"),
                file_name=f"comparison_{comp['id']}.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                width="stretch",
            )
        except APIError:
            pass

    st.markdown("### Executive Summary (AI Interpretation)")
    st.info(comp.get("executive_summary", ""))

    fig = px.bar(
        x=["Added", "Removed", "Modified", "Unrelated"],
        y=[total_added, total_removed, total_modified, total_unrelated],
        color=["Added", "Removed", "Modified", "Unrelated"],
        color_discrete_map={
            "Added": "#22C55E",
            "Removed": "#EF4444",
            "Modified": "#F59E0B",
            "Unrelated": "#64748B",
        },
        labels={"x": "Change Type", "y": "Clause Count"},
        title="Verified Textual Differences",
    )
    dark_plotly_layout(fig, height=240)
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, width="stretch")

    tab_mod, tab_add, tab_rem, tab_unc, tab_unrel, tab_imp = st.tabs(
        [
            f"Modified ({total_modified})",
            f"Added ({total_added})",
            f"Removed ({total_removed})",
            f"Uncertain ({total_uncertain})",
            f"Unrelated ({total_unrelated})",
            "AI Implications",
        ]
    )

    with tab_mod:
        if not modified:
            st.write("No modified clauses detected.")
        for item in modified:
            raw_text = item["text"]
            before_txt = raw_text
            after_txt = ""
            if "BEFORE:" in raw_text and "\nAFTER:" in raw_text:
                parts = raw_text.split("\nAFTER:", 1)
                before_txt = parts[0].replace("BEFORE:", "", 1).strip()
                after_txt = parts[1].strip()

            rule_tag = f" &bull; {item['rule_number']}" if item.get("rule_number") else ""
            conf_tag = f" &bull; {item['confidence']}" if item.get("confidence") else ""
            if item.get("change_summary"):
                st.caption(f"Change: {item['change_summary']}")
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown(
                    f'<div class="dm-card" style="border-left:3px solid #DC2626;">'
                    f'<strong>Original: {item["source_document"]} (Page {item.get("page_number")}){rule_tag}{conf_tag}</strong><br/>'
                    f'{before_txt}</div>',
                    unsafe_allow_html=True,
                )
            with c_right:
                st.markdown(
                    f'<div class="dm-card" style="border-left:3px solid #16A34A;">'
                    f'<strong>Updated: {item.get("target_document")} (Page {item.get("target_page_number")}){rule_tag}</strong><br/>'
                    f'{after_txt or raw_text}</div>',
                    unsafe_allow_html=True,
                )

    with tab_add:
        if not added:
            st.write("No added clauses detected.")
        for item in added:
            rule_tag = f" &bull; {item['rule_number']}" if item.get("rule_number") else ""
            st.markdown(
                f'<div class="dm-card" style="border-left:3px solid #16A34A;">'
                f'<strong>{item["source_document"]} (Page {item.get("page_number")}){rule_tag}</strong><br/>'
                f'{item["text"]}</div>',
                unsafe_allow_html=True,
            )

    with tab_rem:
        if not removed:
            st.write("No removed clauses detected.")
        for item in removed:
            rule_tag = f" &bull; {item['rule_number']}" if item.get("rule_number") else ""
            st.markdown(
                f'<div class="dm-card" style="border-left:3px solid #DC2626;">'
                f'<strong>{item["source_document"]} (Page {item.get("page_number")}){rule_tag}</strong><br/>'
                f'{item["text"]}</div>',
                unsafe_allow_html=True,
            )

    with tab_unc:
        if not uncertain:
            st.write("No uncertain matches.")
        for item in uncertain:
            rule_tag = f" &bull; {item['rule_number']}" if item.get("rule_number") else ""
            conf_tag = f" &bull; {item['confidence']}" if item.get("confidence") else ""
            st.markdown(
                f'<div class="dm-card" style="border-left:3px solid #D97706;">'
                f'<strong>{item["source_document"]} (p.{item.get("page_number")}) vs {item.get("target_document")} (p.{item.get("target_page_number")}){rule_tag}{conf_tag}</strong><br/>'
                f'{item["text"]}</div>',
                unsafe_allow_html=True,
            )

    with tab_unrel:
        if not unrelated:
            st.write("No unrelated-domain clauses detected.")
        for item in unrelated:
            st.markdown(
                f'<div class="dm-card" style="border-left:3px solid #64748B;">'
                f'<strong>{item["source_document"]} (Page {item.get("page_number")})</strong><br/>'
                f'{item["text"]}</div>',
                unsafe_allow_html=True,
            )

    with tab_imp:
        imps = comp.get("ai_implications", [])
        if not imps:
            st.write("No additional AI implications generated.")
        for imp in imps:
            st.markdown(f"- {imp}")


def render(client: DocuMindClient) -> None:
    render_page_header(
        "Document Comparison",
        "Compare two or more documents with verified textual diffs and AI semantic interpretation.",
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

    if len(docs) < 2:
        render_empty_state(
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="17 1 21 5 17 9"/><path d="M3 11V9a4 4 0 0 1 4-4h14"/><polyline points="7 23 3 19 7 15"/><path d="M21 13v2a4 4 0 0 1-4 4H3"/></svg>',
            "At least two processed documents required",
            "Upload and process two or more documents in Document Library to run a comparison.",
        )
        return

    doc_map = {f"{d['original_filename']} (#{d['id']})": d for d in docs}
    doc_labels = list(doc_map.keys())
    c_orig, c_upd = st.columns(2)
    with c_orig:
        orig_label = st.selectbox(
            "Original Document (Base)",
            options=doc_labels,
            index=min(1, len(doc_labels) - 1),
            key="comp_orig_select",
        )
    with c_upd:
        upd_label = st.selectbox(
            "Updated Document (Target)",
            options=doc_labels,
            index=0,
            key="comp_upd_select",
        )
    selected_labels = [orig_label, upd_label]
    same_doc_selected = doc_map[orig_label]["id"] == doc_map[upd_label]["id"]
    if same_doc_selected:
        st.warning("Please select two distinct documents for Original and Updated.")

    if selected_labels and not same_doc_selected:
        sel_cols = st.columns(2)
        for idx, lbl in enumerate(selected_labels):
            d = doc_map[lbl]
            with sel_cols[idx]:
                role_tag = "Original (Base)" if idx == 0 else "Updated (Target)"
                st.markdown(
                    f'<div class="dm-card" style="padding:0.75rem 0.95rem;">'
                    f'<span class="dm-badge dm-badge-info">{role_tag}</span><br/>'
                    f'<strong style="font-size:0.88rem;">{file_type_badge(d["file_type"])} {d["original_filename"]}</strong><br/>'
                    f'<small style="color:var(--dm-muted);">{d["page_count"]} pages &bull; {d["chunk_count"]} chunks</small>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

    c_t, c_q = st.columns(2)
    with c_t:
        title = st.text_input("Comparison Title (optional)", placeholder="e.g., Company Policy 2025 vs 2026")
    with c_q:
        question = st.text_input(
            "Focus Question (optional)",
            placeholder="e.g., What are the major changes between these policies?",
        )

    if st.button("Compare Selected Documents", type="primary", disabled=same_doc_selected):
        doc_ids = [doc_map[lbl]["id"] for lbl in selected_labels]
        with st.spinner("Computing textual diffs and generating AI comparison summary..."):
            try:
                comp = client.compare_documents(
                    document_ids=doc_ids,
                    comparison_title=title.strip() or None,
                    question=question.strip() or None,
                )
                st.session_state["active_comparison"] = comp
                invalidate_user_cache()
            except APIError as exc:
                st.error(str(exc))

    if "active_comparison" in st.session_state:
        st.divider()
        _render_comparison_result(st.session_state["active_comparison"], client)

    try:
        history = cached_list_comparisons(user_sig, client.base_url, client.token or "")
        if history:
            st.divider()
            st.subheader("Saved Comparisons")
            for c in history[:5]:
                if st.button(f"Open: {c['comparison_title']} (#{c['id']})", key=f"open_comp_{c['id']}"):
                    st.session_state["active_comparison"] = c
                    st.rerun()
    except APIError:
        pass
