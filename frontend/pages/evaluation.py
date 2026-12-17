"""RAG Evaluation Dashboard: Dataset Management, Retrieval & E2E Diagnostics, and Run History."""

import json
import re

import plotly.express as px
import streamlit as st

from frontend.components.ui import (
    dark_plotly_layout,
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

CATEGORIES = ["factual", "conceptual", "summary", "multi_page", "comparative", "unanswerable"]
DIFFICULTIES = ["easy", "medium", "hard"]


def _parse_int_list(raw: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", raw or "")]


def _render_run_results(res: dict, client: DocuMindClient) -> None:
    metrics = res.get("metrics", {})
    st.subheader(f"Evaluation Results: {res.get('document_name')}")
    if res.get("run_id"):
        e1, e2, e3, _ = st.columns([1, 1, 1, 3])
        with e1:
            try:
                st.download_button(
                    "Export PDF",
                    data=client.export_eval_run(res["run_id"], "pdf"),
                    file_name=f"eval_run_{res['run_id']}.pdf",
                    mime="application/pdf",
                    width="stretch",
                )
            except APIError:
                pass
        with e2:
            try:
                st.download_button(
                    "Export CSV",
                    data=client.export_eval_run(res["run_id"], "csv"),
                    file_name=f"eval_run_{res['run_id']}.csv",
                    mime="text/csv",
                    width="stretch",
                )
            except APIError:
                pass
        with e3:
            try:
                st.download_button(
                    "Export JSON",
                    data=client.export_eval_run(res["run_id"], "json"),
                    file_name=f"eval_run_{res['run_id']}.json",
                    mime="application/json",
                    width="stretch",
                )
            except APIError:
                pass

    m_cols = st.columns(max(len(metrics), 1))
    for col, (k, v) in zip(m_cols, metrics.items()):
        with col:
            label = k.replace("_", " ").title()
            st.metric(label, "N/A" if v is None else str(v))

    numeric_metrics = {
        k.replace("_", " ").title(): float(v)
        for k, v in metrics.items()
        if isinstance(v, (int, float))
        and k not in ("evaluated_cases", "total_cases", "unanswerable_skipped")
    }
    if numeric_metrics:
        fig = px.bar(
            x=list(numeric_metrics.keys()),
            y=list(numeric_metrics.values()),
            range_y=[0, 1.05],
            labels={"x": "Metric", "y": "Score (0.0 - 1.0)"},
            title="RAG Quality Metrics",
            color_discrete_sequence=["#6366F1"],
        )
        dark_plotly_layout(fig, height=280)
        st.plotly_chart(fig, width="stretch")

    st.subheader("Per-Case Diagnostics & Retrieved Evidence")
    for idx, c in enumerate(res.get("cases", []), start=1):
        with st.expander(f"Case {idx}: {c.get('question')} ({c.get('category', 'factual')})", expanded=True):
            if c.get("note"):
                st.info(c["note"])
                continue
            d1, d2 = st.columns(2)
            with d1:
                st.write("**Expected Pages:**", c.get("expected_pages") or "Any / Keyword-based")
                if "retrieved_pages" in c:
                    st.write("**Retrieved Pages (Chunk Order):**", c.get("retrieved_pages"))
                    st.write("**Unique Retrieved Pages:**", c.get("unique_retrieved_pages"))
                if "cited_pages" in c:
                    st.write("**Cited Pages:**", c.get("cited_pages"))
            with d2:
                if "precision_at_k" in c:
                    st.write(
                        f"**Chunk P@K:** {c.get('precision_at_k')} | "
                        f"**Page P@K:** {c.get('page_precision_at_k')} | "
                        f"**R@K:** {c.get('recall_at_k')} | "
                        f"**RR:** {c.get('reciprocal_rank')}"
                    )
                if "citation_accuracy" in c:
                    st.write(
                        f"**Citation Accuracy:** {c.get('citation_accuracy')} | "
                        f"**Grounded:** {c.get('grounded')}"
                    )

            if c.get("retrieved_chunks"):
                st.markdown("**Retrieved Chunks (Inspect why a chunk matched or missed ground truth):**")
                for ch in c["retrieved_chunks"]:
                    badge = "MATCH" if ch["relevant"] else "MISS"
                    st.markdown(
                        f'<div class="dm-citation">'
                        f'<div class="dm-citation-meta">[{badge}] Page {ch["page_number"]} &bull; Chunk ID {ch["chunk_id"]} &bull; Score {ch["score"]}</div>'
                        f'{ch["text_preview"]}</div>',
                        unsafe_allow_html=True,
                    )
            if c.get("answer_preview"):
                st.markdown("**Generated Answer Preview:**")
                st.write(c["answer_preview"])


def render(client: DocuMindClient) -> None:
    user = st.session_state.get("user") or {}
    user_role = (user.get("role") or "user").lower()
    if user_role not in {"developer", "administrator", "researcher"}:
        st.error(
            "Access Denied: RAG Evaluation is restricted to Developer, Administrator, and Researcher roles."
        )
        return

    render_page_header(
        "RAG Evaluation",
        "Manage ground-truth datasets, run mathematically verified retrieval & E2E evaluations, and track history.",
        badge_text=user_role.title(),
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
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 3h6"/><path d="M10 3v7l-5 8a2 2 0 0 0 1.7 3h10.6a2 2 0 0 0 1.7-3l-5-8V3"/></svg>',
            "No processed documents available",
            "Upload and process at least one document in Document Library to run RAG evaluation.",
        )
        return

    doc_map = {d["original_filename"]: d["id"] for d in docs}
    selected_name = st.selectbox("Select Document", list(doc_map.keys()))
    doc_id = doc_map[selected_name]

    tab_run, tab_dataset, tab_history = st.tabs(
        ["Run Evaluation & Diagnostics", "Dataset Manager", "Evaluation History"]
    )

    # ------------------------------------------------------------------
    # TAB 1: RUN EVALUATION
    # ------------------------------------------------------------------
    with tab_run:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            top_k = st.number_input("Top-K", min_value=1, max_value=15, value=5)
        with c2:
            use_hybrid = st.checkbox("Hybrid (BM25 + FAISS)", value=True)
        with c3:
            use_rerank = st.checkbox("Reranking", value=True)
        with c4:
            retrieval_only = st.checkbox(
                "Retrieval-Only Mode (No LLM calls)",
                value=True,
                help="Evaluates Chunk/Page Precision@K, Recall@K, MRR, and Hit Rate@K without Gemini generation.",
            )

        try:
            saved_cases = client.list_eval_cases(document_id=doc_id)
        except APIError as exc:
            st.error(str(exc))
            saved_cases = []

        run_source = st.radio(
            "Evaluation Source",
            ["Saved Dataset Cases", "Ad-Hoc JSON Cases"],
            index=0 if saved_cases else 1,
            horizontal=True,
        )

        if run_source == "Saved Dataset Cases":
            if not saved_cases:
                st.warning(
                    "No saved evaluation cases for this document yet. Add ground-truth cases in the 'Dataset Manager' tab."
                )
            else:
                st.info(f"Found {len(saved_cases)} saved evaluation case(s) for **{selected_name}**.")
                if st.button("Run Evaluation on Saved Dataset", type="primary"):
                    with st.spinner("Running evaluation..."):
                        try:
                            res = client.run_evaluation(
                                document_id=doc_id,
                                top_k=int(top_k),
                                use_hybrid=use_hybrid,
                                use_rerank=use_rerank,
                                retrieval_only=retrieval_only,
                            )
                            st.session_state["last_eval_result"] = res
                        except APIError as exc:
                            st.error(str(exc))
        else:
            default_adhoc = [
                {
                    "question": "What is the main topic or purpose of this document?",
                    "expected_pages": [1, 2, 3, 4],
                    "expected_keywords": [],
                    "category": "summary",
                    "expected_answerable": True,
                }
            ]
            cases_json = st.text_area(
                "Ad-Hoc Test Cases (JSON)",
                value=json.dumps(default_adhoc, indent=2),
                height=190,
            )
            if st.button("Run Ad-Hoc Evaluation", type="primary"):
                try:
                    cases = json.loads(cases_json)
                    if not isinstance(cases, list) or not cases:
                        st.error("Must be a non-empty JSON list.")
                        return
                except json.JSONDecodeError as exc:
                    st.error(f"Invalid JSON: {exc}")
                    return
                with st.spinner("Running evaluation..."):
                    try:
                        res = client.run_evaluation(
                            document_id=doc_id,
                            cases=cases,
                            top_k=int(top_k),
                            use_hybrid=use_hybrid,
                            use_rerank=use_rerank,
                            retrieval_only=retrieval_only,
                        )
                        st.session_state["last_eval_result"] = res
                    except APIError as exc:
                        st.error(str(exc))

        res = st.session_state.get("last_eval_result")
        if res and res.get("document_id") == doc_id:
            st.divider()
            _render_run_results(res, client)

    # ------------------------------------------------------------------
    # TAB 2: DATASET MANAGER
    # ------------------------------------------------------------------
    with tab_dataset:
        st.subheader(f"Ground-Truth Dataset for {selected_name}")

        with st.expander("Add New Evaluation Case", expanded=False):
            with st.form("add_eval_case_form"):
                q = st.text_input("Question*")
                ans = st.text_area("Expected Answer (optional)")
                c_p, c_c, c_k = st.columns(3)
                with c_p:
                    pages_str = st.text_input("Expected Pages (comma-separated)", placeholder="e.g., 4, 7, 9")
                with c_c:
                    chunks_str = st.text_input("Expected Chunk IDs (optional)", placeholder="e.g., 12, 13")
                with c_k:
                    kw_str = st.text_input("Expected Keywords (comma-separated)", placeholder="e.g., Kali, Linux")
                ev = st.text_area("Expected Evidence Passage (optional)")
                c_cat, c_diff, c_ans = st.columns(3)
                with c_cat:
                    cat = st.selectbox("Category", CATEGORIES)
                with c_diff:
                    diff = st.selectbox("Difficulty", DIFFICULTIES, index=1)
                with c_ans:
                    ans_flag = st.checkbox("Answerable in Document", value=True)

                if st.form_submit_button("Save Case", type="primary"):
                    if not q.strip():
                        st.error("Question is required.")
                    else:
                        try:
                            client.create_eval_case(
                                {
                                    "document_id": doc_id,
                                    "question": q.strip(),
                                    "expected_answer": ans.strip(),
                                    "expected_pages": _parse_int_list(pages_str),
                                    "expected_chunk_ids": _parse_int_list(chunks_str),
                                    "expected_keywords": [k.strip() for k in kw_str.split(",") if k.strip()],
                                    "expected_evidence": ev.strip(),
                                    "category": cat,
                                    "difficulty": diff,
                                    "expected_answerable": False if cat == "unanswerable" else ans_flag,
                                }
                            )
                            st.success("Evaluation case added.")
                            st.rerun()
                        except APIError as exc:
                            st.error(str(exc))

        with st.expander("Browse Document Pages & Chunk IDs (Ground-Truth Helper)", expanded=False):
            page_filter = st.number_input("Filter by Page Number (0 = All)", min_value=0, value=0)
            try:
                chunks_prev = client.preview_eval_chunks(
                    doc_id, page_number=int(page_filter) if page_filter > 0 else None
                )
                for ch in chunks_prev[:25]:
                    st.caption(f"Page {ch['page_number']} | Chunk ID {ch['chunk_id']} | {ch['text_preview']}")
            except APIError as exc:
                st.error(str(exc))

        # Import / Export
        imp_col, exp_col1, exp_col2 = st.columns([2, 1, 1])
        with imp_col:
            up_file = st.file_uploader("Import Cases (CSV or JSON)", type=["csv", "json"], key="eval_import_file")
            if up_file and st.button("Import Dataset"):
                fmt = "csv" if up_file.name.lower().endswith(".csv") else "json"
                try:
                    imported = client.import_eval_cases(
                        doc_id, fmt, up_file.getvalue().decode("utf-8")
                    )
                    st.success(f"Imported {len(imported)} evaluation case(s).")
                    st.rerun()
                except APIError as exc:
                    st.error(str(exc))
        with exp_col1:
            try:
                st.download_button(
                    "Export JSON",
                    data=client.export_eval_cases(doc_id, "json"),
                    file_name=f"eval_cases_doc_{doc_id}.json",
                    mime="application/json",
                    width="stretch",
                )
            except APIError:
                pass
        with exp_col2:
            try:
                st.download_button(
                    "Export CSV",
                    data=client.export_eval_cases(doc_id, "csv"),
                    file_name=f"eval_cases_doc_{doc_id}.csv",
                    mime="text/csv",
                    width="stretch",
                )
            except APIError:
                pass

        st.divider()
        try:
            cases_list = client.list_eval_cases(document_id=doc_id)
        except APIError as exc:
            st.error(str(exc))
            cases_list = []

        if not cases_list:
            st.info("No saved cases for this document yet.")
        else:
            for c in cases_list:
                with st.expander(f"#{c['id']} [{c['category']} | {c['difficulty']}] {c['question']}"):
                    with st.form(f"edit_case_{c['id']}"):
                        eq = st.text_input("Question", value=c["question"])
                        eans = st.text_area("Expected Answer", value=c.get("expected_answer", ""))
                        ep = st.text_input(
                            "Expected Pages",
                            value=", ".join(str(p) for p in c.get("expected_pages", [])),
                        )
                        ec = st.text_input(
                            "Expected Chunk IDs",
                            value=", ".join(str(x) for x in c.get("expected_chunk_ids", [])),
                        )
                        ekw = st.text_input(
                            "Expected Keywords",
                            value=", ".join(c.get("expected_keywords", [])),
                        )
                        eev = st.text_area("Expected Evidence", value=c.get("expected_evidence", ""))
                        col_a, col_b, col_c = st.columns(3)
                        with col_a:
                            ecat = st.selectbox(
                                "Category",
                                CATEGORIES,
                                index=CATEGORIES.index(c["category"]) if c["category"] in CATEGORIES else 0,
                            )
                        with col_b:
                            ediff = st.selectbox(
                                "Difficulty",
                                DIFFICULTIES,
                                index=DIFFICULTIES.index(c["difficulty"]) if c["difficulty"] in DIFFICULTIES else 1,
                            )
                        with col_c:
                            eans_flag = st.checkbox("Answerable", value=c["expected_answerable"])

                        b1, b2 = st.columns(2)
                        with b1:
                            if st.form_submit_button("Update Case", type="primary", width="stretch"):
                                client.update_eval_case(
                                    c["id"],
                                    {
                                        "question": eq,
                                        "expected_answer": eans,
                                        "expected_pages": _parse_int_list(ep),
                                        "expected_chunk_ids": _parse_int_list(ec),
                                        "expected_keywords": [k.strip() for k in ekw.split(",") if k.strip()],
                                        "expected_evidence": eev,
                                        "category": ecat,
                                        "difficulty": ediff,
                                        "expected_answerable": eans_flag,
                                    },
                                )
                                st.success("Updated.")
                                st.rerun()
                        with b2:
                            if st.form_submit_button("Delete Case", width="stretch"):
                                client.delete_eval_case(c["id"])
                                st.success("Deleted.")
                                st.rerun()

    # ------------------------------------------------------------------
    # TAB 3: EVALUATION HISTORY
    # ------------------------------------------------------------------
    with tab_history:
        st.subheader(f"Evaluation Run History: {selected_name}")
        try:
            runs = client.list_eval_history(document_id=doc_id)
        except APIError as exc:
            st.error(str(exc))
            runs = []

        if not runs:
            st.info("No evaluation runs recorded yet for this document.")
        else:
            for r in runs:
                m = r.get("metrics", {})
                summary_str = ", ".join(
                    f"{k}: {v}"
                    for k, v in m.items()
                    if v is not None
                )
                with st.expander(
                    f"Run #{r['run_id']} • {r['mode']} • Top-K={r['top_k']} • {r['created_at'][:19]} | {summary_str}"
                ):
                    _render_run_results(r, client)
