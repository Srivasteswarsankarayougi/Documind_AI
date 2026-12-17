"""Interactive document page viewer for clickable citations and previews."""

import base64
from typing import Optional

import streamlit as st

from frontend.services.api_client import APIError, DocuMindClient


def render_page_viewer(
    client: DocuMindClient,
    document_id: int,
    page_number: int,
    highlight: Optional[str] = None,
    key_prefix: str = "viewer",
) -> None:
    """Render a document page (PDF image with highlight + extracted text) inside an expander."""
    try:
        data = client.get_page_view(document_id, page_number, highlight=highlight)
    except APIError as exc:
        st.error(str(exc))
        return

    st.markdown(
        f"**{data['document_name']}** — Page **{data['page_number']}** of **{data['page_count']}** "
        + ("*(Excerpt highlighted)*" if data.get("highlight_matched") else "")
    )

    c_prev, c_next, c_close = st.columns([1, 1, 1])
    with c_prev:
        if page_number > 1 and st.button("Previous Page", key=f"{key_prefix}_prev_{document_id}_{page_number}"):
            st.session_state["active_page_view"] = {
                "document_id": document_id,
                "page_number": page_number - 1,
                "highlight": None,
            }
            st.rerun()
    with c_next:
        if page_number < data["page_count"] and st.button("Next Page", key=f"{key_prefix}_next_{document_id}_{page_number}"):
            st.session_state["active_page_view"] = {
                "document_id": document_id,
                "page_number": page_number + 1,
                "highlight": None,
            }
            st.rerun()
    with c_close:
        if st.button("Close Viewer", key=f"{key_prefix}_close"):
            st.session_state.pop("active_page_view", None)
            st.rerun()

    if data.get("image_base64"):
        img_bytes = base64.b64decode(data["image_base64"])
        st.image(img_bytes, width="stretch")

    with st.expander("Extracted Page Text", expanded=not bool(data.get("image_base64"))):
        st.text(data.get("page_text") or "No text extracted for this page.")
