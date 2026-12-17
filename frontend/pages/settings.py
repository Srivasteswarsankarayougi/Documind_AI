"""Settings page: organized Profile, Account & Roles, Preferences, Security, and App Info."""

import streamlit as st

from frontend.components.ui import render_metric_card, render_page_header
from frontend.services.api_client import (
    APIError,
    DocuMindClient,
    cached_health,
    invalidate_user_cache,
)


def render(client: DocuMindClient) -> None:
    render_page_header(
        "Settings",
        "Manage your profile, workspace preferences, security, and AI provider configuration.",
    )

    user = st.session_state.get("user") or {}
    user_role = (user.get("role") or "user").lower()

    tab_prof, tab_pref, tab_sec, tab_app = st.tabs(
        ["Profile & Account", "Preferences", "Security & Roles", "Application Info"]
    )

    with tab_prof:
        st.subheader("Profile Information")
        st.markdown(
            f'<div class="dm-card">'
            f'<strong>Username:</strong> {user.get("username", "N/A")}<br/>'
            f'<strong>Email:</strong> {user.get("email", "N/A")}<br/>'
            f'<strong>Workspace Role:</strong> <span class="dm-badge dm-badge-info">{user_role.title()}</span><br/>'
            f'<strong>Member Since:</strong> {str(user.get("created_at", ""))[:10]}'
            f"</div>",
            unsafe_allow_html=True,
        )

    with tab_pref:
        st.subheader("Appearance")
        current_theme = st.session_state.get("theme", "dark")
        chosen_theme = st.radio(
            "Interface Theme",
            ["dark", "light"],
            index=0 if current_theme == "dark" else 1,
            horizontal=True,
        )
        if chosen_theme != current_theme:
            st.session_state["theme"] = chosen_theme
            st.rerun()

        st.subheader("Cache Management")
        if st.button("Clear Local Session Cache"):
            invalidate_user_cache()
            st.success("Session cache cleared.")

    with tab_sec:
        st.subheader("Authentication & Access Control")
        st.markdown(
            '<div class="dm-card">'
            "<strong>Password Hashing:</strong> Argon2<br/>"
            "<strong>Session Auth:</strong> HS256 JWT Bearer Token<br/>"
            "<strong>Document Isolation:</strong> Strict per-user ownership & RBAC enforcement"
            "</div>",
            unsafe_allow_html=True,
        )

        if user_role == "administrator":
            st.subheader("Administrator Role Management")
            try:
                all_users = client.list_users()
                roles = ["user", "developer", "researcher", "administrator"]
                for u in all_users:
                    col_u, col_r, col_btn = st.columns([2.5, 1.5, 1])
                    with col_u:
                        st.write(f"**{u['username']}** ({u['email']})")
                    with col_r:
                        cur = (u.get("role") or "user").lower()
                        new_role = st.selectbox(
                            "Role",
                            roles,
                            index=roles.index(cur) if cur in roles else 0,
                            key=f"role_sel_{u['id']}",
                            label_visibility="collapsed",
                        )
                    with col_btn:
                        if st.button("Save", key=f"role_save_{u['id']}", width="stretch"):
                            try:
                                updated = client.update_user_role(u["id"], new_role)
                                if updated["id"] == user.get("id"):
                                    st.session_state["user"] = updated
                                st.success(f"Updated {u['username']} to {new_role}.")
                                st.rerun()
                            except APIError as exc:
                                st.error(str(exc))
            except APIError as exc:
                st.error(str(exc))

    with tab_app:
        st.subheader("Backend & AI Provider Status")
        try:
            health = cached_health(client.base_url)
            c1, c2, c3 = st.columns(3)
            with c1:
                render_metric_card("API Status", health.get("status", "unknown").upper(), accent_color="#16A34A")
            with c2:
                render_metric_card("Database", health.get("database", "unknown").upper(), accent_color="#2563EB")
            with c3:
                render_metric_card(
                    "Gemini API",
                    "CONFIGURED" if health.get("gemini_configured") else "NOT SET",
                    accent_color="#4F46E5",
                )
            st.markdown(
                f'<div class="dm-card">'
                f'<strong>LLM Model:</strong> <code>{health.get("gemini_model")}</code><br/>'
                f'<strong>Embedding Model:</strong> <code>{health.get("embedding_model")}</code><br/>'
                f'<strong>Backend Endpoint:</strong> <code>{client.base_url}</code>'
                f"</div>",
                unsafe_allow_html=True,
            )
        except APIError as exc:
            st.error(str(exc))

        st.caption("DocuMind – AI Document Intelligence Platform • Turn Documents Into Intelligence.")
