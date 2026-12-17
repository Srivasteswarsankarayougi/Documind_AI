"""DocuMind Streamlit Application Entrypoint."""

import importlib
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv  # noqa: E402
import streamlit as st  # noqa: E402

load_dotenv()

from frontend.components.styles import inject_saas_styles  # noqa: E402
from frontend.services.api_client import APIError, DocuMindClient, invalidate_user_cache  # noqa: E402

st.set_page_config(
    page_title="DocuMind – AI Document Intelligence",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_saas_styles(st.session_state.get("theme", "dark"))

EVALUATION_ALLOWED_ROLES = {"developer", "administrator", "researcher"}

_BRAND_SVG = """
<svg width="28" height="28" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">
  <rect width="28" height="28" rx="8" fill="#6366F1"/>
  <path d="M8 7.5C8 6.94772 8.44772 6.5 9 6.5H15.5L20 11V20.5C20 21.0523 19.5523 21.5 19 21.5H9C8.44772 21.5 8 21.0523 8 20.5V7.5Z" stroke="white" stroke-width="1.8"/>
  <path d="M15 6.5V11.5H20" stroke="white" stroke-width="1.8"/>
  <path d="M11 14.5H17M11 17.5H15" stroke="#C7D2FE" stroke-width="1.6" stroke-linecap="round"/>
</svg>
"""


def _render_auth_screen() -> None:
    _, center, _ = st.columns([1, 1.25, 1])
    with center:
        st.markdown(
            f"<div style='text-align:center; padding: 1.75rem 0 1rem 0;'>"
            f"<div style='display:inline-flex; align-items:center; gap:0.6rem; margin-bottom:0.5rem;'>"
            f"{_BRAND_SVG}"
            f"<span style='font-size:1.75rem; font-weight:700; color:var(--dm-text); letter-spacing:-0.02em;'>DocuMind</span>"
            f"</div>"
            f"<p style='color:var(--dm-muted); font-size:0.95rem; margin:0;'>Turn Documents Into Intelligence.</p>"
            f"</div>",
            unsafe_allow_html=True,
        )

        tab_login, tab_reg = st.tabs(["Sign In", "Create Account"])
        client = DocuMindClient()

        with tab_login:
            with st.form("login_form"):
                portal_role = st.selectbox(
                    "Sign In As",
                    ["User", "Administrator", "Developer", "Researcher"],
                    help="Select your assigned workspace role.",
                )
                identifier = st.text_input("Username or Email", placeholder="you@company.com")
                password = st.text_input("Password", type="password", placeholder="••••••••")
                submitted = st.form_submit_button("Sign In", type="primary", width="stretch")
                if submitted:
                    if not identifier or not password:
                        st.error("Please enter both username/email and password.")
                    else:
                        try:
                            res = client.login(identifier, password)
                            actual_role = (res["user"].get("role") or "user").lower()
                            requested_role = portal_role.lower()
                            if requested_role != "user" and actual_role != requested_role:
                                st.error(
                                    f"Access denied: your account has role '{actual_role}', not '{requested_role}'."
                                )
                            else:
                                st.session_state["token"] = res["access_token"]
                                st.session_state["user"] = res["user"]
                                st.session_state["nav_page"] = (
                                    "RAG Evaluation"
                                    if requested_role in EVALUATION_ALLOWED_ROLES
                                    else "Dashboard"
                                )
                                st.rerun()
                        except APIError as exc:
                            st.error(str(exc))

        with tab_reg:
            with st.form("register_form"):
                username = st.text_input("Username", help="3-64 characters: letters, numbers, _ . -")
                email = st.text_input("Email", placeholder="you@company.com")
                password = st.text_input("Password", type="password", help="Minimum 8 characters")
                submitted = st.form_submit_button("Create Account", type="primary", width="stretch")
                if submitted:
                    if not username or not email or not password:
                        st.error("All fields are required.")
                    else:
                        try:
                            res = client.register(username, email, password)
                            st.session_state["token"] = res["access_token"]
                            st.session_state["user"] = res["user"]
                            st.session_state["nav_page"] = "Dashboard"
                            st.rerun()
                        except APIError as exc:
                            st.error(str(exc))


def _render_authenticated_app() -> None:
    token = st.session_state["token"]
    client = DocuMindClient(token=token)
    user = st.session_state.get("user") or {}
    if "role" not in user:
        try:
            user = client.get_me()
            st.session_state["user"] = user
        except APIError:
            pass

    user_role = (user.get("role") or "user").lower()

    nav_items: list[tuple[str, str, str]] = [
        ("Dashboard", ":material/dashboard:", "frontend.pages.dashboard"),
        ("Document Library", ":material/folder_open:", "frontend.pages.documents"),
        ("AI Document Chat", ":material/chat:", "frontend.pages.chat"),
        ("Document Comparison", ":material/compare_arrows:", "frontend.pages.comparison"),
        ("Document Insights", ":material/insights:", "frontend.pages.insights"),
        ("Settings", ":material/settings:", "frontend.pages.settings"),
    ]
    advanced_items: list[tuple[str, str, str]] = []
    if user_role in EVALUATION_ALLOWED_ROLES:
        advanced_items.append(
            ("RAG Evaluation", ":material/science:", "frontend.pages.evaluation")
        )

    all_routes = {name: mod for name, _, mod in [*nav_items, *advanced_items]}

    current_nav = st.session_state.get("nav_page", "Dashboard")
    # Normalize any legacy emoji-prefixed nav_page
    for name in all_routes:
        if current_nav.endswith(name):
            current_nav = name
            break
    if current_nav not in all_routes:
        current_nav = "Dashboard"
    st.session_state["nav_page"] = current_nav

    with st.sidebar:
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:0.65rem;margin-bottom:0.25rem;">'
            f'{_BRAND_SVG}'
            f'<div><div style="font-size:1.15rem;font-weight:700;color:#F8FAFC;line-height:1.1;">DocuMind</div>'
            f'<div style="font-size:0.72rem;color:#94A3B8;">Turn Documents Into Intelligence.</div></div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

        for label, icon, _mod in nav_items:
            is_active = current_nav == label
            if st.button(
                label,
                key=f"nav_{label}",
                icon=icon,
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["nav_page"] = label
                st.rerun()

        if advanced_items:
            st.markdown(
                "<div style='font-size:0.7rem;font-weight:700;color:#64748B;text-transform:uppercase;"
                "letter-spacing:0.06em;margin:0.85rem 0 0.35rem 0.25rem;'>Advanced Tools</div>",
                unsafe_allow_html=True,
            )
            for label, icon, _mod in advanced_items:
                is_active = current_nav == label
                if st.button(
                    label,
                    key=f"nav_{label}",
                    icon=icon,
                    type="primary" if is_active else "secondary",
                    width="stretch",
                ):
                    st.session_state["nav_page"] = label
                    st.rerun()

        st.markdown("<div style='height:1.25rem;'></div>", unsafe_allow_html=True)
        st.markdown("---")
        uname = user.get("username", "User")
        initials = (uname[:2] or "DM").upper()
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:0.65rem;margin-bottom:0.65rem;">'
            f'<div style="width:34px;height:34px;border-radius:999px;background:#6366F1;color:#FFF;'
            f'display:flex;align-items:center;justify-content:center;font-weight:700;font-size:0.8rem;">{initials}</div>'
            f'<div><div style="font-weight:600;color:#F8FAFC;font-size:0.86rem;">{uname}</div>'
            f'<div style="font-size:0.74rem;color:#94A3B8;text-transform:capitalize;">{user_role}</div></div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        if st.button("Sign Out", key="btn_sign_out", icon=":material/logout:", width="stretch"):
            invalidate_user_cache()
            for key in ("token", "user", "nav_page", "active_comparison"):
                st.session_state.pop(key, None)
            st.rerun()

    selected = st.session_state["nav_page"]
    mod = importlib.import_module(all_routes[selected])
    mod.render(client)


if "token" not in st.session_state or not st.session_state["token"]:
    _render_auth_screen()
else:
    _render_authenticated_app()
