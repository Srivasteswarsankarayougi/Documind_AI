"""Centralized Dark-First SaaS Theme System for DocuMind."""

import streamlit as st

_LIGHT_VARS = """
    --dm-bg: #F8FAFC;
    --dm-sidebar: #0F172A;
    --dm-surface: #FFFFFF;
    --dm-input: #FFFFFF;
    --dm-primary: #4F46E5;
    --dm-primary-hover: #4338CA;
    --dm-secondary: #2563EB;
    --dm-border: #CBD5E1;
    --dm-text: #0F172A;
    --dm-muted: #475569;
    --dm-success: #16A34A;
    --dm-warning: #D97706;
    --dm-error: #DC2626;
    --dm-cit-bg: #F1F5F9;
    --dm-cit-title: #4338CA;
    --dm-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
    --dm-badge-proc-bg: #DCFCE7; --dm-badge-proc-fg: #166534;
    --dm-badge-pend-bg: #FEF3C7; --dm-badge-pend-fg: #92400E;
    --dm-badge-info-bg: #EEF2FF; --dm-badge-info-fg: #4338CA;
    --dm-badge-neut-bg: #F1F5F9; --dm-badge-neut-fg: #334155;
"""

_DARK_VARS = """
    --dm-bg: #0B1120;
    --dm-sidebar: #111827;
    --dm-surface: #1E293B;
    --dm-input: #172033;
    --dm-primary: #6366F1;
    --dm-primary-hover: #4F46E5;
    --dm-secondary: #818CF8;
    --dm-border: #334155;
    --dm-text: #F8FAFC;
    --dm-muted: #94A3B8;
    --dm-success: #22C55E;
    --dm-warning: #F59E0B;
    --dm-error: #EF4444;
    --dm-cit-bg: #172033;
    --dm-cit-title: #818CF8;
    --dm-shadow: 0 2px 8px rgba(0, 0, 0, 0.35);
    --dm-badge-proc-bg: rgba(34, 197, 94, 0.18); --dm-badge-proc-fg: #4ADE80;
    --dm-badge-pend-bg: rgba(245, 158, 11, 0.18); --dm-badge-pend-fg: #FBBF24;
    --dm-badge-info-bg: rgba(99, 102, 241, 0.2); --dm-badge-info-fg: #A5B4FC;
    --dm-badge-neut-bg: rgba(148, 163, 184, 0.15); --dm-badge-neut-fg: #CBD5E1;
"""


def inject_saas_styles(theme: str = "dark") -> None:
    """Inject centralized DocuMind theme CSS variables and component overrides."""
    vars_css = _LIGHT_VARS if theme == "light" else _DARK_VARS
    css = f"""
    <style>
        :root {{
            {vars_css}
        }}

        html, body, [class*="css"], .stApp {{
            font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, system-ui, Roboto, sans-serif !important;
            font-size: 15px;
            color: var(--dm-text);
        }}

        .stApp {{
            background-color: var(--dm-bg) !important;
            color: var(--dm-text) !important;
        }}

        header[data-testid="stHeader"] {{
            background-color: transparent !important;
        }}

        .block-container {{
            padding-top: 1.5rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1280px !important;
        }}

        /* Typography */
        h1 {{
            font-size: 1.65rem !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em !important;
            color: var(--dm-text) !important;
            margin-bottom: 0.15rem !important;
        }}
        h2 {{
            font-size: 1.2rem !important;
            font-weight: 600 !important;
            color: var(--dm-text) !important;
        }}
        h3 {{
            font-size: 1.02rem !important;
            font-weight: 600 !important;
            color: var(--dm-text) !important;
        }}
        p, label, span {{
            color: var(--dm-text);
        }}
        .stCaption, [data-testid="stCaptionContainer"] p {{
            font-size: 0.88rem !important;
            color: var(--dm-muted) !important;
        }}

        /* Sidebar */
        section[data-testid="stSidebar"] {{
            background-color: var(--dm-sidebar) !important;
            border-right: 1px solid var(--dm-border) !important;
        }}
        section[data-testid="stSidebar"] > div {{
            padding-top: 1.15rem;
        }}
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label {{
            color: #E2E8F0;
        }}

        /* Sidebar Navigation Buttons (No Radio Circles) */
        section[data-testid="stSidebar"] .stButton > button {{
            justify-content: flex-start !important;
            text-align: left !important;
            border-radius: 8px !important;
            padding: 0.52rem 0.8rem !important;
            font-size: 0.89rem !important;
            font-weight: 500 !important;
            margin-bottom: 0.15rem !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {{
            background-color: transparent !important;
            border: 1px solid transparent !important;
            color: #CBD5E1 !important;
            box-shadow: none !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {{
            background-color: #1E293B !important;
            border-color: var(--dm-border) !important;
            color: #FFFFFF !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
            background-color: var(--dm-primary) !important;
            border: 1px solid var(--dm-primary) !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {{
            background-color: var(--dm-primary-hover) !important;
        }}
        /* Sidebar Sign Out Button */
        section[data-testid="stSidebar"] div[data-testid="stButton"]:last-of-type > button[kind="secondary"] {{
            background-color: #1E293B !important;
            border: 1px solid var(--dm-border) !important;
            color: #F8FAFC !important;
            justify-content: center !important;
        }}
        section[data-testid="stSidebar"] div[data-testid="stButton"]:last-of-type > button[kind="secondary"]:hover {{
            background-color: var(--dm-error) !important;
            border-color: var(--dm-error) !important;
            color: #FFFFFF !important;
        }}

        /* Main Area Buttons */
        .stButton > button,
        .stFormSubmitButton > button,
        .stDownloadButton > button {{
            border-radius: 8px !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            padding: 0.48rem 0.95rem !important;
            transition: all 0.15s ease !important;
        }}
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"],
        .stFormSubmitButton > button {{
            background-color: var(--dm-primary) !important;
            color: #FFFFFF !important;
            border: 1px solid var(--dm-primary) !important;
        }}
        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button:hover {{
            background-color: var(--dm-primary-hover) !important;
            border-color: var(--dm-primary-hover) !important;
        }}
        .stButton > button[kind="secondary"],
        .stDownloadButton > button {{
            background-color: var(--dm-surface) !important;
            color: var(--dm-text) !important;
            border: 1px solid var(--dm-border) !important;
        }}
        .stButton > button[kind="secondary"]:hover,
        .stDownloadButton > button:hover {{
            border-color: var(--dm-secondary) !important;
            color: var(--dm-secondary) !important;
        }}

        /* All Input Fields, Selectboxes, Textareas, Number/Date Inputs */
        div[data-baseweb="base-input"],
        div[data-baseweb="input"],
        div[data-baseweb="input"] > div,
        div[data-baseweb="textarea"],
        div[data-baseweb="textarea"] > div,
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div > div,
        div[data-testid="stMultiSelect"] div[data-baseweb="select"] > div,
        div[data-testid="stMultiSelect"] div[data-baseweb="select"] > div > div,
        div[data-testid="stNumberInput"] div[data-baseweb="base-input"],
        div[data-testid="stNumberInput"] div[data-baseweb="input"],
        div[data-testid="stNumberInput"] button {{
            background-color: var(--dm-input) !important;
            border-color: var(--dm-border) !important;
            color: var(--dm-text) !important;
            border-radius: 8px !important;
        }}
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] div,
        div[data-baseweb="select"] svg,
        div[data-testid="stNumberInput"] svg,
        .stButton > button svg,
        .stDownloadButton > button svg {{
            color: inherit !important;
            fill: currentColor !important;
        }}
        div[data-baseweb="select"] * {{
            color: var(--dm-text) !important;
        }}
        div[data-testid="stChatInput"] button {{
            background-color: var(--dm-primary) !important;
            color: #FFFFFF !important;
        }}
        div[data-testid="stChatInput"] button svg {{
            fill: #FFFFFF !important;
            color: #FFFFFF !important;
        }}
        input, textarea {{
            color: var(--dm-text) !important;
            -webkit-text-fill-color: var(--dm-text) !important;
            caret-color: var(--dm-secondary) !important;
        }}
        input::placeholder, textarea::placeholder {{
            color: var(--dm-muted) !important;
            -webkit-text-fill-color: var(--dm-muted) !important;
            opacity: 1 !important;
        }}
        div[data-baseweb="input"]:focus-within,
        div[data-baseweb="textarea"]:focus-within,
        div[data-baseweb="select"] > div:focus-within {{
            border-color: var(--dm-primary) !important;
            box-shadow: 0 0 0 1px var(--dm-primary) !important;
        }}

        /* Dropdown Menus & Popovers */
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        ul[role="listbox"],
        div[data-baseweb="menu"] {{
            background-color: var(--dm-surface) !important;
            color: var(--dm-text) !important;
            border-color: var(--dm-border) !important;
        }}
        ul[role="listbox"] li:hover,
        ul[role="listbox"] li[aria-selected="true"] {{
            background-color: var(--dm-input) !important;
            color: var(--dm-secondary) !important;
        }}
        span[data-baseweb="tag"] {{
            background-color: var(--dm-primary) !important;
            color: #FFFFFF !important;
        }}

        /* File Uploader & Chat Input */
        section[data-testid="stFileUploaderDropzone"] {{
            background-color: var(--dm-input) !important;
            border: 1.5px dashed var(--dm-border) !important;
            border-radius: 10px !important;
            color: var(--dm-text) !important;
        }}
        section[data-testid="stFileUploaderDropzone"] small,
        section[data-testid="stFileUploaderDropzone"] span {{
            color: var(--dm-muted) !important;
        }}
        div[data-testid="stChatInput"],
        div[data-testid="stChatInput"] > div {{
            background-color: var(--dm-input) !important;
            border-color: var(--dm-border) !important;
            border-radius: 10px !important;
        }}
        div[data-testid="stBottom"] > div {{
            background-color: var(--dm-bg) !important;
        }}

        /* Tabs & Expanders */
        button[data-baseweb="tab"] {{
            color: var(--dm-muted) !important;
            font-weight: 500 !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: var(--dm-secondary) !important;
            border-bottom-color: var(--dm-primary) !important;
            font-weight: 600 !important;
        }}
        div[data-testid="stExpander"] {{
            background-color: var(--dm-surface) !important;
            border: 1px solid var(--dm-border) !important;
            border-radius: 10px !important;
        }}
        div[data-testid="stChatMessage"] {{
            background-color: var(--dm-surface) !important;
            border: 1px solid var(--dm-border) !important;
            border-radius: 10px !important;
            padding: 0.75rem 1rem !important;
        }}

        /* Cards */
        .dm-card {{
            background: var(--dm-surface);
            border: 1px solid var(--dm-border);
            border-radius: 12px;
            padding: 1.1rem 1.2rem;
            box-shadow: var(--dm-shadow);
            margin-bottom: 0.85rem;
            color: var(--dm-text);
        }}
        .dm-metric-card {{
            background: var(--dm-surface);
            border: 1px solid var(--dm-border);
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: var(--dm-shadow);
            margin-bottom: 0.75rem;
        }}
        .dm-metric-label {{
            font-size: 0.75rem;
            font-weight: 600;
            color: var(--dm-muted);
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        .dm-metric-value {{
            font-size: 1.75rem;
            font-weight: 700;
            color: var(--dm-text);
            margin-top: 0.25rem;
            line-height: 1.15;
        }}
        .dm-metric-sub {{
            font-size: 0.78rem;
            color: var(--dm-muted);
            margin-top: 0.2rem;
        }}

        /* Upload Dropzone Card */
        .dm-upload-hero {{
            background: var(--dm-input);
            border: 1.5px dashed var(--dm-border);
            border-radius: 12px;
            padding: 1.35rem 1.2rem 0.75rem 1.2rem;
            text-align: center;
            margin-bottom: 0.5rem;
        }}
        .dm-upload-title {{
            font-size: 0.98rem;
            font-weight: 600;
            color: var(--dm-text);
            margin-top: 0.35rem;
        }}
        .dm-upload-sub {{
            font-size: 0.82rem;
            color: var(--dm-muted);
            margin-top: 0.2rem;
        }}

        /* Badges */
        .dm-badge {{
            display: inline-block;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }}
        .dm-badge-processed {{ background: var(--dm-badge-proc-bg); color: var(--dm-badge-proc-fg); border: 1px solid rgba(34, 197, 94, 0.35); }}
        .dm-badge-pending {{ background: var(--dm-badge-pend-bg); color: var(--dm-badge-pend-fg); border: 1px solid rgba(245, 158, 11, 0.35); }}
        .dm-badge-processing {{ background: var(--dm-badge-info-bg); color: var(--dm-badge-info-fg); border: 1px solid rgba(99, 102, 241, 0.4); }}
        .dm-badge-failed {{ background: rgba(239, 68, 68, 0.16); color: var(--dm-error); border: 1px solid rgba(239, 68, 68, 0.35); }}
        .dm-badge-info {{ background: var(--dm-badge-info-bg); color: var(--dm-badge-info-fg); border: 1px solid rgba(99, 102, 241, 0.35); }}
        .dm-badge-neutral {{ background: var(--dm-badge-neut-bg); color: var(--dm-badge-neut-fg); border: 1px solid var(--dm-border); }}

        /* Citations */
        .dm-citation {{
            background: var(--dm-cit-bg);
            border: 1px solid var(--dm-border);
            border-left: 3px solid var(--dm-primary);
            border-radius: 0 10px 10px 0;
            padding: 0.8rem 1rem;
            margin: 0.45rem 0;
            font-size: 0.88rem;
            line-height: 1.5;
            color: var(--dm-text);
        }}
        .dm-citation-meta {{
            font-weight: 600;
            color: var(--dm-cit-title);
            margin-bottom: 0.25rem;
            font-size: 0.82rem;
        }}
        .dm-evidence-tag {{
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            text-transform: uppercase;
            color: var(--dm-muted);
            margin: 0.55rem 0 0.25rem 0;
        }}
        .dm-limitations {{
            background: var(--dm-cit-bg);
            border: 1px solid var(--dm-border);
            border-left: 3px solid var(--dm-warning);
            border-radius: 0 8px 8px 0;
            padding: 0.55rem 0.85rem;
            margin: 0.5rem 0 0.35rem 0;
            font-size: 0.84rem;
            color: var(--dm-muted);
            line-height: 1.45;
        }}
        html {{
            scroll-behavior: smooth;
        }}
        .dm-direct-answer {{
            background: var(--dm-surface);
            border: 1px solid var(--dm-border);
            border-left: 4px solid var(--dm-primary);
            border-radius: 10px;
            padding: 0.85rem 1.1rem;
            margin: 0.25rem 0 0.75rem 0;
            font-size: 0.98rem;
            line-height: 1.62;
            color: var(--dm-text);
            max-width: 78ch;
        }}
        .dm-direct-answer-label {{
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: var(--dm-primary);
            margin-bottom: 0.3rem;
        }}
        .dm-evidence-card {{
            background: var(--dm-surface);
            border: 1px solid var(--dm-border);
            border-left: 3px solid var(--dm-primary);
            border-radius: 10px;
            padding: 0.7rem 0.95rem;
            margin: 0.45rem 0 0.3rem 0;
            max-width: 100%;
            overflow-wrap: anywhere;
            transition: box-shadow 0.25s ease, border-color 0.25s ease;
        }}
        .dm-evidence-card-active {{
            border-color: var(--dm-primary) !important;
            box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.28) !important;
        }}
        .dm-evidence-card-title {{
            font-weight: 600;
            font-size: 0.85rem;
            color: var(--dm-cit-title);
            margin-bottom: 0.2rem;
            word-break: break-word;
        }}
        .dm-evidence-preview {{
            font-size: 0.83rem;
            color: var(--dm-muted);
            line-height: 1.45;
            margin: 0.15rem 0 0 0;
        }}
        .dm-evidence-passage {{
            background: var(--dm-cit-bg);
            border: 1px solid var(--dm-border);
            border-radius: 8px;
            padding: 0.75rem 0.95rem;
            margin-top: 0.35rem;
            font-size: 0.90rem;
            color: var(--dm-text);
            line-height: 1.62;
            white-space: pre-wrap;
            overflow-wrap: anywhere;
        }}
        .stMarkdown ol {{
            margin-top: 0.25rem;
            margin-bottom: 0.65rem;
            padding-left: 1.35rem;
        }}
        .stMarkdown ol li {{
            font-size: 0.95rem;
            line-height: 1.65;
            margin-bottom: 0.42rem;
        }}
        .dm-evidence-meta-row {{
            font-size: 0.78rem;
            color: var(--dm-muted);
            margin-top: 0.35rem;
        }}
        mark.dm-highlight {{
            background: rgba(99, 102, 241, 0.24);
            color: inherit;
            padding: 0 2px;
            border-radius: 3px;
        }}
        pre, .stCodeBlock {{
            max-width: 100% !important;
            overflow-x: auto !important;
            border-radius: 8px !important;
        }}

        @media (max-width: 768px) {{
            .block-container {{
                padding-left: 1rem !important;
                padding-right: 1rem !important;
            }}
            .dm-metric-value {{
                font-size: 1.45rem;
            }}
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def status_badge(status: str) -> str:
    """Return an HTML status pill for a document processing status."""
    safe = status.lower()
    cls = {
        "processed": "dm-badge-processed",
        "pending": "dm-badge-pending",
        "processing": "dm-badge-processing",
        "failed": "dm-badge-failed",
    }.get(safe, "dm-badge-pending")
    return f'<span class="dm-badge {cls}">{safe.upper()}</span>'
