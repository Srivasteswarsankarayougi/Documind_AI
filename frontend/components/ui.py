"""Reusable SaaS UI components for consistent headers, cards, SVG icons, and empty states."""

from typing import Optional

import streamlit as st


def render_page_header(title: str, subtitle: str, badge_text: Optional[str] = None) -> None:
    """Render a clean, consistent SaaS page header."""
    badge_html = (
        f' <span class="dm-badge dm-badge-info" style="vertical-align:middle;margin-left:0.5rem;">{badge_text}</span>'
        if badge_text
        else ""
    )
    st.markdown(
        f'<div style="margin-bottom:1.1rem;">'
        f'<h1 style="margin:0;">{title}{badge_html}</h1>'
        f'<p style="margin:0.2rem 0 0 0;color:var(--dm-muted);font-size:0.92rem;">{subtitle}</p>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_metric_card(
    label: str,
    value: str | int,
    sublabel: Optional[str] = None,
    accent_color: str = "#6366F1",
) -> None:
    """Render a clean metric card with optional sublabel."""
    sub_html = f'<div class="dm-metric-sub">{sublabel}</div>' if sublabel else ""
    st.markdown(
        f'<div class="dm-metric-card" style="border-top:3px solid {accent_color};">'
        f'<div class="dm-metric-label">{label}</div>'
        f'<div class="dm-metric-value">{value}</div>'
        f"{sub_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_empty_state(icon_svg: str, title: str, description: str) -> None:
    """Render a centered, high-contrast empty state card."""
    st.markdown(
        f'<div class="dm-card" style="text-align:center;padding:2rem 1.5rem;">'
        f'<div style="margin-bottom:0.5rem;display:inline-flex;align-items:center;justify-content:center;'
        f'width:44px;height:44px;border-radius:12px;background:rgba(99,102,241,0.15);color:#818CF8;">{icon_svg}</div>'
        f'<div style="font-weight:600;font-size:1rem;color:var(--dm-text);">{title}</div>'
        f'<div style="color:var(--dm-muted);font-size:0.86rem;margin-top:0.25rem;">{description}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def file_type_badge(file_type: str) -> str:
    """Return a clean file type badge with crisp SVG icon."""
    ft = file_type.upper()
    color = "#F87171" if ft == "PDF" else "#60A5FA"
    svg = (
        f'<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="{color}" '
        f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:-3px;">'
        f'<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        f'<polyline points="14 2 14 8 20 8"/></svg>'
    )
    return f'{svg} <span class="dm-badge dm-badge-neutral">{ft}</span>'


def dark_plotly_layout(fig, height: int = 260) -> None:
    """Apply consistent theme-aware styling to Plotly figures."""
    is_light = st.session_state.get("theme", "dark") == "light"
    fg = "#0F172A" if is_light else "#F8FAFC"
    legend_fg = "#334155" if is_light else "#CBD5E1"
    hover_bg = "#FFFFFF" if is_light else "#1E293B"
    hover_border = "#CBD5E1" if is_light else "#334155"
    fig.update_layout(
        template="plotly_white" if is_light else "plotly_dark",
        height=height,
        margin=dict(t=24, b=16, l=16, r=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=fg, size=12),
        legend=dict(font=dict(color=legend_fg)),
        hoverlabel=dict(bgcolor=hover_bg, bordercolor=hover_border, font_color=fg),
    )
