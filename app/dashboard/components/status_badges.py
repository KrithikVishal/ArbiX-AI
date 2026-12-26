"""Sanitized error banners and limitation badges for the Streamlit UI."""

from __future__ import annotations

from typing import Sequence

import streamlit as st

from app.dashboard.error_presenter import PresentedError


def render_error_banner(error: PresentedError) -> None:
    """Display only the error code, safe message, and allow-listed diagnostic fields."""
    st.error(f"**{error.error_code}**: {error.message}")
    if error.sanitized_details:
        with st.expander("Sanitized diagnostic details"):
            st.json(dict(error.sanitized_details))


def render_limitations_panel(limitations: Sequence[str]) -> None:
    """Render explicit data limitations in a collapsible panel."""
    if not limitations:
        return
    with st.expander("Data Limitations & Accounting Notes", expanded=False):
        for note in limitations:
            st.markdown(f"- {note}")
