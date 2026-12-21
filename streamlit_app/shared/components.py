"""Provide reusable user interface components."""

from collections.abc import Sequence

import streamlit as st


def page_header(title: str, description: str) -> None:
    """Display a page title and a short introduction."""
    st.title(title)
    st.write(description)


def metric_row(metrics: Sequence[tuple[str, str]]) -> None:
    """Show formatted values in equal-width columns."""
    if not metrics:
        return
    for column, (label, value) in zip(st.columns(len(metrics)), metrics):
        with column.container(border=True):
            st.metric(label=label, value=value)


def academic_notice() -> None:
    """Explain the limits of the educational prototype."""
    st.info(
        "**Akademik kullanım**  \n"
        "Bu prototip, eğitim ve araştırma amacıyla sentetik verilerle geliştirilmiştir. "
        "Sonuçlar gerçek kredi başvurularını değerlendirmek için kullanılmamalıdır."
    )
