"""Bağımsız model arayüzlerini aynı sayfada göster."""

from importlib import import_module

import streamlit as st

from services.registry import MODELS
from shared.components import academic_notice

st.title("Kredi Skoru Tahmini")

for name, module_path in MODELS:
    with st.container(border=True):
        st.subheader(name)
        try:
            render = getattr(import_module(module_path), "render_prediction", None)
            if render is None:
                st.caption("Hazır değil")
            else:
                render()
        except Exception:
            st.error(f"{name} bileşeni çalıştırılamadı.")

academic_notice()
