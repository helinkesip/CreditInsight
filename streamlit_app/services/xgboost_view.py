"""XGBoost card for the shared single-month customer form."""
from numbers import Integral

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from .xgboost_core.prediction import LABELS


def form_panel(data, config, allowed_loans):
    """Convert form units and missing fields to the archived V18 raw-input schema."""
    if not any(value is not None and value != [] for value in data.values()):
        raise ValueError("XGBoost tahmini için müşteri bilgilerini girin.")
    duration = data.get("Credit_History_Age")
    if duration is not None and (isinstance(duration, bool) or not isinstance(duration, Integral) or duration < 0):
        raise ValueError("Kredi geçmişini sıfır veya daha büyük bir ay sayısı olarak girin.")
    count = data.get("Num_of_Loan")
    if count is not None and (isinstance(count, bool) or not isinstance(count, Integral) or not 0 <= count <= 9):
        raise ValueError("Kredi sayısı 0 ile 9 arasında bir tam sayı olmalıdır.")
    loans = data.get("Type_of_Loan")
    if loans is None:
        loans = []
    if not isinstance(loans, (tuple, list)) or any(loan not in allowed_loans for loan in loans):
        raise ValueError("Kredi türlerini ortak formun listesinden seçin.")
    if len(loans) == 1 and count is not None and count > 1:
        loans = list(loans) * count
    if loans and count is not None and len(loans) != count:
        raise ValueError("Seçilen kredi türlerinin adedi kredi sayısıyla eşleşmelidir.")
    loan_text = None
    if loans:
        loan_text = loans[0] if len(loans) == 1 else ", ".join(loans[:-1]) + ", and " + loans[-1]
    row = {name: data.get(name) for name in config["Required_Clean_Input"]}
    month = min(config["Month_Order"], key=config["Month_Order"].get)
    row.update(Source_Row=0, Customer_ID="request", Month=month,
               Credit_History_Age=None if duration is None else f"{duration // 12} Years and {duration % 12} Months",
               Type_of_Loan=loan_text)
    return pd.DataFrame([row], columns=config["Required_Clean_Input"])


def waterfall_rows(predicted_class, explanation):
    """Use the S02-selected class and group the 34 undisplayed contributions."""
    code = explanation["Class_Order"].index(predicted_class)
    values = explanation["SHAP_Values"][0, :, code]
    top = explanation["Top_Contributions"][0]
    if len(values) != 39 or len(top) != 5:
        raise ValueError("V18 SHAP açıklaması 39 özellik ve 5 gösterilen katkı içermelidir.")
    remainder = values.sum(dtype=float) - sum(item["SHAP_Contribution"] for item in top)
    baseline = float(explanation["Base_Values"][0, code])
    score = float(explanation["Raw_Margins"][0, code])
    rows = []

    def add(title, start, end, kind):
        text = f"{end:.3f}" if kind == "total" else f"{end-start:+.3f}"
        rows.append(dict(title=title, start=start, end=end, right=max(start, end),
                         text=text.replace(".", ","), kind=kind))

    running = baseline
    add("Taban marj", 0, running, "total")
    steps = [(item["Feature_Label"], item["SHAP_Contribution"]) for item in top]
    for title, contribution in [*steps, ("Diğer 34 özellik", remainder)]:
        end = running + contribution
        add(title, running, end, "positive" if contribution >= 0 else "negative")
        running = end
    np.testing.assert_allclose(running, score, atol=3e-4, rtol=2e-5)
    add("Sınıfın ham marjı", 0, score, "total")
    return pd.DataFrame(rows)


def explanation_chart(rows):
    rows = rows.assign(next=rows.title.shift(-1))
    lo = min(0.0, rows.start.min(), rows.end.min())
    hi = max(0.0, rows.start.max(), rows.end.max())
    pad = max((hi - lo) * .14, .10)
    axis_title = "Ham model marjı"
    scale = alt.Scale(domain=[lo - pad, hi + pad])
    base = alt.Chart(rows).encode(
        y=alt.Y("title:N", sort=rows.title.tolist(), title=None, axis=alt.Axis(labelLimit=190, labelFontSize=11)),
    )
    links = base.transform_filter("isValid(datum.next)").mark_rule(color="#94A3B8", strokeDash=[3, 3]).encode(
        x=alt.X("end:Q", title=axis_title, scale=scale), y2="next:N")
    bars = base.mark_bar(size=20).encode(
        x=alt.X("start:Q", title=axis_title, scale=scale), x2="end:Q",
        color=alt.Color("kind:N", legend=None, scale=alt.Scale(
            domain=["total", "positive", "negative"], range=["#142C43", "#087F69", "#B44432"])),
        tooltip=[alt.Tooltip("title:N", title="Adım"), alt.Tooltip("text:N", title="Marj / katkı")],
    )
    text = base.mark_text(align="left", dx=6, color="#142C43", fontSize=11).encode(
        x=alt.X("right:Q", title=axis_title, scale=scale), text="text:N")
    return (links + bars + text).properties(height=300).configure_view(stroke=None)


def render_card(data, load_service):
    try:
        with st.spinner("XGBoost değerlendiriyor…"):
            service = load_service()
            panel = form_panel(data, service.config, service.preprocessor.metadata["loan_types"])
            result, explanation = service.explain(panel)
            row = result.iloc[0]
            chart = explanation_chart(waterfall_rows(row.Predicted_Class, explanation))
    except FileNotFoundError as exc:
        st.error(str(exc))
        return None
    except (ValueError, TypeError) as exc:
        st.warning(str(exc))
        return None
    except (RuntimeError, ImportError, AssertionError):
        st.error("XGBoost modeli veya SHAP açıklaması doğrulanamadı. Yerel bağımlılıkları ve model dosyalarını kontrol edin.")
        return None

    st.metric("Tahmin edilen sınıf", row.Predicted_Class)
    for label in LABELS:
        probability = float(row[f"Probability_{label}"])
        st.progress(probability, text=f"{label} · %{100 * probability:.2f}".replace(".", ","))
    st.caption("Bu form tek ay içerir. Geçmiş ay verisi bulunmadığından FE01 geçmiş sinyali sınırlıdır.")
    with st.expander(f"{row.Predicted_Class} tahmininin açıklaması (SHAP · ilk 5 özellik)", expanded=True):
        st.altair_chart(chart, width="stretch", theme=None)
        st.caption("Yeşil katkılar seçilen sınıfın ham marjını artırır, kiremit rengi katkılar azaltır. "
                   "Grafik modelin ham skorunu açıklar; nedensel etki veya kredi onay kararı göstermez.")
    return row
