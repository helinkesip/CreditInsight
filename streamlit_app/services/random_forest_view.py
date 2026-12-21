"""R05 kartı ve müşteriye özel olasılık açıklaması."""

from textwrap import fill

import altair as alt
import pandas as pd
import streamlit as st

from . import random_forest as rf
from .random_forest_input import CustomerRecord, PredictionInput

OPTIONAL = {"Occupation", "Annual_Income", "Monthly_Inhand_Salary", "Amount_invested_monthly",
            "Credit_History_Age", "Type_of_Loan"}


def request_from_form(data, labels):
    missing = [label for name, label in labels.items() if name not in OPTIONAL and data.get(name) is None]
    if missing:
        raise ValueError("Gerekli alanlar: " + ", ".join(missing))
    fields = {key: data[key] for key in labels}
    count = fields["Num_of_Loan"]
    if count > 9:
        raise ValueError("R05 temizleme kuralları en fazla 9 krediyi destekler.")
    if len(fields["Type_of_Loan"]) == 1 and count > 1:
        fields["Type_of_Loan"] = fields["Type_of_Loan"] * count
    return PredictionInput(current=CustomerRecord(**fields))


def render_card(data, labels):
    try:
        request = request_from_form(data, labels)
    except (ValueError, TypeError) as exc:
        st.warning(str(exc))
        return None
    try:
        with st.spinner("Random Forest değerlendiriyor…"):
            result = rf.predict(request, explain=True)
    except rf.ArtifactError as exc:
        st.error(str(exc))
        return None
    st.metric("Tahmin edilen sınıf", result.predicted_class)
    for label, probability in result.probabilities.items():
        st.progress(probability, text=f"{label} · %{100 * probability:.2f}".replace(".", ","))
    return result


def feature_label(name, labels, occupations, loans):
    if name.endswith("_was_missing"):
        return labels[name.removesuffix("_was_missing")] + " eksikliği"
    if name.startswith("Occupation_"):
        return "Meslek · " + occupations[name.removeprefix("Occupation_")]
    if name.startswith("Loan_Type_"):
        return next((title for raw, title in loans.items()
                     if raw.replace("-", "_").replace(" ", "_") == name[10:]), name)
    return {**labels, "Total_Accounts": "Toplam hesap ve kart sayısı",
            "Debt_to_Annual_Income": "Borç / yıllık gelir", "EMI_to_Salary": "Taksit / net gelir",
            "Investment_to_Salary": "Yatırım / net gelir", "Unique_Loan_Types": "Farklı kredi türü sayısı",
            "Loan_List_Status_Known": "Kredi listesi biliniyor",
            "Loan_List_Status_Unknown": "Kredi listesi bilinmiyor",
            "Loan_List_Status_No_Loan": "Kredi yok"}.get(name, name)


def waterfall_rows(explanation, labels, occupations, loans):
    rows = []

    def add(title, start, end, kind):
        text = f"%{end:.2f}" if kind == "total" else f"{end-start:+.2f} pp"
        rows.append(dict(title=title, start=start, end=end, right=max(start, end),
                         text=text.replace(".", ","), kind=kind))

    running = 100 * explanation.base_value
    add("Taban olasılık", 0, running, "total")
    steps = [(feature_label(name, labels, occupations, loans), value)
             for name, value in explanation.top_five]
    steps.append(("Diğer 54 özellik", explanation.remainder))
    for label, contribution in steps:
        end = running + 100 * contribution
        add(label, running, end, "positive" if contribution >= 0 else "negative")
        running = end
    add("Tahmin olasılığı", 0, running, "total")
    return pd.DataFrame(rows)


def explanation_chart(explanation, labels, occupations, loans):
    rows = waterfall_rows(explanation, labels, occupations, loans)
    # Uzun adları yalnızca RF ekseninde iki satıra böl.
    rows["axis_label"] = rows.title.map(lambda title: fill(title, width=23))
    rows["next"] = rows.axis_label.shift(-1)
    order = rows.axis_label.tolist()
    domain = [min(0, rows.end.min()), rows.end.max() + max(12, rows.end.max() * .18)]
    axis = alt.Axis(labelLimit=0, labelFontSize=11, labelLineHeight=12,
                    labelExpr=r"split(datum.label, '\n')", labelOverlap=False)
    base = alt.Chart(rows).encode(y=alt.Y("axis_label:N", sort=order, title=None, axis=axis))
    links = base.transform_filter("isValid(datum.next)").mark_rule(
        color="#94A3B8", strokeDash=[3, 3]
    ).encode(x=alt.X("end:Q", title="Olasılık (%)"), y2="next:N")
    bars = base.mark_bar(size=20).encode(
        x=alt.X("start:Q", title="Olasılık (%)", scale=alt.Scale(domain=domain)),
        x2="end:Q", color=alt.Color("kind:N", legend=None, scale=alt.Scale(
            domain=["total", "positive", "negative"], range=["#142C43", "#087F69", "#B44432"])),
        tooltip=[alt.Tooltip("title:N", title="Adım"), alt.Tooltip("text:N", title="Değer")],
    )
    # Dar kartlarda sayıyı görünür alana kaydır ve çubuk üzerinde kontrastı koru.
    offset = alt.ExprRef(expr="min(6, width - scale('x', datum.right) - 56)")
    labels_layer = base.encode(x=alt.X("right:Q", title="Olasılık (%)"), text="text:N")
    halo = labels_layer.mark_text(align="left", dx=offset, fontSize=11,
                                  stroke="white", strokeWidth=3)
    text = labels_layer.mark_text(align="left", dx=offset, color="#142C43", fontSize=11)
    return (links + bars + halo + text).properties(height=300).configure_view(stroke=None)


def show_explanation(result, labels, occupations, loans):
    explanation = result.explanation
    with st.expander(f"{explanation.explained_class} tahmininin açıklaması (SHAP · ilk 5 özellik)",
                     expanded=True):
        change = result.confidence - explanation.base_value
        st.caption((f"Taban olasılık %{100 * explanation.base_value:.2f} · "
                    f"59 özelliğin net katkısı {100 * change:+.2f} pp · "
                    f"tahmin olasılığı %{100 * result.confidence:.2f}").replace(".", ","))
        st.altair_chart(explanation_chart(explanation, labels, occupations, loans),
                        width="stretch", theme=None)
        st.caption("Yeşil olasılığı artıran, kiremit rengi azaltan katkıdır. Katkılar modelin bu "
                   "kayıt için verdiği olasılığı açıklar; nedensel etki göstermez.")
