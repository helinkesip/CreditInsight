"""Logistic Regression ve MLP kartları ile müşteriye özel SHAP açıklaması.

Kart görünümü ve şelale grafiği Random Forest kartıyla aynı biçimdedir
(services/random_forest_view.py). Türkçe etiketler tahmin sayfasındaki etiketlerle aynıdır.
"""

import altair as alt
import streamlit as st

from . import lr_mlp_common as common
from .random_forest_input import CustomerRecord, PredictionInput
from .random_forest_view import waterfall_rows

LABELS = {
    "Age": "Yaş", "Occupation": "Meslek", "Annual_Income": "Yıllık gelir",
    "Monthly_Inhand_Salary": "Aylık net gelir", "Outstanding_Debt": "Ödenmemiş toplam borç",
    "Total_EMI_per_month": "Aylık kredi taksiti", "Amount_invested_monthly": "Aylık yatırım miktarı",
    "Num_Bank_Accounts": "Banka hesabı sayısı", "Num_Credit_Card": "Kredi kartı sayısı",
    "Num_of_Loan": "Kredi sayısı", "Type_of_Loan": "Kredi türleri",
    "Credit_Utilization_Ratio": "Kredi kullanım oranı (%)", "Credit_History_Age": "Kredi geçmişi (ay)",
    "Num_Credit_Inquiries": "Kredi sorgulama sayısı", "Delay_from_due_date": "Ödeme gecikme süresi (gün)",
    "Num_of_Delayed_Payment": "Gecikmiş ödeme sayısı",
}
OCCUPATIONS = {
    "Accountant": "Muhasebeci", "Architect": "Mimar", "Developer": "Yazılımcı",
    "Doctor": "Doktor", "Engineer": "Mühendis", "Entrepreneur": "Girişimci",
    "Journalist": "Gazeteci", "Lawyer": "Avukat", "Manager": "Yönetici",
    "Mechanic": "Tamirci", "Media_Manager": "Medya yöneticisi", "Musician": "Müzisyen",
    "Scientist": "Bilim insanı", "Teacher": "Öğretmen", "Writer": "Yazar",
    "Unknown": "Diğer",
}
LOANS = {
    "Auto Loan": "Taşıt kredisi", "Credit-Builder Loan": "Kredi geçmişi oluşturma kredisi",
    "Debt Consolidation Loan": "Borç birleştirme kredisi", "Home Equity Loan": "Konut teminatlı kredi",
    "Mortgage Loan": "Konut kredisi", "Not Specified": "Belirtilmemiş",
    "Payday Loan": "Maaş avansı", "Personal Loan": "İhtiyaç kredisi",
    "Student Loan": "Öğrenci kredisi",
}
OPTIONAL = {"Occupation", "Annual_Income", "Monthly_Inhand_Salary", "Amount_invested_monthly",
            "Credit_History_Age", "Type_of_Loan"}
MAX_LOANS = 9  # Eğitim verisindeki en yüksek kredi sayısı


def request_from_form(data: dict) -> PredictionInput:
    """Form değerlerinden tek aylık bir PredictionInput oluşturur."""
    missing = [label for name, label in LABELS.items() if name not in OPTIONAL and data.get(name) is None]
    if missing:
        raise ValueError("Gerekli alanlar: " + ", ".join(missing))
    fields = {key: data.get(key) for key in LABELS}
    count = fields["Num_of_Loan"]
    if count > MAX_LOANS:
        raise ValueError(f"Kredi sayısı en fazla {MAX_LOANS} olabilir (eğitim verisi aralığı).")
    loans = list(fields["Type_of_Loan"] or [])
    if len(loans) == 1 and count > 1:
        loans = loans * count
    fields["Type_of_Loan"] = loans
    return PredictionInput(current=CustomerRecord(**fields))


def feature_label(name: str) -> str:
    if name.endswith("_was_missing"):
        source = name.removesuffix("_was_missing")
        return LABELS.get(source, source) + " eksikliği"
    if name.startswith("Occupation_"):
        return "Meslek · " + OCCUPATIONS.get(name.removeprefix("Occupation_"), name)
    if name.startswith("Loan_Type_"):
        return next((title for raw, title in LOANS.items()
                     if raw.replace("-", "_").replace(" ", "_") == name[10:]), name)
    return {**LABELS, "Total_Accounts": "Toplam hesap ve kart sayısı",
            "Debt_to_Annual_Income": "Borç / yıllık gelir", "EMI_to_Salary": "Taksit / net gelir",
            "Investment_to_Salary": "Yatırım / net gelir", "Unique_Loan_Types": "Farklı kredi türü sayısı",
            "Loan_List_Status_Known": "Kredi listesi biliniyor",
            "Loan_List_Status_Unknown": "Kredi listesi bilinmiyor",
            "Loan_List_Status_No_Loan": "Kredi yok"}.get(name, name)


def _percent(value: float) -> str:
    return f"%{100 * value:.2f}".replace(".", ",")


def explanation_chart(explanation: common.LocalExplanation) -> alt.LayerChart:
    """Taban olasılık → ilk 5 katkı → diğer 54 özellik → tahmin olasılığı şelalesi."""
    # Özellik adları önceden Türkçeye çevrilir; waterfall_rows çevrilmiş adları olduğu gibi kullanır.
    translated = common.LocalExplanation(
        explanation.explained_class, explanation.base_value,
        tuple((feature_label(name), value) for name, value in explanation.contributions),
    )
    rows = waterfall_rows(translated, {}, {}, {})
    rows["next"] = rows.title.shift(-1)
    order = rows.title.tolist()
    domain = [min(0, rows.end.min()), rows.end.max() + max(12, rows.end.max() * .18)]
    base = alt.Chart(rows).encode(
        y=alt.Y("title:N", sort=order, title=None, axis=alt.Axis(labelLimit=190, labelFontSize=11)),
    )
    links = base.transform_filter("isValid(datum.next)").mark_rule(
        color="#94A3B8", strokeDash=[3, 3]
    ).encode(x=alt.X("end:Q", title="Olasılık (%)"), y2="next:N")
    bars = base.mark_bar(size=20).encode(
        x=alt.X("start:Q", title="Olasılık (%)", scale=alt.Scale(domain=domain)),
        x2="end:Q", color=alt.Color("kind:N", legend=None, scale=alt.Scale(
            domain=["total", "positive", "negative"], range=["#142C43", "#087F69", "#B44432"])),
        tooltip=[alt.Tooltip("title:N", title="Adım"), alt.Tooltip("text:N", title="Değer")],
    )
    text = base.mark_text(align="left", dx=6, color="#142C43", fontSize=11).encode(
        x=alt.X("right:Q", title="Olasılık (%)"), text="text:N")
    return (links + bars + text).properties(height=300).configure_view(stroke=None)


def render_card(title: str, predict, data: dict) -> common.ModelPrediction | None:
    try:
        request = request_from_form(data)
    except (ValueError, TypeError) as exc:
        st.warning(str(exc))
        return None
    try:
        with st.spinner(f"{title} değerlendiriyor…"):
            result = predict(request, explain=True)
    except common.ArtifactError as exc:
        st.error(str(exc))
        return None
    except ValueError as exc:
        st.warning(str(exc))
        return None
    st.metric("Tahmin edilen sınıf", result.predicted_class)
    for label, probability in result.probabilities.items():
        st.progress(probability, text=f"{label} · {_percent(probability)}")
    explanation = result.explanation
    with st.expander(f"{explanation.explained_class} tahmininin açıklaması (SHAP · ilk 5 özellik)",
                     expanded=True):
        change = result.confidence - explanation.base_value
        st.caption(f"Taban olasılık {_percent(explanation.base_value)} · "
                   f"59 özelliğin net katkısı {100 * change:+.2f} pp · ".replace(".", ",")
                   + f"tahmin olasılığı {_percent(result.confidence)}")
        st.altair_chart(explanation_chart(explanation), width="stretch", theme=None)
        st.caption("Yeşil olasılığı artıran, kiremit rengi azaltan katkıdır. Katkılar modelin bu "
                   "kayıt için verdiği olasılığı açıklar; nedensel etki göstermez.")
    return result
