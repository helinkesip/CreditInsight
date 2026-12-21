"""Tek müşteri formu ve birbirinden bağımsız model kartları."""

from copy import deepcopy
from importlib import import_module

import streamlit as st

from services.registry import MODELS
from shared.components import academic_notice, page_header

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


def load_example():
    st.session_state["credit_loan_counts"] = ""
    example = dict(Age=34, Occupation="Engineer", Annual_Income=60000.0,
                   Monthly_Inhand_Salary=4500.0, Outstanding_Debt=1250.0,
                   Total_EMI_per_month=320.0, Amount_invested_monthly=210.0,
                   Num_Bank_Accounts=3, Num_Credit_Card=2, Num_of_Loan=2,
                   Type_of_Loan=["Auto Loan", "Personal Loan"], Credit_Utilization_Ratio=31.5,
                   Credit_History_Age=86, Num_Credit_Inquiries=3, Delay_from_due_date=4,
                   Num_of_Delayed_Payment=2)
    for name, value in example.items():
        st.session_state["credit_" + name] = value


def number(column, name, *, minimum=0, maximum=None, decimal=False, optional=False, help_text=None):
    label = LABELS[name] + (" · İsteğe bağlı" if optional else "")
    return column.number_input(
        label, key="credit_" + name, value=None, placeholder="Değer girin",
        min_value=float(minimum) if decimal else minimum,
        max_value=float(maximum) if decimal and maximum is not None else maximum,
        step=0.01 if decimal else 1, help=help_text,
    )


def customer_form():
    data = {}
    with st.form("credit_profile", enter_to_submit=False):
        st.subheader("Kişisel bilgiler")
        left, right = st.columns(2)
        data["Age"] = number(left, "Age", minimum=1, maximum=120)
        data["Occupation"] = right.selectbox(
            "Meslek · İsteğe bağlı", OCCUPATIONS.keys(), index=None, format_func=OCCUPATIONS.get,
            placeholder="Meslek seçin", key="credit_Occupation",
        )
        st.divider()
        st.subheader("Finansal durum")
        st.caption("Yıllık gelir veya aylık net gelirden en az birini girin. "
                   "Tüm tutarları veri setiyle aynı para biriminde girin. Kur dönüşümü yapılmaz.")
        left, right = st.columns(2)
        data["Annual_Income"] = number(left, "Annual_Income", decimal=True)
        data["Monthly_Inhand_Salary"] = number(right, "Monthly_Inhand_Salary", decimal=True)
        for col, name in zip(st.columns(3), ("Outstanding_Debt", "Total_EMI_per_month", "Amount_invested_monthly")):
            data[name] = number(col, name, decimal=True, optional=name == "Amount_invested_monthly")
        st.divider()
        st.subheader("Bankacılık bilgileri")
        for col, name in zip(st.columns(3), ("Num_Bank_Accounts", "Num_Credit_Card", "Num_of_Loan")):
            data[name] = number(col, name)
        data["Type_of_Loan"] = st.multiselect(
            "Kredi türleri · Krediniz yoksa boş bırakın", list(LOANS), format_func=LOANS.get,
            placeholder="Kredi türlerini seçin", key="credit_Type_of_Loan",
            help="Her kredi için bir tür seçin. Tek tür seçerseniz tüm kredilere uygulanır.",
        )
        with st.expander("Birden fazla türde tekrarlanan krediler · İsteğe bağlı"):
            counts = st.text_input("Seçim sırasına göre kredi adetleri", key="credit_loan_counts",
                                   placeholder="Örneğin iki taşıt ve bir konut kredisi için 2, 1")
        left, middle, right = st.columns(3)
        data["Credit_Utilization_Ratio"] = number(left, "Credit_Utilization_Ratio", decimal=True, maximum=100)
        data["Credit_History_Age"] = number(middle, "Credit_History_Age", optional=True)
        data["Num_Credit_Inquiries"] = number(right, "Num_Credit_Inquiries")
        st.divider()
        st.subheader("Ödeme alışkanlıkları")
        left, right = st.columns(2)
        data["Delay_from_due_date"] = number(left, "Delay_from_due_date", minimum=None,
                                              help_text="Erken ödeme için negatif gün girin.")
        data["Num_of_Delayed_Payment"] = number(right, "Num_of_Delayed_Payment")
        st.divider()
        st.caption("Örnek müşteri yüklediğinizde formdaki bilgiler sentetik bir kayıtla değiştirilir.")
        left, right = st.columns(2)
        left.form_submit_button("Örnek müşteri yükle", on_click=load_example, width="stretch")
        submitted = right.form_submit_button("Tüm modellerle değerlendir", type="primary", width="stretch")
    if not submitted:
        return None
    if counts.strip():
        try:
            amounts = [int(item) for item in counts.split(",")]
            types = data["Type_of_Loan"]
            if (len(amounts) != len(types) or min(amounts) < 1
                    or sum(amounts) != data["Num_of_Loan"] or sum(amounts) > 9):
                raise ValueError
            data["Type_of_Loan"] = [kind for kind, n in zip(types, amounts) for _ in range(n)]
        except ValueError:
            st.warning("Her tür için pozitif bir adet girin. Toplam, kredi sayısıyla eşleşmeli ve 9'u aşmamalıdır.")
            return None
    return data


def show_cards(data):
    st.subheader("Model sonuçları")
    for index, (name, module_path) in enumerate(MODELS):
        if index % 2 == 0:
            columns = st.columns(2)
        with columns[index % 2].container(border=True, height="stretch"):
            st.subheader(name)
            try:
                module = import_module(module_path)
                if name == "Random Forest":
                    from services.random_forest_view import render_card
                    result = render_card(data, LABELS)
                    if result is not None:
                        from services.random_forest_view import show_explanation
                        show_explanation(result, LABELS, OCCUPATIONS, LOANS)
                elif hasattr(module, "render_credit_card"):
                    module.render_credit_card(deepcopy(data))
                elif hasattr(module, "render_prediction"):
                    module.render_prediction()
                else:
                    st.caption("Entegrasyon bekleniyor")
            except Exception:
                st.error(f"{name} bileşeni çalıştırılamadı.")


page_header("Kredi Skoru Tahmini", "Bir aylık müşteri bilgilerini girerek hazır modellerin tahminlerini karşılaştırın.")
profile = customer_form()
if profile is not None:
    show_cards(profile)
academic_notice()
