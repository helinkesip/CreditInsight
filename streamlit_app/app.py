"""Run `streamlit run app.py` from streamlit_app to load the local theme."""

import streamlit as st

from shared.components import academic_notice, metric_row, page_header


PAGE_ROUTES = (
    ("pages/01_Credit_Prediction.py", "Kredi Skoru Tahmini", "kredi-skoru"),
    ("pages/02_Model_Comparison.py", "Model Karşılaştırması", "model-karsilastirmasi"),
    ("pages/03_Random_Forest.py", "Random Forest", "random-forest"),
    ("pages/04_XGBoost.py", "XGBoost", "xgboost"),
    ("pages/05_Logistic_Regression.py", "Logistic Regression", "logistic-regression"),
    ("pages/06_MLP.py", "MLP", "mlp"),
)


def home() -> None:
    """Introduce the project, dataset and credit score labels."""
    page_header(
        "CreditInsight",
        "CreditInsight, müşterilerin aylık finansal verilerinden kredi skoru "
        "kategorisini tahmin eden dört makine öğrenmesi modelini karşılaştırır.",
    )
    metric_row((
        ("Kayıt", "100.000"),
        ("Müşteri", "12.500"),
        ("Model", "4"),
        ("Kredi skoru kategorisi", "3"),
    ))

    st.subheader("Kredi skoru kategorileri")
    categories = (("Poor", "Düşük"), ("Standard", "Standart"), ("Good", "İyi"))
    with st.container(border=True):
        for column, (label, meaning) in zip(st.columns(3), categories):
            column.markdown(f"**{label}**")
            column.caption(f"{meaning} kredi skoru")

    academic_notice()


def main() -> None:
    """Register all pages centrally and run the selected page."""
    st.set_page_config(page_title="CreditInsight", layout="wide")
    pages = [st.Page(home, title="Ana Sayfa", default=True)]
    pages.extend(
        st.Page(path, title=title, url_path=slug)
        for path, title, slug in PAGE_ROUTES
    )
    selected_page = st.navigation(pages, position="sidebar")
    selected_page.run()


if __name__ == "__main__":
    main()
