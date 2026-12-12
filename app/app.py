from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Risk Default Prediction", layout="centered")

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
COMPARISON_PATH = BASE_DIR / "reports" / "model_comparison.csv"
DECISION_THRESHOLD = 0.256

FEATURE_ORDER = [
    "person_age", "person_income", "person_home_ownership", "person_emp_length",
    "loan_intent", "loan_grade", "loan_amnt", "loan_int_rate", "loan_percent_income",
    "cb_person_default_on_file", "cb_person_cred_hist_length",
    "loan_to_income", "cred_hist_to_age", "emp_length_to_age",
]

st.markdown(
    """
    <style>
    .stApp { background-color: #FAF9F7; }
    h1, h2, h3 { color: #1B120E; }
    div[data-testid="stFormSubmitButton"] button, div.stButton > button {
        background-color: #8C6A4A; color: #FFFFFF; border: none;
    }
    div[data-testid="stFormSubmitButton"] button:hover, div.stButton > button:hover {
        background-color: #6E5239; color: #FFFFFF;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_comparison():
    if COMPARISON_PATH.exists():
        return pd.read_csv(COMPARISON_PATH)
    return None


model = load_model()

st.title("Credit Risk Default Prediction")
st.caption(
    "Estimates the probability that a borrower will default on a loan, using the best "
    "model from the notebook."
)

tab_predict, tab_compare = st.tabs(["Predict", "Model comparison"])

with tab_predict:
    with st.form("borrower_form"):
        left, right = st.columns(2)
        with left:
            person_age = st.number_input("Age", min_value=18, max_value=100, value=30)
            person_income = st.number_input("Annual income", min_value=1000,
                                            max_value=2000000, value=50000, step=1000)
            person_emp_length = st.number_input("Employment length (years)", min_value=0,
                                                max_value=60, value=5)
            loan_amnt = st.number_input("Loan amount", min_value=500, max_value=40000,
                                        value=10000, step=500)
            loan_int_rate = st.number_input("Interest rate (%)", min_value=1.0,
                                            max_value=30.0, value=11.0, step=0.1)
        with right:
            person_home_ownership = st.selectbox("Home ownership",
                                                 ["RENT", "MORTGAGE", "OWN", "OTHER"])
            loan_intent = st.selectbox("Loan intent",
                                       ["DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT",
                                        "MEDICAL", "PERSONAL", "VENTURE"])
            loan_grade = st.selectbox("Loan grade", ["A", "B", "C", "D", "E", "F", "G"])
            cb_person_default_on_file = st.selectbox("Previous default on file", ["N", "Y"])
            cb_person_cred_hist_length = st.number_input("Credit history length (years)",
                                                         min_value=0, max_value=60, value=5)
        submitted = st.form_submit_button("Predict")

    if submitted:
        borrower = pd.DataFrame([{
            "person_age": person_age,
            "person_income": person_income,
            "person_home_ownership": person_home_ownership,
            "person_emp_length": person_emp_length,
            "loan_intent": loan_intent,
            "loan_grade": loan_grade,
            "loan_amnt": loan_amnt,
            "loan_int_rate": loan_int_rate,
            "loan_percent_income": round(loan_amnt / person_income, 2),
            "cb_person_default_on_file": cb_person_default_on_file,
            "cb_person_cred_hist_length": cb_person_cred_hist_length,
            "loan_to_income": loan_amnt / person_income,
            "cred_hist_to_age": cb_person_cred_hist_length / person_age,
            "emp_length_to_age": person_emp_length / person_age,
        }])[FEATURE_ORDER]

        probability = float(model.predict_proba(borrower)[0, 1])
        decision = "Default" if probability >= DECISION_THRESHOLD else "Repaid"

        col_a, col_b = st.columns(2)
        col_a.metric("Probability of default", f"{probability:.1%}")
        col_b.metric("Decision", decision)
        st.info(
            f"At the selected threshold of {DECISION_THRESHOLD}, loans with a probability "
            "at or above it are flagged as likely to default. This is a model estimate, "
            "not a lending decision."
        )

with tab_compare:
    st.subheader("Model comparison")
    comparison = load_comparison()
    if comparison is not None:
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        st.caption("Metrics are measured on the held-out test set. The table is sorted by F1.")
    else:
        st.warning("reports/model_comparison.csv was not found. Run the notebook first.")
