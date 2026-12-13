from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Credit Risk Default Prediction",
    layout="centered",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
COMPARISON_PATH = BASE_DIR / "reports" / "model_comparison.csv"
PROCESSED_PATH = BASE_DIR / "data" / "processed" / "credit_risk_cleaned.csv"
IMAGES_DIR = BASE_DIR / "images"
DEFAULT_THRESHOLD = 0.236
DECISION_THRESHOLD = DEFAULT_THRESHOLD

GRADE_ORDER = ["A", "B", "C", "D", "E", "F", "G"]

FEATURE_ORDER = [
    "person_age", "person_income", "person_home_ownership", "person_emp_length",
    "loan_intent", "loan_grade", "loan_amnt", "loan_int_rate", "loan_percent_income",
    "cb_person_default_on_file", "cb_person_cred_hist_length",
    "cred_hist_to_age", "emp_length_to_age",
]

LIGHT = {
    "bg": "#F4F7FB", "surface": "#FFFFFF", "surface2": "#EAF0F7",
    "border": "#D9E2EC", "text": "#0A2540", "muted": "#5A6B80",
    "accent": "#0F3D6E", "on_accent": "#FFFFFF", "gold": "#C9A227",
    "royal": "#0F3D6E", "on_royal": "#FFF8E7",
    "low": "#1B7F5A", "low_tint": "#E9F6F0",
    "mod": "#B7791F", "mod_tint": "#FBF3E2",
    "high": "#B42318", "high_tint": "#FBECEA",
    "shadow": "0 10px 30px rgba(10, 37, 64, 0.08)",
}
DARK = {
    "bg": "#08131F", "surface": "#0E2135", "surface2": "#15304A",
    "border": "#22415A", "text": "#E7EEF6", "muted": "#90A6BC",
    "accent": "#3E7BC0", "on_accent": "#FFFFFF", "gold": "#D9B44A",
    "royal": "#0F3D6E", "on_royal": "#FFF8E7",
    "low": "#35C08A", "low_tint": "rgba(53, 192, 138, 0.16)",
    "mod": "#E0B44A", "mod_tint": "rgba(224, 180, 74, 0.16)",
    "high": "#F2726B", "high_tint": "rgba(242, 114, 107, 0.16)",
    "shadow": "0 14px 34px rgba(0, 0, 0, 0.45)",
}


def theme_css(p):
    return f"""
    <style>
    :root {{
      --cr-bg: {p['bg']};
      --cr-surface: {p['surface']};
      --cr-surface2: {p['surface2']};
      --cr-border: {p['border']};
      --cr-text: {p['text']};
      --cr-muted: {p['muted']};
      --cr-accent: {p['accent']};
      --cr-accent-fg: {p['on_accent']};
      --cr-royal: {p['royal']};
      --cr-on-royal: {p['on_royal']};
      --cr-gold: {p['gold']};
      --cr-shadow: {p['shadow']};
      --cr-radius: 16px;
    }}
    .stApp, [data-testid="stAppViewContainer"] {{ background: var(--cr-bg) !important; }}
    .stApp, .stApp p, .stApp span, .stApp li, .stApp h1, .stApp h2,
    .stApp h3, .stApp h4, .stApp label {{ color: var(--cr-text); }}
    [data-testid="stHeader"] {{ background: transparent !important; }}
    [data-testid="stToolbar"] {{ right: 1rem; }}
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{
      color: var(--cr-muted) !important;
    }}
    [data-testid="stWidgetLabel"] p {{ color: var(--cr-muted) !important; font-weight: 600; }}
    [data-testid="stToggle"] label p {{ color: var(--cr-text) !important; font-weight: 600; }}

    section[data-testid="stSidebar"] {{
      background: var(--cr-surface) !important;
      border-right: 1px solid var(--cr-border);
    }}
    section[data-testid="stSidebar"] * {{ color: var(--cr-text); }}

    [data-testid="stForm"] {{
      background: var(--cr-surface) !important;
      border: 1px solid var(--cr-border) !important;
      border-radius: var(--cr-radius);
      padding: 1.25rem 1.5rem 0.5rem 1.5rem;
      box-shadow: var(--cr-shadow);
    }}

    [data-baseweb="input"], [data-baseweb="base-input"],
    [data-testid="stNumberInput"] [data-baseweb="input"],
    [data-baseweb="select"] > div {{
      background: var(--cr-surface2) !important;
      border-color: var(--cr-border) !important;
      border-radius: 10px !important;
    }}
    input, textarea {{
      color: var(--cr-text) !important;
      -webkit-text-fill-color: var(--cr-text) !important;
      background: transparent !important;
    }}
    [data-baseweb="select"] svg {{ fill: var(--cr-muted) !important; }}
    [data-testid="stNumberInput"] button {{
      background: var(--cr-surface2) !important;
      color: var(--cr-text) !important;
      border-color: var(--cr-border) !important;
    }}
    [data-testid="stNumberInput"] button:hover {{ color: var(--cr-accent) !important; }}

    .stApp button[kind="primary"], .stApp button[kind="primaryFormSubmit"] {{
      background: var(--cr-accent) !important;
      color: var(--cr-accent-fg) !important;
      border: none !important;
      font-weight: 600;
    }}
    .stApp button[kind="primary"]:hover, .stApp button[kind="primaryFormSubmit"]:hover {{
      filter: brightness(1.12);
      color: var(--cr-accent-fg) !important;
    }}

    [data-baseweb="tab-list"] {{ gap: 0.35rem; background: transparent !important; }}
    [data-baseweb="tab"] {{ color: var(--cr-muted) !important; font-weight: 600; }}
    [data-baseweb="tab"][aria-selected="true"] {{ color: var(--cr-accent) !important; }}
    [data-baseweb="tab-highlight"] {{ background: var(--cr-accent) !important; }}
    [data-baseweb="tab-border"] {{ background: var(--cr-border) !important; }}

    [data-testid="stMetric"] {{
      background: var(--cr-surface) !important;
      border: 1px solid var(--cr-border);
      border-radius: 12px;
      padding: 0.85rem 1rem;
    }}
    [data-testid="stMetricValue"] {{ color: var(--cr-text) !important; }}
    [data-testid="stMetricLabel"] p {{ color: var(--cr-muted) !important; }}

    [data-testid="stExpander"] {{
      background: var(--cr-surface) !important;
      border: 1px solid var(--cr-border) !important;
      border-radius: 12px;
    }}
    hr {{ border-color: var(--cr-border) !important; }}

    .cr-navbar {{
      display: flex; align-items: center; justify-content: space-between;
      padding: 0.6rem 1rem; margin: 0.1rem 0 0.6rem 0;
      background: var(--cr-surface); border: 1px solid var(--cr-border);
      border-radius: 14px; box-shadow: var(--cr-shadow);
    }}
    .cr-nav-left {{ display: flex; align-items: center; gap: 12px; }}
    .cr-nav-logo {{
      width: 36px; height: 36px; border-radius: 10px; flex: none;
      background: var(--cr-accent); color: var(--cr-accent-fg);
      display: flex; align-items: center; justify-content: center;
      font-weight: 700; font-size: 14px; letter-spacing: 0.02em;
    }}
    .cr-nav-title {{ font-weight: 700; font-size: 16px; color: var(--cr-text); line-height: 1.15; }}
    .cr-nav-sub {{ font-size: 12px; color: var(--cr-muted); }}

    [data-testid="stButtonGroup"] {{ gap: 0.4rem; flex-wrap: wrap; }}
    [data-testid="stButtonGroup"] button {{
      border-radius: 999px !important;
      border: 1px solid var(--cr-border) !important;
      background: var(--cr-surface) !important;
      color: var(--cr-muted) !important;
      font-weight: 600 !important;
      padding: 0.35rem 1rem !important;
    }}
    [data-testid="stButtonGroup"] button:hover {{
      border-color: var(--cr-royal) !important;
      color: var(--cr-royal) !important;
    }}
    [data-testid="stButtonGroup"] button[kind="pillsActive"],
    [data-testid="stButtonGroup"] button[kind="segmented_controlActive"],
    [data-testid="stButtonGroup"] button[data-selected],
    [data-testid="stButtonGroup"] button[data-selected="true"],
    [data-testid="stButtonGroup"] button[aria-checked="true"],
    [data-testid="stButtonGroup"] button[aria-pressed="true"] {{
      background: var(--cr-royal) !important;
      border-color: var(--cr-royal) !important;
      color: var(--cr-on-royal) !important;
    }}
    [data-testid="stButtonGroup"] button[kind="pillsActive"] *,
    [data-testid="stButtonGroup"] button[kind="segmented_controlActive"] *,
    [data-testid="stButtonGroup"] button[data-selected] *,
    [data-testid="stButtonGroup"] button[aria-checked="true"] *,
    [data-testid="stButtonGroup"] button[aria-pressed="true"] * {{
      color: var(--cr-on-royal) !important;
      fill: var(--cr-on-royal) !important;
      -webkit-text-fill-color: var(--cr-on-royal) !important;
    }}

    .stApp [data-testid="stButton"] > button[kind="primary"],
    .stApp [data-testid="stButton"] > button[kind="primaryFormSubmit"],
    .stApp [data-testid="stFormSubmitButton"] > button,
    .stApp [data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"] {{
      background: var(--cr-royal) !important;
      border-color: var(--cr-royal) !important;
      color: var(--cr-on-royal) !important;
    }}
    .stApp [data-testid="stButton"] > button[kind="primary"] *,
    .stApp [data-testid="stButton"] > button[kind="primaryFormSubmit"] *,
    .stApp [data-testid="stFormSubmitButton"] > button * {{
      color: var(--cr-on-royal) !important;
      -webkit-text-fill-color: var(--cr-on-royal) !important;
    }}

    .cr-card {{
      background: var(--cr-surface);
      border: 1px solid var(--cr-border);
      border-radius: var(--cr-radius);
      padding: 1.5rem 1.75rem 1.35rem 1.75rem;
      box-shadow: var(--cr-shadow);
    }}
    .cr-card-head {{
      display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px;
    }}
    .cr-card-title {{
      font-size: 13px; font-weight: 700; color: var(--cr-muted);
      letter-spacing: 0.09em; text-transform: uppercase;
    }}
    .cr-badge {{ font-size: 13px; font-weight: 600; padding: 4px 12px; border-radius: 999px; }}
    .cr-prob {{ font-size: 46px; font-weight: 700; line-height: 1.1; margin: 4px 0 2px 0; }}
    .cr-sub {{ font-size: 14px; color: var(--cr-muted); margin-bottom: 20px; }}
    .cr-meter {{ position: relative; height: 12px; background: var(--cr-surface2); border-radius: 999px; }}
    .cr-meter-fill {{ height: 100%; border-radius: 999px; }}
    .cr-meter-marker {{ position: absolute; top: -5px; bottom: -5px; width: 2px; background: var(--cr-gold); }}
    .cr-legend {{ display: flex; justify-content: space-between; font-size: 12px; color: var(--cr-muted); margin-top: 8px; }}
    .cr-decision {{ margin-top: 18px; font-size: 15px; font-weight: 600; color: var(--cr-text); }}
    .cr-hint {{ font-size: 13px; color: var(--cr-muted); margin-top: 10px; }}
    .cr-brand {{ font-size: 20px; font-weight: 700; color: var(--cr-text); letter-spacing: -0.01em; }}
    .cr-brand::after {{
      content: ""; display: block; width: 38px; height: 3px;
      background: var(--cr-gold); border-radius: 2px; margin-top: 8px;
    }}
    .cr-brand-sub {{ font-size: 13px; color: var(--cr-muted); margin-top: 2px; }}
    .cr-steps {{ font-size: 14px; color: var(--cr-muted); margin: 0 0 12px 0; }}
    </style>
    """


@st.cache_resource
def load_model():
    saved = joblib.load(MODEL_PATH)
    if isinstance(saved, dict):
        threshold = saved.get("threshold_recall", saved.get("threshold", DEFAULT_THRESHOLD))
        return saved["model"], float(threshold)
    return saved, DEFAULT_THRESHOLD


@st.cache_data
def load_comparison():
    if COMPARISON_PATH.exists():
        return pd.read_csv(COMPARISON_PATH)
    return None


@st.cache_data
def load_dataset():
    if PROCESSED_PATH.exists():
        return pd.read_csv(PROCESSED_PATH)
    return None


def default_rate_table(df, col, order=None):
    g = df.groupby(col)["loan_status"].agg(["mean", "count"]).reset_index()
    g["default_rate"] = (g["mean"] * 100).round(1)
    if order is not None:
        g[col] = pd.Categorical(g[col], categories=order, ordered=True)
        g = g.sort_values(col)
    else:
        g = g.sort_values("default_rate", ascending=False)
    return g.set_index(col)["default_rate"]


def histogram(series, bins=25, low=None, high=None):
    values = series.dropna().to_numpy()
    rng = (low, high) if low is not None and high is not None else None
    counts, edges = np.histogram(values, bins=bins, range=rng)
    labels = [f"{edges[i]:.0f}-{edges[i + 1]:.0f}" for i in range(len(counts))]
    return pd.DataFrame({"loans": counts}, index=pd.Index(labels, name="range"))


def show_image(name, caption):
    path = IMAGES_DIR / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")


def risk_band(probability, p):
    if probability >= DECISION_THRESHOLD:
        return "High risk", p["high"], p["high_tint"]
    if probability >= DECISION_THRESHOLD / 2:
        return "Moderate risk", p["mod"], p["mod_tint"]
    return "Low risk", p["low"], p["low_tint"]


def render_result(probability, p):
    label, color, tint = risk_band(probability, p)
    is_default = probability >= DECISION_THRESHOLD
    fill = max(0.0, min(1.0, probability)) * 100
    marker = DECISION_THRESHOLD * 100
    decision = ("Flagged — this borrower is likely to default."
                if is_default else
                "Not flagged — this borrower is likely to repay.")
    st.markdown(
        f"""
        <div class="cr-card">
          <div class="cr-card-head">
            <span class="cr-card-title">Probability of default</span>
            <span class="cr-badge" style="color:{color};background:{tint};">{label}</span>
          </div>
          <div class="cr-prob" style="color:{color};">{probability:.1%}</div>
          <div class="cr-sub">chance this borrower fails to repay the loan</div>
          <div class="cr-meter">
            <div class="cr-meter-fill" style="width:{fill:.1f}%;background:{color};"></div>
            <div class="cr-meter-marker" style="left:{marker:.1f}%;"></div>
          </div>
          <div class="cr-legend">
            <span>0%</span>
            <span>decision threshold {DECISION_THRESHOLD:.1%}</span>
            <span>100%</span>
          </div>
          <div class="cr-decision">{decision}</div>
          <div class="cr-hint">A model estimate, not a lending decision.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


model, DECISION_THRESHOLD = load_model()
comparison = load_comparison()
dataset = load_dataset()

# Light is the default (original colour scheme); the navbar toggle switches to dark.
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False
palette = DARK if st.session_state.dark_mode else LIGHT
st.markdown(theme_css(palette), unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div class="cr-brand">Credit Risk</div>'
                '<div class="cr-brand-sub">Default prediction model</div>',
                unsafe_allow_html=True)
    st.write("")
    st.caption("Model")
    st.markdown("**Recommended:** Tuned XGBoost")
    st.markdown(f"**Decision threshold:** {DECISION_THRESHOLD:.1%}")
    if comparison is not None:
        best = comparison.sort_values("F1", ascending=False).iloc[0]
        st.markdown(f"**Test F1:** {best['F1']:.3f}")
        st.markdown(f"**ROC-AUC:** {best['ROC-AUC']:.3f}")
    st.divider()
    st.caption("Six models were compared in the notebook: Logistic Regression, "
               "Decision Tree, Random Forest, SVM, KNN and XGBoost.")

# ---- Top navigation bar ----
nav_brand, nav_toggle = st.columns([4, 1], vertical_alignment="center")
with nav_brand:
    st.markdown(
        '<div class="cr-navbar"><div class="cr-nav-left">'
        '<div class="cr-nav-logo">CR</div>'
        '<div><div class="cr-nav-title">Credit Risk</div>'
        '<div class="cr-nav-sub">Default prediction studio</div></div>'
        '</div></div>',
        unsafe_allow_html=True,
    )
with nav_toggle:
    st.toggle("Dark mode", key="dark_mode")

NAV_ITEMS = ["Assess an application", "Model comparison", "Data insights"]
section = st.segmented_control("Section", NAV_ITEMS, default=NAV_ITEMS[0],
                               label_visibility="collapsed", key="nav")
if not section:
    section = NAV_ITEMS[0]

st.title("Credit Risk Default Prediction")
st.caption(
    "This tool predicts whether a loan applicant is likely to **default** — that is, "
    "fail to repay the loan. Enter the application details and press Assess to get the "
    "probability of default and the model's decision."
)

if section == NAV_ITEMS[0]:
    st.markdown(
        '<p class="cr-steps">Fill in the applicant and loan details, then press '
        '<strong>Assess default risk</strong>.</p>',
        unsafe_allow_html=True,
    )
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
        submitted = st.form_submit_button("Assess default risk", type="primary",
                                          width="stretch")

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
            "cred_hist_to_age": cb_person_cred_hist_length / person_age,
            "emp_length_to_age": person_emp_length / person_age,
        }])[FEATURE_ORDER]

        probability = float(model.predict_proba(borrower)[0, 1])
        st.divider()
        render_result(probability, palette)

elif section == NAV_ITEMS[1]:
    if comparison is None:
        st.warning("reports/model_comparison.csv was not found. Run the notebook first.")
    else:
        ranked = comparison.sort_values("F1", ascending=False)
        best = ranked.iloc[0]
        col_a, col_b, col_c, col_d = st.columns(4)
        col_a.metric("Recommended model", best["Model"])
        col_b.metric("F1 on test set", f"{best['F1']:.3f}")
        col_c.metric("ROC-AUC", f"{best['ROC-AUC']:.3f}")
        col_d.metric("CV F1 (mean)", f"{best['CV F1 (mean)']:.3f}")

        st.subheader("F1 score by model")
        st.bar_chart(ranked.set_index("Model")["F1"], color=palette["accent"])
        st.caption("F1 on the default class, held-out test set (higher is better).")

        st.subheader("Precision, recall and F1 side by side")
        st.bar_chart(ranked.set_index("Model")[["Precision", "Recall", "F1"]])
        st.caption("Recall matters most here, because a missed default is the costly error.")

        st.subheader("ROC-AUC by model")
        st.bar_chart(ranked.set_index("Model")["ROC-AUC"], color=palette["gold"])
        st.caption("ROC-AUC measures how well each model ranks borrowers by risk.")

        with st.expander("Full comparison table"):
            st.dataframe(ranked, width="stretch", hide_index=True)
        st.caption("Metrics are measured on the held-out test set. The table is sorted by F1.")

else:
    if dataset is None:
        st.warning("data/processed/credit_risk_cleaned.csv was not found. Run the notebook first.")
    else:
        st.subheader("Portfolio at a glance")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Loans", f"{len(dataset):,}")
        m2.metric("Default rate", f"{dataset['loan_status'].mean() * 100:.1f}%")
        m3.metric("Average interest rate", f"{dataset['loan_int_rate'].mean():.1f}%")
        m4.metric("Average loan amount", f"${dataset['loan_amnt'].mean():,.0f}")

        left, right = st.columns(2)
        with left:
            st.subheader("Default rate by loan grade")
            st.bar_chart(default_rate_table(dataset, "loan_grade", GRADE_ORDER),
                         color=palette["accent"])
            st.caption("Risk climbs sharply from grade A to grade G. Grade G holds only "
                       "64 loans, so its rate is unstable.")
        with right:
            st.subheader("Default rate by loan intent")
            st.bar_chart(default_rate_table(dataset, "loan_intent"), color=palette["accent"])
            st.caption("Debt consolidation and medical loans carry the highest risk.")

        left2, right2 = st.columns(2)
        with left2:
            st.subheader("Default rate by home ownership")
            st.bar_chart(default_rate_table(dataset, "person_home_ownership"),
                         color=palette["accent"])
            st.caption("Renters default roughly four times as often as owners.")
        with right2:
            st.subheader("Interest rate distribution")
            st.bar_chart(histogram(dataset["loan_int_rate"], bins=25), color=palette["gold"])
            st.caption("Most loans are priced between 5% and 15%.")

        st.divider()
        st.subheader("What the model relies on")
        show_image("13_feature_importance.png",
                   "Permutation importance on the test set: loan share of income, "
                   "grade and home ownership drive the predictions most.")

        st.subheader("How the models rank risk")
        show_image("09_roc_curves.png", "ROC curves for the compared models.")
        show_image("12_threshold_precision_recall.png",
                   "Precision and recall as the decision threshold moves; the chosen "
                   "threshold sits where recall reaches about 0.80.")

        st.subheader("Reading the errors")
        st.markdown(
            "- At the chosen threshold the model still misses some defaulters, and those "
            "missed cases tend to have a **lower loan share of income** and **better "
            "grades**, so they look safe on paper.\n"
            "- Those are exactly the cases a cost-based threshold or a manual review "
            "queue would target."
        )
