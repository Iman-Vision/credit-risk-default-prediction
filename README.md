# Credit Risk Default Prediction

**Building and Comparing Machine Learning Models**
---

## Overview

A lender needs to know which borrowers will default on a loan. Missing a defaulter costs
more than rejecting a good customer, so the model is judged mainly by its **recall on the
default class**, together with precision, F1 and ROC-AUC. Accuracy alone is misleading
because defaults are the minority class.

This project cleans and explores the data, trains six classifiers that represent different
algorithm families, evaluates each one on a held-out test set and with cross-validation,
tunes the two strongest candidates, selects a decision threshold with a stated business
reason, and recommends a final model. The result is served through a Streamlit app.

## Dataset

| Item | Detail |
|---|---|
| Name | Credit Risk Dataset |
| Source | Kaggle - `laotse/credit-risk-dataset` |
| Target | `loan_status` (1 = default, 0 = repaid) |
| Raw size | 32,581 rows, 12 columns |
| Cleaned size | 32,409 rows, 15 columns |
| Class balance | 21.82% defaults in the raw data (21.87% after cleaning) |

Columns: `person_age`, `person_income`, `person_home_ownership`, `person_emp_length`,
`loan_intent`, `loan_grade`, `loan_amnt`, `loan_int_rate`, `loan_status`,
`loan_percent_income`, `cb_person_default_on_file`, `cb_person_cred_hist_length`.

## Project architecture

The project is organised as a small, layered pipeline: the notebook produces every
artifact, the artifacts are stored in fixed folders, and the app consumes them.

```
credit-risk-default-prediction/
├── data/
│   ├── raw/credit_risk_dataset.csv        # input, never modified
│   └── processed/credit_risk_cleaned.csv  # output of the cleaning stage
├── notebooks/
│   └── 01_credit_risk_model_comparison.ipynb   # the full pipeline
├── images/                                # 13 charts exported as PNG (01-13)
├── models/
│   └── best_model.joblib                  # final fitted pipeline
├── reports/
│   └── model_comparison.csv               # final comparison table
├── app/
│   └── app.py                             # Streamlit prediction app
├── requirements.txt
├── .gitignore
└── README.md
```

The data flow through the project:

```
raw CSV
  |
  v
[1] Load and inspect          rows, dtypes, missing values, class balance
  |
  v
[2] Clean                     remove duplicates and impossible rows,
  |                           impute missing values, keep genuine outliers
  v
[3] Feature engineering       loan_to_income, cred_hist_to_age, emp_length_to_age
  |
  v
[4] Cleaned CSV  --------------------------->  data/processed/
  |
  v
[5] Stratified train/test split (80/20)      split BEFORE any preprocessing
  |
  v
[6] Preprocessing pipeline    ColumnTransformer, always fitted on the training set
  |                           numeric  -> median impute + StandardScaler
  |                           grade    -> ordinal encode A..G
  |                           category -> one-hot encode (unknown = ignore)
  v
[7] Model training            6 classifiers x (default, class_weight="balanced")
  |
  v
[8] Evaluation                test metrics, confusion matrices, 5-fold stratified CV,
  |                           ROC curves, overfitting check
  v
[9] Comparison table     ------------------->  reports/model_comparison.csv
  |
  v
[10] Tuning + threshold       GridSearchCV on the best two; threshold from CV probabilities
  |
  v
[11] Best model          ------------------->  models/best_model.joblib
  |
  v
[12] Streamlit app            loads the model, predicts a probability of default
```

Design rules applied throughout:

- **Single source of truth.** The notebook regenerates every artifact below `data/`,
  `images/`, `models/` and `reports/`. Nothing is typed in by hand.
- **Leakage-safe by construction.** The train/test split happens before any imputation,
  scaling or encoding, and every preprocessing step is fitted inside a scikit-learn
  `Pipeline`, so the test set never influences the model.
- **Reproducible.** A single `RANDOM_STATE = 42` seeds the split, the models and the
  cross-validation, and the notebook runs from top to bottom with *Restart and Run All*.
- **Decoupled app.** The app only reads `models/best_model.joblib` and
  `reports/model_comparison.csv`, so it never retrains and always matches the notebook.

## Methodology

### Data cleaning

- **Missing values.** `loan_int_rate` (3,116 rows, 9.56%) and `person_emp_length`
  (895 rows, 2.75%) are numeric and skewed, so the median was used (`10.99` and `4.00`).
  Categorical columns would use the mode. The model relies on the same imputation, fitted
  inside the pipeline on the training data only.
- **Duplicates.** 165 exact duplicate rows were removed.
- **Impossible values.** 7 rows were removed: 5 with `person_age` above 100 and 2 with an
  employment length longer than the person's age or above 60.
- **Outliers.** Income and loan amount were inspected with boxplots and kept. The extreme
  values look like genuine high-income and large-loan borrowers rather than errors;
  tree-based models are not sensitive to them, and capping before the split would risk
  leakage. The scaler in the pipeline limits the effect on the distance-based models.

### Feature engineering

Three features are added, none of which uses the target:

| Feature | Definition | Reason |
|---|---|---|
| `loan_to_income` | `loan_amnt / person_income` | Direct measure of the repayment burden. |
| `cred_hist_to_age` | `cb_person_cred_hist_length / person_age` | How mature the credit record is relative to age. |
| `emp_length_to_age` | `person_emp_length / person_age` | Employment stability relative to age. |

### Leakage prevention

The split precedes every fitted transformation. The `ColumnTransformer` (median imputer,
`StandardScaler`, ordinal encoder for `loan_grade`, one-hot encoder for the remaining
categorical columns) is wrapped together with each classifier in a `Pipeline`. A single
shared preprocessor is used for every model, including the tree-based ones that do not
need scaling, so the comparison is fair and the workflow identical.

## Models and why these models

Six classifiers were chosen so that the comparison covers the main algorithm families
rather than a set of similar models. Each one tests a different assumption about the data.

| Model | Family | Why it is in the comparison |
|---|---|---|
| Logistic Regression | Linear | Fast, interpretable baseline; shows how far a linear decision boundary gets. |
| Decision Tree | Single tree | Non-linear and directly readable; captures threshold effects. |
| Random Forest | Bagged ensemble | Averaging many trees removes the variance of one tree while keeping non-linear splits. |
| K-Nearest Neighbors | Distance-based | Non-parametric; tests whether local similarity alone is enough. |
| SVM (RBF) | Kernel / margin | Bends a non-linear boundary in a way that differs from the tree methods. |
| XGBoost | Boosted ensemble | Adds trees that correct previous errors; usually the strongest on tabular data. |

Complexity-limiting hyperparameters were set deliberately to control overfitting, and the
overfitting check in the notebook confirms the train-versus-test gap: Decision Tree
`max_depth=6`, Random Forest `max_depth=12` with `min_samples_leaf=2`, and XGBoost with
`max_depth=5`, `learning_rate=0.1` and row/column subsampling. K-Nearest Neighbors keeps the
standard `n_neighbors=5`.

Each of the four models that define `class_weight="balanced"` (Logistic Regression,
Decision Tree, Random Forest, SVM) was trained a second time to test the effect on recall.
Linear Regression is a regression algorithm and does not apply to this binary target; it is
used only in the regression extension that predicts `loan_int_rate`.

## Results (held-out test set, sorted by F1)

Metrics are for the default class (label 1).

| Model | Training Time (s) | Accuracy | Precision | Recall | F1 | ROC-AUC | CV F1 (mean) |
|---|---|---|---|---|---|---|---|
| XGBoost | 1.41 | 0.9409 | 0.9770 | 0.7475 | 0.8470 | 0.9560 | 0.8360 |
| Random Forest | 0.90 | 0.9358 | 0.9864 | 0.7165 | 0.8301 | 0.9333 | 0.8158 |
| Decision Tree | 0.16 | 0.9330 | 0.9891 | 0.7017 | 0.8210 | 0.9071 | 0.8084 |
| Random Forest (balanced) | 1.02 | 0.9249 | 0.8812 | 0.7588 | 0.8155 | 0.9354 | 0.8040 |
| SVM (RBF) | 8.66 | 0.9131 | 0.9340 | 0.6488 | 0.7657 | 0.8955 | 0.7582 |
| Decision Tree (balanced) | 0.16 | 0.8951 | 0.7617 | 0.7574 | 0.7595 | 0.9074 | 0.7681 |
| SVM (RBF) (balanced) | 16.83 | 0.8770 | 0.6964 | 0.7764 | 0.7342 | 0.9108 | 0.7352 |
| K-Nearest Neighbors | 0.07 | 0.8894 | 0.8393 | 0.6114 | 0.7075 | 0.8594 | 0.6904 |
| Logistic Regression | 0.74 | 0.8684 | 0.7658 | 0.5740 | 0.6562 | 0.8850 | 0.6522 |
| Logistic Regression (balanced) | 1.06 | 0.8025 | 0.5318 | 0.8145 | 0.6435 | 0.8865 | 0.6427 |

The full table, including the advantages and limitations of each algorithm, is in
`reports/model_comparison.csv`.

## Best model

**XGBoost**, the recommended model:

| Metric | Value |
|---|---|
| Accuracy | 0.9409 |
| Precision | 0.9770 |
| Recall | 0.7475 |
| F1 | 0.8470 |
| ROC-AUC | 0.9560 |
| Cross-validated F1 (mean) | 0.8360 |

The evidence for this choice: XGBoost has the highest test F1, the highest ROC-AUC and the
highest cross-validated F1, and its cross-validation score is stable (standard deviation
0.0039). Boosting fits the non-linear feature interactions and the imbalance in this dataset
better than a single tree, a bagged forest, a linear boundary or a distance-based model.

### Hyperparameter tuning

`GridSearchCV` (5-fold stratified, `scoring="f1"`) was run for Random Forest and XGBoost. On
the test set, tuning gave no real improvement: tuned XGBoost F1 = 0.8437 against 0.8470 for
the notebook's own settings, and tuned Random Forest F1 = 0.8303 against 0.8301. XGBoost
still holds the highest F1 of every candidate, so it is kept as the final model.

### Decision threshold

The default 0.5 threshold is not optimal when defaults are rare. Using cross-validated
probabilities on the **training** set, a threshold of **0.256** is chosen to reach a recall
of at least 0.80 with the highest precision available at that recall. Applied once to the
test set, recall on the default class rises from 0.7475 to **0.8117** while precision stays
at 0.8445. The trade-off favours catching defaulters, because a missed default is more
costly than a rejected good customer.

## Key findings

- Default risk rises sharply with the loan grade: grade G defaults at **98.44%** and grade
  A at **9.96%**.
- By loan intent, **DEBTCONSOLIDATION** has the highest default rate (**28.68%**) and
  VENTURE the lowest (14.86%).
- By home ownership, **RENT** borrowers default at **31.61%** against **7.49%** for OWN.
- A previous default on file raises the default rate to **37.86%** (against 18.44%).
- The features the model relies on most are `loan_to_income` (0.297), `loan_grade` (0.235)
  and `loan_percent_income` (0.173), followed by `person_home_ownership` (0.169) and
  `loan_intent` (0.118).

## Streamlit app

The app in `app/app.py` provides a clean, single-accent interface with two tabs:

- **Predict** - a form for the borrower details (age, income, home ownership, employment
  length, loan intent, grade, loan amount, interest rate, previous default, credit history
  length). It loads `models/best_model.joblib`, shows the probability of default and the
  decision at the 0.256 threshold, and notes that the result is a model estimate, not a
  lending decision. The derived features are computed the same way as in the notebook.
- **Model comparison** - the full table from `reports/model_comparison.csv`.

All paths are relative to the project root, so the app works when deployed.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS or Linux
pip install -r requirements.txt
```

Open `notebooks/01_credit_risk_model_comparison.ipynb`, select the `.venv` interpreter as
the kernel, and run all cells from top to bottom. This regenerates the charts, the cleaned
data, the comparison table and `models/best_model.joblib`.

To launch the app:

```bash
streamlit run app/app.py
```

## Reproducibility

- Every random operation uses `RANDOM_STATE = 42`.
- Only relative paths are used, and the notebook runs with *Restart and Run All*.
- The scaler, imputer and encoder are fitted on the training data only.
- Every number quoted in this README is produced by the notebook.

## Limitations

The project uses a single static dataset with no time dimension and no fairness check
across demographic groups. The decision threshold is chosen on cross-validated training data
rather than a real cost matrix. The results are a model estimate, not a lending decision.
Natural next steps are a cost-based threshold, validation on more recent loans, a fairness
review, and monitoring in production.
