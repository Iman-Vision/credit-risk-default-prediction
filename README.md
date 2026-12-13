# Credit Risk Default Prediction

**Building and Comparing Machine Learning Models**
---

## Overview

A lender needs to know which borrowers will default on a loan. Missing a defaulter costs
more than rejecting a good customer, so the model is judged mainly by its **recall on the
default class**, together with precision, F1 and ROC-AUC. Accuracy alone is misleading
because defaults are the minority class.

This project cleans and explores the data, trains five classification algorithms - Logistic
Regression, Decision Tree, Random Forest, SVM and XGBoost - and evaluates each one on a
held-out test set and with cross-validation. A regression extension predicts the interest
rate directly. The two strongest candidates are tuned, a decision threshold is selected with
a stated business reason, and a final model is recommended. The result is served through a
Streamlit app.

## Headline result

**Tuned XGBoost** is the recommended model: **cross-validated F1 0.8319**, **test F1
0.8393** and **ROC-AUC 0.9481**. At the selected decision threshold of **0.235** the recall
on the default class is **0.805** and the precision is **0.821**.

## Dataset

| Item | Detail |
|---|---|
| Name | Credit Risk Dataset |
| Source | Kaggle - `laotse/credit-risk-dataset` |
| Target | `loan_status` (1 = default, 0 = repaid) |
| Raw size | 32,581 rows, 12 columns |
| Cleaned size | 32,409 rows, 14 columns |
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
│   └── best_model.joblib                  # final pipeline + decision threshold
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
  |                           keep missing values as NaN, keep genuine outliers
  v
[3] Feature engineering       cred_hist_to_age, emp_length_to_age
  |
  v
[4] Cleaned CSV  --------------------------->  data/processed/
  |
  v
[5] Stratified train/test split (70/30)      split BEFORE any preprocessing
  |
  v
[6] Preprocessing pipeline    ColumnTransformer, always fitted on the training set
  |                           numeric  -> median impute + StandardScaler
  |                           grade    -> ordinal encode A..G
  |                           category -> one-hot encode (unknown = ignore)
  v
[7] Model training            five algorithms: Logistic Regression, Decision Tree,
  |                           Random Forest, SVM (RBF) and XGBoost
  |
  v
[8] Evaluation                test metrics, confusion matrices, 5-fold stratified CV,
  |                           ROC curves, overfitting check
  v
[9] Comparison table     ------------------->  reports/model_comparison.csv
  |
  v
[10] Tuning + threshold       GridSearchCV on the best two; model chosen by CV F1;
  |                           threshold from CV probabilities on the training folds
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
  `Pipeline`, so the test set never influences the model. Nothing is imputed in the
  dataframe itself; the missing values stay as NaN and the imputer handles them per fold.
- **Reproducible.** A single `RANDOM_STATE = 42` seeds the split, the models and the
  cross-validation, and the notebook runs from top to bottom with *Restart and Run All*.
- **Decoupled app.** The app only reads `models/best_model.joblib` and
  `reports/model_comparison.csv`, so it never retrains and always matches the notebook.

## Methodology

### Data cleaning

- **Missing values.** `loan_int_rate` (3,116 rows, 9.56% raw, 3,094 after cleaning) and
  `person_emp_length` (895 raw, 887 after cleaning) are numeric and skewed, so the median is
  used. Nothing is imputed in the dataframe: the NaN values stay in the saved CSV and the
  median imputer inside the pipeline fills them, fitted on the training folds only. This
  keeps the test set out of the imputation and keeps the regression target honest.
- **Duplicates.** 165 exact duplicate rows were removed.
- **Impossible values.** 7 rows were removed: 5 with `person_age` above 100 and 2 with an
  employment length longer than the person's age or above 60.
- **Outliers.** Income and loan amount were inspected with boxplots and kept. The extreme
  values look like genuine high-income and large-loan borrowers rather than errors. Tree
  models split on thresholds and are unaffected by them; scaling does not shrink an outlier,
  so Logistic Regression and SVM can be slightly affected, but neither is the chosen model
  and removing real records would lose information.

### Feature engineering

Two features are added, neither of which uses the target:

| Feature | Definition | Reason |
|---|---|---|
| `cred_hist_to_age` | `cb_person_cred_hist_length / person_age` | How mature the credit record is relative to age. |
| `emp_length_to_age` | `person_emp_length / person_age` | Employment stability relative to age. |

A third candidate, `loan_to_income` (`loan_amnt / person_income`), was dropped: the raw
column `loan_percent_income` is already that ratio (correlation above 0.99), so keeping both
would duplicate the signal, split the permutation importance between two identical inputs and
destabilise the Logistic Regression coefficients.

### Leakage prevention

The split precedes every fitted transformation. The `ColumnTransformer` (median imputer,
`StandardScaler`, ordinal encoder for `loan_grade`, one-hot encoder for the remaining
categorical columns) is wrapped together with each classifier in a `Pipeline`. A single
shared preprocessor is used for every model, including the tree-based ones that do not
need scaling, so the comparison is fair and the workflow identical.

## Models and why these models

Five algorithms are trained so the comparison covers the main algorithm families rather than
a set of similar models. Each one tests a different assumption about the data.

| Model | Family | Why it is in the comparison |
|---|---|---|
| Logistic Regression | Linear | Fast, interpretable baseline; shows how far a linear decision boundary gets. |
| Decision Tree | Single tree | Non-linear and directly readable; captures threshold effects. |
| Random Forest | Bagged ensemble | Averaging many trees removes the variance of one tree while keeping non-linear splits. |
| SVM (RBF) | Kernel / margin | Bends a non-linear boundary in a way that differs from the tree methods. |
| XGBoost | Boosted ensemble | Adds trees that correct previous errors; usually the strongest on tabular data. |

Complexity-limiting hyperparameters were set deliberately to control overfitting, and the
overfitting check in the notebook confirms the train-versus-test gap: Decision Tree
`max_depth=6`, and XGBoost with `max_depth=5`, `learning_rate=0.1` and row/column subsampling.
Logistic Regression and SVM use their standard settings. The Random Forest keeps fully grown
trees but averages 200 of them, which controls the variance a single tree has.

A linear regression is not a classifier, so it is used in the regression extension instead,
where it predicts `loan_int_rate` and is compared against a Random Forest regressor.

## Results (held-out test set, sorted by F1)

Metrics are for the default class (label 1). The split is 70/30, so the test set holds
9,723 loans with a default rate of 21.9%; a model that always predicts "repaid" would score
0.7813 accuracy.

| Model | Training Time (s) | Accuracy | Precision | Recall | F1 | ROC-AUC | CV F1 (mean) |
|---|---|---|---|---|---|---|---|
| XGBoost | 1.53 | 0.9373 | 0.9679 | 0.7375 | 0.8372 | 0.9487 | 0.8308 |
| Random Forest | 1.12 | 0.9353 | 0.9801 | 0.7187 | 0.8293 | 0.9336 | 0.8205 |
| Decision Tree | 0.14 | 0.9315 | 0.9847 | 0.6976 | 0.8166 | 0.9022 | 0.8084 |
| SVM (RBF) | 9.34 | 0.9070 | 0.9073 | 0.6402 | 0.7507 | 0.8917 | 0.7417 |
| Logistic Regression | 0.16 | 0.8499 | 0.7283 | 0.5005 | 0.5933 | 0.8624 | 0.6069 |

The saved table, including the advantages and limitations of each algorithm, is in
`reports/model_comparison.csv`.

## Best model

**Tuned XGBoost**, chosen by cross-validated F1 on the training folds:

| Metric | Value |
|---|---|
| Accuracy | 0.9382 |
| Precision | 0.9727 |
| Recall | 0.7380 |
| F1 | 0.8393 |
| ROC-AUC | 0.9481 |
| Cross-validated F1 (mean) | 0.8319 |

The choice is made purely on the cross-validated F1, and the test set is used only once, for
this final report. XGBoost holds the highest cross-validated F1 of the five models and its
score is stable (standard deviation 0.0081). Boosting fits the non-linear feature
interactions and the imbalance in this dataset better than a single tree, a bagged forest, a
linear boundary or a kernel model.

### Hyperparameter tuning

`GridSearchCV` (5-fold stratified, `scoring="f1"`) was run for Random Forest and XGBoost. On
the test set, tuning gave no real improvement: tuned XGBoost F1 = 0.8393 against 0.8372 for
the notebook's own settings, and tuned Random Forest F1 = 0.8280 against 0.8293. The tuned
scores come from the same folds that selected the parameters, so they are slightly
optimistic, but the gap to the defaults is within noise either way. Tuned XGBoost still holds
the highest F1, so it is kept as the final model.

### Decision threshold

The default 0.5 threshold is not optimal when defaults are rare. Using cross-validated
probabilities on the **training** set, a threshold of **0.235** is chosen to reach a recall
of at least 0.80 with the highest precision available at that recall. Applied once to the
test set, recall on the default class rises from 0.7380 to **0.8048** (about 7 points) while
precision falls from 0.9727 to **0.8214** (about 15 points), and F1 moves from 0.8393 to
0.8130. The trade-off favours catching defaulters, because a missed default is more costly
than a rejected good customer. The model file stores the threshold together with the model,
so the app applies the same cut-off.

## Key findings

- Default risk rises sharply with the loan grade: grade G defaults at **98.44%** and grade
  A at **9.96%**. Grade G has only 64 rows, so its rate is unstable.
- By loan intent, **DEBTCONSOLIDATION** has the highest default rate (**28.68%**) and
  VENTURE the lowest (14.86%).
- By home ownership, **RENT** borrowers default at **31.61%** against **7.49%** for OWN.
  The "OTHER" group has only 106 rows, so its rate is also unstable.
- A previous default on file raises the default rate to **37.86%** (against 18.44%).
- The features the model relies on most (permutation importance) are `loan_percent_income`
  (0.254), `loan_grade` (0.240), `person_home_ownership` (0.163), `loan_intent` (0.127) and
  `person_income` (0.101).
- `loan_int_rate` has an almost zero importance (0.002): the rate is largely set by
  `loan_grade`, so it adds little once the grade is known. The same overlap explains the high
  R-squared in the regression extension.
- In the error analysis, the defaulters the model misses tend to have a lower
  `loan_percent_income` (mean 0.15 against 0.27 for the caught defaulters) and are more often
  in grades A to C, where the grade signal is weakest.

### Regression extension

Predicting `loan_int_rate` with the rows that have a real rate (29,315 of 32,409), a mean
baseline scores R-squared 0.00, Linear Regression 0.87 and the Random Forest regressor 0.90.

## Streamlit app

The app in `app/app.py` provides a clean, bank-themed interface with a light/dark toggle and
three tabs:

- **Assess an application** - a form for the borrower details (age, income, home ownership,
  employment length, loan intent, grade, loan amount, interest rate, previous default, credit
  history length). It loads `models/best_model.joblib` (model plus threshold), shows the
  probability of default, the risk band and the decision at the 0.235 threshold, and notes
  that the result is a model estimate, not a lending decision. The derived features are
  computed the same way as in the notebook.
- **Model comparison** - the model metrics, the F1 / precision-recall-F1 / ROC-AUC charts and
  the full table from `reports/model_comparison.csv`.
- **Data insights** - portfolio statistics and default-rate charts by grade, loan intent and
  home ownership, plus the feature-importance, ROC and threshold charts.

All paths are relative to the project root, so the app works when deployed.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS or Linux
pip install -r requirements.txt
```

`requirements.txt` pins the exact versions used, which matters because the saved
`best_model.joblib` is loaded by the same scikit-learn and XGBoost versions.

The raw dataset is not committed (it is listed as a local-only input in `.gitignore`).
Download `credit_risk_dataset.csv` from Kaggle (`laotse/credit-risk-dataset`) and place it
in `data/raw/`:

```
data/raw/credit_risk_dataset.csv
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
across demographic groups. `person_age` is used as an input, and age is a sensitive attribute
in lending, so it should be reviewed before any real use. The decision threshold is chosen on
cross-validated training data rather than a real cost matrix. The results are a model
estimate, not a lending decision. Natural next steps are a cost-based threshold, validation
on more recent loans, a fairness review, and monitoring in production.
