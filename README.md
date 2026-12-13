# Credit Risk Default Prediction

**Building and Comparing Machine Learning Models**
---

## Overview

A lender needs to know which borrowers will default on a loan. Missing a defaulter costs
more than rejecting a good customer, so the model is judged mainly by its **recall on the
default class**, together with precision, F1 and ROC-AUC. Accuracy alone is misleading
because defaults are the minority class.

This project cleans and explores the data, trains six classification algorithms - Logistic
Regression, Decision Tree, Random Forest, SVM, KNN and XGBoost - and evaluates each one on a
held-out test set and with cross-validation. A regression extension predicts the interest
rate directly. The two strongest candidates are tuned, a decision threshold is selected with
a stated business reason, and a final model is recommended. The result is served through a
Streamlit app.

## Headline result

**Tuned XGBoost** is the recommended model: **ROC-AUC 0.9506** and **test F1 0.8394**
(cross-validated F1 0.8333). Because defaults are the minority class, accuracy is not the
headline: the model is judged by how well it ranks and catches defaulters.

Two operating points are reported, both with thresholds chosen on cross-validated training
probabilities and applied once to the test set:

| Operating point | Threshold | Precision | Recall | F1 |
|---|---|---|---|---|
| Recall-oriented | 0.236 | 0.812 | 0.815 | 0.813 |
| High-precision | 0.586 | **0.976** | 0.740 | 0.842 |

The recall-oriented point catches the most defaulters. The high-precision point makes almost
every rejection correct (97.6% precision), at the cost of missing about 26% of defaulters.
The right choice depends on whether a missed default or a rejected good customer costs more.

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
[7] Model training            six algorithms: Logistic Regression, Decision Tree,
  |                           Random Forest, SVM (RBF), KNN and XGBoost
  |
  v
[8] Evaluation                test metrics, confusion matrices, 5-fold stratified CV,
  |                           ROC curves, overfitting check
  v
[9] Comparison table     ------------------->  reports/model_comparison.csv
  |
  v
[10] Tuning + threshold       RandomizedSearchCV on the best two; model chosen by CV F1;
  |                           thresholds from CV probabilities on the training folds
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

Six algorithms are trained so the comparison covers the main algorithm families rather than
a set of similar models. Each one tests a different assumption about the data.

| Model | Family | Why it is in the comparison |
|---|---|---|
| Logistic Regression | Linear | Fast, interpretable baseline; shows how far a linear decision boundary gets. |
| Decision Tree | Single tree | Non-linear and directly readable; captures threshold effects. |
| Random Forest | Bagged ensemble | Averaging many trees removes the variance of one tree while keeping non-linear splits. |
| SVM (RBF) | Kernel / margin | Bends a non-linear boundary in a way that differs from the tree methods; `class_weight="balanced"` to test the effect on recall. |
| KNN | Instance-based | Makes no assumption about the shape of the boundary; a simple non-parametric reference. |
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
| XGBoost | 1.33 | 0.9373 | 0.9679 | 0.7375 | 0.8372 | 0.9487 | 0.8308 |
| Random Forest | 1.20 | 0.9353 | 0.9801 | 0.7187 | 0.8293 | 0.9336 | 0.8205 |
| Decision Tree | 0.16 | 0.9315 | 0.9847 | 0.6976 | 0.8166 | 0.9022 | 0.8084 |
| SVM (RBF) | 15.87 | 0.8656 | 0.6644 | 0.7785 | 0.7169 | 0.9040 | 0.7159 |
| KNN | 0.09 | 0.8852 | 0.8791 | 0.5508 | 0.6773 | 0.8790 | 0.6675 |
| Logistic Regression | 0.16 | 0.8499 | 0.7283 | 0.5005 | 0.5933 | 0.8624 | 0.6069 |

The SVM uses `class_weight="balanced"`, which trades precision for recall, so its recall is
high but its F1 is lower than the tree models. The saved table, including the tuned models,
their tuning times, and the advantages and limitations of each algorithm, is in
`reports/model_comparison.csv`.

## Best model

**Tuned XGBoost**, chosen by cross-validated F1 on the training folds:

| Metric | Value |
|---|---|
| Accuracy | 0.9374 |
| Precision | 0.9550 |
| Recall | 0.7488 |
| F1 | 0.8394 |
| ROC-AUC | 0.9506 |
| Cross-validated F1 (mean) | 0.8333 |

The final model is selected by cross-validated F1 on the training folds; the test metrics are
reported for comparison. XGBoost holds the highest cross-validated F1 of the six models and
its score is stable (standard deviation 0.0081). Boosting fits the non-linear feature
interactions and the imbalance in this dataset better than a single tree, a bagged forest, a
linear boundary, a kernel model or a nearest-neighbour rule.

### Hyperparameter tuning

`RandomizedSearchCV` (5-fold stratified, `scoring="f1"`, 40 sampled configurations) was run
for Random Forest and XGBoost. On the test set, tuning gave no real improvement: tuned
XGBoost F1 = 0.8394 against 0.8372 for the notebook's own settings, and tuned Random Forest
F1 = 0.8280 against 0.8293. The cross-validated F1 standard deviation is about 0.008, so
these gaps are within noise rather than a real gain. Tuned XGBoost still holds the highest
F1, so it is kept as the final model.

### Decision thresholds

The default 0.5 threshold is not optimal when defaults are rare, so two operating points are
derived from cross-validated probabilities on the **training** set and applied once to the
test set.

| Operating point | Threshold | Precision | Recall | F1 |
|---|---|---|---|---|
| Recall-oriented | 0.236 | 0.8116 | 0.8147 | 0.8131 |
| High-precision | 0.586 | 0.9758 | 0.7399 | 0.8416 |

The recall-oriented threshold is the highest precision available while keeping recall at or
above 0.80. It lifts recall on the default class from 0.7488 (at 0.5) to **0.8147** (about 7
points) while precision falls from 0.9550 to 0.8116; the trade-off favours catching defaulters
because a missed default is more costly than a rejected good customer. The high-precision
threshold is chosen as the point where precision first reaches 0.97. It makes almost every
rejection correct (**97.6%** precision) while still catching 0.740 of defaulters, so a lender
who wants few false alarms can pick it instead. The model file stores the recall-oriented
threshold together with the model, so the app applies that cut-off.

## Key findings

- Default risk rises sharply with the loan grade: grade G defaults at **98.44%** and grade
  A at **9.96%**. Grade G has only 64 rows, so its rate is unstable.
- By loan intent, **DEBTCONSOLIDATION** has the highest default rate (**28.68%**) and
  VENTURE the lowest (14.86%).
- By home ownership, **RENT** borrowers default at **31.61%** against **7.49%** for OWN.
  The "OTHER" group has only 106 rows, so its rate is also unstable.
- A previous default on file raises the default rate to **37.86%** (against 18.44%).
- The features the model relies on most (permutation importance) are `loan_percent_income`
  (0.226), `loan_grade` (0.216), `person_home_ownership` (0.163), `loan_intent` (0.128) and
  `person_income` (0.121).
- `loan_int_rate` has an almost zero importance (0.006): the rate is largely set by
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
  probability of default, the risk band and the decision at the 0.236 threshold, and notes
  that the result is a model estimate, not a lending decision. The derived features are
  computed the same way as in the notebook.
- **Model comparison** - the model metrics, the F1 / precision-recall-F1 / ROC-AUC charts and
  the full table (six default models plus the two tuned ones) from
  `reports/model_comparison.csv`.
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
