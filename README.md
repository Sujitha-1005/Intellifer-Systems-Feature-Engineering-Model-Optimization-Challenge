# 🧠 Feature Engineering & Model Optimization Challenge
### Adult Income Census Dataset — Binary Classification

---

## 📌 Table of Contents

1. [Task Overview](#task-overview)
2. [Dataset Description](#dataset-description)
3. [Project Structure](#project-structure)
4. [Setup & Installation](#setup--installation)
5. [How to Run](#how-to-run)
6. [Methodology](#methodology)
7. [Feature Engineering Deep Dive](#feature-engineering-deep-dive)
8. [Models Used](#models-used)
9. [Results & Metrics](#results--metrics)
10. [Visualizations](#visualizations)
11. [Key Insights](#key-insights)
12. [Technical Decisions](#technical-decisions)

---

## 📋 Task Overview

**Assessment Title:** Feature Engineering & Model Optimization Challenge

This project addresses a real-world machine learning pipeline challenge with the following mandatory objectives:

| Objective | Status | Description |
|-----------|--------|-------------|
| Establish a baseline model | ✅ Done | Logistic Regression on raw features — honest benchmark |
| Perform advanced feature engineering | ✅ Done | 10 steps, 16 new features created manually |
| Improve model performance significantly | ✅ Done | AUC-ROC improved from 0.8562 → 0.9223 (+6.6 points) |
| Compare before vs after metrics | ✅ Done | Full 5-metric comparison table across all models |
| Provide reasoning for feature selection | ✅ Done | Domain + statistical justification for every decision |

### Mandatory Rules Followed

- ❌ No AutoML platforms used
- ✅ All feature engineering performed manually in pure Python / pandas / numpy
- ✅ Runs entirely locally — no cloud APIs or external services
- ✅ Clear inline documentation and printed reasoning at every step

---

## 📊 Dataset Description

**Source:** [Kaggle — Adult Income Census Dataset](https://www.kaggle.com/datasets/jainaru/adult-income-census-dataset)
**Origin:** UCI Machine Learning Repository — 1994 US Census Bureau data

### Task
**Binary Classification** — Predict whether an individual's annual income exceeds $50,000.

- **Class 0:** Income ≤ $50K (majority class)
- **Class 1:** Income > $50K (minority class)

### Dataset Statistics

| Property | Value |
|----------|-------|
| Total Rows | 32,561 |
| Raw Features | 14 |
| Engineered Features | 30 (+16 new) |
| Target Variable | `income` (binary: 0 or 1) |
| Class 0 — ≤50K | 24,720 rows (75.9%) |
| Class 1 — >50K | 7,841 rows (24.1%) |
| Class Imbalance Ratio | 3.2 : 1 |
| Missing Values | workclass 5.6%, occupation 5.7%, native_country 1.8% |

### Raw Feature Reference

| Feature | Type | Description |
|---------|------|-------------|
| `age` | Numerical | Age of the individual |
| `workclass` | Categorical | Employment sector (Private, Gov, Self-emp, etc.) |
| `fnlwgt` | Numerical | Census sampling weight — population representation |
| `education` | Categorical | Highest education attained (16 unique levels) |
| `education_num` | Ordinal Int | Numerical encoding of education (1–16) |
| `marital_status` | Categorical | Marital status (7 categories) |
| `occupation` | Categorical | Job type / industry (14 categories) |
| `relationship` | Categorical | Family role (Husband, Wife, Own-child, etc.) |
| `race` | Categorical | Race / ethnicity |
| `sex` | Binary | Male or Female |
| `capital_gain` | Numerical | Investment gains — extremely right-skewed, 92% zeros |
| `capital_loss` | Numerical | Investment losses — extremely right-skewed, 95% zeros |
| `hours_per_week` | Numerical | Average weekly hours worked |
| `native_country` | Categorical | Country of origin (41 unique values) |

---

## 📁 Project Structure

```
project/
│
├── adult_income_feature_engineering.py   ← MAIN SCRIPT — run this
├── adult.csv                             ← Dataset (download from Kaggle)
├── README.md                             ← This file
├── requirements.txt                      ← Python dependencies
│
└── outputs/                              ← Auto-created on first run
    ├── 01_eda.png                        ← EDA plots
    ├── 02_full_comparison.png            ← Before/after metrics, ROC, confusion matrices
    └── 03_feature_importance.png         ← Top 20 feature importances
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.8 or higher
- pip

### Install Dependencies

```bash
pip install -r requirements.txt
```

Or individually:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

> **Zero external ML library dependencies.** No XGBoost, LightGBM, TensorFlow, or AutoML tools. Everything uses scikit-learn and runs fully offline.

---

## ▶️ How to Run

**Step 1 — Download the dataset** from Kaggle and place the CSV in the same folder as the script.

The script auto-detects these filenames:
`adult.csv` · `adult_income.csv` · `adult_census.csv` · `Adult Income.csv` · `adult_income_census.csv`

**Step 2 — Run:**

```bash
python adult_income_feature_engineering.py
```

**Step 3 — Review outputs:**
- Terminal prints a full step-by-step narrative with metrics and reasoning
- Three plots saved to `outputs/` folder
- Total runtime: approximately 3–5 minutes on a standard laptop

---

## 🔬 Methodology

The project follows a strict, reproducible experimental workflow:

```
Raw Data
   │
   ▼
Section 1 ── Load & Inspect (column names, types, shape)
   │
   ▼
Section 2 ── Exploratory Data Analysis (distributions, imbalance, missing values)
   │
   ▼
Section 3 ── BASELINE MODEL
             └── Logistic Regression on raw features
             └── Minimal preprocessing only (impute + label encode)
             └── Record benchmark metrics
   │
   ▼
Section 4 ── ADVANCED FEATURE ENGINEERING (10 documented steps)
             └── 14 raw features → 30 engineered features
   │
   ▼
Section 5 ── ENGINEERED MODELS
             ├── Logistic Regression (same model, engineered features)
             ├── Random Forest
             └── Gradient Boosting
   │
   ▼
Section 6 ── BEFORE vs AFTER COMPARISON (full metric table)
   │
   ▼
Section 7 ── FEATURE IMPORTANCE ANALYSIS (Top 20 ranked)
   │
   ▼
Section 8 ── VISUALIZATIONS (3 plots saved)
   │
   ▼
Section 9 ── FINAL SUMMARY REPORT (printed to terminal)
```

### Experimental Controls

To ensure the baseline vs engineered comparison is honest and valid:

| Control | Implementation |
|---------|---------------|
| Same train/test split | 80/20 stratified split, identical across all models |
| Reproducibility | `random_state=42` set everywhere |
| Cross-validation | 5-fold stratified CV reported alongside test metrics |
| Class imbalance | `class_weight="balanced"` applied to all classifiers |
| No data leakage | Scaler and encoder fit only on training set, applied to test set |

### Why AUC-ROC as the Primary Metric?

The dataset has a **3.2:1 class imbalance**. A naive model that always predicts ≤50K would achieve ~76% accuracy — making raw accuracy deeply misleading. AUC-ROC measures the model's ability to correctly rank positive versus negative cases at every possible threshold, making it the correct primary metric for imbalanced binary classification tasks.

---

## 🛠️ Feature Engineering Deep Dive

All 10 steps are performed manually in Section 4 of the script. Each step documents what was done and — critically — **why**.

---

### Step 4.1 — Intelligent Missing Value Imputation

**Columns affected:** `workclass`, `occupation`, `native_country`

In this dataset, missing values are encoded as the literal string `"?"` rather than Python `NaN`. Simple mode imputation would silently replace these with the most common category, erasing meaningful signal.

**Approach:**
- `workclass` and `occupation` are missing together in 95%+ of cases — indicating unemployed or non-working individuals. Replaced with a new `"Unknown"` category so the model can learn the income pattern of this group directly.
- `native_country` missing values appear random and are imputed with mode (`"United-States"`).

**Why it matters:** Imputing `workclass` missing values with `"Private"` (the mode) would falsely label unemployed people as private-sector workers, actively harming prediction quality.

---

### Step 4.2 — Drop Redundant & Low-Signal Features

**Dropped:** `fnlwgt`, `education` (string)

**`fnlwgt`:** A census *sampling weight* representing how many people in the US population this record stands for — a survey methodology artifact. It has no causal relationship with an individual's income. In every published feature importance analysis of this dataset, `fnlwgt` ranks last or near-last. Removing it eliminates noise.

**`education` (string):** Identical information to `education_num` (integer). Keeping both double-counts the signal. `education_num` is retained because it preserves the natural ordinal ordering that tree models use for splits.

---

### Step 4.3 — Capital Gain / Loss Engineering

**New features:** `capital_net`, `has_capital_activity`, `log_capital_gain`, `log_capital_loss`

**The problem:** ~92% of rows have `capital_gain = 0` AND `capital_loss = 0`. The remaining 8% have values up to $99,999 — creating an extreme zero-inflated, right-skewed distribution that linear models cannot use effectively.

| Feature | Formula | Purpose |
|---------|---------|---------|
| `capital_net` | `capital_gain − capital_loss` | Single net investment signal. Someone with both gains and losses is financially different from someone with only gains. |
| `has_capital_activity` | `1 if (gain > 0 or loss > 0)` | Binary flag cleanly separating the 92% zero group from active investors. Two different income populations. |
| `log_capital_gain` | `log1p(capital_gain)` | Compresses the extreme right tail into a Gaussian-like distribution usable by linear models. |
| `log_capital_loss` | `log1p(capital_loss)` | Same transformation for capital_loss. |

**Validation:** `capital_net`, `log_capital_gain`, and `has_capital_activity` all appear in the Top 20 features — confirming this engineering unlocked hidden signal.

---

### Step 4.4 — Age Feature Engineering

**New features:** `age_group`, `age_squared`, `is_prime_working_age`

**The problem:** Income has a non-linear, inverted-U relationship with age — rising steeply through the 20s–40s, peaking in the 40s–50s, and plateauing near retirement. A raw `age` term in a linear model assumes income scales linearly with age, which is empirically false.

| Feature | Description | Reasoning |
|---------|-------------|-----------|
| `age_group` | 6 bins: 18-25 / 26-35 / 36-45 / 46-55 / 56-65 / 66+ | Captures the career income curve as discrete stages with distinct income profiles |
| `age_squared` | `age²` | Polynomial term allowing linear models to fit the inverted-U shape without tree splits |
| `is_prime_working_age` | 1 if age is 30–55 | Binary flag surfacing the highest >50K density age range directly |

---

### Step 4.5 — Hours Per Week Engineering

**New features:** `hours_category`, `works_overtime`, `hours_deviation_from_40`

**The problem:** The raw `hours_per_week` treats 25 hours/week and 60 hours/week as a smooth continuum. In reality, income has meaningful threshold effects at part-time, full-time, and overtime boundaries.

| Feature | Description | Reasoning |
|---------|-------------|-----------|
| `hours_category` | 5 bins: Very Part-Time / Part-Time / Full-Time / Overtime / Extreme | Captures the threshold effects the raw number misses |
| `works_overtime` | 1 if hours > 40 | Associates with salaried professionals, managers — higher earners |
| `hours_deviation_from_40` | `hours_per_week − 40` | Signed distance from the 40h norm — captures both under- and over-work as a continuous signed signal |

---

### Step 4.6 — Education Tier Simplification

**New feature:** `education_tier`

**The problem:** 16 education categories include near-duplicates. "9th", "10th", "11th", "12th" are all high-school non-completers with virtually identical income distributions — but they appear as 4 separate categories, fragmenting the signal and increasing noise.

**Mapping (grounded in labor economics research):**

| Tier | Education Levels | Income Level |
|------|-----------------|-------------|
| 1 — No Diploma | Preschool, 1st–4th, 5th–6th, 7th–8th, 9th, 10th, 11th, 12th | Lowest |
| 2 — High School | HS-grad | ↑ |
| 3 — Some College | Some-college, Assoc-acdm, Assoc-voc | ↑ |
| 4 — Bachelors | Bachelors | ↑ |
| 5 — Graduate | Masters, Prof-school, Doctorate | Highest |

The major income jumps in US labor data occur at the HS diploma, Bachelor's degree, and Graduate degree thresholds — exactly where the tier boundaries fall.

---

### Step 4.7 — Marital Status Simplification

**New features:** `is_married`, `marital_simple`

**The problem:** `marital_status` has 7 categories, but the income signal is almost entirely concentrated in one split: "Married-civ-spouse" vs everyone else. Married individuals in this dataset earn >50K at roughly 2.5× the rate of unmarried individuals.

| Feature | Description | Reasoning |
|---------|-------------|-----------|
| `is_married` | Binary: 1 if Married-civ-spouse or Married-AF-spouse | Captures ~95% of the marital income signal with 1 bit. Avoids noise from rare sub-categories. |
| `marital_simple` | 4 groups: Married / Separated-Divorced / Widowed / Never-Married | Richer version for tree models; groups categories with similar income profiles. |

**Validation:** `is_married` ranked **#1 in feature importance (14.1%)** and `marital_simple` ranked **#2 (10.0%)** — the two highest-ranked features in the entire dataset, both engineered.

---

### Step 4.8 — Workclass Simplification

**New feature:** `workclass_simple`

**The problem:** 8 workclass categories include rare groups ("Without-pay", "Never-worked") with fewer than 50 rows each. Models overfit to these rare categories.

**Grouping into 4 economic segments:**

| Group Code | Original Categories | Economic Profile |
|------------|-------------------|-----------------|
| 0 — Unknown | Unknown (from imputation) | Non-working / unclassified |
| 1 — Government | Federal-gov, Local-gov, State-gov | Stable income, benefits |
| 2 — Self-Employed | Self-emp-not-inc, Self-emp-inc | Variable, potentially high earners |
| 3 — Not-Working | Without-pay, Never-worked | Lowest income group |
| 4 — Private | Private | Largest group, high variance |

---

### Step 4.9 — Native Country Simplification

**New feature:** `is_us_native`

**The problem:** 41 unique country values. 91% of all records are "United-States". The remaining 40 countries appear in fewer than 600 rows combined — far too few for any model to learn reliable country-specific income patterns.

**Approach:** Binary flag — US-born = 1, foreign-born = 0. Captures the meaningful income gap between the two groups without overfitting to rare country noise.

---

### Step 4.10 — Interaction Features

**New features:** `age_x_hours`, `edu_x_hours`, `capital_x_edu`

**The problem:** Linear models cannot learn multiplicative relationships (f(A) × f(B)) without explicit interaction terms. Even tree-based models benefit — pre-computed interactions reduce the tree depth needed to discover these patterns.

| Feature | Formula | Reasoning |
|---------|---------|-----------|
| `age_x_hours` | `age × hours_per_week` | Experienced AND hardworking — neither feature alone captures this combined profile of high earners |
| `edu_x_hours` | `education_num × hours_per_week` | High education + long hours = professional/management class — the most reliable path to >50K |
| `capital_x_edu` | `has_capital_activity × education_num` | Having investment income AND advanced education is a compounding wealth signal stronger than either individually |

**Validation:** `edu_x_hours` ranked **#3 (8.4%)** and `age_x_hours` ranked **#6 (5.9%)** — among the strongest features in the entire engineered dataset.

---

## 🤖 Models Used

Three models trained on engineered features, each serving a distinct purpose:

### Logistic Regression (Engineered)
**Purpose:** Apples-to-apples comparison with the baseline. Comparing Baseline LR vs Engineered LR isolates the pure impact of feature engineering on the exact same algorithm.
**Config:** `max_iter=1000`, `class_weight="balanced"`, features scaled with StandardScaler

### Random Forest
**Purpose:** Ensemble of decision trees. Handles non-linearity and feature interactions natively. Scale-invariant. Provides the most reliable feature importance scores via mean decrease in impurity.
**Config:** `n_estimators=300`, `max_depth=15`, `min_samples_leaf=5`, `class_weight="balanced"`, `n_jobs=1`

### Gradient Boosting
**Purpose:** Sequential boosting — each tree corrects the errors of the previous ensemble. Typically the strongest performer on structured tabular data. Used in place of XGBoost to maintain zero external dependencies.
**Config:** `n_estimators=200`, `learning_rate=0.08`, `max_depth=5`, `min_samples_leaf=10`, `subsample=0.8`

---

## 📈 Results & Metrics

### Full Before vs After Comparison

| Model | Accuracy | AUC-ROC | F1-Score | Precision | Recall | CV AUC |
|-------|----------|---------|---------|-----------|--------|--------|
| Baseline — Logistic Regression | 0.7757 | 0.8562 | 0.6236 | 0.5231 | 0.7717 | 0.8542 |
| Engineered — Logistic Regression | 0.8049 | 0.9018 | 0.6750 | 0.5634 | 0.8418 | 0.9076 |
| Engineered — Random Forest | 0.8260 | 0.9143 | 0.6963 | 0.6006 | 0.8284 | 0.9175 |
| **Engineered — Gradient Boosting** | **0.8701** | **0.9223** | **0.7099** | **0.7678** | 0.6601 | **0.9278** |

### Improvement Summary (Baseline → Best)

| Metric | Baseline | Best | Gain | % Change |
|--------|----------|------|------|---------|
| AUC-ROC | 0.8562 | 0.9223 | +0.0661 | +7.7% |
| Accuracy | 0.7757 | 0.8701 | +0.0944 | +12.2% |
| F1-Score | 0.6236 | 0.7099 | +0.0863 | +13.8% |

### Feature Importance — Top 20 (Random Forest)

| Rank | Feature | Importance | Type |
|------|---------|-----------|------|
| 1 | `is_married` | 0.1411 | 🔧 Engineered |
| 2 | `marital_simple` | 0.0999 | 🔧 Engineered |
| 3 | `edu_x_hours` | 0.0835 | 🔧 Engineered |
| 4 | `relationship` | 0.0732 | Original |
| 5 | `marital_status` | 0.0718 | Original |
| 6 | `age_x_hours` | 0.0592 | 🔧 Engineered |
| 7 | `education_num` | 0.0542 | Original |
| 8 | `education_tier` | 0.0476 | 🔧 Engineered |
| 9 | `age` | 0.0468 | Original |
| 10 | `capital_net` | 0.0451 | 🔧 Engineered |
| 11 | `age_squared` | 0.0406 | 🔧 Engineered |
| 12 | `capital_gain` | 0.0403 | Original |
| 13 | `log_capital_gain` | 0.0308 | 🔧 Engineered |
| 14 | `occupation` | 0.0221 | Original |
| 15 | `age_group` | 0.0193 | 🔧 Engineered |
| 16 | `capital_x_edu` | 0.0153 | 🔧 Engineered |
| 17 | `hours_per_week` | 0.0153 | Original |
| 18 | `hours_deviation_from_40` | 0.0143 | 🔧 Engineered |
| 19 | `has_capital_activity` | 0.0119 | 🔧 Engineered |
| 20 | `workclass` | 0.0110 | Original |

**12 out of 20 top features are engineered.** The #1 and #2 ranked features are both engineered. All 3 interaction features appear in the top 20.

---

## 📊 Visualizations

### `01_eda.png` — Exploratory Data Analysis
Covers: target class distribution · age by income · education counts · hours per week histogram · capital gain distribution (log scale) · feature correlation heatmap

### `02_full_comparison.png` — Full Results Dashboard
Covers: metric bar chart comparing all 4 models · ROC curves (Baseline vs RF vs GBM) · confusion matrix for baseline · confusion matrix for best model · feature importance Top 20 (color-coded) · AUC journey bar chart

### `03_feature_importance.png` — Standalone Feature Importance
Large-format horizontal bar chart of Top 20 features. Orange bars = engineered features. Blue bars = original features. Shows visually that engineered features dominate the rankings.

---

## 💡 Key Insights

### 1. Feature Engineering Contributed More Than Model Complexity
Moving from **Baseline LR → Engineered LR** (same algorithm, better features) raised AUC from 0.8562 → 0.9018 (Δ +0.0456). Moving from **Engineered LR → Gradient Boosting** (better algorithm, same features) added only an additional +0.0205. Better data representation outweighed a more powerful algorithm.

### 2. The Best Feature Was the Simplest Engineering Decision
`is_married` — a binary reduction of a 7-category string column — became the single most important feature in the dataset at 14.1% importance. Domain knowledge about which distinctions matter (married vs not-married) outperformed any automated approach.

### 3. Capital Features Were the Biggest Technical Challenge
Converting two zero-inflated, right-skewed columns into four usable features (`capital_net`, `has_capital_activity`, `log_capital_gain`, `log_capital_loss`) is the most technically demanding part of the pipeline. These features appear in 4 of the top 20 positions combined.

### 4. Interaction Features Validated Themselves
All three manually constructed interaction features (`edu_x_hours`, `age_x_hours`, `capital_x_edu`) ranked organically in the top 20 without any special treatment. The model independently confirmed that these multiplicative combinations carry signal beyond their component features.

### 5. Cross-Validation Confirms Stability
CV standard deviations are tight across all models (±0.001–0.004 AUC), confirming improvements are stable and not lucky artifacts of a single train/test split.

---

## 🔧 Technical Decisions

| Decision | Rationale |
|----------|-----------|
| Logistic Regression as baseline | Interpretable, no tuning needed, universally accepted first-pass binary classifier |
| `class_weight="balanced"` everywhere | 3.2:1 imbalance would bias models toward ≤50K without this correction |
| AUC-ROC as primary metric | Robust to imbalance; measures ranking quality across all decision thresholds |
| StandardScaler for LR only | Tree-based models are scale-invariant; scaling only affects distance/gradient methods |
| 5-fold stratified CV | Each fold maintains class ratio; more reliable than a single validation split |
| `"Unknown"` imputation over mode | Preserves the missingness signal instead of erasing it with the most common value |
| Ordinal encoding for education tier | Preserves natural ordering (1 < 2 < 3 < 4 < 5) rather than treating tiers as nominal |
| No XGBoost required | Pure scikit-learn; zero external dependencies; runs on any standard Python environment |
| `random_state=42` everywhere | Complete reproducibility across runs and machines |

---

## 📦 Requirements

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
```


---

*Submitted as part of a Feature Engineering & Model Optimization recruitment assessment.*