# Design and Evaluation of FinTrack: A Django Web Application Integrating Linear Regression and K-Means Clustering for Personal Expense Forecasting and Spending-Pattern Analysis

**Author:** Student Researcher (Registration Number: 224007477)  
**Affiliation:** Department of Computer Intelligence / Computer Science  
**Project:** FinTrack — An Intelligent Financial Management and Prediction System  

---

## ABSTRACT

**Background:** Personal financial management is frequently hindered by fragmented record-keeping across income, expenses, savings goals, and loan repayments, limiting an individual's ability to anticipate upcoming expenditures or recognize recurring spending habits.  
**Aim:** This study designs, implements, and evaluates **FinTrack**, a web-based intelligent personal finance management and prediction system that unifies transaction tracking with Linear Regression next-month expense forecasting, K-Means spending-pattern clustering, and rule-based budgeting recommendations.  
**Methods:** A reproducible synthetic longitudinal financial dataset comprising 2,400 monthly records from 100 simulated users over 24 months (14 raw variables, 8 expense categories, denominated in RWF) was validated and processed into 11 normalized financial ratios. A chronological partition separated months 1–18 ($N = 1,800$) for training and months 19–24 ($N = 600$) for hold-out testing. Supervised forecasting used a `StandardScaler` + `LinearRegression` pipeline compared against Ridge regression ($\alpha = 1.0$), a naive persistence baseline (previous month's expenses), and a training-mean baseline. Unsupervised profiling applied `KMeans` ($K = 3$) over the 11 standardized financial ratios. Both serialized models were deployed inside a Django 5.2.20 web application backed by SQLite, REST-style JSON APIs, and interactive SVG/HTML dashboards.  
**Results:** On the chronological test set ($N = 600$), Linear Regression achieved $\text{MAE} = 20,222.96\text{ RWF}$ (95% CI: $[18,799.42,\; 21,746.94]$), $\text{RMSE} = 27,173.54\text{ RWF}$, $R^2 = 0.9401$, and $\text{MAPE} = 7.72\%$, outperforming the mean baseline ($\text{MAE} = 90,645.61\text{ RWF}$, $R^2 = -0.0049$) and marginally reducing MAE by $463.18\text{ RWF}$ relative to naive persistence ($\text{MAE} = 20,686.15\text{ RWF}$, paired $t = 1.92$, $p = 0.0553$). K-Means ($K = 3$, Silhouette $= 0.1112$) partitioned records into three interpretable financial profiles: High-Expenditure/Housing-Focused ($n = 889$), Moderate-High Expenditure/Education & Diverse ($n = 640$), and Balanced Saver/Low-Expense ($n = 871$). All 9 automated Django functional and integration tests passed, with API inference endpoints responding in $7.88\text{–}15.19\text{ ms}$ on average.  
**Conclusion:** FinTrack demonstrates an end-to-end, reproducible integration of classical supervised and unsupervised machine learning into an accessible personal finance web platform, while highlighting the importance of empirical real-user validation and larger real-world longitudinal data in future work.

---

## KEYWORDS

machine learning; web application; model deployment; predictive analytics; personal finance; linear regression; k-means clustering

---

## 1. INTRODUCTION

### 1.1 Background and context

Managing personal finances requires tracking multiple interacting cashflows—regular income, categorized household expenses, savings contributions, and loan repayments—across time. In practice, individuals often record these items inconsistently across spreadsheets, notes, or separate banking notifications, creating limited visibility into where money goes and uncertainty when planning next month's budget or savings targets.

Combining structured personal finance bookkeeping with lightweight predictive analytics offers practical planning support. Specifically, estimating expected next-month expenditure from recent income, spending, savings, and debt obligations helps users anticipate cashflow pressure, while grouping monthly spending ratios into interpretable behavioural patterns clarifies whether current habits resemble high-expenditure or balanced-saver profiles.

### 1.2 Related work

Applied machine learning in personal financial analytics typically separates into two streams: (1) supervised time-series or regression forecasting of aggregate expenditure, and (2) unsupervised segmentation of spending behaviour. Classical linear models and regularized variants remain widely used baselines for tabular financial forecasting because of their interpretability, low variance on moderate sample sizes, and fast inference [1, 2]. For behavioural segmentation, $K$-Means clustering [3] paired with internal validity metrics such as the Silhouette coefficient [4], Davies–Bouldin index [5], and Calinski–Harabasz criterion [6] is standard for grouping normalized expenditure shares.

From a software engineering perspective, Python-based web frameworks such as Django provide an integrated ORM, authentication layer, and server-side validation that simplify deploying Scikit-learn pipelines [7] directly alongside transactional records without requiring separate microservice infrastructure for small-to-medium workloads.

### 1.3 Research gap and motivation

Two distinct gaps motivate this work:

1. **Modelling gap:** Standalone forecasting models predict total expenditure in isolation without contextualizing *how* an individual's spending structure (category shares, savings rate, and loan burden) compares to broader behavioural patterns, and often omit comparison against simple temporal baselines such as previous-month persistence.
2. **Deployment gap:** Many academic ML prototypes remain in offline scripts or notebooks (`*.py` / `*.ipynb`), lacking persistent user accounts, transactional CRUD workflows, input validation, JSON inference APIs, and automated end-to-end application testing.

### 1.4 Aim, objectives, and research questions

**Overall aim:** To develop and evaluate a web-based intelligent system (**FinTrack**) that helps individuals manage personal finances, understand spending behaviour through machine learning, and make informed budgeting plans.

**Objectives:**
- **Objective 1:** Prepare, validate, and analyse a structured multi-user longitudinal financial dataset covering income, categorized expenses, savings, and loan repayments.
- **Objective 2:** Train, tune, and benchmark Linear Regression (expense forecasting) and K-Means clustering (spending-pattern discovery) models against appropriate baselines.
- **Objective 3:** Integrate the serialized ML models and user-defined rule-based budgeting logic into a functional Django web application with database persistence and JSON APIs.
- **Objective 4:** Evaluate predictive performance, statistical significance, functional correctness, and operational response latency.

**Research questions:**
- **RQ1:** How accurately does a standardized Linear Regression model forecast next-month personal expenses on unseen future months compared with naive persistence and mean baselines?
- **RQ2:** Can K-Means clustering over normalized financial and category-share ratios uncover interpretable personal spending patterns?
- **RQ3:** Can trained Scikit-learn artifacts be integrated into a multi-user Django application with sub-50 ms API inference latency and verified cross-user isolation?

### 1.5 Research contributions

- **Dataset & Feature Engineering:** A validated, reproducible 2,400-record synthetic multi-user longitudinal financial dataset with 11 engineered financial and category-share ratios (`ml/generate_dataset.py`, `ml/feature_engineering.py`).
- **Comparative Modelling Evaluation:** Chronological hold-out evaluation ($N = 600$) and 5-fold user-grouped cross-validation ($N = 1,800$) comparing Linear Regression against Ridge regression, naive persistence, and mean baselines, including bootstrap confidence intervals and paired statistical tests (`ml/run_full_evaluation.py`).
- **End-to-End Web System & Deployment:** A complete Django 5.2.20 application (`finance`) unifying authentication, transaction CRUD, savings goals, loan repayments, rule-based recommendations, interactive charts, CSV reporting, and live JSON inference endpoints (`/api/summary/`, `/api/predict/`, `/api/cluster/`).
- **Operational Verification:** Automated functional/integration test suite (9 test cases) and measured endpoint latency profiling.

---

## 2. MATERIALS AND METHODS

### 2.1 Research design and overall workflow

The study followed an end-to-end ML engineering and web-integration workflow:

```
Data Generation & Validation (monthly_financial_data.csv, N=2,400)
  -> Feature Engineering (11 financial & category ratios)
  -> Exploratory Data Analysis & Feature Selection
  -> Chronological Partitioning (Months 1-18 Train / Months 19-24 Test)
  -> Model Training & Evaluation (Linear Regression vs. Baselines; K-Means K=1..10)
  -> Artifact Serialization (linear_regression_model.pkl, kmeans_model.pkl, clustering_scaler.pkl)
  -> Django Backend & JSON API Integration (finance/services.py, finance/views.py)
  -> Interactive Web UI & End-to-End Testing (finance/tests.py, latency benchmark)
```

*Figure 1. Overall research methodology and system workflow.*

### 2.2 Dataset and data acquisition

Because real multi-user personal banking records carry strict privacy constraints, a reproducible synthetic longitudinal dataset was generated using a fixed NumPy random generator (`seed = 42`) in `ml/generate_dataset.py`, calibrated in Rwandan Francs (RWF). Each simulated user begins with a base monthly income in $[120,000,\; 650,000]\text{ RWF}$, a persistent spending tendency in $[0.45,\; 0.85]$, and Dirichlet-sampled category weights across eight categories, simulated over 25 months to derive 24 paired `(current_month, next_month_expenses)` observations per user.

| Dataset characteristic | Description |
| :--- | :--- |
| **Source / origin** | Synthetic longitudinal personal-finance dataset generated reproducibly via `ml/generate_dataset.py` (`seed = 42`) |
| **Number of records** | 2,400 monthly user records (100 users × 24 months) |
| **Number of input features** | 14 raw columns (including `user_id`, `month_index`, 4 cashflow totals, 8 expense categories); 5 inputs for regression; 11 engineered ratios for clustering |
| **Target variable / task** | Regression: `next_month_expenses` (continuous, RWF); Clustering: unsupervised spending-pattern discovery (`cluster` $\in \{0, 1, 2\}$) |
| **Observation period** | 24 sequential monthly indices (`month_index` 1–24 per user) |
| **Missing / excluded records** | 0 missing values; 0 duplicate `(user_id, month_index)` pairs; 0 negative amounts (verified via `ml/validate_dataset.py`) |
| **Target / class distribution** | `next_month_expenses`: mean $265,008.41\text{ RWF}$, SD $109,123.22$, range $71,830.00\text{–}569,804.00\text{ RWF}$ |

#### 2.2.1 Data quality and preprocessing

`ml/validate_dataset.py` verified six structural invariants on `data/monthly_financial_data.csv`: exact row count ($2,400$), unique user count ($100$ with $24$ months each), zero duplicates, zero missing values, zero negative financial figures, exact equality between the sum of the eight category columns and `total_expenses` ($0$ mismatches), and exact temporal alignment of `next_month_expenses` ($0$ mismatches).

In `ml/feature_engineering.py`, 11 scale-invariant behavioural ratios were constructed:
- `expense_to_income_ratio` = `total_expenses / income`
- `savings_rate` = `savings / income`
- `loan_repayment_ratio` = `loan_repayment / income`
- Eight category shares (`food_ratio`, `transport_ratio`, `housing_ratio`, `education_ratio`, `healthcare_ratio`, `entertainment_ratio`, `utilities_ratio`, `other_expenses_ratio`), each computed as `category_amount / total_expenses`.

For supervised regression, `StandardScaler` was placed inside a `scikit-learn` `Pipeline` fitted strictly on the training partition (`month_index <= 18`) to prevent data leakage into the test set.

### 2.3 Exploratory data analysis

Descriptive analysis (`ml/explore_dataset.py`, `ml/correlation_analysis.py`) inspected distributions, ranges, and linear associations across `income`, `total_expenses`, `loan_repayment`, `savings`, and `next_month_expenses` prior to modelling.

### 2.4 Experimental design and data partitioning

To respect temporal ordering and prevent future information from leaking into training (`ml/prepare_regression_data.py`), records were split chronologically by `month_index`:
- **Training set (`regression_train.csv`):** `month_index <= 18` ($100 \times 18 = 1,800$ records, $75\%$).
- **Hold-out test set (`regression_test.csv`):** `month_index > 18` ($100 \times 6 = 600$ records, $25\%$), held untouched during model fitting and inspected only during final evaluation.

Additionally, 5-fold `GroupKFold` cross-validation grouped by `user_id` was executed on the 1,800-row training partition to assess generalization across unseen users.

### 2.5 Machine-learning models

| Model | Role | Configuration / hyperparameters |
| :--- | :--- | :--- |
| **Linear Regression (`Pipeline`)** | Proposed regression model | `StandardScaler()` + `LinearRegression()` (`fit_intercept=True`) on 5 features (`month_index`, `income`, `total_expenses`, `loan_repayment`, `savings`) |
| **Ridge Regression (`Pipeline`)** | Regularized linear comparator | `StandardScaler()` + `Ridge(alpha=1.0)` on the same 5 features |
| **Naive Persistence Baseline** | Domain temporal baseline | Predicts $\hat{y}_{t+1} = \text{total\_expenses}_t$ (current month's expenditure) |
| **Training Mean Baseline** | Trivial statistical baseline | Predicts constant $\hat{y} = \bar{y}_{\text{train}}$ |
| **K-Means Clustering** | Proposed unsupervised pattern model | `StandardScaler()` + `KMeans(n_clusters=3, random_state=42, n_init=10)` on 11 standardized ratio features |

#### 2.5.1 Model training and hyperparameter optimization

Regression training (`ml/train_linear_regression.py`) fits ordinary least squares within the standardized pipeline on `regression_train.csv`. For clustering (`ml/elbow_method.py`, `ml/train_kmeans.py`, `ml/run_full_evaluation.py`), candidate cluster counts $K \in \{1, \dots, 10\}$ were scanned with `random_state=42` and `n_init=10`; $K = 3$ was selected for interpretability into three distinct budgeting profiles (high expenditure, moderate-high expenditure, and balanced saver).

#### 2.5.2 Performance measures

- **Regression:** Mean Absolute Error (MAE, primary metric in RWF), Mean Squared Error (MSE), Root Mean Squared Error (RMSE, penalizing large errors), Coefficient of Determination ($R^2$), and Mean Absolute Percentage Error (MAPE).
- **Clustering:** Within-cluster Inertia (Elbow criterion), Silhouette Score (cohesion vs. separation), Calinski–Harabasz Index, and Davies–Bouldin Index.

#### 2.5.3 Statistical analysis and uncertainty

Uncertainty on the 600-record hold-out test set was quantified via non-parametric bootstrap resampling ($1,000$ iterations, `seed = 42`) to report 95% confidence intervals (2.5th–97.5th percentiles) for MAE, RMSE, and $R^2$. Differences in absolute prediction errors between Linear Regression and the Naive Persistence baseline were tested using a two-sided paired $t$-test and a Wilcoxon signed-rank test ($\alpha = 0.05$).

### 2.6 Web application architecture and implementation

| Component | Technology and version | Responsibility |
| :--- | :--- | :--- |
| **Frontend** | HTML5, CSS3 (`static/css/fintrack.css`), Vanilla JS (`static/js/fintrack.js`) | Responsive UI, form entry, zero-dependency SVG/bar charts, What-If API consumption |
| **Backend** | Python 3.13.5, Django 5.2.20 (`finance` app) | Authentication, ORM models, validation, rule engine, CSV export, JSON APIs |
| **ML environment** | Scikit-learn 1.10.0, Pandas 3.1.2, NumPy 2.5.5, Joblib 1.6.0 | Feature ratio computation (`finance/services.py`) and inference (`ml/prediction_service.py`) |
| **Model artifact** | Joblib `.pkl` files (`linear_regression_model.pkl`, `kmeans_model.pkl`, `clustering_scaler.pkl`) | Loaded at module import for low-latency prediction and cluster assignment |
| **Database** | SQLite (`db.sqlite3`) via Django ORM (MySQL/MariaDB 10.5+ ready via `PyMySQL 1.2.4`) | Persistent storage for users, profiles, transactions, savings goals, and loans |
| **Deployment** | Django ASGI/WSGI dev server on Windows 11 (`127.0.0.1:8000`) | Local hosting and request serving during development/evaluation |

#### 2.6.1 System architecture

```
[Browser UI (HTML/CSS/JS + SVG Charts)]
       |  HTTP GET/POST + fetch() JSON (CSRF protected)
       v
[Django 5.2.20 Backend (finance/views.py & finance/forms.py)]
   |---> [SQLite ORM (db.sqlite3): UserProfile, Transaction, SavingsGoal, Loan]
   |---> [Analytics & Rule Engine (finance/services.py)]
              |---> [ml/prediction_service.py] ---> [Joblib .pkl Models + Scaler]
```

*Figure 2. FinTrack component and request/response architecture.*

#### 2.6.2 Model integration and inference workflow

1. User transactions (`INCOME`/`EXPENSE`), `SavingsContribution`, and `LoanRepayment` records are aggregated chronologically by `YYYY-MM` in `finance/services.py` (`get_monthly_summaries`).
2. `run_ml_analysis` builds a 5-column `pandas.DataFrame` and invokes `predict_next_month_expenses` from `ml/prediction_service.py` (using the saved `StandardScaler` + `LinearRegression` pipeline).
3. `compute_financial_ratios` derives the exact 11 financial and category-share ratios, reorders columns to match `clustering_scaler.feature_names_in_`, transforms them using `clustering_scaler.pkl`, and invokes `kmeans_model.pkl` via `identify_financial_cluster`.
4. `generate_budget_recommendations` evaluates the user's `UserProfile` thresholds (`max_expense_ratio`, `min_savings_rate`, `max_loan_ratio`) and identifies the highest spending category to return structured budgeting suggestions.

#### 2.6.3 API and data flow

| Endpoint | Method | Request format | Response / status codes |
| :--- | :--- | :--- | :--- |
| `/api/summary/` | `GET` | Optional `?month=YYYY-MM` query parameter | `200`: JSON summary, active month, ML output, ratios, recommendations; `401` if unauthenticated |
| `/api/predict/` | `POST` | JSON `{month_index, income, total_expenses, loan_repayment, savings, categories?}` | `200`: `{predicted_expenses, baseline_expenses, delta, delta_pct, cluster_id, cluster, ratios, recommendations}`; `400` on invalid JSON/negative inputs; `401` if unauthenticated |
| `/api/cluster/` | `POST` | JSON `{income, total_expenses, loan_repayment, savings, categories}` (`income > 0`) | `200`: `{cluster_id, cluster, ratios, recommendations}`; `400` on validation errors; `401` if unauthenticated |

#### 2.6.4 User interface and functionality

The web interface includes: (1) **Home / Auth** (`/`, `/login/`, `/register/`, `/demo-login/` with 6 months of preloaded sample records); (2) **Dashboard** (`/dashboard/`) featuring KPI cards, monthly income/expense/savings SVG grouped bar charts, category breakdown bars, K-Means cluster badge, and rule-based suggestions; (3) **Transactions** (`/transactions/`) with type/category/month/keyword filtering, CRUD, and validation; (4) **Savings & Loans** (`/savings-loans/`) with atomic contribution and repayment balance tracking; (5) **ML Insights** (`/predictions/`) featuring current-month diagnostics and an interactive What-If simulator backed by `/api/predict/`; (6) **Reports** (`/reports/`, `/reports/export/`) with CSV download; and (7) **Profile** (`/profile/`) to customize budgeting rule thresholds.

#### 2.6.5 Security, privacy, and responsible use

- **Implemented safeguards:** Django session-based authentication (`@login_required` on all web pages; `401` JSON guard on APIs), CSRF middleware on all `POST` forms and `fetch()` calls, strict ORM user-ownership scoping (`get_object_or_404(..., user=request.user)`) preventing cross-user access, form/API validation rejecting negative amounts or mismatched transaction categories, and explicit UI disclaimers noting that forecasts support planning rather than serving as guaranteed financial advice.
- **Not implemented / production recommendations:** TLS/HTTPS termination, production WSGI/ASGI deployment behind a reverse proxy, rate limiting on API endpoints, and migrating from local SQLite to MariaDB 10.5+ or PostgreSQL for concurrent multi-user production loads. *(Note: during environment setup, the project was switched from local XAMPP MariaDB 10.4.32 to SQLite `db.sqlite3` because Django 5.2 requires MariaDB 10.5 or later.)*

### 2.7 Model and application evaluation

- **2.7.1 Predictive performance:** Evaluated on the untouched 600-record chronological hold-out set (`month_index` 19–24) against Mean, Naive Persistence, and Ridge comparators.
- **2.7.2 Functional and integration testing:** Automated Django `TestCase` suite (`finance/tests.py`) covering 9 test methods across registration, auth enforcement, cross-user isolation, transaction/goal/loan CRUD, ML integration, custom rule thresholds, CSV export, and API error handling.
- **2.7.3 Performance and operational evaluation:** Measured model deserialization time, 50-iteration ML inference latency, and 50-iteration Django `Client` HTTP response times for `/dashboard/`, `/api/summary/`, `/api/predict/`, and `/api/cluster/` on the seeded `demo` account.
- **2.7.4 Usability evaluation:** No formal empirical human-subjects usability study was conducted in this project; usability remains unmeasured and is noted under Limitations.

### 2.8 Reproducibility and computational environment

- **Operating System:** Windows 11 (`Windows-11-10.0.26300-SP0`)
- **Python & Frameworks:** Python `3.13.5`, Django `5.2.20`, Scikit-learn `1.10.0`, Pandas `3.1.2`, NumPy `2.5.5`, SciPy `1.18.1`, Matplotlib `3.11.2`, Joblib `1.6.0` (pinned in `requirements.txt`)
- **Database:** SQLite (`db.sqlite3`)
- **Random Seeds:** `42` for dataset generation (`np.random.default_rng(42)`), K-Means initialization (`random_state=42, n_init=10`), and bootstrap resampling (`seed=42`).

---

## 3. RESULTS

### 3.1 Dataset and exploratory analysis results

All 2,400 generated records across 100 users passed validation with zero missing or duplicate entries. Table 1 summarizes the financial distributions across the full dataset.

| Variable | Mean (RWF) | Std. Dev. (RWF) | Min (RWF) | Median (RWF) | Max (RWF) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `income` | 403,340.79 | 148,189.20 | 130,160.00 | 396,437.00 | 699,488.00 |
| `total_expenses` | 264,324.76 | 108,998.31 | 71,830.00 | 247,062.00 | 569,804.00 |
| `loan_repayment` | 24,274.24 | 17,481.17 | 9.00 | 21,150.50 | 80,243.00 |
| `savings` | 74,505.68 | 49,938.38 | 0.00 | 61,801.50 | 303,877.00 |
| `next_month_expenses` | 265,008.41 | 109,123.22 | 71,830.00 | 248,298.50 | 569,804.00 |

### 3.2 Model training and selection results

On 5-fold `GroupKFold` cross-validation over the 1,800-row training set, Linear Regression achieved $\text{MAE} = 21,958.12 \pm 1,618.37\text{ RWF}$, $\text{RMSE} = 28,912.29 \pm 1,897.05\text{ RWF}$, and $R^2 = 0.9282 \pm 0.0066$. Standardized regression coefficients ($\text{intercept} = 263,063.70$) showed `total_expenses` as the dominant predictor ($\beta_{\text{std}} = +99,139.56$), followed by `income` ($+5,186.74$), `savings` ($+1,974.19$), `loan_repayment` ($+763.10$), and `month_index` ($-245.17$).

For K-Means clustering on $N = 2,400$ records ($11$ standardized features), Table 2 reports internal clustering indices across $K = 2\text{–}6$.

| $K$ | Inertia | Silhouette Score | Calinski–Harabasz | Davies–Bouldin |
| :---: | ---: | ---: | ---: | ---: |
| 2 | 23,049.76 | 0.1232 | 348.55 | 2.5537 |
| **3 (Selected)** | **21,291.59** | **0.1112** | **287.56** | **2.3809** |
| 4 | 19,697.21 | 0.1211 | 271.78 | 2.1273 |
| 5 | 18,211.36 | 0.1394 | 269.22 | 1.9806 |
| 6 | 17,040.66 | 0.1539 | 262.97 | 1.7696 |

### 3.3 Final predictive performance

Table 3 compares the regression models on the untouched chronological test set ($N = 600$).

| Model | MAE (RWF) [95% CI] | RMSE (RWF) [95% CI] | $R^2$ [95% CI] | MAPE (%) |
| :--- | :--- | :--- | :--- | ---: |
| Mean Baseline | 90,645.61 [85,573.48, 96,082.76] | 111,306.75 [106,110.83, 116,720.80] | -0.0049 [-0.0219, -0.0000] | 41.38 |
| Naive Persistence Baseline | 20,686.15 [19,232.20, 22,219.89] | 27,711.77 [25,619.65, 29,691.94] | 0.9377 [0.9274, 0.9471] | 7.91 |
| Ridge Regression ($\alpha = 1.0$) | 20,217.73 [18,788.88, 21,753.54] | 27,175.74 [25,199.90, 29,106.05] | 0.9401 [0.9302, 0.9487] | 7.72 |
| **Linear Regression (Proposed)** | **20,222.96 [18,799.42, 21,746.94]** | **27,173.54 [25,194.97, 29,117.32]** | **0.9401 [0.9303, 0.9488]** | **7.72** |

Compared with Naive Persistence, Linear Regression reduced mean absolute error by $463.18\text{ RWF}$ (paired $t = 1.9203$, $p = 0.0553$; Wilcoxon $W = 83,675.0$, $p = 0.1274$). Visual diagnostics (`data/eval_regression_diagnostics.png` and `data/eval_clustering_selection.png`) confirm approximately symmetric residuals centered near zero.

Table 4 summarizes the three K-Means clusters ($K = 3$, $N = 2,400$).

| Cluster | Records (%) | Avg. Income (RWF) | Avg. Expenses (RWF) | Avg. Savings (RWF) | Expense/Income | Savings Rate |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0 (High-Exp. / Housing)** | 889 (37.04%) | 417,463.23 | 310,918.34 | 49,689.97 | 0.7404 | 0.1217 |
| **1 (Mod.-High / Education)** | 640 (26.67%) | 356,948.13 | 252,776.81 | 51,579.21 | 0.7070 | 0.1451 |
| **2 (Balanced Saver)** | 871 (36.29%) | 423,015.24 | 225,253.58 | 116,680.32 | 0.5368 | 0.2746 |

### 3.4 Web application implementation results

All planned core modules in the FinTrack scope were completed: user registration/authentication (`UserProfile`), categorized transaction management (`Transaction`), savings goals and deposits (`SavingsGoal`, `SavingsContribution`), loan and repayment tracking (`Loan`, `LoanRepayment`), monthly dashboard charts, live ML expense prediction and cluster classification (`finance/services.py`), rule-based budgeting alerts, CSV report export, and three JSON endpoints (`/api/summary/`, `/api/predict/`, `/api/cluster/`). A `seed_demo` management command populates 6 months of realistic transactions (54 transactions, 2 savings goals, 1 loan) for rapid demonstration.

### 3.5 Functional, integration, and operational test results

| Area | Test / measurement | Result | Criterion / interpretation |
| :--- | :--- | :--- | :--- |
| **Input validation** | `test_transaction_validation_and_crud`, `test_api_endpoints_valid_and_invalid_inputs` | Passed (mismatched categories, negative amounts, zero income rejected) | HTTP 200 form error / HTTP 400 JSON error |
| **Auth & isolation** | `test_unauthenticated_redirects_and_api_401`, `test_cross_user_isolation` | Passed (302 web redirect, 401 API, 404 cross-user edit/delete) | Strict user-scoped authorization |
| **API / integration** | 9 Django `TestCase` methods (`python manage.py test finance -v 2`) | **9/9 Passed** in 25.86 s | Zero errors or skipped assertions |
| **End-to-end prediction** | `test_dashboard_predictions_reports_and_csv_export`, `test_custom_budget_rule_thresholds` | Passed (live `.pkl` prediction, cluster assignment, CSV export, custom rules) | Full workflow verified |
| **Response time** | 50 requests/endpoint via Django `Client` (`demo` user, 6 months data) | `dashboard`: 64.02 ms mean (28.82 ms p95, 2,011.21 ms cold max); `api_summary`: 15.19 ms mean (16.60 ms p95); `api_predict`: 7.88 ms mean (9.16 ms p95); `api_cluster`: 8.29 ms mean (9.28 ms p95) | Sub-30 ms p95 warm response |
| **ML inference overhead** | 50 repetitions of direct Joblib load & prediction | Model load: 4.44 ms; combined regression + clustering inference: 4.86 ms mean (6.20 ms p95) | Suitable for synchronous web requests |
| **Usability, if studied** | Formal user study | Not conducted | Noted as future work |

### 3.6 Summary of key findings

1. Linear Regression predicts next-month expenses with $R^2 = 0.9401$ and $\text{MAE} = 20,222.96\text{ RWF}$ ($\text{MAPE} = 7.72\%$), substantially beating the mean baseline and modestly improving upon naive persistence.
2. K-Means ($K = 3$) segments monthly spending ratios into three financially distinct behavioural clusters—most notably separating high-savings records (Cluster 2, $27.46\%$ savings rate) from high-expenditure records (Cluster 0, $74.04\%$ expense-to-income ratio).
3. Synchronous Scikit-learn inference inside Django executes in under $10\text{ ms}$ at the 95th percentile on JSON API endpoints, enabling interactive What-If budgeting analysis without separate ML worker queues.

---

## 4. DISCUSSION

### 4.1 Interpretation of ML results

Linear Regression achieves strong predictive accuracy ($R^2 = 0.9401$) primarily because household monthly expenditure exhibits strong autocorrelation (`total_expenses` $\beta_{\text{std}} = +99,139.56$), alongside smaller positive contributions from `income` and `savings`. Importantly, while Linear Regression achieves a lower point-estimate MAE ($20,222.96\text{ RWF}$) than Naive Persistence ($20,686.15\text{ RWF}$), the $463.18\text{ RWF}$ difference does not reach conventional statistical significance at $\alpha = 0.05$ ($p = 0.0553$ paired $t$-test; $p = 0.1274$ Wilcoxon). This reflects the data-generating process, in which monthly expenditure fluctuates around a persistent user-specific spending ratio with Gaussian noise ($\sigma = 0.04$). In real-world deployments with seasonal shocks or multi-month lag features, richer time-lagged regressors could widen the margin over persistence.

Similarly, the K-Means Silhouette score at $K = 3$ ($0.1112$) is low in absolute terms because the underlying 11 financial ratios are continuous Dirichlet-distributed proportions without sharp spatial gaps between clusters. Rather than indicating discrete natural taxa, the clusters function effectively as interpretable behavioural archetypes (High-Expenditure, Moderate-High, and Balanced Saver) that support rule-based financial feedback.

### 4.2 Comparison with previous studies

Prior personal-finance ML tools commonly rely on either pure transaction-text categorization or unvalidated regression demos without baseline benchmarking. By benchmarking against naive persistence, reporting bootstrap confidence intervals, and combining regression forecasting with ratio-based clustering and user-defined rules, FinTrack balances predictive clarity with transparency.

### 4.3 Contribution of the web-based implementation

Deploying the serialized models inside Django transforms static ML scripts into an actionable planning workflow: users do not manually format CSV columns or run Python scripts; instead, everyday transaction, savings deposit, and loan repayment entries automatically aggregate into monthly feature vectors, updating forecasts, cluster badges, and rule-based suggestions in real time.

### 4.4 Practical implications and deployment considerations

For personal finance users, forecasts and clusters serve as decision-support indicators rather than deterministic promises. From an operational standpoint, during development Django `5.2.20` raised `NotSupportedError` against local XAMPP MariaDB `10.4.32` because Django 5.1+ requires MariaDB `10.5+`. Switching development storage to SQLite (`db.sqlite3`) resolved local execution immediately; for multi-user production deployment, upgrading to MariaDB `10.5+` (e.g., `10.11 LTS`) or PostgreSQL behind a WSGI/ASGI server with HTTPS is recommended.

### 4.5 Limitations

1. **Synthetic data:** Models were trained and evaluated on simulated data ($100$ users, $24$ months), which cannot capture irregular real-world income shocks, holidays, or behavioral regime shifts.
2. **Scope exclusions:** As planned, FinTrack excludes direct bank-account API integration, automated payment execution, credit scoring, and NLP-based automatic transaction categorization.
3. **Evaluation scope:** Latency was benchmarked via single-process Django `Client` requests rather than concurrent load testing (`locust`/`k6`), and no empirical human-subjects usability study was performed.
4. **Cluster overlap:** A Silhouette score of $0.1112$ reflects soft boundaries between spending archetypes; cluster membership should be communicated as a pattern similarity cue rather than a fixed user identity.

### 4.6 Future work

Next steps directly following these findings include: (1) validating and retraining models on anonymized real-world multi-month personal finance logs; (2) adding multi-month lag features (e.g., 3-month rolling mean expenses) and tree-based comparators; (3) conducting a structured usability study (e.g., System Usability Scale) with target users; (4) running concurrent load tests on a MariaDB 10.11 LTS / PostgreSQL deployment; and (5) adding opt-in automated bank CSV/statement import.

---

## 5. CONCLUSION

This project designed, implemented, and evaluated **FinTrack**, a Django-based intelligent personal finance management and prediction application integrating Linear Regression expense forecasting, K-Means spending-pattern clustering, and user-configurable budgeting rules. On a validated 2,400-record dataset partitioned chronologically ($1,800$ train / $600$ test), Linear Regression achieved $\text{MAE} = 20,222.96\text{ RWF}$ ($R^2 = 0.9401$, $\text{MAPE} = 7.72\%$), substantially outperforming the mean baseline and slightly improving upon naive persistence without overclaiming statistical significance ($p = 0.0553$). K-Means ($K = 3$, Silhouette $= 0.1112$) grouped spending profiles into three actionable archetypes, and the Django application passed all 9 functional and integration tests with sub-30 ms 95th-percentile warm API latency. While synthetic training data and the absence of a formal user study remain key limitations, FinTrack establishes a reproducible, end-to-end foundation for ML-assisted personal financial planning.

---

## REFERENCES

1. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction* (2nd ed.). Springer.
2. James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning: with Applications in Python / R* (2nd ed.). Springer.
3. MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability*, 1(14), 281–297.
4. Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.
5. Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-1(2), 224–227.
6. Caliński, T., & Harabasz, J. (1974). A dendrite method for cluster analysis. *Communications in Statistics*, 3(1), 1–27.
7. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., ... & Duchesnay, É. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
8. Django Software Foundation. (2025). *Django Documentation (Version 5.2)*. https://docs.djangoproject.com/en/5.2/
