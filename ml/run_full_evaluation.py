"""Reproducible ML & web-latency evaluation script for FinTrack research report."""

import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / 'data'
ML_DIR = PROJECT_DIR / 'ml'


def bootstrap_regression_ci(y_true, y_pred, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    maes, rmses, r2s = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_t[idx]
        yp = y_p[idx]
        maes.append(mean_absolute_error(yt, yp))
        rmses.append(np.sqrt(mean_squared_error(yt, yp)))
        r2s.append(r2_score(yt, yp))
    return {
        'mae_ci': [round(float(np.percentile(maes, 2.5)), 2), round(float(np.percentile(maes, 97.5)), 2)],
        'rmse_ci': [round(float(np.percentile(rmses, 2.5)), 2), round(float(np.percentile(rmses, 97.5)), 2)],
        'r2_ci': [round(float(np.percentile(r2s, 2.5)), 4), round(float(np.percentile(r2s, 97.5)), 4)],
    }


def evaluate_regression():
    train_df = pd.read_csv(DATA_DIR / 'regression_train.csv')
    test_df = pd.read_csv(DATA_DIR / 'regression_test.csv')
    features = ['month_index', 'income', 'total_expenses', 'loan_repayment', 'savings']
    target = 'next_month_expenses'

    X_train, y_train = train_df[features], train_df[target]
    X_test, y_test = test_df[features], test_df[target]

    # Load deployed Linear Regression pipeline
    lr_model = joblib.load(ML_DIR / 'linear_regression_model.pkl')
    lr_preds = lr_model.predict(X_test)

    # Comparator: Ridge Regression
    ridge_model = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=1.0))])
    ridge_model.fit(X_train, y_train)
    ridge_preds = ridge_model.predict(X_test)

    # Baseline 1: Naive Persistence (predict previous month's total_expenses)
    naive_preds = test_df['total_expenses'].values

    # Baseline 2: Training Mean Predictor
    mean_preds = np.full(len(y_test), float(y_train.mean()))

    models = {
        'Mean Baseline': mean_preds,
        'Naive Persistence Baseline': naive_preds,
        'Ridge Regression (alpha=1.0)': ridge_preds,
        'Linear Regression (Proposed)': lr_preds,
    }

    metrics = {}
    for name, preds in models.items():
        mae = float(mean_absolute_error(y_test, preds))
        mse = float(mean_squared_error(y_test, preds))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_test, preds))
        mape = float(np.mean(np.abs((y_test - preds) / y_test)) * 100.0)
        ci = bootstrap_regression_ci(y_test, preds)
        metrics[name] = {
            'MAE': round(mae, 2),
            'MSE': round(mse, 2),
            'RMSE': round(rmse, 2),
            'R2': round(r2, 4),
            'MAPE_pct': round(mape, 2),
            **ci,
        }

    # 5-fold GroupKFold CV on training data (grouped by user_id to prevent leakage across users)
    gkf = GroupKFold(n_splits=5)
    cv_maes, cv_rmses, cv_r2s = [], [], []
    for tr_idx, val_idx in gkf.split(X_train, y_train, groups=train_df['user_id']):
        fold_pipe = Pipeline([('scaler', StandardScaler()), ('regression', LinearRegression())])
        fold_pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        p = fold_pipe.predict(X_train.iloc[val_idx])
        cv_maes.append(mean_absolute_error(y_train.iloc[val_idx], p))
        cv_rmses.append(np.sqrt(mean_squared_error(y_train.iloc[val_idx], p)))
        cv_r2s.append(r2_score(y_train.iloc[val_idx], p))

    # Statistical comparison vs Naive Persistence Baseline on absolute errors
    lr_abs_err = np.abs(y_test.values - lr_preds)
    naive_abs_err = np.abs(y_test.values - naive_preds)
    t_stat, p_val_t = stats.ttest_rel(naive_abs_err, lr_abs_err)
    w_stat, p_val_w = stats.wilcoxon(naive_abs_err, lr_abs_err)

    # Extract fitted linear model coefficients (standardized and unstandardized)
    scaler = lr_model.named_steps['scaler']
    reg = lr_model.named_steps['regression']
    std_coefs = {f: round(float(c), 2) for f, c in zip(features, reg.coef_)}
    raw_coefs = {
        f: round(float(c / s), 6)
        for f, c, s in zip(features, reg.coef_, scaler.scale_)
    }

    # Plot 1: Actual vs Predicted + Error Distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(y_test, lr_preds, alpha=0.45, color='#2563eb', s=20)
    mn, mx = min(y_test.min(), lr_preds.min()), max(y_test.max(), lr_preds.max())
    axes[0].plot([mn, mx], [mn, mx], 'r--', linewidth=1.5, label='Perfect Prediction')
    axes[0].set_title('Actual vs. Predicted Next-Month Expenses (Test N=600)')
    axes[0].set_xlabel('Actual Expenses (RWF)')
    axes[0].set_ylabel('Predicted Expenses (RWF)')
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    errors = y_test.values - lr_preds
    axes[1].hist(errors, bins=28, color='#14b8a6', edgecolor='#0f172a', alpha=0.85)
    axes[1].axvline(0, color='#dc2626', linestyle='--', linewidth=1.5)
    axes[1].set_title('Residual Error Distribution (Test N=600)')
    axes[1].set_xlabel('Residual Error: Actual - Predicted (RWF)')
    axes[1].set_ylabel('Frequency')
    axes[1].grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(DATA_DIR / 'eval_regression_diagnostics.png', dpi=180)
    plt.close(fig)

    return {
        'train_n': int(len(train_df)),
        'test_n': int(len(test_df)),
        'metrics': metrics,
        'cv_5fold': {
            'MAE_mean': round(float(np.mean(cv_maes)), 2),
            'MAE_std': round(float(np.std(cv_maes)), 2),
            'RMSE_mean': round(float(np.mean(cv_rmses)), 2),
            'RMSE_std': round(float(np.std(cv_rmses)), 2),
            'R2_mean': round(float(np.mean(cv_r2s)), 4),
            'R2_std': round(float(np.std(cv_r2s)), 4),
        },
        'stat_test_vs_naive': {
            'mean_abs_err_diff_RWF': round(float(np.mean(naive_abs_err - lr_abs_err)), 2),
            'paired_t_stat': round(float(t_stat), 4),
            'paired_t_pvalue': float(p_val_t),
            'wilcoxon_stat': round(float(w_stat), 2),
            'wilcoxon_pvalue': float(p_val_w),
        },
        'standardized_coefficients': std_coefs,
        'raw_coefficients': raw_coefs,
        'intercept': round(float(reg.intercept_), 2),
    }


def evaluate_clustering():
    scaled_df = pd.read_csv(DATA_DIR / 'scaled_clustering_dataset.csv')
    clustered_df = pd.read_csv(DATA_DIR / 'clustered_financial_data.csv')

    k_scan = []
    for k in range(1, 11):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(scaled_df)
        row = {'k': k, 'inertia': round(float(km.inertia_), 2)}
        if k >= 2:
            row['silhouette'] = round(float(silhouette_score(scaled_df, labels)), 4)
            row['calinski_harabasz'] = round(float(calinski_harabasz_score(scaled_df, labels)), 2)
            row['davies_bouldin'] = round(float(davies_bouldin_score(scaled_df, labels)), 4)
        k_scan.append(row)

    # Plot 2: Elbow + Silhouette
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ks = [r['k'] for r in k_scan]
    inertias = [r['inertia'] for r in k_scan]
    axes[0].plot(ks, inertias, marker='o', color='#2563eb', linewidth=2)
    axes[0].axvline(3, color='#14b8a6', linestyle='--', label='Selected K=3')
    axes[0].set_title('Elbow Method: Inertia Across K=1..10')
    axes[0].set_xlabel('Number of Clusters (K)')
    axes[0].set_ylabel('Within-Cluster Sum of Squares (Inertia)')
    axes[0].set_xticks(ks)
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    sil_rows = [r for r in k_scan if 'silhouette' in r]
    axes[1].plot([r['k'] for r in sil_rows], [r['silhouette'] for r in sil_rows], marker='s', color='#14b8a6', linewidth=2)
    axes[1].set_title('Silhouette Score Across K=2..10')
    axes[1].set_xlabel('Number of Clusters (K)')
    axes[1].set_ylabel('Silhouette Score')
    axes[1].set_xticks([r['k'] for r in sil_rows])
    axes[1].grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(DATA_DIR / 'eval_clustering_selection.png', dpi=180)
    plt.close(fig)

    summary_cols = [
        'income', 'total_expenses', 'savings', 'loan_repayment',
        'expense_to_income_ratio', 'savings_rate', 'loan_repayment_ratio',
    ]
    cluster_means = clustered_df.groupby('cluster')[summary_cols].mean().round(4).to_dict(orient='index')
    cluster_counts = clustered_df['cluster'].value_counts().sort_index().to_dict()

    return {
        'n_records': int(len(scaled_df)),
        'n_features': int(scaled_df.shape[1]),
        'k_scan': k_scan,
        'cluster_counts': {int(k): int(v) for k, v in cluster_counts.items()},
        'cluster_means': {int(k): v for k, v in cluster_means.items()},
    }


def evaluate_dataset_summary():
    raw = pd.read_csv(DATA_DIR / 'monthly_financial_data.csv')
    cols = ['income', 'total_expenses', 'loan_repayment', 'savings', 'next_month_expenses']
    desc = {}
    for c in cols:
        desc[c] = {
            'mean': round(float(raw[c].mean()), 2),
            'std': round(float(raw[c].std()), 2),
            'min': round(float(raw[c].min()), 2),
            'median': round(float(raw[c].median()), 2),
            'max': round(float(raw[c].max()), 2),
        }
    return {
        'rows': int(len(raw)),
        'users': int(raw['user_id'].nunique()),
        'months_per_user': 24,
        'missing_total': int(raw.isnull().sum().sum()),
        'duplicates': int(raw.duplicated(subset=['user_id', 'month_index']).sum()),
        'summary_stats': desc,
    }


def benchmark_model_inference():
    t0 = time.perf_counter()
    reg = joblib.load(ML_DIR / 'linear_regression_model.pkl')
    km = joblib.load(ML_DIR / 'kmeans_model.pkl')
    sc = joblib.load(ML_DIR / 'clustering_scaler.pkl')
    load_ms = (time.perf_counter() - t0) * 1000.0

    sample_reg = pd.DataFrame([{
        'month_index': 24, 'income': 300000, 'total_expenses': 200000,
        'loan_repayment': 20000, 'savings': 80000,
    }])
    sample_clust = pd.DataFrame([{
        'expense_to_income_ratio': 0.67, 'savings_rate': 0.27, 'loan_repayment_ratio': 0.07,
        'food_ratio': 0.20, 'transport_ratio': 0.10, 'housing_ratio': 0.25,
        'education_ratio': 0.10, 'healthcare_ratio': 0.05, 'entertainment_ratio': 0.10,
        'utilities_ratio': 0.10, 'other_expenses_ratio': 0.10,
    }])[sc.feature_names_in_]

    latencies = []
    for _ in range(50):
        s = time.perf_counter()
        reg.predict(sample_reg)
        scaled = pd.DataFrame(sc.transform(sample_clust), columns=sample_clust.columns)
        km.predict(scaled)
        latencies.append((time.perf_counter() - s) * 1000.0)

    return {
        'model_load_ms': round(load_ms, 2),
        'inference_mean_ms': round(float(np.mean(latencies)), 2),
        'inference_p95_ms': round(float(np.percentile(latencies, 95)), 2),
    }


if __name__ == '__main__':
    report = {
        'dataset': evaluate_dataset_summary(),
        'regression': evaluate_regression(),
        'clustering': evaluate_clustering(),
        'inference_benchmark': benchmark_model_inference(),
    }
    out_path = DATA_DIR / 'evaluation_summary.json'
    out_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
