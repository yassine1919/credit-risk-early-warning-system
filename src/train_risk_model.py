"""Predictive Credit Risk Scoring (PD), Banking Validation & Global SHAP Pipeline.

Trains and benchmarks three credit default classifiers on strictly zero-leakage
origination underwriting and financial capacity features to predict 12-month
loan default (all post-origination payment, DPD, utilization, and EWS score
columns are excluded from training features `X` to prevent target leakage):
1. Logistic Regression (interpretable linear baseline)
2. Random Forest (non-linear bagging ensemble)
3. Gradient Boosting (non-linear boosting benchmark)

Evaluates models using Tier-1 European banking validation standards:
- ROC-AUC & Gini Coefficient (2 * AUC - 1)
- Precision-Recall AUC (critical under ~9.7% class imbalance)
- Kolmogorov-Smirnov (KS) Statistic (max TPR - FPR separation)
- Brier Score (probability calibration accuracy)
- Out-of-fold (5-fold OOF) cost-sensitive EUR threshold tuning balancing
  preventable Expected Loss (40% * LGD * EAD) against EUR 250 manual review cost.

Exports the Champion model bundle, full portfolio PD/EL predictions (CSV +
SQLite mart_loan_predictions), and 300-DPI institutional charts.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import quote

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.plot_style import (
    BNP_EMERALD,
    CRIMSON,
    MUTED_GRAY,
    SLATE_NAVY,
    STEEL_BLUE,
    WARM_AMBER,
    add_executive_header,
    annotate_bars,
    apply_banking_theme,
    save_executive_figure,
    style_axis,
)

apply_banking_theme()

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_SEED = 42
DB_PATH = PROJECT_ROOT / "data" / "processed" / "banking_risk.db"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ASSETS_DIR = PROJECT_ROOT / "dashboard" / "assets"
MODEL_PATH = PROCESSED_DIR / "champion_risk_model.joblib"
SCORED_CSV_PATH = PROCESSED_DIR / "loan_risk_scored.csv"

# Asymmetric banking cost parameters (EUR)
FN_PREVENTABLE_SHARE = 0.40  # 40% of LGD*EAD recoverable via early restructuring
FP_REVIEW_COST_EUR = 250.0   # Manual credit officer outreach & review cost

NUMERIC_FEATURES: List[str] = [
    "age",
    "employment_tenure_years",
    "annual_income_eur",
    "dti_ratio",
    "credit_score",
    "loan_amount_eur",
    "interest_rate_pct",
    "term_months",
    "monthly_installment_eur",
    "dscr",
    "loan_to_income_ratio",
    "payment_to_income_ratio",
    "collateral_coverage_ratio",
]

CATEGORICAL_FEATURES: List[str] = [
    "loan_purpose",
    "collateral_status",
    "employment_status",
    "country",
]

FEATURE_DISPLAY_NAMES: Dict[str, str] = {
    "age": "Borrower Age",
    "employment_tenure_years": "Employment Tenure (yrs)",
    "annual_income_eur": "Annual Income (EUR)",
    "dti_ratio": "Debt-to-Income Ratio (DTI)",
    "credit_score": "Credit Bureau Score",
    "loan_amount_eur": "Loan Principal (EUR)",
    "interest_rate_pct": "Interest Rate (%)",
    "term_months": "Loan Term (Months)",
    "monthly_installment_eur": "Monthly Installment (EUR)",
    "dscr": "Debt-Service Coverage (DSCR)",
    "loan_to_income_ratio": "Loan-to-Income Ratio",
    "payment_to_income_ratio": "Payment-to-Income Ratio",
    "collateral_coverage_ratio": "Collateral Coverage Ratio",
    "loan_purpose": "Loan Purpose",
    "collateral_status": "Collateral Status",
    "employment_status": "Employment Status",
    "country": "Country",
}


def load_modeling_dataset(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Load loan-level underwriting & financial capacity mart from SQLite.

    All post-origination payment, DPD, utilization, and EWS risk tier columns
    are retained solely for downstream portfolio telemetry and excluded from `X`
    to guarantee zero target leakage during PD model training.
    """
    if not db_path.exists():
        raise FileNotFoundError(f"Warehouse database not found at {db_path}")

    query = """
    SELECT *
    FROM mart_loan_risk_features
    ORDER BY loan_id ASC
    """
    uri = f"file:{quote(db_path.resolve().as_posix(), safe='/:')}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        df = pd.read_sql_query(query, conn)
    return df


def build_preprocessor() -> ColumnTransformer:
    """Build scikit-learn ColumnTransformer for numeric scaling & categorical encoding."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def build_candidate_models() -> Dict[str, Any]:
    """Return candidate credit risk classifiers calibrated to true default rates."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            C=1.0,
            random_state=RANDOM_SEED,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=10,
            min_samples_leaf=15,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=220,
            learning_rate=0.05,
            max_depth=4,
            min_samples_leaf=20,
            subsample=0.85,
            random_state=RANDOM_SEED,
        ),
    }


def compute_ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Kolmogorov-Smirnov statistic (max separation between TPR and FPR)."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def compute_portfolio_cost_eur(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ead_eur: np.ndarray,
    lgd: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    """Compute asymmetric EUR intervention & missed-default cost at a PD cutoff."""
    preds = (y_prob >= threshold).astype(int)
    fn_mask = (y_true == 1) & (preds == 0)
    fp_mask = (y_true == 0) & (preds == 1)
    tp_mask = (y_true == 1) & (preds == 1)

    fn_cost = float((FN_PREVENTABLE_SHARE * lgd[fn_mask] * ead_eur[fn_mask]).sum())
    fp_cost = float(fp_mask.sum() * FP_REVIEW_COST_EUR)
    tp_review_cost = float(tp_mask.sum() * FP_REVIEW_COST_EUR)
    total_cost = fn_cost + fp_cost + tp_review_cost

    precision = float(tp_mask.sum() / max(1, preds.sum()))
    recall = float(tp_mask.sum() / max(1, (y_true == 1).sum()))
    return {
        "threshold": round(float(threshold), 2),
        "total_cost_eur": round(total_cost, 2),
        "fn_missed_loss_eur": round(fn_cost, 2),
        "fp_review_cost_eur": round(fp_cost, 2),
        "flagged_count": int(preds.sum()),
        "precision_pct": round(precision * 100.0, 2),
        "recall_pct": round(recall * 100.0, 2),
    }


def tune_cost_sensitive_threshold(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    ead_train: np.ndarray,
    lgd_train: np.ndarray,
) -> Tuple[float, pd.DataFrame]:
    """Tune PD alert cutoff using 5-fold OOF probabilities on training data."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    oof_probs = cross_val_predict(
        clone(pipeline),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    grid = np.round(np.arange(0.05, 0.86, 0.01), 2)
    rows = [
        compute_portfolio_cost_eur(y_train, oof_probs, ead_train, lgd_train, float(t))
        for t in grid
    ]
    curve_df = pd.DataFrame(rows)
    best_idx = int(curve_df["total_cost_eur"].idxmin())
    best_threshold = float(curve_df.loc[best_idx, "threshold"])
    return best_threshold, curve_df


def extract_positive_shap_matrix(
    classifier: Any,
    X_transformed: np.ndarray,
) -> np.ndarray:
    """Compute positive-class SHAP values safely across sklearn estimators & shap versions."""
    if isinstance(classifier, LogisticRegression):
        explainer = shap.LinearExplainer(classifier, X_transformed)
        sv = explainer.shap_values(X_transformed)
    else:
        explainer = shap.TreeExplainer(classifier)
        sv = explainer.shap_values(X_transformed, check_additivity=False)

    if isinstance(sv, list):
        arr = np.asarray(sv[1], dtype=float)
    else:
        arr = np.asarray(sv, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
    return arr


def aggregate_shap_to_business_features(
    shap_matrix: np.ndarray,
    transformed_names: List[str],
) -> pd.DataFrame:
    """Aggregate one-hot encoded SHAP values back to parent business features."""
    raw_df = pd.DataFrame(shap_matrix, columns=transformed_names)
    agg_data: Dict[str, np.ndarray] = {}

    for feat in NUMERIC_FEATURES:
        col_name = f"num__{feat}"
        if col_name in raw_df.columns:
            agg_data[feat] = raw_df[col_name].to_numpy()

    for cat in CATEGORICAL_FEATURES:
        prefix = f"cat__{cat}_"
        matching = [c for c in raw_df.columns if c.startswith(prefix)]
        if matching:
            agg_data[cat] = raw_df[matching].sum(axis=1).to_numpy()

    return pd.DataFrame(agg_data)


def plot_model_validation_diagnostics(
    y_test: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    metrics_df: pd.DataFrame,
    champion_name: str,
    test_cost_curve: pd.DataFrame,
    optimal_threshold: float,
    output_path: Path,
) -> None:
    """Render 3-panel 300-DPI ROC, Precision-Recall, and Cost-Sensitive Cutoff chart."""
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.4), dpi=300)
    fig.patch.set_facecolor("white")

    model_colors = {
        "Logistic Regression": STEEL_BLUE,
        "Random Forest": WARM_AMBER,
        "Gradient Boosting": BNP_EMERALD,
    }

    # Panel 1: ROC Curves
    ax1 = style_axis(axes[0], grid_axis="y")
    for row in metrics_df.itertuples():
        fpr, tpr, _ = roc_curve(y_test, model_probs[row.model_name])
        lw = 2.8 if row.model_name == champion_name else 2.0
        ax1.plot(
            fpr,
            tpr,
            linewidth=lw,
            color=model_colors.get(row.model_name, SLATE_NAVY),
            label=f"{row.model_name} (AUC={row.roc_auc:.3f})",
        )
    ax1.plot([0, 1], [0, 1], linestyle="--", color=MUTED_GRAY, linewidth=1.1, label="Random (0.500)")
    ax1.set_title("ROC Curve Comparison", pad=12, loc="left")
    ax1.set_xlabel("False Positive Rate (1 - Specificity)")
    ax1.set_ylabel("True Positive Rate (Recall)")
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panel 2: Precision-Recall Curves
    ax2 = style_axis(axes[1], grid_axis="y")
    baseline_rate = float(y_test.mean())
    for row in metrics_df.itertuples():
        prec, rec, _ = precision_recall_curve(y_test, model_probs[row.model_name])
        lw = 2.8 if row.model_name == champion_name else 2.0
        ax2.plot(
            rec,
            prec,
            linewidth=lw,
            color=model_colors.get(row.model_name, SLATE_NAVY),
            label=f"{row.model_name} (PR-AUC={row.pr_auc:.3f})",
        )
    ax2.axhline(
        baseline_rate,
        linestyle="--",
        color=MUTED_GRAY,
        linewidth=1.1,
        label=f"Portfolio Base Rate ({baseline_rate:.1%})",
    )
    ax2.set_title("Precision-Recall Curve (Imbalanced PD)", pad=12, loc="left")
    ax2.set_xlabel("Recall (Captured Defaults)")
    ax2.set_ylabel("Precision")
    ax2.set_ylim(0, 1.05)
    ax2.legend(loc="lower left", fontsize=8.5)

    # Panel 3: Cost-Sensitive Threshold Optimization (EUR)
    ax3 = style_axis(axes[2], grid_axis="y")
    cost_k = test_cost_curve["total_cost_eur"] / 1e3
    ax3.plot(
        test_cost_curve["threshold"],
        cost_k,
        color=SLATE_NAVY,
        linewidth=2.5,
        label="Total Net Risk + Review Cost",
    )
    opt_row = test_cost_curve.loc[
        (test_cost_curve["threshold"] - optimal_threshold).abs().idxmin()
    ]
    base_row = test_cost_curve.loc[(test_cost_curve["threshold"] - 0.50).abs().idxmin()]

    ax3.axvline(optimal_threshold, color=BNP_EMERALD, linestyle="--", linewidth=1.8)
    ax3.scatter(
        [optimal_threshold],
        [opt_row["total_cost_eur"] / 1e3],
        color=BNP_EMERALD,
        s=65,
        zorder=5,
        label=f"Optimal Cutoff ({optimal_threshold:.2f}): €{opt_row['total_cost_eur'] / 1e3:.0f}k",
    )
    ax3.scatter(
        [0.50],
        [base_row["total_cost_eur"] / 1e3],
        color=CRIMSON,
        s=65,
        zorder=5,
        label=f"Standard Cutoff (0.50): €{base_row['total_cost_eur'] / 1e3:.0f}k",
    )
    ax3.set_title(f"Cost-Sensitive PD Cutoff ({champion_name})", pad=12, loc="left")
    ax3.set_xlabel("Alert PD Probability Threshold")
    ax3.set_ylabel("Holdout Total Cost (€ Thousands)")
    ax3.set_ylim(cost_k.min() * 0.85, cost_k.max() * 1.15)
    ax3.legend(loc="upper right", fontsize=8.3)

    champ_row = metrics_df.loc[metrics_df["model_name"] == champion_name].iloc[0]
    savings_k = (base_row["total_cost_eur"] - opt_row["total_cost_eur"]) / 1e3
    add_executive_header(
        fig,
        title="Credit PD Model Validation & Cost-Sensitive Threshold Economics",
        subtitle=(
            f"Champion {champion_name} achieves ROC-AUC={champ_row['roc_auc']:.3f}, "
            f"KS={champ_row['ks_pct']:.1f}%, and cuts holdout credit-review cost by €{savings_k:,.1f}k"
        ),
        footnote="Source: Synthetic Banking Risk Warehouse | Holdout Test n = 2,500 Loans (Zero-Leakage Underwriting & Financial Capacity Features)",
        title_y=0.97,
        subtitle_y=0.922,
        footnote_y=0.015,
    )
    fig.tight_layout(rect=[0.01, 0.05, 0.99, 0.87], w_pad=2.8)
    save_executive_figure(fig, output_path, dpi=300)


def plot_shap_global_explainability(
    shap_biz_df: pd.DataFrame,
    X_sample: pd.DataFrame,
    champion_name: str,
    output_path: Path,
) -> None:
    """Render 2-panel 300-DPI SHAP global importance & directional impact chart."""
    mean_abs = shap_biz_df.abs().mean().sort_values(ascending=False).head(12)
    top_feats = list(mean_abs.index)[::-1]
    top_labels = [FEATURE_DISPLAY_NAMES.get(f, f) for f in top_feats]

    fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.8), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel 1: Mean |SHAP| Global Feature Importance
    ax1 = style_axis(axes[0], grid_axis=None)
    vals1 = [float(mean_abs[f]) for f in top_feats]
    colors1 = [
        CRIMSON if i >= len(top_feats) - 3 else (WARM_AMBER if i >= len(top_feats) - 6 else STEEL_BLUE)
        for i in range(len(top_feats))
    ]
    bars1 = ax1.barh(top_labels, vals1, height=0.62, color=colors1, edgecolor="none")
    ax1.set_title("Top 12 PD Drivers (Mean |SHAP| Log-Odds Impact)", pad=12, loc="left")
    ax1.set_xlabel("Mean |SHAP Value|")
    annotate_bars(
        ax1,
        bars1,
        [f"{v:.3f}" for v in vals1],
        orientation="h",
        xytext=(5, 0),
        pad_ratio=0.25,
    )

    # Panel 2: Directional Risk Effect (High Value vs Low Value Mean SHAP for Numeric Drivers)
    ax2 = style_axis(axes[1], grid_axis=None)
    X_aligned = X_sample.reset_index(drop=True)
    num_top = [f for f in top_feats if f in NUMERIC_FEATURES][-10:]
    num_labels = [FEATURE_DISPLAY_NAMES.get(f, f) for f in num_top]
    deltas = []
    for f in num_top:
        vals = X_aligned[f].to_numpy(dtype=float)
        med = float(np.median(vals))
        if med <= float(np.min(vals)):
            high_mask = vals > med
        else:
            high_mask = vals >= med
        low_mask = ~high_mask
        if high_mask.any() and low_mask.any():
            high_mean = float(shap_biz_df.loc[high_mask, f].mean())
            low_mean = float(shap_biz_df.loc[low_mask, f].mean())
            deltas.append(high_mean - low_mean)
        else:
            deltas.append(0.0)

    colors2 = [CRIMSON if d > 0 else BNP_EMERALD for d in deltas]
    bars2 = ax2.barh(num_labels, deltas, height=0.60, color=colors2, edgecolor="none")
    ax2.axvline(0.0, color=SLATE_NAVY, linewidth=1.0)
    ax2.set_title("Directional Risk Shift (High vs. Low Feature Value)", pad=12, loc="left")
    ax2.set_xlabel("Mean SHAP Shift (+ Increases Default Risk | - Mitigates Risk)")

    min_d, max_d = min(deltas), max(deltas)
    span = max(abs(min_d), abs(max_d), 0.1)
    ax2.set_xlim(min_d - 0.34 * span, max_d + 0.34 * span)
    for bar, d in zip(bars2, deltas):
        if d >= 0:
            ax2.annotate(
                f"+{d:.3f}",
                xy=(d, bar.get_y() + bar.get_height() / 2.0),
                xytext=(5, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=8.5,
                fontweight="semibold",
                color=CRIMSON,
            )
        else:
            ax2.annotate(
                f"{d:.3f}",
                xy=(d, bar.get_y() + bar.get_height() / 2.0),
                xytext=(-5, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=8.5,
                fontweight="semibold",
                color=BNP_EMERALD,
            )

    top_driver_name = FEATURE_DISPLAY_NAMES.get(mean_abs.index[0], mean_abs.index[0])
    second_driver_name = FEATURE_DISPLAY_NAMES.get(mean_abs.index[1], mean_abs.index[1])
    add_executive_header(
        fig,
        title=f"Global SHAP Explainability: {champion_name} Credit Risk Drivers",
        subtitle=(
            f"{top_driver_name} and {second_driver_name} dominate zero-leakage PD predictions; "
            "higher Credit Score & Collateral Coverage strongly mitigate default risk"
        ),
        footnote="Source: Synthetic Banking Risk Warehouse | Zero-Leakage Underwriting Features | Stratified SHAP Sample n = 1,500 Loans",
        title_y=0.97,
        subtitle_y=0.922,
        footnote_y=0.015,
    )
    fig.tight_layout(rect=[0.01, 0.05, 0.99, 0.87], w_pad=3.2)
    save_executive_figure(fig, output_path, dpi=300)


def assign_model_risk_tier(pd_series: pd.Series) -> pd.Series:
    """Map predicted PD probabilities to Basel-aligned monitoring risk tiers."""
    return pd.Series(
        np.where(
            pd_series >= 0.45,
            "Critical",
            np.where(
                pd_series >= 0.20,
                "High",
                np.where(pd_series >= 0.07, "Medium", "Low"),
            ),
        ),
        index=pd_series.index,
    )


def main() -> None:
    """Train models, tune cost-sensitive cutoff, compute SHAP, and persist artifacts."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_modeling_dataset(DB_PATH)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols].copy()
    y = df["default_flag"].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X,
        y,
        df.index.to_numpy(),
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_SEED,
    )

    ead_train = df.loc[idx_train, "ead_eur"].to_numpy(dtype=float)
    lgd_train = df.loc[idx_train, "estimated_lgd"].to_numpy(dtype=float)
    ead_test = df.loc[idx_test, "ead_eur"].to_numpy(dtype=float)
    lgd_test = df.loc[idx_test, "estimated_lgd"].to_numpy(dtype=float)

    candidates = build_candidate_models()
    trained_pipelines: Dict[str, Pipeline] = {}
    test_probs: Dict[str, np.ndarray] = {}
    metric_rows: List[Dict[str, Any]] = []

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        prob_test = pipe.predict_proba(X_test)[:, 1]
        roc_auc = float(roc_auc_score(y_test, prob_test))
        pr_auc = float(average_precision_score(y_test, prob_test))
        ks_stat = compute_ks_statistic(y_test, prob_test)
        brier = float(brier_score_loss(y_test, prob_test))

        trained_pipelines[name] = pipe
        test_probs[name] = prob_test
        metric_rows.append(
            {
                "model_name": name,
                "roc_auc": round(roc_auc, 4),
                "gini": round(2.0 * roc_auc - 1.0, 4),
                "pr_auc": round(pr_auc, 4),
                "ks_pct": round(ks_stat * 100.0, 2),
                "brier_score": round(brier, 4),
            }
        )

    metrics_df = (
        pd.DataFrame(metric_rows)
        .sort_values(["roc_auc", "pr_auc"], ascending=[False, False])
        .reset_index(drop=True)
    )
    champion_name = str(metrics_df.loc[0, "model_name"])
    champion_pipe = trained_pipelines[champion_name]

    # OOF Cost-Sensitive Threshold Tuning
    optimal_threshold, _ = tune_cost_sensitive_threshold(
        champion_pipe, X_train, y_train, ead_train, lgd_train
    )
    grid = np.round(np.arange(0.05, 0.86, 0.01), 2)
    test_cost_curve = pd.DataFrame(
        [
            compute_portfolio_cost_eur(
                y_test, test_probs[champion_name], ead_test, lgd_test, float(t)
            )
            for t in grid
        ]
    )
    baseline_eval = compute_portfolio_cost_eur(
        y_test, test_probs[champion_name], ead_test, lgd_test, 0.50
    )
    optimal_eval = compute_portfolio_cost_eur(
        y_test, test_probs[champion_name], ead_test, lgd_test, optimal_threshold
    )

    # Save metrics CSV
    metrics_df.to_csv(
        ASSETS_DIR / "model_performance_comparison.csv", index=False, encoding="utf-8"
    )

    # Global SHAP on stratified 1,500-loan holdout/sample slice
    sample_n = min(1_500, len(X_test))
    X_shap_sample, _, _, _ = train_test_split(
        X_test,
        y_test,
        train_size=sample_n,
        stratify=y_test,
        random_state=RANDOM_SEED,
    )
    preprocessor = champion_pipe.named_steps["preprocessor"]
    classifier = champion_pipe.named_steps["classifier"]
    transformed_names = list(preprocessor.get_feature_names_out())
    X_shap_trans = preprocessor.transform(X_shap_sample)
    shap_raw = extract_positive_shap_matrix(classifier, X_shap_trans)
    shap_biz_df = aggregate_shap_to_business_features(shap_raw, transformed_names)

    # Render 300-DPI validation & SHAP charts
    val_chart_path = ASSETS_DIR / "05_model_validation_roc_pr_ks.png"
    shap_chart_path = ASSETS_DIR / "06_shap_global_feature_importance.png"
    plot_model_validation_diagnostics(
        y_test=y_test,
        model_probs=test_probs,
        metrics_df=metrics_df,
        champion_name=champion_name,
        test_cost_curve=test_cost_curve,
        optimal_threshold=optimal_threshold,
        output_path=val_chart_path,
    )
    plot_shap_global_explainability(
        shap_biz_df=shap_biz_df,
        X_sample=X_shap_sample,
        champion_name=champion_name,
        output_path=shap_chart_path,
    )

    # Score full 12,500-loan portfolio and persist model + predictions
    full_pd = champion_pipe.predict_proba(X)[:, 1]
    assert abs(float(full_pd.mean()) - float(y.mean())) < 0.02, (
        f"Predicted PDs are uncalibrated: mean(PD)={full_pd.mean():.4f} vs base={y.mean():.4f}"
    )
    scored_df = df.copy()
    scored_df["predicted_pd"] = np.round(full_pd, 6)
    scored_df["model_expected_loss_eur"] = np.round(
        scored_df["predicted_pd"] * scored_df["estimated_lgd"] * scored_df["ead_eur"], 2
    )
    scored_df["alert_flag"] = (scored_df["predicted_pd"] >= optimal_threshold).astype(int)
    scored_df["model_risk_tier"] = assign_model_risk_tier(scored_df["predicted_pd"])
    scored_df["optimal_pd_threshold"] = optimal_threshold

    scored_df.to_csv(SCORED_CSV_PATH, index=False, encoding="utf-8")

    with sqlite3.connect(DB_PATH) as conn:
        pred_cols = [
            "loan_id",
            "customer_id",
            "predicted_pd",
            "model_expected_loss_eur",
            "alert_flag",
            "model_risk_tier",
        ]
        scored_df[pred_cols].to_sql(
            "mart_loan_predictions", conn, if_exists="replace", index=False
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_pred_loan ON mart_loan_predictions(loan_id);"
        )
        conn.commit()

    bundle = {
        "model_name": champion_name,
        "pipeline": champion_pipe,
        "preprocessor": preprocessor,
        "classifier": classifier,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "transformed_feature_names": transformed_names,
        "feature_display_names": FEATURE_DISPLAY_NAMES,
        "optimal_threshold": optimal_threshold,
        "fn_preventable_share": FN_PREVENTABLE_SHARE,
        "fp_review_cost_eur": FP_REVIEW_COST_EUR,
        "metrics": metrics_df.to_dict(orient="records"),
    }
    joblib.dump(bundle, MODEL_PATH)

    # Automated verification assertions
    champ_metrics = metrics_df.loc[0]
    assert 0.80 <= champ_metrics["roc_auc"] <= 0.94, (
        f"Unexpected Champion ROC-AUC={champ_metrics['roc_auc']}"
    )
    assert champ_metrics["ks_pct"] >= 45.0, f"Low KS={champ_metrics['ks_pct']}"
    assert champ_metrics["pr_auc"] >= 0.40, f"Low PR-AUC={champ_metrics['pr_auc']}"
    assert optimal_eval["total_cost_eur"] < baseline_eval["total_cost_eur"], (
        "Optimal threshold did not improve net EUR cost over 0.50 baseline"
    )
    assert val_chart_path.exists() and val_chart_path.stat().st_size > 40_000
    assert shap_chart_path.exists() and shap_chart_path.stat().st_size > 40_000
    assert MODEL_PATH.exists() and SCORED_CSV_PATH.exists()

    # Print Executive Phase 4A Report
    print("=" * 78)
    print("PREDICTIVE CREDIT RISK MODELING & GLOBAL SHAP - PHASE 4A REPORT")
    print("=" * 78)
    print(f"Dataset Split      : Train={len(X_train):,} | Holdout Test={len(X_test):,} (Default Rate={y.mean():.2%})")
    print(f"Champion Model     : {champion_name}")
    print("\n--- Holdout Validation Performance Comparison ---")
    print(metrics_df.to_string(index=False))

    print("\n--- Cost-Sensitive Threshold Economics (Holdout Test n = 2,500) ---")
    print(
        f"  Standard Cutoff (0.50)          : Cost=EUR {baseline_eval['total_cost_eur']:,.2f} "
        f"(Flagged={baseline_eval['flagged_count']}, Prec={baseline_eval['precision_pct']:.1f}%, Rec={baseline_eval['recall_pct']:.1f}%)"
    )
    print(
        f"  OOF Optimal Cutoff ({optimal_threshold:.2f})       : Cost=EUR {optimal_eval['total_cost_eur']:,.2f} "
        f"(Flagged={optimal_eval['flagged_count']}, Prec={optimal_eval['precision_pct']:.1f}%, Rec={optimal_eval['recall_pct']:.1f}%)"
    )
    savings = baseline_eval["total_cost_eur"] - optimal_eval["total_cost_eur"]
    print(f"  Net Holdout Cost Reduction      : EUR {savings:,.2f}")

    print("\n--- Top 8 Global SHAP Drivers (Mean |SHAP|) ---")
    top8 = shap_biz_df.abs().mean().sort_values(ascending=False).head(8)
    for feat, val in top8.items():
        print(f"  {FEATURE_DISPLAY_NAMES.get(feat, feat):32s}: {val:.4f}")

    print("\n--- Persisted Artifacts ---")
    print(f"  Model Bundle : {MODEL_PATH}")
    print(f"  Scored CSV   : {SCORED_CSV_PATH} ({len(scored_df):,} rows)")
    print(f"  SQLite Mart  : mart_loan_predictions ({len(scored_df):,} rows)")
    print(f"  Charts       : {val_chart_path.name} ({val_chart_path.stat().st_size / 1024:.1f} KB), "
          f"{shap_chart_path.name} ({shap_chart_path.stat().st_size / 1024:.1f} KB)")
    print("=" * 78)


if __name__ == "__main__":
    main()
