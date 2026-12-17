"""Exploratory Data Analysis (EDA) & Basel III Financial Risk Quantification.

Reads the cleaned SQLite banking warehouse (`mart_loan_risk_features` and
`mart_payment_monthly_features`) and produces:
1. Default rate segmentations by Income Bracket, Loan Purpose, and DTI Tier.
2. Parametric (Welch's t-test + Cohen's d) and non-parametric/categorical
   (Pearson Chi-Square + Cramér's V) significance tests on key default drivers.
3. Basel III Expected Loss quantification:
     EL = PD * LGD * EAD  (in EUR and basis points)
   reporting both count-weighted PD and exposure-weighted PD alongside pooled
   Expected Loss and realized default loss.
4. Executive summary CSV tables and 300-DPI institutional charts in
   `dashboard/assets/`.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Dict, List, Tuple
from urllib.parse import quote

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.plot_style import (
    BNP_EMERALD,
    CRIMSON,
    MUTED_GRAY,
    RISK_TIER_COLORS,
    SLATE_NAVY,
    STEEL_BLUE,
    WARM_AMBER,
    add_executive_header,
    annotate_bars,
    apply_banking_theme,
    get_banking_diverging_cmap,
    save_executive_figure,
    style_axis,
)

apply_banking_theme()

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

DB_PATH = PROJECT_ROOT / "data" / "processed" / "banking_risk.db"
ASSETS_DIR = PROJECT_ROOT / "dashboard" / "assets"


def load_warehouse_data(db_path: Path = DB_PATH) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load loan-level risk mart and 12-month behavioral trajectory from SQLite."""
    if not db_path.exists():
        raise FileNotFoundError(f"Warehouse database not found at {db_path}")

    uri = f"file:{quote(db_path.resolve().as_posix(), safe='/:')}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        loans_df = pd.read_sql_query("SELECT * FROM mart_loan_risk_features", conn)
        monthly_traj_df = pd.read_sql_query(
            """
            SELECT
                m.billing_month,
                l.default_flag,
                CASE WHEN l.default_flag = 1 THEN 'Defaulted' ELSE 'Performing' END AS cohort,
                COUNT(*) AS loan_count,
                AVG(m.days_past_due) AS mean_dpd,
                AVG(m.rolling_3m_avg_dpd) AS mean_rolling_3m_dpd,
                AVG(m.credit_utilization_rate) AS mean_utilization,
                AVG(m.utilization_mom_delta) AS mean_utilization_velocity,
                AVG(m.payment_coverage_ratio) AS mean_payment_coverage
            FROM mart_payment_monthly_features m
            INNER JOIN fact_loans l
                ON m.loan_id = l.loan_id
            GROUP BY m.billing_month, l.default_flag
            ORDER BY m.billing_month ASC, l.default_flag ASC
            """,
            conn,
        )
    return loans_df, monthly_traj_df


def add_analytical_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Add ordered Income/DTI tiers and Basel homogeneous risk-pool EL metrics."""
    out = df.copy()

    income_bins = [0.0, 25_000.0, 40_000.0, 60_000.0, 90_000.0, np.inf]
    income_labels = ["< €25k", "€25k–€40k", "€40k–€60k", "€60k–€90k", "€90k+"]
    out["income_bracket"] = pd.cut(
        out["annual_income_eur"],
        bins=income_bins,
        labels=income_labels,
        right=False,
        ordered=True,
    )

    dti_bins = [0.0, 0.25, 0.35, 0.45, 0.55, np.inf]
    dti_labels = [
        "Low (<25%)",
        "Moderate (25–35%)",
        "Elevated (35–45%)",
        "High (45–55%)",
        "Critical (>55%)",
    ]
    out["dti_tier"] = pd.cut(
        out["dti_ratio"],
        bins=dti_bins,
        labels=dti_labels,
        right=False,
        ordered=True,
    )

    # Homogeneous Basel risk-pool PD by (risk_tier, loan_purpose), falling back to risk_tier PD
    tier_pd = out.groupby("risk_tier", observed=True)["default_flag"].mean()
    pool_stats = (
        out.groupby(["risk_tier", "loan_purpose"], observed=True)["default_flag"]
        .agg(["count", "mean"])
        .reset_index()
    )
    pool_stats["pool_pd"] = np.where(
        pool_stats["count"] >= 20,
        pool_stats["mean"],
        pool_stats["risk_tier"].map(tier_pd),
    )

    out = out.merge(
        pool_stats[["risk_tier", "loan_purpose", "pool_pd"]],
        on=["risk_tier", "loan_purpose"],
        how="left",
    )

    # Basel III Expected Loss: EL = PD * LGD * EAD
    out["expected_loss_eur"] = out["pool_pd"] * out["estimated_lgd"] * out["ead_eur"]
    out["realized_loss_eur"] = out["default_flag"] * out["estimated_lgd"] * out["ead_eur"]
    return out


def compute_segment_table(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Compute segment-level credit risk and Basel Expected Loss summary."""
    total_loans = len(df)
    total_el = df["expected_loss_eur"].sum()

    def _agg(grp: pd.DataFrame) -> pd.Series:
        ead = grp["ead_eur"].sum()
        el = grp["expected_loss_eur"].sum()
        exp_weighted_pd = (
            (grp["pool_pd"] * grp["ead_eur"]).sum() / ead if ead > 0 else 0.0
        )
        avg_lgd = (
            (grp["estimated_lgd"] * grp["ead_eur"]).sum() / ead if ead > 0 else 0.0
        )
        return pd.Series(
            {
                "loan_count": int(len(grp)),
                "portfolio_share_pct": round(100.0 * len(grp) / total_loans, 2),
                "total_ead_eur": round(ead, 2),
                "observed_pd_pct": round(100.0 * grp["default_flag"].mean(), 2),
                "exposure_weighted_pd_pct": round(100.0 * exp_weighted_pd, 2),
                "avg_lgd_pct": round(100.0 * avg_lgd, 2),
                "avg_dscr": round(grp["dscr"].mean(), 3),
                "expected_loss_eur": round(el, 2),
                "el_share_pct": round(100.0 * el / total_el, 2) if total_el > 0 else 0.0,
                "el_rate_bps": round(10000.0 * el / ead, 1) if ead > 0 else 0.0,
            }
        )

    summary = (
        df.groupby(group_col, observed=True)
        .apply(_agg, include_groups=False)
        .reset_index()
    )
    summary["loan_count"] = summary["loan_count"].astype(int)
    if group_col == "loan_purpose":
        summary = summary.sort_values("observed_pd_pct", ascending=False).reset_index(
            drop=True
        )
    return summary


def run_statistical_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Run Welch's t-tests (continuous) and Chi-Square tests (categorical) on default drivers."""
    records: List[Dict[str, object]] = []

    continuous_drivers = [
        ("dti_ratio", "Debt-to-Income Ratio (DTI)"),
        ("credit_score", "Credit Score"),
        ("dscr", "Debt-Service Coverage Ratio (DSCR)"),
        ("annual_income_eur", "Annual Income (EUR)"),
        ("interest_rate_pct", "Interest Rate (%)"),
        ("rolling_3m_avg_dpd", "Rolling 3M Avg DPD (days)"),
        ("latest_utilization_rate", "Latest Credit Utilization Rate"),
        ("utilization_trend_6m", "6M Credit Utilization Trend"),
    ]

    def_group = df[df["default_flag"] == 1]
    perf_group = df[df["default_flag"] == 0]

    for col, label in continuous_drivers:
        x_def = def_group[col].dropna().to_numpy(dtype=float)
        x_perf = perf_group[col].dropna().to_numpy(dtype=float)
        t_stat, p_val = stats.ttest_ind(x_def, x_perf, equal_var=False)

        # Pooled SD for Cohen's d
        n1, n2 = len(x_def), len(x_perf)
        var1, var2 = np.var(x_def, ddof=1), np.var(x_perf, ddof=1)
        pooled_sd = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        cohens_d = (np.mean(x_def) - np.mean(x_perf)) / pooled_sd if pooled_sd > 0 else 0.0

        records.append(
            {
                "feature": col,
                "driver_label": label,
                "test_type": "Welch t-test",
                "default_mean_or_top_rate": round(float(np.mean(x_def)), 4),
                "performing_mean_or_base_rate": round(float(np.mean(x_perf)), 4),
                "statistic": round(float(t_stat), 3),
                "p_value": float(p_val),
                "effect_size_metric": "Cohen d",
                "effect_size": round(float(abs(cohens_d)), 4),
                "significant_001": bool(p_val < 0.001),
            }
        )

    categorical_drivers = [
        ("loan_purpose", "Loan Purpose"),
        ("collateral_status", "Collateral Status"),
        ("employment_status", "Employment Status"),
        ("risk_tier", "EWS Risk Tier"),
        ("dti_tier", "DTI Tier"),
        ("income_bracket", "Income Bracket"),
    ]

    for col, label in categorical_drivers:
        ct = pd.crosstab(df[col], df["default_flag"])
        chi2, p_val, dof, _ = stats.chi2_contingency(ct)
        n = ct.to_numpy().sum()
        min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
        cramers_v = np.sqrt(chi2 / (n * min_dim)) if n > 0 and min_dim > 0 else 0.0

        seg_rates = ct[1] / ct.sum(axis=1)
        records.append(
            {
                "feature": col,
                "driver_label": label,
                "test_type": f"Chi-Square (df={dof})",
                "default_mean_or_top_rate": round(float(seg_rates.max()), 4),
                "performing_mean_or_base_rate": round(float(seg_rates.min()), 4),
                "statistic": round(float(chi2), 3),
                "p_value": float(p_val),
                "effect_size_metric": "Cramer V",
                "effect_size": round(float(cramers_v), 4),
                "significant_001": bool(p_val < 0.001),
            }
        )

    tests_df = pd.DataFrame(records)
    return tests_df


def compute_basel_portfolio_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Quantify portfolio-level Basel III PD, EAD, LGD, and Expected Loss in EUR."""
    total_loans = int(len(df))
    defaulted_loans = int(df["default_flag"].sum())
    total_ead = float(df["ead_eur"].sum())
    defaulted_ead = float(df.loc[df["default_flag"] == 1, "ead_eur"].sum())

    count_weighted_pd_pct = 100.0 * df["default_flag"].mean()
    exposure_weighted_pd_pct = (
        100.0 * (df["pool_pd"] * df["ead_eur"]).sum() / total_ead
    )
    exposure_weighted_lgd_pct = (
        100.0 * (df["estimated_lgd"] * df["ead_eur"]).sum() / total_ead
    )
    total_el = float(df["expected_loss_eur"].sum())
    el_rate_bps = 10000.0 * total_el / total_ead
    realized_loss = float(df["realized_loss_eur"].sum())

    hc_mask = df["risk_tier"].isin(["High", "Critical"])
    high_critical_ead = float(df.loc[hc_mask, "ead_eur"].sum())
    high_critical_el = float(df.loc[hc_mask, "expected_loss_eur"].sum())
    high_critical_el_share_pct = 100.0 * high_critical_el / total_el

    metrics = {
        "total_loans": total_loans,
        "defaulted_loans": defaulted_loans,
        "total_ead_eur": round(total_ead, 2),
        "defaulted_ead_eur": round(defaulted_ead, 2),
        "count_weighted_pd_pct": round(count_weighted_pd_pct, 2),
        "exposure_weighted_pd_pct": round(exposure_weighted_pd_pct, 2),
        "exposure_weighted_lgd_pct": round(exposure_weighted_lgd_pct, 2),
        "total_expected_loss_eur": round(total_el, 2),
        "expected_loss_rate_bps": round(el_rate_bps, 1),
        "realized_credit_loss_eur": round(realized_loss, 2),
        "high_critical_ead_eur": round(high_critical_ead, 2),
        "high_critical_el_share_pct": round(high_critical_el_share_pct, 2),
    }
    return pd.DataFrame([metrics])


def plot_default_rate_segmentation(
    income_tbl: pd.DataFrame,
    purpose_tbl: pd.DataFrame,
    dti_tbl: pd.DataFrame,
    output_path: Path,
) -> None:
    """Render 3-panel default rate segmentation across Income, Purpose, and DTI."""
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.8), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel 1: Income Bracket (vertical bars)
    ax1 = style_axis(axes[0], grid_axis="y")
    colors_inc = [CRIMSON, WARM_AMBER, STEEL_BLUE, SLATE_NAVY, BNP_EMERALD]
    bars1 = ax1.bar(
        income_tbl["income_bracket"].astype(str),
        income_tbl["observed_pd_pct"],
        width=0.58,
        color=colors_inc[: len(income_tbl)],
        edgecolor="none",
    )
    ax1.set_title("Default Rate by Income Bracket", pad=12, loc="left")
    ax1.set_ylabel("Observed Default Rate (%)")
    ax1.set_xticks(range(len(income_tbl)))
    ax1.set_xticklabels(income_tbl["income_bracket"].astype(str), fontsize=8.5)
    labels1 = [
        f"{row.observed_pd_pct:.1f}%\n(n={row.loan_count:,})"
        for row in income_tbl.itertuples()
    ]
    annotate_bars(ax1, bars1, labels1, orientation="v", xytext=(0, 5), pad_ratio=0.24)

    # Panel 2: Loan Purpose (horizontal bars — no vertical clutter)
    ax2 = style_axis(axes[1], grid_axis=None)
    purpose_sorted = purpose_tbl.sort_values("observed_pd_pct", ascending=True)
    bar_colors = [
        CRIMSON if x >= 12.0 else (WARM_AMBER if x >= 7.5 else BNP_EMERALD)
        for x in purpose_sorted["observed_pd_pct"]
    ]
    bars2 = ax2.barh(
        purpose_sorted["loan_purpose"],
        purpose_sorted["observed_pd_pct"],
        height=0.60,
        color=bar_colors,
        edgecolor="none",
    )
    ax2.set_title("Default Rate by Loan Purpose", pad=12, loc="left")
    ax2.set_xlabel("Observed Default Rate (%)")
    labels2 = [
        f"{row.observed_pd_pct:.1f}% (€{row.total_ead_eur / 1e6:.1f}M)"
        for row in purpose_sorted.itertuples()
    ]
    annotate_bars(ax2, bars2, labels2, orientation="h", xytext=(5, 0), pad_ratio=0.42)

    # Panel 3: DTI Tier (vertical bars with clean multi-line labels)
    ax3 = style_axis(axes[2], grid_axis="y")
    colors_dti = [BNP_EMERALD, STEEL_BLUE, WARM_AMBER, WARM_AMBER, CRIMSON]
    bars3 = ax3.bar(
        range(len(dti_tbl)),
        dti_tbl["observed_pd_pct"],
        width=0.58,
        color=colors_dti[: len(dti_tbl)],
        edgecolor="none",
    )
    ax3.set_title("Default Rate by DTI Tier", pad=12, loc="left")
    ax3.set_ylabel("Observed Default Rate (%)")
    dti_tick_labels = [
        lbl.replace(" (", "\n(") for lbl in dti_tbl["dti_tier"].astype(str)
    ]
    ax3.set_xticks(range(len(dti_tbl)))
    ax3.set_xticklabels(dti_tick_labels, fontsize=8.5)
    labels3 = [
        f"{row.observed_pd_pct:.1f}%\n(n={row.loan_count:,})"
        for row in dti_tbl.itertuples()
    ]
    annotate_bars(ax3, bars3, labels3, orientation="v", xytext=(0, 5), pad_ratio=0.22)

    top_dti_pd = float(dti_tbl["observed_pd_pct"].iloc[-1])
    low_dti_pd = float(dti_tbl["observed_pd_pct"].iloc[0])
    top_purpose = purpose_tbl.iloc[0]
    add_executive_header(
        fig,
        title="Credit Portfolio Default Rate Segmentation Across Underwriting Drivers",
        subtitle=(
            f"Critical DTI (>55%) defaults at {top_dti_pd:.1f}% vs. {low_dti_pd:.1f}% for Low DTI (<25%); "
            f"{top_purpose['loan_purpose']} leads product risk at {top_purpose['observed_pd_pct']:.1f}% PD"
        ),
        title_y=0.97,
        subtitle_y=0.925,
        footnote_y=0.015,
    )
    fig.tight_layout(rect=[0.01, 0.05, 0.99, 0.87], w_pad=2.8)
    save_executive_figure(fig, output_path, dpi=300)


def plot_expected_loss_quantification(
    df: pd.DataFrame,
    purpose_tbl: pd.DataFrame,
    output_path: Path,
) -> None:
    """Render 2-panel Basel Expected Loss chart by Purpose and EWS Risk Tier."""
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.4), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel 1: Expected Loss (EUR M) & EL Rate (bps) by Loan Purpose
    ax1 = style_axis(axes[0], grid_axis=None)
    p_sorted = purpose_tbl.sort_values("expected_loss_eur", ascending=True)
    el_millions = p_sorted["expected_loss_eur"] / 1e6
    top_bps_purpose = purpose_tbl.sort_values("el_rate_bps", ascending=False).iloc[0]["loan_purpose"]
    p_colors = []
    for row in p_sorted.itertuples():
        if row.loan_purpose == top_bps_purpose:
            p_colors.append(CRIMSON)
        elif row.loan_purpose == "Mortgage":
            p_colors.append(SLATE_NAVY)
        elif row.el_rate_bps >= 250:
            p_colors.append(WARM_AMBER)
        else:
            p_colors.append(STEEL_BLUE)

    bars1 = ax1.barh(
        p_sorted["loan_purpose"],
        el_millions,
        height=0.60,
        color=p_colors,
        edgecolor="none",
    )
    ax1.set_title("Basel Expected Loss (EUR M) & EL Rate (bps) by Purpose", pad=12, loc="left")
    ax1.set_xlabel("Expected Loss (EUR Millions)")
    labels1 = [
        f"€{row.expected_loss_eur / 1e6:.2f}M ({row.el_rate_bps:.0f} bps)"
        for row in p_sorted.itertuples()
    ]
    annotate_bars(ax1, bars1, labels1, orientation="h", xytext=(5, 0), pad_ratio=0.42)

    # Panel 2: EAD Share (%) vs Expected Loss Share (%) by EWS Risk Tier
    ax2 = style_axis(axes[1], grid_axis="y")
    tier_order = ["Low", "Medium", "High", "Critical"]
    tier_grp = (
        df.groupby("risk_tier", observed=True)[["ead_eur", "expected_loss_eur"]]
        .sum()
        .reindex(tier_order)
    )
    tier_grp["ead_share_pct"] = 100.0 * tier_grp["ead_eur"] / tier_grp["ead_eur"].sum()
    tier_grp["el_share_pct"] = (
        100.0 * tier_grp["expected_loss_eur"] / tier_grp["expected_loss_eur"].sum()
    )

    x = np.arange(len(tier_order))
    width = 0.36
    b1 = ax2.bar(
        x - width / 2,
        tier_grp["ead_share_pct"],
        width,
        label="Share of Portfolio EAD (%)",
        color=STEEL_BLUE,
        edgecolor="none",
    )
    b2 = ax2.bar(
        x + width / 2,
        tier_grp["el_share_pct"],
        width,
        label="Share of Expected Loss (%)",
        color=CRIMSON,
        edgecolor="none",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(tier_order, fontsize=9.5)
    ax2.set_ylabel("Portfolio Share (%)")
    ax2.set_title("EAD vs. Expected Loss Concentration by Risk Tier", pad=12, loc="left")
    annotate_bars(
        ax2,
        b1,
        [f"{bar.get_height():.1f}%" for bar in b1],
        orientation="v",
        xytext=(0, 5),
        pad_ratio=0.20,
    )
    annotate_bars(
        ax2,
        b2,
        [f"{bar.get_height():.1f}%" for bar in b2],
        orientation="v",
        xytext=(0, 5),
        pad_ratio=0.20,
    )
    # Ensure unified y-limit accommodates both bar groups and legend cleanly
    max_bar_y = max(tier_grp["ead_share_pct"].max(), tier_grp["el_share_pct"].max())
    ax2.set_ylim(0, max_bar_y * 1.24)
    ax2.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.99))

    total_el_m = df["expected_loss_eur"].sum() / 1e6
    hc_el_share = tier_grp.loc[["High", "Critical"], "el_share_pct"].sum()
    hc_ead_share = tier_grp.loc[["High", "Critical"], "ead_share_pct"].sum()
    add_executive_header(
        fig,
        title="Basel III Risk Quantification: Expected Loss (EL = PD × LGD × EAD)",
        subtitle=(
            f"Total Expected Loss reaches €{total_el_m:.2f}M; High & Critical tiers hold "
            f"{hc_ead_share:.1f}% of EAD yet drive {hc_el_share:.1f}% of portfolio credit loss"
        ),
        title_y=0.97,
        subtitle_y=0.922,
        footnote_y=0.015,
    )
    fig.tight_layout(rect=[0.01, 0.05, 0.99, 0.87], w_pad=3.0)
    save_executive_figure(fig, output_path, dpi=300)


def plot_behavioral_early_warning(
    monthly_traj_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot 12-month DPD and Credit Utilization trajectories (Defaulted vs Performing)."""
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 6.0), dpi=300)
    fig.patch.set_facecolor("white")

    traj = monthly_traj_df.copy()
    traj["month_lbl"] = pd.to_datetime(traj["billing_month"]).dt.strftime("%b %y")
    months = traj[traj["cohort"] == "Performing"]["month_lbl"].tolist()
    x_idx = np.arange(len(months))

    palette = {"Performing": BNP_EMERALD, "Defaulted": CRIMSON}

    # Panel 1: Mean Days Past Due (DPD)
    ax1 = style_axis(axes[0], grid_axis="y")
    ax1.axvspan(5.5, len(months) - 1, color=CRIMSON, alpha=0.05, zorder=0)
    for cohort in ["Performing", "Defaulted"]:
        sub = traj[traj["cohort"] == cohort].reset_index(drop=True)
        y_vals = sub["mean_dpd"].to_numpy()
        ax1.plot(
            x_idx,
            y_vals,
            marker="o",
            markersize=5.5,
            linewidth=2.5,
            label=cohort,
            color=palette[cohort],
        )
        ax1.annotate(
            f"{y_vals[-1]:.1f}d",
            xy=(x_idx[-1], y_vals[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="semibold",
            color=palette[cohort],
        )
    ax1.set_title("12-Month Delinquency Trajectory (Mean DPD)", pad=12, loc="left")
    ax1.set_ylabel("Mean Days Past Due (Days)")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(months, rotation=30, ha="right", fontsize=8.5)
    ax1.set_xlim(-0.3, len(months) + 0.65)
    max_dpd = float(traj["mean_dpd"].max())
    ax1.set_ylim(-2, max_dpd * 1.18)
    ax1.legend(loc="upper left")

    # Panel 2: Mean Credit Utilization Rate (%)
    ax2 = style_axis(axes[1], grid_axis="y")
    ax2.axvspan(5.5, len(months) - 1, color=WARM_AMBER, alpha=0.06, zorder=0)
    for cohort in ["Performing", "Defaulted"]:
        sub = traj[traj["cohort"] == cohort].reset_index(drop=True)
        y_vals = (sub["mean_utilization"] * 100.0).to_numpy()
        ax2.plot(
            x_idx,
            y_vals,
            marker="s",
            markersize=5.2,
            linewidth=2.5,
            label=cohort,
            color=palette[cohort],
        )
        ax2.annotate(
            f"{y_vals[-1]:.1f}%",
            xy=(x_idx[-1], y_vals[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="semibold",
            color=palette[cohort],
        )
    ax2.set_title("12-Month Credit Utilization Trajectory (%)", pad=12, loc="left")
    ax2.set_ylabel("Mean Credit Utilization (%)")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(months, rotation=30, ha="right", fontsize=8.5)
    ax2.set_xlim(-0.3, len(months) + 0.75)
    max_util = float((traj["mean_utilization"] * 100.0).max())
    min_util = float((traj["mean_utilization"] * 100.0).min())
    ax2.set_ylim(max(0.0, min_util - 8.0), max_util * 1.16)
    ax2.legend(loc="upper left")

    def_end_dpd = float(traj[traj["cohort"] == "Defaulted"]["mean_dpd"].iloc[-1])
    def_end_util = float(traj[traj["cohort"] == "Defaulted"]["mean_utilization"].iloc[-1] * 100.0)
    add_executive_header(
        fig,
        title="Behavioral Early-Warning Signals: 6-Month Pre-Default Deterioration",
        subtitle=(
            f"Shaded 6-month alert window captures DPD escalating to {def_end_dpd:.1f} days and "
            f"revolving utilization climbing to {def_end_util:.1f}% prior to default"
        ),
        title_y=0.97,
        subtitle_y=0.922,
        footnote_y=0.015,
    )
    fig.tight_layout(rect=[0.01, 0.05, 0.99, 0.87], w_pad=3.0)
    save_executive_figure(fig, output_path, dpi=300)


def plot_driver_correlation_heatmap(df: pd.DataFrame, output_path: Path) -> None:
    """Plot Pearson correlation heatmap of key credit risk features & default_flag."""
    cols_map = {
        "default_flag": "Default Flag",
        "rolling_3m_avg_dpd": "Rolling 3M DPD",
        "latest_utilization_rate": "Latest Utilization",
        "utilization_trend_6m": "6M Util Trend",
        "dti_ratio": "DTI Ratio",
        "dscr": "DSCR",
        "credit_score": "Credit Score",
        "interest_rate_pct": "Interest Rate (%)",
        "loan_to_income_ratio": "Loan-to-Income",
        "annual_income_eur": "Annual Income",
    }
    corr_df = df[list(cols_map.keys())].rename(columns=cols_map).corr()

    fig, ax = plt.subplots(figsize=(11.5, 9.0), dpi=300)
    fig.patch.set_facecolor("white")
    mask = np.triu(np.ones_like(corr_df, dtype=bool), k=1)
    sns.heatmap(
        corr_df,
        mask=mask,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 8.5, "weight": "semibold"},
        cmap=get_banking_diverging_cmap(),
        center=0.0,
        vmin=-0.85,
        vmax=0.85,
        square=True,
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"shrink": 0.78, "label": "Pearson Correlation (r)"},
        ax=ax,
    )
    ax.tick_params(axis="x", rotation=30, labelsize=9)
    ax.tick_params(axis="y", rotation=0, labelsize=9)

    r_dpd = float(corr_df.loc["Default Flag", "Rolling 3M DPD"])
    r_util = float(corr_df.loc["Default Flag", "Latest Utilization"])
    add_executive_header(
        fig,
        title="Credit Risk Driver Correlation Matrix (Pearson r)",
        subtitle=(
            f"Behavioral triggers dominate default correlation: Rolling 3M DPD (r={r_dpd:+.2f}) "
            f"and Latest Utilization (r={r_util:+.2f})"
        ),
        title_y=0.975,
        subtitle_y=0.940,
        footnote_y=0.012,
        left_x=0.02,
    )
    fig.tight_layout(rect=[0.02, 0.04, 0.98, 0.90])
    save_executive_figure(fig, output_path, dpi=300)


def main() -> None:
    """Execute Phase 3 EDA, statistical tests, Basel EL calculation, and chart export."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    loans_df, monthly_traj_df = load_warehouse_data(DB_PATH)
    df = add_analytical_segments(loans_df)

    # 1. Segment Summary Tables
    income_tbl = compute_segment_table(df, "income_bracket")
    purpose_tbl = compute_segment_table(df, "loan_purpose")
    dti_tbl = compute_segment_table(df, "dti_tier")
    tests_df = run_statistical_tests(df)
    basel_df = compute_basel_portfolio_metrics(df)

    csv_outputs = {
        "eda_summary_by_income_bracket.csv": income_tbl,
        "eda_summary_by_loan_purpose.csv": purpose_tbl,
        "eda_summary_by_dti_tier.csv": dti_tbl,
        "eda_statistical_tests.csv": tests_df,
        "eda_basel_portfolio_metrics.csv": basel_df,
    }
    for filename, table in csv_outputs.items():
        table.to_csv(ASSETS_DIR / filename, index=False, encoding="utf-8")

    # 2. Publication-Ready Charts
    chart_paths = [
        ASSETS_DIR / "01_default_rate_segmentation.png",
        ASSETS_DIR / "02_expected_loss_by_purpose_and_tier.png",
        ASSETS_DIR / "03_behavioral_early_warning_signals.png",
        ASSETS_DIR / "04_risk_driver_correlations.png",
    ]
    plot_default_rate_segmentation(income_tbl, purpose_tbl, dti_tbl, chart_paths[0])
    plot_expected_loss_quantification(df, purpose_tbl, chart_paths[1])
    plot_behavioral_early_warning(monthly_traj_df, chart_paths[2])
    plot_driver_correlation_heatmap(df, chart_paths[3])

    # 3. Verification Assertions
    for p in chart_paths:
        assert p.exists() and p.stat().st_size > 20_000, f"Chart invalid: {p}"
    for filename, table in csv_outputs.items():
        assert not table.isna().any().any(), f"NaNs found in {filename}"

    key_drivers = {"dti_ratio", "credit_score", "dscr", "rolling_3m_avg_dpd", "loan_purpose"}
    sig_map = dict(zip(tests_df["feature"], tests_df["significant_001"]))
    for drv in key_drivers:
        assert sig_map.get(drv, False), f"Expected p < 0.001 for {drv}"

    # 4. Print Executive Verification Report
    m = basel_df.iloc[0]
    print("=" * 78)
    print("EXPLORATORY DATA ANALYSIS & BASEL III RISK QUANTIFICATION - PHASE 3 REPORT")
    print("=" * 78)
    print(f"Total Loans Analyzed        : {int(m['total_loans']):,} (Defaulted: {int(m['defaulted_loans']):,})")
    print(f"Total Portfolio EAD         : EUR {m['total_ead_eur']:,.2f}")
    print(f"Defaulted Exposure (EAD)    : EUR {m['defaulted_ead_eur']:,.2f}")
    print(f"Count-Weighted PD           : {m['count_weighted_pd_pct']:.2f}%")
    print(f"Exposure-Weighted PD        : {m['exposure_weighted_pd_pct']:.2f}%")
    print(f"Exposure-Weighted LGD       : {m['exposure_weighted_lgd_pct']:.2f}%")
    print(f"Total Expected Loss (EL)    : EUR {m['total_expected_loss_eur']:,.2f} ({m['expected_loss_rate_bps']:.1f} bps)")
    print(f"Realized Credit Loss (LGD*EAD): EUR {m['realized_credit_loss_eur']:,.2f}")
    print(
        f"High+Critical Risk Exposure : EUR {m['high_critical_ead_eur']:,.2f} "
        f"({m['high_critical_el_share_pct']:.2f}% of Total Expected Loss)"
    )

    print("\n--- Default Rate & Expected Loss by Loan Purpose ---")
    print(
        purpose_tbl[
            [
                "loan_purpose",
                "loan_count",
                "total_ead_eur",
                "observed_pd_pct",
                "avg_lgd_pct",
                "expected_loss_eur",
                "el_rate_bps",
            ]
        ].to_string(index=False)
    )

    print("\n--- Default Rate & Expected Loss by DTI Tier ---")
    print(
        dti_tbl[
            [
                "dti_tier",
                "loan_count",
                "observed_pd_pct",
                "avg_dscr",
                "expected_loss_eur",
                "el_rate_bps",
            ]
        ].to_string(index=False)
    )

    print("\n--- Statistical Significance Tests (Defaulted vs. Performing) ---")
    print(
        tests_df[
            [
                "driver_label",
                "test_type",
                "statistic",
                "p_value",
                "effect_size_metric",
                "effect_size",
                "significant_001",
            ]
        ].to_string(index=False)
    )

    print("\n--- Generated Assets in dashboard/assets/ ---")
    for p in chart_paths + [ASSETS_DIR / f for f in csv_outputs]:
        print(f"  {p.name:44s} ({p.stat().st_size / 1024:.1f} KB)")
    print("=" * 78)


if __name__ == "__main__":
    main()
