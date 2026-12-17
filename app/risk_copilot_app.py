"""BNP Paribas Credit Risk & Loan Default Early-Warning Copilot (Streamlit App).

Interactive executive risk analytics, per-borrower SHAP explainability,
AI compliance memo generation, and live macro "What-If" stress-testing
powered by the Phase 2 SQLite warehouse and Phase 4 Champion PD model.

Launch locally from project root:
    streamlit run app/risk_copilot_app.py
"""

from __future__ import annotations

import html
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ai_risk_copilot import RiskCopilot
from src.conversational_risk_agent import (
    SUPPORTED_GEMINI_MODELS,
    ConversationalRiskAgent,
    open_readonly_connection,
    run_macro_stress_test,
)
from src.plot_style import (
    BNP_EMERALD,
    CRIMSON,
    GRID_GRAY,
    LIGHT_SURFACE,
    MUTED_GRAY,
    RISK_TIER_COLORS,
    SLATE_NAVY,
    STEEL_BLUE,
    STREAMLIT_CUSTOM_CSS,
    WARM_AMBER,
)
from src.train_risk_model import (
    ASSETS_DIR,
    DB_PATH,
)

st.set_page_config(
    page_title="BNP Paribas | Credit Risk Early-Warning Copilot",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.html(STREAMLIT_CUSTOM_CSS)


@st.cache_resource
def load_copilot() -> RiskCopilot:
    """Load Champion model bundle and SHAP explainer once per session."""
    return RiskCopilot()


@st.cache_data
def load_portfolio_data() -> pd.DataFrame:
    """Load the 12,500-loan scored portfolio."""
    powerbi_csv = PROJECT_ROOT / "data" / "processed" / "powerbi_star_schema.csv"
    if powerbi_csv.exists():
        return pd.read_csv(powerbi_csv, encoding="utf-8-sig")
    return pd.read_csv(
        PROJECT_ROOT / "data" / "processed" / "loan_risk_scored.csv",
        encoding="utf-8",
    )


@st.cache_data
def load_model_metrics() -> pd.DataFrame:
    """Load holdout validation benchmark comparison table."""
    metrics_path = ASSETS_DIR / "model_performance_comparison.csv"
    if metrics_path.exists():
        return pd.read_csv(metrics_path, encoding="utf-8")
    return pd.DataFrame()


@st.cache_data
def load_borrower_payment_history(loan_id: str) -> pd.DataFrame:
    """Fetch 12-month payment & behavioral trajectory from ?mode=ro SQLite for one Loan ID."""
    norm_id = (loan_id or "").strip().upper()
    if not re.match(r"^LOAN-\d{6}$", norm_id) or not DB_PATH.exists():
        return pd.DataFrame()
    query = """
    SELECT
        billing_month,
        scheduled_payment_eur,
        actual_payment_eur,
        days_past_due,
        rolling_3m_avg_dpd,
        credit_utilization_rate,
        utilization_mom_delta,
        payment_status
    FROM mart_payment_monthly_features
    WHERE loan_id = ?
    ORDER BY billing_month ASC
    """
    with open_readonly_connection(DB_PATH) as conn:
        return pd.read_sql_query(query, conn, params=(norm_id,))


def render_kpi_card(
    title: str,
    value: str,
    subtitle: str,
    variant: str = "",
) -> None:
    """Render an institutional BNP Paribas KPI card with strict HTML escaping."""
    allowed_variants = {"", "risk-alert", "risk-warn", "risk-info"}
    safe_variant = variant if variant in allowed_variants else ""
    cls = f"bnp-kpi-card {safe_variant}".strip()
    safe_title = html.escape(str(title))
    safe_value = html.escape(str(value))
    safe_subtitle = html.escape(str(subtitle))
    st.html(
        f"""
        <div class="{cls}">
            <div style="font-size:0.78rem; color:{MUTED_GRAY}; font-weight:600; text-transform:uppercase; letter-spacing:0.03em;">
                {safe_title}
            </div>
            <div style="font-size:1.55rem; color:{SLATE_NAVY}; font-weight:700; margin:0.25rem 0;">
                {safe_value}
            </div>
            <div style="font-size:0.82rem; color:{MUTED_GRAY};">
                {safe_subtitle}
            </div>
        </div>
        """
    )


def main() -> None:
    """Render the interactive Streamlit Credit Risk Early-Warning Copilot."""
    copilot = load_copilot()
    portfolio_df = load_portfolio_data()
    metrics_df = load_model_metrics()

    # Executive Banner
    safe_model_name = html.escape(str(copilot.model_name))
    st.html(
        f"""
        <div class="bnp-header-banner">
            <div style="font-size:0.78rem; text-transform:uppercase; letter-spacing:0.08em; opacity:0.88;">
                BNP Paribas Risk &amp; BI Analytics Showcase &bull; Basel III / IFRS 9 Surveillance
            </div>
            <h2 style="margin:0.25rem 0 0.3rem 0; color:#FFFFFF; font-size:1.55rem;">
                Credit Risk &amp; Loan Default Early-Warning Copilot
            </h2>
            <div style="font-size:0.9rem; opacity:0.92;">
                Champion Engine: <b>{safe_model_name}</b> (Alert Cutoff: {copilot.optimal_threshold:.2f}) &bull;
                Zero-Leakage Underwriting PD + Behavioral EWS + SHAP Explainability
            </div>
        </div>
        """
    )

    # Sidebar Global Portfolio Filters
    st.sidebar.header("Portfolio Slice Filters")
    countries = sorted(portfolio_df["country"].unique().tolist())
    purposes = sorted(portfolio_df["loan_purpose"].unique().tolist())
    tiers = ["Low", "Medium", "High", "Critical"]
    collaterals = sorted(portfolio_df["collateral_status"].unique().tolist())

    sel_countries = st.sidebar.multiselect("Country", countries, default=countries)
    sel_purposes = st.sidebar.multiselect("Loan Purpose", purposes, default=purposes)
    sel_tiers = st.sidebar.multiselect("Model Risk Tier", tiers, default=tiers)
    sel_collaterals = st.sidebar.multiselect(
        "Collateral Status", collaterals, default=collaterals
    )

    filtered_df = portfolio_df[
        portfolio_df["country"].isin(sel_countries)
        & portfolio_df["loan_purpose"].isin(sel_purposes)
        & portfolio_df["model_risk_tier"].isin(sel_tiers)
        & portfolio_df["collateral_status"].isin(sel_collaterals)
    ].copy()

    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"Showing **{len(filtered_df):,}** of **{len(portfolio_df):,}** facilities "
        f"(EAD: €{filtered_df['ead_eur'].sum() / 1e6:,.1f}M)"
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("AI Copilot Engine")
    user_gemini_key = st.sidebar.text_input(
        "Gemini API Key (Optional)",
        type="password",
        placeholder="Leave blank for Fail-Safe Mode",
        help="Optional key for Gemini Frontier Reasoning; never stored on disk.",
    )
    gemini_model = st.sidebar.selectbox(
        "Gemini Reasoning Model",
        options=list(SUPPORTED_GEMINI_MODELS),
        index=0,
        help="Uses current Gemini 4 flagship models via the Interactions API.",
    )
    effective_api_key = user_gemini_key.strip() or os.getenv("GEMINI_API_KEY", "").strip()
    risk_agent = ConversationalRiskAgent(
        copilot=copilot,
        api_key=effective_api_key,
        model_name=gemini_model,
    )

    if filtered_df.empty:
        st.warning("No loans match the selected sidebar filters. Please broaden your selection.")
        return

    # Top Executive KPI Strip
    total_principal = float(filtered_df["loan_amount_eur"].sum())
    total_ead = float(filtered_df["ead_eur"].sum())
    total_el = float(filtered_df["model_expected_loss_eur"].sum())
    exp_weighted_pd = (
        100.0
        * float((filtered_df["predicted_pd"] * filtered_df["ead_eur"]).sum())
        / max(total_ead, 1.0)
    )
    el_bps = 10000.0 * total_el / max(total_ead, 1.0)
    hc_mask = filtered_df["model_risk_tier"].isin(["High", "Critical"])
    hc_ead = float(filtered_df.loc[hc_mask, "ead_eur"].sum())
    hc_el = float(filtered_df.loc[hc_mask, "model_expected_loss_eur"].sum())
    hc_el_share = 100.0 * hc_el / max(total_el, 1.0)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Total Portfolio Principal",
            f"€{total_principal / 1e6:,.2f}M",
            f"{len(filtered_df):,} active facilities | Observed Default: {filtered_df['default_flag'].mean():.2%}",
        )
    with k2:
        render_kpi_card(
            "Exposure at Default (EAD)",
            f"€{total_ead / 1e6:,.2f}M",
            f"Exposure-Weighted PD: {exp_weighted_pd:.2f}% | Avg LGD: {filtered_df['estimated_lgd'].mean():.1%}",
            variant="risk-info",
        )
    with k3:
        render_kpi_card(
            "Model Expected Loss (EL)",
            f"€{total_el / 1e6:,.2f}M",
            f"EL Intensity: {el_bps:.1f} bps of EAD | Alert Flagged: {int(filtered_df['alert_flag'].sum()):,}",
            variant="risk-warn",
        )
    with k4:
        render_kpi_card(
            "High & Critical Risk Share",
            f"{hc_el_share:.1f}% of EL",
            f"€{hc_ead / 1e6:,.2f}M EAD across {int(hc_mask.sum()):,} High/Critical loans",
            variant="risk-alert",
        )

    st.space("small")

    tab_overview, tab_inspector, tab_stress, tab_copilot = st.tabs(
        [
            ":material/analytics: Portfolio Overview",
            ":material/manage_search: Borrower Inspector & AI Risk Memo",
            ":material/bolt: Macro What-If Stress Simulator",
            ":material/smart_toy: AI Risk & Credit Copilot",
        ]
    )

    # -------------------------------------------------------------------------
    # TAB 1: Portfolio Overview & Risk Concentration
    # -------------------------------------------------------------------------
    with tab_overview:
        c_left, c_right = st.columns(2)

        with c_left:
            purpose_grp = (
                filtered_df.groupby("loan_purpose", as_index=False)
                .agg(
                    ead_eur=("ead_eur", "sum"),
                    el_eur=("model_expected_loss_eur", "sum"),
                    loans=("loan_id", "count"),
                )
                .sort_values("el_eur", ascending=True)
            )
            purpose_grp["el_m"] = purpose_grp["el_eur"] / 1e6
            purpose_grp["el_bps"] = 10000.0 * purpose_grp["el_eur"] / purpose_grp["ead_eur"]

            fig_p = px.bar(
                purpose_grp,
                x="el_m",
                y="loan_purpose",
                orientation="h",
                text=purpose_grp.apply(
                    lambda r: f"€{r['el_m']:.2f}M ({r['el_bps']:.0f} bps)", axis=1
                ),
                color="el_bps",
                color_continuous_scale=[BNP_EMERALD, WARM_AMBER, CRIMSON],
                title="Expected Loss (€M) & EL Rate (bps) by Loan Purpose",
            )
            fig_p.update_traces(textposition="outside", cliponaxis=False)
            fig_p.update_layout(
                plot_bgcolor="white",
                paper_bgcolor="white",
                coloraxis_showscale=False,
                xaxis_title="Model Expected Loss (€ Millions)",
                yaxis_title="",
                xaxis=dict(range=[0, max(purpose_grp["el_m"].max() * 1.42, 0.5)]),
                height=390,
                margin=dict(l=10, r=20, t=50, b=20),
            )
            st.plotly_chart(
                fig_p,
                width="stretch",
                alt="Horizontal bar chart of Model Expected Loss in EUR millions and basis points by loan purpose",
            )

        with c_right:
            tier_order = ["Low", "Medium", "High", "Critical"]
            tier_grp = (
                filtered_df.groupby("model_risk_tier", as_index=False)
                .agg(
                    ead_eur=("ead_eur", "sum"),
                    el_eur=("model_expected_loss_eur", "sum"),
                    loans=("loan_id", "count"),
                )
                .set_index("model_risk_tier")
                .reindex(tier_order)
                .fillna(0.0)
                .reset_index()
            )
            tier_grp["ead_share"] = 100.0 * tier_grp["ead_eur"] / max(total_ead, 1.0)
            tier_grp["el_share"] = 100.0 * tier_grp["el_eur"] / max(total_el, 1.0)

            fig_t = go.Figure()
            fig_t.add_trace(
                go.Bar(
                    name="Share of EAD (%)",
                    x=tier_grp["model_risk_tier"],
                    y=tier_grp["ead_share"],
                    marker_color=STEEL_BLUE,
                    text=[f"{v:.1f}%" for v in tier_grp["ead_share"]],
                    textposition="outside",
                )
            )
            fig_t.add_trace(
                go.Bar(
                    name="Share of Expected Loss (%)",
                    x=tier_grp["model_risk_tier"],
                    y=tier_grp["el_share"],
                    marker_color=CRIMSON,
                    text=[f"{v:.1f}%" for v in tier_grp["el_share"]],
                    textposition="outside",
                )
            )
            max_y = max(tier_grp["ead_share"].max(), tier_grp["el_share"].max(), 10.0)
            fig_t.update_layout(
                barmode="group",
                title="EAD vs. Expected Loss Concentration by Model Risk Tier",
                plot_bgcolor="white",
                paper_bgcolor="white",
                yaxis_title="Portfolio Share (%)",
                yaxis=dict(range=[0, max_y * 1.24], gridcolor=GRID_GRAY),
                legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0.25),
                height=390,
                margin=dict(l=10, r=10, t=60, b=20),
            )
            st.plotly_chart(
                fig_t,
                width="stretch",
                alt="Grouped bar chart comparing portfolio EAD share versus Expected Loss share across risk tiers",
            )

        m_col1, m_col2 = st.columns([1.0, 1.7])
        with m_col1:
            st.subheader("Model Validation Benchmark")
            if not metrics_df.empty:
                st.dataframe(
                    metrics_df,
                    width="stretch",
                    hide_index=True,
                    alt="Holdout model validation metrics table comparing ROC-AUC, Gini, PR-AUC, KS, and Brier Score",
                )
        with m_col2:
            st.subheader("Top 15 Priority Exposure Watchlist (by Model EL)")
            top_queue = (
                filtered_df.sort_values("model_expected_loss_eur", ascending=False)
                .head(15)[
                    [
                        "loan_id",
                        "customer_id",
                        "city",
                        "loan_purpose",
                        "model_risk_tier",
                        "predicted_pd",
                        "ead_eur",
                        "model_expected_loss_eur",
                        "rolling_3m_avg_dpd",
                    ]
                ]
                .copy()
            )
            top_queue["predicted_pd"] = (top_queue["predicted_pd"] * 100.0).round(2)
            top_queue.columns = [
                "Loan ID",
                "Borrower ID",
                "City",
                "Purpose",
                "Tier",
                "PD (%)",
                "EAD (€)",
                "Model EL (€)",
                "3M Avg DPD",
            ]
            st.dataframe(
                top_queue,
                width="stretch",
                hide_index=True,
                alt="Top 15 anonymized high-exposure loans ranked by Model Expected Loss",
            )

    # -------------------------------------------------------------------------
    # TAB 2: Interactive Borrower Inspector & AI Risk Memo Copilot
    # -------------------------------------------------------------------------
    with tab_inspector:
        ctl1, ctl2 = st.columns([1.2, 2.0])
        with ctl1:
            priority_only = st.checkbox(
                "Filter to High & Critical Risk Loans Only", value=True
            )
        inspector_pool = (
            filtered_df[filtered_df["model_risk_tier"].isin(["High", "Critical"])]
            if priority_only
            else filtered_df
        )
        if inspector_pool.empty:
            inspector_pool = filtered_df

        ordered_ids = (
            inspector_pool.sort_values("model_expected_loss_eur", ascending=False)[
                "loan_id"
            ].tolist()
        )
        with ctl2:
            selected_loan_id = st.selectbox(
                "Inspect Borrower Facility (Sorted by Expected Loss)",
                options=ordered_ids,
                index=0,
            )

        exp = copilot.explain_borrower(selected_loan_id, top_n=5)
        tier_color = RISK_TIER_COLORS.get(exp["model_risk_tier"], SLATE_NAVY)

        b1, b2, b3, b4, b5 = st.columns(5)
        b1.metric("Predicted 12M PD", f"{exp['predicted_pd'] * 100:.2f}%", exp["model_risk_tier"])
        b2.metric("Exposure (EAD)", f"€{exp['ead_eur']:,.0f}", f"LGD {exp['estimated_lgd']:.0%}")
        b3.metric("Model Expected Loss", f"€{exp['model_expected_loss_eur']:,.0f}", exp["loan_purpose"])
        b4.metric("DTI / DSCR", f"{exp['dti_ratio']:.1%}", f"DSCR {exp['dscr']:.2f}x")
        b5.metric("Credit Score / 3M DPD", f"{exp['credit_score']}", f"{exp['rolling_3m_avg_dpd']:.1f}d DPD")

        safe_tier_color = (
            tier_color if re.match(r"^#[0-9A-Fa-f]{6}$", str(tier_color)) else SLATE_NAVY
        )
        safe_loan_id = html.escape(str(exp["loan_id"]))
        safe_cust_id = html.escape(str(exp["customer_id"]))
        safe_city = html.escape(str(exp["city"]))
        safe_country = html.escape(str(exp["country"]))
        safe_coll = html.escape(str(exp["collateral_status"]))
        safe_stage = html.escape(str(exp["ifrs9_stage"]))

        st.html(
            f"<div style='padding:0.55rem 0.9rem; background:#FFFFFF; border-left:5px solid {safe_tier_color}; "
            f"border-radius:6px; margin:0.5rem 0 1rem 0;'>"
            f"<b>{safe_loan_id}</b> (<code>{safe_cust_id}</code>) &bull; {safe_city}, {safe_country} &bull; "
            f"{safe_coll} &bull; <b>{safe_stage}</b></div>"
        )

        ch_left, ch_right = st.columns(2)
        with ch_left:
            shap_top = exp["shap_df"].head(10).iloc[::-1].copy()
            shap_top["bar_color"] = np.where(
                shap_top["shap_value"] >= 0, CRIMSON, BNP_EMERALD
            )
            shap_top["y_label"] = shap_top.apply(
                lambda r: f"{r['display_name']} ({r['feature_value']})", axis=1
            )
            fig_shap = go.Figure(
                go.Bar(
                    x=shap_top["shap_value"],
                    y=shap_top["y_label"],
                    orientation="h",
                    marker_color=shap_top["bar_color"],
                    text=[f"{v:+.3f}" for v in shap_top["shap_value"]],
                    textposition="outside",
                )
            )
            max_abs = max(float(shap_top["abs_shap"].max()), 0.25)
            fig_shap.update_layout(
                title=f"Local SHAP Risk Attribution — {selected_loan_id}",
                plot_bgcolor="white",
                paper_bgcolor="white",
                xaxis_title="SHAP Log-Odds Impact (+ Increases PD | - Mitigates PD)",
                xaxis=dict(range=[-max_abs * 1.38, max_abs * 1.38], zeroline=True, zerolinecolor=SLATE_NAVY),
                height=420,
                margin=dict(l=10, r=20, t=50, b=20),
            )
            st.plotly_chart(
                fig_shap,
                width="stretch",
                alt=f"Local SHAP feature attribution chart for {selected_loan_id}",
            )

        with ch_right:
            hist_df = load_borrower_payment_history(selected_loan_id)
            if not hist_df.empty:
                fig_hist = go.Figure()
                fig_hist.add_trace(
                    go.Scatter(
                        x=hist_df["billing_month"],
                        y=hist_df["days_past_due"],
                        name="Days Past Due (DPD)",
                        mode="lines+markers",
                        line=dict(color=CRIMSON, width=2.5),
                    )
                )
                fig_hist.add_trace(
                    go.Scatter(
                        x=hist_df["billing_month"],
                        y=hist_df["credit_utilization_rate"] * 100.0,
                        name="Credit Utilization (%)",
                        mode="lines+markers",
                        yaxis="y2",
                        line=dict(color=STEEL_BLUE, width=2.5, dash="dot"),
                    )
                )
                fig_hist.update_layout(
                    title=f"12-Month Payment & Utilization Trajectory — {selected_loan_id}",
                    plot_bgcolor="white",
                    paper_bgcolor="white",
                    yaxis=dict(title="Days Past Due (Days)", gridcolor=GRID_GRAY),
                    yaxis2=dict(
                        title="Credit Utilization (%)",
                        overlaying="y",
                        side="right",
                        range=[0, 105],
                    ),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.15),
                    height=420,
                    margin=dict(l=10, r=10, t=55, b=20),
                )
                st.plotly_chart(
                    fig_hist,
                    width="stretch",
                    alt=f"12-month days past due and credit utilization trajectory for {selected_loan_id}",
                )

        st.subheader("AI Credit Risk & Compliance Memo")
        memo_md = copilot.generate_risk_memo(selected_loan_id)
        st.markdown(memo_md)
        st.download_button(
            label="Download Compliance Memo (.md)",
            data=memo_md,
            file_name=f"risk_memo_{selected_loan_id}.md",
            mime="text/markdown",
        )

        with st.expander("Preview Automated Portfolio Breach Alert (Dry-Run Mode)"):
            alert_payload = copilot.send_breach_alert(top_n=10, dry_run=True)
            st.caption(f"Status: `{alert_payload['status']}` | Recipient: `{alert_payload['recipient']}`")
            st.code(alert_payload["body"], language="text")

    # -------------------------------------------------------------------------
    # TAB 3: Live Macro "What-If" Stress-Test Simulator
    # -------------------------------------------------------------------------
    with tab_stress:
        st.subheader("Macroeconomic Sensitivity & Underwriting Policy Stress Test")
        s1, s2, s3, s4, s5 = st.columns(5)
        with s1:
            rate_shock_bps = st.slider(
                "ECB Rate Shock (bps)", min_value=-100, max_value=500, value=200, step=25
            )
        with s2:
            income_shock_pct = st.slider(
                "Income Shock (%)", min_value=-25, max_value=10, value=-5, step=5
            )
        with s3:
            dti_policy_cap = st.slider(
                "DTI Policy Cap (%)", min_value=25, max_value=60, value=45, step=5
            )
        with s4:
            lgd_shock_pp = st.slider(
                "LGD Haircut (+pp)", min_value=0, max_value=15, value=5, step=1
            )
        with s5:
            pd_alert_cutoff = st.slider(
                "PD Alert Cutoff", min_value=0.05, max_value=0.50, value=float(copilot.optimal_threshold), step=0.05
            )

        stressed_df = run_macro_stress_test(
            filtered_df,
            copilot.bundle["pipeline"],
            rate_shock_bps=rate_shock_bps,
            income_shock_pct=income_shock_pct,
            dti_policy_cap_pct=dti_policy_cap,
            lgd_shock_pp=lgd_shock_pp,
            pd_alert_cutoff=pd_alert_cutoff,
        )

        base_el = float(stressed_df["baseline_el_eur"].sum())
        stress_el = float(stressed_df["stressed_el_eur"].sum())
        el_delta = stress_el - base_el
        base_pd_w = 100.0 * float((stressed_df["baseline_pd"] * stressed_df["ead_eur"]).sum()) / max(total_ead, 1.0)
        stress_pd_w = 100.0 * float((stressed_df["stressed_pd"] * stressed_df["ead_eur"]).sum()) / max(total_ead, 1.0)
        base_hc_cnt = int(stressed_df["baseline_tier"].isin(["High", "Critical"]).sum())
        stress_hc_cnt = int(stressed_df["stressed_tier"].isin(["High", "Critical"]).sum())
        breach_cnt = int(stressed_df["dti_policy_breach"].sum())
        breach_ead = float(stressed_df.loc[stressed_df["dti_policy_breach"], "ead_eur"].sum())

        d1, d2, d3, d4 = st.columns(4)
        d1.metric(
            "Stressed Exposure-Wtd PD",
            f"{stress_pd_w:.2f}%",
            f"{stress_pd_w - base_pd_w:+.2f} pp vs. Baseline",
            delta_color="inverse",
        )
        d2.metric(
            "Stressed Expected Loss (EL)",
            f"€{stress_el / 1e6:,.2f}M",
            f"€{el_delta / 1e6:+.2f}M ({100.0 * el_delta / max(base_el, 1.0):+.1f}%)",
            delta_color="inverse",
        )
        d3.metric(
            "High + Critical Loans",
            f"{stress_hc_cnt:,}",
            f"{stress_hc_cnt - base_hc_cnt:+,} migrated facilities",
            delta_color="inverse",
        )
        d4.metric(
            f"DTI > {dti_policy_cap}% Policy Breaches",
            f"{breach_cnt:,} loans",
            f"€{breach_ead / 1e6:,.2f}M EAD impacted",
            delta_color="off",
        )

        st_left, st_right = st.columns([1.4, 1.0])
        with st_left:
            comp_purpose = (
                stressed_df.groupby("loan_purpose", as_index=False)[
                    ["baseline_el_eur", "stressed_el_eur"]
                ]
                .sum()
                .sort_values("stressed_el_eur", ascending=False)
            )
            fig_cmp = go.Figure()
            fig_cmp.add_trace(
                go.Bar(
                    name="Baseline EL (€M)",
                    x=comp_purpose["loan_purpose"],
                    y=comp_purpose["baseline_el_eur"] / 1e6,
                    marker_color=STEEL_BLUE,
                )
            )
            fig_cmp.add_trace(
                go.Bar(
                    name="Stressed EL (€M)",
                    x=comp_purpose["loan_purpose"],
                    y=comp_purpose["stressed_el_eur"] / 1e6,
                    marker_color=CRIMSON,
                )
            )
            fig_cmp.update_layout(
                barmode="group",
                title="Baseline vs. Stressed Expected Loss (€M) by Loan Purpose",
                plot_bgcolor="white",
                paper_bgcolor="white",
                yaxis_title="Expected Loss (€ Millions)",
                yaxis=dict(gridcolor=GRID_GRAY),
                legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0.25),
                height=390,
                margin=dict(l=10, r=10, t=55, b=20),
            )
            st.plotly_chart(
                fig_cmp,
                width="stretch",
                alt="Grouped bar chart comparing baseline versus stressed Expected Loss by loan purpose",
            )

        with st_right:
            st.markdown("#### Risk Tier Migration Matrix (Baseline → Stressed)")
            tier_order = ["Low", "Medium", "High", "Critical"]
            mig = pd.crosstab(
                pd.Categorical(stressed_df["baseline_tier"], categories=tier_order, ordered=True),
                pd.Categorical(stressed_df["stressed_tier"], categories=tier_order, ordered=True),
                dropna=False,
            )
            mig.index.name = "Baseline \\ Stressed"
            st.dataframe(
                mig,
                width="stretch",
                alt="Cross-tabulation of loan counts migrating across risk tiers under stress",
            )

    # -------------------------------------------------------------------------
    # TAB 4: Enterprise Framed AI Credit Risk & Underwriting Copilot
    # -------------------------------------------------------------------------
    with tab_copilot:
        if "copilot_messages" not in st.session_state:
            st.session_state.copilot_messages = []
        if "copilot_interaction_id" not in st.session_state:
            st.session_state.copilot_interaction_id = None

        with st.container(border=True, key="copilot_card_frame"):
            pill_cls = (
                "status-pill-gemini"
                if risk_agent.is_gemini_active
                else "status-pill-failsafe"
            )
            safe_badge = html.escape(str(risk_agent.status_badge_text))
            st.html(
                f"""
                <div class="copilot-card-header">
                    <div>
                        <div class="copilot-card-title">AI Credit Risk &amp; Underwriting Copilot</div>
                        <div class="copilot-card-subtitle">
                            Sandboxed Read-Only SQLite (?mode=ro) &bull; Grounded Basel III / IFRS 9 &amp; SHAP Tooling
                        </div>
                    </div>
                    <span class="{pill_cls}">{safe_badge}</span>
                </div>
                """
            )

            quick_actions = [
                (
                    "Country & Purpose EL",
                    "Portfolio Expected Loss breakdown by country & loan purpose",
                    "Show portfolio Expected Loss breakdown by country and loan purpose",
                ),
                (
                    "SHAP: LOAN-004144",
                    "Local SHAP root-cause explanation for Critical borrower",
                    "Explain the local SHAP risk drivers for borrower LOAN-004144",
                ),
                (
                    "IFRS 9 Stage 3",
                    "Stage 3 concentration & SICR breach summary",
                    "Summarize IFRS 9 Stage 3 concentration and top SICR breaches",
                ),
                (
                    "+250 bps Stress",
                    "ECB interest rate shock impact simulation",
                    "Simulate a +250 bps ECB interest rate shock on portfolio Expected Loss",
                ),
            ]

            qa_cols = st.columns(4)
            queued_prompt: str | None = None
            for idx, (btn_label, desc, full_prompt) in enumerate(quick_actions):
                with qa_cols[idx]:
                    with st.container(border=True):
                        st.caption(desc)
                        if st.button(
                            btn_label,
                            key=f"qa_btn_{idx}",
                            width="stretch",
                        ):
                            queued_prompt = full_prompt

            with st.container(height=480, border=True):
                if not st.session_state.copilot_messages:
                    st.info(
                        "Select one of the Quick-Action Executive Cards above or ask a question below "
                        "in English, French, or Arabic/Tunisian.",
                        title="Ready for Grounded Credit Risk Analysis",
                    )
                for msg in st.session_state.copilot_messages:
                    avatar_icon = (
                        ":material/person:"
                        if msg["role"] == "user"
                        else ":material/shield_lock:"
                    )
                    with st.chat_message(msg["role"], avatar=avatar_icon):
                        st.markdown(msg["content"])
                        for tbl_title, tbl_df in msg.get("tables", []):
                            st.caption(tbl_title)
                            st.dataframe(
                                tbl_df,
                                width="stretch",
                                hide_index=True,
                                alt=f"Copilot grounded data table: {tbl_title}",
                            )
                        if lineage := msg.get("lineage_badge"):
                            safe_lineage = html.escape(str(lineage))
                            st.html(
                                f'<div class="lineage-audit-badge">{safe_lineage}</div>'
                            )

            inp_col, rst_col = st.columns([5.2, 1.0], vertical_alignment="bottom")
            with inp_col:
                typed_prompt = st.chat_input(
                    "Ask in English, French, or Arabic/Tunisian about PD, EL, SHAP, IFRS 9, or +250 bps shocks...",
                    key="copilot_chat_input",
                )
            with rst_col:
                if st.button(
                    "Reset Chat",
                    icon=":material/refresh:",
                    key="copilot_reset_btn",
                    width="stretch",
                ):
                    st.session_state.copilot_messages = []
                    st.session_state.copilot_interaction_id = None
                    st.rerun()

            active_prompt = queued_prompt or typed_prompt
            if active_prompt:
                st.session_state.copilot_messages.append(
                    {"id": uuid.uuid4().hex, "role": "user", "content": active_prompt}
                )
                reply = risk_agent.ask(
                    active_prompt,
                    previous_interaction_id=st.session_state.copilot_interaction_id,
                )
                if reply.get("interaction_id"):
                    st.session_state.copilot_interaction_id = reply["interaction_id"]
                st.session_state.copilot_messages.append(
                    {
                        "id": uuid.uuid4().hex,
                        "role": "assistant",
                        "content": reply["answer_markdown"],
                        "tables": reply.get("tables", []),
                        "lineage_badge": reply.get("lineage_badge", ""),
                    }
                )
                st.rerun()


if __name__ == "__main__":
    main()
