-- =============================================================================
-- Phase 2B: Basel-Aligned Risk Feature Engineering & Early-Warning Marts
-- Engine: SQLite 3.38+
-- Purpose:
--   1. Compute loan-month behavioral time-series features using SQL Window
--      Functions (rolling 3m/6m DPD, MoM utilization velocity, spikes).
--   2. Materialize loan-level analytical mart (mart_loan_risk_features) with
--      DSCR, LTI, PTI, collateral coverage, EAD, Foundation-IRB LGD, and
--      Early-Warning Risk Tiers (Low, Medium, High, Critical).
--   3. Expose executive portfolio summary view (vw_portfolio_risk_summary).
-- =============================================================================

DROP VIEW IF EXISTS vw_portfolio_risk_summary;
DROP TABLE IF EXISTS mart_loan_risk_features;
DROP TABLE IF EXISTS mart_payment_monthly_features;

-- -----------------------------------------------------------------------------
-- 1. Loan-Month Behavioral Feature Table (Window Functions)
-- -----------------------------------------------------------------------------
CREATE TABLE mart_payment_monthly_features AS
WITH lagged_payments AS (
    SELECT
        payment_id,
        loan_id,
        customer_id,
        billing_month,
        scheduled_payment_eur,
        actual_payment_eur,
        days_past_due,
        credit_utilization_rate,
        payment_status,
        LAG(credit_utilization_rate, 1) OVER (
            PARTITION BY loan_id
            ORDER BY billing_month
        ) AS prev_month_utilization,
        ROW_NUMBER() OVER (
            PARTITION BY loan_id
            ORDER BY billing_month DESC
        ) AS month_rank_desc
    FROM fact_payment_history
)
SELECT
    payment_id,
    loan_id,
    customer_id,
    billing_month,
    scheduled_payment_eur,
    actual_payment_eur,
    days_past_due,
    credit_utilization_rate,
    payment_status,
    ROUND(
        AVG(days_past_due) OVER (
            PARTITION BY loan_id
            ORDER BY billing_month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ),
        2
    ) AS rolling_3m_avg_dpd,
    ROUND(
        AVG(days_past_due) OVER (
            PARTITION BY loan_id
            ORDER BY billing_month
            ROWS BETWEEN 5 PRECEDING AND CURRENT ROW
        ),
        2
    ) AS rolling_6m_avg_dpd,
    MAX(days_past_due) OVER (
        PARTITION BY loan_id
        ORDER BY billing_month
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS rolling_3m_max_dpd,
    prev_month_utilization,
    ROUND(
        COALESCE(credit_utilization_rate - prev_month_utilization, 0.0),
        4
    ) AS utilization_mom_delta,
    CASE
        WHEN COALESCE(credit_utilization_rate - prev_month_utilization, 0.0) >= 0.08
          OR credit_utilization_rate >= 0.85
        THEN 1
        ELSE 0
    END AS utilization_spike_flag,
    ROUND(MAX(0.0, scheduled_payment_eur - actual_payment_eur), 2) AS payment_shortfall_eur,
    ROUND(
        actual_payment_eur / NULLIF(scheduled_payment_eur, 0.0),
        4
    ) AS payment_coverage_ratio,
    month_rank_desc
FROM lagged_payments;

CREATE INDEX idx_mart_pmf_loan_month ON mart_payment_monthly_features(loan_id, billing_month);
CREATE INDEX idx_mart_pmf_rank ON mart_payment_monthly_features(loan_id, month_rank_desc);

-- -----------------------------------------------------------------------------
-- 2. Loan-Level Analytical Risk Mart (mart_loan_risk_features)
-- -----------------------------------------------------------------------------
CREATE TABLE mart_loan_risk_features AS
WITH latest_month AS (
    SELECT
        loan_id,
        billing_month AS latest_billing_month,
        days_past_due AS latest_dpd,
        rolling_3m_avg_dpd,
        rolling_6m_avg_dpd,
        rolling_3m_max_dpd,
        credit_utilization_rate AS latest_utilization_rate,
        utilization_mom_delta AS latest_utilization_velocity
    FROM mart_payment_monthly_features
    WHERE month_rank_desc = 1
),
lookback_6m AS (
    SELECT
        loan_id,
        credit_utilization_rate AS utilization_6m_ago
    FROM mart_payment_monthly_features
    WHERE month_rank_desc = 7
),
agg_12m AS (
    SELECT
        loan_id,
        MAX(days_past_due) AS max_dpd_12m,
        SUM(CASE WHEN days_past_due > 0 THEN 1 ELSE 0 END) AS months_delinquent_12m,
        SUM(CASE WHEN days_past_due >= 30 THEN 1 ELSE 0 END) AS months_30plus_dpd_12m,
        ROUND(AVG(credit_utilization_rate), 4) AS avg_utilization_12m,
        ROUND(MAX(credit_utilization_rate), 4) AS max_utilization_12m,
        ROUND(
            AVG(CASE WHEN month_rank_desc <= 3 THEN utilization_mom_delta END),
            4
        ) AS avg_utilization_velocity_3m,
        SUM(utilization_spike_flag) AS utilization_spike_count_12m,
        ROUND(AVG(payment_coverage_ratio), 4) AS avg_payment_coverage_12m,
        ROUND(SUM(payment_shortfall_eur), 2) AS total_payment_shortfall_12m
    FROM mart_payment_monthly_features
    GROUP BY loan_id
),
base_features AS (
    SELECT
        l.loan_id,
        l.customer_id,
        c.full_name,
        c.age,
        c.city,
        c.country,
        c.employment_status,
        c.employment_tenure_years,
        c.annual_income_eur,
        c.dti_ratio,
        c.credit_score,
        l.origination_date,
        l.loan_purpose,
        l.loan_amount_eur,
        l.interest_rate_pct,
        l.term_months,
        l.monthly_installment_eur,
        l.collateral_status,
        l.collateral_value_eur,
        l.current_balance_eur,
        l.default_flag,

        -- Behavioral Early-Warning Signals
        lm.latest_billing_month,
        lm.latest_dpd,
        lm.rolling_3m_avg_dpd,
        lm.rolling_6m_avg_dpd,
        lm.rolling_3m_max_dpd,
        a.max_dpd_12m,
        a.months_delinquent_12m,
        a.months_30plus_dpd_12m,
        lm.latest_utilization_rate,
        a.avg_utilization_12m,
        a.max_utilization_12m,
        lm.latest_utilization_velocity,
        a.avg_utilization_velocity_3m,
        ROUND(
            lm.latest_utilization_rate - COALESCE(lb.utilization_6m_ago, a.avg_utilization_12m),
            4
        ) AS utilization_trend_6m,
        a.utilization_spike_count_12m,
        a.avg_payment_coverage_12m,
        a.total_payment_shortfall_12m,

        -- Basel-Aligned Underwriting & Exposure Ratios
        ROUND(c.annual_income_eur / 12.0, 2) AS monthly_income_eur,
        ROUND(
            ((c.annual_income_eur / 12.0) * 0.70)
            / NULLIF(
                MAX((c.annual_income_eur / 12.0) * c.dti_ratio, l.monthly_installment_eur),
                0.0
            ),
            4
        ) AS dscr,
        ROUND(l.loan_amount_eur / NULLIF(c.annual_income_eur, 0.0), 4) AS loan_to_income_ratio,
        ROUND(
            (l.monthly_installment_eur * 12.0) / NULLIF(c.annual_income_eur, 0.0),
            4
        ) AS payment_to_income_ratio,
        ROUND(
            l.collateral_value_eur / NULLIF(l.current_balance_eur, 0.0),
            4
        ) AS collateral_coverage_ratio,
        l.current_balance_eur AS ead_eur,
        CASE
            WHEN l.collateral_status = 'Secured - Real Estate'
             AND (l.collateral_value_eur / NULLIF(l.current_balance_eur, 0.0)) >= 1.2
                THEN 0.20
            WHEN l.collateral_status = 'Secured - Real Estate'
                THEN 0.25
            WHEN l.collateral_status = 'Secured - Cash/Guarantee'
                THEN 0.30
            WHEN l.collateral_status = 'Secured - Vehicle'
                THEN 0.35
            ELSE 0.45
        END AS estimated_lgd
    FROM fact_loans l
    INNER JOIN dim_customers c
        ON l.customer_id = c.customer_id
    INNER JOIN latest_month lm
        ON l.loan_id = lm.loan_id
    LEFT JOIN lookback_6m lb
        ON l.loan_id = lb.loan_id
    INNER JOIN agg_12m a
        ON l.loan_id = a.loan_id
),
scored_features AS (
    SELECT
        *,
        (
            CASE
                WHEN credit_score < 580 THEN 30
                WHEN credit_score < 640 THEN 20
                WHEN credit_score < 700 THEN 10
                ELSE 0
            END
            + CASE
                WHEN dti_ratio >= 0.48 OR dscr < 1.35 THEN 25
                WHEN dti_ratio >= 0.38 OR dscr < 1.75 THEN 15
                WHEN dti_ratio >= 0.28 THEN 6
                ELSE 0
            END
            + CASE
                WHEN rolling_3m_avg_dpd >= 30.0 OR rolling_3m_max_dpd >= 60 THEN 25
                WHEN rolling_3m_avg_dpd >= 8.0 OR rolling_6m_avg_dpd >= 5.0 THEN 16
                WHEN max_dpd_12m > 0 THEN 6
                ELSE 0
            END
            + CASE
                WHEN latest_utilization_rate >= 0.75 OR utilization_trend_6m >= 0.15 THEN 20
                WHEN latest_utilization_rate >= 0.50 OR utilization_spike_count_12m >= 2 THEN 12
                WHEN avg_utilization_12m >= 0.35 THEN 5
                ELSE 0
            END
        ) AS ews_risk_points
    FROM base_features
)
SELECT
    *,
    CASE
        WHEN ews_risk_points >= 65 THEN 'Critical'
        WHEN ews_risk_points >= 40 THEN 'High'
        WHEN ews_risk_points >= 20 THEN 'Medium'
        ELSE 'Low'
    END AS risk_tier,
    CASE
        WHEN ews_risk_points >= 65 THEN 4
        WHEN ews_risk_points >= 40 THEN 3
        WHEN ews_risk_points >= 20 THEN 2
        ELSE 1
    END AS risk_tier_rank
FROM scored_features;

CREATE INDEX idx_mart_lrf_tier ON mart_loan_risk_features(risk_tier_rank);
CREATE INDEX idx_mart_lrf_default ON mart_loan_risk_features(default_flag);
CREATE INDEX idx_mart_lrf_customer ON mart_loan_risk_features(customer_id);

-- -----------------------------------------------------------------------------
-- 3. Executive Portfolio Risk Summary View
-- -----------------------------------------------------------------------------
CREATE VIEW vw_portfolio_risk_summary AS
SELECT
    risk_tier,
    risk_tier_rank,
    COUNT(*) AS loan_count,
    ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM mart_loan_risk_features), 2) AS portfolio_share_pct,
    ROUND(SUM(ead_eur), 2) AS total_ead_eur,
    ROUND(100.0 * AVG(default_flag), 2) AS observed_default_rate_pct,
    ROUND(AVG(dti_ratio), 4) AS avg_dti,
    ROUND(AVG(dscr), 4) AS avg_dscr,
    ROUND(AVG(rolling_3m_avg_dpd), 2) AS avg_rolling_3m_dpd,
    ROUND(AVG(utilization_trend_6m), 4) AS avg_utilization_trend_6m,
    ROUND(AVG(utilization_spike_count_12m), 2) AS avg_utilization_spikes_12m
FROM mart_loan_risk_features
GROUP BY risk_tier, risk_tier_rank
ORDER BY risk_tier_rank ASC;
