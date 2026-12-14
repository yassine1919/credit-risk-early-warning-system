-- =============================================================================
-- Phase 2A: Banking Risk Data Warehouse Schema & Data Hygiene Remediation
-- Engine: SQLite 3.38+
-- Purpose:
--   1. Deduplicate staging tables ingested from raw CSVs.
--   2. Remediate NULLs, negative/impossible numeric outliers, and string
--      casing/whitespace noise using valid-cohort statistical imputation.
--   3. Enforce relational integrity (PK, FK, CHECK constraints) and indexes.
--   4. Record a full data quality audit trail in dq_audit_summary.
-- =============================================================================

PRAGMA foreign_keys = OFF;

DROP TABLE IF EXISTS dq_audit_summary;
DROP TABLE IF EXISTS fact_payment_history;
DROP TABLE IF EXISTS fact_loans;
DROP TABLE IF EXISTS dim_customers;

PRAGMA foreign_keys = ON;

-- -----------------------------------------------------------------------------
-- 1. Clean Dimension Table: dim_customers
-- -----------------------------------------------------------------------------
CREATE TABLE dim_customers (
    customer_id             TEXT PRIMARY KEY,
    full_name               TEXT NOT NULL,
    age                     INTEGER NOT NULL CHECK (age BETWEEN 18 AND 85),
    city                    TEXT NOT NULL,
    country                 TEXT NOT NULL,
    employment_status       TEXT NOT NULL,
    employment_tenure_years REAL NOT NULL CHECK (employment_tenure_years >= 0.0),
    annual_income_eur       REAL NOT NULL CHECK (annual_income_eur > 0.0),
    dti_ratio               REAL NOT NULL CHECK (dti_ratio > 0.0 AND dti_ratio <= 1.5),
    credit_score            INTEGER NOT NULL CHECK (credit_score BETWEEN 300 AND 850),
    onboarding_date         TEXT NOT NULL,
    dq_flag_imputed         INTEGER NOT NULL CHECK (dq_flag_imputed IN (0, 1))
);

WITH ranked_customers AS (
    SELECT
        customer_id,
        TRIM(full_name) AS full_name,
        age,
        city,
        TRIM(country) AS country,
        TRIM(employment_status) AS employment_status,
        employment_tenure_years,
        annual_income_eur,
        dti_ratio,
        credit_score,
        onboarding_date,
        (
            CASE WHEN age BETWEEN 18 AND 85 THEN 1 ELSE 0 END +
            CASE WHEN annual_income_eur IS NOT NULL AND annual_income_eur > 0 THEN 1 ELSE 0 END +
            CASE WHEN employment_tenure_years IS NOT NULL AND employment_tenure_years >= 0 THEN 1 ELSE 0 END +
            CASE WHEN dti_ratio IS NOT NULL AND dti_ratio > 0 AND dti_ratio <= 1.5 THEN 1 ELSE 0 END +
            CASE WHEN credit_score IS NOT NULL AND credit_score BETWEEN 300 AND 850 THEN 1 ELSE 0 END
        ) AS valid_field_count,
        ROW_NUMBER() OVER (
            PARTITION BY customer_id
            ORDER BY
                (
                    CASE WHEN age BETWEEN 18 AND 85 THEN 1 ELSE 0 END +
                    CASE WHEN annual_income_eur IS NOT NULL AND annual_income_eur > 0 THEN 1 ELSE 0 END +
                    CASE WHEN employment_tenure_years IS NOT NULL AND employment_tenure_years >= 0 THEN 1 ELSE 0 END +
                    CASE WHEN dti_ratio IS NOT NULL AND dti_ratio > 0 AND dti_ratio <= 1.5 THEN 1 ELSE 0 END +
                    CASE WHEN credit_score IS NOT NULL AND credit_score BETWEEN 300 AND 850 THEN 1 ELSE 0 END
                ) DESC,
                rowid ASC
        ) AS rn
    FROM stg_customers
),
dedup_customers AS (
    SELECT
        customer_id,
        full_name,
        age,
        city AS raw_city,
        CASE LOWER(TRIM(city))
            WHEN 'lisbon' THEN 'Lisbon'
            WHEN 'porto' THEN 'Porto'
            WHEN 'braga' THEN 'Braga'
            WHEN 'coimbra' THEN 'Coimbra'
            WHEN 'faro' THEN 'Faro'
            WHEN 'setúbal' THEN 'Setúbal'
            WHEN 'setÚbal' THEN 'Setúbal'
            WHEN 'paris' THEN 'Paris'
            WHEN 'madrid' THEN 'Madrid'
            WHEN 'brussels' THEN 'Brussels'
            WHEN 'frankfurt' THEN 'Frankfurt'
            ELSE TRIM(city)
        END AS clean_city,
        country,
        employment_status,
        employment_tenure_years,
        annual_income_eur,
        dti_ratio,
        credit_score,
        onboarding_date
    FROM ranked_customers
    WHERE rn = 1
),
global_cust_stats AS (
    SELECT
        AVG(CASE WHEN age BETWEEN 18 AND 85 THEN age END) AS mean_age,
        AVG(CASE WHEN annual_income_eur > 0 THEN annual_income_eur END) AS mean_income,
        AVG(CASE WHEN employment_tenure_years >= 0 THEN employment_tenure_years END) AS mean_tenure,
        AVG(CASE WHEN dti_ratio > 0 AND dti_ratio <= 1.5 THEN dti_ratio END) AS mean_dti,
        AVG(CASE WHEN credit_score BETWEEN 300 AND 850 THEN credit_score END) AS mean_score
    FROM dedup_customers
),
city_emp_income_stats AS (
    SELECT
        clean_city,
        employment_status,
        AVG(annual_income_eur) AS group_mean_income
    FROM dedup_customers
    WHERE annual_income_eur IS NOT NULL AND annual_income_eur > 0
    GROUP BY clean_city, employment_status
),
emp_tenure_stats AS (
    SELECT
        employment_status,
        AVG(employment_tenure_years) AS emp_mean_tenure
    FROM dedup_customers
    WHERE employment_tenure_years IS NOT NULL AND employment_tenure_years >= 0
    GROUP BY employment_status
),
cleaned_customers AS (
    SELECT
        d.customer_id,
        d.full_name,
        CAST(
            ROUND(
                CASE
                    WHEN d.age BETWEEN 18 AND 85 THEN d.age
                    ELSE g.mean_age
                END
            ) AS INTEGER
        ) AS clean_age,
        d.clean_city AS city,
        d.country,
        d.employment_status,
        ROUND(
            MIN(
                CASE
                    WHEN d.employment_tenure_years IS NOT NULL AND d.employment_tenure_years >= 0
                        THEN d.employment_tenure_years
                    ELSE COALESCE(t.emp_mean_tenure, g.mean_tenure)
                END,
                MAX(
                    0.0,
                    CAST(
                        ROUND(
                            CASE
                                WHEN d.age BETWEEN 18 AND 85 THEN d.age
                                ELSE g.mean_age
                            END
                        ) AS REAL
                    ) - 18.0
                )
            ),
            1
        ) AS clean_tenure,
        ROUND(
            CASE
                WHEN d.annual_income_eur IS NOT NULL AND d.annual_income_eur > 0
                    THEN d.annual_income_eur
                ELSE COALESCE(ci.group_mean_income, g.mean_income)
            END,
            2
        ) AS clean_income,
        ROUND(
            CASE
                WHEN d.dti_ratio IS NOT NULL AND d.dti_ratio > 0 AND d.dti_ratio <= 1.5
                    THEN d.dti_ratio
                ELSE g.mean_dti
            END,
            4
        ) AS clean_dti,
        CAST(
            ROUND(
                CASE
                    WHEN d.credit_score IS NOT NULL AND d.credit_score BETWEEN 300 AND 850
                        THEN d.credit_score
                    ELSE g.mean_score
                END
            ) AS INTEGER
        ) AS clean_score,
        d.onboarding_date,
        CASE
            WHEN d.age IS NULL OR d.age NOT BETWEEN 18 AND 85
              OR d.annual_income_eur IS NULL OR d.annual_income_eur <= 0
              OR d.employment_tenure_years IS NULL OR d.employment_tenure_years < 0
              OR d.dti_ratio IS NULL OR d.dti_ratio <= 0 OR d.dti_ratio > 1.5
              OR d.credit_score IS NULL OR d.credit_score NOT BETWEEN 300 AND 850
              OR d.raw_city != d.clean_city
            THEN 1
            ELSE 0
        END AS dq_flag_imputed
    FROM dedup_customers d
    CROSS JOIN global_cust_stats g
    LEFT JOIN city_emp_income_stats ci
        ON d.clean_city = ci.clean_city
       AND d.employment_status = ci.employment_status
    LEFT JOIN emp_tenure_stats t
        ON d.employment_status = t.employment_status
)
INSERT INTO dim_customers (
    customer_id,
    full_name,
    age,
    city,
    country,
    employment_status,
    employment_tenure_years,
    annual_income_eur,
    dti_ratio,
    credit_score,
    onboarding_date,
    dq_flag_imputed
)
SELECT
    customer_id,
    full_name,
    clean_age,
    city,
    country,
    employment_status,
    clean_tenure,
    clean_income,
    clean_dti,
    clean_score,
    onboarding_date,
    dq_flag_imputed
FROM cleaned_customers;

-- -----------------------------------------------------------------------------
-- 2. Clean Fact Table: fact_loans
-- -----------------------------------------------------------------------------
CREATE TABLE fact_loans (
    loan_id                 TEXT PRIMARY KEY,
    customer_id             TEXT NOT NULL,
    origination_date        TEXT NOT NULL,
    loan_purpose            TEXT NOT NULL,
    loan_amount_eur         REAL NOT NULL CHECK (loan_amount_eur > 0.0),
    interest_rate_pct       REAL NOT NULL CHECK (interest_rate_pct > 0.0),
    term_months             INTEGER NOT NULL CHECK (term_months > 0),
    monthly_installment_eur REAL NOT NULL CHECK (monthly_installment_eur > 0.0),
    collateral_status       TEXT NOT NULL,
    collateral_value_eur    REAL NOT NULL CHECK (collateral_value_eur >= 0.0),
    current_balance_eur     REAL NOT NULL CHECK (current_balance_eur >= 0.0),
    default_flag            INTEGER NOT NULL CHECK (default_flag IN (0, 1)),
    dq_flag_imputed         INTEGER NOT NULL CHECK (dq_flag_imputed IN (0, 1)),
    FOREIGN KEY (customer_id) REFERENCES dim_customers(customer_id)
);

WITH ranked_loans AS (
    SELECT
        loan_id,
        customer_id,
        origination_date,
        TRIM(loan_purpose) AS loan_purpose,
        loan_amount_eur,
        interest_rate_pct,
        term_months,
        monthly_installment_eur,
        collateral_status,
        collateral_value_eur,
        current_balance_eur,
        default_flag,
        ROW_NUMBER() OVER (
            PARTITION BY loan_id
            ORDER BY
                (
                    CASE WHEN loan_amount_eur IS NOT NULL AND loan_amount_eur > 0 THEN 1 ELSE 0 END +
                    CASE WHEN interest_rate_pct IS NOT NULL AND interest_rate_pct > 0 THEN 1 ELSE 0 END +
                    CASE WHEN collateral_status IS NOT NULL AND TRIM(collateral_status) != '' THEN 1 ELSE 0 END
                ) DESC,
                rowid ASC
        ) AS rn
    FROM stg_loans
),
dedup_loans AS (
    SELECT *
    FROM ranked_loans
    WHERE rn = 1
),
purpose_loan_stats AS (
    SELECT
        loan_purpose,
        AVG(CASE WHEN loan_amount_eur > 0 THEN loan_amount_eur END) AS purpose_avg_amount,
        AVG(CASE WHEN interest_rate_pct > 0 THEN interest_rate_pct END) AS purpose_avg_rate
    FROM dedup_loans
    GROUP BY loan_purpose
),
global_loan_stats AS (
    SELECT
        AVG(CASE WHEN loan_amount_eur > 0 THEN loan_amount_eur END) AS global_avg_amount,
        AVG(CASE WHEN interest_rate_pct > 0 THEN interest_rate_pct END) AS global_avg_rate
    FROM dedup_loans
)
INSERT INTO fact_loans (
    loan_id,
    customer_id,
    origination_date,
    loan_purpose,
    loan_amount_eur,
    interest_rate_pct,
    term_months,
    monthly_installment_eur,
    collateral_status,
    collateral_value_eur,
    current_balance_eur,
    default_flag,
    dq_flag_imputed
)
SELECT
    l.loan_id,
    l.customer_id,
    l.origination_date,
    l.loan_purpose,
    ROUND(
        CASE
            WHEN l.loan_amount_eur IS NOT NULL AND l.loan_amount_eur > 0
                THEN l.loan_amount_eur
            ELSE MAX(
                COALESCE(l.current_balance_eur, 0.0),
                COALESCE(p.purpose_avg_amount, g.global_avg_amount)
            )
        END,
        2
    ) AS loan_amount_eur,
    ROUND(
        CASE
            WHEN l.interest_rate_pct IS NOT NULL AND l.interest_rate_pct > 0
                THEN l.interest_rate_pct
            ELSE COALESCE(p.purpose_avg_rate, g.global_avg_rate)
        END,
        2
    ) AS interest_rate_pct,
    CAST(l.term_months AS INTEGER) AS term_months,
    ROUND(l.monthly_installment_eur, 2) AS monthly_installment_eur,
    CASE
        WHEN l.collateral_status IS NOT NULL AND TRIM(l.collateral_status) != ''
            THEN TRIM(l.collateral_status)
        WHEN COALESCE(l.collateral_value_eur, 0.0) <= 0.0
            THEN 'Unsecured'
        WHEN l.loan_purpose = 'Mortgage'
            THEN 'Secured - Real Estate'
        WHEN l.loan_purpose = 'Auto'
            THEN 'Secured - Vehicle'
        ELSE 'Secured - Cash/Guarantee'
    END AS collateral_status,
    ROUND(MAX(0.0, COALESCE(l.collateral_value_eur, 0.0)), 2) AS collateral_value_eur,
    ROUND(MAX(0.0, COALESCE(l.current_balance_eur, 0.0)), 2) AS current_balance_eur,
    CAST(l.default_flag AS INTEGER) AS default_flag,
    CASE
        WHEN l.loan_amount_eur IS NULL OR l.loan_amount_eur <= 0
          OR l.interest_rate_pct IS NULL OR l.interest_rate_pct <= 0
          OR l.collateral_status IS NULL OR TRIM(l.collateral_status) = ''
        THEN 1
        ELSE 0
    END AS dq_flag_imputed
FROM dedup_loans l
LEFT JOIN purpose_loan_stats p
    ON l.loan_purpose = p.loan_purpose
CROSS JOIN global_loan_stats g;

-- -----------------------------------------------------------------------------
-- 3. Clean Fact Table: fact_payment_history
-- -----------------------------------------------------------------------------
CREATE TABLE fact_payment_history (
    payment_id              TEXT PRIMARY KEY,
    loan_id                 TEXT NOT NULL,
    customer_id             TEXT NOT NULL,
    billing_month           TEXT NOT NULL,
    scheduled_payment_eur   REAL NOT NULL CHECK (scheduled_payment_eur > 0.0),
    actual_payment_eur      REAL NOT NULL CHECK (actual_payment_eur >= 0.0),
    days_past_due           INTEGER NOT NULL CHECK (days_past_due >= 0),
    credit_utilization_rate REAL NOT NULL CHECK (credit_utilization_rate >= 0.0 AND credit_utilization_rate <= 1.0),
    payment_status          TEXT NOT NULL,
    dq_flag_imputed         INTEGER NOT NULL CHECK (dq_flag_imputed IN (0, 1)),
    FOREIGN KEY (loan_id) REFERENCES fact_loans(loan_id),
    FOREIGN KEY (customer_id) REFERENCES dim_customers(customer_id)
);

WITH ranked_payments AS (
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
        ROW_NUMBER() OVER (
            PARTITION BY loan_id, billing_month
            ORDER BY
                (
                    CASE WHEN actual_payment_eur IS NOT NULL AND actual_payment_eur >= 0 THEN 1 ELSE 0 END +
                    CASE WHEN days_past_due IS NOT NULL AND days_past_due >= 0 THEN 1 ELSE 0 END +
                    CASE WHEN credit_utilization_rate IS NOT NULL AND credit_utilization_rate BETWEEN 0.0 AND 1.0 THEN 1 ELSE 0 END
                ) DESC,
                rowid ASC
        ) AS rn
    FROM stg_payment_history
),
dedup_payments AS (
    SELECT *
    FROM ranked_payments
    WHERE rn = 1
),
loan_util_stats AS (
    SELECT
        loan_id,
        AVG(credit_utilization_rate) AS loan_avg_util
    FROM dedup_payments
    WHERE credit_utilization_rate IS NOT NULL
      AND credit_utilization_rate BETWEEN 0.0 AND 1.0
    GROUP BY loan_id
),
global_pay_stats AS (
    SELECT
        AVG(credit_utilization_rate) AS global_avg_util
    FROM dedup_payments
    WHERE credit_utilization_rate IS NOT NULL
      AND credit_utilization_rate BETWEEN 0.0 AND 1.0
),
cleaned_payments AS (
    SELECT
        p.payment_id,
        p.loan_id,
        p.customer_id,
        p.billing_month,
        ROUND(p.scheduled_payment_eur, 2) AS scheduled_payment_eur,
        CAST(
            CASE
                WHEN p.days_past_due IS NULL OR p.days_past_due < 0 THEN 0
                ELSE p.days_past_due
            END AS INTEGER
        ) AS clean_dpd,
        ROUND(
            MIN(
                1.0,
                MAX(
                    0.0,
                    CASE
                        WHEN p.credit_utilization_rate IS NOT NULL
                         AND p.credit_utilization_rate BETWEEN 0.0 AND 1.0
                            THEN p.credit_utilization_rate
                        ELSE COALESCE(lu.loan_avg_util, gp.global_avg_util)
                    END
                )
            ),
            4
        ) AS clean_util,
        ROUND(
            CASE
                WHEN p.actual_payment_eur IS NOT NULL AND p.actual_payment_eur >= 0
                    THEN p.actual_payment_eur
                WHEN COALESCE(p.days_past_due, 0) >= 90
                    THEN 0.0
                WHEN COALESCE(p.days_past_due, 0) <= 0
                    THEN p.scheduled_payment_eur
                ELSE p.scheduled_payment_eur * 0.5
            END,
            2
        ) AS clean_actual_payment,
        CASE
            WHEN p.actual_payment_eur IS NULL OR p.actual_payment_eur < 0
              OR p.days_past_due IS NULL OR p.days_past_due < 0
              OR p.credit_utilization_rate IS NULL
              OR p.credit_utilization_rate < 0.0
              OR p.credit_utilization_rate > 1.0
            THEN 1
            ELSE 0
        END AS dq_flag_imputed
    FROM dedup_payments p
    LEFT JOIN loan_util_stats lu
        ON p.loan_id = lu.loan_id
    CROSS JOIN global_pay_stats gp
)
INSERT INTO fact_payment_history (
    payment_id,
    loan_id,
    customer_id,
    billing_month,
    scheduled_payment_eur,
    actual_payment_eur,
    days_past_due,
    credit_utilization_rate,
    payment_status,
    dq_flag_imputed
)
SELECT
    payment_id,
    loan_id,
    customer_id,
    billing_month,
    scheduled_payment_eur,
    clean_actual_payment,
    clean_dpd,
    clean_util,
    CASE
        WHEN clean_dpd = 0 THEN 'On Time'
        WHEN clean_dpd <= 30 THEN 'Late (1-30 DPD)'
        WHEN clean_dpd <= 60 THEN 'Delinquent (31-60 DPD)'
        WHEN clean_dpd < 90 THEN 'Severe (61-89 DPD)'
        ELSE 'Default (90+ DPD)'
    END AS payment_status,
    dq_flag_imputed
FROM cleaned_payments;

-- -----------------------------------------------------------------------------
-- 4. Analytical Indexes
-- -----------------------------------------------------------------------------
CREATE INDEX idx_loans_customer ON fact_loans(customer_id);
CREATE INDEX idx_loans_default ON fact_loans(default_flag);
CREATE INDEX idx_loans_purpose ON fact_loans(loan_purpose);
CREATE INDEX idx_payments_loan_month ON fact_payment_history(loan_id, billing_month);
CREATE INDEX idx_payments_customer ON fact_payment_history(customer_id);

-- -----------------------------------------------------------------------------
-- 5. Data Quality Audit Summary Table
-- -----------------------------------------------------------------------------
CREATE TABLE dq_audit_summary (
    table_name          TEXT PRIMARY KEY,
    staging_rows        INTEGER NOT NULL,
    clean_rows          INTEGER NOT NULL,
    duplicates_removed  INTEGER NOT NULL,
    rows_remediated     INTEGER NOT NULL
);

INSERT INTO dq_audit_summary (
    table_name,
    staging_rows,
    clean_rows,
    duplicates_removed,
    rows_remediated
)
SELECT
    'dim_customers',
    (SELECT COUNT(*) FROM stg_customers),
    (SELECT COUNT(*) FROM dim_customers),
    (SELECT COUNT(*) FROM stg_customers) - (SELECT COUNT(*) FROM dim_customers),
    (SELECT SUM(dq_flag_imputed) FROM dim_customers)
UNION ALL
SELECT
    'fact_loans',
    (SELECT COUNT(*) FROM stg_loans),
    (SELECT COUNT(*) FROM fact_loans),
    (SELECT COUNT(*) FROM stg_loans) - (SELECT COUNT(*) FROM fact_loans),
    (SELECT SUM(dq_flag_imputed) FROM fact_loans)
UNION ALL
SELECT
    'fact_payment_history',
    (SELECT COUNT(*) FROM stg_payment_history),
    (SELECT COUNT(*) FROM fact_payment_history),
    (SELECT COUNT(*) FROM stg_payment_history) - (SELECT COUNT(*) FROM fact_payment_history),
    (SELECT SUM(dq_flag_imputed) FROM fact_payment_history);
