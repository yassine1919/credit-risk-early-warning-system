"""Synthetic European Retail & SME Banking Data Generator.

Generates three relational datasets (customers, loans, payment_history) with
realistic financial correlations aligned with Tier-1 European banking standards
(Basel III / EBA credit risk practices) and controlled data hygiene anomalies
for downstream SQL cleaning and early-warning risk modeling.

Core Banking Risk Concepts Embedded:
- DTI (Debt-to-Income Ratio): Monthly debt obligations divided by gross
  monthly income; primary affordability indicator in credit underwriting.
- Credit Score: Ordinal creditworthiness score (300-850) inversely correlated
  with default risk and risk-based interest rate spreads.
- PD (Probability of Default): 12-month likelihood that a borrower triggers a
  Basel default event (90+ Days Past Due or unlikeliness to pay).
- EAD (Exposure at Default): Outstanding principal balance (`current_balance_eur`)
  exposed to potential credit loss at the time of default.
- LGD (Loss Given Default): Share of EAD unrecovered post-default, mitigated by
  collateral coverage (`collateral_status`, `collateral_value_eur`).
- DPD (Days Past Due): Calendar days an installment is overdue; sequential
  escalation (15 -> 30 -> 60 -> 90+ DPD) serves as an early-warning signal.
- Credit Utilization Rate: Fraction of revolving credit limit drawn; rapid
  month-over-month increases ("utilization velocity") signal liquidity stress.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from faker import Faker

RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

CITY_CATALOG = [
    ("Lisbon", "Portugal", 1.18, 0.30),
    ("Porto", "Portugal", 1.06, 0.18),
    ("Braga", "Portugal", 0.94, 0.08),
    ("Coimbra", "Portugal", 0.96, 0.06),
    ("Faro", "Portugal", 0.98, 0.06),
    ("Setúbal", "Portugal", 0.95, 0.06),
    ("Paris", "France", 1.42, 0.09),
    ("Madrid", "Spain", 1.20, 0.07),
    ("Brussels", "Belgium", 1.32, 0.05),
    ("Frankfurt", "Germany", 1.38, 0.05),
]

EMPLOYMENT_STATUSES = [
    ("Salaried", 1.00, -0.15, 0.54),
    ("Civil Servant", 1.04, -0.45, 0.14),
    ("Self-Employed", 1.12, 0.38, 0.14),
    ("Contract", 0.86, 0.52, 0.10),
    ("Retired", 0.72, -0.05, 0.08),
]

LOAN_PURPOSES = {
    "Mortgage": {
        "prob": 0.22,
        "amount_mult": 4.2,
        "amount_floor": 75_000.0,
        "amount_cap": 480_000.0,
        "terms": [180, 240, 300, 360],
        "base_spread": 2.9,
        "log_odds_adj": -0.55,
        "collateral_probs": [0.92, 0.00, 0.05, 0.03],
    },
    "Auto": {
        "prob": 0.16,
        "amount_mult": 0.62,
        "amount_floor": 8_000.0,
        "amount_cap": 65_000.0,
        "terms": [36, 48, 60, 72],
        "base_spread": 5.2,
        "log_odds_adj": -0.10,
        "collateral_probs": [0.00, 0.85, 0.05, 0.10],
    },
    "Personal": {
        "prob": 0.22,
        "amount_mult": 0.42,
        "amount_floor": 2_500.0,
        "amount_cap": 40_000.0,
        "terms": [24, 36, 48, 60],
        "base_spread": 7.8,
        "log_odds_adj": 0.28,
        "collateral_probs": [0.00, 0.00, 0.12, 0.88],
    },
    "Debt Consolidation": {
        "prob": 0.14,
        "amount_mult": 0.58,
        "amount_floor": 5_000.0,
        "amount_cap": 55_000.0,
        "terms": [36, 48, 60, 72],
        "base_spread": 8.4,
        "log_odds_adj": 0.55,
        "collateral_probs": [0.05, 0.05, 0.15, 0.75],
    },
    "SME Working Capital": {
        "prob": 0.11,
        "amount_mult": 1.35,
        "amount_floor": 12_000.0,
        "amount_cap": 180_000.0,
        "terms": [24, 36, 48, 60],
        "base_spread": 6.4,
        "log_odds_adj": 0.35,
        "collateral_probs": [0.20, 0.10, 0.38, 0.32],
    },
    "Home Improvement": {
        "prob": 0.09,
        "amount_mult": 0.55,
        "amount_floor": 5_000.0,
        "amount_cap": 60_000.0,
        "terms": [24, 36, 48, 60, 84],
        "base_spread": 5.8,
        "log_odds_adj": -0.05,
        "collateral_probs": [0.35, 0.00, 0.15, 0.50],
    },
    "Education": {
        "prob": 0.06,
        "amount_mult": 0.40,
        "amount_floor": 3_000.0,
        "amount_cap": 35_000.0,
        "terms": [24, 36, 48, 60],
        "base_spread": 4.6,
        "log_odds_adj": -0.15,
        "collateral_probs": [0.00, 0.00, 0.30, 0.70],
    },
}

COLLATERAL_TYPES = [
    "Secured - Real Estate",
    "Secured - Vehicle",
    "Secured - Cash/Guarantee",
    "Unsecured",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid function."""
    x_clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def generate_customers(
    n_customers: int = 10_000,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Generate synthetic European retail and SME banking customers.

    Models realistic correlations between age, employment tenure, location,
    annual income (EUR), Debt-to-Income (DTI) ratio, and credit score.
    """
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)

    fake_pt = Faker("pt_PT")
    fake_en = Faker("en_GB")
    Faker.seed(RANDOM_SEED)

    city_names = [c[0] for c in CITY_CATALOG]
    city_countries = {c[0]: c[1] for c in CITY_CATALOG}
    city_income_mult = {c[0]: c[2] for c in CITY_CATALOG}
    city_probs = np.array([c[3] for c in CITY_CATALOG])
    city_probs = city_probs / city_probs.sum()

    cities = rng.choice(city_names, size=n_customers, p=city_probs)
    countries = np.array([city_countries[c] for c in cities])
    city_mult = np.array([city_income_mult[c] for c in cities])

    # Generate culturally realistic names aligned with Portugal vs broader EU hubs
    full_names = [
        fake_pt.name() if country == "Portugal" else fake_en.name()
        for country in countries
    ]

    emp_labels = [e[0] for e in EMPLOYMENT_STATUSES]
    emp_income_mult = {e[0]: e[1] for e in EMPLOYMENT_STATUSES}
    emp_probs = np.array([e[3] for e in EMPLOYMENT_STATUSES])
    emp_probs = emp_probs / emp_probs.sum()
    employment_status = rng.choice(emp_labels, size=n_customers, p=emp_probs)

    # Age distribution varies realistically for retirees vs active workforce
    age = np.where(
        employment_status == "Retired",
        rng.integers(62, 76, size=n_customers),
        np.clip(rng.normal(loc=41.5, scale=11.0, size=n_customers), 21, 67).astype(int),
    )

    # Employment tenure bounded by working age (age - 18)
    max_tenure = np.maximum(0, age - 18)
    raw_tenure = rng.gamma(shape=2.6, scale=3.2, size=n_customers)
    raw_tenure = np.where(
        employment_status == "Civil Servant",
        raw_tenure * 1.35,
        np.where(employment_status == "Contract", raw_tenure * 0.45, raw_tenure),
    )
    employment_tenure_years = np.round(np.minimum(raw_tenure, max_tenure), 1)

    # Annual gross income in EUR (log-normal base scaled by city, career stage, tenure)
    emp_mult = np.array([emp_income_mult[s] for s in employment_status])
    age_curve = 1.0 + 0.015 * np.minimum(age - 21, 28)
    tenure_boost = 1.0 + 0.014 * np.minimum(employment_tenure_years, 25)
    base_income = rng.lognormal(mean=np.log(29_500.0), sigma=0.44, size=n_customers)
    annual_income_eur = np.round(
        np.clip(base_income * city_mult * emp_mult * age_curve * tenure_boost, 12_000.0, 260_000.0),
        2,
    )

    # Debt-to-Income (DTI): higher income cohorts tend to carry slightly lower DTI on average
    income_z = (np.log(annual_income_eur) - np.log(36_000.0)) / 0.50
    dti_raw = 0.34 - 0.065 * income_z + rng.normal(0.0, 0.115, size=n_customers)
    dti_raw = np.where(employment_status == "Self-Employed", dti_raw + 0.03, dti_raw)
    dti_ratio = np.round(np.clip(dti_raw, 0.08, 0.72), 4)

    # Credit Score (300-850): positively linked to income & tenure, negatively to DTI
    score_latent = (
        695.0
        + 28.0 * income_z
        + 3.2 * np.minimum(employment_tenure_years, 20)
        - 260.0 * (dti_ratio - 0.30)
        + np.where(employment_status == "Civil Servant", 20.0, 0.0)
        + np.where(employment_status == "Contract", -22.0, 0.0)
        + rng.normal(0.0, 48.0, size=n_customers)
    )
    credit_score = np.round(np.clip(score_latent, 300.0, 850.0)).astype(int)

    # Onboarding date between 2016-01-01 and 2025-10-01
    start_ts = np.datetime64("2016-01-01")
    end_ts = np.datetime64("2025-10-01")
    span_days = int((end_ts - start_ts).astype("timedelta64[D]").astype(int))
    onboarding_offsets = rng.integers(0, span_days, size=n_customers)
    onboarding_dates = pd.to_datetime(start_ts) + pd.to_timedelta(onboarding_offsets, unit="D")

    customers_df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:06d}" for i in range(1, n_customers + 1)],
            "full_name": full_names,
            "age": age,
            "city": cities,
            "country": countries,
            "employment_status": employment_status,
            "employment_tenure_years": employment_tenure_years,
            "annual_income_eur": annual_income_eur,
            "dti_ratio": dti_ratio,
            "credit_score": credit_score,
            "onboarding_date": onboarding_dates.strftime("%Y-%m-%d"),
        }
    )
    return customers_df


def generate_loans(
    customers_df: pd.DataFrame,
    n_loans: int = 12_500,
    rng: np.random.Generator | None = None,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Generate synthetic loan facilities linked to customers.

    Simulates risk-based interest pricing, collateralization, amortizing
    monthly installments, remaining Exposure at Default (current_balance_eur),
    and a calibrated Basel-aligned default_flag (0/1).

    Returns:
        Tuple of (loans_df, latent_pd) where latent_pd is an internal array
        used only to drive correlated payment behavior downstream.
    """
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)

    n_customers = len(customers_df)
    # Every customer gets at least 1 loan, remaining loans sampled with slight skew
    base_idx = np.arange(n_customers)
    extra_idx = rng.integers(0, n_customers, size=max(0, n_loans - n_customers))
    cust_idx = np.concatenate([base_idx, extra_idx])
    rng.shuffle(cust_idx)
    cust_idx = cust_idx[:n_loans]

    sampled_cust = customers_df.iloc[cust_idx].reset_index(drop=True)

    purpose_names = list(LOAN_PURPOSES.keys())
    purpose_probs = np.array([LOAN_PURPOSES[p]["prob"] for p in purpose_names])
    purpose_probs = purpose_probs / purpose_probs.sum()
    loan_purpose = rng.choice(purpose_names, size=n_loans, p=purpose_probs)

    loan_amount_eur = np.zeros(n_loans, dtype=float)
    term_months = np.zeros(n_loans, dtype=int)
    collateral_status = np.empty(n_loans, dtype=object)
    purpose_spread = np.zeros(n_loans, dtype=float)
    purpose_risk_adj = np.zeros(n_loans, dtype=float)

    for purpose, cfg in LOAN_PURPOSES.items():
        mask = loan_purpose == purpose
        count = int(mask.sum())
        if count == 0:
            continue
        inc = sampled_cust.loc[mask, "annual_income_eur"].to_numpy()
        noise = rng.lognormal(mean=0.0, sigma=0.28, size=count)
        amt = np.clip(inc * cfg["amount_mult"] * noise, cfg["amount_floor"], cfg["amount_cap"])
        loan_amount_eur[mask] = np.round(amt, 2)
        term_months[mask] = rng.choice(cfg["terms"], size=count)
        collateral_status[mask] = rng.choice(
            COLLATERAL_TYPES, size=count, p=cfg["collateral_probs"]
        )
        purpose_spread[mask] = cfg["base_spread"]
        purpose_risk_adj[mask] = cfg["log_odds_adj"]

    # Collateral valuation (LGD mitigation)
    collateral_value_eur = np.zeros(n_loans, dtype=float)
    re_mask = collateral_status == "Secured - Real Estate"
    veh_mask = collateral_status == "Secured - Vehicle"
    cash_mask = collateral_status == "Secured - Cash/Guarantee"
    collateral_value_eur[re_mask] = np.round(
        loan_amount_eur[re_mask] * rng.uniform(1.10, 1.55, size=int(re_mask.sum())), 2
    )
    collateral_value_eur[veh_mask] = np.round(
        loan_amount_eur[veh_mask] * rng.uniform(0.85, 1.25, size=int(veh_mask.sum())), 2
    )
    collateral_value_eur[cash_mask] = np.round(
        loan_amount_eur[cash_mask] * rng.uniform(0.50, 1.00, size=int(cash_mask.sum())), 2
    )

    # Risk-based interest rate pricing (higher credit score & collateral -> lower rate)
    credit_scores = sampled_cust["credit_score"].to_numpy(dtype=float)
    dti = sampled_cust["dti_ratio"].to_numpy(dtype=float)
    annual_inc = sampled_cust["annual_income_eur"].to_numpy(dtype=float)

    collateral_rate_adj = np.where(
        collateral_status == "Secured - Real Estate",
        -0.8,
        np.where(
            collateral_status == "Secured - Vehicle",
            -0.3,
            np.where(collateral_status == "Secured - Cash/Guarantee", -0.5, 0.9),
        ),
    )
    score_spread = np.clip((720.0 - credit_scores) / 42.0, -1.2, 6.5)
    dti_spread = np.maximum(0.0, (dti - 0.35) * 4.5)
    raw_rate = purpose_spread + collateral_rate_adj + score_spread + dti_spread + rng.normal(
        0.0, 0.65, size=n_loans
    )
    interest_rate_pct = np.round(np.clip(raw_rate, 2.10, 21.50), 2)

    # Exact amortizing monthly installment formula
    monthly_rate = (interest_rate_pct / 100.0) / 12.0
    factor = np.power(1.0 + monthly_rate, term_months)
    monthly_installment_eur = np.round(
        loan_amount_eur * (monthly_rate * factor) / (factor - 1.0), 2
    )

    # Origination dates between 2022-01-01 and 2025-11-15
    orig_start = np.datetime64("2022-01-01")
    orig_end = np.datetime64("2025-11-15")
    orig_span = int((orig_end - orig_start).astype("timedelta64[D]").astype(int))
    orig_offsets = rng.integers(0, orig_span, size=n_loans)
    origination_dates = pd.to_datetime(orig_start) + pd.to_timedelta(orig_offsets, unit="D")

    # Remaining principal balance as EAD proxy (months elapsed relative to 2026-11-30)
    ref_date = pd.Timestamp("2026-11-30")
    months_elapsed = np.clip(
        (ref_date - origination_dates).days.to_numpy() / 30.4375,
        1.0,
        term_months - 1.0,
    )
    elapsed_factor = np.power(1.0 + monthly_rate, months_elapsed)
    remaining_balance = loan_amount_eur * (factor - elapsed_factor) / (factor - 1.0)
    current_balance_eur = np.round(
        np.clip(remaining_balance, 0.08 * loan_amount_eur, loan_amount_eur), 2
    )

    # Calibrated latent PD model targeting ~9.5%-11.5% default rate with strong risk separation
    pti_ratio = (monthly_installment_eur * 12.0) / np.maximum(annual_inc, 1.0)
    emp_risk_map = {e[0]: e[2] for e in EMPLOYMENT_STATUSES}
    emp_adj = sampled_cust["employment_status"].map(emp_risk_map).to_numpy(dtype=float)
    coll_adj = np.where(
        collateral_status == "Unsecured",
        0.48,
        np.where(collateral_status == "Secured - Real Estate", -0.45, -0.12),
    )

    log_odds = (
        -2.30
        + 4.65 * (dti - 0.34)
        - 0.0155 * (credit_scores - 650.0)
        + 1.65 * np.maximum(0.0, pti_ratio - 0.22)
        + 0.075 * (interest_rate_pct - 6.0)
        + purpose_risk_adj
        + emp_adj
        + coll_adj
        + rng.normal(0.0, 0.35, size=n_loans)
    )
    latent_pd = _sigmoid(log_odds)
    default_flag = (rng.random(size=n_loans) < latent_pd).astype(int)

    loans_df = pd.DataFrame(
        {
            "loan_id": [f"LOAN-{i:06d}" for i in range(1, n_loans + 1)],
            "customer_id": sampled_cust["customer_id"].to_numpy(),
            "origination_date": origination_dates.strftime("%Y-%m-%d"),
            "loan_purpose": loan_purpose,
            "loan_amount_eur": loan_amount_eur,
            "interest_rate_pct": interest_rate_pct,
            "term_months": term_months,
            "monthly_installment_eur": monthly_installment_eur,
            "collateral_status": collateral_status,
            "collateral_value_eur": collateral_value_eur,
            "current_balance_eur": current_balance_eur,
            "default_flag": default_flag,
        }
    )
    return loans_df, latent_pd


def generate_payment_history(
    loans_df: pd.DataFrame,
    latent_pd: np.ndarray,
    n_months: int = 12,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Generate 12-month vectorized installment & behavioral payment history.

    Defaulting loans exhibit realistic early-warning deterioration over the
    final 3-6 billing cycles (rising Days Past Due and accelerating Credit
    Utilization Rate) to support rolling window and velocity features.
    """
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)

    n_loans = len(loans_df)
    total_rows = n_loans * n_months

    billing_months = pd.date_range(end="2026-11-01", periods=n_months, freq="MS").strftime(
        "%Y-%m-%d"
    )

    loan_ids = np.repeat(loans_df["loan_id"].to_numpy(), n_months)
    cust_ids = np.repeat(loans_df["customer_id"].to_numpy(), n_months)
    sched_pay = np.repeat(loans_df["monthly_installment_eur"].to_numpy(), n_months)
    defaults = np.repeat(loans_df["default_flag"].to_numpy(), n_months)
    pd_rep = np.repeat(latent_pd, n_months)
    month_idx = np.tile(np.arange(n_months), n_loans)  # 0 (oldest) -> 11 (latest)

    # Time progression factor: 0.0 early in window -> 1.0 in final months
    progression = np.maximum(0.0, (month_idx - 4.0) / max(1.0, n_months - 5.0))

    # Credit utilization rate: performing borrowers stay moderate; defaulters spike late
    base_util = np.clip(0.22 + 0.45 * pd_rep + rng.normal(0.0, 0.08, size=total_rows), 0.05, 0.92)
    def_util_drift = np.where(
        defaults == 1,
        0.12 + 0.34 * progression + rng.normal(0.0, 0.05, size=total_rows),
        rng.normal(0.0, 0.03, size=total_rows),
    )
    credit_utilization_rate = np.round(np.clip(base_util + def_util_drift, 0.02, 0.99), 4)

    # Days Past Due (DPD): mostly 0 for performing, escalating 15 -> 35 -> 65 -> 90+ for defaulters
    dpd = np.zeros(total_rows, dtype=int)

    # Performing loans: occasional minor 1-18 day late payments (~4%)
    perf_mask = defaults == 0
    perf_late = perf_mask & (rng.random(size=total_rows) < (0.025 + 0.08 * pd_rep))
    dpd[perf_late] = rng.integers(1, 22, size=int(perf_late.sum()))

    # Defaulting loans: progressive delinquency ramp in months 6..11
    def_mask = defaults == 1
    def_early_mask = def_mask & (month_idx < 6)
    early_late = def_early_mask & (rng.random(size=total_rows) < 0.22)
    dpd[early_late] = rng.integers(5, 25, size=int(early_late.sum()))

    def_late_mask = def_mask & (month_idx >= 6)
    # Escalating expected DPD across months 6..11
    expected_dpd = np.where(
        month_idx == 6,
        10.0,
        np.where(
            month_idx == 7,
            22.0,
            np.where(
                month_idx == 8,
                38.0,
                np.where(month_idx == 9, 58.0, np.where(month_idx == 10, 78.0, 98.0)),
            ),
        ),
    )
    noisy_dpd = np.clip(
        expected_dpd + rng.normal(0.0, 14.0, size=total_rows), 0.0, 150.0
    ).astype(int)
    # 88% chance of delinquency in late pre-default window
    late_delinq = def_late_mask & (rng.random(size=total_rows) < 0.88)
    dpd[late_delinq] = noisy_dpd[late_delinq]

    # Actual payment behavior linked to DPD severity
    pay_ratio = np.ones(total_rows, dtype=float)
    partial_mask = (dpd > 0) & (dpd <= 45)
    severe_mask = (dpd > 45) & (dpd < 90)
    missed_mask = dpd >= 90

    pay_ratio[partial_mask] = rng.uniform(0.55, 0.95, size=int(partial_mask.sum()))
    pay_ratio[severe_mask] = rng.uniform(0.05, 0.55, size=int(severe_mask.sum()))
    pay_ratio[missed_mask] = 0.0

    actual_payment_eur = np.round(sched_pay * pay_ratio, 2)

    payment_status = np.where(
        dpd == 0,
        "On Time",
        np.where(
            dpd <= 30,
            "Late (1-30 DPD)",
            np.where(
                dpd <= 60,
                "Delinquent (31-60 DPD)",
                np.where(dpd < 90, "Severe (61-89 DPD)", "Default (90+ DPD)"),
            ),
        ),
    )

    payments_df = pd.DataFrame(
        {
            "payment_id": [f"PAY-{i:07d}" for i in range(1, total_rows + 1)],
            "loan_id": loan_ids,
            "customer_id": cust_ids,
            "billing_month": np.tile(billing_months, n_loans),
            "scheduled_payment_eur": sched_pay,
            "actual_payment_eur": actual_payment_eur,
            "days_past_due": dpd,
            "credit_utilization_rate": credit_utilization_rate,
            "payment_status": payment_status,
        }
    )
    return payments_df


def inject_anomalies(
    customers_df: pd.DataFrame,
    loans_df: pd.DataFrame,
    payments_df: pd.DataFrame,
    rng: np.random.Generator | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    """Inject controlled data hygiene anomalies for Phase 2 SQL cleaning.

    Injects exact duplicate rows, missing/NULL values, impossible/negative
    numeric outliers, and inconsistent string casing/whitespace.
    """
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED + 1)

    cust = customers_df.copy()
    loans = loans_df.copy()
    pay = payments_df.copy()
    audit: Dict[str, int] = {}

    # 1. Missing values (NULLs)
    cust_null_inc = rng.choice(cust.index, size=int(0.015 * len(cust)), replace=False)
    cust.loc[cust_null_inc, "annual_income_eur"] = np.nan

    cust_null_score = rng.choice(cust.index, size=int(0.012 * len(cust)), replace=False)
    cust.loc[cust_null_score, "credit_score"] = np.nan

    cust_null_tenure = rng.choice(cust.index, size=int(0.015 * len(cust)), replace=False)
    cust.loc[cust_null_tenure, "employment_tenure_years"] = np.nan

    cust_null_dti = rng.choice(cust.index, size=int(0.010 * len(cust)), replace=False)
    cust.loc[cust_null_dti, "dti_ratio"] = np.nan

    loan_null_rate = rng.choice(loans.index, size=int(0.012 * len(loans)), replace=False)
    loans.loc[loan_null_rate, "interest_rate_pct"] = np.nan

    loan_null_coll = rng.choice(loans.index, size=int(0.010 * len(loans)), replace=False)
    loans.loc[loan_null_coll, "collateral_status"] = np.nan

    pay_null_util = rng.choice(pay.index, size=int(0.012 * len(pay)), replace=False)
    pay.loc[pay_null_util, "credit_utilization_rate"] = np.nan

    pay_null_actual = rng.choice(pay.index, size=int(0.010 * len(pay)), replace=False)
    pay.loc[pay_null_actual, "actual_payment_eur"] = np.nan

    audit["nulls_injected_customers"] = int(
        len(cust_null_inc) + len(cust_null_score) + len(cust_null_tenure) + len(cust_null_dti)
    )
    audit["nulls_injected_loans"] = int(len(loan_null_rate) + len(loan_null_coll))
    audit["nulls_injected_payments"] = int(len(pay_null_util) + len(pay_null_actual))

    # 2. Negative and impossible outliers
    n_cust_out = 45
    out_idx = rng.choice(cust.index, size=n_cust_out * 4, replace=False)
    cust.loc[out_idx[:n_cust_out], "annual_income_eur"] = -rng.uniform(
        1_000, 35_000, size=n_cust_out
    ).round(2)
    cust.loc[out_idx[n_cust_out : 2 * n_cust_out], "age"] = rng.choice(
        [-5, -1, 145, 199], size=n_cust_out
    )
    cust.loc[out_idx[2 * n_cust_out : 3 * n_cust_out], "credit_score"] = rng.choice(
        [120, 210, 940, 1100], size=n_cust_out
    )
    cust.loc[out_idx[3 * n_cust_out :], "dti_ratio"] = rng.choice(
        [-0.25, -0.08, 3.10, 4.80], size=n_cust_out
    )
    audit["outliers_injected_customers"] = int(n_cust_out * 4)

    n_loan_out = 40
    l_out_idx = rng.choice(loans.index, size=n_loan_out * 2, replace=False)
    loans.loc[l_out_idx[:n_loan_out], "loan_amount_eur"] = -rng.uniform(
        1_000, 25_000, size=n_loan_out
    ).round(2)
    loans.loc[l_out_idx[n_loan_out:], "interest_rate_pct"] = -rng.uniform(
        0.5, 6.0, size=n_loan_out
    ).round(2)
    audit["outliers_injected_loans"] = int(n_loan_out * 2)

    n_pay_out = 180
    p_out_idx = rng.choice(pay.index, size=n_pay_out * 2, replace=False)
    pay.loc[p_out_idx[:n_pay_out], "days_past_due"] = -rng.integers(1, 30, size=n_pay_out)
    pay.loc[p_out_idx[n_pay_out:], "credit_utilization_rate"] = rng.choice(
        [-0.18, -0.05, 1.85, 2.40], size=n_pay_out
    )
    audit["outliers_injected_payments"] = int(n_pay_out * 2)

    # 3. Text casing & whitespace noise in city column
    city_noise_idx = rng.choice(cust.index, size=int(0.01 * len(cust)), replace=False)
    half = len(city_noise_idx) // 2
    cust.loc[city_noise_idx[:half], "city"] = (
        " " + cust.loc[city_noise_idx[:half], "city"].str.lower() + " "
    )
    cust.loc[city_noise_idx[half:], "city"] = cust.loc[city_noise_idx[half:], "city"].str.upper()
    audit["city_casing_whitespace_noise"] = int(len(city_noise_idx))

    # 4. Exact duplicate rows appended
    dup_cust = cust.sample(n=int(0.01 * len(cust)), random_state=RANDOM_SEED)
    dup_loans = loans.sample(n=int(0.01 * len(loans)), random_state=RANDOM_SEED)
    dup_pay = pay.sample(n=int(0.005 * len(pay)), random_state=RANDOM_SEED)

    audit["duplicates_injected_customers"] = int(len(dup_cust))
    audit["duplicates_injected_loans"] = int(len(dup_loans))
    audit["duplicates_injected_payments"] = int(len(dup_pay))

    cust = pd.concat([cust, dup_cust], ignore_index=True)
    loans = pd.concat([loans, dup_loans], ignore_index=True)
    pay = pd.concat([pay, dup_pay], ignore_index=True)

    return cust, loans, pay, audit


def print_verification_report(
    clean_customers: pd.DataFrame,
    clean_loans: pd.DataFrame,
    clean_payments: pd.DataFrame,
    raw_customers: pd.DataFrame,
    raw_loans: pd.DataFrame,
    raw_payments: pd.DataFrame,
    audit: Dict[str, int],
) -> None:
    """Print dataset sizes, anomaly audit counts, and financial sanity checks."""
    print("=" * 72)
    print("BANKING RISK DATA GENERATION - PHASE 1 VERIFICATION REPORT")
    print("=" * 72)

    for name, df, filename in [
        ("customers", raw_customers, "customers.csv"),
        ("loans", raw_loans, "loans.csv"),
        ("payment_history", raw_payments, "payment_history.csv"),
    ]:
        size_mb = (RAW_DATA_DIR / filename).stat().st_size / (1024 * 1024)
        print(
            f"[{name:15s}] rows={len(df):>8,} | cols={df.shape[1]:>2d} | "
            f"file={filename} ({size_mb:.2f} MB)"
        )

    print("\n--- Injected Data Hygiene Anomalies (for Phase 2 SQL Cleaning) ---")
    for key, val in audit.items():
        print(f"  {key:35s}: {val:,}")

    # Financial correlation checks on pre-anomaly clean data
    merged = clean_loans.merge(
        clean_customers[["customer_id", "dti_ratio", "credit_score", "annual_income_eur"]],
        on="customer_id",
        how="left",
    )
    overall_pd = merged["default_flag"].mean() * 100
    dti_high_pd = merged.loc[merged["dti_ratio"] > 0.45, "default_flag"].mean() * 100
    dti_low_pd = merged.loc[merged["dti_ratio"] <= 0.30, "default_flag"].mean() * 100
    cs_low_pd = merged.loc[merged["credit_score"] < 600, "default_flag"].mean() * 100
    cs_high_pd = merged.loc[merged["credit_score"] >= 720, "default_flag"].mean() * 100

    pay_merged = clean_payments.merge(
        clean_loans[["loan_id", "default_flag"]], on="loan_id", how="left"
    )
    dpd_def = pay_merged.loc[pay_merged["default_flag"] == 1, "days_past_due"].mean()
    dpd_perf = pay_merged.loc[pay_merged["default_flag"] == 0, "days_past_due"].mean()
    util_def = pay_merged.loc[pay_merged["default_flag"] == 1, "credit_utilization_rate"].mean()
    util_perf = pay_merged.loc[pay_merged["default_flag"] == 0, "credit_utilization_rate"].mean()

    print("\n--- Financial Risk Correlation Sanity Checks (Clean Baseline) ---")
    print(f"  Portfolio Default Rate (PD)        : {overall_pd:.2f}%")
    print(f"  Default Rate | DTI > 0.45          : {dti_high_pd:.2f}%")
    print(f"  Default Rate | DTI <= 0.30         : {dti_low_pd:.2f}%")
    print(f"  Default Rate | Credit Score < 600  : {cs_low_pd:.2f}%")
    print(f"  Default Rate | Credit Score >= 720 : {cs_high_pd:.2f}%")
    print(f"  Mean DPD     | Default vs Perform  : {dpd_def:.2f} vs {dpd_perf:.2f} days")
    print(f"  Mean Util    | Default vs Perform  : {util_def:.2%} vs {util_perf:.2%}")
    print(
        f"  Total Portfolio EAD (Clean Loans)  : EUR {clean_loans['current_balance_eur'].sum():,.2f}"
    )
    print("=" * 72)


def main() -> None:
    """Orchestrate generation, anomaly injection, CSV export, and reporting."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)

    clean_customers = generate_customers(n_customers=10_000, rng=rng)
    clean_loans, latent_pd = generate_loans(clean_customers, n_loans=12_500, rng=rng)
    clean_payments = generate_payment_history(clean_loans, latent_pd, n_months=12, rng=rng)

    raw_customers, raw_loans, raw_payments, audit = inject_anomalies(
        clean_customers, clean_loans, clean_payments, rng=rng
    )

    raw_customers.to_csv(RAW_DATA_DIR / "customers.csv", index=False)
    raw_loans.to_csv(RAW_DATA_DIR / "loans.csv", index=False)
    raw_payments.to_csv(RAW_DATA_DIR / "payment_history.csv", index=False)

    print_verification_report(
        clean_customers,
        clean_loans,
        clean_payments,
        raw_customers,
        raw_loans,
        raw_payments,
        audit,
    )


if __name__ == "__main__":
    main()
