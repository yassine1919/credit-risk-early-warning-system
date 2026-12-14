"""SQLite Banking Data Warehouse & Feature Engineering Runner.

Orchestrates the Phase 2 ETL pipeline:
1. Loads raw CSVs (`customers.csv`, `loans.csv`, `payment_history.csv`) into
   SQLite staging tables (`stg_*`).
2. Executes `sql/01_schema_and_cleaning.sql` to deduplicate records, remediate
   NULLs and negative/impossible outliers, standardize city names, enforce
   foreign key / CHECK constraints, and record `dq_audit_summary`.
3. Executes `sql/02_risk_feature_engineering.sql` to compute CTE + Window
   Function behavioral early-warning features (rolling 3m/6m DPD, MoM credit
   utilization velocity, utilization spikes, DSCR, LTI, PTI, Foundation-IRB
   LGD, and EWS Risk Tiers) into `mart_payment_monthly_features`,
   `mart_loan_risk_features`, and `vw_portfolio_risk_summary`.
4. Runs automated data quality, referential integrity, and risk-monotonicity
   assertions and prints an executive verification report.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Dict

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
SQL_DIR = PROJECT_ROOT / "sql"
DB_PATH = PROCESSED_DATA_DIR / "banking_risk.db"

EXPECTED_ROW_COUNTS: Dict[str, int] = {
    "dim_customers": 10_000,
    "fact_loans": 12_500,
    "fact_payment_history": 150_000,
    "mart_payment_monthly_features": 150_000,
    "mart_loan_risk_features": 12_500,
}

EXPECTED_CITIES = {
    "Lisbon",
    "Porto",
    "Braga",
    "Coimbra",
    "Faro",
    "Setúbal",
    "Paris",
    "Madrid",
    "Brussels",
    "Frankfurt",
}


def load_staging_tables(conn: sqlite3.Connection) -> None:
    """Ingest raw CSV datasets into SQLite staging tables."""
    staging_sources = [
        ("stg_customers", RAW_DATA_DIR / "customers.csv"),
        ("stg_loans", RAW_DATA_DIR / "loans.csv"),
        ("stg_payment_history", RAW_DATA_DIR / "payment_history.csv"),
    ]
    for table_name, csv_path in staging_sources:
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing raw dataset: {csv_path}")
        df = pd.read_csv(csv_path, encoding="utf-8")
        df.to_sql(table_name, conn, if_exists="replace", index=False, chunksize=10_000)


def execute_sql_file(conn: sqlite3.Connection, sql_path: Path) -> None:
    """Execute a UTF-8 SQL script file against the SQLite connection."""
    if not sql_path.exists():
        raise FileNotFoundError(f"Missing SQL script: {sql_path}")
    sql_text = sql_path.read_text(encoding="utf-8")
    conn.executescript(sql_text)


def run_verification_checks(conn: sqlite3.Connection) -> None:
    """Assert schema invariants, zero NULLs, canonical cities, and risk monotonicity."""
    # 1. Exact row counts across clean & mart tables
    for table_name, expected in EXPECTED_ROW_COUNTS.items():
        actual = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
        assert actual == expected, (
            f"Row count mismatch for {table_name}: expected {expected:,}, got {actual:,}"
        )

    # 2. Foreign key integrity check
    fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
    assert len(fk_violations) == 0, f"Foreign key violations detected: {fk_violations[:5]}"

    # 3. Zero NULLs in critical cleaned & engineered columns
    null_checks = [
        ("dim_customers", ["age", "city", "annual_income_eur", "dti_ratio", "credit_score"]),
        ("fact_loans", ["loan_amount_eur", "interest_rate_pct", "collateral_status", "current_balance_eur"]),
        ("fact_payment_history", ["actual_payment_eur", "days_past_due", "credit_utilization_rate"]),
        (
            "mart_loan_risk_features",
            [
                "rolling_3m_avg_dpd",
                "rolling_6m_avg_dpd",
                "latest_utilization_velocity",
                "utilization_trend_6m",
                "dscr",
                "ead_eur",
                "estimated_lgd",
                "risk_tier",
            ],
        ),
    ]
    for table_name, cols in null_checks:
        for col in cols:
            null_cnt = conn.execute(
                f"SELECT COUNT(*) FROM {table_name} WHERE {col} IS NULL"
            ).fetchone()[0]
            assert null_cnt == 0, f"Unexpected NULLs in {table_name}.{col}: {null_cnt}"

    # 4. Canonical city standardization check (including diacritic Setúbal)
    cities = {
        row[0]
        for row in conn.execute("SELECT DISTINCT city FROM dim_customers").fetchall()
    }
    assert cities == EXPECTED_CITIES, f"Unexpected city set: {sorted(cities)}"

    # 5. Monotonic default rate across Early-Warning Risk Tiers
    tier_rows = conn.execute(
        """
        SELECT risk_tier, risk_tier_rank, loan_count, observed_default_rate_pct
        FROM vw_portfolio_risk_summary
        ORDER BY risk_tier_rank ASC
        """
    ).fetchall()
    assert len(tier_rows) == 4, f"Expected 4 risk tiers, found {len(tier_rows)}: {tier_rows}"
    rates = [row[3] for row in tier_rows]
    assert rates == sorted(rates) and len(set(rates)) == 4 and rates[0] < rates[-1], (
        f"Risk tier default rates are not strictly monotonic: {tier_rows}"
    )


def print_warehouse_report(conn: sqlite3.Connection, elapsed_sec: float) -> None:
    """Print audit summary, engineered feature stats, and portfolio risk tiers."""
    print("=" * 76)
    print("SQL DATA WAREHOUSE & FEATURE ENGINEERING - PHASE 2 VERIFICATION REPORT")
    print("=" * 76)
    print(f"Database Path : {DB_PATH}")
    print(f"Database Size : {DB_PATH.stat().st_size / (1024 * 1024):.2f} MB")
    print(f"Build Time    : {elapsed_sec:.2f}s")

    audit_df = pd.read_sql_query("SELECT * FROM dq_audit_summary", conn)
    print("\n--- Data Quality Audit Summary ---")
    print(audit_df.to_string(index=False))

    feat_stats = pd.read_sql_query(
        """
        SELECT
            ROUND(AVG(rolling_3m_avg_dpd), 2) AS mean_roll3m_dpd,
            ROUND(MAX(rolling_3m_avg_dpd), 2) AS max_roll3m_dpd,
            ROUND(AVG(rolling_6m_avg_dpd), 2) AS mean_roll6m_dpd,
            ROUND(AVG(latest_utilization_velocity), 4) AS mean_util_vel_1m,
            ROUND(AVG(utilization_trend_6m), 4) AS mean_util_trend_6m,
            ROUND(AVG(dscr), 3) AS mean_dscr,
            ROUND(MIN(dscr), 3) AS min_dscr
        FROM mart_loan_risk_features
        """,
        conn,
    )
    print("\n--- Engineered Behavioral & Basel Feature Summary ---")
    print(feat_stats.to_string(index=False))

    tier_df = pd.read_sql_query("SELECT * FROM vw_portfolio_risk_summary", conn)
    print("\n--- Portfolio Early-Warning Risk Tier Segmentation ---")
    print(tier_df.to_string(index=False))
    print("\nAll automated integrity, hygiene, and risk-monotonicity checks PASSED.")
    print("=" * 76)


def main() -> None:
    """Run full idempotent SQLite warehouse build and verification."""
    start_time = time.perf_counter()
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if DB_PATH.exists():
        DB_PATH.unlink()

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        load_staging_tables(conn)
        execute_sql_file(conn, SQL_DIR / "01_schema_and_cleaning.sql")
        execute_sql_file(conn, SQL_DIR / "02_risk_feature_engineering.sql")
        run_verification_checks(conn)
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.commit()
        elapsed = time.perf_counter() - start_time
        print_warehouse_report(conn, elapsed)


if __name__ == "__main__":
    main()
