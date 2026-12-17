"""Power BI Star Schema & Executive BI Export Script.

Joins the cleaned Basel-aligned risk mart (`mart_loan_risk_features`) with
the Champion ML PD predictions (`mart_loan_predictions`) from
`data/processed/banking_risk.db` and exports a BI-ready dataset to
`data/processed/powerbi_star_schema.csv` (UTF-8 with BOM for seamless
Windows Power BI Desktop rendering of EUR symbols and diacritics).

Includes explicit Power BI sort-order keys (`income_bracket_sort`,
`dti_tier_sort`, `credit_score_band_sort`, `model_risk_tier_rank`),
calendar origination dimensions, IFRS 9 staging labels, and realized loss.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "banking_risk.db"
EXPORT_PATH = PROJECT_ROOT / "data" / "processed" / "powerbi_star_schema.csv"


def export_powerbi_dataset(
    db_path: Path = DB_PATH,
    export_path: Path = EXPORT_PATH,
) -> pd.DataFrame:
    """Build and export the Power BI-ready analytical dataset from SQLite."""
    if not db_path.exists():
        raise FileNotFoundError(
            f"Warehouse database not found at {db_path}. Run build_warehouse.py & train_risk_model.py first."
        )

    query = """
    SELECT
        f.*,
        p.predicted_pd,
        p.model_expected_loss_eur,
        p.alert_flag,
        p.model_risk_tier
    FROM mart_loan_risk_features f
    INNER JOIN mart_loan_predictions p
        ON f.loan_id = p.loan_id
    ORDER BY f.loan_id ASC
    """
    uri = f"file:{quote(db_path.resolve().as_posix(), safe='/:')}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        df = pd.read_sql_query(query, conn)

    # Calendar origination helpers for Dim_Date
    orig_dt = pd.to_datetime(df["origination_date"])
    df["origination_year"] = orig_dt.dt.year.astype(int)
    df["origination_quarter"] = (
        orig_dt.dt.year.astype(str) + "-Q" + orig_dt.dt.quarter.astype(str)
    )

    # Age Band
    df["age_band"] = pd.cut(
        df["age"],
        bins=[0, 30, 45, 60, 120],
        labels=["21–30", "31–45", "46–60", "61+"],
        right=True,
    ).astype(str)

    # Income Bracket + explicit sort key
    income_labels = ["< €25k", "€25k–€40k", "€40k–€60k", "€60k–€90k", "€90k+"]
    df["income_bracket"] = pd.cut(
        df["annual_income_eur"],
        bins=[0.0, 25_000.0, 40_000.0, 60_000.0, 90_000.0, np.inf],
        labels=income_labels,
        right=False,
    ).astype(str)
    df["income_bracket_sort"] = df["income_bracket"].map(
        {lbl: i + 1 for i, lbl in enumerate(income_labels)}
    )

    # DTI Tier + explicit sort key
    dti_labels = [
        "Low (<25%)",
        "Moderate (25–35%)",
        "Elevated (35–45%)",
        "High (45–55%)",
        "Critical (>55%)",
    ]
    df["dti_tier"] = pd.cut(
        df["dti_ratio"],
        bins=[0.0, 0.25, 0.35, 0.45, 0.55, np.inf],
        labels=dti_labels,
        right=False,
    ).astype(str)
    df["dti_tier_sort"] = df["dti_tier"].map(
        {lbl: i + 1 for i, lbl in enumerate(dti_labels)}
    )

    # Credit Score Band + explicit sort key
    score_labels = [
        "Subprime (<580)",
        "Near-Prime (580–659)",
        "Prime (660–739)",
        "Super-Prime (740+)",
    ]
    df["credit_score_band"] = pd.cut(
        df["credit_score"],
        bins=[0, 580, 660, 740, 900],
        labels=score_labels,
        right=False,
    ).astype(str)
    df["credit_score_band_sort"] = df["credit_score_band"].map(
        {lbl: i + 1 for i, lbl in enumerate(score_labels)}
    )

    # Model Risk Tier sort rank
    df["model_risk_tier_rank"] = df["model_risk_tier"].map(
        {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}
    )

    # Indicative IFRS 9 Stage
    df["ifrs9_stage"] = np.where(
        df["predicted_pd"] >= 0.25,
        "Stage 3",
        np.where(df["predicted_pd"] >= 0.07, "Stage 2", "Stage 1"),
    )

    # Realized credit loss (EUR)
    df["realized_loss_eur"] = np.round(
        df["default_flag"] * df["estimated_lgd"] * df["ead_eur"], 2
    )

    # Verification assertions
    assert len(df) == 12_500, f"Expected 12,500 rows, got {len(df)}"
    assert int(df["default_flag"].sum()) == 1_213, (
        f"Expected 1,213 defaults, got {df['default_flag'].sum()}"
    )
    null_cols = df.columns[df.isna().any()].tolist()
    assert not null_cols, f"Unexpected NULLs found in Power BI export columns: {null_cols}"

    export_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(export_path, index=False, encoding="utf-8-sig")
    return df


def main() -> None:
    """Run Power BI export and print verification metrics."""
    df = export_powerbi_dataset()
    size_mb = EXPORT_PATH.stat().st_size / (1024 * 1024)
    total_principal = df["loan_amount_eur"].sum()
    total_ead = df["ead_eur"].sum()
    total_el = df["model_expected_loss_eur"].sum()
    hc_mask = df["model_risk_tier"].isin(["High", "Critical"])
    hc_el_share = 100.0 * df.loc[hc_mask, "model_expected_loss_eur"].sum() / total_el

    print("=" * 76)
    print("POWER BI STAR SCHEMA EXPORT - PHASE 5A VERIFICATION")
    print("=" * 76)
    print(f"Export File              : {EXPORT_PATH}")
    print(f"Rows x Columns           : {len(df):,} x {df.shape[1]} ({size_mb:.2f} MB)")
    print(f"Total Portfolio Principal: EUR {total_principal:,.2f}")
    print(f"Total Exposure (EAD)     : EUR {total_ead:,.2f}")
    print(f"Total Model Expected Loss: EUR {total_el:,.2f} ({10000.0 * total_el / total_ead:.1f} bps)")
    print(f"High + Critical EL Share : {hc_el_share:.2f}%")
    print("Zero-NULL and row-count assertions PASSED.")
    print("=" * 76)


if __name__ == "__main__":
    main()
