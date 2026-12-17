# Power BI Executive Dashboard & Star Schema Blueprint

**Author:** Yassine Albouchi  
**Target Aesthetic:** Tier-1 European Bank (BNP Paribas) Executive Risk Reporting  
**Source Dataset:** `data/processed/powerbi_star_schema.csv` (`12,500` Loans, UTF-8 BOM)

---

## 1. Quick Import & Star Schema Modeling

### Step 1.1: Generate / Refresh the Export
From the repository root:
```powershell
.\.venv\Scripts\python.exe src/export_powerbi_schema.py
```

### Step 1.2: Power Query Import & Star Schema Split
1. In **Power BI Desktop**, go to **Get Data → Text/CSV** and select `data/processed/powerbi_star_schema.csv` (ensure **File Origin = `65001: Unicode (UTF-8)`** so `€` and `Setúbal` render properly).
2. Load as a staging query `Stg_Credit_Portfolio` (disable load after splitting), then reference it in Power Query to build a clean **Star Schema**:
   - **`Fact_Credit_Risk` (Loan Grain — 12,500 rows):** `loan_id` (PK), `customer_id` (FK), `origination_date` (FK), `loan_purpose`, `collateral_status`, `model_risk_tier`, `ifrs9_stage`, `loan_amount_eur`, `ead_eur`, `estimated_lgd`, `predicted_pd`, `model_expected_loss_eur`, `realized_loss_eur`, `interest_rate_pct`, `term_months`, `monthly_installment_eur`, `dscr`, `loan_to_income_ratio`, `payment_to_income_ratio`, `collateral_coverage_ratio`, `rolling_3m_avg_dpd`, `rolling_6m_avg_dpd`, `latest_utilization_rate`, `utilization_trend_6m`, `utilization_spike_count_12m`, `alert_flag`, `default_flag`.
   - **`Dim_Customer` (10,000 unique rows — Remove Duplicates on `customer_id`):** `customer_id` (PK, anonymized), `age`, `age_band`, `city`, `country`, `employment_status`, `employment_tenure_years`, `annual_income_eur`, `income_bracket`, `income_bracket_sort`, `dti_ratio`, `dti_tier`, `dti_tier_sort`, `credit_score`, `credit_score_band`, `credit_score_band_sort`.
   - **`Dim_Loan_Product` (Unique `loan_purpose`):** `loan_purpose` (PK), product category grouping (`Secured Retail`, `Unsecured Retail`, `SME`).
   - **`Dim_Risk_Tier` (Unique `model_risk_tier`):** `model_risk_tier` (PK), `model_risk_tier_rank` (`1=Low`, `2=Medium`, `3=High`, `4=Critical`).
   - **`Dim_Date`:** Standard DAX calendar table linked `Dim_Date[Date]` → `Fact_Credit_Risk[origination_date]`.

### Step 1.3: Enforce Custom Sort Order ("Sort by Column")
In Power BI **Data View**, select the label column and set **Sort by column**:
- `Dim_Customer[income_bracket]` → `income_bracket_sort`
- `Dim_Customer[dti_tier]` → `dti_tier_sort`
- `Dim_Customer[credit_score_band]` → `credit_score_band_sort`
- `Dim_Risk_Tier[model_risk_tier]` → `model_risk_tier_rank`

---

## 2. Exact Copy-Paste DAX Measures (`_Measures` Table)

Create a dedicated measure table (`_Measures = { BLANK() }`) and paste these exact Basel III & Early-Warning measures:

### 2.1 Core Portfolio & Basel III Exposure Measures
```dax
Total Loans =
COUNTROWS(Fact_Credit_Risk)

Total Portfolio Principal (EUR) =
SUM(Fact_Credit_Risk[loan_amount_eur])

Total EAD (EUR) =
SUM(Fact_Credit_Risk[ead_eur])

Total Model Expected Loss (EUR) =
SUMX(
    Fact_Credit_Risk,
    Fact_Credit_Risk[predicted_pd]
        * Fact_Credit_Risk[estimated_lgd]
        * Fact_Credit_Risk[ead_eur]
)

Realized Credit Loss (EUR) =
SUM(Fact_Credit_Risk[realized_loss_eur])

Expected Loss Rate (bps) =
DIVIDE([Total Model Expected Loss (EUR)], [Total EAD (EUR)], 0) * 10000

Exposure-Weighted PD (%) =
DIVIDE(
    SUMX(Fact_Credit_Risk, Fact_Credit_Risk[predicted_pd] * Fact_Credit_Risk[ead_eur]),
    [Total EAD (EUR)],
    0
)

Exposure-Weighted LGD (%) =
DIVIDE(
    SUMX(Fact_Credit_Risk, Fact_Credit_Risk[estimated_lgd] * Fact_Credit_Risk[ead_eur]),
    [Total EAD (EUR)],
    0
)

Observed Default Rate (%) =
DIVIDE(SUM(Fact_Credit_Risk[default_flag]), [Total Loans], 0)
```

### 2.2 Early-Warning Surveillance & IFRS 9 Concentration Measures
```dax
High & Critical EAD (EUR) =
CALCULATE(
    [Total EAD (EUR)],
    Fact_Credit_Risk[model_risk_tier] IN {"High", "Critical"}
)

High & Critical Share of EAD (%) =
DIVIDE([High & Critical EAD (EUR)], [Total EAD (EUR)], 0)

High & Critical Expected Loss (EUR) =
CALCULATE(
    [Total Model Expected Loss (EUR)],
    Fact_Credit_Risk[model_risk_tier] IN {"High", "Critical"}
)

High & Critical Share of EL (%) =
DIVIDE([High & Critical Expected Loss (EUR)], [Total Model Expected Loss (EUR)], 0)

Alert Flagged Loans =
SUM(Fact_Credit_Risk[alert_flag])

IFRS 9 Stage 2 & 3 EAD (EUR) =
CALCULATE(
    [Total EAD (EUR)],
    Fact_Credit_Risk[ifrs9_stage] IN {"Stage 2", "Stage 3"}
)

Avg DSCR =
AVERAGE(Fact_Credit_Risk[dscr])

Avg Rolling 3M DPD =
AVERAGE(Fact_Credit_Risk[rolling_3m_avg_dpd])
```

### 2.3 Dynamic Macro Stress-Test What-If Parameter DAX
In Power BI **Modeling → New Parameter → Numeric Range**, create:
- Parameter name: `Rate Shock bps` | Minimum: `-100` | Maximum: `500` | Increment: `25` | Default: `200`

Then add these stress-test measures:
```dax
Stressed PD Proxy =
VAR RateShockPct = 'Rate Shock bps'[Rate Shock bps Value] / 100
RETURN
MIN(
    0.99,
    AVERAGE(Fact_Credit_Risk[predicted_pd]) * (1 + 0.085 * RateShockPct)
)

Stressed Expected Loss (EUR) =
VAR RateShockPct = 'Rate Shock bps'[Rate Shock bps Value] / 100
RETURN
SUMX(
    Fact_Credit_Risk,
    MIN(0.99, Fact_Credit_Risk[predicted_pd] * (1 + 0.085 * RateShockPct))
        * MIN(0.95, Fact_Credit_Risk[estimated_lgd] + MAX(0, 0.01 * RateShockPct))
        * Fact_Credit_Risk[ead_eur]
)

Stress EL Delta (EUR) =
[Stressed Expected Loss (EUR)] - [Total Model Expected Loss (EUR)]
```

---

## 3. Executive 3-Page Visual Layout & Color Palette

Use the exact BNP Paribas institutional hex codes across every Power BI theme and visual:
- **Primary Slate Navy:** `#1E293B` (headers, primary bars, table headers)
- **Institutional Emerald:** `#007A53` (Low risk, performing KPIs, positive variance)
- **Steel Blue:** `#3B82F6` (Medium risk, portfolio EAD share)
- **Warm Amber:** `#D97706` (High risk, Stage 2 SICR warnings)
- **Crimson Alert:** `#DC2626` (Critical risk, breaches, Stage 3 stress)
- **Canvas Background:** `#F8FAFC` with `#FFFFFF` card backgrounds and subtle `#CBD5E1` borders.

### Page 1: Executive Portfolio Overview & Basel III Expected Loss
1. **Top KPI Strip (4 New Card Visuals):**
   - `Total Portfolio Principal (EUR)` (subtitle: `Total Loans`)
   - `Total EAD (EUR)` (subtitle: `Exposure-Weighted PD (%)`)
   - `Total Model Expected Loss (EUR)` (subtitle: `Expected Loss Rate (bps)`)
   - `High & Critical Share of EL (%)` (subtitle: `High & Critical EAD (EUR)`)
2. **Clustered Bar Chart (Left):** `Total Model Expected Loss (EUR)` + tooltip `Expected Loss Rate (bps)` by `loan_purpose`.
3. **100% / Clustered Column Chart (Right):** `Total EAD (EUR)` vs. `Total Model Expected Loss (EUR)` by `model_risk_tier` (sorted via `model_risk_tier_rank`).
4. **Matrix Table (Bottom):** Rows = `country` / `city`; Values = `Total Loans`, `Total EAD (EUR)`, `Exposure-Weighted PD (%)`, `Total Model Expected Loss (EUR)`, `Expected Loss Rate (bps)`.
5. **Slicers (Top/Left Panel):** `country`, `loan_purpose`, `collateral_status`, `origination_year`.

### Page 2: Behavioral Early-Warning Surveillance (DPD & Utilization)
1. **Line & Clustered Column Chart:** `dti_tier` on X-axis; Bars = `Total EAD (EUR)`; Line = `Observed Default Rate (%)` & `Exposure-Weighted PD (%)`.
2. **Scatter Chart (Risk Quadrant):** X-axis = `Avg Rolling 3M DPD`; Y-axis = `latest_utilization_rate`; Size = `ead_eur`; Legend = `model_risk_tier` (Crimson/Amber/Blue/Emerald).
3. **Ribbon / Bar Chart:** `credit_score_band` vs. `Avg DSCR` and `Expected Loss Rate (bps)`.
4. **What-If Stress Slider Panel:** `Rate Shock bps` slicer alongside KPI cards for `Stressed Expected Loss (EUR)` and `Stress EL Delta (EUR)`.

### Page 3: Borrower Drill-Through & Credit Officer Action Queue
1. **Action Queue Table (Sorted by `Total Model Expected Loss (EUR)` descending):**
   - Columns: `loan_id`, `customer_id`, `city`, `loan_purpose`, `collateral_status`, `predicted_pd`, `ead_eur`, `model_expected_loss_eur`, `rolling_3m_avg_dpd`, `dti_ratio`, `ifrs9_stage`.
   - Conditional formatting: Data bars on `model_expected_loss_eur`; Crimson background badge on `model_risk_tier = Critical`.
2. **Drill-Through Filter:** Enable Power BI Drill-Through on `loan_id` so loan officers can jump from any Page 1/2 outlier straight to the facility's full underwriting & behavioral dossier.

---

## 4. Portfolio Screenshot Checklist
Once you publish/build your `.pbix` report and capture screenshots of the live Streamlit app, save them here for the GitHub `README.md` showcase:
- `dashboard/powerbi_page1_overview.png`
- `dashboard/powerbi_page2_ews.png`
- `dashboard/streamlit_copilot_preview.png`
