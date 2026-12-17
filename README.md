# Credit Risk & Loan Default Early-Warning System (Basel III / IFRS 9 & AI Copilot)

[![Python 3.11](https://img.shields.io/badge/Python-3.11-1E293B?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![SQLite](https://img.shields.io/badge/SQL_Warehouse-SQLite_3.38-007A53?style=flat-square&logo=sqlite&logoColor=white)](sql/01_schema_and_cleaning.sql)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn_1.9-3B82F6?style=flat-square&logo=scikit-learn&logoColor=white)](src/train_risk_model.py)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP_0.51-D97706?style=flat-square)](src/ai_risk_copilot.py)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-DC2626?style=flat-square&logo=streamlit&logoColor=white)](app/risk_copilot_app.py)
[![Power BI](https://img.shields.io/badge/BI-Power_BI_%2B_DAX-F2C811?style=flat-square&logo=powerbi&logoColor=black)](dashboard/POWERBI_GUIDE.md)
[![Skill Playbook](https://img.shields.io/badge/Playbook-SKILL.md-0F3D3E?style=flat-square)](SKILL.md)

**Author:** Yassine Albouchi · Lisbon, Portugal  
**Role Focus:** Data Analyst / Credit Risk & BI Analyst (European Retail & SME Banking)

An end-to-end credit risk surveillance, Basel III Expected Loss (`EL = PD × LGD × EAD`) quantification, SHAP explainability, and executive BI platform designed around Tier-1 European banking standards.

---

## 1. Business Problem & Financial Impact Summary

European retail and SME credit portfolios face a dual challenge: **delayed delinquency detection** (waiting until 90+ Days Past Due locks in severe credit losses) and **opaque ML scoring** (black-box risk scores cannot pass IFRS 9 / EBA governance reviews without borrower-level attribution).

This platform unifies SQL data engineering, statistical risk quantification, calibrated Probability of Default (PD) modeling, local SHAP explainability, and interactive executive BI across **10,000 customers**, **12,500 loan facilities**, and **150,000 monthly payment records**:

| Portfolio / Impact Pillar | Verified Metric | Business Significance |
| :--- | :--- | :--- |
| **Originated Principal & Exposure** | **`€926.20M` Principal · `€639.72M` EAD** | Multi-product European portfolio across 10 cities (`Lisbon`, `Porto`, `Paris`, `Madrid`, `Brussels`, `Frankfurt`, etc.) |
| **Data Hygiene & Integrity** | **`975` duplicates removed · `4,771` rows remediated** | Automated SQL CTE deduplication, cohort imputation, and `CHECK` / `FOREIGN KEY` constraints (`0` FK violations) |
| **Basel III Expected Loss (Pooled)** | **`€6.10M` (`95.3 bps`)** | High & Critical SQL EWS tiers represent `14.8%` of EAD yet drive **`99.53%`** of empirical portfolio Expected Loss |
| **Zero-Leakage Champion PD Model** | **`ROC-AUC 0.8921` · `KS 63.65%` · `Brier 0.0620`** | Calibrated Logistic Regression beats Random Forest & Gradient Boosting on discrimination and calibration |
| **Cost-Sensitive Threshold Lift** | **`€176,522.70` (`-37.6%`) holdout cost cut** | 5-fold OOF cutoff (`0.10` vs. `0.50`) lifts default capture from `31.3%` to `83.1%` (`n = 2,500` holdout) |
| **Macro Stress-Test Sensitivity** | **`€6.75M` → `€16.80M` EL (`+€10.06M`)** | Live `+200 bps` ECB rate shock, `-10%` income shock, and `+5 pp` LGD haircut re-scored via Champion pipeline |

---

## 2. System Architecture

```mermaid
flowchart LR
    A["Raw Banking CSVs\n(10.1k Cust / 12.6k Loans / 150.7k Pay)"] --> B["SQLite Warehouse\n(01_schema_and_cleaning.sql)"]
    B --> C["Window Feature Marts\n(Rolling DPD, Util Velocity, DSCR, LGD)"]
    C --> D["Basel III EDA & Stats\n(Welch t-Test, Chi-Square, EL)"]
    C --> E["Zero-Leakage PD Training\n(LogReg / RF / GBM + OOF Cost Cutoff)"]
    E --> F["SHAP Copilot & Alerts\n(Risk Memos + Dry-Run SMTP)"]
    C --> G["Power BI Star Schema\n(powerbi_star_schema.csv + DAX)"]
    E --> H["Streamlit Risk Copilot\n(Inspector + Macro Stress Test)"]
    F --> H
```

---

## 3. Key Risk Insights & Executive Diagnostics

### Underwriting & Behavioral Risk Drivers
- **DTI Nonlinearity (`p < 1e-300`, Cramér's *V* = `0.3522`):** Observed default rates climb from **`1.9%`** (`Low <25% DTI`, `6.8 bps` EL rate) to **`51.0%`** (`Critical >55% DTI`, `991.4 bps` EL rate).
- **Product Concentration (`p = 9.02e-62`):** `Debt Consolidation` (`16.1%` PD, `485 bps` EL rate), `SME Working Capital` (`14.5%` PD), and `Personal` (`13.2%` PD) carry the highest credit intensity, whereas `Mortgage` (`3.8%` PD, `57 bps`) drives the largest absolute EL (`€3.08M`) due to `€535.85M` in exposure.
- **6-Month Behavioral Early-Warning Window:** Defaulting facilities diverge sharply `4–6` months before default, with mean DPD escalating to **`85.7 days`** (`vs. 0.3d`) and mean utilization climbing to **`83.5%`** (`vs. 25.2%`).
- **Statistical Rigor:** All 14 tested continuous and categorical drivers achieved `p < 0.001` (Welch's *t*-test + Cohen's *d*, Pearson Chi-Square + Cramér's *V*).

| Default Segmentation | Basel III Expected Loss Concentration |
| :---: | :---: |
| ![Default Rate Segmentation](dashboard/assets/01_default_rate_segmentation.png) | ![Expected Loss by Purpose and Tier](dashboard/assets/02_expected_loss_by_purpose_and_tier.png) |

| 6-Month Behavioral Early-Warning Signals | Global SHAP Driver Explainability |
| :---: | :---: |
| ![Behavioral Early Warning Signals](dashboard/assets/03_behavioral_early_warning_signals.png) | ![SHAP Global Feature Importance](dashboard/assets/06_shap_global_feature_importance.png) |

---

## 4. Model Performance, Calibration & Zero-Leakage Design

To guarantee production integrity, **all post-origination payment, DPD, utilization, and SQL EWS tier columns are excluded from `X`** during training. Models predict 12-month default strictly from origination underwriting and financial capacity ratios, while live behavioral DPD/utilization signals remain visible as operational surveillance telemetry.

In addition, models are trained **without artificial `class_weight` distortion** so predicted PDs remain calibrated to the `9.70%` portfolio base rate (essential for accurate `EL = PD × LGD × EAD` provisioning), and class imbalance is solved economically via **5-fold out-of-fold (OOF) cost-sensitive threshold tuning** (`40% × LGD × EAD` preventable loss vs. `€250` manual credit-officer review cost).

| Model (Holdout `n = 2,500`) | ROC-AUC | Gini | PR-AUC | KS (%) | Brier Score |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression (Champion)** | **0.8921** | **0.7842** | 0.5300 | **63.65%** | **0.0620** |
| Random Forest | 0.8874 | 0.7748 | **0.5342** | 62.56% | 0.0620 |
| Gradient Boosting | 0.8825 | 0.7650 | 0.5035 | 62.19% | 0.0638 |

![Model Validation ROC PR KS](dashboard/assets/05_model_validation_roc_pr_ks.png)

- **Sample AI Risk Memo & SHAP Dossier:** Inspect [dashboard/assets/sample_ai_risk_memo.md](dashboard/assets/sample_ai_risk_memo.md) (`LOAN-002547`, Predicted PD `57.82%`, EAD `€458,905.84`, Model EL `€119,399.82`, IFRS 9 Stage 3 Intensive Watch).
- **Interactive EDA Notebook:** Review [notebooks/01_risk_eda.ipynb](notebooks/01_risk_eda.ipynb) and full correlation heatmap [04_risk_driver_correlations.png](dashboard/assets/04_risk_driver_correlations.png).

---

## 5. Interactive Applications & Executive BI Showcase

### Streamlit Credit Risk Copilot (`app/risk_copilot_app.py`)
- **Portfolio Overview:** Real-time country, product, collateral, and risk-tier filtering across 4 executive KPI cards and Plotly concentration charts.
- **Borrower Inspector & AI Copilot:** Select any Loan ID for local SHAP attribution, 12-month SQLite delinquency/utilization curves, downloadable `.md` compliance memos, and `--dry-run` portfolio breach alerts.
- **Macro "What-If" Stress Simulator:** Interactive sliders for ECB Interest Rate shocks (`-100` to `+500 bps`), Income shocks (`-25%` to `+10%`), DTI policy caps, and LGD haircuts with Risk Tier migration matrix.
- **Enterprise AI Risk & Underwriting Copilot (`Tab 4`, `src/conversational_risk_agent.py`):** Executive Framed Copilot Card UI (`#0F3D3E` header, 4 one-click Quick-Action prompt cards, bounded `height=480` scrollable chat frame, inline tables, and Data Lineage & Tool Audit Badges) grounded via 4 `?mode=ro` read-only SQLite/Python tools (`google-genai` Interactions API `gemini-4-hydrogen` / `gemini-4-neon` / `gemini-4-carbon`, plus an offline multilingual EN / FR / AR-Tunisian fail-safe).

> **Streamlit App Preview Placeholder:** Save a live screenshot at `dashboard/streamlit_copilot_preview.png` after running the app locally.
> ![Streamlit Credit Risk Copilot Preview](dashboard/streamlit_copilot_preview.png)

### Power BI Executive Report (`dashboard/POWERBI_GUIDE.md`)
Follow [dashboard/POWERBI_GUIDE.md](dashboard/POWERBI_GUIDE.md) to import `data/processed/powerbi_star_schema.csv` (`12,500 × 63`, UTF-8 BOM) into a 5-table Star Schema with ready-to-paste Basel III DAX measures and dynamic What-If stress parameters.

> **Power BI Report Placeholders:** Save screenshots from Power BI Desktop at `dashboard/powerbi_page1_overview.png` and `dashboard/powerbi_page2_ews.png`.
>
> | Power BI Page 1: Portfolio Overview | Power BI Page 2: EWS & Macro Stress |
> | :---: | :---: |
> | ![Power BI Page 1 Overview](dashboard/powerbi_page1_overview.png) | ![Power BI Page 2 EWS](dashboard/powerbi_page2_ews.png) |

---

## 6. Repository Structure

```text
credit-risk-early-warning-system/
├── app/
│   └── risk_copilot_app.py             # Interactive Streamlit Risk Copilot & Stress Simulator
├── dashboard/
│   ├── POWERBI_GUIDE.md                # Star Schema blueprint, DAX formulas & visual specs
│   └── assets/                         # 300-DPI executive PNGs, CSV summaries & sample memo
├── data/
│   ├── raw/                            # Generated relational CSVs (gitignored)
│   └── processed/                      # SQLite DB, model bundle, scored & Power BI CSVs (gitignored)
├── notebooks/
│   └── 01_risk_eda.ipynb               # Validated portfolio EDA & hypothesis testing notebook
├── sql/
│   ├── 01_schema_and_cleaning.sql      # Deduplication, imputation, PK/FK/CHECK constraints
│   └── 02_risk_feature_engineering.sql # Window functions (rolling DPD, util velocity, DSCR, LGD)
├── src/
│   ├── generate_banking_data.py        # Phase 1: Synthetic EUR banking dataset + anomalies
│   ├── build_warehouse.py              # Phase 2: Idempotent SQLite ETL & integrity checks
│   ├── plot_style.py                   # Reusable BNP Paribas 300-DPI & CSS design system
│   ├── run_risk_eda.py                 # Phase 3: Segmentation, t-test/chi2 & Basel EL export
│   ├── train_risk_model.py             # Phase 4A: Zero-leakage PD training, OOF cutoff & SHAP
│   ├── ai_risk_copilot.py              # Phase 4B: Local SHAP, AI Risk Memo & dry-run alerts
│   ├── export_powerbi_schema.py        # Phase 5: Power BI Star Schema CSV exporter
│   └── conversational_risk_agent.py    # Phase 6: Grounded Gemini + ?mode=ro SQLite Risk Copilot
├── .agents/skills/credit-risk-copilot/
│   └── SKILL.md                        # Mirrored agent auto-discovery engineering playbook
├── SKILL.md                            # Quantitative, Security & UI/UX Engineering Playbook
├── .env.example                        # Safe environment variable template
├── .gitignore                          # Excludes .env, .venv/, *.db, and generated CSV/joblib files
└── requirements.txt
```

---

## 7. Quickstart Installation & Execution (Windows PowerShell)

```powershell
# 1. Create and activate Python 3.11 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install --prefer-binary -r requirements.txt

# 3. Execute the full end-to-end banking data, SQL, EDA, ML, and BI pipeline
python src/generate_banking_data.py
python src/build_warehouse.py
python src/run_risk_eda.py
python src/train_risk_model.py
python src/ai_risk_copilot.py --save-sample-memo
python src/export_powerbi_schema.py

# 4. Launch the interactive Streamlit Credit Risk Copilot
streamlit run app/risk_copilot_app.py
```

### Security & Governance Guardrails
- **Zero Hardcoded Secrets:** Optional LLM API keys (`GEMINI_API_KEY`, `OPENAI_API_KEY`) and SMTP settings live strictly in `.env` (see `.env.example`), excluded via `.gitignore` alongside `.streamlit/secrets.toml` and `*.db*` (or entered via password-masked Streamlit input), with Gemini REST keys sent via `x-goog-api-key` headers.
- **Read-Only SQLite Sandbox (`?mode=ro` + C-Level Authorizer):** Every analytical SQLite connection enforces `uri=True` with `?mode=ro`. `src/conversational_risk_agent.py` further attaches a SQLite `set_authorizer()` callback, blocks all DDL/DML/PRAGMA/`sqlite_master`/stacked `;` statements, wraps queries in parameterized `LIMIT ?`, and enforces prompt-injection and tool-grounding guardrails.
- **Zero-PII Banking Privacy & XSS Safety:** All customer records use strictly anonymized `loan_id` / `customer_id` identifiers (zero customer names or personal emails in datasets, SQLite, alerts, or UI), and `app/risk_copilot_app.py` renders HTML solely via `st.html(...)` + `html.escape()` with zero `unsafe_allow_html=True`.
- **Offline-First Compliance:** Both `src/ai_risk_copilot.py` and `src/conversational_risk_agent.py` operate seamlessly offline via deterministic EBA/IFRS 9 compliance & multilingual fail-safe engines.
- **Safe Alerting Default:** Portfolio breach alerts default strictly to `--dry-run` mode (`DRY_RUN_ONLY`); no external emails are ever transmitted unless explicitly run with `--send-live`, valid SMTP credentials, and a configured recipient.
- **Reusable Standards:** Full engineering, ML calibration, security, and UI/UX rules are codified in [SKILL.md](SKILL.md) (and mirrored at [.agents/skills/credit-risk-copilot/SKILL.md](.agents/skills/credit-risk-copilot/SKILL.md)).
