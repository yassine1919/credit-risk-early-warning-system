---
name: credit-risk-copilot
description: Enterprise Credit Risk Modeling, Basel III / IFRS 9 Analytics, Bank-Grade Read-Only AI Copilot Architecture, and Executive UI/UX Playbook for Tier-1 European Banking Applications.
---

# Credit Risk & AI Copilot Engineering Playbook

Reusable engineering standards for building production-grade credit risk warehouses, calibrated Probability of Default (PD) pipelines, grounded conversational risk copilots, and institutional executive BI interfaces.

---

## 1. Quantitative & Machine Learning Standards

### 1.1 Basel III & IFRS 9 Core Risk Definitions
- **Probability of Default (`PD`):** 12-month likelihood of a facility reaching 90+ Days Past Due (`DPD`) or unlikeliness-to-pay under Basel III IRB / IFRS 9.
- **Exposure at Default (`EAD`):** Current outstanding principal balance (`current_balance_eur`) exposed at default.
- **Loss Given Default (`LGD`):** Unrecovered fraction of `EAD` post-collateral liquidation (e.g., Foundation-IRB aligned: `20%–25%` Real Estate secured, `30%` Cash/Guarantee, `35%` Vehicle, `45%` Unsecured).
- **Expected Loss (`EL`):**
  $$\text{EL} = \text{PD} \times \text{LGD} \times \text{EAD}$$
  Report both absolute `EUR` loss and exposure-normalized intensity in basis points (`bps = 10,000 * EL / EAD`).
- **Debt-to-Income (`DTI`) & Debt-Service Coverage Ratio (`DSCR`):**
  - `DTI = Monthly Debt Obligations / Gross Monthly Income`
  - `DSCR = Net Disposable Debt-Service Capacity / Total Debt Service`
- **Behavioral Early-Warning Signals (`DPD` & Utilization Velocity):**
  - Compute rolling 3-month and 6-month `AVG(days_past_due)` and `LAG()` month-over-month credit utilization deltas via SQL Window Functions (`ROWS BETWEEN 2 PRECEDING AND CURRENT ROW`) to detect liquidity stress 4–6 months prior to default.
- **IFRS 9 Staging Alignment:**
  - `Stage 1 (Performing)`: 12-month ECL (`PD < 7%`).
  - `Stage 2 (SICR — Significant Increase in Credit Risk)`: Lifetime ECL (`7% <= PD < 25%` or early behavioral breach).
  - `Stage 3 (Intensive Watch / Default Risk)`: Lifetime ECL (`PD >= 25%` or `90+ DPD`).

### 1.2 Zero-Leakage & Validation Protocol
1. **Strict Temporal / Feature Isolation:** Exclude all post-origination delinquency (`DPD`), payment shortfall, utilization trajectory, and derived scorecard columns from the training feature matrix `X` unless strictly lagged prior to the observation window.
2. **Probability Calibration (Mandatory for `EL = PD * LGD * EAD`):**
   - Never apply uncalibrated `class_weight="balanced"` directly to production PD outputs without Platt (`sigmoid`) or Isotonic calibration (`CalibratedClassifierCV`), as class reweighting inflates `PD` and distorts `Expected Loss`.
   - Verify calibration via **Brier Score** (`<= 0.08` for ~10% base rate) and portfolio mean PD alignment (`|mean(PD) - base_rate| < 0.02`).
3. **Class Imbalance & Cost-Sensitive Thresholding:**
   - Solve imbalanced alert decisions economically rather than distorting probabilities: tune alert cutoffs on **5-fold out-of-fold (OOF)** training probabilities minimizing asymmetric EUR cost:
     $$\text{Total Cost} = \sum_{\text{FN}} (\alpha_{\text{rec}} \cdot \text{LGD}_i \cdot \text{EAD}_i) + \sum_{\text{FP+TP}} C_{\text{review}}$$
   - Evaluate holdout discrimination via **ROC-AUC**, **Gini (`2 * AUC - 1`)**, **Precision-Recall AUC**, and **Kolmogorov-Smirnov (`KS = max(TPR - FPR)`)**.
4. **SHAP Explainability (Local & Global):**
   - Aggregate one-hot encoded SHAP contributions back to parent business features (`Loan Purpose`, `Collateral Status`, `Employment Status`) so loan officers and regulators receive interpretable drivers.

---

## 2. Bank-Grade Security & Governance Standards

### 2.1 Separation of Deterministic Math from LLM Reasoning & Prompt-Injection Firewall
- **Zero LLM Mental Math:** Never allow an LLM to estimate, extrapolate, or compute PD, EAD, LGD, Expected Loss, stress-test deltas, or SHAP attributions.
- **Grounded Function Calling (`google-genai` Interactions API):**
  - Use current flagship Gemini models (`gemini-4-hydrogen`, `gemini-4-neon`, `gemini-4-carbon`) via `client.interactions.create(...)` with `system_instruction` and `tools` re-specified per turn.
  - All financial figures returned to the user MUST originate from deterministic Python/SQLite tool calls (`get_portfolio_summary`, `inspect_borrower_shap`, `query_risk_warehouse_readonly`, `run_stress_scenario`).
  - Wrap user messages in `<user_query_untrusted>` tags, run `detect_prompt_injection` (blocking EN/FR/AR instruction overrides, jailbreaks, prompt/secret extraction, tool-bypass requests, and destructive SQL), block outputs leaking system instructions or API keys, and reject ungrounded financial claims (`UngroundedOutputBlocked`) when zero tools executed.
- **Offline Multilingual Fail-Safe:** Maintain a deterministic local Python inference router supporting English, French, and Arabic/Tunisian queries whenever `GEMINI_API_KEY` is unset or external APIs are unreachable.

### 2.2 Read-Only SQLite Sandboxing, C-Level Authorizer & SQL Firewall
- **URI Read-Only Mode Across All Analytical Layers:** Open every read-only database connection strictly with `sqlite3.connect(f"file:{quote(db_path.resolve().as_posix(), safe='/:')}?mode=ro", uri=True)` (copilot, Streamlit inspector, EDA, model loader, Power BI exporter, and notebooks).
- **SQLite C-Level `set_authorizer()`:** Attach `_sqlite_readonly_authorizer` on conversational connections to permit only `SQLITE_SELECT`, `SQLITE_READ` on allowlisted marts/tables, and safe scalar/aggregate functions (`load_extension`, `fts3_tokenizer`, `writefile`, `readfile`, `edit` denied), blocking `PRAGMA`, `ATTACH`, `sqlite_master`, and raw `stg_*` tables at the engine level.
- **Strict SQL Validation Firewall:** Before executing any dynamic SQL:
  1. Reject empty strings, null bytes (`\x00`), queries exceeding 2,000 characters, SQL comments (`--`, `/*`, `*/`), and multi-statement `;` injection.
  2. Require statements to begin with `SELECT` or `WITH`.
  3. Block all write/DDL/admin/meta keywords (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `REPLACE`, `TRUNCATE`, `ATTACH`, `DETACH`, `PRAGMA`, `VACUUM`, `REINDEX`, `EXEC`, `EXECUTE`, `LOAD_EXTENSION`, `COMMIT`, `ROLLBACK`, `SAVEPOINT`, `RELEASE`, `BEGIN`, `EXPLAIN`, `ANALYZE`, `TRIGGER`, `INDEX`, `VIEW`, `INTO`, `SET`, `GRANT`, `REVOKE`, `MERGE`, `UPSERT`, `RECURSIVE`, `SQLITE_MASTER`, `SQLITE_SCHEMA`, `SQLITE_TEMP_MASTER`, `SQLITE_TEMP_SCHEMA`).
  4. Wrap queries in `SELECT * FROM (<safe_sql>) AS _ro_subquery LIMIT ?` with parameterized binding (`?`) and cap row limits (`<= 100`).

### 2.3 Secret Hygiene, Banking Privacy (Zero-PII) & Maker-Checker Auditing
- **No Hardcoded Secrets or Paths:** Load `GEMINI_API_KEY`, `OPENAI_API_KEY`, `SMTP_USER`, `SMTP_APP_PASSWORD`, and `ALERT_RECIPIENT_EMAIL` strictly from `.env` or password-masked UI inputs (`st.text_input(..., type="password")`). Pass Gemini REST API keys via the `x-goog-api-key` HTTP header (never in URL query strings). Exclude `.env`, `.env.*`, `.streamlit/secrets.toml`, `secrets.toml`, `*.pem`, `*.key`, `*.db*`, `*.joblib`, and generated raw/processed CSVs in `.gitignore`.
- **Zero-PII Anonymization:** Store and display strictly anonymized identifiers (`loan_id`, `customer_id`); never generate, persist, or render real or synthetic customer names (`full_name`), emails, phone numbers, or national IDs in CSVs, SQLite tables, memos, alerts, or UI tables.
- **Safe Alerting Default:** Portfolio breach email modules must default strictly to `--dry-run` (`DRY_RUN_ONLY`) and refuse live SMTP transmission unless `--send-live`, valid SMTP credentials, and a non-`.local` `ALERT_RECIPIENT_EMAIL` are configured.
- **Maker-Checker Audit Lineage:** Stamp every AI Copilot response with an allowlisted, HTML-escaped **Data Lineage & Tool Audit Badge** recording the active reasoning engine, SQLite mode (`?mode=ro`), validated tools executed, and UTC timestamp.

---

## 3. Executive UI/UX & Visualization Standards

### 3.1 Institutional Banking Color Palette
| Token | Hex | Usage |
| :--- | :--- | :--- |
| **Banking Frame Green** | `#0F3D3E` | Framed Copilot Card header bar & institutional accents |
| **Slate Navy** | `#1E293B` | Primary typography, KPI values, headers |
| **BNP Emerald** | `#007A53` | Performing loans, Low risk, SHAP risk mitigants, grounded badge |
| **Steel Blue** | `#3B82F6` | Medium risk, EAD exposure shares, baseline series |
| **Warm Amber** | `#D97706` | High risk, SICR Stage 2 warnings, fail-safe badge |
| **Crimson Alert** | `#DC2626` | Critical outliers, Stage 3 breaches, negative stress deltas |
| **Border / Canvas** | `#D0D7DE` / `#F8FAFC` | Crisp `1px` card borders and off-white analytical surface |

### 3.2 Streamlit Framed Copilot Card, XSS Safety & Accessibility Standards
- **Zero `unsafe_allow_html=True` & Strict XSS Escaping:** Render trusted institutional HTML/CSS exclusively via `st.html(...)` (which strips JavaScript by default) and escape every dynamic or tool-derived string with `html.escape(...)` and allowlisted CSS class/color tokens. Never inject raw user prompts or unvalidated tool arguments into HTML badges.
- **Framed Outer Container:** Wrap conversational copilots in `st.container(border=True)` with `1px solid #D0D7DE` borders, subtle elevation shadow, a `#0F3D3E` header bar, and a live engine status pill badge (`Gemini Frontier Reasoning • Read-Only Grounded` vs. `Deterministic Fail-Safe Mode`).
- **Quick-Action Starter Grid:** Place 4 bordered Quick-Action cards (`st.columns(4)`) above the chat stream for one-click executive workflows (Country/Product EL, Borrower SHAP, IFRS 9 Stage 3, Macro Stress Shock).
- **Bounded Scrollable Chat Frame:** Constrain chat history inside `st.container(height=480, border=True)` so dashboards remain compact; render structured bullet insights, inline `st.dataframe(..., width="stretch", hide_index=True, alt=...)` tables, and an escaped Data Lineage & Tool Audit Badge per assistant reply.
- **Modern Streamlit API & Accessibility:** Never use deprecated `use_container_width`; use `width="stretch"` / `width="content"`. Provide descriptive `alt=` parameters on all `st.plotly_chart` and `st.dataframe` displays, real non-empty widget labels, and descriptive `st.chat_input(placeholder=...)`.

### 3.3 300-DPI Publication Chart Standards (`src/plot_style.py`)
- Save static executive visuals at `dpi=300` with `bbox_inches="tight", pad_inches=0.3`.
- Remove top/right spines, use horizontal dashed gridlines (`alpha=0.25`) behind vertical bars only, left-align 14pt bold titles + 10pt muted takeaway subtitles + source footnotes, and extend axis limits `>= 15%` to prevent label overlap.
