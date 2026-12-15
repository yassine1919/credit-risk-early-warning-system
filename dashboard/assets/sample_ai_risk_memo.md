# Credit Risk Early-Warning & Compliance Memo — LOAN-002547

**Borrower:** Erika da Marques (`CUST-003044`) — Porto, Portugal  
**Facility:** Mortgage | Unsecured | Employment: Self-Employed  
**Model Engine:** Logistic Regression (Alert Cutoff: `0.10`) | **Mode:** Deterministic Compliance Engine

## 1. Executive Risk Quantification
| Risk Metric | Value |
| :--- | :--- |
| **Predicted 12M PD** | **57.82%** (`Critical` Risk Tier) |
| **Exposure at Default (EAD)** | `EUR 458,905.84` |
| **Loss Given Default (LGD)** | `45.0%` |
| **Model Expected Loss (EL = PD × LGD × EAD)** | **`EUR 119,399.82`** |
| **DTI / DSCR / Credit Score** | `53.4%` / `1.19x` / `641` |
| **Live Behavioral EWS Telemetry** | `Rolling 3M DPD: 69.3d` \| `Util: 91.2%` \| `6M Trend: +50.2%` |
| **Indicative IFRS 9 Stage** | Stage 3 / Intensive Watch (High-Risk SICR Breach) |

## 2. Primary SHAP Risk Drivers (Why Risk Is Elevated)
- **Debt-to-Income Ratio (DTI)** (`53.4%`): `+0.9994` log-odds contribution (elevates default risk)
- **Credit Bureau Score** (`641`): `+0.9360` log-odds contribution (elevates default risk)
- **Loan Principal (EUR)** (`EUR 480,000.00`): `+0.5858` log-odds contribution (elevates default risk)
- **Collateral Status** (`Unsecured`): `+0.5233` log-odds contribution (elevates default risk)
- **Payment-to-Income Ratio** (`58.7%`): `+0.3836` log-odds contribution (elevates default risk)

## 3. Key Risk Mitigants
- **Monthly Installment (EUR)** (`EUR 3,967.25`): `-0.3170` log-odds contribution (offsets risk)
- **Loan Purpose** (`Mortgage`): `-0.2034` log-odds contribution (offsets risk)
- **Loan-to-Income Ratio** (`5.92x`): `-0.1100` log-odds contribution (offsets risk)
- **Collateral Coverage Ratio** (`0.00x`): `-0.0650` log-odds contribution (offsets risk)
- **Loan Term (Months)** (`240`): `-0.0404` log-odds contribution (offsets risk)

## 4. Recommended Credit Officer Actions (EBA / Basel Alignment)
1. **Immediate Credit Officer Outreach (48h SLA):** Initiate proactive borrower liquidity review under EBA Early-Warning Guidelines.
2. **Forbearance & Restructuring Assessment:** Evaluate term extension, temporary interest-only relief, or consolidated repayment schedule prior to 90+ DPD.
3. **Limit & Collateral Controls:** Freeze uncommitted revolving credit lines and verify collateral valuation / guarantee perfection.
4. **IFRS 9 Provisioning Review:** Escalate facility to Credit Risk Committee for Stage 2/3 Expected Credit Loss (ECL) provisioning.
