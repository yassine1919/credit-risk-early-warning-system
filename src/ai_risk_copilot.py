"""SHAP Borrower Explainability, AI Risk Memo Copilot & Dry-Run Alert Engine.

Provides three production-grade capabilities on top of the Phase 4A Champion PD
model (`data/processed/champion_risk_model.joblib`):
1. Per-Borrower SHAP Attribution (`RiskCopilot.explain_borrower`):
   Computes exact local SHAP log-odds contributions for any Loan ID, aggregates
   one-hot categorical encodings to business features, and ranks top risk drivers
   vs. risk mitigants.
2. AI Risk Memo Generator (`RiskCopilot.generate_risk_memo`):
   Supports optional Gemini or OpenAI API synthesis via `.env` (`LLM_PROVIDER`),
   with a deterministic EBA/IFRS 9 banking-compliance fallback so it operates
   reliably offline without external credentials.
3. Critical-Risk Portfolio Breach Alert Formatter (`RiskCopilot.send_breach_alert`):
   Defaults strictly to `--dry-run` mode; prepares an executive escalation email
   addressed to `ALERT_RECIPIENT_EMAIL` (configured in `.env`) without sending external emails
   unless explicitly invoked with `--send-live` and valid SMTP credentials.
"""

from __future__ import annotations

import argparse
import json
import os
import smtplib
import sys
import urllib.error
import urllib.request
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import shap
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.train_risk_model import (
    CATEGORICAL_FEATURES,
    FEATURE_DISPLAY_NAMES,
    MODEL_PATH,
    NUMERIC_FEATURES,
    SCORED_CSV_PATH,
)

load_dotenv(PROJECT_ROOT / ".env")


def _format_feature_value(feat: str, raw_val: Any) -> str:
    """Format raw feature values into banking-readable strings."""
    if feat in ("dti_ratio", "ews_6m_ahead_avg_util", "payment_to_income_ratio"):
        return f"{float(raw_val) * 100:.1f}%"
    if feat == "ews_6m_ahead_util_velocity":
        return f"{float(raw_val) * 100:+.1f} pp"
    if feat == "interest_rate_pct":
        return f"{float(raw_val):.2f}%"
    if feat in ("annual_income_eur", "loan_amount_eur", "monthly_installment_eur"):
        return f"EUR {float(raw_val):,.2f}"
    if feat in ("dscr", "loan_to_income_ratio", "collateral_coverage_ratio"):
        return f"{float(raw_val):.2f}x"
    if feat in ("credit_score", "age", "term_months", "ews_6m_ahead_max_dpd", "ews_6m_ahead_late_months"):
        return f"{int(round(float(raw_val)))}"
    if feat in ("ews_6m_ahead_avg_dpd", "employment_tenure_years"):
        return f"{float(raw_val):.1f}"
    return str(raw_val)


def _classify_ifrs9_stage(predicted_pd: float) -> str:
    """Map 12-month PD to an indicative IFRS 9 staging recommendation."""
    if predicted_pd >= 0.25:
        return "Stage 3 / Intensive Watch (High-Risk SICR Breach)"
    if predicted_pd >= 0.07:
        return "Stage 2 (Significant Increase in Credit Risk - SICR)"
    return "Stage 1 (Performing / 12-Month ECL)"


class RiskCopilot:
    """SHAP explainability, compliance memo generator, and dry-run alert engine."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        scored_path: Path = SCORED_CSV_PATH,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model bundle not found at {model_path}. Run src/train_risk_model.py first."
            )
        if not scored_path.exists():
            raise FileNotFoundError(
                f"Scored portfolio not found at {scored_path}. Run src/train_risk_model.py first."
            )

        self.bundle: Dict[str, Any] = joblib.load(model_path)
        self.scored_df: pd.DataFrame = pd.read_csv(scored_path, encoding="utf-8")
        self.model_name: str = self.bundle["model_name"]
        self.preprocessor = self.bundle["preprocessor"]
        self.classifier = self.bundle["classifier"]
        self.transformed_names: List[str] = self.bundle["transformed_feature_names"]
        self.optimal_threshold: float = float(self.bundle["optimal_threshold"])
        self.feature_cols: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

        # Initialize SHAP explainer once for fast interactive queries
        if hasattr(self.classifier, "coef_"):
            bg = self.preprocessor.transform(
                self.scored_df[self.feature_cols].sample(
                    n=min(500, len(self.scored_df)), random_state=42
                )
            )
            self._explainer = shap.LinearExplainer(self.classifier, bg)
            self._is_linear = True
        else:
            self._explainer = shap.TreeExplainer(self.classifier)
            self._is_linear = False

    def get_borrower_row(self, loan_id: str) -> pd.Series:
        """Retrieve a scored borrower facility row by Loan ID."""
        matches = self.scored_df.loc[self.scored_df["loan_id"] == loan_id]
        if matches.empty:
            raise KeyError(f"Loan ID '{loan_id}' not found in scored portfolio.")
        return matches.iloc[0]

    def explain_borrower(self, loan_id: str, top_n: int = 5) -> Dict[str, Any]:
        """Extract exact per-borrower SHAP values aggregated to business features."""
        row = self.get_borrower_row(loan_id)
        X_one = pd.DataFrame([row[self.feature_cols].to_dict()])
        X_trans = self.preprocessor.transform(X_one)

        if self._is_linear:
            sv = self._explainer.shap_values(X_trans)
        else:
            sv = self._explainer.shap_values(X_trans, check_additivity=False)

        if isinstance(sv, list):
            shap_vec = np.asarray(sv[1], dtype=float).ravel()
        else:
            arr = np.asarray(sv, dtype=float)
            if arr.ndim == 3:
                shap_vec = arr[0, :, 1]
            else:
                shap_vec = arr.ravel()

        raw_series = pd.Series(shap_vec, index=self.transformed_names)
        records: List[Dict[str, Any]] = []

        for feat in NUMERIC_FEATURES:
            col_key = f"num__{feat}"
            s_val = float(raw_series.get(col_key, 0.0))
            records.append(
                {
                    "feature": feat,
                    "display_name": FEATURE_DISPLAY_NAMES.get(feat, feat),
                    "feature_value": _format_feature_value(feat, row[feat]),
                    "shap_value": round(s_val, 4),
                    "abs_shap": round(abs(s_val), 4),
                    "direction": "Increases Risk" if s_val >= 0 else "Mitigates Risk",
                }
            )

        for cat in CATEGORICAL_FEATURES:
            prefix = f"cat__{cat}_"
            matching = [c for c in raw_series.index if c.startswith(prefix)]
            s_val = float(raw_series[matching].sum()) if matching else 0.0
            records.append(
                {
                    "feature": cat,
                    "display_name": FEATURE_DISPLAY_NAMES.get(cat, cat),
                    "feature_value": str(row[cat]),
                    "shap_value": round(s_val, 4),
                    "abs_shap": round(abs(s_val), 4),
                    "direction": "Increases Risk" if s_val >= 0 else "Mitigates Risk",
                }
            )

        shap_df = (
            pd.DataFrame(records)
            .sort_values("abs_shap", ascending=False)
            .reset_index(drop=True)
        )

        risk_drivers = (
            shap_df[shap_df["shap_value"] > 0]
            .sort_values("shap_value", ascending=False)
            .head(top_n)
            .to_dict(orient="records")
        )
        mitigants = (
            shap_df[shap_df["shap_value"] < 0]
            .sort_values("shap_value", ascending=True)
            .head(top_n)
            .to_dict(orient="records")
        )

        pred_pd = float(row["predicted_pd"])
        return {
            "loan_id": str(row["loan_id"]),
            "customer_id": str(row["customer_id"]),
            "city": str(row["city"]),
            "country": str(row["country"]),
            "loan_purpose": str(row["loan_purpose"]),
            "collateral_status": str(row["collateral_status"]),
            "employment_status": str(row["employment_status"]),
            "ead_eur": float(row["ead_eur"]),
            "estimated_lgd": float(row["estimated_lgd"]),
            "predicted_pd": pred_pd,
            "model_expected_loss_eur": float(row["model_expected_loss_eur"]),
            "model_risk_tier": str(row["model_risk_tier"]),
            "alert_flag": int(row["alert_flag"]),
            "optimal_threshold": self.optimal_threshold,
            "dti_ratio": float(row["dti_ratio"]),
            "dscr": float(row["dscr"]),
            "credit_score": int(row["credit_score"]),
            "rolling_3m_avg_dpd": float(row["rolling_3m_avg_dpd"]),
            "latest_utilization_rate": float(row["latest_utilization_rate"]),
            "utilization_trend_6m": float(row["utilization_trend_6m"]),
            "ifrs9_stage": _classify_ifrs9_stage(pred_pd),
            "top_risk_drivers": risk_drivers,
            "top_mitigants": mitigants,
            "shap_df": shap_df,
        }

    def _build_offline_compliance_memo(self, exp: Dict[str, Any]) -> str:
        """Generate a deterministic, audit-ready EBA/IFRS 9 compliance risk memo."""
        tier = exp["model_risk_tier"]
        pd_pct = exp["predicted_pd"] * 100.0
        lgd_pct = exp["estimated_lgd"] * 100.0

        driver_lines = [
            f"- **{d['display_name']}** (`{d['feature_value']}`): `{d['shap_value']:+.4f}` log-odds contribution (elevates default risk)"
            for d in exp["top_risk_drivers"]
        ] or ["- No material positive risk drivers identified."]

        mitigant_lines = [
            f"- **{m['display_name']}** (`{m['feature_value']}`): `{m['shap_value']:+.4f}` log-odds contribution (offsets risk)"
            for m in exp["top_mitigants"]
        ] or ["- No material risk-mitigating factors identified."]

        if tier in ("Critical", "High"):
            actions = [
                "1. **Immediate Credit Officer Outreach (48h SLA):** Initiate proactive borrower liquidity review under EBA Early-Warning Guidelines.",
                "2. **Forbearance & Restructuring Assessment:** Evaluate term extension, temporary interest-only relief, or consolidated repayment schedule prior to 90+ DPD.",
                "3. **Limit & Collateral Controls:** Freeze uncommitted revolving credit lines and verify collateral valuation / guarantee perfection.",
                "4. **IFRS 9 Provisioning Review:** Escalate facility to Credit Risk Committee for Stage 2/3 Expected Credit Loss (ECL) provisioning.",
            ]
        elif tier == "Medium":
            actions = [
                "1. **Automated Watchlist Monitoring:** Track monthly DPD and utilization velocity over the next 90 days.",
                "2. **Preventive Advisory:** Offer automated payment reminders or debt-service optimization if utilization rises >5 pp.",
                "3. **Quarterly IFRS 9 SICR Re-scoring:** Re-evaluate staging at next reporting cut-off.",
            ]
        else:
            actions = [
                "1. **Standard Performing Servicing:** Maintain automated monitoring under Stage 1 (12-month ECL).",
                "2. **Annual Credit Review:** No manual intervention required unless early-warning threshold is breached.",
            ]

        memo = (
            f"# Credit Risk Early-Warning & Compliance Memo — {exp['loan_id']}\n\n"
            f"**Borrower ID:** `{exp['customer_id']}` (Anonymized) — {exp['city']}, {exp['country']}  \n"
            f"**Facility:** {exp['loan_purpose']} | {exp['collateral_status']} | Employment: {exp['employment_status']}  \n"
            f"**Model Engine:** {self.model_name} (Alert Cutoff: `{exp['optimal_threshold']:.2f}`) | **Mode:** Deterministic Compliance Engine\n\n"
            f"## 1. Executive Risk Quantification\n"
            f"| Risk Metric | Value |\n"
            f"| :--- | :--- |\n"
            f"| **Predicted 12M PD** | **{pd_pct:.2f}%** (`{tier}` Risk Tier) |\n"
            f"| **Exposure at Default (EAD)** | `EUR {exp['ead_eur']:,.2f}` |\n"
            f"| **Loss Given Default (LGD)** | `{lgd_pct:.1f}%` |\n"
            f"| **Model Expected Loss (EL = PD × LGD × EAD)** | **`EUR {exp['model_expected_loss_eur']:,.2f}`** |\n"
            f"| **DTI / DSCR / Credit Score** | `{exp['dti_ratio']:.1%}` / `{exp['dscr']:.2f}x` / `{exp['credit_score']}` |\n"
            f"| **Live Behavioral EWS Telemetry** | `Rolling 3M DPD: {exp['rolling_3m_avg_dpd']:.1f}d` \\| `Util: {exp['latest_utilization_rate']:.1%}` \\| `6M Trend: {exp['utilization_trend_6m']:+.1%}` |\n"
            f"| **Indicative IFRS 9 Stage** | {exp['ifrs9_stage']} |\n\n"
            f"## 2. Primary SHAP Risk Drivers (Why Risk Is Elevated)\n"
            + "\n".join(driver_lines)
            + "\n\n## 3. Key Risk Mitigants\n"
            + "\n".join(mitigant_lines)
            + "\n\n## 4. Recommended Credit Officer Actions (EBA / Basel Alignment)\n"
            + "\n".join(actions)
            + "\n"
        )
        return memo

    def _call_optional_llm(self, prompt_text: str, provider: str) -> Optional[str]:
        """Attempt optional LLM memo refinement if API key is configured in .env."""
        if provider == "gemini":
            api_key = os.getenv("GEMINI_API_KEY", "").strip()
            if not api_key:
                return None
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                "gemini-2.5-flash:generateContent"
            )
            payload = {
                "contents": [{"parts": [{"text": prompt_text}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 700},
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return data["candidates"][0]["content"]["parts"][0]["text"]
            except (urllib.error.URLError, KeyError, IndexError, TimeoutError):
                return None

        if provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY", "").strip()
            if not api_key:
                return None
            url = "https://api.openai.com/v1/chat/completions"
            payload = {
                "model": "gpt-4o-mini",
                "temperature": 0.2,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a Senior Credit Risk Officer at a Tier-1 European bank writing concise compliance memos.",
                    },
                    {"role": "user", "content": prompt_text},
                ],
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
            except (urllib.error.URLError, KeyError, IndexError, TimeoutError):
                return None

        return None

    def generate_risk_memo(
        self,
        loan_id: str,
        provider: Optional[str] = None,
    ) -> str:
        """Generate an executive Risk Memo using configured LLM or offline compliance fallback."""
        chosen_provider = (provider or os.getenv("LLM_PROVIDER", "offline")).strip().lower()
        exp = self.explain_borrower(loan_id=loan_id, top_n=5)
        deterministic_memo = self._build_offline_compliance_memo(exp)

        if chosen_provider in ("gemini", "openai"):
            llm_prompt = (
                "Rewrite and polish the following European banking credit risk memo for a "
                "Credit Committee loan officer without changing any numbers, Loan ID, PD, EAD, "
                "LGD, Expected Loss, or SHAP values:\n\n"
                + deterministic_memo
            )
            llm_text = self._call_optional_llm(llm_prompt, chosen_provider)
            required_markers = (
                exp["loan_id"],
                f"{exp['predicted_pd'] * 100.0:.2f}%",
                f"{exp['model_expected_loss_eur']:,.2f}",
            )
            if llm_text and all(marker in llm_text for marker in required_markers):
                return llm_text

        return deterministic_memo

    def format_breach_alert(
        self,
        top_n: int = 10,
        pd_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Format an automated Critical-Risk Portfolio Breach alert payload."""
        cutoff = float(pd_threshold if pd_threshold is not None else max(0.45, self.optimal_threshold))
        breaches = (
            self.scored_df[self.scored_df["predicted_pd"] >= cutoff]
            .sort_values("model_expected_loss_eur", ascending=False)
            .copy()
        )
        top_breaches = breaches.head(top_n)

        recipient = (
            os.getenv("ALERT_RECIPIENT_EMAIL", "").strip()
            or "risk-alerts@portfolio.local"
        )
        sender = os.getenv("SMTP_USER", "risk-ews-alerts@portfolio.local").strip() or "risk-ews-alerts@portfolio.local"
        subject = (
            f"[EARLY-WARNING BREACH] {len(breaches):,} Critical Loans Above "
            f"{cutoff:.0%} PD | EUR {breaches['model_expected_loss_eur'].sum():,.0f} EL"
        )

        lines = [
            f"To: {recipient}",
            f"From: {sender}",
            f"Subject: {subject}",
            "",
            "BNP PARIBAS PORTFOLIO EARLY-WARNING BREACH SUMMARY",
            "=" * 64,
            f"Model Engine           : {self.model_name}",
            f"Breach PD Threshold    : {cutoff:.2%}",
            f"Breaching Facilities   : {len(breaches):,}",
            f"Total Breached EAD     : EUR {breaches['ead_eur'].sum():,.2f}",
            f"Total Breached EL      : EUR {breaches['model_expected_loss_eur'].sum():,.2f}",
            "",
            f"Top {len(top_breaches)} Priority Facilities (Ranked by Expected Loss):",
            top_breaches[
                [
                    "loan_id",
                    "customer_id",
                    "city",
                    "loan_purpose",
                    "predicted_pd",
                    "ead_eur",
                    "model_expected_loss_eur",
                ]
            ].to_string(index=False),
            "",
            "Action Required: Review top breached exposures in Streamlit Risk Copilot.",
        ]
        body = "\n".join(lines)
        return {
            "recipient": recipient,
            "sender": sender,
            "subject": subject,
            "breach_count": int(len(breaches)),
            "breach_ead_eur": round(float(breaches["ead_eur"].sum()), 2),
            "breach_el_eur": round(float(breaches["model_expected_loss_eur"].sum()), 2),
            "body": body,
        }

    def send_breach_alert(
        self,
        top_n: int = 10,
        pd_threshold: Optional[float] = None,
        dry_run: bool = True,
    ) -> Dict[str, Any]:
        """Format and optionally send breach alert email (defaults strictly to dry_run=True)."""
        payload = self.format_breach_alert(top_n=top_n, pd_threshold=pd_threshold)
        if dry_run:
            payload["status"] = "DRY_RUN_ONLY (No external email sent)"
            return payload

        smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com").strip()
        smtp_port = int(os.getenv("SMTP_PORT", "587"))
        smtp_user = os.getenv("SMTP_USER", "").strip()
        smtp_pass = os.getenv("SMTP_APP_PASSWORD", "").strip()
        env_recipient = os.getenv("ALERT_RECIPIENT_EMAIL", "").strip()

        if not env_recipient or env_recipient.lower().endswith(".local"):
            payload["status"] = (
                "SKIPPED_MISSING_RECIPIENT_CONFIG (Configure valid ALERT_RECIPIENT_EMAIL in .env)"
            )
            return payload

        if not smtp_user or not smtp_pass:
            payload["status"] = (
                "SKIPPED_MISSING_CREDENTIALS (Configure SMTP_USER & SMTP_APP_PASSWORD in .env)"
            )
            return payload

        msg = EmailMessage()
        msg["Subject"] = payload["subject"]
        msg["From"] = smtp_user
        msg["To"] = payload["recipient"]
        msg.set_content(payload["body"])

        with smtplib.SMTP(smtp_host, smtp_port, timeout=20) as server:
            server.starttls()
            server.login(smtp_user, smtp_pass)
            server.send_message(msg)

        payload["status"] = f"SENT_TO_{payload['recipient']}"
        return payload


def main() -> None:
    """CLI entrypoint for borrower SHAP inspection, Risk Memo generation, and dry-run alerts."""
    parser = argparse.ArgumentParser(
        description="AI Risk Memo Copilot & Critical Breach Alert CLI"
    )
    parser.add_argument(
        "--loan-id",
        type=str,
        default=None,
        help="Target Loan ID to explain (defaults to highest-EL Critical loan).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Format alert email without sending external SMTP (default).",
    )
    parser.add_argument(
        "--send-live",
        action="store_true",
        help="Actually transmit SMTP alert email using .env credentials.",
    )
    parser.add_argument(
        "--save-sample-memo",
        action="store_true",
        help="Save generated Risk Memo to dashboard/assets/sample_ai_risk_memo.md.",
    )
    args = parser.parse_args()

    copilot = RiskCopilot()
    target_loan_id = args.loan_id
    if target_loan_id is None:
        top_row = (
            copilot.scored_df.sort_values("model_expected_loss_eur", ascending=False)
            .iloc[0]
        )
        target_loan_id = str(top_row["loan_id"])

    memo = copilot.generate_risk_memo(target_loan_id)
    if args.save_sample_memo:
        memo_path = PROJECT_ROOT / "dashboard" / "assets" / "sample_ai_risk_memo.md"
        memo_path.write_text(memo, encoding="utf-8")

    is_dry_run = not args.send_live
    alert_result = copilot.send_breach_alert(top_n=10, dry_run=is_dry_run)

    print("=" * 78)
    print("AI RISK MEMO COPILOT & DRY-RUN ALERT VERIFICATION - PHASE 4B REPORT")
    print("=" * 78)
    print(memo)
    print("-" * 78)
    print(f"Alert Status : {alert_result['status']}")
    print(alert_result["body"])
    print("=" * 78)


if __name__ == "__main__":
    main()
