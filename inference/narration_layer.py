"""XGBoost narration layer — template-based rationale generation.

This module generates natural-language rationales from XGBoost predictions
using deterministic templates based on feature values and the labelling rules
(thresholds come from ``config.RULES``).
It provides the "explainability" path without requiring an LLM for every row.

Usage:
    from inference.narration_layer import NarrationLayer
    narrator = NarrationLayer()
    result = narrator.narrate(customer_dict)
"""
from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

import config
from baseline.features import feature_matrix
from dataset_prep.serialize import serialize


class NarrationLayer:
    """Generate human-readable rationales for XGBoost predictions."""

    def __init__(self, model_path=None):
        self.model_path = model_path or config.BASELINE_DIR / "xgb_model.json"
        self._model = None
        self._le = None
        self._feature_names = None

    @property
    def model(self):
        if self._model is None:
            self._model = XGBClassifier()
            self._model.load_model(str(self.model_path))
            # Get feature names from training data
            train_df = pd.read_parquet(config.PROCESSED_DIR / "train.parquet", engine="pyarrow")
            self._feature_names = feature_matrix(train_df).columns.tolist()
        return self._model

    @property
    def label_encoder(self):
        if self._le is None:
            self._le = LabelEncoder().fit(config.CATEGORIES)
        return self._le

    def predict(self, customer: dict | pd.Series) -> tuple[str, np.ndarray]:
        """Return predicted category and class probabilities."""
        if isinstance(customer, dict):
            customer = pd.Series(customer)

        X = feature_matrix(pd.DataFrame([customer]))
        probs = self.model.predict_proba(X)[0]
        pred_idx = np.argmax(probs)
        category = self.label_encoder.inverse_transform([pred_idx])[0]
        # Return probs in the label_encoder's class order (alphabetical, matching XGBoost training)
        return category, probs

    def get_top_features(self, customer: pd.Series, top_n: int = 3) -> list[tuple[str, float]]:
        """Top features pushing this customer towards the predicted category.

        Uses XGBoost's per-row SHAP contributions (``pred_contribs``) for the
        predicted class, so the list explains this prediction rather than the
        model's global feature importance. Only positive contributions are kept.
        """
        import xgboost as xgb

        if isinstance(customer, dict):
            customer = pd.Series(customer)

        X = feature_matrix(pd.DataFrame([customer]))
        contribs = self.model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
        probs = self.model.predict_proba(X)[0]
        row = np.asarray(contribs)[0]
        if row.ndim == 2:                       # multiclass: (classes, features + bias)
            row = row[int(np.argmax(probs))]
        pairs = sorted(zip(X.columns, row[:-1]), key=lambda item: item[1], reverse=True)
        return [(name, float(val)) for name, val in pairs[:top_n] if val > 0]

    def narrate(self, customer: dict | pd.Series) -> dict:
        """Generate a structured explanation for the prediction."""
        if isinstance(customer, dict):
            customer = pd.Series(customer)

        category, probs = self.predict(customer)
        confidence = float(np.max(probs))
        top_features = self.get_top_features(customer)

        # Build rationale parts
        rationale_parts = []

        # Category-specific rationale based on rules
        if category == "Early-Warning":
            dpd = int(customer.get("dpd_12m", 0))
            util = int(customer.get("util_pct", 0))
            trend = int(customer.get("spend_trend_pct", 0))
            # Same cutoffs as labelling/rules.py: dpd >= risk_dpd_alone flags a customer
            # by itself; a single missed payment also needs high util or a falling trend.
            rules = config.RULES
            parts = []
            if dpd > 0:
                parts.append(f"{dpd} delinquency event(s) in 12m")
            if util >= rules["risk_util"]:
                parts.append(f"high utilisation {util}%")
            if trend <= rules["risk_trend"]:
                parts.append(f"declining spend trend {trend}%")
            rationale_parts.append("; ".join(parts) if parts else "delinquency and risk signals present")

        elif category == "Dormant":
            txn = int(customer.get("n_txn_6m", 0))
            spend = int(customer.get("spend_6m", 0))
            rationale_parts.append(f"low activity: {txn} transactions, ₹{spend:,} spend in 6m")

        elif category == "Revolver":
            util = int(customer.get("util_pct", 0))
            repay = int(customer.get("repay_ratio_pct", 0))
            pay = customer.get("pay_behaviour", "unknown")
            rationale_parts.append(f"utilisation {util}%, repays {repay}% ({pay})")

        elif category == "Affluent Transactor":
            spend = int(customer.get("spend_6m", 0))
            repay = int(customer.get("repay_ratio_pct", 0))
            util = int(customer.get("util_pct", 0))
            rationale_parts.append(f"high spend ₹{spend:,} with full repayment ({repay}%), low util {util}%")

        elif category == "Salary-Primary Digital":
            salary = customer.get("salary_credit", False)
            digital = int(customer.get("digital_share_pct", 0))
            bal = int(customer.get("savings_avg_bal", 0))
            parts = []
            if salary:
                parts.append("salary credited")
            parts.append(f"{digital}% digital transactions")
            if bal > 0:
                parts.append(f"avg balance ₹{bal:,}")
            rationale_parts.append("; ".join(parts))

        else:  # Steady Mainstream
            spend = int(customer.get("spend_6m", 0))
            util = int(customer.get("util_pct", 0))
            repay = int(customer.get("repay_ratio_pct", 0))
            rationale_parts.append(f"balanced usage: ₹{spend:,} spend, {util}% util, {repay}% repay")

        # Add confidence note
        if confidence < 0.7:
            confidence_note = "low confidence — review recommended"
        elif confidence < 0.9:
            confidence_note = "moderate confidence"
        else:
            confidence_note = "high confidence"

        return {
            "category": category,
            "confidence": round(confidence, 3),
            "confidence_note": confidence_note,
            "rationale": "; ".join(rationale_parts) + ".",
            "top_features": [{"feature": f, "contribution": round(float(c), 4)} for f, c in top_features],
            "probabilities": {
                str(cat): round(float(p), 4) for cat, p in zip(self.label_encoder.classes_, probs)
            },
        }

    def format_thoughts(self, result: dict) -> str:
        """Format result as 'Thoughts: ... Category: ...' (no Risk flag / Segment lines)."""
        return f"Thoughts: {result['rationale']} ({result['confidence_note']}).\nCategory: {result['category']}"


def main():
    """Demo: narrate a sample customer."""
    sample = {
        "customer_id": "DEMO_001",
        "tenure_months": 72,
        "cc_limit": 250000,
        "util_pct": 24,
        "spend_6m": 180000,
        "spend_trend_pct": 8,
        "n_txn_6m": 64,
        "top_merchants": "Amazon|Swiggy|Airtel",
        "pay_behaviour": "full",
        "repay_ratio_pct": 100,
        "autopay": True,
        "has_savings": True,
        "savings_avg_bal": 450000,
        "salary_credit": True,
        "digital_share_pct": 78,
        "intl_share_pct": 6,
        "cash_adv_6m": 0,
        "emi_active": False,
        "dpd_12m": 0,
    }

    narrator = NarrationLayer()
    result = narrator.narrate(sample)

    print("=" * 60)
    print("XGBOOST NARRATION LAYER")
    print("=" * 60)
    print(f"\nCustomer: {sample['customer_id']}")
    print(f"Prediction: {result['category']} (confidence: {result['confidence']:.1%})")
    print(f"Rationale: {result['rationale']}")
    print(f"\nTop features: {result['top_features']}")
    print(f"\nFormatted output:\n{narrator.format_thoughts(result)}")


if __name__ == "__main__":
    main()