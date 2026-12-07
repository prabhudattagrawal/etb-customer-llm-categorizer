"""Raw (non-text) feature matrix for the XGBoost baseline."""
import pandas as pd

FEATS = ["tenure_months", "cc_limit", "util_pct", "spend_6m", "spend_trend_pct", "n_txn_6m",
         "repay_ratio_pct", "savings_avg_bal", "digital_share_pct", "intl_share_pct",
         "cash_adv_6m", "dpd_12m", "autopay", "has_savings", "salary_credit", "emi_active",
         "pay_code"]


def feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    X = frame.copy()
    X["pay_code"] = X["pay_behaviour"].map({"full": 0, "partial": 1, "minimum": 2})
    return X[FEATS].astype(float)
