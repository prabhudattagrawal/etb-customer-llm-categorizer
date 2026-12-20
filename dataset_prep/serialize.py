"""Turns one customer row into the text the model reads, and builds the training target."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import inr_exact, yn


def merchants_list(v):
    if isinstance(v, (list, tuple)):
        return list(v)
    return [m for m in str(v).split("|") if m]


def serialize(r):
    sav = (f"yes, avg bal {inr_exact(r.savings_avg_bal)}, salary credit: {yn(r.salary_credit)}"
           if r.has_savings else "no")
    return (
        f"Tenure: {int(r.tenure_months)}m | Limit: {inr_exact(r.cc_limit)} | Util: {int(r.util_pct)}%\n"
        f"Spend 6m: {inr_exact(r.spend_6m)} (trend {int(r.spend_trend_pct):+d}%) | Txns 6m: {int(r.n_txn_6m)}\n"
        f"Top merchants: {', '.join(merchants_list(r.top_merchants))}\n"
        f"Payment: {r.pay_behaviour}, autopay {yn(r.autopay)}, repay {int(r.repay_ratio_pct)}%\n"
        f"Savings a/c: {sav}\n"
        f"Digital share: {int(r.digital_share_pct)}% | Intl share: {int(r.intl_share_pct)}% | "
        f"Cash adv 6m: {inr_exact(r.cash_adv_6m)} | EMI: {yn(r.emi_active)}\n"
        f"Delinquency 12m: {int(r.dpd_12m)}"
    )


def target_text(facts, category, risk_flag=None, segment=None):
    """Assistant answer. With ``risk_flag``/``segment`` (v1.5.0) the two parts are
    written on their own lines before the combined ``Category:`` line."""
    lines = ["Thoughts: " + "; ".join(facts) + "."]
    if risk_flag is not None:
        lines.append("Risk flag: " + yn(risk_flag))
    if segment is not None:
        lines.append("Segment: " + segment)
    lines.append("Category: " + category)
    return "\n".join(lines)
