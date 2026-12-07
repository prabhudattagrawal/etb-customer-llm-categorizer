"""The taxonomy lives here. Edit label_row to change categories (and update config.CATEGORIES).

Each rule returns (category, facts). The facts become the 'Thoughts' the model learns to write.
Rules are checked top to bottom; the first match wins.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import inr


def label_row(r):
    if r.dpd_12m >= 1 and (r.util_pct >= 75 or r.spend_trend_pct <= -25):
        return "Early-Warning", [
            f"{int(r.dpd_12m)} delinquency event(s) in 12m",
            f"utilisation {int(r.util_pct)}%",
            f"spend trend {int(r.spend_trend_pct):+d}%",
        ]
    if r.n_txn_6m <= 6 or r.spend_6m <= 10000:
        return "Dormant", [f"only {int(r.n_txn_6m)} transactions in 6m", f"spend {inr(r.spend_6m)}"]
    if r.util_pct >= 60 and r.pay_behaviour != "full":
        return "Revolver", [
            f"utilisation {int(r.util_pct)}%",
            f"repays only {int(r.repay_ratio_pct)}% of the bill",
            f"{r.pay_behaviour} payments",
        ]
    if r.pay_behaviour == "full" and r.spend_6m >= 150000 and r.util_pct < 40:
        return "Affluent Transactor", [
            f"pays in full (repay {int(r.repay_ratio_pct)}%)",
            f"spend {inr(r.spend_6m)} in 6m",
            f"utilisation {int(r.util_pct)}%",
        ]
    if r.has_savings and r.salary_credit and r.digital_share_pct >= 60:
        return "Salary-Primary Digital", [
            "salary credited to savings a/c",
            f"digital share {int(r.digital_share_pct)}%",
            f"avg balance {inr(r.savings_avg_bal)}",
        ]
    return "Steady Mainstream", [
        f"spend {inr(r.spend_6m)} in 6m",
        f"utilisation {int(r.util_pct)}%",
        f"repay {int(r.repay_ratio_pct)}%",
    ]
