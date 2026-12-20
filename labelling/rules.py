"""The taxonomy lives here; thresholds live in config.RULES.

v1.5.0: two independent answers per customer.
  * risk flag: Early-Warning or not (missed payments, with or without stress signals)
  * segment:   Dormant, Revolver, Affluent Transactor, Salary-Primary Digital or
               Steady Mainstream (first match wins; ignores delinquency)
The combined category is Early-Warning when flagged, otherwise the segment, which
reproduces the six-way label of earlier versions.

Facts become the 'Thoughts' the model learns to write: risk facts (when flagged)
followed by the segment's facts. Amounts are exact (``inr_exact``) to match the prompt.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from utils import inr_exact

R = config.RULES
EW_DPD_ALONE = R["risk_dpd_alone"]   # kept for backward compatibility


def risk_flag(r):
    return bool(r.dpd_12m >= R["risk_dpd_alone"]
                or (r.dpd_12m >= 1 and (r.util_pct >= R["risk_util"]
                                        or r.spend_trend_pct <= R["risk_trend"])))


def segment(r):
    if r.n_txn_6m <= R["dormant_txn"] or r.spend_6m <= R["dormant_spend"]:
        return "Dormant"
    if r.util_pct >= R["revolver_util"] and r.pay_behaviour != "full":
        return "Revolver"
    if (r.pay_behaviour == "full" and r.spend_6m >= R["affluent_spend"]
            and r.util_pct < R["affluent_util"]):
        return "Affluent Transactor"
    if (r.has_savings and r.salary_credit and r.digital_share_pct >= R["digital_share"]
            and r.pay_behaviour != "minimum"):
        return "Salary-Primary Digital"
    return "Steady Mainstream"


def combine(flag, seg):
    return config.RISK_LABEL if flag else seg


def risk_facts(r):
    return [
        f"{int(r.dpd_12m)} delinquency event(s) in 12m",
        f"utilisation {int(r.util_pct)}%",
        f"spend trend {int(r.spend_trend_pct):+d}%",
    ]


def segment_facts(seg, r):
    if seg == "Dormant":
        return [f"only {int(r.n_txn_6m)} transactions in 6m", f"spend {inr_exact(r.spend_6m)}"]
    if seg == "Revolver":
        return [
            f"utilisation {int(r.util_pct)}%",
            f"repays only {int(r.repay_ratio_pct)}% of the bill",
            f"{r.pay_behaviour} payments",
        ]
    if seg == "Affluent Transactor":
        return [
            f"pays in full (repay {int(r.repay_ratio_pct)}%)",
            f"spend {inr_exact(r.spend_6m)} in 6m",
            f"utilisation {int(r.util_pct)}%",
        ]
    if seg == "Salary-Primary Digital":
        return [
            "salary credited to savings a/c",
            f"{r.pay_behaviour} payments",
            f"digital share {int(r.digital_share_pct)}%",
            f"avg balance {inr_exact(r.savings_avg_bal)}",
        ]
    return [
        f"spend {inr_exact(r.spend_6m)} in 6m",
        f"utilisation {int(r.util_pct)}%",
        f"repay {int(r.repay_ratio_pct)}%",
    ]


def facts_for(flag, seg, r):
    """Thoughts facts: risk facts first when flagged, then the segment's facts (deduplicated)."""
    facts = (risk_facts(r) if flag else []) + segment_facts(seg, r)
    return list(dict.fromkeys(facts))


def category_facts(category, r):
    """Facts for a combined category (kept for older callers)."""
    if category == config.RISK_LABEL:
        return risk_facts(r)
    return segment_facts(category, r)


def rule_category(r):
    return combine(risk_flag(r), segment(r))


def label_parts(r):
    """(risk_flag, segment, category, facts) for one customer."""
    flag, seg = risk_flag(r), segment(r)
    return flag, seg, combine(flag, seg), facts_for(flag, seg, r)


def label_row(r):
    """(category, facts) — the interface the notebook and older scripts use."""
    _, _, category, facts = label_parts(r)
    return category, facts
