"""Step 1: generate synthetic ETB credit-card customers.

Writes the project's fixed raw-data schema to data/raw/customers.parquet.
Parquet requires pyarrow (added to requirements.txt). Existing files are
preserved unless --force is supplied. Synthetic profiles
are simulation assumptions, not business-approved segments or real-data proxies.
Use these data for software/pipeline checks and controlled experiments only;
never treat synthetic metrics as evidence of production performance.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config

# Merchant names are synthetic categorical feature values, not transaction data.
MERCHANTS = {
    "travel": ["Indigo", "MakeMyTrip", "Vistara"],
    "ecommerce": ["Amazon", "Flipkart", "Myntra"],
    "food": ["Swiggy", "Zomato", "BigBasket"],
    "fuel": ["HPCL", "IOCL", "BPCL"],
    "utilities": ["Airtel", "Tata Power", "BESCOM"],
    "electronics": ["Croma", "Reliance Digital"],
    "fashion": ["Lifestyle", "Westside"],
    "entertainment": ["BookMyShow", "Netflix"],
    "health": ["Apollo Pharmacy", "Tata 1mg"],
    "education": ["Coursera", "Udemy"],
}

# Latent generator profiles. These are not the six target labels and are not
# emitted in the CSV. Profile weights sum to 1.0. Parameters intentionally
# overlap so profile membership cannot be trivially recovered from one field.
# limit=(mean,sd); spend=(mean,sd); txn=(mean,sd); util=(beta a,b);
# digital=(beta a,b); trend=(mean,sd); pay=(full,partial,minimum).
PROFILES: dict[str, dict[str, Any]] = {
    "high_value_full_payer": dict(w=.14, limit=(420_000, 150_000), spend=(190_000, 100_000), txn=(75, 30), util=(2.8, 8.0), pay=(.76,.17,.07), savings=.82, salary=.66, digital=(6,3), dpd=.025, trend=(7,18), intl=(2.4,10), merchant=("travel","ecommerce","fashion","electronics","entertainment"), cash=.015, emi=.12),
    "credit_reliant": dict(w=.19, limit=(170_000, 65_000), spend=(105_000, 55_000), txn=(48,22), util=(5.5,3.8), pay=(.10,.36,.54), savings=.48, salary=.42, digital=(4,4), dpd=.20, trend=(-1,20), intl=(1.2,15), merchant=("utilities","fuel","food","ecommerce","health"), cash=.22, emi=.43),
    "salary_led_digital": dict(w=.19, limit=(230_000, 75_000), spend=(105_000, 50_000), txn=(68,25), util=(3.5,5.8), pay=(.59,.30,.11), savings=.97, salary=.91, digital=(8,2.2), dpd=.035, trend=(5,16), intl=(1.2,13), merchant=("food","ecommerce","utilities","entertainment","education"), cash=.025, emi=.18),
    "low_activity": dict(w=.14, limit=(145_000, 65_000), spend=(12_000, 13_000), txn=(8,8), util=(1.3,10), pay=(.68,.23,.09), savings=.57, salary=.34, digital=(3,4.5), dpd=.045, trend=(-18,35), intl=(.7,12), merchant=("utilities","fuel","health"), cash=.025, emi=.10),
    "payment_stress": dict(w=.10, limit=(135_000, 55_000), spend=(75_000, 42_000), txn=(42,20), util=(7.0,3.0), pay=(.04,.28,.68), savings=.34, salary=.27, digital=(3.8,3.8), dpd=.52, trend=(-20,28), intl=(.7,15), merchant=("fuel","utilities","food","health"), cash=.30, emi=.48),
    "mass_market_mixed": dict(w=.24, limit=(190_000, 75_000), spend=(72_000, 40_000), txn=(52,24), util=(4.2,5.2), pay=(.39,.40,.21), savings=.70, salary=.58, digital=(5,4), dpd=.075, trend=(2,19), intl=(1.0,14), merchant=("food","ecommerce","fuel","utilities","entertainment","health"), cash=.08, emi=.24),
}

EXPECTED_COLUMNS = [
    "customer_id", "tenure_months", "cc_limit", "util_pct", "spend_6m",
    "spend_trend_pct", "n_txn_6m", "top_merchants", "pay_behaviour",
    "repay_ratio_pct", "autopay", "has_savings", "savings_avg_bal",
    "salary_credit", "digital_share_pct", "intl_share_pct", "cash_adv_6m",
    "emi_active", "dpd_12m",
]


def _validate_merchant_keys() -> None:
    """Ensure every merchant category used in profiles exists in MERCHANTS."""
    merchant_categories = set(MERCHANTS.keys())
    for name, prof in PROFILES.items():
        for cat in prof.get("merchant", ()):
            if cat not in merchant_categories:
                raise ValueError(
                    f"Profile '{name}' uses unknown merchant category '{cat}'. "
                    f"Available: {sorted(merchant_categories)}"
                )


# Run once at import so typos are caught immediately.
_validate_merchant_keys()


def sample_truncated_normal(rng: np.random.Generator, mean: float, sd: float,
                            low: float, high: float, attempts: int = 100) -> float:
    """Sample within bounds without accumulating probability at clipped edges."""
    if sd <= 0 or low > high:
        raise ValueError("Invalid truncated-normal parameters")
    for _ in range(attempts):
        value = rng.normal(mean, sd)
        if low <= value <= high:
            return float(value)
    # Fallback is rare for the configured distributions; avoids an unbounded loop.
    return float(np.clip(rng.normal(mean, sd), low, high))


def sample_beta_pct(rng: np.random.Generator, params: tuple[float, float]) -> int:
    return int(np.clip(round(rng.beta(*params) * 100), 0, 100))


def make_customer(rng: np.random.Generator, profile_name: str) -> dict[str, Any]:
    p = PROFILES[profile_name]

    tenure = int(rng.integers(1, 181))
    cc_limit = int(round(sample_truncated_normal(rng, *p["limit"], 30_000, 1_500_000) / 10_000) * 10_000)
    cc_limit = max(30_000, cc_limit)

    # Six-month card spend and transaction count are generated together via a
    # per-transaction ticket size. This creates a sensible dependency while
    # allowing wide variation in basket size and customer activity.
    n_txn = int(round(sample_truncated_normal(rng, *p["txn"], 0, 1_500)))
    ticket_mean = max(250, p["spend"][0] / max(p["txn"][0], 1))
    ticket = sample_truncated_normal(rng, ticket_mean, ticket_mean * .65, 100, 100_000)
    spend_from_activity = n_txn * ticket
    spend_anchor = sample_truncated_normal(rng, *p["spend"], 0, 1_200_000)
    # Blend activity-driven spend and profile anchor; the latter keeps the
    # synthetic distributions broad rather than deterministic.
    spend_6m = int(round(.60 * spend_from_activity + .40 * spend_anchor))
    spend_6m = int(np.clip(spend_6m, 0, 1_500_000))

    # Point-in-time utilisation is correlated with the profile and six-month
    # spend, but is not equated to spend / limit (different time horizons).
    util_profile = sample_beta_pct(rng, p["util"])
    util_spend_signal = min(100, int(round(100 * spend_6m / max(cc_limit * 6, 1))))
    util_pct = int(np.clip(round(.78 * util_profile + .22 * util_spend_signal + rng.normal(0, 7)), 0, 100))

    pay = str(rng.choice(["full", "partial", "minimum"], p=p["pay"]))
    repay_ratio = (100 if pay == "full" else int(rng.integers(30, 91)) if pay == "partial" else int(rng.integers(5, 16)))

    has_savings = bool(rng.random() < p["savings"])
    salary_credit = bool(has_savings and rng.random() < p["salary"])
    if not has_savings:
        savings_balance = 0
    elif salary_credit:
        savings_balance = int(np.clip(rng.lognormal(11.4, .85), 1_000, 7_500_000))
    else:
        savings_balance = int(np.clip(rng.lognormal(9.9, 1.05), 1_000, 5_000_000))

    # Autopay propensity relates to repayment habit and salary-credit linkage,
    # but stays probabilistic so it is not a direct proxy for a class.
    autopay_prob = {"full": .67, "partial": .40, "minimum": .27}[pay]
    autopay_prob += .12 if salary_credit else 0
    autopay = bool(rng.random() < min(.95, autopay_prob))

    n_merchant_categories = int(rng.integers(1, min(4, len(p["merchant"])) + 1))
    categories = list(rng.choice(p["merchant"], size=n_merchant_categories, replace=False))
    top_merchants = "|".join(str(rng.choice(MERCHANTS[c])) for c in categories)

    digital_share = sample_beta_pct(rng, p["digital"])
    intl_share = int(np.clip(round(rng.beta(1.2, p["intl"][1]) * 100 * p["intl"][0]), 0, 100))

    cash_advance = 0
    if rng.random() < p["cash"]:
        cash_advance = int(np.clip(rng.lognormal(8.8, 1.0), 500, min(300_000, cc_limit * 1.5)))
    emi_active = bool(rng.random() < p["emi"])

    # DPD count is a zero-inflated count, with elevated event rate in stressed
    # profiles and a low but nonzero background rate in other profiles.
    if rng.random() < p["dpd"]:
        dpd_12m = int(np.clip(rng.poisson(1.25) + 1, 1, 12))
    else:
        dpd_12m = 0

    # A modest negative association between delinquency and spend trend,
    # without making either feature a deterministic rule.
    trend = sample_truncated_normal(rng, *p["trend"], -100, 300)
    if dpd_12m > 0:
        trend -= min(18, dpd_12m * 3) + rng.normal(0, 5)
    spend_trend_pct = int(np.clip(round(trend), -100, 300))

    return {
        "tenure_months": tenure,
        "cc_limit": cc_limit,
        "util_pct": util_pct,
        "spend_6m": spend_6m,
        "spend_trend_pct": spend_trend_pct,
        "n_txn_6m": n_txn,
        "top_merchants": top_merchants,
        "pay_behaviour": pay,
        "repay_ratio_pct": repay_ratio,
        "autopay": autopay,
        "has_savings": has_savings,
        "savings_avg_bal": savings_balance,
        "salary_credit": salary_credit,
        "digital_share_pct": digital_share,
        "intl_share_pct": intl_share,
        "cash_adv_6m": cash_advance,
        "emi_active": emi_active,
        "dpd_12m": dpd_12m,
    }


def validate_dataset(df: pd.DataFrame) -> None:
    """Fail before writing if schema or basic business invariants are violated."""
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"Schema mismatch. Expected {EXPECTED_COLUMNS}; got {list(df.columns)}")
    if df["customer_id"].duplicated().any():
        raise ValueError("customer_id values must be unique")
    numeric_ranges = {
        "tenure_months": (1, 180), "cc_limit": (30_000, 1_500_000),
        "util_pct": (0, 100), "spend_6m": (0, 1_500_000),
        "spend_trend_pct": (-100, 300), "n_txn_6m": (0, 1_500),
        "repay_ratio_pct": (5, 100), "savings_avg_bal": (0, 7_500_000),
        "digital_share_pct": (0, 100), "intl_share_pct": (0, 100),
        "cash_adv_6m": (0, 300_000), "dpd_12m": (0, 12),
    }
    for column, (low, high) in numeric_ranges.items():
        if not df[column].between(low, high).all():
            raise ValueError(f"{column} contains values outside [{low}, {high}]")
    if not df.loc[~df["has_savings"], "savings_avg_bal"].eq(0).all():
        raise ValueError("Customers without savings accounts must have zero savings balance")
    if df["salary_credit"].astype(bool).gt(df["has_savings"].astype(bool)).any():
        raise ValueError("Salary credit cannot be true without a savings account")
    if not df.loc[df["pay_behaviour"] == "full", "repay_ratio_pct"].eq(100).all():
        raise ValueError("Full-payment customers must have repay_ratio_pct=100")
    if not df["pay_behaviour"].isin(["full", "partial", "minimum"]).all():
        raise ValueError("Unexpected pay_behaviour value")
    if not df["top_merchants"].astype(str).str.len().gt(0).all():
        raise ValueError("top_merchants must not be empty")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=config.N_CUSTOMERS, help="number of synthetic customers")
    parser.add_argument("--seed", type=int, default=config.SEED, help="random seed for reproducibility")
    parser.add_argument("--force", action="store_true", help="overwrite existing data/raw/customers.parquet")
    args = parser.parse_args()
    if args.n <= 0:
        parser.error("--n must be a positive integer")

    config.ensure_dirs()
    output_path = Path(config.RAW_CSV).with_suffix(".parquet")
    # Never shadow real data: an existing CSV or Parquet raw file is preserved
    # unless --force is supplied.
    if not args.force and (output_path.exists() or config.RAW_CSV.exists()):
        existing = output_path if output_path.exists() else config.RAW_CSV
        print(f"{existing} already exists; preserving it (use --force to regenerate).")
        return

    rng = np.random.default_rng(args.seed)
    profile_names = list(PROFILES)
    weights = np.array([PROFILES[name]["w"] for name in profile_names], dtype=float)
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError(f"Profile weights must sum to 1.0; got {weights.sum():.6f}")

    chosen_profiles = rng.choice(profile_names, size=args.n, p=weights)
    records = [make_customer(rng, str(profile)) for profile in chosen_profiles]
    df = pd.DataFrame(records)
    df.insert(0, "customer_id", [f"C{i:06d}" for i in range(1, len(df) + 1)])
    validate_dataset(df)

    # Write to a temporary sibling and replace atomically to avoid a partial
    # Parquet file if the process is interrupted while writing.
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    df.to_parquet(temp_path, index=False, engine="pyarrow", compression="snappy")
    temp_path.replace(output_path)

    print(f"Generated {len(df):,} synthetic customers -> {output_path}")
    print(f"Seed: {args.seed}; schema validation: passed")
    print("Profile mix (latent generator profiles; not target labels):")
    print(pd.Series(chosen_profiles).value_counts(normalize=True).sort_index().map(lambda x: f"{x:.1%}").to_string())
    print("Reminder: synthetic data tests pipeline mechanics; they do not validate real-world model performance.")


if __name__ == "__main__":
    main()
