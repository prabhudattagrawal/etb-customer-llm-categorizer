"""Step 1: create synthetic ETB credit card customers -> data/raw/customers.parquet

Also writes a CSV mirror at data/raw/customers.csv for easy inspection.
Skipped if the CSV already exists (so your own data is never overwritten).
Use --force to regenerate. To use real masked data, put a CSV or Parquet with
the same columns at data/raw/customers.csv or data/raw/customers.parquet and
skip this step.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config

MERCH = {
    "travel": ["Indigo", "MakeMyTrip", "Vistara"], "ecommerce": ["Amazon", "Flipkart", "Myntra"],
    "food": ["Swiggy", "Zomato", "BigBasket"], "fuel": ["HPCL", "IOCL", "BPCL"],
    "utilities": ["Airtel", "Tata Power", "BESCOM"], "electronics": ["Croma", "Reliance Digital"],
    "fashion": ["Lifestyle", "Westside"], "entertainment": ["BookMyShow", "Netflix"],
}

# limit(mean,sd) util(beta a,b) spend(mean,sd) pay[full,partial,minimum] p(savings)
# p(salary|savings) digital(beta a,b) p(dpd) trend(mean,sd) txns(mean,sd) categories
CFG = {
    "affluent":   dict(w=.15, limit=(500000, 150000), util=(2, 8),  spend=(250000, 80000), pay=[.85, .10, .05], sav=.90, sal=.75, dig=(5, 3), dpd=.01, trend=(5, 15),   txn=(90, 25), cats=["travel", "ecommerce", "fashion", "electronics"]),
    "revolver":   dict(w=.20, limit=(150000, 50000),  util=(8, 3),  spend=(70000, 25000),  pay=[.05, .35, .60], sav=.40, sal=.50, dig=(3, 3), dpd=.15, trend=(0, 15),   txn=(45, 15), cats=["utilities", "fuel", "food", "ecommerce"]),
    "salaried":   dict(w=.20, limit=(200000, 60000),  util=(3, 5),  spend=(90000, 30000),  pay=[.60, .30, .10], sav=.98, sal=.97, dig=(8, 2), dpd=.02, trend=(2, 12),   txn=(70, 20), cats=["food", "ecommerce", "entertainment", "utilities"]),
    "dormant":    dict(w=.15, limit=(120000, 50000),  util=(1, 12), spend=(4000, 3000),    pay=[.70, .20, .10], sav=.50, sal=.30, dig=(2, 4), dpd=.03, trend=(-30, 25), txn=(2, 2),   cats=["utilities", "fuel"]),
    "stressed":   dict(w=.08, limit=(120000, 40000),  util=(12, 2), spend=(60000, 25000),  pay=[.00, .30, .70], sav=.30, sal=.30, dig=(3, 3), dpd=.80, trend=(-35, 15), txn=(40, 15), cats=["fuel", "utilities", "food"]),
    "mainstream": dict(w=.22, limit=(180000, 60000),  util=(4, 5),  spend=(60000, 25000),  pay=[.40, .40, .20], sav=.70, sal=.60, dig=(4, 4), dpd=.04, trend=(0, 15),   txn=(50, 15), cats=["food", "ecommerce", "fuel", "utilities", "entertainment"]),
}


def make_customer(rng, arch):
    c = CFG[arch]
    pay = str(rng.choice(["full", "partial", "minimum"], p=c["pay"]))
    repay = 100 if pay == "full" else int(rng.integers(30, 91)) if pay == "partial" else int(rng.integers(5, 16))
    has_sav = bool(rng.random() < c["sav"])
    cats = list(rng.choice(c["cats"], size=min(3, len(c["cats"])), replace=False))
    merchants = [str(rng.choice(MERCH[k])) for k in cats]
    return dict(
        tenure_months=int(rng.integers(6, 180)),
        cc_limit=int(max(30000, rng.normal(*c["limit"])) // 10000 * 10000),
        util_pct=int(round(rng.beta(*c["util"]) * 100)),
        spend_6m=int(max(0, rng.normal(*c["spend"]))),
        spend_trend_pct=int(rng.normal(*c["trend"])),
        n_txn_6m=int(max(0, round(rng.normal(*c["txn"])))),
        top_merchants="|".join(merchants),
        pay_behaviour=pay, repay_ratio_pct=repay,
        autopay=bool(rng.random() < (.6 if pay == "full" else .3)),
        has_savings=has_sav,
        savings_avg_bal=int(rng.lognormal(11.2, 1.0)) if has_sav else 0,
        salary_credit=bool(has_sav and rng.random() < c["sal"]),
        digital_share_pct=int(rng.beta(*c["dig"]) * 100),
        intl_share_pct=int(rng.beta(1, 12) * 100 * (3 if arch == "affluent" else 1)),
        cash_adv_6m=int(rng.exponential(15000)) if (rng.random() < .35 and arch in ("revolver", "stressed")) else 0,
        emi_active=bool(rng.random() < (.5 if arch in ("revolver", "stressed") else .15)),
        dpd_12m=int(rng.poisson(1.5)) + 1 if rng.random() < c["dpd"] else 0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=config.N_CUSTOMERS)
    ap.add_argument("--force", action="store_true", help="overwrite existing data/raw/customers.csv")
    args = ap.parse_args()

    config.ensure_dirs()
    if config.RAW_CSV.exists() and not args.force:
        print(f"{config.RAW_CSV} already exists, skipping (use --force to regenerate).")
        return

    rng = np.random.default_rng(config.SEED)
    archs = list(CFG)
    w = np.array([CFG[a]["w"] for a in archs]); w = w / w.sum()
    rows = [make_customer(rng, a) for a in rng.choice(archs, size=args.n, p=w)]
    df = pd.DataFrame(rows)
    df.insert(0, "customer_id", [f"C{i:05d}" for i in range(len(df))])
    df.to_parquet(config.RAW_PARQUET, index=False, engine="pyarrow", compression="snappy")
    df.to_csv(config.RAW_CSV, index=False)
    print(f"Wrote {len(df)} synthetic customers -> {config.RAW_PARQUET} (plus CSV mirror)")


if __name__ == "__main__":
    main()
