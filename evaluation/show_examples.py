"""Step 7: print input, the model's Thoughts + Category, and the true label for a few customers.

Reads the qwen3_0_6b run's reports/eval_predictions.csv (created by evaluate.py).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--only-wrong", action="store_true", help="show misclassified rows only")
    args = ap.parse_args()

    p = config.REPORT_DIR / "eval_predictions.csv"
    if not p.exists():
        raise SystemExit("Run evaluation/evaluate.py first.")
    ev = pd.read_csv(p)
    if args.only_wrong:
        ev = ev[ev["category"] != ev["llm_pred"]]
    for _, r in ev.head(args.n).iterrows():
        print("=" * 70)
        print("INPUT\n" + r["prompt_text"])
        print("\nMODEL OUTPUT\n" + str(r["generated"]))
        xgb = f" | XGBoost: {r['xgb_pred']}" if "xgb_pred" in r else ""
        print(f"\nTRUE LABEL: {r['category']}{xgb}")


if __name__ == "__main__":
    main()
