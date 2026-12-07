"""Step 2: apply the rules in rules.py -> data/labelled/labelled.csv"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import config
from labelling.rules import label_row


def main():
    config.ensure_dirs()
    if not config.RAW_CSV.exists():
        raise SystemExit(f"{config.RAW_CSV} not found. Run data_generation/generate_data.py first.")
    df = pd.read_csv(config.RAW_CSV)
    res = df.apply(label_row, axis=1)
    df["category"] = [r[0] for r in res]
    df["facts"] = ["||".join(r[1]) for r in res]
    df.to_csv(config.LABELLED_CSV, index=False)
    print(f"Wrote {len(df)} labelled rows -> {config.LABELLED_CSV}\n")
    print(df["category"].value_counts().to_string())


if __name__ == "__main__":
    main()
