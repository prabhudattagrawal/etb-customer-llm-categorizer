"""Step 2: apply rules to raw Parquet -> data/labelled/labelled.parquet."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import config
from labelling.rules import label_row


def main():
    config.ensure_dirs()
    raw_path = getattr(config, "RAW_PARQUET", config.RAW_CSV.with_suffix(".parquet"))
    labelled_path = getattr(config, "LABELLED_PARQUET", config.LABELLED_CSV.with_suffix(".parquet"))
    if raw_path.exists():
        df = pd.read_parquet(raw_path, engine="pyarrow")
    elif config.RAW_CSV.exists():
        # Backward compatibility for existing CSV raw data.
        df = pd.read_csv(config.RAW_CSV)
    else:
        raise SystemExit(
            f"{raw_path} or {config.RAW_CSV} not found. "
            "Run data_generation/generate_data.py first."
        )
    res = df.apply(label_row, axis=1)
    df["category"] = [r[0] for r in res]
    df["facts"] = ["||".join(r[1]) for r in res]
    df.to_parquet(labelled_path, index=False, engine="pyarrow", compression="snappy")
    # CSV mirror is retained for older scripts and easy inspection.
    df.to_csv(config.LABELLED_CSV, index=False)
    print(f"Wrote {len(df)} labelled rows -> {labelled_path} (plus CSV mirror)\n")
    print(df["category"].value_counts().to_string())


if __name__ == "__main__":
    main()
