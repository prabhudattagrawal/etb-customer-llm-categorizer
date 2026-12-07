"""Step 3: serialize, split (stratified 70/15/15) and write training files.

Outputs
  data/mlx/{train,valid,test}.jsonl          chat-format files for mlx_lm.lora
  data/processed/{train,valid,test}.parquet  tabular copies
  data/processed/{train,valid,test}.csv      compatibility exports for existing baseline scripts
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.model_selection import train_test_split

import config
from dataset_prep.serialize import serialize, target_text


def write_jsonl(frame, path):
    with open(path, "w", encoding="utf-8") as f:
        for _, r in frame.iterrows():
            f.write(json.dumps({"messages": [
                {"role": "system", "content": config.SYSTEM_PROMPT},
                {"role": "user", "content": r.prompt_text},
                {"role": "assistant", "content": r.target},
            ]}, ensure_ascii=False) + "\n")


def main():
    config.ensure_dirs()
    labelled_parquet = getattr(config, "LABELLED_PARQUET", config.LABELLED_CSV.with_suffix(".parquet"))
    if labelled_parquet.exists():
        df = pd.read_parquet(labelled_parquet, engine="pyarrow")
    elif config.LABELLED_CSV.exists():
        # Backward compatibility for older CSV-labelled datasets.
        df = pd.read_csv(config.LABELLED_CSV)
    else:
        raise SystemExit(
            f"{labelled_parquet} or {config.LABELLED_CSV} not found. "
            "Run labelling/label_data.py first."
        )
    df["prompt_text"] = df.apply(serialize, axis=1)
    df["target"] = [target_text(f.split("||"), c) for f, c in zip(df["facts"], df["category"])]

    train, rest = train_test_split(df, test_size=0.30, stratify=df["category"], random_state=config.SEED)
    valid, test = train_test_split(rest, test_size=0.50, stratify=rest["category"], random_state=config.SEED)

    for name, fr in (("train", train), ("valid", valid), ("test", test)):
        write_jsonl(fr, config.MLX_DIR / f"{name}.jsonl")
        parquet_path = config.PROCESSED_DIR / f"{name}.parquet"
        fr.to_parquet(parquet_path, index=False, engine="pyarrow", compression="snappy")
        # Keep CSV exports so the existing XGBoost baseline and other scripts
        # that expect CSV continue to work without an immediate migration.
        fr.to_csv(config.PROCESSED_DIR / f"{name}.csv", index=False)
    print(f"train {len(train)} | valid {len(valid)} | test {len(test)}")
    print("\n--- example prompt ---\n" + df.prompt_text.iloc[0])
    print("\n--- example target ---\n" + df.target.iloc[0])


if __name__ == "__main__":
    main()
