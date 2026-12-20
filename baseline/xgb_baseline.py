"""Step 4: XGBoost on the raw features. This is the number the LLM must be judged against.

Outputs (trained_output/baseline/): xgb_model.json, metrics.json, test_predictions.csv
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

import config
from baseline.features import feature_matrix


def load_split(name):
    """Prefer the tracked Parquet split; fall back to the local CSV mirror."""
    parquet, csv = config.PROCESSED_DIR / f"{name}.parquet", config.PROCESSED_DIR / f"{name}.csv"
    if parquet.exists():
        return pd.read_parquet(parquet, engine="pyarrow")
    if csv.exists():
        return pd.read_csv(csv)
    raise SystemExit("Processed data missing. Run dataset_prep/build_dataset.py first.")


def main():
    config.ensure_dirs()
    train, test = load_split("train"), load_split("test")

    le = LabelEncoder().fit(config.CATEGORIES)
    model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                          n_jobs=-1, random_state=config.SEED)
    model.fit(feature_matrix(train), le.transform(train["category"]))
    pred = le.inverse_transform(model.predict(feature_matrix(test)))

    acc = accuracy_score(test["category"], pred)
    f1 = f1_score(test["category"], pred, average="macro")
    print(f"XGBoost  accuracy: {acc:.3f}  macro-F1: {f1:.3f}\n")
    print(classification_report(test["category"], pred, zero_division=0))

    model.save_model(str(config.BASELINE_DIR / "xgb_model.json"))
    (config.BASELINE_DIR / "metrics.json").write_text(json.dumps({"accuracy": acc, "macro_f1": f1}, indent=2))
    pd.DataFrame({"customer_id": test["customer_id"], "category": test["category"],
                  "xgb_pred": pred}).to_csv(config.BASELINE_DIR / "test_predictions.csv", index=False)
    print(f"Saved -> {config.BASELINE_DIR}")


if __name__ == "__main__":
    main()
