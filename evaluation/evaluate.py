"""Step 6: generate Thoughts + Category for held-out customers and score them.

Outputs (the qwen3_0_6b run's reports/ by default): metrics.json,
eval_predictions.csv, classification_report.txt, confusion_matrix.csv.
Use --adapter-path and --output-dir for model-specific runs.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

import config
from utils import eval_sample, grounded, parse_category, risk_segment_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--n", type=int, default=config.N_EVAL)
    ap.add_argument("--min-per-class", type=int, default=config.EVAL_MIN_PER_CLASS,
                    help="at least this many rows of every category (0 = plain random sample)")
    ap.add_argument("--adapter-path", type=Path, default=config.ADAPTER_DIR)
    ap.add_argument("--output-dir", type=Path, default=config.REPORT_DIR)
    args = ap.parse_args()

    from mlx_lm import load, generate

    config.ensure_dirs()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    test_parquet = config.PROCESSED_DIR / "test.parquet"
    test_csv = config.PROCESSED_DIR / "test.csv"
    if not test_parquet.exists() and not test_csv.exists():
        raise SystemExit("Run dataset_prep/build_dataset.py first.")
    if not (args.adapter_path / "adapters.safetensors").exists():
        raise SystemExit(f"No trained adapter in {args.adapter_path}. Run training/train_lora.py first.")

    # Prefer Parquet; retain CSV fallback for existing project outputs.
    test = pd.read_parquet(test_parquet, engine="pyarrow") if test_parquet.exists() else pd.read_csv(test_csv)
    ev = eval_sample(test, args.n, config.SEED, args.min_per_class)

    model, tok = load(str(config.find_model_path(args.model)), adapter_path=str(args.adapter_path))

    def ask(record_text):
        msgs = [{"role": "system", "content": config.SYSTEM_PROMPT},
                {"role": "user", "content": record_text}]
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return generate(model, tok, prompt=prompt, max_tokens=config.MAX_NEW_TOKENS).strip()

    outs = []
    for i, text in enumerate(ev["prompt_text"], 1):
        outs.append(ask(text))
        if i % 25 == 0 or i == len(ev):     # read by training/progress.py
            print(f"generated {i}/{len(ev)}")
    ev["generated"] = outs
    ev["llm_pred"] = [parse_category(o) for o in outs]
    ev["grounded"] = [grounded(o, p) for o, p in zip(outs, ev["prompt_text"])]

    # Train XGBoost on the current split files every time. The baseline CLI
    # saves to the shared baseline folder, which may contain predictions from
    # a different seed/dataset; do not trust that cache for this comparison.
    from baseline.features import feature_matrix
    from sklearn.preprocessing import LabelEncoder
    from xgboost import XGBClassifier

    train_parquet = config.PROCESSED_DIR / "train.parquet"
    train_csv = config.PROCESSED_DIR / "train.csv"
    if train_parquet.exists():
        train = pd.read_parquet(train_parquet, engine="pyarrow")
    elif train_csv.exists():
        train = pd.read_csv(train_csv)
    else:
        raise SystemExit("Run dataset_prep/build_dataset.py first; training split is missing.")

    label_encoder = LabelEncoder().fit(config.CATEGORIES)
    xgb_model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        n_jobs=-1,
        random_state=config.SEED,
    )
    xgb_model.fit(feature_matrix(train), label_encoder.transform(train["category"]))
    ev["xgb_pred"] = label_encoder.inverse_transform(
        xgb_model.predict(feature_matrix(ev))
    )

    metrics = {
        "n_evaluated": len(ev),
        "llm_accuracy": accuracy_score(ev["category"], ev["llm_pred"]),
        "llm_macro_f1": f1_score(ev["category"], ev["llm_pred"], average="macro"),
        "invalid_outputs": int((ev["llm_pred"] == "INVALID").sum()),
        "thoughts_grounded_pct": float(100 * ev["grounded"].mean()),
    }
    if "rule_category" in ev:
        # Score against the noise-free rule label too (see labelling/label_data.py).
        metrics["llm_accuracy_vs_rules"] = accuracy_score(ev["rule_category"], ev["llm_pred"])
        metrics["n_noisy_labels"] = int((ev["rule_category"] != ev["category"]).sum())
    # v1.5.0: the answer carries a risk flag and a segment as well as the category.
    metrics.update(risk_segment_metrics(ev, outs))
    if "xgb_pred" in ev:
        metrics["xgb_accuracy_same_rows"] = accuracy_score(ev["category"], ev["xgb_pred"])
        metrics["xgb_macro_f1_same_rows"] = f1_score(ev["category"], ev["xgb_pred"], average="macro")

    labels = config.CATEGORIES + ["INVALID"]
    cm = pd.DataFrame(confusion_matrix(ev["category"], ev["llm_pred"], labels=labels), index=labels, columns=labels)
    report = classification_report(ev["category"], ev["llm_pred"], zero_division=0)

    ev.to_csv(args.output_dir / "eval_predictions.csv", index=False)
    cm.to_csv(args.output_dir / "confusion_matrix.csv")
    (args.output_dir / "classification_report.txt").write_text(report)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(json.dumps(metrics, indent=2)); print(); print(report); print(cm)
    print(f"\nSaved -> {args.output_dir}")


if __name__ == "__main__":
    main()
