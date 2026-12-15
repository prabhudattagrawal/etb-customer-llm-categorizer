"""Step 6: evaluate a Transformers/PEFT QLoRA adapter on held-out customers."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

import colab_qlora_config as config
from baseline.features import feature_matrix
from colab_qlora_utils import load_4bit_model
from utils import grounded, parse_category


def baseline_predictions(frame):
    """Refit the XGBoost baseline on the current split and score the evaluated rows.

    Uses the same train split and hyperparameters as ``baseline/xgb_baseline.py``,
    so the paired comparison does not depend on a saved ``test_predictions.csv``.
    """
    train_parquet = config.PROCESSED_DIR / "train.parquet"
    train_csv = config.PROCESSED_DIR / "train.csv"
    if train_parquet.is_file():
        train = pd.read_parquet(train_parquet, engine="pyarrow")
    elif train_csv.is_file():
        train = pd.read_csv(train_csv)
    else:
        print("baseline skipped: train split missing", flush=True)
        return None

    encoder = LabelEncoder().fit(config.CATEGORIES)
    model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                          n_jobs=-1, random_state=config.SEED)
    model.fit(feature_matrix(train), encoder.transform(train["category"]))
    return encoder.inverse_transform(model.predict(feature_matrix(frame)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True, help="Hugging Face model ID")
    parser.add_argument("--model-path", type=Path, help="local Hugging Face snapshot directory")
    parser.add_argument("--n", type=int, default=config.N_EVAL)
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.n <= 0:
        raise ValueError("n must be positive")
    test_parquet = config.PROCESSED_DIR / "test.parquet"
    test_csv = config.PROCESSED_DIR / "test.csv"
    if not test_parquet.is_file() and not test_csv.is_file():
        raise FileNotFoundError("Prepared test data is missing; run Part A data preparation first.")
    if not (args.adapter_path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"No QLoRA adapter in {args.adapter_path}; run the trainer first.")

    import torch

    test = pd.read_parquet(test_parquet, engine="pyarrow") if test_parquet.is_file() else pd.read_csv(test_csv)
    evaluated = test.sample(min(args.n, len(test)), random_state=config.SEED).copy()
    model, tokenizer = load_4bit_model(
        args.model_id,
        adapter_path=args.adapter_path,
        model_path=args.model_path,
    )

    outputs = []
    for index, record_text in enumerate(evaluated["prompt_text"], 1):
        messages = [
            {"role": "system", "content": config.SYSTEM_PROMPT},
            {"role": "user", "content": record_text},
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=config.MAX_NEW_TOKENS,
                do_sample=False,
            )
        response_tokens = generated[0, encoded["input_ids"].shape[1]:]
        outputs.append(tokenizer.decode(response_tokens, skip_special_tokens=True).strip())
        if index % 25 == 0 or index == len(evaluated):
            print(f"generated {index}/{len(evaluated)}", flush=True)

    evaluated["generated"] = outputs
    evaluated["llm_pred"] = [parse_category(output) for output in outputs]
    evaluated["grounded"] = [
        grounded(output, prompt)
        for output, prompt in zip(outputs, evaluated["prompt_text"])
    ]

    xgb_pred = baseline_predictions(evaluated)
    if xgb_pred is not None:
        evaluated["xgb_pred"] = xgb_pred

    metrics = {
        "n_evaluated": len(evaluated),
        "llm_accuracy": accuracy_score(evaluated["category"], evaluated["llm_pred"]),
        "llm_macro_f1": f1_score(evaluated["category"], evaluated["llm_pred"], average="macro"),
        "invalid_outputs": int((evaluated["llm_pred"] == "INVALID").sum()),
        "thoughts_grounded_pct": float(100 * evaluated["grounded"].mean()),
    }
    if "xgb_pred" in evaluated:
        metrics["xgb_accuracy_same_rows"] = accuracy_score(
            evaluated["category"], evaluated["xgb_pred"]
        )
        metrics["xgb_macro_f1_same_rows"] = f1_score(
            evaluated["category"], evaluated["xgb_pred"], average="macro"
        )

    labels = config.CATEGORIES + ["INVALID"]
    confusion = pd.DataFrame(
        confusion_matrix(evaluated["category"], evaluated["llm_pred"], labels=labels),
        index=labels,
        columns=labels,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    evaluated.to_csv(args.output_dir / "eval_predictions.csv", index=False)
    confusion.to_csv(args.output_dir / "confusion_matrix.csv")
    (args.output_dir / "classification_report.txt").write_text(
        classification_report(evaluated["category"], evaluated["llm_pred"], zero_division=0),
        encoding="utf-8",
    )
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved -> {args.output_dir}")


if __name__ == "__main__":
    main()