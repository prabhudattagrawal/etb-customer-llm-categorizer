"""Step 6: evaluate a Transformers/PEFT QLoRA adapter on held-out customers."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

import colab_qlora_config as config
from colab_qlora_utils import load_4bit_model
from utils import grounded, parse_category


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

    baseline_path = config.BASELINE_DIR / "test_predictions.csv"
    if baseline_path.is_file():
        evaluated = evaluated.merge(
            pd.read_csv(baseline_path)[["customer_id", "xgb_pred"]],
            on="customer_id",
            how="left",
        )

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