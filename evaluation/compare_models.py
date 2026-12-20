"""Score XGBoost and every saved LLM run on one shared sample, then compare them.

All models see the same rows, so predictions can be paired by ``customer_id``.
XGBoost is refit from ``data/processed/train.parquet`` with the hyperparameters in
``baseline/xgb_baseline.py``; no saved prediction file is needed.

    python evaluation/compare_models.py              # config.N_EVAL rows
    python evaluation/compare_models.py --skip-llm   # XGBoost only

Writes ``comparison.csv`` and ``metrics.json`` under ``trained_output/comparison/``.
"""
import argparse
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

import config
from baseline.features import feature_matrix
from utils import eval_sample, grounded, parse_category, risk_segment_metrics
from visualization import runs


def xgb_predictions(frame):
    """Refit the baseline on the train split and predict the given rows."""
    train_path = config.PROCESSED_DIR / "train.parquet"
    if not train_path.is_file():
        raise FileNotFoundError(f"{train_path} is missing; run dataset_prep/build_dataset.py first.")
    train = pd.read_parquet(train_path, engine="pyarrow")
    encoder = LabelEncoder().fit(config.CATEGORIES)
    model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                          n_jobs=-1, random_state=config.SEED)
    model.fit(feature_matrix(train), encoder.transform(train["category"]))
    return encoder.inverse_transform(model.predict(feature_matrix(frame)))


def llm_answers(key, frame, max_tokens):
    """Greedy answers from one saved run, using the project's chat template."""
    from mlx_lm import load, generate

    run = runs.load_run(key)
    model, tokenizer = load(str(run.base_model), adapter_path=str(run.adapter.parent))
    answers = []
    for index, record in enumerate(frame["prompt_text"], 1):
        messages = [{"role": "system", "content": config.SYSTEM_PROMPT},
                    {"role": "user", "content": record}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        answers.append(generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False).strip())
        if index % 50 == 0 or index == len(frame):
            print(f"  {key}: {index}/{len(frame)}", flush=True)
    del model
    gc.collect()
    return answers


def score(frame, column):
    truth = frame["category"]
    result = {
        "accuracy": float(accuracy_score(truth, frame[column])),
        "macro_f1": float(f1_score(truth, frame[column], average="macro", zero_division=0)),
        "invalid": int((frame[column] == "INVALID").sum()),
    }
    if "rule_category" in frame:
        result["accuracy_vs_rules"] = float(accuracy_score(frame["rule_category"], frame[column]))
    return result


def pairwise(frame, models):
    """Agreement matrix, keyed by model name."""
    names = list(models)
    return {a: {b: float((frame[models[a]] == frame[models[b]]).mean()) for b in names} for a in names}


def error_overlap(frame, models):
    """How many models miss each row, and which combinations do the missing."""
    wrong = pd.DataFrame({name: frame[column] != frame["category"]
                          for name, column in models.items()})
    misses = wrong.sum(axis=1)
    summary = {f"{n} wrong": int((misses == n).sum()) for n in range(len(models) + 1)}
    combos = {}
    for _, row in wrong[misses > 0].iterrows():
        combo = "+".join(name for name in wrong.columns if row[name])
        combos[combo] = combos.get(combo, 0) + 1
    return summary, dict(sorted(combos.items(), key=lambda item: -item[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=config.N_EVAL, help="rows to sample from the test split")
    parser.add_argument("--min-per-class", type=int, default=config.EVAL_MIN_PER_CLASS,
                        help="at least this many rows of every category (0 = plain random sample)")
    parser.add_argument("--seed", type=int, default=config.SEED, help="sample seed for every model")
    parser.add_argument("--run", action="append", default=None,
                        help="LLM run key; repeat for several (default: every available run)")
    parser.add_argument("--max-tokens", type=int, default=config.MAX_NEW_TOKENS)
    parser.add_argument("--skip-llm", action="store_true", help="score XGBoost only")
    parser.add_argument("--out-dir", type=Path, default=config.OUTPUT_DIR / "comparison")
    args = parser.parse_args()

    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet", engine="pyarrow")
    frame = eval_sample(test, args.n, args.seed, args.min_per_class).reset_index(drop=True)
    print(f"rows {len(frame)} of {len(test)} · seed {args.seed}", flush=True)

    frame["xgb_pred"] = xgb_predictions(frame)

    keys = [] if args.skip_llm else (args.run or sorted(runs.available_runs()))
    part_scores = {}
    for key in keys:
        answers = llm_answers(key, frame, args.max_tokens)
        frame[f"{key}_pred"] = [parse_category(answer) for answer in answers]
        frame[f"{key}_answer"] = answers
        parts = risk_segment_metrics(frame, answers)
        if parts:
            part_scores[key] = parts
        frame[f"{key}_grounded"] = [grounded(answer, record)
                                    for answer, record in zip(answers, frame["prompt_text"])]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_outputs(frame, keys, args, part_scores)


def write_outputs(frame, keys, args, part_scores=None):
    """Score everything, write the CSV and metrics, and print the summary."""
    models = {"xgb": "xgb_pred", **{key: f"{key}_pred" for key in keys}}
    metrics = {"n_rows": len(frame), "seed": args.seed, "models": {}}
    for name, column in models.items():
        metrics["models"][name] = score(frame, column)
    for key in keys:
        metrics["models"][key]["grounded_pct"] = float(100 * frame[f"{key}_grounded"].mean())
    for key, parts in (part_scores or {}).items():
        metrics["models"][key].update(parts)
    metrics["agreement"] = pairwise(frame, models)
    metrics["error_overlap"], metrics["error_combinations"] = error_overlap(frame, models)

    keep = ["customer_id", "category"] + (["rule_category"] if "rule_category" in frame else []) + ["xgb_pred"]
    for key in keys:
        keep += [f"{key}_pred", f"{key}_grounded", f"{key}_answer"]
    frame[keep].to_csv(args.out_dir / "comparison.csv", index=False)
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    table = pd.DataFrame(metrics["models"]).T[["accuracy", "macro_f1", "invalid"]]
    print("\n" + table.to_string(float_format=lambda value: f"{value:.3f}"))
    print("\n" + json.dumps(metrics["error_overlap"], indent=2))
    print(f"\nSaved -> {args.out_dir}")


if __name__ == "__main__":
    main()
