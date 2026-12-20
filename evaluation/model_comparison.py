"""Paired comparison of XGBoost and saved LLM runs, from their saved evaluation files.

Used by ETB_Model_Comparison.ipynb. Reads ``reports/eval_predictions.csv``,
``reports/metrics.json``, ``reports/run_info.json``, the adapter and the training log of
each run. It never trains, loads a model or writes a file.

Macro-F1 here averages the taxonomy categories present in the sample. An INVALID answer
costs recall in its true category but is not a class of its own, so macro-F1 can be higher
than in metrics.json when a run has invalid answers; without any, the two match.
"""
import itertools
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

import config
from utils import parse_risk_flag, parse_segment

XGB = "XGBoost"
RUN_LABELS = {"qwen3_0_6b": "Qwen3 0.6B", "qwen25_1_5b_mlx": "Qwen2.5 1.5B"}
REQUIRED = {"customer_id", "category", "llm_pred", "xgb_pred", "generated"}


# ---- Loading and pairing -----------------------------------------------------------------
@dataclass
class RunResult:
    key: str
    label: str
    directory: Path
    frame: pd.DataFrame
    metrics: dict
    info: dict
    adapter: dict

    @property
    def is_v16(self):
        """v1.5.0 reports score the risk flag and segment; older ones used other data."""
        return "risk_f1" in self.metrics

    @property
    def is_smoke(self):
        return bool(self.info.get("smoke")) or self.key.endswith("_smoke")


def _json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def run_label(key, info=None):
    """Plain model name for a run folder: known label, else run_info.json's, else the folder name."""
    base = key.removesuffix("_smoke")
    label = RUN_LABELS.get(base) or (info or {}).get("model") or base
    return label + (" (smoke)" if key != base else "")


def load_run(key, root=None):
    """(RunResult, None), or (None, reason) when the run cannot be compared."""
    directory = Path(root or config.OUTPUT_DIR / "model_runs") / key
    predictions = directory / "reports" / "eval_predictions.csv"
    if not predictions.is_file():
        return None, f"{key}: no reports/eval_predictions.csv. Train and evaluate it in ETB_LLM_Categoriser.ipynb."
    frame = pd.read_csv(predictions)
    missing = sorted(REQUIRED - set(frame.columns))
    if missing or frame.empty:
        return None, f"{key}: predictions are empty or lack {missing}."
    info = _json(directory / "reports" / "run_info.json")
    return RunResult(key, run_label(key, info), directory, frame,
                     _json(directory / "reports" / "metrics.json"), info,
                     _json(directory / "adapters" / "adapter_config.json")), None


def align(results):
    """One row per customer that every run answered, plus notes on what was checked.

    A row is kept only when every run has the same label and prompt for that customer;
    otherwise the runs were evaluated on different data and the row is not a fair pair.
    Each run adds ``<key>_pred``, ``<key>_answer`` and ``<key>_grounded``.
    """
    results = list(results)
    notes = []
    if not results:
        return pd.DataFrame(), ["No runs loaded."]
    frames = []
    for run in results:
        frame = run.frame.drop_duplicates("customer_id").set_index("customer_id")
        if len(frame) != len(run.frame):
            notes.append(f"{run.label}: dropped {len(run.frame) - len(frame)} repeated customer rows.")
        frames.append(frame)

    shared = [cid for cid in frames[0].index if all(cid in frame.index for frame in frames[1:])]
    if all(len(shared) == len(frame) for frame in frames):
        notes.append(f"Row sets are identical: {len(shared)} customers in every run.")
    else:
        sizes = ", ".join(f"{run.label} {len(frame)}" for run, frame in zip(results, frames))
        notes.append(f"Row sets DIFFER ({sizes}). Comparing only the {len(shared)} shared customers.")

    first = frames[0].loc[shared]
    same = pd.Series(True, index=first.index)
    for frame in frames[1:]:
        for column in ("category", "prompt_text"):
            if column in first and column in frame:
                same &= first[column].astype(str) == frame.loc[shared, column].astype(str)
    if not same.all():
        notes.append(f"WARNING: {int((~same).sum())} shared customers have a different label or prompt "
                     "between runs (evaluated on different data). Those rows are left out.")
    rows = first.index[same]

    keep = [c for c in ("category", "rule_category", "risk_flag", "segment", "prompt_text", "xgb_pred") if c in first]
    out = first.loc[rows, keep].copy()
    for run, frame in zip(results, frames):
        part = frame.loc[rows]
        out[f"{run.key}_pred"] = part["llm_pred"].fillna("INVALID")
        out[f"{run.key}_answer"] = part["generated"].fillna("").astype(str)
        if "grounded" in part:
            out[f"{run.key}_grounded"] = part["grounded"].astype(str).str.lower() == "true"
    if len(results) > 1:
        differs = sum((frame.loc[rows, "xgb_pred"] != out["xgb_pred"]).astype(int) for frame in frames[1:])
        count = int((differs > 0).sum())
        notes.append("XGBoost predictions agree in every run." if not count else
                     f"WARNING: XGBoost predictions differ between runs on {count} rows; "
                     f"using those saved with {results[0].label}.")
    return out.reset_index(), notes


def model_columns(results):
    """{model label: prediction column}, XGBoost first."""
    return {XGB: "xgb_pred", **{run.label: f"{run.key}_pred" for run in results}}


# ---- Scores ------------------------------------------------------------------------------
def categories_in(frame):
    present = set(frame["category"])
    return [name for name in config.CATEGORIES if name in present]


def score_table(frame, models):
    """Accuracy, macro-F1, accuracy against the noise-free rules and error counts."""
    labels, rows = categories_in(frame), {}
    for name, column in models.items():
        rows[name] = {
            "accuracy": accuracy_score(frame["category"], frame[column]),
            "macro_f1": f1_score(frame["category"], frame[column], labels=labels, average="macro", zero_division=0),
            "accuracy_vs_rules": (accuracy_score(frame["rule_category"], frame[column])
                                  if "rule_category" in frame else np.nan),
            "errors": int((frame["category"] != frame[column]).sum()),
            "invalid": int((frame[column] == "INVALID").sum()),
            "rows": len(frame),
        }
    return pd.DataFrame(rows).T.astype({"errors": int, "invalid": int, "rows": int})


def per_category(frame, column):
    """Precision, recall, F1 and support per category, in taxonomy order."""
    labels = categories_in(frame)
    precision, recall, f1, support = precision_recall_fscore_support(
        frame["category"], frame[column], labels=labels, zero_division=0)
    return pd.DataFrame({"precision": precision, "recall": recall, "f1": f1, "support": support}, index=labels)


def per_category_f1(frame, models):
    return pd.DataFrame({name: per_category(frame, column)["f1"] for name, column in models.items()})


def part_scores(frame, results):
    """Risk flag, segment, invalid answers and grounding per LLM run. Empty for pre-v1.5.0 rows."""
    if not {"risk_flag", "segment"} <= set(frame.columns) or frame.empty:
        return pd.DataFrame()
    from utils import risk_segment_metrics
    truth = frame.assign(risk_flag=risk_truth(frame) == "yes")     # CSV text -> bool
    rows = {}
    for run in results:
        rows[run.label] = {**risk_segment_metrics(truth, frame[f"{run.key}_answer"]),
                           "category_invalid": int((frame[f"{run.key}_pred"] == "INVALID").sum())}
        if f"{run.key}_grounded" in frame:
            rows[run.label]["grounded_pct"] = 100 * frame[f"{run.key}_grounded"].mean()
    return pd.DataFrame(rows).T


def risk_truth(frame):
    return frame["risk_flag"].astype(str).str.lower().map({"true": "yes", "false": "no"})


def part_frame(frame, run):
    """Actual and predicted segment and risk flag for one run, parsed from its answers."""
    answers = frame[f"{run.key}_answer"]
    return pd.DataFrame({"segment": frame["segment"], "segment_pred": answers.map(parse_segment),
                         "risk": risk_truth(frame), "risk_pred": answers.map(parse_risk_flag)})


# ---- Errors ------------------------------------------------------------------------------
def outcome_counts(frame, a, b):
    """Rows where both are right, only one is right, or both are wrong."""
    right_a, right_b = frame[a] == frame["category"], frame[b] == frame["category"]
    return {"both right": int((right_a & right_b).sum()), "only first right": int((right_a & ~right_b).sum()),
            "only second right": int((~right_a & right_b).sum()), "both wrong": int((~right_a & ~right_b).sum())}


def clean_answer(text):
    """One line of generated text without Qwen3's empty <think> block."""
    return re.sub(r"\s+", " ", re.sub(r"<think>.*?</think>", "", str(text), flags=re.S)).strip()


def error_pairs(frame, run):
    """(actual, predicted) pairs an LLM got wrong, most frequent first, with one example answer."""
    pred, answer = f"{run.key}_pred", f"{run.key}_answer"
    wrong = frame[frame[pred] != frame["category"]]
    rows = [{"actual": actual, "predicted": predicted, "rows": len(group),
             "XGBoost right": int((group["xgb_pred"] == group["category"]).sum()),
             "example customer": group["customer_id"].iloc[0],
             "example answer": clean_answer(group[answer].iloc[0])}
            for (actual, predicted), group in wrong.groupby(["category", pred])]
    columns = ["actual", "predicted", "rows", "XGBoost right", "example customer", "example answer"]
    return (pd.DataFrame(rows, columns=columns)
            .sort_values("rows", ascending=False, kind="stable").reset_index(drop=True))


def agreement(frame, models):
    """Share of rows where two models give the same category (right or wrong)."""
    return pd.DataFrame({a: {b: (frame[models[a]] == frame[models[b]]).mean() for b in models} for a in models})


def error_overlap(frame, models):
    """Rows per exact set of models that miss them, from 'none' to 'all models'."""
    wrong = {name: (frame[column] != frame["category"]).to_numpy() for name, column in models.items()}
    counts, names = {}, list(models)
    for size in range(len(names) + 1):
        for combo in itertools.combinations(names, size):
            mask = np.ones(len(frame), dtype=bool)
            for name in names:
                mask &= wrong[name] if name in combo else ~wrong[name]
            label = ("none" if not combo else "all models" if size == len(names)
                     else f"{combo[0]} only" if size == 1 else " + ".join(combo))
            counts[label] = int(mask.sum())
    return pd.Series(counts, name="rows")


# ---- Statistics --------------------------------------------------------------------------
def mcnemar_exact(only_a, only_b):
    """Two-sided exact McNemar p-value: binomial test with p = 0.5 on the discordant pairs."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n)


def mcnemar_table(frame, models):
    rows = []
    for a, b in itertools.combinations(models, 2):
        counts = outcome_counts(frame, models[a], models[b])
        only_a, only_b = counts["only first right"], counts["only second right"]
        rows.append({"first": a, "second": b, "only first right": only_a, "only second right": only_b,
                     "p_value": mcnemar_exact(only_a, only_b)})
    return pd.DataFrame(rows)


def _scores_from_codes(truth, pred, n_classes):
    """Accuracy and macro-F1 from integer codes; predictions outside the classes use n_classes."""
    table = np.bincount(truth * (n_classes + 1) + pred, minlength=n_classes * (n_classes + 1))
    table = table.reshape(n_classes, n_classes + 1)
    hits = np.diag(table)
    total = table.sum(axis=1) + table[:, :n_classes].sum(axis=0)
    f1 = np.divide(2 * hits, total, out=np.zeros(n_classes), where=total > 0)
    return hits.sum() / len(truth), f1.mean()


def bootstrap_differences(frame, models, resamples=1000, seed=0):
    """95% percentile intervals for score differences (first minus second) of every model pair.

    Customers are resampled with replacement inside each category, so every resample keeps
    the category counts of the evaluation sample. The intervals therefore leave out the
    chance variation in the class mix. Every model is scored on the same resample.
    """
    labels = categories_in(frame)
    n = len(labels)
    codes = {name: i for i, name in enumerate(labels)}
    truth = frame["category"].map(codes).to_numpy()
    preds = {name: frame[column].map(codes).fillna(n).astype(int).to_numpy() for name, column in models.items()}
    groups = [np.flatnonzero(truth == code) for code in range(n)]
    rng = np.random.default_rng(seed)
    draws = {name: np.empty((resamples, 2)) for name in models}
    for i in range(resamples):
        rows = np.concatenate([rng.choice(group, len(group)) for group in groups])
        for name in models:
            draws[name][i] = _scores_from_codes(truth[rows], preds[name][rows], n)
    table = []
    for a, b in itertools.combinations(models, 2):
        observed = np.subtract(_scores_from_codes(truth, preds[a], n), _scores_from_codes(truth, preds[b], n))
        low, high = np.percentile(draws[a] - draws[b], [2.5, 97.5], axis=0)
        for i, metric in enumerate(("accuracy", "macro_f1")):
            table.append({"first": a, "second": b, "metric": metric, "difference": observed[i],
                          "ci_low": low[i], "ci_high": high[i]})
    return pd.DataFrame(table)


# ---- Settings and cost -------------------------------------------------------------------
def adapter_size(run):
    """(megabytes, trainable parameters) of the adapter that evaluation loaded."""
    path = run.directory / "adapters" / "adapters.safetensors"
    if not path.is_file():
        return None, None
    from safetensors import safe_open
    with safe_open(str(path), framework="np") as handle:
        params = sum(math.prod(handle.get_slice(key).get_shape()) for key in handle.keys())
    return path.stat().st_size / 1e6, params


def training_tokens_per_second(run):
    path = run.directory / "logs" / "train.log"
    if not path.is_file():
        return None
    from visualization.runs import _mlx_history
    history = _mlx_history(path)
    values = history["tok_s"].dropna() if "tok_s" in history else []
    return float(values.median()) if len(values) else None


def settings_table(results):
    """Training settings per run: run_info.json first, then the adapter's own config."""
    rows = {}
    for run in results:
        info, saved = run.info, run.adapter
        lora = saved.get("lora_parameters") or {}
        rank, scale = lora.get("rank"), lora.get("scale")
        alpha = rank * scale if rank is not None and scale is not None else None

        def pick(key, fallback):
            return info[key] if info.get(key) is not None else fallback

        size, params = adapter_size(run)
        rows[run.label] = {
            "run folder": run.key,
            "iterations": pick("iters", saved.get("iters")),
            "batch": pick("batch", saved.get("batch_size")),
            "gradient accumulation": pick("grad_accum", saved.get("grad_accumulation_steps")),
            "LoRA rank": pick("rank", rank),
            "LoRA alpha": pick("alpha", alpha),
            "learning rate": pick("learning_rate", saved.get("learning_rate")),
            "layers": pick("num_layers", saved.get("num_layers")),
            "max sequence": pick("max_seq", saved.get("max_seq_length")),
            "training minutes": None if info.get("train_seconds") is None else round(info["train_seconds"] / 60, 1),
            "evaluation minutes": None if info.get("eval_seconds") is None else round(info["eval_seconds"] / 60, 1),
            "peak memory GB": info.get("peak_memory_gb"),
            "adapter MB": None if size is None else round(size, 1),
            "trainable parameters": None if params is None else f"{params:,}",
            "rows evaluated": len(run.frame),
            "minimum rows per category": info.get("eval_min_per_class"),    # 0 = plain random sample
            "smoke run": run.is_smoke,
        }
    table = pd.DataFrame(rows).astype(object)
    return table.where(table.notna(), "n/a")


def cost_table(results, scores):
    """Time and size per run. Evaluation time includes loading the model and refitting XGBoost."""
    rows = {}
    for run in results:
        train, evaluate = run.info.get("train_seconds"), run.info.get("eval_seconds")
        hours = train / 3600 if train else None
        accuracy = scores.loc[run.label, "accuracy"]
        rows[run.label] = {
            "training hours": hours,
            "evaluation s per row": evaluate / len(run.frame) if evaluate else None,
            "adapter MB": adapter_size(run)[0],
            "training tokens/s": training_tokens_per_second(run),
            "accuracy": accuracy,
            "accuracy per training hour": accuracy / hours if hours else None,
        }
    return pd.DataFrame(rows).T.apply(pd.to_numeric)


# ---- Summary -----------------------------------------------------------------------------
def summary_markdown(frame, results, scores, tests, intervals, parts):
    """Plain-language findings. Every number comes from the tables passed in."""
    if frame.empty or not results:
        return "_No runs to summarise._"
    lines = [f"All models are scored on the same **{len(frame)} customers**.", ""]
    ranked = scores.sort_values("macro_f1", ascending=False)
    lines.append("- **Ranking by macro-F1:** " + ", ".join(
        f"{name} {row.macro_f1:.3f} (accuracy {row.accuracy:.1%})" for name, row in ranked.iterrows()) + ".")
    for test in tests.itertuples(index=False):
        a, b, only_a, only_b, p = test
        row = intervals[(intervals["first"] == a) & (intervals["second"] == b)
                        & (intervals["metric"] == "macro_f1")].iloc[0]
        verdict = ("the difference in error rate is unlikely to be chance" if p < 0.05
                   else "the sample does not show a clear difference in error rate")
        lines.append(f"- **{a} vs {b}:** {a} alone is right on {only_a} rows and {b} alone on {only_b} "
                     f"(McNemar p = {p:.3g}), so {verdict}. Macro-F1 difference {row.difference:+.3f} "
                     f"(95% interval {row.ci_low:+.3f} to {row.ci_high:+.3f}).")
    f1 = per_category_f1(frame, model_columns(results))
    for run in results:
        gap = f1[XGB] - f1[run.label]
        if gap.max() > 0:
            lines.append(f"- **{run.label}** trails XGBoost most on **{gap.idxmax()}** "
                         f"(F1 {f1.loc[gap.idxmax(), run.label]:.3f} vs {f1.loc[gap.idxmax(), XGB]:.3f}).")
        if run.label in parts.index:
            row = parts.loc[run.label]
            lines.append(f"- **{run.label} by answer part:** risk flag F1 {row.risk_f1:.3f}, "
                         f"segment macro-F1 {row.segment_macro_f1:.3f}, {int(row.category_invalid)} invalid categories.")
    return "\n".join(lines)
