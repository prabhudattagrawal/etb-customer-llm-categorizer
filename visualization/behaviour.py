"""Compare the untouched base model with the fine-tuned one on held-out records.

Answers are generated greedily, so reruns are deterministic. The base checkpoints are
instruct-tuned (Qwen3 is a hybrid-thinking model), but they have not seen this task's
answer format. Prompts are built with thinking switched off, so the base model does not
spend its tokens inside ``<think>``, and it gets a longer token budget to reach
``Category:``; the fine-tuned model stops on its own.
"""
import gc
import json
import re

import pandas as pd

import config
from visualization import runs


def parse_category(text):
    """Read the first taxonomy label after ``Category:``; anything else is INVALID."""
    match = re.search(r"Category:\s*([A-Za-z][A-Za-z \-]*)", text or "")
    if not match:
        return "INVALID"
    candidate = match.group(1).strip().lower()
    for category in sorted(config.CATEGORIES, key=len, reverse=True):
        if candidate.startswith(category.lower()):
            return category
    return "INVALID"


def _records():
    path = config.MLX_DIR / "test.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return pd.DataFrame({
        "messages": [row["messages"][:2] for row in rows],
        "category": [row["messages"][-1]["content"].split("Category:")[-1].strip() for row in rows],
    })


def sample_records(n_per_class=10, seed=None):
    """Stratified test sample: up to ``n_per_class`` records per category."""
    seed = config.SEED if seed is None else seed
    frame = _records()
    parts = [group.sample(min(n_per_class, len(group)), random_state=seed)
             for _, group in frame.groupby("category")]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def _check_compatible(run):
    hidden = int(json.loads((run.base_model / "config.json").read_text())["hidden_size"])
    modules = runs.read_adapter(run.adapter, run.format)
    probe = modules[min(layer for layer, _ in modules), "q_proj"]
    if probe["A"].shape[1] != hidden:
        raise ValueError(
            f"{run.base_model.name} does not match this adapter: hidden size {hidden} "
            f"vs adapter input {probe['A'].shape[1]}."
        )


def _answer(model, tokenizer, prompts, max_tokens):
    from mlx_lm import generate

    return [generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False)
            for prompt in prompts]


def _chat_prompt(tokenizer, messages):
    """Generation prompt with thinking off; plain template if that option is unsupported."""
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _free_memory():
    """Return a deleted model's memory, including MLX's buffer cache, before the next load."""
    import mlx.core as mx

    gc.collect()
    mx.clear_cache()


def compare(run, n_per_class=10, base_max_tokens=400, seed=None):
    """Answer the same prompts with the base model and with base + adapter."""
    from mlx_lm import load

    _check_compatible(run)
    sample = sample_records(n_per_class, seed)

    base_model, tokenizer = load(str(run.base_model))
    # The same prompts go to the base and the tuned model.
    sample["prompt"] = [_chat_prompt(tokenizer, messages) for messages in sample["messages"]]
    sample["base_answer"] = _answer(base_model, tokenizer, sample["prompt"], base_max_tokens)
    sample["base_pred"] = sample["base_answer"].map(parse_category)
    del base_model
    _free_memory()

    tuned_model, _ = load(str(run.base_model), adapter_path=str(run.adapter.parent))
    sample["tuned_answer"] = _answer(tuned_model, tokenizer, sample["prompt"], config.MAX_NEW_TOKENS)
    sample["tuned_pred"] = sample["tuned_answer"].map(parse_category)
    del tuned_model
    _free_memory()
    return sample
