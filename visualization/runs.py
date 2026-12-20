"""Discover saved LoRA runs and turn their artifacts into numbers.

A run is a base model plus an adapter written by either backend:

* ``mlx``  — ``adapters.safetensors`` and step snapshots next to an MLX
  ``adapter_config.json`` (``lora_parameters`` -> ``rank``/``scale``).
* ``peft`` — PEFT ``adapter_model.safetensors`` and ``checkpoint-*`` folders next
  to an ``adapter_config.json`` (``r``/``lora_alpha``).

Both store the same low-rank factors in transposed layouts, so `read_adapter`
normalises to ``A (rank, in)`` and ``B (out, rank)`` and no caller has to care.
"""
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors import safe_open

import config
from evaluation.model_comparison import run_label

ROOT = config.ROOT
MODEL_RUN = config.MODEL_RUN_DIR

# The directory ETB_LLM_Categoriser.ipynb writes (MODEL_RUN["output_dir"]). Every
# figure is resolved from this path, so there is no dated run key to keep in sync.
LIVE_KEY = MODEL_RUN.name

# Runs ETB_LoRA_Inspection.ipynb draws, in this order.
INSPECT_RUNS = ("qwen3_0_6b", "qwen25_1_5b_mlx")


def run_dir(key: str) -> Path:
    """Folder for a named run under trained_output/model_runs/."""
    return MODEL_RUN.parent / key


def figure_dir(run) -> Path:
    """Where a run's PNG and HTML charts are written."""
    return Path(run.reports) / "figures"

_KEY_RE = re.compile(
    r"layers\.(\d+)\.(?:self_attn|mlp)\.([a-z_]+_proj)\.(lora_[aAbB])(?:\.weight)?$"
)


@dataclass(frozen=True)
class Run:
    """One saved fine-tune: where its files are and how to read them."""

    key: str
    label: str
    format: str
    adapter: Path
    config_path: Path
    history_path: Path
    checkpoints: tuple
    reports: Path
    base_model: Path
    rank: int
    scale: float
    model: str = ""          # plain model name, e.g. "Qwen2.5 1.5B"

    @property
    def title(self):
        """Chart-title ending, e.g. "Qwen2.5 1.5B · rank 16"."""
        return f"{self.model or self.key} · rank {self.rank}"


def model_label(key):
    """Plain model name for a run folder, whether or not it has been trained."""
    info = run_dir(key) / "reports" / "run_info.json"
    return run_label(key, json.loads(info.read_text()) if info.is_file() else None)


def inspection_keys(keys=INSPECT_RUNS, smoke=False):
    """Run folders to inspect, in order.

    ``ETB_INSPECT_RUNS`` (comma-separated) replaces ``keys``. ``smoke=True`` or
    ``ETB_SMOKE=1`` switches to the ``_smoke`` folders.
    """
    override = [key.strip() for key in os.environ.get("ETB_INSPECT_RUNS", "").split(",") if key.strip()]
    smoke = smoke or os.environ.get("ETB_SMOKE") == "1"
    return [key + "_smoke" if smoke and not key.endswith("_smoke") else key for key in override or keys]


def load_runs(keys):
    """{key: Run} for every run that has an adapter; the others are reported and left out."""
    loaded = {}
    for key in keys:
        if _live_spec(run_dir(key)) is None:
            print(f"SKIPPED  {model_label(key)}: no adapter in {run_dir(key)}")
        else:
            loaded[key] = load_run(key)
    if not loaded:
        raise FileNotFoundError(f"None of these runs has an adapter: {', '.join(keys)}. "
                                "Train them in ETB_LLM_Categoriser.ipynb first.")
    return loaded


def _checkpoint_list(directory, pattern, final):
    """Sorted (step, path) pairs, with the final adapter as the last entry."""
    found = [(int(path.name[:7]), path) for path in sorted(directory.glob(pattern))]
    return tuple(found + [(final[0], final[1])])


def available_runs():
    """{key: human label} for every run folder that holds an adapter."""
    runs = {}
    for directory in sorted(MODEL_RUN.parent.iterdir()) if MODEL_RUN.parent.is_dir() else []:
        if not directory.is_dir():
            continue
        spec = _live_spec(directory)
        if spec is None:
            continue
        saved = datetime.fromtimestamp(spec["adapter"].stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        runs[directory.name] = (f"{spec['format'].upper()} run · {saved} · "
                                f"{len(spec['checkpoints'])} checkpoints")
    return runs


def default_run():
    """The live run directory written by ETB_LLM_Categoriser.ipynb."""
    return LIVE_KEY


def load_run(key=None):
    """Resolve a run folder, including its effective LoRA scale and base model."""
    key = LIVE_KEY if key is None else key
    directory = run_dir(key)
    spec = _live_spec(directory)
    if spec is None:
        raise FileNotFoundError(
            f"{directory} holds no adapter; train a run into it first "
            f"(ETB_RUN={key} python training/train_lora.py ...)."
        )
    spec = {"label": available_runs().get(key, key), **spec}

    cfg = json.loads(spec["config_path"].read_text())
    if spec["format"] == "mlx":
        rank = int(cfg["lora_parameters"]["rank"])
        scale = float(cfg["lora_parameters"]["scale"])
        recorded = Path(cfg.get("model") or "")
    else:
        rank = int(cfg["r"])
        scale = float(cfg["lora_alpha"]) / rank
        recorded = Path(cfg.get("base_model_name_or_path") or "")

    base_model = recorded if recorded.is_dir() else None
    if base_model is None and recorded.name:
        # Adapters written elsewhere record a repo id or a path from another machine.
        candidate = config.INPUT_MODEL_DIR / recorded.name
        base_model = candidate if candidate.is_dir() else None
    if base_model is None:
        base_model = config.find_model_path()

    return Run(key=key, reports=directory / "reports", base_model=base_model,
               rank=rank, scale=scale, model=model_label(key), **spec)


def read_adapter(path, fmt):
    """{(layer, projection): {"A": rank×in, "B": out×rank}} for one adapter file."""
    with safe_open(str(path), framework="np") as handle:
        raw = {key: handle.get_tensor(key) for key in handle.keys()}

    factors = {}
    for key, tensor in raw.items():
        match = _KEY_RE.search(key)
        if not match:
            continue
        layer, projection = int(match.group(1)), match.group(2)
        which = match.group(3)[-1].lower()
        factors.setdefault((layer, projection), {})[which] = np.asarray(tensor, dtype=np.float32)

    modules = {}
    for module, parts in factors.items():
        if set(parts) != {"a", "b"}:
            continue
        a, b = parts["a"], parts["b"]
        if fmt == "mlx":            # a (in, rank), b (rank, out)
            a, b = a.T, b.T
        modules[module] = {"A": a, "B": b}   # A (rank, in), B (out, rank)
    return modules


def module_table(modules, scale):
    """Per-module sizes: factor norms, update norms, and the ΔW spectrum."""
    rows = []
    for (layer, projection), parts in sorted(modules.items()):
        a, b = parts["A"], parts["B"]
        delta = b @ a
        rows.append({
            "layer": layer,
            "projection": projection,
            "rank": a.shape[0],
            "a_norm": float(np.linalg.norm(a)),
            "b_norm": float(np.linalg.norm(b)),
            "dw_norm": float(scale * np.linalg.norm(delta)),
            "dw_max": float(scale * np.abs(delta).max()),
            # Nonzero singular values of B·A equal sqrt(eig(A·Aᵀ · Bᵀ·B)), an r×r problem.
            "sv": scale * np.sqrt(np.clip(np.linalg.eigvals((a @ a.T) @ (b.T @ b)).real, 0, None)),
        })
    frame = pd.DataFrame(rows)
    frame["sv"] = frame["sv"].apply(lambda values: np.sort(np.asarray(values, dtype=np.float32))[::-1])
    return frame


def _parse_compact(value):
    value = value.strip()
    return float(value[:-1]) * 1e3 if value.endswith("k") else float(value)


def _mlx_history(log_path):
    """Rows of an mlx-lm log table, in log order.

    Training rows (``10    0.723 ▼    28    1.0k``) fill loss / tok_s / tokens.
    Validation rows (``30    val 0.103    6.38s``) fill only ``val_loss``; each
    kind leaves the other's columns as NaN.
    """
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", Path(log_path).read_text(errors="replace"))
    rows = []
    for line in text.replace("\r", "\n").split("\n"):
        match = re.match(r"^\s+(\d[\d,]*)\s+([0-9.]+)\s+[▲▼]?\s*([0-9.]+)\s+([0-9.]+k?)\s*$", line)
        if match:
            rows.append({
                "step": int(match.group(1).replace(",", "")),
                "loss": float(match.group(2)),
                "tok_s": float(match.group(3)),
                "tokens": _parse_compact(match.group(4)),
                "val_loss": np.nan,
            })
            continue
        match = re.match(r"^\s+(\d[\d,]*)\s+val\s+([0-9.]+)\s+[0-9.]+s\s*$", line)
        if match:
            rows.append({
                "step": int(match.group(1).replace(",", "")),
                "loss": np.nan, "tok_s": np.nan, "tokens": np.nan,
                "val_loss": float(match.group(2)),
            })
    return pd.DataFrame(rows)


def _peft_history(state_path):
    state = json.loads(Path(state_path).read_text())
    return pd.DataFrame([
        {"step": row["step"], "loss": row["loss"],
         "grad_norm": row.get("grad_norm"), "lr": row.get("learning_rate")}
        for row in state.get("log_history", [])
        if "loss" in row and "grad_norm" in row
    ])


def _last_step(history_path):
    """Final iteration number from a run's own log; 0 when the log is missing."""
    history_path = Path(history_path)
    if not history_path.is_file():
        return 0
    frame = _peft_history(history_path) if history_path.suffix == ".json" else _mlx_history(history_path)
    return int(frame["step"].max()) if not frame.empty else 0


def _live_spec(directory=None):
    """Descriptor for one run directory, or None when it holds no adapter.

    Defining a run by its folder lets a freshly retrained adapter be inspected
    without editing a dated key first.
    """
    directory = MODEL_RUN if directory is None else Path(directory)
    adapters = directory / "adapters"
    mlx_adapter = adapters / "adapters.safetensors"
    peft_adapter = adapters / "adapter_model.safetensors"

    if mlx_adapter.is_file() and (adapters / "adapter_config.json").is_file():
        fmt = "mlx"
        adapter = mlx_adapter
        config_path = adapters / "adapter_config.json"
        history_path = directory / "logs/train.log"
        saved_steps = [int(path.name[:7]) for path in adapters.glob("0[0-9]*_adapters.safetensors")]
        final_step = _last_step(history_path) or max(saved_steps, default=0)
        # train_lora.py (v1.5.0) may swap the best-validation checkpoint into
        # adapters.safetensors; the last step then lives in final_adapters.safetensors.
        last = adapters / "final_adapters.safetensors"
        checkpoints = _checkpoint_list(adapters, "0[0-9]*_adapters.safetensors",
                                       (final_step, last if last.is_file() else adapter))
    elif peft_adapter.is_file() and (adapters / "adapter_config.peft.json").is_file():
        states = sorted((adapters / "checkpoints").glob("checkpoint-*/trainer_state.json"),
                        key=lambda path: int(path.parent.name.split("-")[-1]))
        if not states:
            return None
        fmt = "peft"
        adapter = peft_adapter
        config_path = adapters / "adapter_config.peft.json"
        history_path = states[-1]
        saved_steps = [int(path.parent.name.split("-")[-1])
                       for path in (adapters / "checkpoints").glob("checkpoint-*")]
        final_step = _last_step(history_path) or max(saved_steps, default=0)
        checkpoints = tuple(
            (int(path.parent.name.split("-")[-1]), path)
            for path in sorted((adapters / "checkpoints").glob("checkpoint-*/adapter_model.safetensors"))
        ) + ((final_step, adapter),)
    else:
        return None

    unique = dict(checkpoints)          # a checkpoint saved at the final step duplicates the adapter
    return {
        "format": fmt,
        "adapter": adapter,
        "config_path": config_path,
        "history_path": history_path,
        "checkpoints": tuple(sorted(unique.items())),
    }


def training_history(run):
    """Loss (and throughput or gradient norm) sampled from the run's own log.

    MLX runs also carry ``val_loss`` on separate validation rows, where ``loss`` is
    NaN. Use ``history.dropna(subset=["loss"])`` for the training rows alone.
    """
    frame = _mlx_history(run.history_path) if run.format == "mlx" else _peft_history(run.history_path)
    if frame.empty or frame["loss"].isna().all():
        raise ValueError(f"No training history parsed from {run.history_path}")
    train_loss = frame["loss"].dropna()         # validation rows have no training loss
    frame["smooth"] = train_loss.ewm(span=max(3, len(train_loss) // 40), adjust=False).mean()
    return frame


def checkpoint_table(run):
    """Long table of per-module update norms for every saved checkpoint."""
    frames = []
    for step, path in run.checkpoints:
        frame = module_table(read_adapter(path, run.format), run.scale)
        frame["step"] = step
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    table["module"] = table["layer"].astype(str) + "·" + table["projection"]
    return table.drop_duplicates(subset=["step", "layer", "projection"], keep="last")
