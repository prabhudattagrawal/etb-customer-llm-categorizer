"""Central settings. Every script imports paths and parameters from here.

Values can be overridden with environment variables (prefix ``ETB_``) so the
notebook can drive every stage without editing this file. Command-line flags
still win where a script exposes them.
"""
import json
import os
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


ROOT = Path(__file__).resolve().parent

# Folders
INPUT_MODEL_DIR = ROOT / "input_model"          # paste the base model here
OUTPUT_DIR = ROOT / "trained_output"            # everything trained / evaluated lands here
# Each fine-tune writes its own folder under model_runs/. Set ETB_RUN to point the
# command-line stages at a different run; the notebook passes paths explicitly.
RUN_KEY = os.environ.get("ETB_RUN", "qwen3_0_6b")
MODEL_RUN_DIR = OUTPUT_DIR / "model_runs" / RUN_KEY
ADAPTER_DIR = MODEL_RUN_DIR / "adapters"
REPORT_DIR = MODEL_RUN_DIR / "reports"
BASELINE_DIR = OUTPUT_DIR / "baseline"
LOG_DIR = MODEL_RUN_DIR / "logs"
DATA_DIR = ROOT / "data"

# Data files
RAW_DIR = DATA_DIR / "raw"
LABELLED_DIR = DATA_DIR / "labelled"
RAW_CSV = RAW_DIR / "customers.csv"
LABELLED_CSV = LABELLED_DIR / "labelled.csv"
RAW_PARQUET = RAW_DIR / "customers.parquet"
LABELLED_PARQUET = LABELLED_DIR / "labelled.parquet"
PROCESSED_DIR = DATA_DIR / "processed"
MLX_DIR = DATA_DIR / "mlx"                      # train/valid/test .jsonl for mlx_lm.lora

# Data generation
SEED = _env_int("ETB_SEED", 42)
N_CUSTOMERS = _env_int("ETB_N_CUSTOMERS", 6000)

# Taxonomy (edit labelling/rules.py together with this list)
CATEGORIES = [
    "Early-Warning", "Dormant", "Revolver",
    "Affluent Transactor", "Salary-Primary Digital", "Steady Mainstream",
]

SYSTEM_PROMPT = (
    "You are a credit risk analyst. Read the credit card ETB customer record. "
    "Reply with 'Thoughts:' (one sentence citing the data) then 'Category:' "
    "(exactly one of: " + ", ".join(CATEGORIES) + ")."
)

# LoRA training (mlx_lm.lora). Lower BATCH / MAX_SEQ if you run out of memory.
# 2,100 iterations ≈ 2 epochs over the 4,200-row training split at batch 4.
ITERS = _env_int("ETB_ITERS", 2100)
BATCH = _env_int("ETB_BATCH", 4)
LORA_LAYERS = _env_int("ETB_LORA_LAYERS", 16)
LEARNING_RATE = _env_float("ETB_LEARNING_RATE", 1e-4)
MAX_SEQ = _env_int("ETB_MAX_SEQ", 512)

# Evaluation
N_EVAL = _env_int("ETB_N_EVAL", 200)            # number of test rows the LLM generates for
MAX_NEW_TOKENS = _env_int("ETB_MAX_NEW_TOKENS", 120)


def ensure_dirs():
    for d in (ADAPTER_DIR, REPORT_DIR, BASELINE_DIR, LOG_DIR, INPUT_MODEL_DIR,
              RAW_CSV.parent, LABELLED_CSV.parent, PROCESSED_DIR, MLX_DIR):
        d.mkdir(parents=True, exist_ok=True)


def is_mlx_model(path):
    """True when a folder holds an mlx_lm-converted model rather than a raw HF snapshot."""
    try:
        return "quantization" in json.loads((Path(path) / "config.json").read_text())
    except (OSError, ValueError):
        return False


# The folder used when a script is not told which model to load. Set ETB_MODEL to
# switch it; keeping it explicit stops a newly downloaded model from silently
# becoming the default.
DEFAULT_MODEL = os.environ.get("ETB_MODEL", "Qwen3-0.6B-4bit")


def find_model_path(override=None):
    """Return the model folder: --model override, else the model pasted into input_model/."""
    if override:
        return Path(override).expanduser().resolve()
    if (INPUT_MODEL_DIR / "config.json").exists():
        return INPUT_MODEL_DIR
    preferred = INPUT_MODEL_DIR / DEFAULT_MODEL
    if (preferred / "config.json").exists():
        return preferred
    found = sorted(p for p in INPUT_MODEL_DIR.iterdir()
                   if p.is_dir() and (p / "config.json").exists())
    if found:
        # Prefer a converted checkpoint: a raw Hugging Face snapshot needs mlx_lm.convert first.
        return next((p for p in found if is_mlx_model(p)), found[0])
    raise SystemExit(
        "No model found in input_model/. Paste an MLX model folder there "
        "(it must contain config.json and *.safetensors), or run:\n"
        "  python input_model/download_model.py"
    )
