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

# Taxonomy (v1.5.0). Each customer gets two independent answers:
#   a risk flag (Early-Warning or not) and a behaviour segment.
# The combined CATEGORY keeps the old six-way label: Early-Warning when flagged,
# otherwise the segment. labelling/rules.py reads the thresholds below, and the
# system prompt is built from them, so the prompt and the labels cannot drift apart.
RISK_LABEL = "Early-Warning"
SEGMENTS = [
    "Dormant", "Revolver", "Affluent Transactor",
    "Salary-Primary Digital", "Steady Mainstream",
]
CATEGORIES = [RISK_LABEL] + SEGMENTS

RULES = {
    "risk_dpd_alone": 2,          # missed payments in 12m that flag a customer by themselves
    "risk_util": 75,              # ...or 1+ missed payment with utilisation >= this
    "risk_trend": -25,            # ...or 1+ missed payment with spend trend <= this (%)
    "dormant_txn": 6,             # Dormant: transactions in 6m <= this
    "dormant_spend": 10000,       # ...or spend in 6m <= this (₹)
    "revolver_util": 60,          # Revolver: utilisation >= this and payment not full
    "affluent_spend": 150000,     # Affluent Transactor: full payer, spend >= this,
    "affluent_util": 40,          # ...and utilisation < this
    "digital_share": 60,          # Salary-Primary Digital: salary credit, digital >= this, not minimum payer
}


def rules_text():
    """The labelling rules in plain words, for the system prompt."""
    r = RULES
    return (
        f"Risk flag: yes if Delinquency 12m >= {r['risk_dpd_alone']}, or Delinquency 12m >= 1 "
        f"with Util >= {r['risk_util']}% or spend trend <= {r['risk_trend']}%; otherwise no.\n"
        "Segment (first match wins): "
        f"Dormant if Txns 6m <= {r['dormant_txn']} or Spend 6m <= ₹{r['dormant_spend']:,}; "
        f"Revolver if Util >= {r['revolver_util']}% and payment is not full; "
        f"Affluent Transactor if payment is full, Spend 6m >= ₹{r['affluent_spend']:,} "
        f"and Util < {r['affluent_util']}%; "
        f"Salary-Primary Digital if salary credit is yes, Digital share >= {r['digital_share']}% "
        "and payment is not minimum; otherwise Steady Mainstream.\n"
        f"Category: {RISK_LABEL} if the risk flag is yes, otherwise the segment."
    )


SYSTEM_PROMPT = (
    "You are a credit risk analyst. Read the credit card ETB customer record and apply these rules.\n"
    + rules_text() + "\n"
    "Reply with 'Thoughts:' (one sentence citing the data), then 'Risk flag:' (yes or no), "
    "'Segment:' (exactly one of: " + ", ".join(SEGMENTS) + ") and 'Category:' "
    "(exactly one of: " + ", ".join(CATEGORIES) + ")."
)

# Labels and training mix (v1.5.0)
# Near-cutoff label noise (v1.5.0): labels are computed on slightly jittered copies of
# the rule inputs, so only customers close to a threshold can change label. The value
# scales the jitter (1.0 = util/digital ±2 pts, trend ±3 pts, spend ±3%, all 1 sd); 0 = off.
LABEL_NOISE = _env_float("ETB_LABEL_NOISE", 1.0)
BALANCE_RATIO = _env_float("ETB_BALANCE_RATIO", 0.35)   # LLM train.jsonl: each class >= ratio x largest; 0 = off

# LoRA training (mlx_lm.lora). Lower BATCH (not MAX_SEQ) if you run out of memory.
# 2,100 iterations at batch 4 ≈ 1.5 passes over the rebalanced train.jsonl (~5,600 rows;
# 4,200 before rebalancing).
ITERS = _env_int("ETB_ITERS", 2100)
BATCH = _env_int("ETB_BATCH", 4)
LORA_LAYERS = _env_int("ETB_LORA_LAYERS", 16)
LEARNING_RATE = _env_float("ETB_LEARNING_RATE", 1e-4)
MAX_SEQ = _env_int("ETB_MAX_SEQ", 640)   # examples reach 516 tokens (Qwen3); keep 640

# LoRA recipe, matched to the earlier QLoRA run (95% accuracy) rather than the mlx-lm
# defaults (rank 8, scale 20, attention-only keys) that the earlier MLX runs used.
# mlx-lm takes scale directly; PEFT's equivalent is lora_alpha / r = 32 / 16 = 2.
LORA_RANK = _env_int("ETB_LORA_RANK", 16)
LORA_ALPHA = _env_float("ETB_LORA_ALPHA", 32.0)
LORA_SCALE = LORA_ALPHA / LORA_RANK
LORA_DROPOUT = _env_float("ETB_LORA_DROPOUT", 0.05)
LORA_KEYS = [
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
]
OPTIMIZER = os.environ.get("ETB_OPTIMIZER", "adamw")

# Evaluation
N_EVAL = _env_int("ETB_N_EVAL", 450)            # test rows every model is scored on
EVAL_MIN_PER_CLASS = _env_int("ETB_EVAL_MIN_PER_CLASS", 0)  # 0 = plain random sample; above 0 = floor per category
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
