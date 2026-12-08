"""Central settings. Every script imports paths and parameters from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Folders
INPUT_MODEL_DIR = ROOT / "input_model"          # paste the base model here
OUTPUT_DIR = ROOT / "trained_output"            # everything trained / evaluated lands here
ADAPTER_DIR = OUTPUT_DIR / "adapters"
REPORT_DIR = OUTPUT_DIR / "reports"
BASELINE_DIR = OUTPUT_DIR / "baseline"
LOG_DIR = OUTPUT_DIR / "logs"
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
SEED = 42
N_CUSTOMERS = 30000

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
ITERS = 5250
BATCH = 4
LORA_LAYERS = 16
LEARNING_RATE = 1e-4
MAX_SEQ = 512

# Evaluation
N_EVAL = 200            # number of test rows the LLM generates for
MAX_NEW_TOKENS = 120


def ensure_dirs():
    for d in (ADAPTER_DIR, REPORT_DIR, BASELINE_DIR, LOG_DIR, INPUT_MODEL_DIR,
              RAW_CSV.parent, LABELLED_CSV.parent, PROCESSED_DIR, MLX_DIR):
        d.mkdir(parents=True, exist_ok=True)


def find_model_path(override=None):
    """Return the model folder: --model override, else the model pasted into input_model/."""
    if override:
        return Path(override).expanduser().resolve()
    if (INPUT_MODEL_DIR / "config.json").exists():
        return INPUT_MODEL_DIR
    found = sorted(p for p in INPUT_MODEL_DIR.iterdir()
                   if p.is_dir() and (p / "config.json").exists())
    if found:
        return found[0]
    raise SystemExit(
        "No model found in input_model/. Paste an MLX model folder there "
        "(it must contain config.json and *.safetensors), or run:\n"
        "  python input_model/download_model.py"
    )
