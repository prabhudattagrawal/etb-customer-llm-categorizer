"""Run the whole pipeline in order.   python run_all.py [--skip-training] [--skip-eval]"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ("1 generate data", "data_generation/generate_data.py", "data"),
    ("2 label data", "labelling/label_data.py", "data"),
    ("3 build dataset", "dataset_prep/build_dataset.py", "data"),
    ("4 xgboost baseline", "baseline/xgb_baseline.py", "data"),
    ("5 lora training", "training/train_lora.py", "train"),
    ("6 evaluate", "evaluation/evaluate.py", "eval"),
    ("7 show examples", "evaluation/show_examples.py", "eval"),
]

ap = argparse.ArgumentParser()
ap.add_argument("--skip-training", action="store_true")
ap.add_argument("--skip-eval", action="store_true")
args = ap.parse_args()

for name, script, kind in STEPS:
    if (kind == "train" and args.skip_training) or (kind == "eval" and args.skip_eval):
        continue
    print(f"\n{'=' * 20} {name} {'=' * 20}")
    if subprocess.call([sys.executable, str(ROOT / script)], cwd=ROOT) != 0:
        sys.exit(f"Step '{name}' failed.")
