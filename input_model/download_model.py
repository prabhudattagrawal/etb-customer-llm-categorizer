"""Optional helper: download a model into this folder (or paste one in manually).

Works for MLX-community checkpoints and Hugging Face Transformers models:

  python input_model/download_model.py
  python input_model/download_model.py --repo mlx-community/Qwen3-0.6B-4bit
  python input_model/download_model.py --repo Qwen/Qwen2.5-1.5B-Instruct
"""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="mlx-community/Qwen3-0.6B-4bit",
                help="Hugging Face model ID")
args = ap.parse_args()

dest = Path(__file__).resolve().parent / args.repo.split("/")[-1]
snapshot_download(repo_id=args.repo, local_dir=str(dest))
print("Downloaded to", dest)
