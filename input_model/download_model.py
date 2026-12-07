"""Optional helper: download an MLX model into this folder (or paste one in manually).

  python input_model/download_model.py
  python input_model/download_model.py --repo mlx-community/Qwen2.5-3B-Instruct-4bit
"""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
args = ap.parse_args()

dest = Path(__file__).resolve().parent / args.repo.split("/")[-1]
snapshot_download(repo_id=args.repo, local_dir=str(dest))
print("Downloaded to", dest)
