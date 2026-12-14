"""Optional helper: download a Hugging Face model into input_model/ for Colab QLoRA.

  python input_model/download_model.py --repo Qwen/Qwen2.5-1.5B-Instruct
  python input_model/download_model.py --repo Qwen/Qwen3-1.5B-Instruct
"""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="Qwen/Qwen2.5-1.5B-Instruct", help="Hugging Face model ID")
args = ap.parse_args()

dest = Path(__file__).resolve().parent / args.repo.split("/")[-1]
snapshot_download(repo_id=args.repo, local_dir=str(dest))
print("Downloaded to", dest)