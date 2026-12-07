"""Step 5: LoRA fine-tune with MLX (Apple Silicon).

Reads the base model from input_model/ and data from data/mlx/.
Writes the trained adapter to trained_output/adapters/ and a log to trained_output/logs/.

Out of memory? Try:  --batch-size 2 --max-seq-length 384 --grad-checkpoint
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="override model folder (default: input_model/)")
    ap.add_argument("--iters", type=int, default=config.ITERS)
    ap.add_argument("--batch-size", type=int, default=config.BATCH)
    ap.add_argument("--num-layers", type=int, default=config.LORA_LAYERS)
    ap.add_argument("--learning-rate", type=float, default=config.LEARNING_RATE)
    ap.add_argument("--max-seq-length", type=int, default=config.MAX_SEQ)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--no-mask-prompt", action="store_true", help="use if your mlx-lm lacks --mask-prompt")
    args = ap.parse_args()

    config.ensure_dirs()
    if not (config.MLX_DIR / "train.jsonl").exists():
        raise SystemExit("data/mlx/train.jsonl missing. Run dataset_prep/build_dataset.py first.")
    model_path = config.find_model_path(args.model)

    cmd = [sys.executable, "-m", "mlx_lm.lora",
           "--model", str(model_path), "--train", "--data", str(config.MLX_DIR),
           "--iters", str(args.iters), "--batch-size", str(args.batch_size),
           "--num-layers", str(args.num_layers), "--learning-rate", str(args.learning_rate),
           "--max-seq-length", str(args.max_seq_length),
           "--adapter-path", str(config.ADAPTER_DIR),
           "--steps-per-eval", "100", "--save-every", "200"]
    if not args.no_mask_prompt:
        cmd.append("--mask-prompt")
    if args.grad_checkpoint:
        cmd.append("--grad-checkpoint")

    print("Model:", model_path)
    print("Running:", " ".join(cmd), "\n")
    log_path = config.LOG_DIR / "train.log"
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        code = proc.wait()
    if code != 0:
        raise SystemExit(f"Training failed (exit {code}). See {log_path}. "
                         "If the error mentions --mask-prompt, rerun with --no-mask-prompt.")
    print(f"\nDone. Adapter saved in {config.ADAPTER_DIR}")


if __name__ == "__main__":
    main()
