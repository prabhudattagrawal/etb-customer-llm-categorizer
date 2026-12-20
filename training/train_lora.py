"""Step 5: LoRA fine-tune with MLX (Apple Silicon).

Reads the base model from input_model/ and data from data/mlx/.
By default, writes the adapter to trained_output/model_runs/qwen3_0_6b/adapters/
and a log to trained_output/model_runs/qwen3_0_6b/logs/. Use --adapter-path and
--log-path for other runs.

The LoRA recipe (rank, scale, dropout, target projections, optimizer) comes from
config.py and is passed to mlx-lm as a config file written next to the adapter
(lora_config.yaml). Command-line flags still override it. Use --mlx-defaults to
train with mlx-lm's own defaults instead (rank 8, scale 20), as runs before v1.5.3 did.

After training, the checkpoint with the lowest validation loss replaces
adapters.safetensors (the file evaluation loads); the last-step adapter is kept as
final_adapters.safetensors and the choice is written to best_checkpoint.json.
Use --keep-final to skip this. Validation runs every 100 steps on --val-batches
batches (default 25, as mlx-lm); -1 uses the whole validation set, which is slower
but less noisy.

Out of memory? Try:  --batch-size 2 --grad-accumulation-steps 2 --grad-checkpoint
Keep --max-seq-length at 640: since v1.5.0 (rules in the system prompt)
examples reach 516 tokens, and mlx-lm truncates the end, which is the answer.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config


# mlx-lm has printed validation loss in two styles across versions.
_VAL_PATTERNS = (
    re.compile(r"Iter (\d+): Val loss ([0-9.]+)"),          # "Iter 200: Val loss 0.512, ..."
    re.compile(r"^\s*(\d[\d,]*)\s+val\s+([0-9.]+)", re.M),  # "   200    val 0.040    19.83s"
)


def validation_losses(log_text):
    """{step: val_loss} parsed from an mlx-lm training log."""
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", log_text).replace("\r", "\n")
    losses = {}
    for pattern in _VAL_PATTERNS:
        for step, loss in pattern.findall(text):
            losses[int(step.replace(",", ""))] = float(loss)
    return losses


def select_best_checkpoint(adapter_path, log_path, final_step):
    """Make the lowest-validation-loss checkpoint the adapter that evaluation loads.

    Only steps with a saved checkpoint (every 200) or the final step are eligible.
    Returns the summary written to best_checkpoint.json, or None if nothing parsed.
    """
    adapter_path = Path(adapter_path)
    losses = validation_losses(Path(log_path).read_text(errors="replace"))
    saved = {step: adapter_path / f"{step:07d}_adapters.safetensors" for step in losses}
    eligible = {step: loss for step, loss in losses.items()
                if step == final_step or saved[step].is_file()}
    if not eligible:
        print("No validation losses found in the log; keeping the final adapter.")
        return None
    best = min(eligible, key=lambda step: (eligible[step], -step))
    final = adapter_path / "adapters.safetensors"
    shutil.copyfile(final, adapter_path / "final_adapters.safetensors")
    if best != final_step:
        shutil.copyfile(saved[best], final)
    summary = {"best_step": best, "best_val_loss": eligible[best], "final_step": final_step,
               "final_val_loss": losses.get(final_step), "val_losses": dict(sorted(losses.items()))}
    (adapter_path / "best_checkpoint.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Best checkpoint: step {best} (val loss {eligible[best]:.4f}); "
          f"final step {final_step} kept as final_adapters.safetensors")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="override model folder (default: input_model/)")
    ap.add_argument("--iters", type=int, default=config.ITERS)
    ap.add_argument("--batch-size", type=int, default=config.BATCH)
    ap.add_argument("--num-layers", type=int, default=config.LORA_LAYERS)
    ap.add_argument("--learning-rate", type=float, default=config.LEARNING_RATE)
    ap.add_argument("--max-seq-length", type=int, default=config.MAX_SEQ)
    ap.add_argument("--adapter-path", type=Path, default=config.ADAPTER_DIR)
    ap.add_argument("--log-path", type=Path, default=config.LOG_DIR / "train.log")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--grad-accumulation-steps", type=int, default=1,
                    help="keep the effective batch when lowering --batch-size (e.g. 2 x 2 = 4)")
    ap.add_argument("--no-mask-prompt", action="store_true", help="use if your mlx-lm lacks --mask-prompt")
    ap.add_argument("--rank", type=int, default=config.LORA_RANK)
    ap.add_argument("--scale", type=float, default=config.LORA_SCALE, help="PEFT lora_alpha / r")
    ap.add_argument("--dropout", type=float, default=config.LORA_DROPOUT)
    ap.add_argument("--optimizer", default=config.OPTIMIZER)
    ap.add_argument("--val-batches", type=int, default=25,
                    help="validation batches per eval (-1 = full validation set)")
    ap.add_argument("--keep-final", action="store_true",
                    help="keep the last-step adapter instead of the best-validation checkpoint")
    ap.add_argument("--mlx-defaults", action="store_true",
                    help="skip the recipe file and use mlx-lm's default LoRA settings")
    args = ap.parse_args()

    config.ensure_dirs()
    if not (config.MLX_DIR / "train.jsonl").exists():
        raise SystemExit("data/mlx/train.jsonl missing. Run dataset_prep/build_dataset.py first.")
    model_path = config.find_model_path(args.model)
    args.adapter_path.mkdir(parents=True, exist_ok=True)
    args.log_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, "-m", "mlx_lm", "lora",
           "--model", str(model_path), "--train", "--data", str(config.MLX_DIR),
           "--iters", str(args.iters), "--batch-size", str(args.batch_size),
           "--num-layers", str(args.num_layers), "--learning-rate", str(args.learning_rate),
           "--max-seq-length", str(args.max_seq_length),
           "--adapter-path", str(args.adapter_path),
           "--steps-per-eval", "100", "--save-every", "200",
           "--val-batches", str(args.val_batches)]
    if not args.mlx_defaults:
        recipe = {
            "lora_parameters": {"rank": args.rank, "scale": args.scale,
                                "dropout": args.dropout, "keys": config.LORA_KEYS},
            "optimizer": args.optimizer,
        }
        recipe_path = args.adapter_path / "lora_config.yaml"
        # JSON is valid YAML, so no PyYAML dependency is needed to write it.
        recipe_path.write_text(json.dumps(recipe, indent=2) + "\n")
        cmd += ["--config", str(recipe_path)]
    if not args.no_mask_prompt:
        cmd.append("--mask-prompt")
    if args.grad_checkpoint:
        cmd.append("--grad-checkpoint")
    if args.grad_accumulation_steps > 1:
        cmd += ["--grad-accumulation-steps", str(args.grad_accumulation_steps)]

    print("Model:", model_path)
    print("Running:", " ".join(cmd), "\n")
    with args.log_path.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        code = proc.wait()
    if code != 0:
        raise SystemExit(f"Training failed (exit {code}). See {args.log_path}. "
                         "If the error mentions --mask-prompt, rerun with --no-mask-prompt.")
    if not args.keep_final:
        select_best_checkpoint(args.adapter_path, args.log_path, args.iters)
    print(f"\nDone. Adapter saved in {args.adapter_path}")


if __name__ == "__main__":
    main()
