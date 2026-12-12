"""Convert a PEFT LoRA adapter (Transformers / QLoRA) to MLX-LM adapter format.

The Colab QLoRA run writes a PEFT adapter (``adapter_model.safetensors`` with
PEFT parameter names). MLX-LM expects ``adapters.safetensors`` next to an
``adapter_config.json`` that holds ``num_layers`` and ``lora_parameters``.

The conversion is a rename, a transpose and an alpha -> scale rewrite, because
both frameworks store the same low-rank factors in transposed layouts:

  PEFT:  y = base(x) + (alpha / r) * (x @ A.T) @ B.T     A (r, in),  B (out, r)
  MLX:   y = base(x) + scale * (x @ lora_a) @ lora_b     lora_a (in, r), lora_b (r, out)

so ``lora_A.weight -> lora_a.T``, ``lora_B.weight -> lora_b.T`` and
``scale = lora_alpha / r``.

  python training/convert_peft_adapter.py \
      --peft-adapter trained_output/model_runs/qwen3_0_6b/colab_qlora/adapters \
      --output trained_output/model_runs/qwen3_0_6b/adapters \
      --model input_model/Qwen3-0.6B-bf16

The base must match the precision used for training. PEFT adapters from Colab
were trained against the bfloat16 checkpoint, so download and convert it first:

  python input_model/download_model.py --repo Qwen/Qwen3-0.6B
  mlx_lm convert --hf-path input_model/Qwen3-0.6B \
      --mlx-path input_model/Qwen3-0.6B-bf16 --dtype bfloat16
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx

import config

PEFT_PREFIX = "base_model.model."
PEFT_SUFFIXES = {".lora_A.weight": "lora_a", ".lora_B.weight": "lora_b"}


def read_peft_config(path: Path) -> dict:
    cfg_path = path / "adapter_config.json"
    if not cfg_path.is_file():
        raise SystemExit(f"No adapter_config.json in {path}")
    cfg = json.loads(cfg_path.read_text())
    if cfg.get("peft_type") != "LORA":
        raise SystemExit(f"Not a PEFT LoRA adapter: peft_type={cfg.get('peft_type')!r}")
    return cfg


def convert_weights(weights: dict) -> dict:
    """Return MLX-named LoRA tensors, validating every factor pair."""
    converted = {}
    seen = set()
    for name, value in weights.items():
        target = None
        for suffix, mlx_suffix in PEFT_SUFFIXES.items():
            if name.endswith(suffix):
                base = name[: -len(suffix)]
                if base.startswith(PEFT_PREFIX):
                    base = base[len(PEFT_PREFIX):]
                target = f"{base}.{mlx_suffix}"
                break
        if target is None:
            raise SystemExit(f"Unexpected PEFT tensor name: {name}")
        if target in converted:
            raise SystemExit(f"Duplicate target tensor: {target}")
        # PEFT stores A as (r, in) and B as (out, r); MLX stores the transpose.
        converted[target] = value.T.astype(mx.float16)
        seen.add(target.rsplit(".", 1)[0])

    missing = []
    for base in sorted(seen):
        for suffix in ("lora_a", "lora_b"):
            if f"{base}.{suffix}" not in converted:
                missing.append(f"{base}.{suffix}")
    if missing:
        raise SystemExit("Incomplete LoRA pairs:\n  " + "\n  ".join(missing))
    return converted


def default_model_path():
    """Prefer the bfloat16 MLX checkpoint that matches the Colab training base."""
    bf16 = config.INPUT_MODEL_DIR / "Qwen3-0.6B-bf16"
    return str(bf16) if (bf16 / "config.json").is_file() else None


def infer_num_layers(cfg: dict, weights: dict) -> int:
    layers = cfg.get("layers_to_transform")
    if layers:
        ordered = sorted(int(layer) for layer in layers)
        if ordered != list(range(ordered[0], ordered[-1] + 1)):
            raise SystemExit(f"layers_to_transform is not contiguous: {ordered}")
        return len(ordered)
    indices = sorted({
        int(name.split("layers.")[1].split(".")[0])
        for name in weights
        if ".layers." in name
    })
    if not indices:
        raise SystemExit("Cannot infer LoRA layer count from the adapter tensors")
    return len(indices)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--peft-adapter",
        type=Path,
        default=config.OUTPUT_DIR / "model_runs" / "qwen3_0_6b" / "colab_qlora" / "adapters",
        help="folder holding adapter_model.safetensors + PEFT adapter_config.json",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=config.OUTPUT_DIR / "model_runs" / "qwen3_0_6b" / "adapters",
        help="folder for adapters.safetensors + MLX adapter_config.json",
    )
    ap.add_argument(
        "--model",
        default=None,
        help="base model folder (default: input_model/Qwen3-0.6B-bf16 when present, else input_model/)",
    )
    ap.add_argument("--force", action="store_true", help="overwrite an existing MLX adapter")
    ap.add_argument(
        "--allow-quantized",
        action="store_true",
        help="accept a quantized base model (quality collapses; for experiments only)",
    )
    args = ap.parse_args()

    peft_path = args.peft_adapter.expanduser().resolve()
    output = args.output.expanduser().resolve()
    weights_file = peft_path / "adapter_model.safetensors"
    if not weights_file.is_file():
        raise SystemExit(f"Missing {weights_file}")

    output.mkdir(parents=True, exist_ok=True)
    mlx_weights = output / "adapters.safetensors"
    mlx_config = output / "adapter_config.json"
    if mlx_weights.exists() and not args.force:
        raise SystemExit(f"{mlx_weights} already exists; pass --force to replace it")

    cfg = read_peft_config(peft_path)
    weights = dict(mx.load(str(weights_file)))
    adapted = convert_weights(weights)
    num_layers = infer_num_layers(cfg, weights)
    rank = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    target_modules = sorted(cfg.get("target_modules") or [])

    base_model = config.find_model_path(args.model or default_model_path())
    model_cfg = json.loads((base_model / "config.json").read_text())
    total_layers = int(model_cfg.get("num_hidden_layers", 0))
    if total_layers and num_layers > total_layers:
        raise SystemExit(f"Adapter covers {num_layers} layers but the base has {total_layers}")
    # PEFT adapters are trained against the unquantized base. Applying them to a
    # 4-bit model changes the logits enough to destroy the instruction format,
    # so require a float base unless the caller insists.
    if "quantization" in model_cfg and not args.allow_quantized:
        raise SystemExit(
            f"{base_model} is quantized. The PEFT adapter was trained against a "
            "bfloat16 base; convert the base first, e.g.\n"
            "  python input_model/download_model.py --repo Qwen/Qwen3-0.6B\n"
            "  mlx_lm convert --hf-path input_model/Qwen3-0.6B "
            "--mlx-path input_model/Qwen3-0.6B-bf16 --dtype bfloat16\n"
            "then pass --model input_model/Qwen3-0.6B-bf16 (or use --allow-quantized)."
        )

    mx.save_safetensors(str(mlx_weights), adapted)
    if mlx_config.exists():
        kept = json.loads(mlx_config.read_text())
        if kept.get("peft_type"):
            shutil.copy2(mlx_config, output / "adapter_config.peft.json")
            print(f"Kept the PEFT config as {output / 'adapter_config.peft.json'}")
    mlx_config.write_text(json.dumps({
        "fine_tune_type": "lora",
        "num_layers": num_layers,
        "lora_parameters": {
            "rank": rank,
            "dropout": 0.0,
            "scale": alpha / rank,
        },
    }, indent=2) + "\n")

    print(f"PEFT adapter : {peft_path}")
    print(f"MLX adapter  : {output}")
    print(f"Base model   : {base_model}")
    print(f"Tensors      : {len(adapted)} ({len(adapted) // 2} LoRA pairs)")
    print(f"Layers       : last {num_layers} of {total_layers}")
    print(f"Rank / alpha : {rank} / {alpha:g}  -> scale {alpha / rank:g}")
    print(f"Targets      : {', '.join(target_modules)}")
    print(f"PEFT base    : {cfg.get('base_model_name_or_path')}")
    print(f"Size         : {mlx_weights.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
