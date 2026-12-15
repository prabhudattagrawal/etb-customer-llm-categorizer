"""Convert a PEFT LoRA adapter into the format mlx-lm loads.

The Colab QLoRA trainer saves PEFT files: ``adapter_model.safetensors`` with
``.lora_A.weight`` / ``.lora_B.weight`` keys and an ``adapter_config.json`` that
carries ``peft_type``, ``r`` and ``lora_alpha``. mlx-lm cannot read that layout;
it wants ``adapters.safetensors`` with ``.lora_a`` / ``.lora_b`` keys, the two
matrices transposed, and a config with ``fine_tune_type`` and ``lora_parameters``.

Both formats store the same low-rank update, so the conversion is exact: rename
the keys, transpose A and B, and fold ``lora_alpha / r`` into mlx's ``scale``.

  python scripts/convert_peft_adapter.py \
    --source trained_output/model_runs/qwen25_1_5b/adapters \
    --output trained_output/model_runs/qwen25_1_5b/adapters_mlx \
    --base-model mlx-community/Qwen2.5-1.5B-Instruct-4bit
"""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

PREFIX = "base_model.model."
PAIR = re.compile(
    r"^(?P<module>.*?)\.lora_(?P<side>[AB])(?:\.(?P<adapter>[^.]+))?\.weight$"
)


def read_peft(source: Path):
    """Return the PEFT config and a ``{module: (A, B)}`` map read without torch."""
    config_path = source / "adapter_config.json"
    weights_path = source / "adapter_model.safetensors"
    for path in (config_path, weights_path):
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; point --source at a PEFT adapter folder.")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("peft_type", "").upper() != "LORA":
        raise ValueError(f"Only LORA adapters are supported, got {config.get('peft_type')!r}")
    if config.get("use_dora"):
        raise ValueError("DoRA adapters cannot be expressed as a plain mlx-lm LoRA adapter.")

    halves = {}
    with safe_open(str(weights_path), framework="numpy") as handle:
        for key in handle.keys():
            match = PAIR.match(key[len(PREFIX):] if key.startswith(PREFIX) else key)
            if match is None:
                raise ValueError(f"Unexpected tensor in the PEFT adapter: {key}")
            module = match.group("module")
            side = match.group("side")
            halves.setdefault(module, {})[side] = np.array(handle.get_tensor(key), dtype=np.float32)

    modules = {}
    for module, sides in halves.items():
        missing = {"A", "B"} - set(sides)
        if missing:
            raise ValueError(f"{module} is missing lora_{''.join(sorted(missing))}")
        modules[module] = (sides["A"], sides["B"])
    if not modules:
        raise ValueError(f"No LoRA tensors found in {weights_path}")
    return config, modules


def layer_index(module: str) -> int:
    match = re.search(r"\.layers\.(\d+)\.", module)
    if match is None:
        raise ValueError(f"LoRA module {module!r} is not inside a transformer layer")
    return int(match.group(1))


def relative(module: str) -> str:
    """Strip the ``model.layers.N.`` prefix so the key is layer-relative."""
    return re.sub(r"^.*?layers\.\d+\.", "", module)


def convert(source: Path, output: Path, base_model: str = "", total_layers=None,
            dtype="float32") -> dict:
    """Write an mlx-lm adapter folder and return a summary of what happened."""
    config, modules = read_peft(source)
    rank = int(config["r"])
    alpha = float(config["lora_alpha"])
    scale = alpha / math.sqrt(rank) if config.get("use_rslora") else alpha / rank

    layers = sorted({layer_index(module) for module in modules})
    if sorted(config.get("layers_to_transform") or layers) != layers:
        raise ValueError(
            "layers_to_transform does not match the adapter's layers: "
            f"{config.get('layers_to_transform')} vs {layers}"
        )
    if total_layers is None:
        total_layers = layers[-1] + 1
    if layers != list(range(layers[0], total_layers)):
        raise ValueError(
            f"mlx-lm adapts a suffix of layers; this adapter covers {layers[0]}-{layers[-1]} "
            f"of {total_layers}. Pass --total-layers if the model has more blocks."
        )

    keys = sorted({relative(module) for module in modules})
    tensors = {}
    scale = float(scale)
    for module, (a, b) in modules.items():
        if a.shape[0] != rank or b.shape[1] != rank:
            raise ValueError(f"{module} has rank {a.shape[0]}/{b.shape[1]}, expected {rank}")
        key = f"model.layers.{layer_index(module)}.{relative(module)}"
        # PEFT: A (r, in), B (out, r). mlx-lm: lora_a (in, r), lora_b (r, out).
        tensors[f"{key}.lora_a"] = np.ascontiguousarray(a.T.astype(dtype))
        tensors[f"{key}.lora_b"] = np.ascontiguousarray(b.T.astype(dtype))

    output.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output / "adapters.safetensors"))
    (output / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora",
        "num_layers": total_layers - layers[0],
        "model": base_model,
        "lora_parameters": {"rank": rank, "scale": scale, "dropout": 0.0, "keys": keys},
        "source_adapter": str(source),
    }, indent=2) + "\n", encoding="utf-8")

    return {
        "source": str(source),
        "output": str(output),
        "rank": rank,
        "scale": scale,
        "layers": f"{layers[0]}-{layers[-1]}",
        "num_layers": total_layers - layers[0],
        "keys": keys,
        "tensors": len(tensors),
        "bytes": (output / "adapters.safetensors").stat().st_size,
    }


def verify(source: Path, output: Path) -> float:
    """Rebuild the update both ways and return the largest absolute difference."""
    config, modules = read_peft(source)
    rank = int(config["r"])
    alpha = float(config["lora_alpha"])
    scale = alpha / math.sqrt(rank) if config.get("use_rslora") else alpha / rank
    written = json.loads((output / "adapter_config.json").read_text(encoding="utf-8"))
    if abs(written["lora_parameters"]["scale"] - scale) > 1e-9:
        raise AssertionError("written scale does not match lora_alpha / r")
    scale = written["lora_parameters"]["scale"]

    with safe_open(str(output / "adapters.safetensors"), framework="numpy") as handle:
        stored = {key: np.array(handle.get_tensor(key)) for key in handle.keys()}

    worst = 0.0
    for name, (a, b) in modules.items():
        key = f"model.layers.{layer_index(name)}.{relative(name)}"
        lora_a = stored[f"{key}.lora_a"].astype(np.float32)
        lora_b = stored[f"{key}.lora_b"].astype(np.float32)
        peft = scale * (b @ a)
        mlx = (scale * lora_b.T) @ lora_a.T
        worst = max(worst, float(np.abs(peft - mlx).max()))
    return worst


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="PEFT adapter directory")
    parser.add_argument("--output", type=Path, required=True, help="directory to write the mlx-lm adapter")
    parser.add_argument("--base-model", default="", help="base model id recorded in the adapter config")
    parser.add_argument("--total-layers", type=int, default=None, help="blocks in the base model")
    parser.add_argument("--dtype", default="float32", choices=("float32", "float16"))
    args = parser.parse_args()

    summary = convert(args.source, args.output, args.base_model, args.total_layers, args.dtype)
    print(json.dumps(summary, indent=2))
    print(f"\nmax |PEFT update - mlx update| = {verify(args.source, args.output):.3e}")


if __name__ == "__main__":
    main()
