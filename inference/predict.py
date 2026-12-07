"""Classify one customer with the trained model.

  python inference/predict.py                              # uses inference/sample_customer.json
  python inference/predict.py --json my_customer.json      # same fields as sample_customer.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import config
from dataset_prep.serialize import serialize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(Path(__file__).resolve().parent / "sample_customer.json"))
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    from mlx_lm import load, generate

    record = pd.Series(json.loads(Path(args.json).read_text()))
    text = serialize(record)
    model, tok = load(str(config.find_model_path(args.model)), adapter_path=str(config.ADAPTER_DIR))
    msgs = [{"role": "system", "content": config.SYSTEM_PROMPT}, {"role": "user", "content": text}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

    print("INPUT\n" + text + "\n")
    print("MODEL OUTPUT\n" + generate(model, tok, prompt=prompt, max_tokens=config.MAX_NEW_TOKENS).strip())


if __name__ == "__main__":
    main()
