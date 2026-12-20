"""Step 2: apply rules to raw Parquet -> data/labelled/labelled.parquet.

Columns written: ``risk_flag`` (bool), ``segment``, ``category`` (Early-Warning when
flagged, otherwise the segment) and ``facts`` (``||``-joined Thoughts facts).

Near-cutoff label noise (``ETB_LABEL_NOISE``, default 1.0 = jitter scale): the rules
are applied to a slightly jittered copy of each customer's rule inputs (utilisation,
digital share, spend trend, spend). Only customers close to a threshold can change
label, which is how measurement noise behaves, and the facts still quote the real
values the model sees. ``rule_risk_flag``/``rule_segment``/``rule_category`` keep the
noise-free answers, and ``label_noise`` marks rows whose category changed.
Set ``ETB_LABEL_NOISE=0`` for pure rule labels.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config
from labelling.rules import combine, facts_for, risk_flag, segment

# 1-sd jitter at scale 1.0. Counts (transactions, missed payments) are not jittered.
JITTER = {"util_pct": 2.0, "digital_share_pct": 2.0, "spend_trend_pct": 3.0}
SPEND_JITTER = 0.03


def jittered(df, scale, seed):
    """Copy of ``df`` with rule inputs perturbed by small Gaussian noise."""
    out = df.copy()
    if scale <= 0:
        return out
    rng = np.random.default_rng(seed)
    for column, sd in JITTER.items():
        out[column] = df[column] + rng.normal(0, sd * scale, len(df))
    out["spend_6m"] = df["spend_6m"] * (1 + rng.normal(0, SPEND_JITTER * scale, len(df)))
    return out


def apply_labels(df, noise_scale, seed):
    """Add rule and (noisy) label columns to ``df`` in place and return it."""
    clean_flag = df.apply(risk_flag, axis=1)
    clean_seg = df.apply(segment, axis=1)
    noisy = jittered(df, noise_scale, seed)
    flag = noisy.apply(risk_flag, axis=1)
    seg = noisy.apply(segment, axis=1)

    df["rule_risk_flag"] = clean_flag.astype(bool)
    df["rule_segment"] = clean_seg
    df["rule_category"] = [combine(f, s) for f, s in zip(clean_flag, clean_seg)]
    df["risk_flag"] = flag.astype(bool)
    df["segment"] = seg
    df["category"] = [combine(f, s) for f, s in zip(flag, seg)]
    df["facts"] = ["||".join(facts_for(f, s, row)) for f, s, (_, row)
                   in zip(flag, seg, df.iterrows())]
    df["label_noise"] = df["category"] != df["rule_category"]
    return df


def main():
    config.ensure_dirs()
    raw_path = getattr(config, "RAW_PARQUET", config.RAW_CSV.with_suffix(".parquet"))
    labelled_path = getattr(config, "LABELLED_PARQUET", config.LABELLED_CSV.with_suffix(".parquet"))
    if raw_path.exists():
        df = pd.read_parquet(raw_path, engine="pyarrow")
    elif config.RAW_CSV.exists():
        # Backward compatibility for existing CSV raw data.
        df = pd.read_csv(config.RAW_CSV)
    else:
        raise SystemExit(
            f"{raw_path} or {config.RAW_CSV} not found. "
            "Run data_generation/generate_data.py first."
        )
    apply_labels(df, config.LABEL_NOISE, config.SEED + 1)
    df.to_parquet(labelled_path, index=False, engine="pyarrow", compression="snappy")
    # CSV mirror is retained for older scripts and easy inspection.
    df.to_csv(config.LABELLED_CSV, index=False)
    print(f"Wrote {len(df)} labelled rows -> {labelled_path} (plus CSV mirror)")
    print(f"Near-cutoff noise scale {config.LABEL_NOISE}: "
          f"{int(df['label_noise'].sum())} categories differ from the noise-free rules\n")
    print(df["category"].value_counts().to_string())
    print(f"\nrisk flag: {int(df['risk_flag'].sum())} yes")
    print(df["segment"].value_counts().to_string())


if __name__ == "__main__":
    main()
