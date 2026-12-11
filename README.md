# ETB credit card customer categoriser (MLX / QLoRA fine-tuning)

Fine-tunes a small open-source LLM with MLX + LoRA to read a serialized credit card ETB
customer record and generate **Thoughts** (short rationale) followed by a **Category**.
Also includes an **XGBoost narration layer** for production: XGBoost drives decisions,
LLM (or deterministic templates) provides rationale only when needed.
The original MLX workflow runs locally on Apple Silicon. An alternate Transformers/PEFT
QLoRA backend supports CUDA runtimes such as Google Colab.

## Interactive notebook

`ETB_LLM_Categoriser.ipynb` is the **single control surface**: configure and run
every stage, then inspect each output, without touching a terminal or editing
Python files.

### Run it in VS Code

1. `pip install -r requirements.txt` (installs `ipykernel`, `jupyterlab`,
   `matplotlib` alongside the project dependencies).
2. Open `ETB_LLM_Categoriser.ipynb` in VS Code and pick the **etb-llm**
   interpreter as the kernel (top-right kernel picker).
3. Go to **Part A — Control panel** and edit the settings cell:
   `N_CUSTOMERS`, `SEED`, `REGENERATE_RAW`, the `RUN_*` stage switches, and the
   LoRA/evaluation parameters.
4. Run **Apply settings**, then **Run selected stages**. Disabled stages print a
   skip line, so read-only inspection is the default.
5. Continue down the notebook: sections 1–10 load and visualize whatever the
   stages produced.

The stages call the same scripts as the CLI, so outputs are identical. Every
setting is mirrored to `ETB_*` environment variables, which `config.py` reads;
command-line flags still work and still win. Fine-tuning and evaluation only
start when you run the corresponding F.1 or F.2 cell.

### Run model fine-tuning on Google Colab

1. Connect the notebook to a Colab **GPU** runtime (for example, T4).
2. Run the first code cell in Part A. If the project is not already in the
   runtime, it clones this public repository into
   `/content/etb-customer-llm-categorizer`.
3. Run the dependency-install cell, then restart the runtime. After restart,
   rerun the first code cell and the Part A environment cell before continuing.
   Colab supplies its own CUDA-enabled PyTorch; do not install the Mac
   `requirements.txt` there.
4. Run Part A data preparation, then run F.1 and/or F.2. The QLoRA backend
   downloads Qwen3 0.6B or Qwen2.5 1.5B directly from Hugging Face; no local
   `input_model/` checkpoint is needed.

Colab selects QLoRA automatically when CUDA is available. Its adapters and
reports are kept under each model's `colab_qlora/` output folder, separate from
the MLX results. Colab runtime storage is temporary, so copy needed outputs to
persistent storage before disconnecting. The notebook syncs `trained_output/`
to the configured Drive folder ID; the first sync prompts for Google
authorization and requires editor access to that folder. Prepared `data/` and
customer-level prediction files are excluded by default. Set
`SYNC_CUSTOMER_DATA_TO_DRIVE=True` only for synthetic, masked, or otherwise
approved data. Qwen snapshots are stored in `trained_output/colab_base_models/`
and synced to Drive; a later runtime restores them before training. This uses
Drive space for the full base models. Hugging Face's temporary download cache
itself remains in Colab.

## Folders

| Folder | Purpose |
|---|---|
| `input_model/` | Optional MLX base model folder (`config.json` + `*.safetensors`); not used by Colab QLoRA |
| `trained_output/` | **Everything produced**: model-specific adapters, reports, baseline, and logs |
| `data_generation/` | Step 1: synthetic customers |
| `labelling/` | Step 2: category rules (`rules.py` holds the taxonomy) |
| `dataset_prep/` | Step 3: serialize rows to text, split, write training files |
| `baseline/` | Step 4: XGBoost baseline |
| `training/` | Step 5: LoRA training |
| `evaluation/` | Steps 6-7: score the model, print thoughts + final text |
| `inference/` | Classify a single customer |
| `data/` | Intermediate files (raw, labelled, processed, mlx) |
| `config.py` / `utils.py` | Settings and shared helpers |

## Quick start

```bash
# Python 3.12 recommended (3.11-3.14 supported; mlx-lm needs >=3.11)
conda create -n etb-llm python=3.12 -y
conda activate etb-llm
pip install -r requirements.txt

# get a model into input_model/ (or paste your own folder there)
python input_model/download_model.py                 # Qwen2.5-1.5B-Instruct-4bit (~0.9GB)

python run_all.py                                    # all steps (15k customers, ~1 epoch training)
# or one step at a time:
python data_generation/generate_data.py              # 15k customers -> data/raw/customers.parquet
python labelling/label_data.py
python dataset_prep/build_dataset.py
python baseline/xgb_baseline.py
python training/train_lora.py                        # 5250 iters, batch 4, ~2.5 hr on M2 16GB
python evaluation/evaluate.py
python evaluation/show_examples.py --n 5
python inference/predict.py
```

`python run_all.py --skip-training --skip-eval` runs only the data and baseline steps
(works on any machine, no MLX needed).

**Current defaults (config.py):** 15,000 synthetic customers; LoRA training 5,250 iterations
(≈2 epochs on 10.5k train examples), batch size 4, max sequence length 512.

## Using your own data

Put a Parquet or CSV file at `data/raw/customers.parquet` or `data/raw/customers.csv`
(the generator will not overwrite existing data). Parquet is preferred; CSV is
still read as a fallback. Columns:

`customer_id, tenure_months, cc_limit, util_pct, spend_6m, spend_trend_pct, n_txn_6m,
top_merchants ("A|B|C"), pay_behaviour (full/partial/minimum), repay_ratio_pct, autopay,
has_savings, savings_avg_bal, salary_credit, digital_share_pct, intl_share_pct,
cash_adv_6m, emi_active, dpd_12m`

Then edit `labelling/rules.py` and `CATEGORIES` in `config.py` to your taxonomy, or replace
the rules with labels from clustering / expert review. Use masked data only, on approved machines.

## Production architecture: XGBoost narration layer

For production use, the recommended path is **XGBoost as the decision-maker** with
narrative rationale generated only when needed:

```python
from inference.narration_layer import NarrationLayer
from inference.hybrid_predictor import HybridPredictor

# XGBoost only (fast, deterministic, no LLM required)
narrator = NarrationLayer()
result = narrator.narrate(customer_dict)
print(result["category"], result["confidence"], result["rationale"])

# Hybrid: XGBoost primary + LLM for uncertain cases
predictor = HybridPredictor(llm_threshold=0.7)
result = predictor.predict(customer_dict, use_llm_if_uncertain=True)
```

| Component | Role | When to use |
|-----------|------|-------------|
| `NarrationLayer` | XGBoost + template rationale | Production, high-volume, compliance-friendly |
| `HybridPredictor` | XGBoost + LLM fallback | Ambiguous cases, human-in-the-loop review |
| `train_lora.py` + `evaluate.py` | Pure LLM approach | Research, rationale quality comparison |

**Why this architecture:**
- XGBoost is near-perfect on this tabular data (99.9% synthetic accuracy)
- Templates give factually correct rationales grounded in feature values
- LLM is used selectively where XGBoost confidence is low (<70%)
- No LLM dependency for routine predictions

## Other MLX models

Any MLX-format model works. Paste its folder into `input_model/` or run
`python input_model/download_model.py --repo mlx-community/Qwen2.5-3B-Instruct-4bit`.
If several model folders are present, the first alphabetically is used; pass `--model PATH` to choose.

## Troubleshooting

- Out of memory: `python training/train_lora.py --batch-size 2 --max-seq-length 384 --grad-checkpoint`
- `--mask-prompt` not recognised: `pip install -U mlx-lm`, or add `--no-mask-prompt`.
- No MLX on this machine: it needs Apple Silicon (arm64 macOS).

## Caveats

- Synthetic labels are produced by rules over the same features, so scores (XGBoost especially) are
  inflated. The synthetic run only proves the pipeline works.
- The generated Thoughts are learned explanations, not a faithful trace of the decision.
  `grounded` in the evaluation only checks that cited numbers appear in the input.
