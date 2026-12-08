# ETB LLM Categoriser — Parquet Migration Change Log (Agent Handoff)

**Purpose:** Explain the code and data-flow modifications made while moving the synthetic customer data pipeline toward Parquet, including the motivation, compatibility decisions, unchanged components, and current limitations. This document is intended to be consumed by another coding agent/LLM before it edits or runs the repository.

**Scope:** Describes the reviewed synthetic generator (`generate_data_reviewed.py`), the `parquet_pipeline_update_complete.zip` bundle, and the related dependency update. The bundle contains the downstream pipeline snapshots listed below. It does not mean the entire repository was executed or verified end-to-end.

## 1. High-level migration goal

Move tabular intermediate data from CSV to Parquet for the raw, labelled, and processed dataset stages, while avoiding a disruptive change to existing consumers:

- Raw synthetic customers: Parquet (`customers.parquet`).
- Rule-labelled customers: Parquet (`labelled.parquet`).
- Train/validation/test tabular splits: Parquet (`train.parquet`, `valid.parquet`, `test.parquet`).
- Existing CSV mirrors are retained for inspection and backward compatibility.
- MLX fine-tuning examples remain JSON Lines (`train.jsonl`, `valid.jsonl`, `test.jsonl`), since these are chat-formatted training records rather than tabular storage.
- Existing taxonomy, feature columns, row serialization, target format, stratified split ratio, and model/training settings are intended to remain unchanged.

**Why:** Parquet is a columnar format with typed data and typically more efficient storage and reads for tabular workflows. Keeping CSV mirrors/fallbacks reduces migration risk for scripts or manual workflows that still expect CSV.

## 2. Per-file changes

### `generate_data_reviewed.py` — reviewed synthetic data generator

**Update described/implemented:** Writes generated raw customer records to `data/raw/customers.parquet` using Pandas Parquet I/O, PyArrow engine, and Snappy compression instead of treating CSV as the primary raw output.

Additional generator-quality updates in the reviewed version:
- Uses a set of latent customer profiles with probability weights and overlapping, probabilistic feature distributions rather than perfectly isolated class-like patterns.
- Generates related fields with soft dependencies (e.g. transaction activity and spend, spend and utilisation signal, repayment behaviour and autopay propensity, salary linkage and savings, delinquency and spend trend) to improve internal plausibility without making each field a deterministic label proxy.
- Uses bounded/truncated sampling and explicit clipping/range checks to keep generated values inside configured business bounds.
- Validates the expected column order/schema, customer ID uniqueness, numeric ranges, basic savings/salary invariants, repayment invariants, and allowed payment behavior before writing.
- Accepts `--n` and `--seed` to make row count and generation reproducible/configurable; `--force` controls overwriting an existing Parquet output.
- Writes to a temporary sibling file then replaces the final target, reducing the risk of leaving a partial Parquet file if generation is interrupted.
- Prints the generated profile mix and warns that synthetic data only tests pipeline mechanics and is not evidence of real-world model performance.

**Why:** Improve synthetic data quality and reproducibility, catch malformed data early, avoid accidental overwrites, and use Parquet as the canonical raw dataset. The schema remains the established customer-feature schema to avoid breaking rules, serialization, baseline, and training code.

**Agent note:** The reviewed generator is present at `/mnt/data/generate_data_reviewed.py` in the working artifact area but is not included as a member of `parquet_pipeline_update_complete.zip`. Merge it into the repository's `data_generation/generate_data.py` only after checking its expected imports and project layout.

### `config.py`

**Changes in the bundle:**
- Adds canonical path constants `RAW_PARQUET = data/raw/customers.parquet` and `LABELLED_PARQUET = data/labelled/labelled.parquet` alongside existing `RAW_CSV` and `LABELLED_CSV` constants.
- Extends `ensure_dirs()` to create the parents of the Parquet paths as well as the existing raw/labelled, processed, MLX, and output directories.
- Leaves taxonomy, prompt, seed, customer count, LoRA parameters, and evaluation parameters unchanged.

**Why:** Centralize Parquet locations instead of hardcoding paths in each script, and ensure the directories exist before Parquet writes.

### `label_data.py`

**Changes in the bundle:**
- Reads raw data from `config.RAW_PARQUET` (or derives a `.parquet` path from `RAW_CSV` as a compatibility fallback for config variants).
- Uses `pd.read_parquet(..., engine="pyarrow")`.
- Applies the existing `labelling.rules.label_row` logic to each row without changing category assignment or facts generation.
- Writes the labelled dataset to `LABELLED_PARQUET` using Parquet + Snappy compression.
- Also exports `LABELLED_CSV` as a mirror for older tools and human inspection.
- Error text now points to the expected Parquet raw input and generation step.

**Why:** Make Parquet the primary raw-to-labelled path while retaining a familiar CSV artifact and preserving the labeling semantics.

### `build_dataset.py`

**Changes in the bundle:**
- Prefers `LABELLED_PARQUET` when it exists and reads it via PyArrow.
- Falls back to `LABELLED_CSV` if no labelled Parquet file is available.
- Preserves existing row serialization, `target_text` construction, stratified 70/15/15 train/validation/test split, and `config.SEED` behavior.
- Writes each split as Parquet (`data/processed/{train,valid,test}.parquet`) with Snappy compression.
- Continues to write CSV split mirrors (`data/processed/{train,valid,test}.csv`).
- Continues to write MLX chat-format JSONL files (`data/mlx/{train,valid,test}.jsonl`) with the same system/user/assistant message structure.

**Why:** Carry Parquet forward into processed tabular datasets, preserve old baseline scripts and spreadsheet-friendly exports, and keep MLX's expected JSONL input format unchanged.

### `evaluate.py`

**Changes in the bundle:**
- Looks for `data/processed/test.parquet` first, then falls back to `test.csv`.
- Loads test data from Parquet when available; otherwise uses CSV.
- Leaves model loading, adapter checks, sample size/seed, generation prompt, parsing, groundedness checks, metric definitions, confusion matrix, and report output formats unchanged.
- Evaluation artifacts remain CSV/JSON/TXT under `trained_output/reports/`.

**Why:** Ensure evaluation uses the migrated processed Parquet dataset by default without breaking older CSV-only datasets. Keep report formats familiar and separate from source dataset storage.

### `xgb_baseline.py`

**Included bundle state:** This file is included but still reads `data/processed/train.csv` and `test.csv` using `pd.read_csv`; it was not converted to Parquet-first input in the actual bundle snapshot.

**Why compatibility still works:** `build_dataset.py` continues producing the CSV mirrors, so the baseline should still work with the migrated dataset outputs.

**Potential next improvement:** Make XGBoost prefer `train.parquet`/`test.parquet` with CSV fallback, matching `evaluate.py`. This would be a further change and should not be described as already implemented.

### `run_all.py`

**Included bundle state:** Included unchanged from the supplied workflow. It still executes the original ordered stages:
1. data generation
2. labeling
3. dataset build
4. XGBoost baseline
5. LoRA training
6. evaluation
7. show examples

The existing `--skip-training` and `--skip-eval` switches remain.

**Why:** No orchestration changes were needed for the file-format migration because each stage retains its original script entry point and the CSV mirrors preserve compatibility.

**Agent note:** Verify the script paths against the actual repository layout before execution; the paths in `run_all.py` assume the project folder structure listed in the script.

### `features.py`

**Change:** None. Included unchanged.

**Role:** Builds the numeric feature matrix for XGBoost, including mapping payment behavior to `pay_code`.

**Why unchanged:** Parquet-vs-CSV is a dataframe loading concern. Once the dataframe is loaded, the feature transformation operates the same way.

### `serialize.py`

**Change:** None. Included unchanged.

**Role:** Converts a customer row into the text prompt and converts rule facts/category into the expected training target.

**Why unchanged:** The migration changes storage encoding, not feature semantics or the model's input/output contract.

### `rules.py`

**Change:** None. Included unchanged.

**Role:** Applies ordered rule-based labels and returns short factual explanations for each assigned category.

**Why unchanged:** Taxonomy and label logic are intentionally preserved; changing them would confound a storage migration with a label-definition change.

### `predict.py`

**Change:** None. Included unchanged.

**Role:** Loads one customer record from JSON, serializes it, and runs model inference.

**Why unchanged:** Single-record inference accepts JSON input and does not read the raw/labelled/processed tabular dataset files.

### `requirements.txt`

**Update:** Adds `pyarrow` as a dependency.

**Why:** Pandas Parquet read/write operations use PyArrow as the selected engine. Install the dependency before running Parquet steps.

## 3. Data-flow after the migration

```text
synthetic generator
  └─ data/raw/customers.parquet
       ↓ rule labelling
  ├─ data/labelled/labelled.parquet  [primary]
  └─ data/labelled/labelled.csv      [compatibility mirror]
       ↓ dataset preparation (Parquet preferred; CSV fallback)
  ├─ data/processed/train.parquet
  ├─ data/processed/valid.parquet
  ├─ data/processed/test.parquet
  ├─ data/processed/{train,valid,test}.csv  [compatibility mirrors]
  └─ data/mlx/{train,valid,test}.jsonl      [LoRA training inputs]
       ↓
  XGBoost baseline (currently CSV reads; CSV mirrors remain available)
  LLM evaluation (Parquet preferred, CSV fallback)
```

## 4. Compatibility and invariants intentionally preserved

- Category names and taxonomy order.
- Rule precedence and rule-generated `facts` content.
- Expected raw customer feature schema and column order.
- Text serialization and `Thoughts:` / `Category:` training target shape.
- Stratified split ratios: 70% train, 15% validation, 15% test.
- Random seed from `config.SEED`.
- XGBoost feature engineering and report/model output paths.
- MLX training remains JSONL.
- CSV mirrors remain available, so existing CSV-reading baseline scripts can continue to function.

## 5. Validation status and limitations

- The prior bundle note states Python syntax compilation was performed on the bundled scripts.
- No data generation, XGBoost fitting, LoRA training, or model evaluation was run.
- This is a code/storage migration, not a model-quality validation.
- Check that `generate_data_reviewed.py` is installed at the path expected by `run_all.py` and writes `config.RAW_PARQUET` (the reviewed generator derives the `.parquet` target from `RAW_CSV`).
- Check repository imports and script paths after merging. In particular, `run_all.py` references `data_generation/generate_data.py`, `labelling/label_data.py`, `dataset_prep/build_dataset.py`, `baseline/xgb_baseline.py`, `training/train_lora.py`, and evaluation scripts; ensure those files exist at those paths.
- The complete migration bundle does not contain `train_lora.py`, `show_examples.py`, or all repository modules. Do not assume it is a standalone runnable repository.
- Synthetic labels/distributions are generated from rules/profiles; metrics on this synthetic dataset do not establish production performance.
- Real customer data must remain on approved local infrastructure and must not be uploaded to chat or external services.

## 6. Recommended follow-up for the next agent

1. Inspect the actual repository tree and merge the bundle files into their matching package directories.
2. Ensure `pyarrow` is installed in the project environment.
3. Optionally update `xgb_baseline.py` to Parquet-first with CSV fallback; this is not yet done in the bundle.
4. Add a lightweight temporary-directory smoke test that writes and reads a small synthetic Parquet dataframe without overwriting project datasets.
5. Verify the generator, labeling, and dataset-prep stages using disposable synthetic data only.
6. Do not launch LoRA training or full model evaluation unless the project owner explicitly authorizes it.
