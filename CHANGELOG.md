# Changelog

Changes are grouped by version and date. Times are local (IST, UTC+05:30).

Versioning rule. Every completed step adds one patch version
(`v1.0.0` -> `v1.0.1` -> `v1.0.2`, ...). Three minor steps in the same line move
the next step to a new minor line (`v1.0.x` -> `v1.1.0`). One major step moves
straight to a new minor line (`v1.0.x` -> `v1.1.0`). The major number stays at
`1` until a project-level milestone is declared.

Do not rewrite existing entries; add a new one above. Use the `Added`,
`Changed`, `Fixed`, and `Verified` headings where they apply. Attribution belongs
only in the version heading. Use `Prabhudatt` for user-requested or user-made
changes, `Copilot Fusion` for Copilot Fusion changes, and `OpenAI ChatGPT` for
other assistant-made changes. Update this file alongside `project_plan_agent.md`;
leave `project_plan.md` unchanged unless explicitly requested.

## v1.3.8 — 2026-12-12 — Prabhudatt

Committed the pending notebook work and reconciled the documented dataset size
with the actual 15,000-row dataset.

### Changed

- `config.py`: default `N_CUSTOMERS` is now `15000` (env override still wins).
- `README.md`: quick start and current defaults describe 15,000 customers and
  ≈2 epochs on 10,500 train examples; epoch note corrected (5,250 iters × 4 =
  21k examples).
- `project_plan.md`: status, pipeline heading, status table, and key parameters
  now say 15k (10.5k/2.25k/2.25k split, XGBoost 0.998 accuracy); `last_updated`
  advanced to 2026-12-12.

### Verified

- Actual artifacts: raw/labelled 15,000 rows; splits 10,500/2,250/2,250;
  baseline accuracy 0.9978, macro-F1 0.9971.
- Pending v1.3.1–v1.3.7 notebook/CHANGELOG changes committed together and tagged
  `v1.3.7`.

## v1.3.7 — 2026-12-12 — Prabhudatt

Reduced vertical spacing between the workflow diagram's main and lower rows.

### Changed

- `ETB_LLM_Categoriser.ipynb`: moved the research and production lanes upward,
  repositioned their labels, and raised connector bends to keep the layout aligned.

### Verified

- Rendered and visually checked the updated workflow diagram.

## v1.3.6 — 2026-12-12 — Prabhudatt

Refined the workflow diagram for cleaner alignment and clearer paths.

### Changed

- `ETB_LLM_Categoriser.ipynb`: aligned equal-sized process cards, separated
  optional research and production lanes, and routed connectors without
  overlaps.

### Verified

- Rendered and visually checked the diagram in the `etb-llm` kernel.

## v1.3.5 — 2026-12-11 — Prabhudatt

Ran pipeline stages 1–4 using the notebook's 15,000-row, seed-42 settings.

### Generated

- 15,000 raw synthetic customers and 15,000 rule-labelled rows.
- Stratified train/validation/test datasets with 10,500 / 2,250 / 2,250 rows.
- XGBoost baseline model, metrics, and 2,250 test predictions.

### Verified

- XGBoost accuracy 0.9978 and macro-F1 0.9971 on the synthetic test split.
- Executed and saved notebook cells through section 4 with the local `etb-llm`
  kernel after the VS Code notebook execution tool was unavailable.

## v1.3.4 — 2026-12-11 — Prabhudatt

Set `project_plan_agent.md` as the working plan and restored the public plan to
its original state.

### Changed

- `project_plan_agent.md`: records the notebook EDA updates and directs future
  project-plan updates to this internal file.
- `CHANGELOG.md`: points future plan updates to `project_plan_agent.md`.

### Reverted

- `project_plan.md`: restored the prior public-summary content.

## v1.3.3 — 2026-12-11 — Prabhudatt

Separated the raw-data EDA into focused cells and aligned their chart styling
with the reference notebook.

### Changed

- `ETB_LLM_Categoriser.ipynb`: split numeric distributions, categorical/binary
  distributions, and numeric-feature correlations into three cells. Applied a
  consistent muted palette, subtle gridlines, clean axes, readable labels, and
  percentile-clipped numeric histograms for display.

### Verified

- Notebook JSON parses successfully; the three EDA cells compile and render
  against sample data.

## v1.3.2 — 2026-12-11 — Prabhudatt

Added visual explanations for the notebook workflow and model diagnostics.

### Added

- `ETB_LLM_Categoriser.ipynb`: pipeline flowchart, numeric-feature correlation
  heatmap, categorical-feature distributions, train/validation/test
  category-balance chart, row-normalized confusion-matrix charts for XGBoost and
  LLM predictions, and a metric comparison chart with a test-subset caveat.

### Verified

- Notebook JSON parses successfully; visualization cells are read-only and do
  not run pipeline stages.

## v1.3.1 — 2026-12-11 — Prabhudatt

Updated the notebook control-panel configuration and refreshed saved notebook
outputs.

### Changed

- `ETB_LLM_Categoriser.ipynb`: changed the control-panel default
  `N_CUSTOMERS` from `30000` to `15000`.
- Saved the read-only environment, settings, stage-selection, and existing-data
  inspection outputs in the notebook.

### Verified

- Read-only stage run selected no pipeline stages.
- Settings inspection reported the existing raw dataset has `30,000` rows while
  `N_CUSTOMERS` is set to `15,000`, with `REGENERATE_RAW=False`.

## v1.3.0 — 2026-12-11 — Copilot Fusion

Made the notebook the single control surface for all data and stages.

### Added

- `ETB_LLM_Categoriser.ipynb`: **Section 0 control panel** with editable
  `N_CUSTOMERS`, `SEED`, `REGENERATE_RAW`, optional `MODEL_DIR_OVERRIDE`, all
  `RUN_*` stage switches, LoRA hyperparameters, `OOM_FALLBACK`, `N_EVAL`, and
  inference toggles.
- Notebook cells **Apply settings** and **Run selected stages** execute steps
  1–6 in order via the existing scripts, with skip lines for disabled stages.
- `config.py`: every tunable now accepts an `ETB_*` environment override
  (`ETB_N_CUSTOMERS`, `ETB_SEED`, `ETB_ITERS`, `ETB_BATCH`, `ETB_LORA_LAYERS`,
  `ETB_LEARNING_RATE`, `ETB_MAX_SEQ`, `ETB_N_EVAL`, `ETB_MAX_NEW_TOKENS`).
  Defaults and CLI flags are unchanged.
- `requirements.txt`: added `jupyterlab`, `ipykernel`, `matplotlib` for the
  notebook-first workflow.
- Environment cell reports missing notebook dependencies and the Apple Silicon
  check; README documents the VS Code kernel workflow.

### Changed

- Inference sections now read the control panel flags (`globals().get(...)`)
  instead of redefining them, so `RUN_NARRATION_LAYER`,
  `RUN_HYBRID_PREDICTOR`, and `RUN_SAMPLE_LLM` have exactly one source of truth.
- `HybridPredictor` demo uses `LLM_CONFIDENCE_THRESHOLD` from the control panel.

### Verified

- Headless execution of the full notebook (`nbconvert`, etb-llm kernel):
  zero errors in read-only mode on the 30k dataset.
- End-to-end execution on a disposable 200-row copy with steps 1–4 enabled:
  generated 200 rows, labelled 200, split 140/30/30, trained XGBoost, and
  narrated a sample successfully.
- `ETB_N_CUSTOMERS=123 ETB_SEED=7 ETB_ITERS=99` overrides resolve in `config`.

## v1.2.3 — 2026-12-11

Renumbered notebook sections after adding production inference.

### Changed

- Sections now run 7 (examples), 8 (production inference), 9 (pure LLM),
  10 (results snapshot), removing the duplicate `## 7` heading.

## v1.2.2 — 2026-12-09

Fixed probability ordering in the narration layer and surfaced it in the
notebook.

### Fixed

- `NarrationLayer` now maps class probabilities using
  `LabelEncoder.classes_` (alphabetical, matching XGBoost training) instead of
  `config.CATEGORIES`, so `confidence` and the reported probabilities agree.

### Added

- Notebook sections for `NarrationLayer` (runs by default) and
  `HybridPredictor` (opt-in), plus a pure-LLM research section.

## v1.2.1 — 2026-12-08

Documented the research vs production architecture in `project_plan.md`
(LLM decides in research; XGBoost decides with narration/hybrid escalation in
production).

## v1.2.0 — 2026-12-08

Added the XGBoost narration layer (production architecture: XGBoost decides,
templates/LLM explain).

### Added

- `inference/narration_layer.py`: `NarrationLayer` loads the XGBoost baseline,
  predicts category + class probabilities, ranks top contributing features, and
  builds a deterministic rationale from the labelling rules per category.
  Provides `format_thoughts()` so output matches the LLM's
  `Thoughts: ... Category: ...` contract.
- `inference/hybrid_predictor.py`: `HybridPredictor` runs XGBoost first and
  calls the LLM only when confidence < `llm_threshold` (default 0.70). On
  agreement it keeps the LLM rationale; on disagreement it flags the record for
  review and preserves both outputs. Falls back to XGBoost-only if the LLM or
  adapter is unavailable.
- `README.md`: new "Production architecture: XGBoost narration layer" section
  with component table and rationale.

### Changed

- Rationale/top-feature payloads are plain Python floats, so results serialize
  to JSON directly.

### Verified

- `python inference/narration_layer.py`: sample customer → Affluent Transactor
  at 100% confidence with rule-grounded rationale.
- `python inference/hybrid_predictor.py`: high-confidence row stays XGBoost-only
  (LLM not loaded).
- Adversarial sample (2 DPD, 88% utilisation, -30% trend) → Early-Warning at
  99.9% confidence with all three signals cited in the rationale.
- `HybridPredictor.predict` output round-trips through `json.dumps`.

## v1.1.2 — 2026-12-08

Housekeeping: split the plan and kept internal docs out of the public repo.

### Changed

- `project_plan.md`: rewritten as a brief public summary; the detailed working
  plan now lives in local-only `project_plan_agent.md`.
- `.gitignore`: excludes `PARQUET_MIGRATION.md`,
  `PARQUET_PIPELINE_CHANGELOG_FOR_AGENT.md`, and `project_plan_agent.md`.

### Removed

- `PARQUET_MIGRATION.md` untracked from git (file kept locally).

## v1.1.1 — 2026-12-08

Configured 30,000 synthetic customers and ran pipeline steps 1–4.

### Changed

- `config.py`: `N_CUSTOMERS = 30000` (was 6000); `ITERS = 5250` (was 800) for
  ~1 epoch training on 21k train examples.
- `data_generation/generate_data.py`: added import-time validation that every
  profile merchant category exists in `MERCHANTS`.

### Generated

- `data/raw/customers.parquet`: 30,000 rows (seed 42).
- `data/labelled/labelled.parquet` + CSV mirror: 30,000 labelled rows.
- `data/processed/{train,valid,test}.parquet` + CSV mirrors.
- `data/mlx/{train,valid,test}.jsonl`: 21,000 / 4,500 / 4,500.
- `trained_output/baseline/{xgb_model.json,metrics.json,test_predictions.csv}`.

### Verified

- Pipeline steps 1–4 completed successfully.
- XGBoost baseline: accuracy 0.999, macro-F1 0.999 on synthetic test set.
- Label mix: Steady Mainstream 51.5%, Salary-Primary Digital 21.2%,
  Affluent Transactor 8.6%, Revolver 7.5%, Dormant 6.6%, Early-Warning 4.6%.
- All six classes populated with >200 test examples each.
- Memory profile: Parquet ~2 MB, train.jsonl ~17 MB.

## v1.1.0 — 2026-12-08

Adopted the reviewed generator as canonical and cleared the generated
datasets.

### Changed

- Reviewed generator retained at `data_generation/generate_data.py`. Key
  differences from the previous generator:
  - Six overlapping latent profiles replace six disjoint archetypes, so no
    profile maps directly to a target label.
  - Related fields are generated with soft dependencies: spend from
    transactions and ticket size, utilisation from profile plus spend signal,
    autopay from repayment habit and salary link, spend trend adjusted by
    delinquency.
  - Sampling is bounded and clipped to business ranges, with schema, range,
    savings/salary, and repayment validation before any write.
  - Parquet is the only raw output, written atomically via a temporary file.
  - CLI adds `--seed`; `--n` and `--force` are retained.
  - Existing raw CSV or Parquet data is preserved unless `--force` is passed.
  - Fixes old data bugs: `intl_share_pct` could exceed 100 and `spend_6m` could
    be zero with non-zero transactions.
- Expected effect under seed 42 at 6,000 rows: Steady Mainstream rises from
  25.2% to 51.1%; Revolver falls from 20.0% to 7.5%; Dormant from 15.5% to
  7.0%; Early-Warning from 8.1% to 4.5%. All six classes remain populated.

### Removed

- Cleared generated datasets: `data/raw/customers.csv`,
  `data/labelled/labelled.csv`, `data/processed/{train,valid,test}.csv`, and
  `data/mlx/{train,valid,test}.jsonl`. Directory placeholders were kept.
- Existing XGBoost baseline artefacts in `trained_output/baseline/` were left in
  place but no longer correspond to any dataset on disk.

### Verified

- Deletion confirmed: only `.gitkeep` files remain under `data/`.
- No generator run, no data regeneration, no training or evaluation.

## v1.0.3 — 2026-12-08

Merged the reviewed generator and notebook bundle from
`Downloads/etb_llm_project_with_notebook`.

### Added

- `ETB_LLM_Categoriser.ipynb`: 30-cell walkthrough for data inspection,
  labelling, split and JSONL checks, baseline metrics, LoRA configuration,
  evaluation review, and opt-in single-customer inference. All stage switches
  default to off; the notebook has no stored outputs.
- `PARQUET_PIPELINE_CHANGELOG_FOR_AGENT.md`: agent handoff notes for the
  Parquet migration (kept alongside `PARQUET_MIGRATION.md`).
- README section describing the notebook and its opt-in controls.

### Changed

- `data_generation/generate_data.py`: replaced with the reviewed generator.
  It uses overlapping latent profiles instead of class-like patterns, adds
  soft feature dependencies, bounds sampling, validates schema and business
  invariants before writing, supports `--n` and `--seed`, and writes Parquet
  atomically through a temporary file.
- Generator now preserves existing raw data when either `customers.parquet` or
  `customers.csv` is present, so regenerating synthetic Parquet cannot shadow a
  real CSV dataset. `--force` is still required to overwrite.
- Generator writes Parquet only; the CSV raw mirror is no longer produced.
  Labelled and processed stages still write their CSV compatibility mirrors.

### Kept from v1.0.2

- CSV fallback in `labelling/label_data.py` and the corrected newline in its
  completion message.
- Cleaned `dataset_prep/build_dataset.py` docstring; the bundle copy repeated an
  output line and would have reintroduced the duplication.

### Reviewed by

- OpenAI reviewed the generator and notebook bundle.

### Verified

- Python compile check passed for the changed scripts.
- Generated 240 in-memory customers (40 per profile) and ran the generator's own
  `validate_dataset`: schema, ranges, savings/salary, and repayment invariants
  passed. No project data files were written or replaced.
- Notebook inspected: 30 cells, no execution counts or stored outputs.
- Training (step 5) and evaluation (steps 6-7) were not run.

## v1.0.2 — 2026-12-07

Parquet migration reviewed against the update bundle in
`Downloads/parquet_pipeline_update`.

### Changed

- `dataset_prep/build_dataset.py`: reads labelled Parquet with CSV fallback,
  writes `data/processed/{train,valid,test}.parquet` and keeps CSV exports for
  the XGBoost baseline.
- `evaluation/evaluate.py`: reads `data/processed/test.parquet` first, with CSV
  fallback.
- `labelling/label_data.py`: reads raw Parquet, writes labelled Parquet plus a
  CSV mirror. Added a CSV fallback for existing projects that only have
  `data/raw/customers.csv`.
- `data_generation/generate_data.py`: writes `data/raw/customers.parquet` and
  keeps the CSV mirror, matching the migration notes.
- `config.py`: added `RAW_DIR`, `LABELLED_DIR`, `RAW_PARQUET`, and
  `LABELLED_PARQUET`; existing CSV constants are unchanged.
- `requirements.txt`: added `pyarrow` for Parquet I/O.
- `project_plan.md`, `README.md`: pipeline outputs and data-format guidance now
  describe Parquet as primary and CSV as compatibility mirrors.
- Added `PARQUET_MIGRATION.md` from the update bundle.

### Reviewed by

- OpenAI reviewed the Parquet migration changes.

### Verified

- Python compile check passed for every changed script.
- No pipeline step was run. Training (step 5) and evaluation (steps 6-7)
  remain unrun; data files were not regenerated.

## v1.0.1 — 2026-12-07

### Changed

- Reorganized this changelog from timestamped notes into dated, versioned
  entries, starting at `v1.0.0` for the original 2026-11-20 work.
- Added versioning and maintenance rules to the header above.
- Updated `project_plan.md` rule 7 to require one new dated entry per completed
  work step, using patch versions (`v1.0.x`).

### Added

- `.gitignore` covering Python caches, local datasets, downloaded model
  weights, generated training outputs, `__pycache__`, `.DS_Store`, and session
  exports.
- Dedicated Git repository for `etb_llm_project/`, independent of the wider
  home-directory repository, published at
  https://github.com/prabhudattagrawal/etb-customer-llm-categorizer

### Review status

- Ran the EGM review on `project_plan.md` in interactive mode. Stage 5 (Zoom
  Out) and Stage 6 (Comprehension) completed. Stage 7 reviewers completed, but
  the review is paused for author revisions before its report and Stage 8.
- Main open findings: undefined taxonomy purpose (Q-1/Q-4), speculative
  roadmap and model upgrades before the current experiment runs, and missing
  explicit compliance/data-preparation gates before real-data use.

### Verified

- No pipeline steps were run. Training (step 5) and evaluation (steps 6-7)
  remain unverified and unrun.

## v1.0.0 — 2026-11-20

Initial documented project version. Pipeline steps 1–4 were verified on the
M2 Mac; MLX fine-tuning and evaluation were not yet run.

### Added

- Synthetic ETB customer data generation, rule-based labelling, dataset
  preparation, XGBoost baseline, and MLX LoRA training/evaluation scripts.
- `project_plan.md` with project scope, constraints, task statuses, decisions,
  results, and future work.
- `README.md` quick-start instructions and `CHANGELOG.md`.
- Qwen2.5-1.5B-Instruct-4bit base model in `input_model/`.
- Pipeline data and XGBoost baseline artefacts:
  - 6,000 generated and labelled records.
  - 4,200 / 900 / 900 train, validation, and test split.
  - XGBoost accuracy 0.9978 and macro-F1 0.9976 on synthetic test data.
    These scores reflect rule-generated labels and are not evidence of real-data
    performance.

### Changed

- Updated setup instructions to use the `etb-llm` conda environment with
  Python 3.12.
- Recorded project working agreements: concise output, no training/evaluation
  without explicit user authorization, and plain-text/Unicode math.
- Marked plan tasks N-1 through N-3 as `done-verified`.

### Fixed

- Resolved the macOS XGBoost `libomp.dylib` loading error by installing
  `llvm-openmp` from conda-forge.
- Replaced the temporary Python 3.9 virtual environment with the conda
  environment after the older `mlx-lm` version proved unsuitable.

### Verified environment

- macOS Apple Silicon (arm64), Python 3.12.16.
- `mlx-lm` 0.32.2, `mlx` 0.32.4 (Metal available), XGBoost 3.4.1,
  pandas 3.1.1, scikit-learn 1.9.1, Transformers 5.23.0.
- Base-model load and generation smoke test passed.
- Pipeline steps 1–4 completed successfully with
  `python run_all.py --skip-training --skip-eval`.
- MLX LoRA training and evaluation remain unverified.
