# Changelog

This log records substantive project, data, model, and pipeline changes. Entries
are dated and versioned; use patch versions for incremental changes and a new
minor version for project milestones. Keep attribution in the version heading:
`Prabhudatt`, `Copilot Fusion`, `OpenAI ChatGPT`, or `Claude`.

## v1.5.0 — 2026-12-19  — Prabhudatt + Claude

Run All in the Categoriser now ends by running `ETB_LoRA_Inspection.ipynb` and then
`ETB_Model_Comparison.ipynb` for the models in `MODELS_TO_RUN`. No project notebook or training was run.

### Chain

- `RUN_MODEL_COMPARISON = True` (new) sits beside `RUN_LORA_INSPECTION`. The executed copy is
  `trained_output/comparison/ETB_Model_Comparison_executed.ipynb` (`..._executed_smoke.ipynb` for a smoke test).
- The comparison runs even when the inspection fails. The last cell lists every stage and raises an error if
  one failed or a model was left out.
- `execute_notebook` in `training/run_manager.py` runs both, and removes an old executed copy first.
- Notebook text and README say that the comparison runs automatically and can also be opened by hand.

### Folder state

- `data/` and `trained_output/` hold no generated files. The smoke-test output was already gone, so only
  `.DS_Store` and `__pycache__` files were deleted.
- Missing from disk and not restored: `tests/` and `docs/images/weighted_neural_network.png`. Git has the last
  committed version of the image and `tests/test_plots.py`, but not the uncommitted edits or the other tests.

### Verified

- All three notebooks pass `nbformat.validate`, every code cell compiles, and outputs are cleared. The settings
  are for a real run.
- The chain cells were run on small stand-in notebooks: all ok, failed inspection, and a model without an evaluation.
- The unit tests could not be run, because `tests/` is missing.

## v1.4.1 — 2026-12-15 — Prabhudatt

Completed the local MLX LoRA run for Qwen2.5 1.5B and the three-way model
comparison on 500 shared rows.

### Added

- `evaluation/compare_models.py` — scores XGBoost and every saved LLM run on one
  sampled test set (refits XGBoost from `data/processed/train.parquet`), writes
  `trained_output/comparison/{comparison.csv,metrics.json}` with predictions,
  agreement matrix, and error overlap.
- `ETB_Qwen25_Comparison.ipynb` Parts J and K — Colab QLoRA vs local MLX on the same
  200 rows (table + chart), and XGBoost + Qwen2.5 1.5B + Qwen3 0.6B on 500
  shared rows (scores, chart, agreement heatmap, error breakdown).
- Local MLX run `trained_output/model_runs/qwen25_1_5b_mlx/` — 2,100 iterations,
  batch 2, 16 LoRA layers, rank 8, scale 20, seq-len 384, gradient checkpointing;
  11 checkpoints, 7 visualisation views including before/after behaviour.

### Changed

- `.gitignore` now tracks `trained_output/comparison/` while keeping other
  training outputs ignored.
- `README.md` shortened by ~50%; quick-start, results table, notebook list, and
  repo map kept; workflow tables, command listings, and acknowledgements
  condensed.

### Verified

- Local Qwen2.5 MLX run: 84.5% accuracy / 0.681 macro-F1 on 200 seed-1907 rows
  (vs Colab 95.0% / 0.926). Both LLMs 100% grounded.
- Three-way comparison: XGBoost 99.8% / 0.998, Qwen2.5 86.4% / 0.725, Qwen3
  80.4% / 0.617; 57 rows missed by both LLMs, 12 only by Qwen2.5.
- Notebook validates; 36 cells, kernel `etb-llm`, all code compiles.

## v1.4.0 — 2026-12-15 — Prabhudatt

Added a CUDA QLoRA backend and the Qwen2.5 1.5B results notebook, and flattened
the separate Colab folder into the project layout.

### Added

- `ETB_Qwen25_Comparison.ipynb` — loads the Colab Qwen2.5 1.5B run and charts
  accuracy against XGBoost, per-category F1, the confusion matrix, error pairs,
  training progress, adapter geometry (visuals 2–4), and the interactive 3D
  surface. Uses `visualization/theme.py` for palette, figure sizes, and axes.
- `training/colab_train_qlora.py`, `training/colab_qlora_utils.py`,
  `training/colab_qlora_config.py` — Transformers/PEFT QLoRA trainer.
- `evaluation/colab_evaluate_qlora.py` — held-out evaluation that refits the
  XGBoost baseline in-process instead of reading a saved prediction file.
- `scripts/colab_sync.py` — Google Drive sync helper, now an importable package.
- `docs/colab-qlora.md` — setup, training, evaluation, and troubleshooting guide.
- `requirements.txt` — GPU runtime dependencies.

### Changed

- The former `v2_testing/` contents now live in `training/`, `evaluation/`,
  `scripts/`, and `docs/`; the folder is gone and its duplicate `utils.py` is
  replaced by the root module.
- `input_model/download_model.py` documents both MLX and Transformers model IDs.
- The dataset payload (`data/raw`, `data/labelled`, `data/processed`,
  `data/mlx` — Parquet and JSONL) is tracked, so a fresh clone runs the Colab
  backend without regenerating or uploading data. CSV mirrors stay ignored.
- `.gitignore` ignores `anaconda_projects/`.

### Verified

- XGBoost refit from `data/processed/train.parquet` reproduces the stored
  `xgb_pred` on all 200 Qwen2.5 evaluation rows, so Part C metrics are unchanged.
- `ETB_Qwen25_Comparison.ipynb`: 14 code cells, 0 errors, 8 figures and one Plotly
  surface.

## v1.3.28 — 2026-12-12 — Prabhudatt

Fixed the blank workflow diagram in Part A.

### Fixed

- `ETB_LLM_Categoriser.ipynb` Part A.1/A.2: the `v1.3.26` split created the
  matplotlib figure in A.1 and drew on it in A.2. The inline backend flushes and
  closes a figure at the end of the cell that created it, so A.1 emitted an
  empty image and A.2 drew onto a dead figure. The figure is now created in A.2,
  next to `plt.show()`, and the helpers take `ax` as an argument instead of
  closing over a global.

### Verified

- Headless run: A.1 emits no figure, A.2 emits a 1590×990 PNG (95 KB, 31% of
  pixels non-white) instead of the previous 7.8 KB blank canvas.
- 66 cells, 0 errors.

## v1.3.27 — 2026-12-12 — Prabhudatt

Moved the confusion-matrix plot into a module so no cell depends on another
cell having run first.

### Added

- `evaluation/plots.py`:
  - `normalized_confusion(predictions, prediction_col, labels=None)` — pure
    function returning the row-normalized matrix, taxonomy order first, unseen
    labels dropped, unexpected labels appended sorted;
  - `plot_confusion_matrix(...)` — draws it with percentage annotations and
    returns the matrix.
- `tests/test_plots.py`: 5 unit tests for normalization, ordering, dropped and
  unexpected labels, and the two error paths.

### Changed

- `ETB_LLM_Categoriser.ipynb`: Part E, F.1.2, and G.2 now each start with
  `from evaluation.plots import plot_confusion_matrix`, so any one of them can
  be executed on its own after a kernel restart. The `Shared output helpers`
  section is reduced to that single import (its position no longer matters) and
  its introduction says so.
- Removed the duplicate function body that lived in the notebook (it had already
  been moved once during the v1.3.26 split, leaving Part E calling a name that
  only existed further down the file).

### Fixed

- `NameError: name 'plot_confusion_matrix' is not defined` when running Part E,
  F.1.2, or G.2 without executing the helpers cell first.

### Verified

- `python -m unittest tests.test_plots`: 5 tests pass.
- Headless notebook dry run: 66 cells, 0 errors, including the Part E cell that
  calls the helper.

## v1.3.26 — 2026-12-12 — Prabhudatt

Split the large notebook cells into named sub-cells and transposed the profile
tables so each factor reads across all six categories on one line.

### Changed

- `ETB_LLM_Categoriser.ipynb`: 47 → 66 cells; every former 40–110 line block is
  now two to six cells with a `# Part X.y` label on the first line.
  - Part A: diagram split into A.1 (helpers) and A.2 (stages and lanes); apply
    settings into "apply" + "summary"; runner into "helper" + "dispatch".
  - Part B: B.1 → B.1.1/1.2, B.2 → B.2.1/2.2, B.3 → B.3.1/3.2.
  - Part C.1 → C.1.1 coverage, C.1.2 monetary, C.1.3 ratios, C.1.4 counts,
    C.1.5 flags, C.1.6 payment mix.
  - Part D: D.1 split shapes, D.2 category balance.
  - New `## Shared output helpers` section before Part E holds
    `plot_confusion_matrix` (previously buried in B.3; Part E calls it).
  - Part F: F.0 training configuration and F.0 job separated; F.1 visualization
    → F.1.1 metrics, F.1.2 predictions and confusion, F.1.3 report and
    interpretation.
  - Part G: G.1 load, G.2 predictions, G.3 comparison rows, G.4 comparison
    table and chart.
- Part C.1 tables are now transposed: rows are `factor → statistic`
  (`min`, `median`, `mean`, `max`), columns are the six categories, so one row
  compares every label. Boolean flags and payment mix are likewise oriented
  value-per-row with categories as columns.
- Formatting for reading: monetary ranges with thousands separators, ratios to
  one decimal, coverage gains an `All` row, D.2 balance shown as percentages,
  B.2.1 now prints the value counts behind each chart (transposed).
- F.1.3 interpretation is computed from `metrics.json` and the prediction file
  instead of printing the hard-coded "197 of 200 / three misses" paragraph,
  which was wrong for any run other than the copied Colab one.

### Verified

- 66 cells (48 code), all compile; headless dry run with data stages off and
  the training cell stubbed: 0 errors.
- C.1 renders as six tables; coverage 269 / 421 / 449 / 523 / 1271 / 3067 + All
  6000; monetary and ratio ranges show all six category columns on one table.
- F.1.3 now prints "classified 197 of 200" from the current metrics and lists
  the miss pairs; Part G falls back cleanly when `eval_predictions.csv` is
  absent.
- Largest remaining cell is 60 lines (the workflow diagram layout); no analysis
  cell exceeds 46 lines.

## v1.3.25 — 2026-12-12 — Prabhudatt

Added a category profile to the notebook so assigned labels can be inspected
before training.

### Added

- `ETB_LLM_Categoriser.ipynb` Part C.1 — *Category profile: counts and factor
  ranges*, two cells after the label-distribution cell:
  - coverage table: rows and share per category, in taxonomy order, including
    categories with zero rows;
  - min / median / mean / max (plus missing count) per category for monetary
    factors (`cc_limit`, `spend_6m`, `savings_avg_bal`, `cash_adv_6m`),
    percentage factors (`util_pct`, `repay_ratio_pct`, `spend_trend_pct`,
    `digital_share_pct`, `intl_share_pct`) and counts (`tenure_months`,
    `n_txn_6m`, `dpd_12m`);
  - `% True` per category for `autopay`, `has_savings`, `salary_credit`,
    `emi_active`;
  - `pay_behaviour` mix (`full` / `partial` / `minimum`) as a share of each
    category.

### Verified

- Headless notebook dry run (data stages off, training cell stubbed): 47 cells,
  0 errors.
- Output against the current 6,000-row labelled set: counts 269 / 421 / 449 /
  523 / 1271 / 3067 and rule boundaries visible in the ranges (Revolver
  `util_pct` min 60, Affluent `repay_ratio_pct` 100, Early-Warning `dpd_12m`
  min 1, Salary-Primary Digital `salary_credit` 100%).

## v1.3.24 — 2026-12-12 — Prabhudatt

Deleted the unused bfloat16 model copies and documented how to rebuild them.

### Changed

- `README.md`: the optional Colab-adapter section now explains that the local
  bfloat16 snapshots were removed and gives the re-download plus convert
  commands, using `input_model/download_model.py`.
- `training/convert_peft_adapter.py`: the docstring and the quantized-base error
  message point at `input_model/download_model.py --repo Qwen/Qwen3-0.6B`
  instead of the deleted Colab base folder.

### Removed (local, gitignored)

- `input_model/Qwen3-0.6B-bf16/` (1.1 GB MLX bfloat16 conversion).
- `trained_output/colab_base_models/small/` (1.4 GB Hugging Face snapshot).

`trained_output/model_runs/qwen3_0_6b/colab_qlora/adapters/` keeps the original
PEFT adapter, so the conversion stays reproducible once the base is restored.

## v1.3.23 — 2026-12-12 — Prabhudatt

Standardised the notebook on the locally downloaded MLX checkpoint.

### Changed

- `ETB_LLM_Categoriser.ipynb`: removed the `ADAPTER_BASE` switch and
  `MODEL_RUN["adapter_model_dir"]`. Part J loads `MODEL_RUN["model_dir"]`
  (`input_model/Qwen3-0.6B-4bit/`) with the adapter written by Part F.1; the
  apply-settings summary and Part K drop the bfloat16 base entries. The notebook
  now has no `bf16` reference.
- `README.md`: notes that Part J uses the local MLX adapter, and that the
  converted Colab adapter is a separate scratch script only.

`training/convert_peft_adapter.py` and its tests remain available for the
Colab PEFT adapter; they are no longer part of the notebook flow.

## v1.3.22 — 2026-12-12 — Prabhudatt

Moved the project to a 6,000-customer dataset for a fresh full local run.

### Changed

- `config.py`: `N_CUSTOMERS` default 6000 (was 15000); `ITERS` default 2100
  (≈2 epochs over the 4,200-row train split at batch 4, was 5250 for the 15k
  dataset).
- `ETB_LLM_Categoriser.ipynb`: `N_CUSTOMERS = 6000`, `LORA_ITERS = 2100`;
  new `ADAPTER_BASE` switch (`"4bit"` for a locally trained MLX adapter,
  `"bf16"` for the converted Colab adapter) that sets
  `MODEL_RUN["adapter_model_dir"]`; data stages 1–4 and `REGENERATE_RAW`
  remain on so the next run rebuilds the dataset end to end.
- `README.md`: quick start and defaults updated to 6,000 customers / 2,100
  iterations.

### Expected effect

- Splits become 4,200 / 900 / 900; per-class counts roughly Steady Mainstream
  3,071, Salary-Primary Digital 1,278, Affluent Transactor 500, Revolver 456,
  Dormant 420, Early-Warning 274 (≈41 Early-Warning rows in the test split).
- A 200-row evaluation then samples 22% of the test split, so per-class scores
  for the rare classes will be noisier than in the 15k run.

## v1.3.21 — 2026-12-12 — OpenAI ChatGPT

Made the Colab-trained Qwen3 0.6B adapter usable locally without Colab.

### Added

- `training/convert_peft_adapter.py`: converts a PEFT LoRA adapter
  (`adapter_model.safetensors`, Transformers/QLoRA) into MLX-LM format
  (`adapters.safetensors` + `adapter_config.json`). It renames the factors,
  transposes them to MLX's layout, and rewrites `alpha / r` as `scale`.
  It refuses a quantized base unless `--allow-quantized` is passed, because the
  PEFT adapter was fitted on the bfloat16 checkpoint.
- `tests/test_convert_peft_adapter.py`: 6 unit tests for renaming, transposing,
  incomplete pairs, unknown names, and layer-count inference.

### Changed

- `ETB_LLM_Categoriser.ipynb`: `MODEL_RUN` gains `adapter_model_dir`
  (`input_model/Qwen3-0.6B-bf16/`); the apply-settings summary reports whether
  that base is present; Part J loads it for the copied adapter and Part K lists
  it plus `adapter_config.peft.json`.
- `README.md`: documents converting the Colab adapter, including the bf16 base
  command.
- Converted adapter written to
  `trained_output/model_runs/qwen3_0_6b/adapters/` (11.6 MB, 112 LoRA pairs,
  last 16 of 28 layers, rank 16, scale 2). The PEFT config is kept alongside as
  `adapter_config.peft.json`.

### Verified

- `python -m unittest tests.test_convert_peft_adapter`: 6 tests pass.
- Adapter loads through `mlx_lm.load` on `input_model/Qwen3-0.6B-bf16` and emits
  the `Thoughts: / Category:` contract.
- 40-row seed-42 held-out check: 35/40 with the bf16 base, 3/20 with the 4-bit
  base; fusing the same adapter into the bf16 base also scores 35/40, so the
  conversion math matches the runtime LoRA path. The reported Colab score was
  98.5% on 200 rows, so this check is a smoke test, not a reproduced metric.
- Notebook headless dry run (stages off, training stubbed): 46 cells, 0 errors.

## v1.3.20 — 2026-12-12 — OpenAI ChatGPT

Reduced the notebook to a local-only, single-model Qwen3 0.6B workflow.

### Changed

- `ETB_LLM_Categoriser.ipynb`: `MODEL_RUN` replaces the `MODEL_RUNS` dict and
  `SAMPLE_MODEL_KEY`; `run_model_job()` now takes one run and defaults to
  `MODEL_RUN`; Part F.2 and every Qwen2.5 1.5B reference removed; Part F heading
  renamed; F.1 visualization and Part G/H/J/K read the single run.
- F.1 visualization: falls back to `confusion_matrix.csv` when
  `eval_predictions.csv` is missing and prints `classification_report.txt` when
  present, so the copied-back Colab reports render without adapters or logs.
- Added a markdown note explaining that the original plan compared Qwen3 0.6B
  with Qwen2.5 1.5B, and that hardware/memory limits moved the project to
  Qwen3 0.6B only. F.1 prose states the current reports came from a Colab GPU
  run and were copied back, while the cell stays available for a local rerun.
- `README.md`: replaced the step-by-step Colab instructions with a factual note
  that the Qwen3 run was trained on Colab once and copied back, that the
  notebook is local-only, and that Qwen2.5 1.5B was dropped; quick-start model
  download now points at Qwen3 0.6B.
- `project_plan_agent.md`: status, N-4/N-5/N-9 and decisions updated for the
  Colab Qwen3 run and the Qwen3-only notebook.

### Verified

- Notebook JSON parses; all code cells compile; no `MODEL_RUNS`, `small_run`,
  `SAMPLE_MODEL_KEY`, `qwen2_5`, `/content/`, or `googleapiclient` references
  remain. The only `Colab`/`Google` mentions are the two explanatory markdown
  notes in Part F; the single `drive` hit is the word "driven" in Part K.
- Headless `nbconvert` run of a copy with data stages disabled and the training
  cell stubbed: 46 cells, 0 errors; F.1 charts, confusion matrix, classification
  report, Part G comparison, and Part K artifact table all rendered.
- `git diff --check` clean.

## v1.3.19 — 2026-12-12 — Prabhudatt

Added the internal handoff note to `.gitignore` so it stays local.

### Changed

- `.gitignore`: ignores `future_changelog.md` alongside the other internal
  handoff/migration docs.

## v1.3.18 — 2026-12-12 — OpenAI ChatGPT

Fixed QLoRA training failure with gradient checkpointing.

### Changed

- Uses non-reentrant gradient checkpointing consistently in PEFT model
  preparation and Transformers Trainer to preserve adapter gradients.

### Verified

- A focused training-setup test checks both APIs receive the non-reentrant
  setting; QLoRA and Colab unit tests pass.
- No live Colab GPU training was run.

## v1.3.17 — 2026-12-12 — OpenAI ChatGPT

Fixed Colab setup for fresh remote runtimes.

### Changed

- The notebook now clones or fast-forwards the public repository under
  `/content/` before trying to locate the project files.
- Ordered dependency installation after project discovery and clarified the
  required setup sequence.

### Verified

- Notebook code-cell syntax passed; the fresh-Colab clone fallback was tested
  with a mocked clone in a temporary directory.

## v1.3.16 — 2026-12-12 — OpenAI ChatGPT

Added automatic synchronization of Colab project outputs to the configured
Google Drive folder.

### Changed

- Syncs `trained_output/` after data stages and QLoRA runs, and optionally syncs
  prepared `data/` files to the provided Drive folder ID.
- Stores downloaded Hugging Face model snapshots under
  `trained_output/colab_base_models/`, syncs them to Drive, and restores them
  into a new Colab runtime before training.
- Customer-row files are excluded unless the notebook's explicit approval
  setting is enabled; sync updates changed files without deleting Drive files.

### Verified

- Drive synchronization tests passed with a mocked Drive API; no Google Drive
  upload was performed from this environment.

## v1.3.15 — 2026-12-12 — OpenAI ChatGPT

Added a separate CUDA/QLoRA workflow for running the notebook's model stages on
Google Colab while preserving the existing Apple Silicon MLX workflow.

### Changed

- Added Transformers/PEFT QLoRA training and evaluation scripts, using Hugging
  Face model IDs and separate Colab adapter/report directories.
- Added Colab-specific dependencies without replacing Colab's CUDA-enabled
  PyTorch.
- Updated F.1/F.2 backend selection, evaluation summaries, and optional sample
  inference to use the active backend.
- Documented Colab GPU setup and temporary runtime storage.

### Verified

- Focused QLoRA data-format tests and Python/notebook validation passed.
- No CUDA training or evaluation was run locally.

## v1.3.14 — 2026-12-12 — OpenAI ChatGPT

Removed the notebook-managed progress widget that did not reflect live MLX
training progress.

### Changed

- Subprocess output now streams directly into notebook cells, preserving the
  trainer's native progress display.

### Verified

- Notebook validation and code parsing passed; a subprocess check confirmed
  streamed output still carries carriage-return progress updates.

## v1.3.13 — 2026-12-12 — OpenAI ChatGPT

Corrected live training progress parsing for MLX iteration output.

### Changed

- The notebook progress bar now recognizes MLX's step/loss rows, including
  lower-case iteration output, while ignoring validation-only rows.

### Verified

- A 10-iteration Qwen3 0.6B LoRA smoke run completed successfully with an
  isolated temporary adapter; progress reached 10/10. No full training or
  evaluation run was performed.

## v1.3.12 — 2026-12-12 — OpenAI ChatGPT

Made each fine-tuning part directly runnable from its own notebook cell.

### Changed

- Part F.1 now trains and evaluates Qwen3 0.6B; Part F.2 trains and evaluates
  Qwen2.5 1.5B. Each run uses its own adapter, log, and report directories.
- Removed model-run toggles from Part A. Its runner now handles data stages
  only; users run either or both model cells directly.
- Added a live progress display with elapsed time, latest output, iteration
  progress, and a 30-second refresh interval.

### Verified

- Notebook JSON and code cells parse; mocked subprocess checks confirmed live
  output/progress rendering and each model cell's isolated model/output paths.
- No full fine-tuning or evaluation was run.

## v1.3.11 — 2026-12-12 — OpenAI ChatGPT

Split notebook fine-tuning into sequential Qwen3 0.6B and Qwen2.5 1.5B runs,
with isolated outputs and a shared-sample comparison.

### Changed

- Added independent train/evaluate controls for each model; the runner always
  processes the smaller model before the larger one.
- Added per-model adapter, log, and report paths under
  `trained_output/model_runs/`.
- Updated evaluation, comparison, example inspection, optional single-customer
  inference, and the artifact snapshot to support both runs.
- Added trainer and evaluator CLI options for selecting model-specific output
  paths while preserving their existing defaults.

### Verified

- Notebook JSON and every code cell parse; trainer/evaluator `--help` expose the
  required model and output-path options.
- A mocked runner verified small-model training/evaluation precedes
  large-model training/evaluation and uses isolated outputs.
- No full fine-tuning or model evaluation was run.

## v1.3.10 — 2026-12-12 — OpenAI ChatGPT

Ran a short Qwen3 LoRA smoke test using the configured training load.

### Verified

- `mlx-lm 0.32.2` completed two training iterations with batch size 4,
  sequence length 512, and 16 LoRA layers. The test reported a 3.66 GB peak
  memory footprint; this is not a full-run measurement.
- Removed temporary smoke-test adapters. No full fine-tuning or evaluation was
  run, and the Qwen2.5 default model was left unchanged.

## v1.3.9 — 2026-12-12 — OpenAI ChatGPT

Downloaded a smaller MLX model as a second candidate for sequential comparison.

### Added

- `input_model/Qwen3-0.6B-4bit/`: downloaded the 4-bit Qwen3 0.6B checkpoint
  for a future LoRA/evaluation comparison. The existing Qwen2.5 model remains
  the default; no training was run.

### Verified

- Candidate folder contains `config.json` and model weights (335 MB total).
- `config.find_model_path()` still selects the existing Qwen2.5-1.5B model.

## v1.3.8 — 2026-12-12 — Prabhudatt

Set the project defaults and documentation to the active 15,000-row dataset.

### Changed

- `config.py`: default `N_CUSTOMERS` is now `15000` (env override still wins).
- `README.md`: quick start and current defaults describe 15,000 customers and
  ≈2 epochs on 10,500 train examples; epoch note corrected (5,250 iters × 4 =
  21k examples).

### Verified

- Actual artifacts: raw/labelled 15,000 rows; splits 10,500/2,250/2,250;
  baseline accuracy 0.9978, macro-F1 0.9971.

## v1.3.5 — 2026-12-11 — Prabhudatt

Ran pipeline stages 1–4 using the notebook's 15,000-row, seed-42 settings.

### Generated

- 15,000 raw synthetic customers and 15,000 rule-labelled rows.
- Stratified train/validation/test datasets with 10,500 / 2,250 / 2,250 rows.
- XGBoost baseline model, metrics, and 2,250 test predictions.

### Verified

- XGBoost accuracy 0.9978 and macro-F1 0.9971 on the synthetic test split.
- Notebook pipeline stages 1–4 completed with the local `etb-llm` kernel.

## v1.3.3 — 2026-12-11 — Prabhudatt

Added focused raw-data EDA for numeric and categorical features and their
relationships.

### Changed

- `ETB_LLM_Categoriser.ipynb`: split numeric distributions, categorical/binary
  distributions, and numeric-feature correlations into three cells.

### Verified

- Notebook JSON parses successfully; the three EDA cells compile and render
  against sample data.

## v1.3.2 — 2026-12-11 — Prabhudatt

Added visual explanations for the notebook workflow and model diagnostics.

### Added

- `ETB_LLM_Categoriser.ipynb`: numeric-feature correlation heatmap,
  categorical-feature distributions, train/validation/test
  category-balance chart, row-normalized confusion-matrix charts for XGBoost and
  LLM predictions, and a metric comparison chart with a test-subset caveat.

### Verified

- Notebook JSON parses successfully; visualization cells are read-only and do
  not run pipeline stages.

## v1.3.1 — 2026-12-11 — Prabhudatt

Updated the notebook's default customer count to match the active dataset.

### Changed

- `ETB_LLM_Categoriser.ipynb`: changed the control-panel default
  `N_CUSTOMERS` from `30000` to `15000`.

### Verified

- Settings inspection reported the existing raw dataset has `30,000` rows while
  `N_CUSTOMERS` is set to `15,000`, with `REGENERATE_RAW=False`.

## v1.3.0 — 2026-12-11 — Copilot Fusion

Made the notebook the single control surface for all data and stages.

### Added

- `ETB_LLM_Categoriser.ipynb`: notebook control panel with editable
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

Added the notebook workflow and Parquet-first synthetic-data pipeline.

### Added

- `ETB_LLM_Categoriser.ipynb`: 30-cell walkthrough for data inspection,
  labelling, split and JSONL checks, baseline metrics, LoRA configuration,
  evaluation review, and opt-in single-customer inference. All stage switches
  default to off.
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

### Verified

- Python compile check passed for the changed scripts.
- Generated 240 in-memory customers (40 per profile) and ran the generator's own
  `validate_dataset`: schema, ranges, savings/salary, and repayment invariants
  passed. No project data files were written or replaced.
- Training (step 5) and evaluation (steps 6-7) were not run.

## v1.0.2 — 2026-12-07

Moved the data pipeline to Parquet with CSV compatibility fallbacks.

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
- `README.md`: pipeline outputs and data-format guidance now describe Parquet
  as primary and CSV as compatibility mirrors.

### Verified

- Python compile check passed for every changed script.
- No pipeline step was run. Training (step 5) and evaluation (steps 6-7)
  remain unrun; data files were not regenerated.

## v1.0.0 — 2026-11-20

Initial documented project version. Pipeline steps 1–4 were verified on the
M2 Mac; MLX fine-tuning and evaluation were not yet run.

### Added

- Synthetic ETB customer data generation, rule-based labelling, dataset
  preparation, XGBoost baseline, and MLX LoRA training/evaluation scripts.
- `README.md` quick-start instructions.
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