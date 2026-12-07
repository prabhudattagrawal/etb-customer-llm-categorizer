# Changelog

Changes are grouped by date and version. Times are local (IST, UTC+05:30).
Update this file alongside `project_plan.md` after each work session.

## v1.0 — 2026-11-20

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
