---
project: etb-llm-categoriser
title: Fine-tuning a small open-source LLM to categorise credit card ETB customers
doc_version: 1.5.0
last_updated: 2026-12-20
owner_role: data scientist (credit risk), single user
status: v1.5.0 — 6,000-row synthetic benchmark; local MLX LoRA runs and evaluation complete for Qwen3 0.6B and Qwen2.5 1.5B; inspection and comparison notebooks added
repo_root: etb_llm_project/
primary_language: python3
target_hardware: Apple Silicon Mac (M2, 16GB unified memory), run locally
---

# Project plan: ETB credit card customer categoriser

## Goal
Fine-tune a small open-source LLM (LoRA, MLX) to read a serialized credit card ETB customer record and output a short rationale (`Thoughts:`) followed by a risk flag, a behaviour segment and a category label (`Category:`). XGBoost is kept as the mandatory benchmark.

## Constraints
- **Local only**: Runs on M2 / 16GB Mac. Model ≤ 1.5B params (4-bit).
- **MLX framework**: No CUDA/bitsandbytes on Apple Silicon.
- **Data privacy**: Real customer data stays on approved local machines, masked.
- **Modular steps**: One `.py` per pipeline stage; `input_model/` for base model, `trained_output/` for all artefacts.

## Pipeline (6,000 synthetic customers)
```
1. data_generation/generate_data.py  → data/raw/customers.parquet
2. labelling/label_data.py           → data/labelled/labelled.parquet (+ CSV mirror)
3. dataset_prep/build_dataset.py     → data/processed/*.parquet, data/mlx/{train,valid,test}.jsonl
4. baseline/xgb_baseline.py          → trained_output/baseline/
5. training/train_lora.py            → trained_output/model_runs/<run>/{adapters,logs}/
6. evaluation/evaluate.py            → trained_output/model_runs/<run>/reports/
7. visualization + comparison        → reports/figures/, inspection and model-comparison notebooks
```

## Architecture
- **Control surface**: `ETB_LLM_Categoriser.ipynb` configures and runs every stage; settings map to `ETB_*` env vars consumed by `config.py`.
- **Taxonomy (v1.5.0)**: the label is split into a risk flag (`Early-Warning` or not) and a behaviour segment (`Dormant`, `Revolver`, `Affluent Transactor`, `Salary-Primary Digital`, `Steady Mainstream`). The combined category is `Early-Warning` when flagged, otherwise the segment. Rules live in `config.RULES` and are inserted into the system prompt.
- **Training data (v1.5.0)**: labels are computed on slightly jittered rule inputs near thresholds (`LABEL_NOISE=1.0`), and `train.jsonl` is rebalanced so each category has at least 35% of the largest class (`BALANCE_RATIO=0.35`). The LLM contract is four lines: `Thoughts:`, `Risk flag:`, `Segment:`, `Category:`.
- **Research path**: LLM decides the category and writes the rationale; XGBoost is the benchmark.
- **Production path (v1.2.0)**: XGBoost decides, `inference/narration_layer.py` writes a deterministic rationale, `inference/hybrid_predictor.py` escalates only low-confidence rows to the LLM. The narration contract is `Thoughts: / Category:`; the fine-tuned LLM emits the four-line contract.

## Current status
| Step | Status | Notes |
|------|--------|-------|
| 1–4 (6k) | done-verified | 6,000 rows; split 4,200/900/900; rebalanced `train.jsonl` has 5,949 rows; XGBoost 0.974 accuracy / 0.971 macro-F1 on the 900-row test |
| 5 LoRA training | done | Local MLX runs for Qwen3 0.6B and Qwen2.5 1.5B: 4,200 iterations, batch 2, 16 layers, rank 16, scale 2, max sequence 640; best-validation checkpoint selected |
| 6 Evaluation | done | Same 450 held-out rows (seed 1907): Qwen3 0.6B 93.6% / 0.921 macro-F1; Qwen2.5 1.5B 92.4% / 0.904; 0 invalid, 100% grounded. XGBoost on the same rows: 96.7% / 0.963 |
| 7 Inspection & comparison | done | `ETB_LoRA_Inspection.ipynb` (five 2D views, two 3D views) and `ETB_Model_Comparison.ipynb` use the saved runs |
| Real data / taxonomy | blocked | Requires user input (Q-1, Q-2) |

## Key parameters (current run)
Current notebook settings (Part A; passed to `config.py` via `ETB_*` env vars):
`N_CUSTOMERS=6000`, `SEED=1907`, `LABEL_NOISE=1.0`, `BALANCE_RATIO=0.35`,
`LORA_ITERS=4200`, `LORA_BATCH=2`, `GRAD_ACCUM_STEPS=1`, `LORA_LAYERS=16`,
`LORA_LEARNING_RATE=1e-4`, `LORA_RANK=16`, `LORA_ALPHA=32` (scale 2), `LORA_MAX_SEQ=640`,
`LORA_DROPOUT=0.05`, `N_EVAL=450`, `MAX_NEW_TOKENS=120`.

`config.py` defaults alone are `SEED=42`, `ITERS=2100`, `BATCH=4`; the notebook overrides them for the current run.
Runs: Qwen3 0.6B (`mlx-community/Qwen3-0.6B-4bit`) and Qwen2.5 1.5B (`mlx-community/Qwen2.5-1.5B-Instruct-4bit`; primary model for demos and summary).

## Quick start
```bash
conda create -n etb-llm python=3.12 -y && conda activate etb-llm
pip install -r requirements.txt
python input_model/download_model.py --repo mlx-community/Qwen3-0.6B-4bit
python input_model/download_model.py --repo mlx-community/Qwen2.5-1.5B-Instruct-4bit
```
Open `ETB_LLM_Categoriser.ipynb` and Run All (set `SMOKE_TEST = True` first for a quick check). It runs stages 1–4, trains and evaluates both models with the v1.5.0 settings, then runs the inspections and comparison. Individual stages are also runnable from the command line; see each script's docstring.

## Honest limitations
- Generated `Thoughts` are learned explanations, not faithful decision traces.
- XGBoost typically matches/beats the LLM on tabular accuracy; LLM value is readable rationale.
- Synthetic metrics are inflated (rules label the same features the model sees).
- The evaluation sample is 450 rows, so small-category and macro-F1 estimates are noisy.
- Scores are conditional on the synthetic task and assumptions, not evidence of real-world credit performance.

## Open questions
1. **Taxonomy purpose**: Cross-sell, risk, engagement, lifecycle? Who consumes output?
2. **Real data**: Available? Schema match?
3. **Rationale vs probabilities**: Is readable rationale required, or are calibrated probabilities enough?
4. **Hosted APIs**: Compliance clearance for Branch C (decision models)?

See `CHANGELOG.md` for full history and `definition.md` for equations and metric definitions. Detailed internal plan in `project_plan_agent.md` (not included in this repository).
