---
project: etb-llm-categoriser
title: Fine-tuning a small open-source LLM to categorise credit card ETB customers
doc_version: 1.0
last_updated: 2026-12-08
owner_role: data scientist (credit risk), single user
status: pipeline steps 1-4 verified at 30k rows on M2 Mac; narration layer added (v1.2.0); notebook control panel drives every stage (v1.3.0); MLX step 5 (LoRA training) ready to run
repo_root: etb_llm_project/
primary_language: python3
target_hardware: Apple Silicon Mac (M2, 16GB unified memory), run locally
---

# Project plan: ETB credit card customer categoriser

## Goal
Fine-tune a small open-source LLM (LoRA, MLX) to read a serialized credit card ETB customer record and output a short rationale (`Thoughts:`) followed by a category label (`Category:`). XGBoost is kept as the mandatory benchmark.

## Constraints
- **Local only**: Runs on M2 / 16GB Mac. Model ≤ 1.5B params (4-bit).
- **MLX framework**: No CUDA/bitsandbytes on Apple Silicon.
- **Data privacy**: Real customer data stays on approved local machines, masked.
- **Modular steps**: One `.py` per pipeline stage; `input_model/` for base model, `trained_output/` for all artefacts.

## Pipeline (30k synthetic customers)
```
1. generate_data.py     → data/raw/customers.parquet
2. label_data.py        → data/labelled/labelled.parquet (+ CSV mirror)
3. build_dataset.py     → data/mlx/{train,valid,test}.jsonl, data/processed/*.parquet (+ CSV)
4. xgb_baseline.py      → trained_output/baseline/
5. train_lora.py        → trained_output/adapters/  (5,250 iters, ~1 epoch, ~2.5 hr)
6. evaluate.py          → trained_output/reports/
7. show_examples.py     → prints sample predictions
```

## Architecture
- **Control surface**: `ETB_LLM_Categoriser.ipynb` configures and runs every stage; settings map to `ETB_*` env vars consumed by `config.py`.
- **Research path**: LLM decides category and writes the rationale; XGBoost is the benchmark.
- **Production path (v1.2.0)**: XGBoost decides, `inference/narration_layer.py` writes a deterministic rationale, `inference/hybrid_predictor.py` escalates only low-confidence rows to the LLM. Both paths emit the same `Thoughts:/Category:` contract.

## Current status
| Step | Status | Notes |
|------|--------|-------|
| 1–4 (30k) | done-verified | 30k rows, split 21k/4.5k/4.5k, XGBoost 0.999 accuracy (synthetic) |
| 5 LoRA training | todo | Run `python training/train_lora.py` |
| 6–7 Eval | todo | After training |
| Real data / taxonomy | blocked | Requires user input (Q-1, Q-2) |

## Key parameters (`config.py`)
`N_CUSTOMERS=30000`, `ITERS=5250`, `BATCH=4`, `MAX_SEQ=512`, `LR=1e-4`, `LORA_LAYERS=16`
Base model: `mlx-community/Qwen2.5-1.5B-Instruct-4bit`

## Quick start
```bash
conda create -n etb-llm python=3.12 -y && conda activate etb-llm
pip install -r requirements.txt
python input_model/download_model.py
python run_all.py --skip-training --skip-eval   # steps 1-4
python training/train_lora.py                    # step 5 (~2.5 hr)
python evaluation/evaluate.py                    # step 6
```

## Honest limitations
- Generated "Thoughts" are learned explanations, not faithful decision traces.
- XGBoost typically matches/beats LLM on tabular accuracy; LLM value is readable rationale.
- Synthetic metrics are inflated (rules label the same features the model sees).

## Open questions
1. **Taxonomy purpose**: Cross-sell, risk, engagement, lifecycle? Who consumes output?
2. **Real data**: Available? Schema match?
3. **Rationale vs probabilities**: Is readable rationale required, or are calibrated probabilities enough?
4. **Hosted APIs**: Compliance clearance for Branch C (decision models)?

See `CHANGELOG.md` for full history. Detailed internal plan in `project_plan_agent.md` (not published).