# ETB Credit Card Customer Categorisation

A synthetic benchmark for categorising existing-to-bank (ETB) credit-card customers from account and payment behaviour. The project compares an interpretable XGBoost baseline with fine-tuned Qwen language models, and demonstrates inference paths that keep the category decision in XGBoost.

All records and labels are synthetic. Labels are assigned by rules over the same features supplied to the models, so strong scores measure reproduction of those rules—not real-world credit-risk performance.

## Quick start

```bash
conda create -n etb-llm python=3.12 -y
conda activate etb-llm
pip install -r requirements.txt
```

Open `ETB_LLM_Categoriser.ipynb` in JupyterLab/VS Code with the `etb-llm` kernel. The notebook's control panel toggles data generation, XGBoost baseline, and LoRA fine-tuning of the models in `MODELS_TO_RUN`. Set `SMOKE_TEST = True` first for a quick check of the whole flow. Artifacts load from `trained_output/model_runs/` if present; otherwise the notebook runs the stages you enable.

## Results

| Model | Accuracy | Macro-F1 | Notes |
|---|---|---|---|
| XGBoost (baseline) | 99.8% | 0.998 | Refitted on train split |
| Qwen2.5 1.5B (QLoRA) | 95.0% | 0.926 | 4-bit nf4, rank 16, scale 2 |
| Qwen2.5 1.5B (local MLX) | 84.5% | 0.681 | 4-bit affine, rank 8, scale 20 |
| Qwen3 0.6B (local MLX) | 79.5% | 0.559 | rank 8, scale 20 |

LLM scores are on 200 shared held-out rows (seed 1907); XGBoost on 500 shared rows. Both Qwen runs used the same 2,100 iterations over 4,200 training rows.

## Notebooks

Run All in the Categoriser runs all three in this order; the other two can also be opened by hand:

1. **ETB_LLM_Categoriser.ipynb** — data, XGBoost baseline, training and evaluation of each Qwen model, inference demos
2. **ETB_LoRA_Inspection.ipynb** — six adapter views, each drawn for Qwen3 0.6B and then Qwen2.5 1.5B; the Categoriser saves one executed copy in `trained_output/inspection/`
3. **ETB_Model_Comparison.ipynb** — XGBoost vs Qwen3 0.6B, XGBoost vs Qwen2.5 1.5B, and all three, from the saved runs; the Categoriser saves an executed copy in `trained_output/comparison/`

`archive/ETB_Qwen25_Comparison_v1.4.1.ipynb` is the frozen v1.4.1 write-up (QLoRA vs local MLX).

## Repository map

```
ETB_LLM_Categoriser.ipynb      main interactive notebook
ETB_LoRA_Inspection.ipynb      adapter visualisation
ETB_Model_Comparison.ipynb     XGBoost vs Qwen3 0.6B vs Qwen2.5 1.5B
archive/                       frozen v1.4.1 comparison notebook
visualization/                 chart theme, run discovery, headless report
config.py                      shared paths, categories, prompts, run settings
data_generation/               synthetic customer generator
labelling/                     ordered category rules
dataset_prep/                  splits and chat JSONL
baseline/                      XGBoost features and benchmark
training/                      MLX LoRA trainer
evaluation/                    metrics, reports, comparison script
inference/                     XGBoost narration, hybrid, LLM paths
scripts/                       helper scripts
docs/                          notebook images
data/                          tracked Parquet/JSONL (CSV mirrors ignored)
input_model/                   downloaded base models (gitignored)
trained_output/                adapters, reports, logs (gitignored)
tests/                         unit tests
```

CSV mirrors, model weights, training outputs, session exports, Jupyter checkpoints, logs, and archived notebooks are excluded by `.gitignore`. Parquet/JSONL payloads are tracked so a clone reproduces the benchmark.

## Inference options

| Component | Category decision | Rationale |
|---|---|---|
| `NarrationLayer` | XGBoost | Deterministic, rule-grounded text |
| `HybridPredictor` | XGBoost | LLM fallback below confidence threshold |
| Fine-tuned LLM path | LLM | Model generates both |

Demonstration paths for a synthetic task, not a validated lending system.

## Limitations

- Categories are rule-generated from synthetic features; scores can be inflated.
- Synthetic data does not establish performance on real credit outcomes.
- Rationales are not necessarily faithful to the model's internal decision; numeric grounding only checks whether cited numbers appear in the input.
- Hardware, library versions, and provenance affect reproducibility.

## License

MIT — see [`LICENSE`](LICENSE). Applies to this repo's original code and documentation; Qwen models and external components remain under their own licenses.

## Data disclaimer

All customer records and category labels are synthetic. They do not represent actual customers, institutions, or credit decisions. Results are conditional on the project's assumptions and should not be generalised without independent validation.