---
project: etb-llm-categoriser
title: Fine-tuning a small open-source LLM to categorise credit card ETB customers (internal agent plan)
doc_version: 1.0
last_updated: 2026-12-08
owner_role: data scientist (credit risk), single user
status: pipeline steps 1-4 verified at 30k rows on M2 Mac; MLX step 5 (LoRA training) ready to run at 5250 iters (~1 epoch)
repo_root: etb_llm_project/
primary_language: python3
target_hardware: Apple Silicon Mac (M2, 16GB unified memory), run locally
---

# Project plan: ETB credit card customer categoriser (agent-internal)

This is the detailed internal working document. The public `project_plan.md` is a brief summary. Keep this file in sync; do not publish it.

## 0. How to use this file (read first, for LLMs and agents)

- This file is the single source of truth for project state. Update sections 2, 3 and 6 after every work session.
- Each task has a stable ID (`D-*` done, `N-*` now, `F-*` future branch). Refer to tasks by ID.
- Status values: `done-verified` (executed and checked), `done-unverified` (written, not executed), `todo`, `blocked`, `optional`.
- All commands are run from `repo_root` (`etb_llm_project/`). All paths are relative to it.
- Do not mark anything `done-verified` unless you actually ran it and saw the output.
- Never put real customer data into any cloud service, hosted API, or chat tool. See section 7.

## 1. Goal, scope, constraints

**Goal.** Fine-tune (LoRA) a small open-source LLM so it reads a serialized credit card ETB (existing-to-bank) customer record and generates `Thoughts:` (a short rationale citing the data) followed by `Category:` (one label from a fixed taxonomy).

**Input data (intended).** Everything the bank holds on a credit card ETB customer: card usage, spend partners (merchants), payment behaviour and partners, savings-account presence and balances, derived variables.

**Taxonomy.** Open. A draft of 6 categories is implemented in `labelling/rules.py` and `config.CATEGORIES`:
`Early-Warning`, `Dormant`, `Revolver`, `Affluent Transactor`, `Salary-Primary Digital`, `Steady Mainstream`.

**Hard constraints**
- C1: Runs locally on an M2 / 16GB Mac. Practical model size: up to about 1.5B parameters comfortably, 3B with 4-bit quantization and short sequences.
- C2: Framework is MLX (`mlx-lm`) because bitsandbytes/CUDA are unavailable on Apple Silicon.
- C3: Real customer data must stay on approved local machines and be masked.
- C4: Each step is a separate `.py` file in its own folder. One folder (`input_model/`) receives the pasted base model; one (`trained_output/`) receives all trained artefacts.

**Known honest limitations**
- L1: Generated "Thoughts" are a learned explanation, not a faithful trace of the model's decision. Do not present them as regulatory explainability. Use SHAP on the tabular baseline for that.
- L2: On structured data, gradient boosting (XGBoost) usually matches or beats an LLM on label accuracy. The LLM's value is the readable rationale, so XGBoost is kept as the benchmark.
- L3: Synthetic labels are produced by rules over the same features, so any metric on synthetic data is inflated and only proves the pipeline runs.

## 2. What has been done

| ID | Item | Status | Evidence / notes |
|---|---|---|---|
| D-1 | Defined approach: serialize rows to text, LoRA fine-tune small LLM to emit rationale + category | done-verified | Design decision, see section 5 |
| D-2 | Literature/landscape check of LLMs on tabular data | done-verified | See section 8. Searches were limited; not a full survey |
| D-3 | Local MLX (Apple Silicon) approach chosen instead of Colab/CUDA | done-verified | Decision, constraint C1/C2 |
| D-4 | Synthetic ETB data generator (reviewed profiles, schema validation, Parquet output) | done-verified | `data_generation/generate_data.py`; reviewed version has latent profiles, schema validation, atomic write |
| D-5 | Labelling rules + rationale facts | done-verified | `labelling/rules.py`, `labelling/label_data.py`; ran, all 6 classes populated |
| D-6 | Serializer, split (70/15/15 stratified), MLX chat-format JSONL writer | done-verified | `dataset_prep/serialize.py`, `dataset_prep/build_dataset.py`; ran |
| D-7 | XGBoost baseline | done-verified | `baseline/xgb_baseline.py`; ran, ~99.9% accuracy on synthetic test split (inflated, see L3) |
| D-8 | LoRA training script (wraps `mlx_lm.lora`) | done-unverified | `training/train_lora.py`; compile-checked only |
| D-9 | Evaluation script (generates thoughts+category, accuracy, macro-F1, confusion matrix, grounding check, XGBoost comparison on same rows) | done-unverified | `evaluation/evaluate.py`; compile-checked only |
| D-10 | Example viewer (prints input, model output, true label) | done-unverified | `evaluation/show_examples.py` |
| D-11 | Single-customer inference script | done-unverified | `inference/predict.py`, `inference/sample_customer.json` (serializer part tested) |
| D-12 | `run_all.py` orchestrator, `README.md`, `requirements.txt`, `input_model/download_model.py` | done-unverified | `run_all.py --skip-training --skip-eval` verified; full run not |
| D-13 | Earlier single-notebook version | superseded | Replaced by the zip project; ignore |

### 2.1 Repository layout (`etb_llm_project/`)

```
config.py                  all paths, seeds, taxonomy list, system prompt, LoRA/eval parameters
utils.py                   inr(), yn(), parse_category(), grounded()
run_all.py                 runs steps 1-7; flags --skip-training --skip-eval
CHANGELOG.md               dated log of every change and run (keep updated each session)
sessions/                  exported OpenCode session JSON + human-readable session notes
requirements.txt           mlx-lm, pandas, numpy, scikit-learn, xgboost, huggingface_hub, pyarrow
README.md                  human quick start
ETB_LLM_Categoriser.ipynb  interactive notebook: inspect data, plots, metrics, optional inference
PARQUET_MIGRATION.md       notes on the Parquet-first data format and CSV fallbacks (gitignored)
PARQUET_PIPELINE_CHANGELOG_FOR_AGENT.md  agent handoff notes for the migration (gitignored)
project_plan_agent.md      this file (gitignored)
input_model/               PASTE BASE MODEL HERE (MLX format: config.json + *.safetensors + tokenizer)
  download_model.py        optional: fetches mlx-community/Qwen2.5-1.5B-Instruct-4bit
data_generation/generate_data.py    step 1 -> data/raw/customers.parquet (schema-validated, atomic write)
labelling/rules.py                  taxonomy rules + rationale facts  (EDIT TAXONOMY HERE)
labelling/label_data.py             step 2 -> data/labelled/labelled.parquet (+ CSV mirror)
dataset_prep/serialize.py           row -> text; target text builder
dataset_prep/build_dataset.py       step 3 -> data/mlx/*.jsonl and data/processed/*.parquet (+ CSV exports)
baseline/features.py                numeric feature matrix for XGBoost
baseline/xgb_baseline.py            step 4 -> trained_output/baseline/*
training/train_lora.py              step 5 -> trained_output/adapters/, trained_output/logs/train.log
evaluation/evaluate.py              step 6 -> trained_output/reports/*
evaluation/show_examples.py         step 7 prints thoughts + final text
inference/predict.py                classify one customer from JSON
data/{raw,labelled,processed,mlx}/  intermediate data (gitignored)
trained_output/{adapters,reports,baseline,logs}/   ALL OUTPUTS (gitignored)
```

### 2.2 Pipeline contract

```
step 1  python data_generation/generate_data.py    -> data/raw/customers.parquet (skips existing raw data; --force; --n/--seed)
step 2  python labelling/label_data.py             -> data/labelled/labelled.parquet (+ CSV mirror; reads raw Parquet, CSV fallback)
step 3  python dataset_prep/build_dataset.py       -> data/mlx/{train,valid,test}.jsonl, data/processed/{train,valid,test}.parquet (+ CSV exports)
step 4  python baseline/xgb_baseline.py            -> trained_output/baseline/{xgb_model.json,metrics.json,test_predictions.csv}
step 5  python training/train_lora.py              -> trained_output/adapters/adapters.safetensors (+ adapter_config.json)
step 6  python evaluation/evaluate.py              -> trained_output/reports/{metrics.json,eval_predictions.csv,classification_report.txt,confusion_matrix.csv}
step 7  python evaluation/show_examples.py --n 5
infer   python inference/predict.py [--json file.json]
```

Tabular stages use Parquet as the primary format; CSV files remain as compatibility mirrors for the XGBoost baseline and existing scripts. Parquet I/O needs `pyarrow`.

### 2.3 Data schema (`data/raw/customers.parquet`, with `customers.csv` mirror; real data must match)

| column | type | meaning |
|---|---|---|
| customer_id | str | unique id |
| tenure_months | int | months since card opened |
| cc_limit | int | credit limit |
| util_pct | int | utilisation % |
| spend_6m | int | card spend last 6 months |
| spend_trend_pct | int | spend trend vs prior period, % |
| n_txn_6m | int | transaction count, 6 months |
| top_merchants | str | pipe-separated, e.g. `Amazon\|Swiggy\|Indigo` (spend partners) |
| pay_behaviour | str | `full` / `partial` / `minimum` |
| repay_ratio_pct | int | share of bill repaid, % |
| autopay | bool | autopay enabled |
| has_savings | bool | has savings account with the bank |
| savings_avg_bal | int | average savings balance (0 if none) |
| salary_credit | bool | salary credited to the savings account |
| digital_share_pct | int | digital channel share of transactions, % |
| intl_share_pct | int | international spend share, % |
| cash_adv_6m | int | cash advance amount, 6 months |
| emi_active | bool | active EMI |
| dpd_12m | int | delinquency events in 12 months |

Derived by the pipeline: `category`, `facts` (`||`-joined), `prompt_text`, `target`.

### 2.4 Model I/O format

Training example (chat JSONL): system prompt (`config.SYSTEM_PROMPT`) + user = serialized record + assistant = target.

```
user:
Tenure: 54m | Limit: 2.0L | Util: 22%
Spend 6m: 2.5L (trend +8%) | Txns 6m: 91
Top merchants: Indigo, Amazon, Myntra
Payment: full, autopay yes, repay 100%
Savings a/c: yes, avg bal 85k, salary credit: yes
Digital share: 80% | Intl share: 5% | Cash adv 6m: 0 | EMI: no
Delinquency 12m: 0

assistant:
Thoughts: pays in full (repay 100%); spend 2.5L in 6m; utilisation 22%.
Category: Affluent Transactor
```

(Currency symbol in the real files is the rupee sign.) Output parsing: `utils.parse_category` returns the category or `INVALID`. `utils.grounded` checks every number cited in Thoughts also appears in the input.

### 2.5 Key parameters (`config.py`)

`SEED=42`, `N_CUSTOMERS=30000`, `ITERS=5250`, `BATCH=4`, `LORA_LAYERS=16`, `LEARNING_RATE=1e-4`, `MAX_SEQ=512`, `N_EVAL=200`, `MAX_NEW_TOKENS=120`. Default base model: `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (repo existence confirmed; the other mlx-community links in section 8 were not verified).

## 3. What needs to be done now

Ordered. Do not start a later task until the earlier one is `done-verified`.

| ID | Task | Status | Acceptance criteria |
|---|---|---|---|
| N-1 | On the Mac: create venv, `pip install -r requirements.txt`, confirm `import mlx_lm` works | done-verified | conda env `etb-llm` (python 3.12.16, arm64); `mlx-lm 0.32.2`, `mlx 0.32.4`, `xgboost 3.4.1`; `mx.metal.is_available()` True. Python 3.9 fallback env was removed |
| N-2 | Put base model in `input_model/` (paste folder or `python input_model/download_model.py`) | done-verified | `input_model/Qwen2.5-1.5B-Instruct-4bit/config.json` exists (839 MB); `config.find_model_path()` resolves it; load+generate smoke test passed |
| N-3 | Run steps 1-4 locally (`python run_all.py --skip-training --skip-eval`) | done-verified | exit 0; 30k rows; split 21000/4500/4500; XGBoost accuracy 0.999, macro-F1 0.999; all 6 class counts > 200. Needed `llvm-openmp` for XGBoost (see CHANGELOG) |
| N-4 | Run step 5 training | todo | `trained_output/adapters/adapters.safetensors` exists; validation loss decreases in `trained_output/logs/train.log`. If it errors on `--mask-prompt`, upgrade `mlx-lm` or use `--no-mask-prompt`. If out of memory: `--batch-size 2 --max-seq-length 384 --grad-checkpoint` |
| N-5 | Run steps 6-7 | todo | `trained_output/reports/metrics.json` exists; `invalid_outputs` near 0; `thoughts_grounded_pct` reported |
| N-6 | Record results in section 6 and fix any bug found in D-8..D-12, then re-mark them `done-verified` | todo | Section 6 filled in; statuses updated |
| N-7 | Decide taxonomy for real data (see open question Q-1) | blocked on user | Taxonomy agreed; `rules.py` and `config.CATEGORIES` updated together |
| N-8 | Replace synthetic data with real masked data at `data/raw/customers.csv` (schema in 2.3) | blocked on user | Schema validated; rerun steps 2-6 |

## 4. Future plan: branches

Branches are independent unless a dependency is stated. Pick based on results of N-5 and answers to the open questions. Each branch lists a trigger, steps, and an exit criterion.

### Branch A: Improve the current generative approach (default path)
- **Trigger:** N-5 shows valid outputs but weak rationales or class confusion.
- A1. Tune LoRA (`ITERS`, `LORA_LAYERS`, `LEARNING_RATE`); try 3B model (`mlx-community/Qwen2.5-3B-Instruct-4bit`).
- A2. Improve rationale quality: richer fact templates, or teacher-LLM-written rationales reviewed on a sample of about 50.
- A3. Add a no-fine-tune baseline: base model zero-shot on the same test rows.
- **Exit:** LLM macro-F1 within an agreed margin of XGBoost on real data, with grounded rationales.

### Branch B: Classification-head variant with calibrated probabilities
- **Trigger:** need thresholds / confidence for human review of uncertain customers; rationale text not essential.
- B1. Fine-tune a small encoder (e.g. DeBERTa-small or DistilBERT) with a classification head on `prompt_text`.
- B2. Calibrate (temperature scaling or isotonic) and report calibration error.
- B3. Optionally pair with a separate rationale generator.
- **Exit:** per-class probabilities with acceptable calibration on a held-out set.

### Branch C: Decision-model / "System One" direction
- **Context:** Jev (TypeSafe AI, early access since 2026-09-15) returns typed choices, scores, probabilities and confidence instead of text. Open "Jev-style" decision models exist (section 8).
- **Blocker:** Jev is a hosted API, so sending customer data to it likely breaches bank data policy (constraint C3). Do not test it with real data without compliance sign-off.
- C1. Evaluate open, locally runnable decision models on synthetic data only.
- C2. Compare against Branch B.
- **Exit:** a documented go / no-go.

### Branch D: Strengthen the tabular baselines
- **Trigger:** N-5 shows XGBoost clearly ahead.
- D1. Add TabPFN as a second baseline.
- D2. Add SHAP explanations for XGBoost as the compliant explainability path.
- D3. Use the LLM only as the narration layer on top of the tabular model's decision.
- **Exit:** baseline report with explainability output.

### Branch E: Taxonomy discovery from real data
- **Trigger:** categories remain undecided (Q-1).
- E1. Cluster real masked data (k-means / GMM / HDBSCAN), profile clusters, name them with business input.
- E2. Convert agreed clusters into rules or into labels for supervised training.
- E3. Stability check across time windows.
- **Exit:** signed-off taxonomy feeding `labelling/rules.py`.

### Branch F: Data and generation realism
- F1. Replace the rule-based generator with a learned tabular generator (e.g. GReaT) trained on real masked data, for sharing safe synthetic samples.
- F2. Add label noise and class overlap so synthetic metrics are less trivially high.
- **Exit:** synthetic set whose baseline accuracy is plausibly below 100%.

### Branch G: Productionisation and governance (only after A, B or D is chosen)
- G1. Model documentation, validation plan, drift monitoring, versioned adapters.
- G2. Human-in-the-loop review of low-confidence or `INVALID` outputs.
- G3. Align with the bank's model-risk-management policy; confirm what the generated text may be used for.
- **Exit:** governance checklist signed off.

### Suggested branch order
`N-1..N-6` then `A` (or `D` if XGBoost dominates), then `E` once real data and business input are available, then `B` or `C` if probabilities are needed, then `G`.

## 5. Decisions log

| ID | Decision | Reason |
|---|---|---|
| DEC-1 | LoRA fine-tune of a small LLM, not full fine-tune | fits 16GB; adapters are small |
| DEC-2 | MLX instead of PyTorch/CUDA | Apple Silicon; built-in LoRA; 4-bit support |
| DEC-3 | Default model Qwen2.5-1.5B-Instruct 4-bit | Apache-2.0, follows format after LoRA, fits memory |
| DEC-4 | Keep XGBoost as mandatory benchmark | tabular data; see L2 |
| DEC-5 | Rules-generated labels and rationales for the prototype | no real labels yet |
| DEC-6 | Project is a zip of per-step .py files with `input_model/` and `trained_output/` | user request |

## 6. Results log (fill in; append newest at the bottom)

| date | step | command | key result | notes |
|---|---|---|---|---|
| 2026-11-20 | 1-4 | `python run_all.py --skip-training --skip-eval` (Linux sandbox) | all steps ran; XGBoost about 0.998 accuracy on synthetic | MLX steps not run |
| 2026-11-20 | N-1 | `conda create -n etb-llm python=3.12 -y && pip install -r requirements.txt` (M2 Mac) | python 3.12.16; `mlx-lm 0.32.2`, `mlx 0.32.4`, `xgboost 3.4.1`; Metal available; `--mask-prompt` and `--grad-checkpoint` present | conda at `~/miniconda3` (not on PATH in non-interactive shells); earlier 3.9 `.venv` deleted |
| 2026-11-20 | N-2 | `python input_model/download_model.py` | downloaded `Qwen2.5-1.5B-Instruct-4bit` (839 MB, 11 files) into `input_model/` | load+generate smoke test passed; base-model output before fine-tuning is expected to be off-format |
| 2026-11-20 | N-3 | `python run_all.py --skip-training --skip-eval` (M2 Mac, conda `etb-llm`) | steps 1-4 exit 0; 6000 rows; split 4200/900/900; XGBoost accuracy 0.9978, macro-F1 0.9976 | needed `llvm-openmp` from conda-forge for XGBoost; no pandas 3 / sklearn 1.9 breaks |
| 2026-12-08 | merge | not run | reviewed Parquet generator, notebook, and migration docs merged | no data regenerated; no training or evaluation run |
| 2026-12-08 | cleanup | `rm` on generated data files | `data/` cleared; only `.gitkeep` files remain | baseline artefacts kept but now stale |
| 2026-12-08 | 1-4 (30k) | `python run_all.py --skip-training --skip-eval` (M2 Mac, conda `etb-llm`) | steps 1-4 exit 0; 30k rows; split 21000/4500/4500; XGBoost accuracy 0.999, macro-F1 0.999 | 30k config; ~2.5 hr training at 5250 iters |

## 7. Rules for any agent working on this project

0. Terse mode: minimum possible output tokens. No preamble, no restating, no summaries of unchanged state. Short tables/bullets only. Do not run training (step 5) or evaluation (steps 6-7) unless explicitly asked.
0a. No LaTeX (`$...$`, `\frac`, `\text`): the client does not render it. Write math as plain text/Unicode (e.g. `Accuracy = Σ C[i][i] / Σ C[i][j]`).

1. Keep real customer data local. No uploading to hosted LLMs, APIs, or notebooks outside approved infrastructure.
2. Do not claim a metric you did not compute. Report invalid outputs and grounding rate alongside accuracy.
3. When changing the taxonomy, update `labelling/rules.py` and `config.CATEGORIES` together, then rerun steps 2-6.
4. Do not overwrite `data/raw/customers.csv` if it holds real data (the generator already skips existing files).
5. Describe "Thoughts" as learned explanations, never as the model's true reasoning.
6. Keep one script per step and keep paths in `config.py`.
7. After every session update sections 2, 3 and 6, bump `last_updated`, and add one new dated entry to `CHANGELOG.md` per completed work step: patch versions (`v1.0.0` -> `v1.0.1` -> ...). Three minor steps, or one major step, start a new minor line (`v1.1.0`). Do not rewrite earlier entries.

## 8. Reference notes (from web search on 2026-11-20 unless marked)

- TabLLM: serializes rows to text and fine-tunes an LLM. Code: github.com/clinicalml/TabLLM.
- TableLoRA: LoRA variant for table inputs (arXiv 2503.04396).
- GReaT: LLM-based realistic tabular data generation (arXiv 2210.06280).
- Schema-1 "Data Language Model": 140M-parameter model reading raw cell values (arXiv 2605.06290). Very recent preprint.
- Microsoft Industrial Foundation Models: github.com/microsoft/Industrial-Foundation-Models (arXiv 2310.07338).
- Retrieval-augmented tabular in-context learning (arXiv 2502.03147): text-represented LLM approaches still lag well-tuned numeric models.
- Jev / decision models: TypeSafe AI announcement (2026-09-15); Simon Willison post (simonwillison.net/2026/Sep/21/jev/); Amplitude analysis (amplitude.com/blog/jev-analysis); benchmarking paper arXiv 2610.11978; open decision-model comparison on Towards Data Science.
- Not verified in search (from model knowledge only): TabPFN, TabuLa-8B, CARTE, TP-BERTa. Verify before relying on them.
- Candidate MLX models (only the first was confirmed to exist; the rest follow the mlx-community naming pattern, check each link resolves):
  - `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (default)
  - `mlx-community/Llama-3.2-1B-Instruct-4bit`
  - `mlx-community/Qwen2.5-3B-Instruct-4bit`
  - `mlx-community/Llama-3.2-3B-Instruct-4bit` (Llama licence acceptance required)
- A search for a model called "Clef" found nothing relevant. CLEF is normally an evaluation forum, not a model. Ask the user what they meant (Q-3).

### 8.1 Model shortlist (researched 2026-11-20, NOT tested)

All MLX 4-bit; all architectures supported by `mlx-lm 0.32.2`; `mlx_lm.lora` auto-detects linear layers, so the Qwen3.5 hybrid is adaptable. Scores are self-reported on the model cards.

| model | weights | MMLU-Pro | IFEval | notes |
|---|---|---|---|---|
| Qwen3.5-4B-4bit | 3.03 GB | 79.1 | 89.8 | best in class; vision tower; thinking ON by default; Apache-2.0 |
| Qwen3-4B-Instruct-2507-4bit | 2.26 GB | 69.6 | 83.4 | plain text arch, no thinking mode, lowest risk; Apache-2.0 |
| Granite-4.1-3B-4bit | 2.13 GB | 49.8 | 82.3 | IBM, tuned for instruction following/classification; Apache-2.0 |
| Ministral-3-3B-Instruct-2512-4bit | 2.75 GB | n/a | n/a | Dec 2025, 256k ctx, Apache-2.0 |
| Gemma-3-4B-it-QAT-4bit | ~2.5 GB | n/a | n/a | gated licence; system-role handling to check |
| Qwen3.5-0.8B-4bit | 0.63 GB | 29.7 | 52.1 | too weak — rejected |
| Qwen3.5-2B | n/a | 55.3 | 61.2 | weaker than Qwen3-4B-2507 — rejected |

Preferred upgrade: **Qwen3-4B-Instruct-2507-4bit** (safe) or **Qwen3.5-4B** (higher ceiling, needs `enable_thinking=False`). Base-model choice mainly affects format adherence and rationale quality; XGBoost is still expected to win on accuracy (L2).

## 9. Open questions for the user

- Q-1: What should the final categories represent (cross-sell segments, risk segments, engagement, lifecycle)? Who consumes the output?
- Q-2: Is real masked data available on this machine, and what fields does it actually contain versus the schema in 2.3?
- Q-3: What was meant by "Clef"? Where was it mentioned?
- Q-4: Is a readable rationale a requirement, or are calibrated probabilities sufficient (decides Branch A versus B)?
- Q-5: Is there compliance clearance to use any hosted decision-model API (Branch C)? Default assumption: no.

## 10. Agent-specific notes

- `PARQUET_MIGRATION.md` and `PARQUET_PIPELINE_CHANGELOG_FOR_AGENT.md` are gitignored; they contain migration design and handoff details.
- This file (`project_plan_agent.md`) is also gitignored. The public `project_plan.md` is a brief summary.
- When updating, sync both files: keep the public one concise, this one detailed.
- The `sessions/` folder contains exported OpenCode sessions; gitignored.
- Generator validation: import-time check ensures all `PROFILES[*]["merchant"]` keys exist in `MERCHANTS`.
- Generator safety: `--force` required to overwrite; also preserves existing CSV to avoid shadowing real data.
- Training memory: 30k at batch 4, seq 512 ≈ 7 GB on M2 16GB. If OOM, drop to `--batch-size 2 --grad-checkpoint`.