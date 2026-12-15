# ETB Credit Card Customer Categorisation

A synthetic benchmark for categorising existing-to-bank (ETB) credit-card
customers from account and payment behaviour. The project compares an
interpretable XGBoost baseline with a fine-tuned Qwen3 0.6B language model, and
demonstrates inference paths that keep the category decision in XGBoost.

All records and labels are synthetic. Labels are assigned by rules over the
same features supplied to the models, so strong scores measure reproduction of
those rules—not real-world credit-risk performance.

## Start here

- **ETB (existing-to-bank):** a customer who already has a relationship with
  the bank.
- **Category:** one of six behaviour groups assigned by ordered rules.
- **Rationale:** a short explanation citing facts from the customer record.
- **Baseline:** a structured-data model used as a point of comparison.

The core question is whether a small fine-tuned language model can return the
required category and a concise, fact-grounded rationale, compared with a
tabular classifier. Since the labels come from rules over the model inputs,
this is a pipeline and method benchmark, not evidence that the categories
predict actual defaults or losses.

## The workflow

| Part | Purpose | Main output |
|---|---|---|
| **A** | Configure local paths, stages, and model run | Notebook controls |
| **B** | Load and inspect synthetic customer records | Schema and data checks |
| **C** | Apply ordered category rules | Labels and factual snippets |
| **D** | Serialize examples and create stratified splits | Parquet and chat JSONL |
| **E** | Establish the structured-data benchmark | XGBoost metrics |
| **F** | Optionally fine-tune Qwen3 0.6B | LoRA adapter and evaluation |
| **G** | Compare results on shared held-out rows | Metrics and error analysis |
| **H–J** | Inspect examples and inference alternatives | Narration and hybrid output |
| **K** | Summarise results and limitations | Findings and next steps |

**Flow:** synthetic customer data → ordered rule labels → train/validation/test
splits → XGBoost baseline and Qwen3 fine-tuning → held-out evaluation →
inference demonstrations.

The canonical notebook is [`ETB_LLM_Categoriser.ipynb`](ETB_LLM_Categoriser.ipynb).
The earlier notebook is archived under `bin/` and is excluded from Git.

## Run the notebook

The notebook is the main control surface. It can inspect existing artifacts
without rerunning data generation or training.

1. Create the environment and install dependencies (Python 3.12 is recommended;
   MLX requires Apple Silicon):

   ```bash
   conda create -n etb-llm python=3.12 -y
   conda activate etb-llm
   pip install -r requirements.txt
   ```

2. Open `ETB_LLM_Categoriser.ipynb` in JupyterLab or VS Code and select the
   `etb-llm` kernel.
3. Run the setup cells at the beginning, then review **Part A — Control panel**.
4. Set the desired `RUN_*` switches and run the settings and stage cells.
   Generation preserves existing raw data unless regeneration is explicitly
   enabled.
5. Continue through the notebook to inspect the tables, plots, model reports,
   and inference examples.

Fine-tuning and evaluation are opt-in. The Part F.1 cell only starts them when
`RUN_FINE_TUNING=True`; leave it disabled to inspect saved artifacts without
overwriting them.

### Run everything in one shot

With the control panel set to run all stages and `RUN_FINE_TUNING=True`, the whole
pipeline (data → labels → splits → XGBoost → LoRA training → evaluation → LoRA
inspection notebook) executes with one command:

```bash
cd /path/to/etb_llm_project
/opt/anaconda3/envs/etb-llm/bin/python -m nbconvert \
  --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=14400 \
  --ExecutePreprocessor.kernel_name=etb-llm \
  ETB_LLM_Categoriser.ipynb
```

The notebook ends by executing `ETB_LoRA_Inspection.ipynb` when
`RUN_LORA_INSPECTION=True`; its figures read `trained_output/model_runs/qwen3_0_6b`
directly, so no run key needs editing. If the base model folder is missing, the
notebook downloads `mlx-community/Qwen3-0.6B-4bit` first. Expect roughly
1.5–2 hours on an M2.

## Run stages from the command line

Install the environment and select stages as needed:

```bash
python data_generation/generate_data.py
python labelling/label_data.py
python dataset_prep/build_dataset.py
python baseline/xgb_baseline.py
python training/train_lora.py
python evaluation/evaluate.py
python evaluation/show_examples.py --n 5
python inference/predict.py
```

The notebook can launch the data stages and streams their logs. Running the
individual scripts by hand is supported, and the training, evaluation, and
inference scripts default to the `qwen3_0_6b` run folder under
`trained_output/model_runs/`.

The pipeline's default scale is 6,000 customers. Training uses Qwen3 0.6B with
MLX on Apple Silicon; batch 2, sequence length 384 and gradient checkpointing are
the low-memory defaults chosen by the notebook's control panel.

## Colab QLoRA backend

A CUDA backend trains the same task with Transformers, PEFT, and bitsandbytes on
a free Colab T4, for models larger than the local 0.6B. The processed dataset
ships with the repository and evaluation refits the XGBoost baseline in-process,
so a fresh clone runs end-to-end. Setup, commands, and troubleshooting are in
[`docs/colab-qlora.md`](docs/colab-qlora.md). The Qwen2.5 1.5B results and
adapter inspection are in
[`Qwen25_Comparison.ipynb`](Qwen25_Comparison.ipynb).

## Inference options

For the production-style examples, XGBoost decides the category. A deterministic
narration layer creates a rationale, or a hybrid path can request LLM rationale
assistance for low-confidence predictions.

| Component | Category decision | Rationale |
|---|---|---|
| `NarrationLayer` | XGBoost | Deterministic, rule-grounded text |
| `HybridPredictor` | XGBoost | LLM fallback below the confidence threshold |
| Fine-tuned LLM path | LLM | Model generates category and rationale |

These are demonstration paths for a synthetic task, not a validated lending
system.

## Repository map

| Path | Purpose |
|---|---|
| `ETB_LLM_Categoriser.ipynb` | Main interactive notebook and analysis |
| `ETB_LoRA_Inspection.ipynb` | Six adapter views for the run the categoriser wrote |
| `Qwen25_Comparison.ipynb` | Qwen2.5 1.5B Colab results and adapter inspection |
| `visualization/` | Shared chart theme, run discovery, figures, and headless report |
| `config.py` | Shared paths, categories, prompts, and run settings |
| `data_generation/` | Synthetic customer feature generator |
| `labelling/` | Ordered category rules and label script |
| `dataset_prep/` | Dataset serialization and split creation |
| `baseline/` | XGBoost features and benchmark |
| `training/` | MLX LoRA trainer and the Colab QLoRA trainer |
| `evaluation/` | Metrics, reports, plotting helpers, and QLoRA evaluation |
| `inference/` | XGBoost narration, hybrid, and single-record paths |
| `scripts/` | Colab Drive sync helper |
| `docs/` | Images and the Colab QLoRA guide |
| `data/` | Tracked Parquet/JSONL dataset; CSV mirrors stay local |
| `input_model/` | Downloaded base model (gitignored) |
| `trained_output/` | Local adapters, reports, models, and logs (gitignored) |
| `tests/` | Unit tests for project components |

CSV mirrors, model weights, training outputs, session exports, Jupyter
checkpoints, logs, and archived notebooks are excluded by `.gitignore`. The
Parquet and JSONL data payloads are tracked so a clone reproduces the benchmark.
The small `README.md` files under `input_model/` and `trained_output/` explain
those local artifact folders.

## Data and model safety

- Use synthetic or appropriately masked data only, on approved machines.
- Do not commit customer data, model weights, adapters, or credentials.
- The generator does not overwrite an existing raw dataset unless forced.
- Keep category names aligned between `config.py` and `labelling/rules.py`.
- Inspect the rules and feature definitions before interpreting benchmark
  results as anything beyond rule reproduction.

## Limitations

- Categories are generated by rules over the same synthetic features supplied
  to the models; benchmark scores can therefore be inflated.
- Synthetic data do not establish performance on real customers or real credit
  outcomes.
- Generated rationales are not necessarily faithful explanations of the
  model's internal decision. Numeric grounding checks only whether cited
  numbers appear in the input.
- Hardware, library versions, and the provenance reported in Part K can affect
  reproducibility.

## Acknowledgements

### OpenAI ChatGPT

Used through the OpenCode coding agent to help revise the research notebook and
project documentation; add implementation-matched equations and explanations;
adjust notebook chart formatting; inspect the benchmark repository's DPD and
transaction-timing approach; and review `.gitignore` coverage. Changes were
reviewed and validated in the working project. The author remains responsible
for the implementation, data, model runs, and interpretation.

### AI tool reference

- OpenAI. (2026). *ChatGPT* [Large language model], accessed through OpenCode.
  https://openai.com/chatgpt/

### Model and platform acknowledgements

- Hugging Face, Inc. — Transformers ecosystem and model distribution platform.
  https://huggingface.co/
- Qwen team, Alibaba Cloud — Qwen3 0.6B base language model used in this
  project. https://huggingface.co/Qwen/Qwen3-0.6B

## Open-source license

This project is released under the MIT License; see [`LICENSE`](LICENSE).
The license applies to this repository's original code and documentation, not
to third-party models or dependencies. The Qwen3 0.6B model and other external
components remain subject to their own licenses and terms.

## Data disclaimer

All customer records and category labels are synthetic. They do not represent
actual customers, institutions, or credit decisions. Results are conditional
on the project's assumptions and should not be generalised without independent
validation.
