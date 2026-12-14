# Colab Run Commands (Copy-Paste Ready)

## 1. Setup — run this first

```python
# Clone and install
!git clone https://github.com/prabhudattagrawal/etb-customer-llm-categorizer.git
%cd /content/etb-customer-llm-categorizer
!pip install -r v2_testing/requirements-colab.txt

# Verify GPU
!nvidia-smi
```

## 2. Download base model — run this second

```python
# Download Qwen2.5 1.5B Instruct (recommended for T4)
!python v2_testing/input_model/download_model.py --repo Qwen/Qwen2.5-1.5B-Instruct

# Or Qwen3 1.5B Instruct:
# !python v2_testing/input_model/download_model.py --repo Qwen/Qwen3-1.5B-Instruct
```

## 3. Train QLoRA adapter — run this third

```python
import os
os.makedirs('/content/etb-customer-llm-categorizer/trained_output/model_runs/qwen25_1_5b/adapters', exist_ok=True)
os.makedirs('/content/etb-customer-llm-categorizer/trained_output/model_runs/qwen25_1_5b/logs', exist_ok=True)

# Set training config
os.environ['ETB_ITERS'] = '2100'
os.environ['ETB_BATCH'] = '4'
os.environ['ETB_LORA_LAYERS'] = '16'
os.environ['ETB_LEARNING_RATE'] = '1e-4'
os.environ['ETB_MAX_SEQ'] = '512'
os.environ['ETB_N_EVAL'] = '200'

# Train
!python v2_testing/training/train_qlora.py \
  --model-id Qwen/Qwen2.5-1.5B-Instruct \
  --iters 2100 \
  --batch-size 4 \
  --num-layers 16 \
  --learning-rate 1e-4 \
  --max-seq-length 512 \
  --adapter-path /content/etb-customer-llm-categorizer/trained_output/model_runs/qwen25_1_5b/adapters \
  --log-path /content/etb-customer-llm-categorizer/trained_output/model_runs/qwen25_1_5b/logs/train.log \
  --grad-checkpoint
```

## 4. Evaluate — run this fourth

```python
os.makedirs('/content/etb-customer-llm-categorizer/trained_output/model_runs/qwen25_1_5b/reports', exist_ok=True)

!python v2_testing/evaluation/evaluate_qlora.py \
  --model-id Qwen/Qwen2.5-1.5B-Instruct \
  --n 200 \
  --adapter-path /content/etb-customer-llm-categorizer/trained_output/model_runs/qwen25_1_5b/adapters \
  --output-dir /content/etb-customer-llm-categorizer/trained_output/model_runs/qwen25_1_5b/reports
```

## 5. View results

```python
import json
with open('/content/etb-customer-llm-categorizer/trained_output/model_runs/qwen25_1_5b/reports/metrics.json') as f:
    print(json.dumps(json.load(f), indent=2))
```

## If you get OOM (CUDA out of memory):

```python
# Reduce batch and sequence length
os.environ['ETB_BATCH'] = '2'
os.environ['ETB_MAX_SEQ'] = '384'

# Re-run training with --grad-checkpoint (already included above)
```

## Key paths in Colab

| Component | Colab Path |
|-----------|------------|
| Project root | `/content/etb-customer-llm-categorizer/` |
| Data (pre-copied) | `/content/etb-customer-llm-categorizer/v2_testing/data/` |
| Base model | `/content/etb-customer-llm-categorizer/v2_testing/input_model/Qwen2.5-1.5B-Instruct/` |
| Adapter output | `/content/etb-customer-llm-categorizer/trained_output/model_runs/qwen25_1_5b/adapters/` |
| Reports | `/content/etb-customer-llm-categorizer/trained_output/model_runs/qwen25_1_5b/reports/` |

## Common fixes

| Error | Fix |
|-------|-----|
| `FileNotFoundError: test.parquet` | Data is at `v2_testing/data/processed/test.parquet` — config handles this |
| `No model found` | Run `download_model.py` first; check folder name in `input_model/` |
| `CUDA out of memory` | Use `ETB_BATCH=2`, `ETB_MAX_SEQ=384`, keep `--grad-checkpoint` |
| `bitsandbytes not found` | Colab has it preinstalled; if not: `!pip install bitsandbytes>=0.45` |
| `config has no attribute 'ITERS'` | Fixed — scripts now import `etb_config` explicitly |