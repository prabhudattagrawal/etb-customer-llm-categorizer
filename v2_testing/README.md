# ETB Credit Card Categorization — Colab QLoRA Testing

This folder contains the **Transformers/PEFT QLoRA backend** for running Qwen model fine-tuning on Google Colab (free T4 GPU). The local MLX workflow (Apple Silicon) is in the parent repository.

## When to use this

- You want to test **Qwen2.5 1.5B** or **Qwen3 1.5B** (larger than the local 0.6B)
- You have access to Google Colab with GPU runtime
- You want to compare Colab QLoRA results vs. local MLX LoRA results

## Quick Start on Colab

### 1. Open a new Colab notebook and run setup

```python
# Clone the repository
!git clone https://github.com/prabhudattagrawal/etb-customer-llm-categorizer.git
%cd etb-customer-llm-categorizer

# Install Colab requirements (uses Colab's preinstalled CUDA PyTorch)
!pip install -r v2_testing/requirements-colab.txt

# Verify GPU
!nvidia-smi
```

### 2. Prepare data (run locally first, then upload; or generate in Colab)

**Option A: Generate data locally, upload `data/` and `trained_output/baseline/` to Colab**

```bash
# Local machine
cd etb_llm_project
python data_generation/generate_data.py --n 6000 --seed 1907
python labelling/label_data.py
python dataset_prep/build_dataset.py
python baseline/xgb_baseline.py
# Upload data/ and trained_output/baseline/ to Colab
```

**Option B: Generate data in Colab (slower but self-contained)**

```python
import sys, os
sys.path.insert(0, '/content/etb-customer-llm-categorizer')
os.chdir('/content/etb-customer-llm-categorizer')

# Run data stages
%cd v2_testing
!python ../data_generation/generate_data.py --n 6000 --seed 1907 --force
!python ../labelling/label_data.py
!python ../dataset_prep/build_dataset.py
!python ../baseline/xgb_baseline.py
```

### 3. Download the base model

```python
# In Colab, download Qwen2.5 1.5B (recommended) or Qwen3 1.5B
!python v2_testing/input_model/download_model.py --repo Qwen/Qwen2.5-1.5B-Instruct
# Or for Qwen3:
# !python v2_testing/input_model/download_model.py --repo Qwen/Qwen3-1.5B-Instruct
```

### 4. Train the QLoRA adapter

```python
import os
os.chdir('/content/etb-customer-llm-categorizer/v2_testing')

# Set environment variables for training
os.environ['ETB_ITERS'] = '2100'
os.environ['ETB_BATCH'] = '4'      # Reduce to 2 if OOM
os.environ['ETB_LORA_LAYERS'] = '16'
os.environ['ETB_LEARNING_RATE'] = '1e-4'
os.environ['ETB_MAX_SEQ'] = '512'   # Reduce to 384 if OOM
os.environ['ETB_N_EVAL'] = '200'

# Train
!python training/train_qlora.py \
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

Expected: ~20-30 minutes on T4 GPU for 2,100 iterations.

### 5. Evaluate the adapter

```python
!python evaluation/evaluate_qlora.py \
  --model-id Qwen/Qwen2.5-1.5B-Instruct \
  --n 200 \
  --adapter-path /content/etb-customer-llm-categorizer/trained_output/model_runs/qwen25_1_5b/adapters \
  --output-dir /content/etb-customer-llm-categorizer/trained_output/model_runs/qwen25_1_5b/reports
```

### 6. (Optional) Sync results to Google Drive

```python
from google.colab import auth
auth.authenticate_user()

from v2_testing.colab_drive import sync_project_outputs
from pathlib import Path

sync_project_outputs(
    project_root=Path('/content/etb-customer-llm-categorizer'),
    drive_folder_id='YOUR_GOOGLE_DRIVE_FOLDER_ID',  # Get from Drive URL
    include_customer_data=False,
)
```

## File Structure

```
v2_testing/
├── README.md                    # This file
├── requirements-colab.txt       # Colab dependencies
├── colab_drive.py               # Google Drive sync utilities
├── training/
│   ├── train_qlora.py           # QLoRA training script
│   └── qlora_utils.py           # Shared data/model helpers
├── evaluation/
│   └── evaluate_qlora.py        # QLoRA evaluation script
├── input_model/
│   └── download_model.py        # Download Hugging Face models
└── config/
    └── config.py                # Colab-specific configuration
```

## Model Recommendations

| Model | HF ID | Expected Accuracy | VRAM (4-bit) |
|-------|-------|-------------------|--------------|
| Qwen2.5 1.5B Instruct | `Qwen/Qwen2.5-1.5B-Instruct` | ~85-90% | ~5 GB |
| Qwen3 1.5B Instruct | `Qwen/Qwen3-1.5B-Instruct` | ~85-90% | ~5 GB |
| Qwen2.5 3B Instruct | `Qwen/Qwen2.5-3B-Instruct` | ~90-93% | ~8 GB (may OOM) |

For free Colab T4 (16 GB VRAM): **Qwen2.5 1.5B** or **Qwen3 1.5B** with batch 4, seq 512, grad checkpoint.

## Comparing with Local MLX Results

After both runs complete:

- Local (MLX): `trained_output/model_runs/qwen3_0_6b/reports/metrics.json`
- Colab (QLoRA): `trained_output/model_runs/qwen25_1_5b/reports/metrics.json`

Both use the **same test split** and **same N_EVAL** (deterministic sample), so metrics are directly comparable.

## Troubleshooting

| Error | Fix |
|-------|-----|
| `CUDA out of memory` | Reduce `ETB_BATCH` to 2, `ETB_MAX_SEQ` to 384, ensure `--grad-checkpoint` |
| `bitsandbytes not found` | `pip install bitsandbytes>=0.45` (Colab has it preinstalled) |
| `No model found` | Run `download_model.py` first, check `input_model/` folder name |
| `test.parquet missing` | Run data preparation stages (generate → label → split → baseline) |

## Notes

- The Colab workflow uses **Hugging Face Transformers + PEFT + bitsandbytes (QLoRA)**
- The local workflow uses **MLX-LM LoRA** (Apple Silicon only)
- Both produce the same output format: `Thoughts: ... Category: ...`
- Adapter format differs: MLX uses `adapters.safetensors`; QLoRA uses PEFT `adapter_model.safetensors`
- This `v2_testing` folder is self-contained; copy it to any Colab environment