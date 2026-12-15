"""Step 5: QLoRA fine-tuning with Transformers/PEFT on a CUDA GPU."""
import argparse
import sys
from pathlib import Path

# Make the project root and this folder importable without installing the package.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

import colab_qlora_config as config
from colab_qlora_utils import load_4bit_model, load_chat_rows, tokenize_chat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True, help="Hugging Face model ID")
    parser.add_argument("--model-path", type=Path, help="local Hugging Face snapshot directory")
    parser.add_argument("--iters", type=int, default=config.ITERS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH)
    parser.add_argument("--num-layers", type=int, default=config.LORA_LAYERS)
    parser.add_argument("--learning-rate", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--max-seq-length", type=int, default=config.MAX_SEQ)
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--log-path", type=Path, required=True)
    parser.add_argument("--grad-checkpoint", action="store_true")
    args = parser.parse_args()

    if args.iters <= 0 or args.batch_size <= 0 or args.num_layers <= 0:
        raise ValueError("iters, batch-size, and num-layers must be positive")
    if args.learning_rate <= 0:
        raise ValueError("learning-rate must be positive")

    train_path = config.MLX_DIR / "train.jsonl"
    if not train_path.is_file():
        raise FileNotFoundError(f"{train_path} is missing; run Part A data preparation first.")

    import torch
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainerCallback, TrainingArguments

    rows = list(load_chat_rows(train_path))
    model, tokenizer = load_4bit_model(args.model_id, model_path=args.model_path)
    layer_count = getattr(model.config, "num_hidden_layers", None)
    if not isinstance(layer_count, int) or args.num_layers > layer_count:
        raise ValueError(
            f"num-layers ({args.num_layers}) must not exceed the model's hidden layer count ({layer_count})."
        )
    model.config.use_cache = False
    gradient_checkpointing_kwargs = {"use_reentrant": False} if args.grad_checkpoint else None
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=args.grad_checkpoint,
        gradient_checkpointing_kwargs=gradient_checkpointing_kwargs,
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            layers_to_transform=list(range(layer_count - args.num_layers, layer_count)),
            layers_pattern="layers",
        ),
    )

    class ChatDataset(torch.utils.data.Dataset):
        def __init__(self, examples):
            self.examples = [
                tokenize_chat(messages, tokenizer, args.max_seq_length)
                for messages in examples
            ]

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, index):
            return self.examples[index]

    class ChatCollator:
        def __call__(self, examples):
            max_length = max(len(row["input_ids"]) for row in examples)
            max_length = (max_length + 7) // 8 * 8
            input_ids = torch.full(
                (len(examples), max_length),
                tokenizer.pad_token_id,
                dtype=torch.long,
            )
            labels = torch.full((len(examples), max_length), -100, dtype=torch.long)
            attention_mask = torch.zeros((len(examples), max_length), dtype=torch.long)
            for index, row in enumerate(examples):
                length = len(row["input_ids"])
                input_ids[index, :length] = torch.tensor(row["input_ids"], dtype=torch.long)
                labels[index, :length] = torch.tensor(row["labels"], dtype=torch.long)
                attention_mask[index, :length] = 1
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }

    class ProgressAndLogCallback(TrainerCallback):
        def on_log(self, training_args, state, control, logs=None, **kwargs):
            logs = logs or {}
            loss = logs.get("loss")
            if loss is not None:
                line = f"Iter {state.global_step}/{args.iters} - loss {loss}"
                print(line, flush=True)
                with args.log_path.open("a", encoding="utf-8") as log_file:
                    log_file.write(line + "\n")

    args.adapter_path.mkdir(parents=True, exist_ok=True)
    args.log_path.parent.mkdir(parents=True, exist_ok=True)
    args.log_path.write_text("", encoding="utf-8")
    checkpoint_dir = args.adapter_path / "checkpoints"
    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        max_steps=args.iters,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        logging_strategy="steps",
        logging_steps=min(10, args.iters),
        save_strategy="steps",
        save_steps=min(200, args.iters),
        save_total_limit=2,
        report_to="none",
        disable_tqdm=True,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=args.grad_checkpoint,
        gradient_checkpointing_kwargs=gradient_checkpointing_kwargs,
        optim="paged_adamw_8bit",
        dataloader_pin_memory=True,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ChatDataset(rows),
        data_collator=ChatCollator(),
        callbacks=[ProgressAndLogCallback()],
    )
    print(f"Training {args.model_id} on {len(rows):,} chat examples for {args.iters:,} steps.")
    trainer.train()
    trainer.save_model(str(args.adapter_path))
    tokenizer.save_pretrained(args.adapter_path)
    print(f"Done. QLoRA adapter saved in {args.adapter_path}")


if __name__ == "__main__":
    main()