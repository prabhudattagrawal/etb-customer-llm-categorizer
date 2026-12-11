"""Shared data and model helpers for the Transformers/PEFT QLoRA backend."""
import json
from pathlib import Path


def load_chat_rows(path: Path):
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"{path}:{line_number}: expected a non-empty messages list")
            yield messages


def tokenize_chat(messages, tokenizer, max_seq_length: int):
    if max_seq_length < 2:
        raise ValueError("max_seq_length must be at least 2")
    if messages[-1].get("role") != "assistant":
        raise ValueError("the final chat message must have the assistant role")

    prompt_ids = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=True,
        add_generation_prompt=True,
    )
    full_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
    )
    prompt_ids = list(prompt_ids)
    full_ids = list(full_ids)

    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("chat template output does not preserve the prompt as a prefix")

    answer_ids = full_ids[len(prompt_ids):]
    if not answer_ids:
        raise ValueError("the assistant response produced no target tokens")
    if len(answer_ids) >= max_seq_length:
        input_ids = answer_ids[:max_seq_length]
        prompt_length = 0
    else:
        prompt_ids = prompt_ids[-(max_seq_length - len(answer_ids)):]
        input_ids = prompt_ids + answer_ids
        prompt_length = len(prompt_ids)

    return {
        "input_ids": input_ids,
        "labels": [-100] * prompt_length + input_ids[prompt_length:],
    }


def load_4bit_model(model_id: str, adapter_path=None, model_path=None):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires a CUDA GPU. In Colab, select Runtime > Change runtime type > T4 GPU.")

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model_source = str(model_path) if model_path is not None else model_id
    tokenizer = AutoTokenizer.from_pretrained(model_source)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError(f"Tokenizer for {model_id} has neither a padding token nor an EOS token.")
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_source,
        quantization_config=quantization_config,
        torch_dtype=compute_dtype,
        device_map="auto",
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    model.eval()
    return model, tokenizer
