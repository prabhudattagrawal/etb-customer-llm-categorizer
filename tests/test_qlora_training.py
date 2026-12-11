import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import config
from training import train_qlora


class TokenizerStub:
    pad_token_id = 0

    def apply_chat_template(self, _messages, tokenize, add_generation_prompt):
        return [1, 2] if add_generation_prompt else [1, 2, 3]

    def save_pretrained(self, _path):
        pass


class ModelStub:
    def __init__(self):
        self.config = types.SimpleNamespace(num_hidden_layers=2, use_cache=True)


class TrainerStub:
    def __init__(self, **kwargs):
        self.args = kwargs["args"]

    def train(self):
        pass

    def save_model(self, _path):
        pass


class QloraGradientCheckpointingTests(unittest.TestCase):
    def test_non_reentrant_checkpointing_is_used_for_peft_and_trainer(self):
        calls = {}
        model = ModelStub()

        def prepare_model(model_to_prepare, **kwargs):
            calls["prepare_model"] = kwargs
            return model_to_prepare

        def get_peft_model(model_to_wrap, _config):
            return model_to_wrap

        class TrainingArgumentsStub:
            def __init__(self, **kwargs):
                calls["training_arguments"] = kwargs

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "train.jsonl").write_text(
                json.dumps({"messages": [{"role": "user"}, {"role": "assistant"}]}) + "\n",
                encoding="utf-8",
            )
            torch_stub = types.ModuleType("torch")
            torch_stub.cuda = types.SimpleNamespace(is_bf16_supported=lambda: False)
            torch_stub.utils = types.SimpleNamespace(data=types.SimpleNamespace(Dataset=object))

            peft_stub = types.ModuleType("peft")
            peft_stub.LoraConfig = lambda **kwargs: kwargs
            peft_stub.TaskType = types.SimpleNamespace(CAUSAL_LM="CAUSAL_LM")
            peft_stub.get_peft_model = get_peft_model
            peft_stub.prepare_model_for_kbit_training = prepare_model

            transformers_stub = types.ModuleType("transformers")
            transformers_stub.Trainer = TrainerStub
            transformers_stub.TrainerCallback = type("TrainerCallback", (), {})
            transformers_stub.TrainingArguments = TrainingArgumentsStub

            with (
                patch.dict(sys.modules, {
                    "torch": torch_stub,
                    "peft": peft_stub,
                    "transformers": transformers_stub,
                }),
                patch.object(config, "MLX_DIR", root),
                patch.object(train_qlora, "load_4bit_model", return_value=(model, TokenizerStub())),
                patch.object(sys, "argv", [
                    "train_qlora.py",
                    "--model-id", "test/model",
                    "--adapter-path", str(root / "adapter"),
                    "--log-path", str(root / "train.log"),
                    "--iters", "1",
                    "--batch-size", "1",
                    "--num-layers", "1",
                    "--grad-checkpoint",
                ]),
            ):
                train_qlora.main()

        expected = {"use_reentrant": False}
        self.assertEqual(calls["prepare_model"]["gradient_checkpointing_kwargs"], expected)
        self.assertEqual(calls["training_arguments"]["gradient_checkpointing_kwargs"], expected)


if __name__ == "__main__":
    unittest.main()
