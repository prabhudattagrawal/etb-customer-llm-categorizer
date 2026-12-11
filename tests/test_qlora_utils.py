import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from training.qlora_utils import load_4bit_model, tokenize_chat


class TokenizerStub:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        if add_generation_prompt:
            return [1, 2, 3, 4]
        return [1, 2, 3, 4, 5, 6]


class TokenizeChatTests(unittest.TestCase):
    def test_masks_prompt_tokens_and_keeps_assistant_targets(self):
        messages = [{"role": "user"}, {"role": "assistant"}]

        result = tokenize_chat(messages, TokenizerStub(), max_seq_length=8)

        self.assertEqual(result["input_ids"], [1, 2, 3, 4, 5, 6])
        self.assertEqual(result["labels"], [-100, -100, -100, -100, 5, 6])

    def test_truncates_prompt_first_to_preserve_answer(self):
        messages = [{"role": "user"}, {"role": "assistant"}]

        result = tokenize_chat(messages, TokenizerStub(), max_seq_length=4)

        self.assertEqual(result["input_ids"], [3, 4, 5, 6])
        self.assertEqual(result["labels"], [-100, -100, 5, 6])

    def test_rejects_non_assistant_final_message(self):
        with self.assertRaisesRegex(ValueError, "final chat message"):
            tokenize_chat([{"role": "user"}], TokenizerStub(), max_seq_length=8)

    def test_loads_model_from_local_snapshot_when_supplied(self):
        loaded_sources = []

        class FakeTokenizer:
            pad_token_id = 1
            eos_token_id = 2

            @staticmethod
            def from_pretrained(source):
                loaded_sources.append(source)
                return FakeTokenizer()

        class FakeModel:
            def eval(self):
                return self

        class FakeAutoModel:
            @staticmethod
            def from_pretrained(source, **_kwargs):
                loaded_sources.append(source)
                return FakeModel()

        class FakeBitsAndBytesConfig:
            def __init__(self, **_kwargs):
                pass

        torch_stub = types.ModuleType("torch")
        torch_stub.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda: False,
        )
        torch_stub.float16 = "float16"
        torch_stub.bfloat16 = "bfloat16"
        peft_stub = types.ModuleType("peft")
        peft_stub.PeftModel = type("PeftModel", (), {})
        transformers_stub = types.ModuleType("transformers")
        transformers_stub.AutoModelForCausalLM = FakeAutoModel
        transformers_stub.AutoTokenizer = FakeTokenizer
        transformers_stub.BitsAndBytesConfig = FakeBitsAndBytesConfig

        with patch.dict(sys.modules, {
            "torch": torch_stub,
            "peft": peft_stub,
            "transformers": transformers_stub,
        }):
            load_4bit_model("Qwen/model", model_path=Path("/colab/models/qwen"))

        self.assertEqual(loaded_sources, ["/colab/models/qwen", "/colab/models/qwen"])


if __name__ == "__main__":
    unittest.main()
