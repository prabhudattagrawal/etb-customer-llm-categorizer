import unittest

import mlx.core as mx

from training.convert_peft_adapter import convert_weights, infer_num_layers


def peft(name, shape):
    return {name: mx.zeros(shape)}


class ConvertWeightsTests(unittest.TestCase):
    def test_renames_and_transposes_factors(self):
        weights = {
            "base_model.model.model.layers.12.self_attn.q_proj.lora_A.weight": mx.zeros((4, 8)),
            "base_model.model.model.layers.12.self_attn.q_proj.lora_B.weight": mx.zeros((6, 4)),
        }

        converted = convert_weights(weights)

        self.assertEqual(
            set(converted),
            {"model.layers.12.self_attn.q_proj.lora_a", "model.layers.12.self_attn.q_proj.lora_b"},
        )
        self.assertEqual(converted["model.layers.12.self_attn.q_proj.lora_a"].shape, (8, 4))
        self.assertEqual(converted["model.layers.12.self_attn.q_proj.lora_b"].shape, (4, 6))
        self.assertEqual(converted["model.layers.12.self_attn.q_proj.lora_a"].dtype, mx.float16)

    def test_rejects_incomplete_pairs(self):
        weights = peft("base_model.model.model.layers.12.mlp.down_proj.lora_A.weight", (4, 8))

        with self.assertRaises(SystemExit):
            convert_weights(weights)

    def test_rejects_unknown_tensor_names(self):
        weights = peft("base_model.model.model.layers.12.mlp.down_proj.weight", (8, 8))

        with self.assertRaises(SystemExit):
            convert_weights(weights)


class InferNumLayersTests(unittest.TestCase):
    def test_uses_layers_to_transform(self):
        cfg = {"layers_to_transform": list(range(12, 28))}

        self.assertEqual(infer_num_layers(cfg, {}), 16)

    def test_falls_back_to_tensor_names(self):
        weights = {
            "base_model.model.model.layers.12.mlp.down_proj.lora_A.weight",
            "base_model.model.model.layers.13.mlp.down_proj.lora_A.weight",
        }

        self.assertEqual(infer_num_layers({}, weights), 2)

    def test_rejects_non_contiguous_layers(self):
        cfg = {"layers_to_transform": [12, 14]}

        with self.assertRaises(SystemExit):
            infer_num_layers(cfg, {})


if __name__ == "__main__":
    unittest.main()
