"""ERGO-style expert slices through the safetensors directory reader."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from weightwatcher import WeightWatcher
from weightwatcher.weightwatcher import SafeTensorProjection


class SafeTensorMoETest(unittest.TestCase):
    def test_named_expert_slices_and_existing_layer_ids(self):
        prefix = "layers.1.feed_forward."
        generator = torch.Generator().manual_seed(43)
        expert = torch.randn(2, 48, 32, generator=generator).to(torch.bfloat16)
        with tempfile.TemporaryDirectory() as directory:
            save_file({
                "layers.1.attention.wo.weight": torch.ones(48, 32),
                prefix + "up_proj": expert,
                prefix + "down_proj": expert.transpose(1, 2).contiguous(),
                prefix + "shared_up_proj": torch.ones(48, 32),
                prefix + "shared_down_proj": torch.ones(32, 48),
                prefix + "gate_kernel": torch.ones(48, 16),
                prefix + "router_bias": torch.ones(16),
            }, str(Path(directory) / "model-00001-of-00001.safetensors"))
            watcher = WeightWatcher(model=directory)
            ordinary = watcher.describe()
            description = watcher.describe(include_moe_experts=True)
            self.assertEqual(ordinary.name.tolist(), ["layers.1.attention.wo"])
            self.assertEqual(description.layer_id.iloc[0], ordinary.layer_id.iloc[0])
            self.assertEqual(set(description.name), {
                "layers.1.attention.wo", prefix + "up_proj.expert_000",
                prefix + "up_proj.expert_001", prefix + "down_proj.expert_000",
                prefix + "down_proj.expert_001", prefix + "shared_up_proj",
                prefix + "shared_down_proj", prefix + "gate_kernel",
            })
            self.assertTrue(description.layer_id.is_unique)

            target = prefix + "up_proj.expert_001"
            reads = []
            read = SafeTensorProjection.get_weights_and_biases

            def record_slice(layer):
                reads.append(layer.name)
                result = read(layer)
                torch.testing.assert_close(torch.as_tensor(result[1]).float(), expert[1].float())
                return result

            with patch.object(SafeTensorProjection, "get_weights_and_biases", record_slice):
                detail = watcher.analyze(layers=[target], include_moe_experts=True, ERG=True)
            self.assertEqual(detail.name.tolist(), [target])
            self.assertEqual(reads, [target])
            self.assertEqual(detail.layer_id.iloc[0],
                             description.loc[description.name == target, "layer_id"].iloc[0])


if __name__ == "__main__":
    unittest.main()
