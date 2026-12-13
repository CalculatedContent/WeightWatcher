"""ERGO-style expert slices through the safetensors directory reader."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from weightwatcher import WeightWatcher
from weightwatcher.weightwatcher import SafeTensorProjection


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("packed_only", [False, True])
def test_sharded_experts_preserve_ordinary_ids_and_numeric_selection(tmp_path, indexed, packed_only):
    # Three shards exercise legacy ordinary IDs even when their numbering has gaps.
    tmp_path = tmp_path / "ergo-safetensors"
    tmp_path.mkdir()
    weight_map = {}
    generator = torch.Generator().manual_seed(47)
    for i in range(3):
        filename = f"model-{i + 1:05d}-of-00003.safetensors"
        packed = torch.randn(2, 24, 16, generator=generator).half()
        tensors = {f"layers.{i}.feed_forward.up_proj": packed}
        if not packed_only:
            tensors[f"layers.{i}.attention.wo.weight"] = torch.eye(16)
        save_file(tensors, str(tmp_path / filename))
        weight_map.update(dict.fromkeys(tensors, filename))
    if indexed:
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    watcher = WeightWatcher(model=str(tmp_path))
    ordinary = watcher.describe(start_ids=11)
    opts = dict(include_moe_experts=True, start_ids=11)
    description = watcher.describe(**opts)
    ordinary_count = 0 if packed_only else 3
    assert len(ordinary) == ordinary_count
    if ordinary_count:
        assert ordinary.name.tolist() == [f"layers.{i}.attention.wo" for i in range(3)]
        if indexed:
            assert ordinary.layer_id.tolist() == [11, 12, 13]
        ids = description.set_index("name").loc[ordinary.name, "layer_id"]
        assert ids.tolist() == ordinary.layer_id.tolist()
    first_expert = 11 if packed_only else int(ordinary.layer_id.max()) + 1
    assert description.layer_id.is_unique
    expert_ids = description.layer_id.iloc[ordinary_count:].tolist()
    assert expert_ids == list(range(first_expert, first_expert + 6))
    target = "layers.2.feed_forward.up_proj.expert_001"
    target_id = int(description.set_index("name").at[target, "layer_id"])
    details = watcher.analyze(layers=[target_id], vectors=True, svd_method="accurate", **opts)
    assert details.name.tolist() == [target]
    assert details.num_vector_modes.tolist() == [16]
    # The selected expert is the second matrix in the last shard.
    expected = torch.linalg.svdvals(packed[1].double())[0].item() ** 2
    assert details.lambda_max.iloc[0] == pytest.approx(expected)


def test_describe_uses_projection_metadata_without_reading_experts(tmp_path):
    save_file({"layers.0.feed_forward.down_proj": torch.zeros(3, 16, 24)},
              str(tmp_path / "model.safetensors"))
    watcher = WeightWatcher(model=str(tmp_path))
    with patch.object(SafeTensorProjection, "get_weights_and_biases",
                      side_effect=AssertionError("describe should only need slice shapes")):
        rows = watcher.describe(include_moe_experts=True)
    assert rows[["M", "N", "num_evals"]].values.tolist() == [[16, 24, 16]] * 3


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
