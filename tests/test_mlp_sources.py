"""Shape-only discovery and canonical MLP projection order across providers."""
import json
from unittest.mock import patch

import numpy as np
import pytest
from safetensors.numpy import save_file

from weightwatcher.mlp_sources import discover_mlp
from weightwatcher.WW_joint_mlp import joint_mlp_covariance


@pytest.fixture
def weights():
    rng = np.random.default_rng(37)
    return [rng.normal(size=shape) / 3 for shape in ((8, 4), (8, 4), (4, 8), (8,), (8,))]


@pytest.mark.parametrize("scope,keys", [
    ("mlp", ("up_proj", "gate_proj", "down_proj")),
    ("swiglu", ("w_1", "w_0", "w_2")),
    ("feed_forward", ("w3", "w1", "w2")),
])
def test_gated_mlp_cross_shard_biases(tmp_path, weights, scope, keys):
    name = f"model.layers.9.{scope}"
    up, gate, down, a, b = weights
    up_key, gate_key, down_key = [f"{name}.{k}" for k in keys]
    # Both biases reside in a different shard from the corresponding weights.
    shards = [{up_key + ".weight": up, gate_key + ".bias": b, down_key + ".weight": down},
              {gate_key + ".weight": gate, up_key + ".bias": a, down_key + ".bias": np.ones(4)}]
    index = {}
    for i, tensors in enumerate(shards):
        filename = f"model-{i}.safetensors"
        save_file(tensors, tmp_path / filename)
        index.update({k: filename for k in tensors})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    with patch("weightwatcher.attention_sources._array", side_effect=AssertionError), \
            patch("weightwatcher.mlp_sources._array", side_effect=AssertionError):
        block, = discover_mlp(tmp_path)
    assert (block.name, block.block_id, block.width) == (name, 9, 4)
    assert block.roles == ("up", "gate", "down")
    assert block.source_names == tuple(f"{name}.{k}.weight" for k in keys)
    expected = joint_mlp_covariance(up, down, gate=gate, up_bias=a, gate_bias=b)
    np.testing.assert_allclose(block.covariance(), expected)


@pytest.mark.parametrize("layout", ["nanogpt", "gpt2", "neox"])
def test_gelu_layouts(tmp_path, weights, layout):
    up, _, down, a, _ = weights
    x, y = (("dense_h_to_4h", "dense_4h_to_h") if layout == "neox" else ("c_fc", "c_proj"))
    if layout == "gpt2":
        stored = up.T.copy(), down.T.copy()
    else:
        stored = up, down
    save_file({f"h.0.mlp.{x}.weight": stored[0], f"h.0.mlp.{y}.weight": stored[1],
               f"h.0.mlp.{x}.bias": a, "h.0.attn.c_proj.weight": np.eye(4)},
              tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text(json.dumps({"activation_function": "gelu_new"}))
    block, = discover_mlp(tmp_path)
    assert block.activation == "gelu" and block.roles == ("up", "down")
    for p, w in zip(block.projections, (up, down)):
        assert p.shape == w.shape
        np.testing.assert_array_equal(p.read(slice(0, 2), slice(1, 3)), w[:2, 1:3])
    expected = joint_mlp_covariance(up, down, up_bias=a, activation="gelu")
    np.testing.assert_allclose(block.covariance(), expected)


def test_mlp_torch_parity_and_lazy_reads(tmp_path):
    torch = pytest.importorskip("torch")
    m = torch.nn.Module()
    m.mlp = torch.nn.Module()
    m.mlp.act_fn = torch.nn.SiLU()
    m.mlp.up_proj = torch.nn.Linear(4, 8)
    m.mlp.gate_proj = torch.nn.Linear(4, 8)
    m.mlp.down_proj = torch.nn.Linear(8, 4)
    block, = discover_mlp(m)
    with torch.no_grad():
        m.mlp.gate_proj.bias.add_(1)
    save_file({key: w.numpy() for key, w in m.state_dict().items()}, tmp_path / "model.safetensors")
    disk, = discover_mlp(tmp_path)
    np.testing.assert_allclose(block.covariance(), disk.covariance())
    m.mlp.act_fn = torch.nn.ReLU()
    with pytest.warns(UserWarning, match="unsupported activation"):
        assert not discover_mlp(m)


def test_gpt_width_metadata_precedes_expansion_assumption(tmp_path, weights):
    up, _, down, _, _ = weights
    save_file({"h.0.mlp.c_fc.weight": up, "h.0.mlp.c_proj.weight": down},
              tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text(json.dumps({"n_embd": 8}))
    block, = discover_mlp(tmp_path)
    assert block.width == 8
    np.testing.assert_allclose(block.covariance(),
                               joint_mlp_covariance(up.T, down.T, activation="gelu"))


def test_skip_ambiguous_gpt_and_experts(tmp_path):
    tensors = {"h.0.mlp.c_fc.weight": np.eye(4), "h.0.mlp.c_proj.weight": np.eye(4)}
    tensors.update({f"mlp.experts.0.{key}_proj.weight": np.eye(4)
                    for key in ("up", "gate", "down")})
    save_file(tensors, tmp_path / "model.safetensors")
    with pytest.warns(UserWarning, match="ambiguous square c_fc layout"):
        assert discover_mlp(tmp_path) == []


@pytest.mark.parametrize("problem", ["absent", "shape", "bias", "duplicate", "activation"])
def test_invalid_mlp_remains_native(tmp_path, weights, problem):
    up, gate, down, a, _ = weights
    data = {"mlp.up_proj.weight": up, "mlp.down_proj.weight": down}
    if problem != "absent":
        data["mlp.gate_proj.weight"] = gate[:2].copy() if problem == "shape" else gate
    if problem == "bias":
        data["mlp.gate_proj.bias"] = a[:4].copy()
    if problem == "duplicate":
        save_file({"mlp.up_proj.weight": up}, tmp_path / "other.safetensors")
    if problem == "activation":
        (tmp_path / "config.json").write_text(json.dumps({"hidden_act": "gelu"}))
    save_file(data, tmp_path / "model.safetensors")
    with pytest.warns(UserWarning, match="Skipping MLP block mlp"):
        assert not discover_mlp(tmp_path)


def test_no_cross_module_fusion_or_repeated_block_ids(tmp_path, weights):
    data = {}
    names = ["decoder.0.mlp", "encoder.0.mlp", "encoder.10.mlp", "encoder.2.mlp"]
    for scope in names:
        for role, w in zip(("up", "gate", "down"), weights):
            data[f"{scope}.{role}_proj.weight"] = w.copy()
    save_file(data, tmp_path / "model.safetensors")
    blocks = discover_mlp(tmp_path)
    assert [b.name for b in blocks] == [names[i] for i in (0, 1, 3, 2)]
    assert len({b.block_id for b in blocks}) == len(names)
    assert [b.block_id for b in blocks[2:]] == [2, 10]
