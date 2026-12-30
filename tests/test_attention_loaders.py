"""Check attention discovery and projection lookup without the analysis pipeline."""
import gc
import json
import weakref
from unittest.mock import patch

import numpy as np
import pytest
from safetensors.numpy import save_file

from weightwatcher.attention_sources import discover


@pytest.fixture
def weights():
    # Distinct, non-symmetric matrices expose ordering and transpose errors.
    return {f"model.layers.2.self_attn.{role}_proj.weight":
            np.arange(16, dtype=np.float32).reshape(4, 4) + i * 100
            for i, role in enumerate("qkvo")}


@pytest.fixture
def checkpoint(tmp_path, weights):
    path = tmp_path / "model.safetensors"
    save_file(weights, str(path))
    (tmp_path / "config.json").write_text(json.dumps({"num_attention_heads": 2}))
    return path


def _torch_block(weights):
    torch = pytest.importorskip("torch")
    block = torch.nn.Module()
    block.num_heads = 2
    for name, w in weights.items():
        layer = torch.nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            layer.weight.copy_(torch.from_numpy(w))
        setattr(block, name.split(".")[-2], layer)
    model = torch.nn.Module()
    model.self_attn = block
    return model


def test_loader_torch_named_module(weights):
    model = _torch_block(weights)
    block, = discover(model)
    assert block.name == "self_attn"
    # The descriptor must resolve even a replaced parameter by name.
    model.self_attn.q_proj = _torch_block(weights).self_attn.v_proj
    left, _ = block.load_pair("QK", 0)
    np.testing.assert_array_equal(left, list(weights.values())[2][:2].T)


def test_loader_safetensors_key(checkpoint, weights):
    block, = discover(checkpoint)
    assert block.source_names == tuple(weights)
    assert block.block_id == 2
    q, k, v, o = weights.values()
    left, right = block.load_pair("OV", 1)
    np.testing.assert_array_equal(left, o[:, 2:])
    np.testing.assert_array_equal(right, v[2:])


def test_loader_revisit_after_iteration(checkpoint, weights):
    blocks = discover(checkpoint.parent)
    it = iter(blocks)
    block = next(it)
    block.load_pair("OV", 0)
    assert list(it) == []
    q, k, _, _ = weights.values()
    left, right = block.load_pair("QK", 1)
    np.testing.assert_array_equal(left, q[2:].T)
    np.testing.assert_array_equal(right, k[2:])


def test_loader_sharded(tmp_path, weights):
    assignments = {k: f"model-{i % 2}.safetensors" for i, k in enumerate(weights)}
    for name in set(assignments.values()):
        save_file({k: v for k, v in weights.items() if assignments[k] == name},
                  str(tmp_path / name))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": assignments}))
    block, = discover(tmp_path, num_heads=2)
    q, k, v, o = weights.values()
    for pair, a, b in (("OV", o, v), ("QK", q.T, k)):
        left, right = block.load_pair(pair, 0)
        np.testing.assert_array_equal(left @ right, a[:, :2] @ b[:2, :])


@pytest.mark.parametrize("conv1d", [False, True], ids=["nanogpt", "gpt2"])
def test_loader_fused_qkv(tmp_path, weights, conv1d):
    q, k, v, o = weights.values()
    fused = np.concatenate([q, k, v])
    prefix = "transformer.h.0.attn."
    save_file({prefix + "c_attn.weight": (fused.T if conv1d else fused).copy(),
               prefix + "c_proj.weight": (o.T if conv1d else o).copy(),
               "transformer.h.0.mlp.c_proj.weight": np.ones((4, 16))},
              str(tmp_path / "model.safetensors"))
    block, = discover(tmp_path, num_heads=2)
    for pair, a, b in (("OV", o, v), ("QK", q.T, k)):
        left, right = block.load_pair(pair, 1)
        np.testing.assert_array_equal(left, a[:, 2:])
        np.testing.assert_array_equal(right, b[2:])


def test_loader_torch_safetensors_parity(checkpoint, weights):
    memory, = discover(_torch_block(weights))
    disk, = discover(checkpoint)
    for pair in ("QK", "OV"):
        for head in range(2):
            actual = memory.load_pair(pair, head)
            expected = disk.load_pair(pair, head)
            for a, b in zip(actual, expected):
                np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("unsupported", [object(), {}, "missing.pt"])
def test_loader_unsupported_format(unsupported):
    with pytest.raises(ValueError, match="safetensors"):
        discover(unsupported)


def test_loader_no_tensor_cache(checkpoint):
    with patch("weightwatcher.attention_sources._array", side_effect=AssertionError):
        block, = discover(checkpoint)
    pair = block.load_pair("OV", 1)
    refs = [weakref.ref(x) for x in pair]
    del pair
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_loader_grouped_query(tmp_path):
    q = np.eye(8, dtype="f")
    v = np.arange(32, dtype="f").reshape(4, 8)
    save_file({f"block.0.attn.{role}_proj.weight": w.copy()
               for role, w in zip("qkvo", [q, v, v, q])}, str(tmp_path / "gqa.safetensors"))
    block, = discover(tmp_path, num_heads=4, num_kv_heads=2)
    for head in range(4):
        for pair in ("QK", "OV"):
            left, right = block.load_pair(pair, head)
            off = 2 * (head // 2)
            np.testing.assert_array_equal(right, v[off:off+2])
            np.testing.assert_array_equal(left, q[:, 2*head:2*head+2])


def test_loader_bert(tmp_path, weights):
    prefix = "bert.encoder.layer.1.attention."
    suffixes = ("self.query", "self.key", "self.value", "output.dense")
    save_file({prefix + name + ".weight": w for name, w in zip(suffixes, weights.values())},
              str(tmp_path / "model.safetensors"))
    block, = discover(tmp_path, num_heads=2)
    assert block.block_id == 1
    assert block.name == prefix[:-1]
    np.testing.assert_array_equal(block.load_pair("OV", 0)[0], list(weights.values())[3][:, :2])


def test_loader_unrecognized_layout(tmp_path, weights):
    save_file({"x.weight": next(iter(weights.values()))}, str(tmp_path / "unknown.safetensors"))
    with pytest.warns(UserWarning, match="No recognized attention"):
        assert discover(tmp_path) == []


def test_loader_ambiguous_duplicate(tmp_path, weights):
    save_file(weights, str(tmp_path / "file-a.safetensors"))
    save_file(weights, str(tmp_path / "file-b.safetensors"))
    with pytest.warns(UserWarning, match="duplicate"):
        assert discover(tmp_path, num_heads=2) == []


def test_loader_bfloat16_safetensors(tmp_path, weights):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file as save_torch
    path = tmp_path / "bf16.safetensors"
    state = {k: torch.tensor(v, dtype=torch.bfloat16) for k, v in weights.items()}
    save_torch(state, str(path))
    block, = discover(path, num_heads=2)
    left, right = block.load_pair("OV", 1)
    assert left.dtype == right.dtype == np.float32
    np.testing.assert_array_equal(left, list(state.values())[-1].float().numpy()[:, 2:])


def test_loader_pytorch_multihead_attention():
    torch = pytest.importorskip("torch")
    module = torch.nn.MultiheadAttention(8, 2)
    block, = discover(module)
    q, k, v = module.in_proj_weight.detach().numpy().reshape(3, 8, 8)
    o = module.out_proj.weight.detach().numpy()
    for pair, a, b in (("OV", o, v), ("QK", q.T, k)):
        left, right = block.load_pair(pair, 1)
        np.testing.assert_array_equal(left, a[:, 4:])
        np.testing.assert_array_equal(right, b[4:])


def test_loader_keras_multihead_attention(weights):
    tf = pytest.importorskip("tensorflow")
    inputs = tf.keras.Input(shape=(None, 4))
    layer = tf.keras.layers.MultiHeadAttention(num_heads=2, key_dim=2, use_bias=False)
    model = tf.keras.Model(inputs, layer(inputs, inputs))
    q, k, v, o = weights.values()
    layer.set_weights([w.T.reshape(4, 2, 2) for w in (q, k, v)] + [o.T.reshape(2, 2, 4)])
    block, = discover(model)
    for pair, a, b in (("OV", o, v), ("QK", q.T, k)):
        left, right = block.load_pair(pair, 1)
        np.testing.assert_array_equal(left, a[:, 2:])
        np.testing.assert_array_equal(right, b[2:])


def test_loader_neox_interleaved_heads(tmp_path):
    q, k, v, o = np.arange(4 * 36, dtype="f").reshape(4, 6, 6)
    # Distinguish interleaved Q0 K0 V0 Q1 K1 V1 from GPT-2's Q0 Q1 K0 K1 V0 V1.
    packed = np.stack([q, k, v]).reshape(3, 3, 2, 6).transpose(1, 0, 2, 3)
    save_file({"layers.3.attention.query_key_value.weight": packed.reshape(18, 6),
               "layers.3.attention.dense.weight": o},
              str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "gpt_neox", "num_attention_heads": 3,
    }))
    block, = discover(tmp_path)
    assert block.block_id == 3
    for head in range(3):
        sl = slice(head * 2, head * 2 + 2)
        for pair, a, b in (("OV", o, v), ("QK", q.T, k)):
            left, right = block.load_pair(pair, head)
            np.testing.assert_array_equal(left, a[:, sl])
            np.testing.assert_array_equal(right, b[sl])


def test_loader_rejects_ambiguous_fused_packing(tmp_path):
    save_file({"layers.0.attention.query_key_value.weight": np.ones((12, 4)),
               "layers.0.attention.dense.weight": np.eye(4)},
              str(tmp_path / "model.safetensors"))
    with pytest.warns(UserWarning, match="ambiguous query_key_value"):
        assert discover(tmp_path, num_heads=2) == []


@pytest.mark.parametrize("config", [
    {}, {"num_heads": True}, {"num_heads": 2.5}, {"num_heads": 3},
    {"num_heads": 2, "num_attention_heads": 4},
    {"num_heads": 2, "num_key_value_heads": 3},
    {"num_heads": 2, "num_key_value_heads": 1},
])
def test_loader_rejects_missing_conflicting_or_inconsistent_metadata(checkpoint, config):
    (checkpoint.parent / "config.json").write_text(json.dumps(config))
    with pytest.warns(UserWarning, match="Skipping attention block"):
        assert discover(checkpoint) == []
    block, = discover(checkpoint, num_heads=2, num_kv_heads=2)
    assert (block.num_heads, block.num_kv_heads) == (2, 2)


def test_loader_config_gqa_bfloat16_disk_and_memory_parity(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file as save_torch
    # Four queries share two KV heads. The residual width differs from Q width.
    model = torch.nn.Module()
    model.config = {"num_attention_heads": 4, "num_key_value_heads": 2}
    model.attention = torch.nn.Module()
    for name, inputs, outputs in [("q", 12, 8), ("k", 12, 4), ("v", 12, 4), ("o", 8, 12)]:
        layer = torch.nn.Linear(inputs, outputs, bias=False, dtype=torch.bfloat16)
        setattr(model.attention, f"{name}_proj", layer)
    save_torch(model.state_dict(), str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(model.config))
    for source in (model, tmp_path):
        block, = discover(source)
        assert (block.head_dim, block.num_heads, block.num_kv_heads) == (2, 4, 2)
        for head in range(4):
            qsl = slice(head * 2, head * 2 + 2)
            kvsl = slice((head // 2) * 2, (head // 2) * 2 + 2)
            weights = model.attention
            for pair, a, b in (("OV", weights.o_proj.weight[:, qsl], weights.v_proj.weight[kvsl]),
                               ("QK", weights.q_proj.weight[qsl].T, weights.k_proj.weight[kvsl])):
                left, right = block.load_pair(pair, head)
                np.testing.assert_array_equal(left, a.detach().float().numpy())
                np.testing.assert_array_equal(right, b.detach().float().numpy())


def test_loader_ignores_unrelated_dense(tmp_path, weights):
    import warnings

    save_file({**weights, "dense.weight": np.eye(4)}, str(tmp_path / "model.safetensors"))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        block, = discover(tmp_path, num_heads=2)
    assert block.block_id == 2
