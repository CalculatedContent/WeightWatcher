"""Public attention rows and weight lookup for three fused QKV layouts."""
import json

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from safetensors.numpy import save_file

import weightwatcher as ww


HEADS, DIM = 3, 8
WIDTH = HEADS * DIM


def _source(layout, path, q, k, v, o):
    if layout == "mha":
        torch = pytest.importorskip("torch")
        model = torch.nn.Module()
        # Populate every parameter explicitly, without sampling initial weights.
        model.attn = torch.nn.MultiheadAttention(WIDTH, HEADS, bias=False, device="meta")
        model.attn.in_proj_weight = torch.nn.Parameter(torch.from_numpy(np.vstack((q, k, v))))
        model.attn.out_proj.weight = torch.nn.Parameter(torch.from_numpy(o.copy()))

        def snapshot():
            return {key: value.numpy().tobytes() for key, value in model.state_dict().items()}

        return model, "attn", 0, "attn.in_proj_weight", "attn.out_proj.weight", snapshot

    if layout == "gpt2":
        name, block_id = "transformer.h.2.attn", 2
        packed_key, out_key = name + ".c_attn.weight", name + ".c_proj.weight"
        # GPT-2 Conv1D stores both input and output projections transposed.
        packed, output = np.vstack((q, k, v)).T.copy(), o.T.copy()
    else:
        name, block_id = "gpt_neox.layers.3.attention", 3
        packed_key, out_key = name + ".query_key_value.weight", name + ".dense.weight"
        # Each NeoX head packs Q, K, V consecutively before the next head.
        packed = np.vstack([x[i:i + DIM] for i in range(0, WIDTH, DIM) for x in (q, k, v)])
        output = o
    save_file({packed_key: packed, out_key: output}, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps({"model_type": layout, "num_attention_heads": HEADS}))

    def snapshot():
        return {p.name: p.read_bytes() for p in path.iterdir()}

    return str(path), name, block_id, packed_key, out_key, snapshot


@pytest.mark.parametrize("layout", ["gpt2", "gpt_neox", "mha"])
def test_fused_attention_projection_rows_and_weights(layout, tmp_path):
    # Nonsymmetric, exactly representable entries distinguish transposes and head swaps.
    i, j = np.indices((WIDTH, WIDTH))
    q, k, v, o = [((7*i + 3*j + role*i*j) % 31 - 15 + 40*role*(i == j)).astype("float32") / 64
                  for role in range(1, 5)]
    model, name, block_id, packed_key, out_key, snapshot = _source(layout, tmp_path, q, k, v, o)
    before = snapshot()
    watcher = ww.WeightWatcher(model=model)
    opts = dict(attention_blocks=True, min_evals=1)
    catalog = watcher.describe(**opts)
    details = watcher.analyze(**opts, pl_package=None)
    pairs = [(head, pair) for head in range(HEADS) for pair in ("OV", "QK")]
    for frame in (catalog, details):
        assert frame.layer_id.is_unique
        assert frame.is_attention.eq(True).all()
        assert frame.attention_block_name.eq(name).all()
        assert frame.attention_block_id.eq(block_id).all()
        assert frame.is_synthetic.tolist() == [False] * 4 + [True] * len(pairs)
        assert frame.attention_projection.iloc[:4].tolist() == list("QKVO")
        assert frame.attention_source.iloc[:4].tolist() == [packed_key] * 3 + [out_key]
        products = frame.iloc[4:]
        assert list(zip(products.attention_head_id, products.attention_pair)) == pairs
    assert list(zip(catalog.layer_id, catalog.name)) == list(zip(details.layer_id, details.name))

    expected = [q, k, v, o]
    for start in range(0, WIDTH, DIM):
        s = slice(start, start + DIM)
        expected.extend([o[:, s] @ v[s], q[s].T @ k[s]])
    for layer_id, matrix in zip(catalog.layer_id, expected):
        weight, = watcher.get_Weights(layer=int(layer_id), attention_blocks=True)
        assert_array_equal(weight, matrix)
    assert snapshot() == before


@pytest.mark.parametrize("transposed", [False, True])
def test_packed_grouped_query(tmp_path, transposed):
    """Contiguous Q, K and V sections can have different heights."""
    q = np.arange(128, dtype=np.float32).reshape(16, 8)
    k, v = q[:8] + 200, q[8:] + 400
    o = (q + 600).T.copy()
    packed = np.vstack([q, k, v])
    save_file({"layers.4.attn.c_attn.weight": packed.T.copy() if transposed else packed,
               "layers.4.attn.c_proj.weight": o.T.copy() if transposed else o},
              str(tmp_path / "model.safetensors"))
    watcher = ww.WeightWatcher(model=str(tmp_path))
    opts = dict(attention_blocks=True, num_heads=4, num_kv_heads=2)
    frame = watcher.describe(**opts, min_evals=1)
    assert len(frame) == 12
    assert frame.attention_projection.iloc[:4].tolist() == list("QKVO")
    for i, expected in enumerate((q, k, v, o)):
        actual, = watcher.get_Weights(layer=i, **opts)
        assert_array_equal(actual, expected)
    for i, expected in [(10, o[:, 12:] @ v[4:]), (11, q[12:].T @ k[4:])]:
        actual, = watcher.get_Weights(layer=i, **opts)
        assert_array_equal(actual, expected)
