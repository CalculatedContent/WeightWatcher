"""Opt-in regression against a pinned two-shard SmolLM2 checkpoint (538 MB).

Set WW_RUN_DOWNLOADS=1. With the snapshot cached, HF_HUB_OFFLINE=1 suffices.
Only the config, index and two safetensors shards are needed.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
from safetensors import safe_open

import weightwatcher as ww


_REPO = "PraneelChetty-1/smollm2-135m-query-expansion"
_REV = "a7230e1a37b85617f7e5c87be34904b46711bdfa"
_SHARDS = {
    "model-00001-of-00002.safetensors": "5c5362a51a590f09830bafac00df8fa81564ec7d5286f4c9357726d5d90d368c",
    "model-00002-of-00002.safetensors": "f6bbcbfecc66c37ce85c2d128ba6322c20b763d3b67f736ffdcd03a805bc25bc",
}


def _checkpoint():
    hub = pytest.importorskip("huggingface_hub")
    folder = Path(hub.snapshot_download(
        _REPO, revision=_REV, token=False,
        allow_patterns=["config.json", "model.safetensors.index.json", *_SHARDS],
    ))
    config = json.loads((folder / "config.json").read_text())
    assert (config["num_hidden_layers"], config["num_attention_heads"],
            config["num_key_value_heads"], config["head_dim"]) == (30, 9, 3, 64)
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    assert set(index.values()) == set(_SHARDS)
    for filename, digest in _SHARDS.items():
        check = hashlib.sha256()
        with (folder / filename).open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                check.update(chunk)
        assert check.hexdigest() == digest
        with safe_open(folder / filename, framework="numpy") as shard:
            assert set(shard.keys()) == {k for k, file in index.items() if file == filename}
    return folder, index


@pytest.mark.skipif(os.getenv("WW_RUN_DOWNLOADS") != "1", reason="set WW_RUN_DOWNLOADS=1 for SmolLM2")
def test_attention_two_shard_smollm2():
    folder, index = _checkpoint()
    watcher = ww.WeightWatcher(model=str(folder))
    opts = dict(attention_blocks=True, min_evals=1, start_ids=0, mlp_blocks=False)
    catalog = watcher.describe(**opts)
    assert catalog.layer_id.is_unique and catalog.name.is_unique
    assert catalog.is_attention.sum() == 30 * (4 + 18)
    assert catalog.is_synthetic.sum() == 30 * 18
    assert not catalog.loc[~catalog.is_attention, "is_synthetic"].any()

    # The default catalog also groups the MLP with its sibling attention.
    expanded = watcher.describe(attention_blocks=True, min_evals=1)
    assert expanded.layer_id.is_unique and expanded.name.is_unique
    assert expanded.is_synthetic.sum() == 30 * 19
    assert expanded.is_mlp.sum() == 30 * 4
    for b in range(30):
        parent = f"model.layers.{b}"
        bundle = expanded[expanded.transformer_block_name.eq(parent)]
        assert bundle.layer_id.diff().dropna().eq(1).all()
        assert bundle.is_attention.tolist() == [True] * 22 + [False] * 4
        assert bundle.mlp_projection.iloc[-4:].tolist() == ["up", "gate", "down", "joint"]
        assert bundle.iloc[-1]["name"] == f"{parent}.mlp.joint"
        assert bundle.is_synthetic.iloc[-4:].tolist() == [False] * 3 + [True]

    # The published index lists K,O,Q,V. WW emits Q,K,V,O followed by the
    # head products, reserving IDs for both preceding layer norms in each block.
    keys = [key for shard in _SHARDS for key, file in index.items() if file == shard]
    for b in range(30):
        prefix = f"model.layers.{b}.self_attn"
        native = [f"{prefix}.{r}_proj" for r in "qkvo"]
        heads = [f"{prefix}.head.{h}.{pair}" for h in range(9) for pair in ("OV", "QK")]
        first = keys.index(prefix + ".k_proj.weight")
        first += 18 * sum(k.endswith(".self_attn.k_proj.weight") for k in keys[:first])
        group = catalog.loc[catalog.attention_block_id.eq(b)]
        assert group.layer_id.tolist() == list(range(first, first + 22))
        assert group.name.tolist() == native + heads
        assert group.attention_projection.iloc[:4].tolist() == list("QKVO")
        assert group.attention_source.iloc[:4].tolist() == [n + ".weight" for n in native]
        assert group.is_synthetic.tolist() == [False] * 4 + [True] * 18
        assert group.attention_kv_head_id.iloc[4:].tolist() == [h // 3 for h in range(9) for _ in range(2)]

    # Blocks 26 and 27 have attention weights in different shards. Use both as
    # independent references, including nonzero query and shared KV offsets.
    targets = {}
    for (block, head), shard in zip(((26, 4), (27, 8)), _SHARDS):
        prefix = f"model.layers.{block}.self_attn"
        names = [f"{prefix}.{r}_proj" for r in "qkvo"]
        assert all(index[n + ".weight"] == shard for n in names)
        with safe_open(folder / shard, framework="numpy") as f:
            q, k, v, o = [f.get_tensor(n + ".weight") for n in names]
        targets.update(zip(names, (q, k, v, o)))
        rows = slice(64 * head, 64 * (head + 1))
        shared = slice(64 * (head // 3), 64 * (head // 3 + 1))
        targets[f"{prefix}.head.{head}.QK"] = q[rows].T @ k[shared]
        targets[f"{prefix}.head.{head}.OV"] = o[:, rows] @ v[shared]

    selected = catalog.loc[catalog.name.isin(targets)]
    assert len(selected) == len(targets) == 12
    ids = selected.layer_id.astype(int).tolist()
    result = watcher.analyze(**opts, layers=ids, pl_package=None, randomize=False, traps=False)
    for column in ("layer_id", "name", "is_attention", "is_synthetic", "attention_block_id"):
        assert result[column].tolist() == selected[column].tolist()
    for row in result.itertuples():
        actual, = watcher.get_Weights(layer=int(row.layer_id), attention_blocks=True, mlp_blocks=False)
        expected = targets[row.name]
        if row.is_synthetic:
            np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-6)
        else:
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_allclose(row.norm, np.sum(expected.astype(float) ** 2), rtol=1e-6)
