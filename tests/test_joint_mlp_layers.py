"""Run the public block API on a small deterministic two-shard transformer."""
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from safetensors.numpy import save_file

import weightwatcher as ww
from weightwatcher.WW_joint_mlp import joint_mlp_covariance
from weightwatcher.mlp_sources import MLPBlock
from weightwatcher.model_average import model_average

OPTS = dict(attention_blocks=True, min_evals=1, start_ids=7)


@pytest.fixture
def checkpoint(tmp_path):
    rng = np.random.default_rng(340)
    width, hidden = 32, 56
    shards = [{}, {}]
    index = {}
    covs = []
    for i in range(2):
        scope = f"model.layers.{i}"
        up, gate = rng.normal(size=(2, hidden, width)) / np.sqrt(width)
        down = rng.normal(size=(width, hidden)) / np.sqrt(hidden)
        bias = rng.normal(size=hidden)
        # Both MLP and attention span files. The first visible key is MLP.
        shards[0][scope + ".mlp.down_proj.weight"] = down
        shards[0][scope + ".mlp.gate_proj.bias"] = bias
        shards[1][scope + ".mlp.up_proj.weight"] = up
        shards[1][scope + ".mlp.gate_proj.weight"] = gate
        covs.append(joint_mlp_covariance(up, down, gate, gate_bias=bias) / width)
        for j, role in enumerate("qkvo"):
            shape = (width // 2 if role in "kv" else width, width)
            shards[j % 2][f"{scope}.self_attn.{role}_proj.weight"] = rng.normal(size=shape)
    for j, tensors in enumerate(shards):
        name = f"model-{j+1:05d}-of-00002.safetensors"
        save_file(tensors, tmp_path / name)
        index.update(dict.fromkeys(tensors, name))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    (tmp_path / "config.json").write_text(json.dumps({
        "attention_n_heads": 2, "attention_n_kv_heads": 1, "hidden_act": "silu"}))
    return ww.WeightWatcher(model=str(tmp_path)), covs


def test_metadata_and_ids_survive_sharding_and_filtering(checkpoint):
    watcher, _ = checkpoint
    with patch.object(MLPBlock, "covariance", side_effect=AssertionError("read")):
        catalog = watcher.describe(**OPTS)
        no_fit = watcher.analyze(**OPTS, pl_package=None, enable_stats=False)
        pd.testing.assert_frame_equal(no_fit, catalog)
        # Even an unfiltered fit on a subset of native MLP rows stays lazy.
        selection = watcher.analyze(**OPTS, layers=[15, 17, 27], pl_package=None)
        assert selection.layer_id.tolist() == [15, 17, 27]
    assert catalog.layer_id.tolist() == list(range(7, 31))
    for i in range(2):
        scope = f"model.layers.{i}"
        group = catalog[catalog.transformer_block_name.eq(scope)]
        assert group.attention_projection.iloc[:4].tolist() == list("QKVO")
        assert group.attention_pair.iloc[4:8].tolist() == ["OV", "QK"] * 2
        assert group.mlp_projection.iloc[8:].tolist() == ["up", "gate", "down", "joint"]
        assert group.is_synthetic.tolist() == [False]*4 + [True]*4 + [False]*3 + [True]
        assert group.is_mlp.iloc[8:].all() and not group.is_attention.iloc[8:].any()
        assert group.mlp_block_id.iloc[8:].eq(i).all()
        assert group.mlp_block_name.iloc[8:].eq(scope + ".mlp").all()
        assert group.iloc[-1]["name"] == scope + ".mlp.joint"
    filtered = watcher.describe(**dict(OPTS, min_evals=17))
    assert filtered.layer_id.tolist() == catalog.loc[catalog.num_evals >= 17, "layer_id"].tolist()


@pytest.mark.parametrize("full", [False, True])
def test_joint_uses_covariance_once_and_matches_lookup(checkpoint, full):
    watcher, covs = checkpoint
    data = watcher.analyze(**OPTS, layers=[18, 30], pl_package="sharp_mp", enable_stats=full)
    assert data.layer_id.tolist() == [18, 30]
    assert data.num_evals.tolist() == [32, 32]
    for row, cov in zip(data.itertuples(), covs):
        expected = np.linalg.eigvalsh(cov)
        for target in (row.name, row.layer_id):
            values = watcher.get_ESD(layer=target, start_ids=7, attention_blocks=True)
            np.testing.assert_allclose(values, expected, atol=1.e-12)
        w, = watcher.get_Weights(layer=row.name, attention_blocks=True, start_ids=7)
        np.testing.assert_allclose(w.T @ w, cov, atol=1.e-12)
        p = expected / expected.sum()
        assert row.energy_effective_rank == pytest.approx(np.exp(-p @ np.log(p)))
        if full:
            assert row.norm == pytest.approx(np.trace(cov))
            assert row.lambda_max == pytest.approx(expected[-1])
        # Ensure compact joint layers give the fitter the correct matrix shape.
        from weightwatcher.WW_sharp_mp import fit_sharp_mp
        fit = fit_sharp_mp(expected, cov.shape)
        assert row.sharp_mp_candidate_alpha == pytest.approx(fit["alpha"])
        assert row.sharp_mp_top_k == fit["k"]


def test_switch_averages_on_same_frame(checkpoint):
    watcher, _ = checkpoint
    data = watcher.analyze(**OPTS, pl_package="ww", enable_stats=False)
    assert data.attrs["model_average"] == "effective_rank"
    chosen = (data.attention_projection.isin(["Q", "K"]) | data.attention_pair.eq("OV") |
              data.mlp_projection.eq("joint")) & data.status.eq("success")
    assert chosen.sum() > 0
    target = np.average(data.alpha[chosen], weights=data.energy_effective_rank[chosen])
    assert watcher.get_summary()["alpha"] == pytest.approx(target)
    assert watcher.get_summary()["alpha_count"] == chosen.sum()
    native = data.loc[~data.is_synthetic & data.status.eq("success"), "alpha"].mean()
    assert watcher.get_summary(model_average="legacy")["alpha"] == pytest.approx(native)
    old = watcher.analyze(**OPTS, model_average="legacy", enable_stats=False, pl_package="ww")
    assert watcher.get_summary()["alpha"] == pytest.approx(native)
    assert model_average(old, method="effective_rank") == pytest.approx(target)
    assert watcher.get_summary(data)["alpha"] == pytest.approx(target)


def test_mlp_opt_out_and_lookup(checkpoint):
    watcher, _ = checkpoint
    opts = dict(OPTS, mlp_blocks=False)
    catalog = watcher.describe(**opts)
    assert not catalog.is_mlp.any()
    assert catalog.is_synthetic.sum() == 8
    assert len(catalog) == 22
    name = "model.layers.0.mlp.joint"
    assert watcher.get_ESD(layer=name, attention_blocks=True, mlp_blocks=False) == []
    assert "mlp_projection" not in watcher.describe(min_evals=1)


def test_torch_gelu_fused_attention():
    torch = pytest.importorskip("torch")
    from .test_attention import _nanogpt, _matrices
    model = _nanogpt(_matrices(1), 2)
    block = model.blocks[0]
    block.mlp = torch.nn.Module()
    block.mlp.c_fc = torch.nn.Linear(32, 48)
    block.mlp.c_proj = torch.nn.Linear(48, 32)
    block.mlp.act = torch.nn.GELU()
    watcher = ww.WeightWatcher(model=model)
    frame = watcher.describe(**OPTS)
    assert frame.mlp_projection.iloc[-3:].tolist() == ["up", "down", "joint"]
    key = "blocks.0.mlp.joint"
    assert frame.iloc[-1]["name"] == key
    cov = joint_mlp_covariance(block.mlp.c_fc.weight.detach().numpy(),
                               block.mlp.c_proj.weight.detach().numpy(),
                               up_bias=block.mlp.c_fc.bias.detach().numpy(), activation="gelu")
    esd = watcher.get_ESD(layer=key, attention_blocks=True)
    np.testing.assert_allclose(esd, np.linalg.eigvalsh(cov)/32, atol=1.e-12)


def test_reject_invalid_options_before_iteration():
    watcher = ww.WeightWatcher()
    with pytest.raises(ValueError, match="model_average"):
        watcher.analyze(model_average="unknown")
    with pytest.raises(ValueError, match="mlp_blocks"):
        watcher.analyze(attention_blocks=True, mlp_blocks="False")
    with pytest.raises(ValueError, match="attention_blocks"):
        watcher.analyze(mlp_blocks=True)


def test_direct_projections_preserve_transformer_depth(tmp_path):
    weights = {}
    for i in range(2):
        for role in ("q", "k", "v", "o", "up", "gate", "down"):
            weights[f"layers.{i}.{role}_proj.weight"] = np.eye(16)
    save_file(weights, tmp_path / "model.safetensors")
    watcher = ww.WeightWatcher(model=str(tmp_path))
    catalog = watcher.describe(**OPTS, num_heads=2)
    assert catalog.transformer_block_name.tolist() == ["layers.0"]*12 + ["layers.1"]*12
    assert catalog.name.iloc[[11, 23]].tolist() == ["layers.0.joint", "layers.1.joint"]


def test_bert_output_dense_is_distinct_from_attention_output(tmp_path):
    scope = "bert.encoder.layer.0"
    weights = {scope + ".attention.self." + role + ".weight": np.eye(16)
               for role in ("query", "key", "value")}
    weights[scope + ".attention.output.dense.weight"] = np.eye(16)
    weights[scope + ".intermediate.dense.weight"] = np.ones((24, 16))
    weights[scope + ".output.dense.weight"] = np.ones((16, 24))
    save_file(weights, tmp_path / "model.safetensors")
    watcher = ww.WeightWatcher(model=str(tmp_path))
    catalog = watcher.describe(**OPTS, num_heads=2)
    assert catalog.transformer_block_name.eq(scope).all()
    assert catalog.iloc[3]["name"] == scope + ".attention.output.dense"
    assert catalog.name.iloc[-3:].tolist() == [scope + suffix for suffix in
                                               (".intermediate.dense", ".output.dense", ".mlp.joint")]
    assert catalog.mlp_projection.iloc[-3:].tolist() == ["up", "down", "joint"]


def test_pico_large_joint_reference():
    """Optional offline replay of one recovered block at Pico Large step 125000."""
    import hashlib
    import os
    from pathlib import Path

    directory = os.getenv("WW_PICO_LARGE_125000")
    if not directory:
        pytest.skip("set WW_PICO_LARGE_125000 to the pinned checkpoint directory")
    digest = hashlib.sha256()
    with (Path(directory) / "model.safetensors").open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024**2), b""):
            digest.update(chunk)
    assert digest.hexdigest() == "9b3b5a012e59e588fecfaefe45d40cd6878dc2fb1854a8178a81564a69ba3cc3"
    watcher = ww.WeightWatcher(model=directory)
    catalog = watcher.describe(attention_blocks=True)
    assert catalog.mlp_projection.eq("joint").sum() == 12
    assert catalog.attention_pair.eq("OV").sum() == 144
    fits = watcher.analyze(attention_blocks=True, pl_package="sharp_mp", enable_stats=False,
                           layers=["pico_decoder.layers.2.swiglu.joint"])
    assert len(fits) == 1
    row = fits.iloc[0]
    assert row.sharp_mp_top_k == 15
    assert row.sharp_mp_posterior_k == 531
    assert row.energy_effective_rank == pytest.approx(1049.273396333039, rel=1e-8)
    assert watcher.get_summary()["alpha"] == pytest.approx(2.4537598171512753, rel=1e-5)
