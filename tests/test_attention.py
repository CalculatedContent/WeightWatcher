"""One set of numerical oracles for local, in-memory and downloaded attention.

Run the download cases with WW_RUN_DOWNLOADS=1. The BERT weights come from
one pinned snapshot shared by all three providers. No remote code is used.
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from safetensors.numpy import save_file

import weightwatcher as ww


_download = pytest.mark.skipif(os.getenv("WW_RUN_DOWNLOADS") != "1",
                               reason="set WW_RUN_DOWNLOADS=1 for pretrained weights")


def _matrices(blocks=2, width=32):
    rng = np.random.default_rng(208)
    return (rng.normal(size=(blocks, 4, width, width)) / np.sqrt(width)).astype("float32")


def _safetensors(directory, matrices, heads=2, omit=None, readout=None):
    """Put O and K in a different shard from V and Q, out of model order."""
    index = {}
    for n, roles in enumerate(("ok", "vq"), 1):
        filename = f"model-{n:05d}-of-00002.safetensors"
        tensors = {}
        for b, weights in enumerate(matrices):
            for role in roles:
                if role != omit:
                    key = f"model.layers.{b}.self_attn.{role}_proj.weight"
                    tensors[key] = weights["qkvo".index(role)]
                    index[key] = filename
        if n == 2 and readout is not None:
            tensors["lm_head.weight"] = readout
            index["lm_head.weight"] = filename
        save_file(tensors, directory / filename)
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    (directory / "config.json").write_text(json.dumps({
        "model_type": "llama", "num_attention_heads": heads,
        "num_key_value_heads": heads, "hidden_size": matrices.shape[-1],
    }))
    return str(directory)


def _nanogpt(matrices, heads):
    """Shakespeare's fused Q/K/V attention layout, using deterministic weights."""
    torch = pytest.importorskip("torch")
    nn = torch.nn
    width = matrices.shape[-1]
    model = nn.Module()
    model.blocks = nn.ModuleList()
    for q, k, v, o in matrices:
        block = nn.Module()
        block.attn = nn.Module()
        block.attn.n_head = heads
        block.attn.c_attn = nn.Linear(width, width * 3, bias=False)
        block.attn.c_proj = nn.Linear(width, width, bias=False)
        with torch.no_grad():
            block.attn.c_attn.weight.copy_(torch.from_numpy(np.concatenate([q, k, v])))
            block.attn.c_proj.weight.copy_(torch.from_numpy(o))
        model.blocks.append(block)
    return model


def _keras(matrices, heads):
    """Import the same Q/K/V/O weights into real Keras MHA kernels."""
    tf = pytest.importorskip("tensorflow")
    width = matrices.shape[-1]
    dim = width // heads
    inputs = x = tf.keras.Input(shape=(None, width))
    for b, (q, k, v, o) in enumerate(matrices):
        mha = tf.keras.layers.MultiHeadAttention(heads, dim, name=f"attention_{b}", use_bias=False)
        x = mha(x, x)
        mha.set_weights([a.T.reshape(width, heads, dim) for a in (q, k, v)]
                        + [o.T.reshape(heads, dim, width)])
    # An ordinary layer also exercises native/synthetic row coexistence.
    x = tf.keras.layers.Dense(width, use_bias=False, kernel_initializer="identity")(x)
    return tf.keras.Model(inputs, x)


def _snapshot(name, revision):
    hub = pytest.importorskip("huggingface_hub")
    return hub.snapshot_download(name, revision=revision,
                                 allow_patterns=["model.safetensors", "config.json"])


@pytest.fixture(scope="module")
def pretrained_bert():
    from safetensors.numpy import load_file
    directory = _snapshot("google/bert_uncased_L-2_H-128_A-2",
                          "30b0a37ccaaa32f332884b96992754e246e48c5f")
    weights = load_file(Path(directory) / "model.safetensors")
    suffixes = ["self.query", "self.key", "self.value", "output.dense"]
    matrices = []
    for b in range(2):
        prefix = f"encoder.layer.{b}.attention."
        matrices.append([next(t for k, t in weights.items() if k.endswith(prefix + s + ".weight"))
                         for s in suffixes])
    return directory, np.stack(matrices)


@dataclass
class Case:
    model: object
    matrices: np.ndarray
    heads: int

    def pair(self, block, head, role):
        q, k, v, o = self.matrices[block]
        dim = q.shape[0] // self.heads
        sl = slice(head * dim, (head + 1) * dim)
        return (o[:, sl], v[sl]) if role == "OV" else (q[sl].T, k[sl])


@pytest.fixture(scope="module", params=[
    "sharded", "torch", "keras",
    pytest.param("bert-disk", marks=_download),
    pytest.param("bert-torch", marks=_download),
    pytest.param("bert-keras", marks=_download),
])
def case(request, tmp_path_factory):
    provider = request.param
    if provider.startswith("bert-"):
        directory, matrices = request.getfixturevalue("pretrained_bert")
        if provider == "bert-torch":
            transformers = pytest.importorskip("transformers")
            model = transformers.AutoModel.from_pretrained(
                directory, use_safetensors=True, local_files_only=True).eval()
        elif provider == "bert-keras":
            model = _keras(matrices, 2)
        else:
            model = directory
        return Case(model, matrices, 2)

    matrices = _matrices()
    if provider == "sharded":
        model = _safetensors(tmp_path_factory.mktemp("attention"), matrices)
    elif provider == "torch":
        model = _nanogpt(matrices, 2)
    else:
        model = _keras(matrices, 2)
    return Case(model, matrices, 2)


def _synthetic(frame):
    return frame.loc[frame.is_synthetic.eq(True) & frame.is_attention.eq(True)]


@pytest.fixture(scope="module")
def catalog(case):
    return _synthetic(ww.WeightWatcher(model=case.model).describe(
        attention_blocks=True, min_evals=1))


@pytest.fixture
def watcher(case):
    return ww.WeightWatcher(model=case.model)


def _target(catalog, pair="OV"):
    return catalog.loc[(catalog.attention_pair == pair)
                       & (catalog.attention_head_id == 1)
                       & (catalog.attention_block_id == 0)].iloc[0]


@pytest.mark.parametrize("method", ["describe", "analyze"])
def test_attention_unsupported_format(method):
    watcher = ww.WeightWatcher()
    with pytest.raises(ValueError):
        getattr(watcher, method)(model={"bad.weight": np.eye(32)}, attention_blocks=True)


@pytest.mark.parametrize("method", ["describe", "analyze"])
def test_attention_invalid_spectrum_option(watcher, method):
    with pytest.raises(ValueError):
        getattr(watcher, method)(attention_blocks=True, attention_spectrum="ambiguous")


def test_attention_single_block(tmp_path):
    model = _safetensors(tmp_path, _matrices(1))
    rows = _synthetic(ww.WeightWatcher(model=model).describe(attention_blocks=True))
    assert len(rows) == 4
    assert set(rows.attention_block_id) == {0}


def test_attention_multiple_blocks(case, catalog):
    assert set(zip(catalog.attention_block_id, catalog.attention_head_id, catalog.attention_pair)) == {
        (b, h, role) for b in range(len(case.matrices)) for h in range(case.heads)
        for role in ("QK", "OV")
    }


def _assert_block_order(frame, groups, readout=None):
    """Each group specifies the first ID, block name, native names and source keys."""
    assert frame.is_attention.dtype == frame.is_synthetic.dtype == bool
    expected = []
    for block, (first, prefix, names, sources) in enumerate(groups):
        expected.extend(enumerate(names, first))
        expected.extend((first + 4 + 2*h + j, f"{prefix}.head.{h}.{pair}")
                        for h in range(2) for j, pair in enumerate(("OV", "QK")))
        group = frame.loc[frame.attention_block_id.eq(block)]
        assert group.is_attention.all()
        assert group.attention_block_name.tolist() == [prefix] * 8
        assert group.is_synthetic.tolist() == [False] * 4 + [True] * 4
        native = group.iloc[:4]
        assert native.attention_projection.tolist() == list("QKVO")
        assert native.attention_source.tolist() == sources
        products = group.iloc[4:]
        assert list(zip(products.attention_head_id, products.attention_pair)) == [
            (0, "OV"), (0, "QK"), (1, "OV"), (1, "QK")]
    if readout is not None:
        expected.append((readout, "lm_head"))
        last = frame.iloc[-1]
        assert not last.is_attention and not last.is_synthetic
        assert pd.isna(last.attention_block_id) and pd.isna(last.attention_projection)
    assert list(zip(frame.layer_id, frame.name)) == expected
    return expected


@pytest.mark.parametrize("start", [0, 1], ids=["sharded-index", "custom-layer-map"])
def test_attention_sharded_block_order(tmp_path, start):
    from weightwatcher.constants import START_IDS

    matrices = _matrices()
    model = _safetensors(tmp_path, matrices, readout=np.eye(32, dtype="float32"))
    prefixes = [f"model.layers.{b}.self_attn" for b in range(2)]
    if start:
        # Override the shard index, still alternating between blocks.
        keys = [f"{p}.{r}_proj.weight" for r in "qovk" for p in prefixes]
        (tmp_path / "model.layer_map").write_text("\n".join(keys + ["lm_head.weight"]))

    groups = []
    for b, prefix in enumerate(prefixes):
        names = [f"{prefix}.{r}_proj" for r in "qkvo"]
        groups.append((start + 8*b, prefix, names, [name + ".weight" for name in names]))
    watcher = ww.WeightWatcher(model=model)
    opts = dict(attention_blocks=True, start_ids=start, min_evals=1)
    for frame in (watcher.describe(**opts), watcher.analyze(**opts, pl_package=None)):
        ordered = _assert_block_order(frame, groups, readout=start + 16)

    # Filtering must preserve assigned IDs, including intervening native and readout rows.
    for keep in ([5, 8, 15, 16], [4, 5, 6, 7, 12, 13, 14, 15]):
        selected = watcher.analyze(**opts, layers=[start + i for i in keep], pl_package=None)
        assert list(zip(selected.layer_id, selected.name)) == [ordered[i] for i in keep]
        assert selected.is_synthetic.tolist() == [".head." in ordered[i][1] for i in keep]
        assert selected.is_attention.tolist() == [i != 16 for i in keep]
    native = watcher.describe(attention_blocks=True, start_ids=start, min_evals=17)
    assert list(zip(native.layer_id, native.name)) == [row for row in ordered if ".head." not in row[1]]

    q, k, v, o = matrices[1]
    for i, target in ((8, q), (14, o[:, 16:] @ v[16:]), (15, q[16:].T @ k[16:])):
        for key in ordered[i]:
            weights = watcher.get_Weights(layer=key, attention_blocks=True, start_ids=start)
            assert_allclose(weights[0], target, rtol=3e-5, atol=3e-6)
        # Existing callers using the parameter dictionary keep the same IDs.
        old_api = watcher.get_Weights(layer=start + i, attention_blocks=True, params={START_IDS: start})
        assert_allclose(old_api[0], target, rtol=3e-5, atol=3e-6)
    esd = watcher.get_ESD(layer=start + 8, attention_blocks=True, start_ids=start)
    assert_allclose(esd[::-1], np.linalg.svd(q.astype(float), compute_uv=False)**2, rtol=1e-5)


def test_attention_torch_block_order():
    matrices = _matrices()
    watcher = ww.WeightWatcher(model=_nanogpt(matrices, heads=2))
    groups = []
    for block, first in enumerate((4, 14)):
        # PyTorch reserves IDs for the block and attention container modules.
        prefix = f"blocks.{block}.attn"
        names = [f"{prefix}.{r}_proj" for r in "qkv"] + [f"{prefix}.c_proj"]
        sources = [f"{prefix}.c_attn.weight"] * 3 + [f"{prefix}.c_proj.weight"]
        groups.append((first, prefix, names, sources))
    opts = dict(attention_blocks=True, min_evals=1)
    for frame in (watcher.describe(**opts), watcher.analyze(**opts, pl_package=None)):
        _assert_block_order(frame, groups)
    for i, matrix in enumerate(matrices[1], 14):
        assert_allclose(watcher.get_Weights(layer=i, attention_blocks=True)[0], matrix)
    original = watcher.describe(min_evals=1)
    assert list(zip(original.layer_id, original.name)) == [
        (4, "c_attn"), (5, "c_proj"), (8, "c_attn"), (9, "c_proj")]


def test_attention_keras_block_order():
    matrices = _matrices()
    watcher = ww.WeightWatcher(model=_keras(matrices, 2))
    frame = watcher.describe(attention_blocks=True, min_evals=1)
    groups = []
    for b in range(2):
        prefix = f"attention_{b}"
        names = [f"{prefix}.{r}_proj" for r in "qkvo"]
        first = int(frame.loc[frame.attention_block_id.eq(b), "layer_id"].iloc[0])
        groups.append((first, prefix, names, [name + ".weight" for name in names]))
    # The Dense readout remains an ordinary layer.
    assert not frame.iloc[-1].is_attention and not frame.iloc[-1].is_synthetic
    _assert_block_order(frame.iloc[:-1], groups)


def test_attention_describe_synthetic_layers(case, catalog):
    assert len(catalog) == 2 * len(case.matrices) * case.heads
    assert catalog.layer_id.is_unique and catalog.name.is_unique
    assert catalog.name.str.len().min() > 0
    assert (catalog.N > 0).all() and (catalog.M > 0).all()


def test_attention_incomplete_block(tmp_path):
    model = _safetensors(tmp_path, _matrices(1), omit="k")
    with pytest.warns(UserWarning):
        frame = ww.WeightWatcher(model=model).describe(attention_blocks=True)
    assert not frame.get("is_synthetic", pd.Series(dtype=bool)).any()


@pytest.mark.parametrize("role", ["OV", "QK"])
def test_attention_product(case, watcher, catalog, role):
    # Also exercises lookup after describe finished and retrieval across shards.
    left, right = case.pair(0, 1, role)
    row = _target(catalog, role)
    for key in (row["name"], int(row.layer_id)):
        weights = watcher.get_Weights(layer=key, attention_blocks=True)
        assert len(weights) == 1
        assert_allclose(weights[0], left @ right, rtol=3e-5, atol=3e-6)


@pytest.mark.parametrize("role", ["OV", "QK"])
@pytest.mark.parametrize("spectrum,power", [("squared", 2), ("singular", 1)])
def test_attention_spectrum(case, watcher, catalog, role, spectrum, power):
    row = _target(catalog, role)
    left, right = case.pair(0, 1, role)
    expected = np.linalg.svd(left.astype(float) @ right, compute_uv=False)[:left.shape[1]]
    options = {} if power == 2 else {"attention_spectrum": "singular"}
    values = watcher.get_ESD(layer=int(row.layer_id), attention_blocks=True, **options)
    assert_allclose(np.sort(values)[::-1], expected ** power, rtol=2e-4, atol=2e-6)
    data = watcher.analyze(attention_blocks=True, layers=[int(row.layer_id)],
                           pl_package=None, min_evals=1, **options)
    assert list(data.spectrum_type) == [spectrum]
    assert_allclose(data.lambda_max.iloc[0], expected[0] ** power, rtol=2e-4)


def test_attention_alignment(case, watcher, catalog):
    data = watcher.analyze(attention_blocks=True, pl_package=None, min_evals=1)
    synthetic = _synthetic(data)
    assert set(synthetic.layer_id) == set(catalog.layer_id)
    assert data.loc[~data.is_synthetic.eq(True), "alignment"].isna().all()
    for row in synthetic.itertuples():
        a, b = case.pair(int(row.attention_block_id), int(row.attention_head_id), row.attention_pair)
        ga, gb = a.T @ a, b @ b.T
        total = np.linalg.norm(a @ b, "fro") ** 2
        assert_allclose(row.alignment, total / (np.linalg.norm(ga) * np.linalg.norm(gb)), rtol=1e-4)
        assert_allclose(row.weighted_alignment, len(ga) * total / (ga.trace() * gb.trace()), rtol=1e-4)
        assert -1e-6 <= row.top_k_alignment <= 1 + 1e-6


def test_attention_summary_exclusion(watcher):
    data = watcher.analyze(attention_blocks=True, pl_package=None, min_evals=1)
    data.loc[data.is_synthetic.eq(True), "stable_rank"] = 1.e6
    ordinary = data.loc[~data.is_synthetic.eq(True)]
    assert not ordinary.empty
    assert_allclose(watcher.get_summary(data)["stable_rank"], ordinary.stable_rank.mean())
    assert_allclose(watcher.get_summary(data, include_synthetic=True)["stable_rank"],
                    data.stable_rank.mean())


def test_attention_disabled_regression(watcher):
    expected = watcher.analyze(min_evals=1, pl_package=None)
    actual = watcher.analyze(attention_blocks=False, min_evals=1, pl_package=None)
    pd.testing.assert_frame_equal(expected, actual, check_exact=False)


def test_attention_shakespeare_fused():
    matrices = _matrices(blocks=4, width=128)
    model = _nanogpt(matrices, heads=4)
    watcher = ww.WeightWatcher(model=model)
    catalog = _synthetic(watcher.describe(attention_blocks=True))
    assert len(catalog) == 32
    q, k, _, _ = matrices[3]
    row = catalog.loc[(catalog.attention_pair == "QK") & (catalog.attention_head_id == 3)
                      & (catalog.attention_block_id == 3)].iloc[0]
    weights = watcher.get_Weights(layer=int(row.layer_id), attention_blocks=True)
    assert_allclose(weights[0], q[-32:].T @ k[-32:], rtol=1e-4, atol=1e-6)


@_download
def test_attention_smollm2_grouped_query():
    from safetensors import safe_open
    folder = _snapshot("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2")
    watcher = ww.WeightWatcher(model=folder)
    catalog = _synthetic(watcher.describe(attention_blocks=True))
    assert len(catalog) == 30 * 9 * 2
    # Query 1 shares KV head 0 with queries 0 and 2.
    row = _target(catalog, "QK")
    with safe_open(str(Path(folder) / "model.safetensors"), framework="pt") as weights:
        q = weights.get_tensor("model.layers.0.self_attn.q_proj.weight").float().numpy()
        k = weights.get_tensor("model.layers.0.self_attn.k_proj.weight").float().numpy()
    actual = watcher.get_Weights(layer=int(row.layer_id), attention_blocks=True)
    assert_allclose(actual[0], q[64:128].T @ k[:64], rtol=1e-4, atol=1e-6)


@pytest.fixture
def restore_random():
    state = np.random.get_state()
    try:
        yield
    finally:
        np.random.set_state(state)


def test_attention_randomize(case, watcher, catalog, restore_random):
    a, b = case.pair(0, 1, "OV")
    product = a @ b
    rng = np.random.RandomState(314)
    expected = []
    for _ in range(5 if product.shape[0] < 100 else 1):
        flat = product.flatten()
        rng.shuffle(flat)
        shuffled = flat.reshape(product.shape)
        expected.extend(np.linalg.svd(shuffled.astype(float), compute_uv=False) ** 2)
    np.random.seed(314)
    observed = watcher.get_ESD(layer=int(_target(catalog).layer_id), random=True,
                               attention_blocks=True)
    assert_allclose(np.sort(observed), np.sort(expected), rtol=5e-4, atol=1e-5)


def test_attention_correlation_traps(case, watcher, catalog, restore_random):
    # Reproduce the randomized MP reference independently using a real dense layer.
    torch = pytest.importorskip("torch")
    a, b = case.pair(0, 1, "OV")
    width = a.shape[0]
    dense = torch.nn.Sequential(torch.nn.Linear(width, width, bias=False))
    with torch.no_grad():
        dense[0].weight.copy_(torch.from_numpy(a @ b))
    np.random.seed(20)
    control = ww.WeightWatcher(model=dense).analyze(traps=True, pl_package=None)
    np.random.seed(20)
    actual = watcher.analyze(attention_blocks=True, layers=[int(_target(catalog).layer_id)],
                             traps=True, pl_package=None)
    assert len(control) == len(actual) == 1
    assert_allclose(actual.max_rand_eval, control.max_rand_eval, rtol=1.e-4)
    assert actual.num_traps.iloc[0] == control.num_traps.iloc[0]


@pytest.mark.parametrize("spectrum,power", [("squared", 2), ("singular", 1)])
def test_attention_erg_gap(case, watcher, catalog, spectrum, power):
    from weightwatcher.RMT_Util import detX_constraint
    a, b = case.pair(0, 1, "OV")
    sv = np.linalg.svd(a.astype(float) @ b, compute_uv=False)[:a.shape[1]]
    rank, _ = detX_constraint(np.sort(sv ** power))
    result = watcher.analyze(attention_blocks=True, layers=[int(_target(catalog).layer_id)],
                             attention_spectrum=spectrum, ERG=True, pl_package="ww")
    assert len(result) == 1
    row = result.iloc[0]
    assert row.num_ERG_spikes == rank
    assert row.ERG_gap == rank - row.num_pl_spikes


def test_attention_override_preserves_ordinary_spectra(case, watcher):
    # Compare identical projection layouts. In attention mode a fused QKV is
    # exposed as three matrices, while ordinary analysis keeps the fused matrix.
    opts = dict(attention_blocks=True, min_evals=1, pl_package=None)
    baseline = watcher.analyze(**opts)
    data = watcher.analyze(**opts, attention_spectrum="singular")
    native = data.loc[~data.is_synthetic]
    reference = baseline.loc[~baseline.is_synthetic]
    assert list(zip(native.layer_id, native.name)) == list(zip(reference.layer_id, reference.name))
    assert_allclose(native.lambda_max.astype(float), reference.lambda_max.astype(float), rtol=1.e-5)

    # Native projections stay in squared units even with a singular product spectrum.
    projections = native.loc[native.is_attention]
    assert len(projections) == 4 * len(case.matrices)
    for row in projections.itertuples():
        matrix = case.matrices[int(row.attention_block_id), "QKVO".index(row.attention_projection)]
        assert_allclose(row.lambda_max, np.linalg.svd(matrix, compute_uv=False)[0] ** 2, rtol=1.e-4)


def test_compact_fit_and_energy(tmp_path, monkeypatch):
    from weightwatcher.attention import WWSyntheticLayer

    watcher = ww.WeightWatcher(model=_safetensors(tmp_path, _matrices(1, width=128)))
    catalog = watcher.describe(attention_blocks=True)
    ids = _synthetic(catalog).layer_id.tolist()
    opts = dict(layers=ids, attention_blocks=True, pl_package="sharp_mp", pl_backend="cpu")
    full = watcher.analyze(**opts)
    for row in full.itertuples():
        spectrum = watcher.get_ESD(layer=row.name, attention_blocks=True)
        p = spectrum / spectrum.sum()
        assert_allclose(row.energy_effective_rank, np.exp(-p @ np.log(p)))
        assert_allclose(row.alignment_pct, 100 * (row.weighted_alignment - 1))
        assert row.num_evals == row.attention_head_dim == 64

    def unexpected_product(*args, **kwargs):
        pytest.fail("Fit-only mode should not materialize a dense product")

    monkeypatch.setattr(WWSyntheticLayer, "set_weight_matrices", unexpected_product)
    compact = watcher.analyze(**opts, enable_stats=False)
    cols = ["name", "status", "alpha", "alignment", "sharp_mp_top_k",
            "sharp_mp_posterior_k", "sharp_mp_candidate_alpha"]
    pd.testing.assert_frame_equal(full[cols], compact[cols])


def test_attention_metadata_skips_payloads(tmp_path, monkeypatch):
    from weightwatcher import attention_sources

    def fail_read(*args):
        pytest.fail("Metadata discovery should not read a tensor")

    monkeypatch.setattr(attention_sources, "_disk_read", fail_read)
    watcher = ww.WeightWatcher(model=_safetensors(tmp_path, _matrices(1)))
    catalog = watcher.describe(attention_blocks=True)
    metadata = watcher.analyze(attention_blocks=True, pl_package=None, enable_stats=False)
    assert len(catalog) == 8
    assert catalog.name.tolist() == metadata.name.tolist()
    assert _synthetic(metadata).num_evals.tolist() == [16] * 4


def test_attention_change_of_basis(tmp_path):
    matrices = _matrices(1).astype(float)

    def inspect():
        watcher = ww.WeightWatcher(model=_safetensors(tmp_path, matrices))
        target = _target(watcher.describe(attention_blocks=True))
        args = dict(layer=target["name"], attention_blocks=True)
        return watcher.get_Weights(**args)[0], watcher.get_ESD(**args)

    product, esd = inspect()
    # In torch convention the shared basis acts on V from the left.
    scale = 2.0 ** np.arange(-8, 8)
    matrices[0, 2, 16:, :] *= scale[:, None]
    matrices[0, 3, :, 16:] /= scale
    transformed, new_esd = inspect()
    assert_allclose(transformed, product, atol=1e-12)
    assert_allclose(new_esd, esd, atol=1e-12)


def test_alignment_degenerate_cases():
    from weightwatcher.attention import _alignment

    identity = np.eye(16)
    assert np.isnan(_alignment(identity, np.zeros_like(identity))).all()
    cosine, weighted, top = _alignment(identity, identity)
    assert_allclose([cosine, weighted], [1., 1.])
    assert np.isnan(top)


def test_attention_single_file_and_explicit_heads(tmp_path):
    q, k, v, o = _matrices(1)[0]
    path = tmp_path / "block-0.safetensors"
    save_file({f"attn.{r}_proj.weight": a for r, a in zip("qkvo", (q, k, v, o))}, path)
    watcher = ww.WeightWatcher(model=path)
    with pytest.raises(ValueError, match="attention_blocks"):
        watcher.describe(num_heads=2)
    opts = dict(attention_blocks=True, num_heads=2)
    info = watcher.describe(**opts)
    assert list(info.layer_id) == list(range(8))
    row = _target(info)
    assert_allclose(watcher.get_Weights(layer=row["name"], **opts)[0], o[:, 16:] @ v[16:])
    assert watcher.get_ESD(layer=999, **opts) == []
    assert watcher.get_Weights(layer=None, **opts) == []
    assert len(watcher.describe()) == 4


@pytest.mark.parametrize("pair", ["OV", "QK"])
def test_attention_rotation(tmp_path, pair):
    matrices = _matrices(1).astype(float)
    watcher = ww.WeightWatcher(model=_safetensors(tmp_path, matrices))
    target = _target(watcher.describe(attention_blocks=True), pair)
    q, k, v, o = matrices[0]
    left, right = (o[:, 16:], v[16:, :]) if pair == "OV" else (q[16:, :].T, k[16:, :])
    u = np.linalg.qr(np.random.default_rng(2026).standard_normal((16, 16)))[0]

    def rotation(block, head, role, dim):
        assert (block, head, role, dim) == (0, 1, pair, 16)
        return u

    key = target["name"]
    options = dict(attention_blocks=True, attention_rotation=rotation)
    product = left @ u @ right
    expected = np.linalg.svd(product, compute_uv=False)[:16] ** 2
    assert_allclose(watcher.get_Weights(layer=key, **options)[0], product, atol=1e-12)
    assert_allclose(watcher.get_ESD(layer=key, **options), expected[::-1], atol=1e-12)
    row = watcher.analyze(layers=[key], attention_blocks=True,
                          attention_rotation=u, pl_package=None).iloc[0]
    assert row.attention_rotated
    assert_allclose(row.lambda_max, expected[0])
    assert_allclose(row.weighted_alignment,
                    16 * expected.sum() / ((left**2).sum() * (right**2).sum()))
    assert_allclose(watcher.get_Weights(layer=key, attention_blocks=True)[0], left @ right)


@pytest.mark.parametrize("bad", [np.eye(15), 2*np.eye(16), np.full((16, 16), np.nan)])
def test_attention_rotation_rejects_invalid_controls(tmp_path, bad):
    watcher = ww.WeightWatcher(model=_safetensors(tmp_path, _matrices(1)))
    key = _target(watcher.describe(attention_blocks=True))["name"]
    with pytest.raises(ValueError, match="attention_rotation"):
        watcher.get_ESD(layer=key, attention_blocks=True, attention_rotation=bad)


def test_attention_same_layer_number_and_hyphens(tmp_path):
    """A depth index can occur in both encoder and decoder paths."""
    weights = {}
    for label, matrices in zip(("encoder-stack", "decoder-stack"), _matrices()):
        for role, w in zip("qkvo", matrices):
            weights[f"{label}.layers.2.attn.{role}_proj.weight"] = w
    save_file(weights, tmp_path / "model.safetensors")
    watcher = ww.WeightWatcher(model=str(tmp_path))
    opts = dict(attention_blocks=True, num_heads=2, min_evals=1)
    frame = watcher.describe(**opts)
    assert frame.attention_block_id.nunique() == 2
    for label in ("encoder-stack", "decoder-stack"):
        name = f"{label}.layers.2.attn"
        block = frame[frame.attention_block_name == name]
        assert len(block) == 8 and block.attention_block_id.nunique() == 1
        keep = [f"{name}.k_proj", f"{name}.head.0.QK"]
        selected = watcher.analyze(**opts, layers=keep, pl_package=None)
        assert selected.name.tolist() == keep
        assert selected.attention_block_id.eq(block.attention_block_id.iloc[0]).all()
        assert selected.layer_id.tolist() == block.layer_id.iloc[[1, 5]].tolist()


def test_attention_rank_units(tmp_path):
    """Changing fit units leaves the actual matrix ranks and entropy unchanged."""
    watcher = ww.WeightWatcher(model=_safetensors(tmp_path, _matrices(1)))
    opts = dict(attention_blocks=True, min_evals=1, pl_package=None)
    squared = watcher.analyze(**opts)
    singular = watcher.analyze(**opts, attention_spectrum="singular")
    for column in ("stable_rank", "matrix_rank", "entropy", "energy_effective_rank"):
        assert_allclose(singular[column], squared[column], rtol=1.e-10)


def test_bare_root_does_not_hide_child_attention(tmp_path):
    tensors = {}
    for prefix, matrices in zip(("", "attention."), _matrices()):
        for role, matrix in zip("qkvo", matrices):
            tensors[f"{prefix}{role}_proj.weight"] = matrix
    save_file(tensors, tmp_path / "model.safetensors")
    watcher = ww.WeightWatcher(model=str(tmp_path))
    opts = dict(attention_blocks=True, num_heads=2, min_evals=1)
    catalog = watcher.describe(**opts)
    assert len(catalog) == 16 and catalog.name.is_unique
    assert catalog.attention_block_name.nunique() == 2
    assert sorted(catalog.groupby("attention_block_id").size()) == [8, 8]
    selected = watcher.analyze(**opts, layers=catalog[catalog.is_synthetic].layer_id.tolist(),
                               pl_package=None)
    assert selected.name.tolist() == catalog[catalog.is_synthetic].name.tolist()
