"""Offline OpenSci regression against the frozen WeightWatcher 0.9.5 pilot.

Set WW_OPENSCI_ARCHIVE to OpenSci_VO_QK_experiment.zip. Reproduce the pilot
with its pinned NumPy 2.3.5 and SciPy 1.17.0. No network access or
archive code execution. The QR factors preserve all nonzero singular values
and the shared-space Gram matrices. Draw zero is the learned product.
Draw one inserts the original Haar rotation between the compact factors.
"""
import io
import json
import os
import zipfile

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from safetensors.numpy import save_file

import weightwatcher as ww


@pytest.fixture(scope="module")
def opensci():
    archive = os.getenv("WW_OPENSCI_ARCHIVE")
    if not archive:
        pytest.skip("set WW_OPENSCI_ARCHIVE to OpenSci_VO_QK_experiment.zip")
    with zipfile.ZipFile(archive) as z:
        with z.open("results/head_fits.csv.gz") as f:
            fits = pd.read_csv(f, compression="gzip")
        fits = fits[fits.draw.isin([0, 1])].set_index(
            ["size", "step", "block", "head", "product", "draw"]
        )
        with np.load(io.BytesIO(z.read("results/product_spectra.npz")), allow_pickle=False) as data:
            spectra = {(*map(int, k[:4]), k[4]): v[:2].copy() for k, v in
                       zip(data["index"], data["lambda_sq"])}
        with z.open("results/checkpoint_comparisons.csv") as f:
            means = pd.read_csv(f)
        means = means[(means.cohort == "pilot") & (means.method == "rank_arithmetic")]
        assert len(spectra) == 360 and len(fits) == 720 and len(means) == 30
        yield z, fits, spectra, means.set_index(["size", "step", "product"])


def _checkpoint(z, directory, size, step):
    # Stack four 64-wide sampled heads. Trailing zero rows embed each R
    # isometrically into width 256 without changing its Gram matrix.
    weights, heads = {}, {}
    for block in ((0, 12, 23) if size == 1700 else (0, 11, 21)):
        key = f"cache/pile_{size}_{step}_{block}.npz"
        with np.load(io.BytesIO(z.read(key)), allow_pickle=False) as data:
            heads[block] = data["ix"]
            for role in "qkvo":
                r = np.concatenate(data[role], axis=1)
                x = np.pad(r, ((0, 192), (0, 0)))
                name = f"model.layers.{block}.self_attn.{role}_proj.weight"
                weights[name] = np.ascontiguousarray(x if role == "o" else x.T)
    save_file(weights, directory / "model.safetensors")
    (directory / "config.json").write_text(json.dumps({
        "model_type": "opensci", "num_attention_heads": 4,
        "num_key_value_heads": 4, "hidden_size": 256,
    }))
    return heads


def _rotation(size, block, head, pair, dim):
    # The pilot uses the same draw over all five steps of a head trajectory.
    seed = np.random.SeedSequence([114271, size, block, int(head), int(pair == "QK"), 1, 0])
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((dim, dim)))
    return q * np.where(np.diag(r) < 0, -1., 1.)


@pytest.mark.parametrize("size", [130, 400, 1700])
@pytest.mark.parametrize("step", range(56000, 72001, 4000))
@pytest.mark.parametrize("draw", [0, 1], ids=["learned", "rotated"])
def test_opensci_products(opensci, tmp_path, size, step, draw):
    z, fits, spectra, means = opensci
    heads = _checkpoint(z, tmp_path, size, step)

    def rotation(block, head, pair, dim):
        return _rotation(size, block, heads[block][head], pair, dim)

    options = {"attention_blocks": True}
    if draw:
        options["attention_rotation"] = rotation
    watcher = ww.WeightWatcher(model=str(tmp_path))
    catalog = watcher.describe(attention_blocks=True)
    ids = catalog.loc[catalog.is_synthetic, "layer_id"].astype(int).tolist()
    details = watcher.analyze(layers=ids, pl_package="sharp_mp", pl_backend="cpu",
                              svd_method="accurate", **options)
    assert len(ids) == len(details) == details.layer_id.nunique() == 24
    selected = {"VO": [], "QK": []}
    for row in details.itertuples():
        block = int(row.attention_block_id)
        head = heads[block][int(row.attention_head_id)]
        role = {"OV": "VO", "QK": "QK"}[row.attention_pair]
        key = size, step, block, head, role
        target = fits.loc[key + (draw,)]
        esd = watcher.get_ESD(layer=int(row.layer_id), **options)
        assert_allclose(np.sort(esd)[::-1], spectra[key][draw], rtol=1e-9, atol=1e-10)
        assert_allclose(row.energy_effective_rank, target.effective_rank, rtol=1e-9)
        assert_allclose(row.alignment_pct, 100 * target.alignment, atol=1e-9)
        assert row.sharp_mp_top_k == target.k
        assert row.sharp_mp_posterior_k == target.posterior_k
        assert row.sharp_mp_converged == target.converged
        assert_allclose(row.sharp_mp_candidate_alpha, target.raw_alpha, rtol=1e-6)
        eligible = row.status == "success" and row.sharp_mp_top_k > 0
        assert eligible == target.eligible
        if eligible:
            assert_allclose(row.alpha, target.alpha, rtol=1e-6)
        if draw == 0 and target.pilot:
            assert eligible
            selected[role].append((row.alpha, row.energy_effective_rank))

    # Only draw zero has checkpoint-level references. The archive's
    # randomized column pools many draws, not just the first.
    if draw == 0:
        for role, values in selected.items():
            ref = means.loc[size, step, role]
            assert len(values) == ref.heads
            alpha, rank = np.asarray(values).T
            assert_allclose(np.average(alpha, weights=rank), ref.learned, rtol=1e-6)


def test_opensci_vo_study():
    """Refit the wider VO archive, which contains spectra but no raw weights."""
    from scipy.stats import spearmanr
    from weightwatcher.WW_sharp_mp import fit_sharp_mp

    archive = os.getenv("WW_OPENSCI_STUDY")
    if not archive:
        pytest.skip("set WW_OPENSCI_STUDY to GPT_VO_study.zip for the full VO refit")

    with zipfile.ZipFile(archive) as z:
        def table(name):
            with z.open(f"out/{name}.csv") as f:
                rows = pd.read_csv(f, low_memory=False)
            return rows[rows.family == "OpenSci"].copy()

        heads = table("head_results")
        means = table("trajectories")
        runs = table("GPT_VO_runs").set_index("series")
        spectra = io.BytesIO(z.read("spectra.zip"))

    means = means[(means.window == "all") & (means.cohort == "VO_k2")].set_index("id").sort_index()
    assert len(heads) == 14316 and len(means) == 1193 and len(runs) == 33
    results = []
    with zipfile.ZipFile(spectra) as checkpoints:
        for key, group in heads.groupby("id", sort=False):
            with np.load(io.BytesIO(checkpoints.read(key + ".npz")), allow_pickle=False) as data:
                vo, v, o = data["VO"], data["V"], data["O"]
            assert len(vo) == len(group) == len(v) == len(o)
            for ix, spectrum, val, out in zip(group.index, vo, v, o):
                dim = len(spectrum)
                fit = fit_sharp_mp(spectrum, (dim, dim), backend="cpu")
                valid = (fit["converged"] and np.isfinite(fit["alpha"]) and fit["alpha"] > 1
                         and np.isfinite(fit["tail_ks"]) and fit["k"] > 0)
                p = spectrum[spectrum > 0] / spectrum.sum()
                results.append(dict(
                    ix=ix, valid=valid, k=fit["k"], posterior_k=fit["posterior_k"],
                    raw_alpha=fit["alpha"], alpha=fit["alpha"] if valid else np.nan,
                    effective_rank=np.exp(-p @ np.log(p)), trace=spectrum.sum(),
                    alignment_pct=100 * (dim * spectrum.sum() / (val.sum() * out.sum()) - 1),
                ))

    observed = pd.DataFrame(results).set_index("ix").loc[heads.index]
    for column in observed:
        assert_allclose(observed[column], heads[column], equal_nan=True, atol=1e-10,
                        rtol=1e-7 if "alpha" in column else 1e-9, err_msg=column)
    # Recreate the study's fixed cohort, requiring k >= 2 at every checkpoint.
    observed = observed.join(heads[["id", "series", "block", "head"]])
    observed["eligible"] = observed.valid & (observed.k >= 2)
    keep = observed.groupby(["series", "block", "head"]).eligible.transform("all")
    matched = observed[keep]
    assert means.heads.equals(matched.groupby("id").size())
    for column in ("alpha", "alignment_pct"):
        weighted = matched[column] * matched.effective_rank
        mean = weighted.groupby(matched.id).sum() / matched.groupby("id").effective_rank.sum()
        assert_allclose(mean, means[column], rtol=1e-7, atol=1e-9)
        for series, group in means.groupby("series"):
            rho = spearmanr(group.ppl, mean.loc[group.index]).statistic
            assert_allclose(rho, runs.loc[series, column + "_rho"], atol=1e-8, rtol=1e-8)
