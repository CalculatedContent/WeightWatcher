"""Shared statistics and power-law fits can be turned off independently."""
from contextlib import ExitStack
from inspect import signature
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kurtosis

from weightwatcher import WeightWatcher, weightwatcher as api
from tests.test_joint_multi_fit import _model


OPTIONS = dict(min_evals=12, svd_method="accurate", plot=False, savefig=False)
SHARED = {
    "weight_mean", "weight_variance", "weight_excess_kurtosis",
    "has_esd", "sv_max", "sv_min", "rank_loss", "weak_rank_loss", "lambda_max",
    "norm", "log_norm", "spectral_norm", "log_spectral_norm", "matrix_rank",
    "entropy", "stable_rank", "original_rank", "rank_deficient",
    "energy_effective_rank", "energy_rank99", "rank_collapse",
}


def test_public_stats_defaults():
    parameters = signature(WeightWatcher.analyze).parameters
    assert parameters["enable_stats"].default is True
    assert parameters["tail_stats"].default is False


@pytest.mark.parametrize("package", [None, "ww"])
def test_default_statistics_and_reserved_tail_flag(package):
    watcher = WeightWatcher(model=_model("sharp_mp"))
    default = watcher.analyze(pl_package=package, **OPTIONS)
    assert SHARED <= set(default)
    for tail in (False, True):
        explicit = watcher.analyze(pl_package=package, enable_stats=True,
                                   tail_stats=tail, **OPTIONS)
        pd.testing.assert_frame_equal(explicit, default)


@pytest.mark.parametrize("filters", [{}, {"layers": [2]}])
def test_metadata_only_matches_describe_without_any_spectrum_or_fit(filters):
    watcher = WeightWatcher(model=_model("sharp_mp"))
    watcher.analyze(**OPTIONS)  # A previous fit must not leak into get_details().
    expected = watcher.describe(min_evals=OPTIONS["min_evals"], **filters)
    assert not expected.empty
    with ExitStack() as stack:
        for owner, names in [
            (watcher, ("apply_esd", "combined_eigenvalues", "apply_spectral_methods",
                       "apply_weight_statistics", "apply_normalize_Wmats", "apply_powerlaw",
                       "fit_powerlaw")),
            (api, ("svd_vals", "svd_values", "svd_reduced")),
        ]:
            for name in names:
                stack.enter_context(patch.object(owner, name, side_effect=AssertionError(name)))
        for tail in (False, True):
            actual = watcher.analyze(pl_package=None, enable_stats=False,
                                     tail_stats=tail, **filters, **OPTIONS)
            pd.testing.assert_frame_equal(actual, expected)
            pd.testing.assert_frame_equal(watcher.get_details(), expected)
            assert watcher.get_summary() == {}


@pytest.mark.parametrize("packages,labels", [("ww", False), (["sharp_mp", "ww"], True)])
def test_fit_without_statistics_reuses_one_spectrum_per_layer(packages, labels):
    watcher = WeightWatcher(model=_model("sharp_mp"))
    options = dict(OPTIONS, pl_package=packages, all_prefixes=labels,
                   fix_fingers=True, max_fingers=3)
    full = watcher.analyze(**options)
    assert SHARED <= set(full)
    expected = full.drop(columns=sorted(SHARED))
    with patch.object(watcher, "combined_eigenvalues", wraps=watcher.combined_eigenvalues) as svd, \
            patch.object(watcher, "apply_spectral_methods", side_effect=AssertionError("stats")), \
            patch.object(watcher, "apply_powerlaw", wraps=watcher.apply_powerlaw) as fit:
        result = watcher.analyze(enable_stats=False, **options)
    assert svd.call_count == len(full)
    prefixes = ("ww_mle_", "slp_mp_") if labels else ("",)
    assert fit.call_count == len(full) * len(prefixes)
    assert "num_evals" in result and SHARED.isdisjoint(result)
    for prefix in prefixes:
        for field in ("alpha", "raw_alpha", "alpha_weighted", "log_alpha_norm", "status"):
            assert prefix + field in result
    pd.testing.assert_frame_equal(result, expected, check_like=True)
    pd.testing.assert_frame_equal(watcher.get_details(), result)


@pytest.mark.parametrize("flag", ["enable_stats", "tail_stats"])
@pytest.mark.parametrize("value", [None, 0, 1, "false"])
def test_stats_flags_require_booleans_before_model_access(flag, value):
    watcher = WeightWatcher()
    with patch.object(watcher, "set_model_") as load, pytest.raises(ValueError, match=flag):
        watcher.analyze(**{flag: value})
    load.assert_not_called()


def _check_moments(row, values):
    values = np.asarray(values, dtype=np.float64).ravel()
    assert row["weight_mean"] == pytest.approx(values.mean())
    assert row["weight_variance"] == pytest.approx(values.var(ddof=0))
    assert row["weight_excess_kurtosis"] == pytest.approx(kurtosis(values, fisher=True))


def test_streamed_weight_statistics_pool_entries_instead_of_averaging_slices():
    # Strided arrays with unequal sizes, including one larger than a single block.
    weights = np.arange(180000, dtype=np.float32).reshape(600, 300)
    arrays = [weights[::-1, ::2], weights[:2, 1::2]]
    for w in arrays:
        w.flags.writeable = False
    stats = api.weight_statistics(arrays)
    _check_moments(stats, np.concatenate([w.ravel() for w in arrays]))


@pytest.mark.parametrize("constant", [0., .1, -2.])
def test_constant_layer_has_zero_variance_and_undefined_kurtosis(constant):
    stats = api.weight_statistics(np.full((9, 9), constant))
    assert stats["weight_mean"] == constant and stats["weight_variance"] == 0
    assert np.isnan(stats["weight_excess_kurtosis"])


def test_dense_weight_moments_exclude_bias_and_run_once_for_multiple_fits():
    torch = pytest.importorskip("torch")
    model = _model("sharp_mp")
    with torch.no_grad():
        model[0].bias = torch.nn.Parameter(torch.full((24,), 1e6, dtype=torch.float64))
    watcher = WeightWatcher(model=model)
    with patch.object(api, "weight_statistics", wraps=api.weight_statistics) as moments:
        rows = watcher.analyze(pl_package=["ww", "sharp_mp"], fix_fingers=True,
                               all_prefixes=True, max_fingers=1, **OPTIONS)
    assert moments.call_count == len(rows) == len(model)
    for i, layer in enumerate(model):
        _check_moments(rows.iloc[i], layer.weight.detach().numpy())
    assert not any(name.startswith(("ww_mle_weight_", "slp_mp_weight_")) for name in rows)


@pytest.mark.parametrize("pool, fft", [(True, False), (False, False), (True, True)])
def test_conv_weight_statistics_before_normalization_or_fft(pool, fft):
    torch = pytest.importorskip("torch")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(44)
        layer = torch.nn.Conv2d(8, 12, 2, bias=True)
        layer.bias.fill_(1000.)
        layer.weight[:, :, 0, 0].add_(1.)
    watcher = WeightWatcher(model=torch.nn.Sequential(layer))
    options = dict(pool=pool, conv2d_fft=fft, min_evals=1, svd_method="accurate", savefig=False)
    result = watcher.analyze(pl_package=None, **options)
    raw = layer.weight.detach().numpy()
    if pool:
        assert len(result) == 1
        _check_moments(result.iloc[0], raw)
    else:
        assert len(result) == 4
        for i, row in result.iterrows():
            _check_moments(row, raw[:, :, i // 2, i % 2])
    meta = watcher.analyze(pl_package=None, enable_stats=False, **options)
    pd.testing.assert_frame_equal(meta, watcher.describe(pool=pool, conv2d_fft=fft, min_evals=1))


def test_spectral_requests_can_run_independently_of_statistics():
    watcher = WeightWatcher(model=_model("sharp_mp"))
    options = dict(OPTIONS, pl_package=None, enable_stats=False)
    with patch.object(watcher, "apply_esd", side_effect=AssertionError("redundant ESD")):
        vectors = watcher.analyze(vectors=True, **options)
    assert SHARED.isdisjoint(vectors) and "num_vector_modes" in vectors
    erg = watcher.analyze(ERG=True, **options)
    assert SHARED.isdisjoint(erg) and "num_ERG_spikes" in erg
    assert "ERG_gap" not in erg


def test_delta_moments_use_update_matrix_before_normalization():
    torch = pytest.importorskip("torch")
    base = _model("sharp_mp")
    tuned = _model("sharp_mp")
    with torch.no_grad():
        tuned[0].weight.add_(.25)
        tuned[0].weight[0, 0].add_(3.)
    result = WeightWatcher().analyze(model=tuned, base_model=base, pl_package=None, **OPTIONS)
    expected = (tuned[0].weight - base[0].weight).detach().numpy()
    _check_moments(result.iloc[0], expected)
    assert result.iloc[1].weight_variance == 0
    assert np.isnan(result.iloc[1].weight_excess_kurtosis)


def test_packed_expert_metadata_never_reads_weights(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    weights = torch.arange(2 * 12 * 24, dtype=torch.float32).reshape(2, 12, 24)
    save_file({"layers.0.feed_forward.up_proj": weights}, str(tmp_path / "model.safetensors"))
    watcher = WeightWatcher(model=str(tmp_path))
    with patch.object(api.SafeTensorProjection, "get_weights_and_biases",
                      side_effect=AssertionError("loading expert weights")):
        meta = watcher.analyze(pl_package=None, enable_stats=False, tail_stats=True,
                               include_moe_experts=True, **OPTIONS)
        assert len(meta) == 2
        pd.testing.assert_frame_equal(meta, watcher.describe(include_moe_experts=True))
    rows = watcher.analyze(pl_package=None, include_moe_experts=True, **OPTIONS)
    for i, row in rows.iterrows():
        _check_moments(row, weights[i].numpy())
