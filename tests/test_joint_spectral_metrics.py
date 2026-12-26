"""Rank and energy describe the complete spectrum, independent of any tail fit."""
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from weightwatcher import WeightWatcher, weightwatcher as api
from tests.test_joint_multi_fit import _model


RANK_FIELDS = ["original_rank", "rank_deficient", "energy_effective_rank",
               "energy_rank99", "rank_collapse"]


@pytest.mark.parametrize("values,deficient,rank99,collapsed", [
    ([6.5, 0., 93., .5], True, 2, False),     # unsorted, with a small nonzero mode
    ([1., 1e-12, 1., 1.], True, 3, False),   # exactly at the relative cutoff
    ([1.] + [1e-7] * 19, False, 1, True),    # concentrated energy at full rank
    ([1., 1.] + [0.] * 18, True, 2, True),   # effective rank / dimension = 0.10
    ([0.] * 20, True, 0, True),
])
def test_rank_metrics_on_unfitted_layer_at_multiple_scales(values, deficient, rank99, collapsed):
    watcher = WeightWatcher()
    x = np.asarray(values)
    # The eigenvalues already represent squared singular values.
    p = x[x > 0] / x.sum() if x.any() else np.array([])
    expected = np.exp(-np.sum(p * np.log(p))) if p.size else 0.
    for scale in (2.**-40, 1., 2.**40):
        layer = api.WWLayer(api.FrameworkLayer(None, 1, "rank"), make_weights=False)
        layer.N = 2 * len(x)
        layer.evals = x * scale
        watcher.apply_spectral_methods(layer)
        assert all(layer.columns.count(key) == 1 for key in RANK_FIELDS)
        assert layer.original_rank == len(x)
        assert layer.rank_deficient == deficient
        assert layer.energy_effective_rank == pytest.approx(expected, rel=1e-12)
        assert layer.energy_rank99 == rank99
        assert layer.rank_collapse == collapsed
        np.testing.assert_array_equal(layer.evals, x * scale)


def test_full_spectrum_metrics_survive_clipping_failed_fits_and_prefixes():
    watcher = WeightWatcher(model=_model("sharp_mp"))
    options = dict(min_evals=12, svd_method="accurate", plot=False, savefig=False)
    with patch.object(watcher, "apply_powerlaw") as visitor, \
            patch.object(watcher, "fit_powerlaw") as solver:
        shared = watcher.analyze(pl_package=None, **options)
        visitor.assert_not_called()
        solver.assert_not_called()

    # Both spectra have length 24. Only ten modes in the second carry energy.
    assert shared.original_rank.tolist() == shared.num_evals.tolist() == [24, 24]
    assert shared.rank_deficient.tolist() == [False, True]
    assert shared.rank_collapse.tolist() == [False, False]
    assert 1 < shared.energy_effective_rank.iloc[1] < 10
    assert shared.energy_rank99.iloc[1] == 9

    default = watcher.analyze(**options)
    init = dict(alpha=2.4, fraction=.3, scale=1., onset_ratio=1.5, local_search=False)
    silver = watcher.analyze(pl_package="silverstein", silverstein_init=init, **options)
    # Check both the visitor and solver module during the clipping search.
    with patch.object(api, "spectral_rank_metrics", wraps=api.spectral_rank_metrics) as ranks, \
            patch("weightwatcher.RMT_Util.spectral_rank_metrics",
                  side_effect=AssertionError("unexpected rank recomputation")):
        multi = watcher.analyze(pl_package=["ww", "sharp_mp", "silverstein"],
                                all_prefixes=True, fix_fingers=True, max_fingers=1,
                                silverstein_init=init, **options)
    assert ranks.call_count == len(shared)
    assert multi.slp_mp_num_fingers.iloc[0] == 1
    assert multi.slv_stn_status.iloc[1] == "failed"
    assert multi.slv_stn_fit_rank.iloc[1] == 10
    for frame in (shared, default, silver, multi):
        assert frame.columns.is_unique
        pd.testing.assert_frame_equal(frame[RANK_FIELDS], shared[RANK_FIELDS])
        # No aliases, including silverstein_* and slv_stn_*, for shared metrics.
        assert not any(key.endswith("_" + field) for field in RANK_FIELDS for key in frame)

def test_legacy_norm_visitor_handles_a_prefitted_layer_and_inverse_poles():
    layer = api.WWLayer(api.FrameworkLayer(None, 1, "demo"), make_weights=False)
    layer.N = 3
    layer.evals = np.array([1., 4., 9.])
    layer.add_column("alpha", 2.)
    watcher = WeightWatcher()
    watcher.apply_norm_metrics(layer)
    assert layer.alpha_weighted == pytest.approx(2 * np.log10(9.))
    assert layer.log_alpha_norm == pytest.approx(np.log10(98.))
    diagnostics = api.spectral_rank_metrics(np.array([1., 4., np.inf]))
    assert diagnostics["original_rank"] == 3
    assert all(np.isnan(value) for key, value in diagnostics.items() if key != "original_rank")
