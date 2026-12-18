"""Numerical checks against the full-spectrum AD screen in rg_optimizers #202."""
from pathlib import Path

import numpy as np
import pytest

from weightwatcher import WW_silverstein as ss


def test_full_ad_includes_both_endpoints_and_normalizes_by_sample_size():
    p = np.array([[0., .1, .2, .5, 1.], [.1, .3, .5, .7, .9]])
    expected = []
    for row in np.clip(p, 1e-12, 1. - 1e-12):
        n = len(row)
        total = sum((2 * i + 1) * np.log(x) + (2 * (n - i) - 1) * np.log(1 - x)
                    for i, x in enumerate(row))
        expected.append(-1. - total / n**2)
    np.testing.assert_allclose(ss._full_ad(p), expected, atol=1e-14)


@pytest.mark.parametrize("aspect,alpha", [(1., 1.1), (1/3, 2.), (.025, 6.5)])
def test_active_bisection_matches_dense_cpu_forward(aspect, alpha):
    tau = np.r_[1., 3. * np.exp(ss._LOG_QUANTILES / (alpha - 1))]
    weights = np.r_[.75, .25 * ss._MASSES]
    kwargs = dict(refine_bulk=True, bulk_points=2048)
    ref = ss._forward(tau, weights, aspect, np, **kwargs)
    got = ss._forward(tau, weights, aspect, np, active_only=True, **kwargs)
    assert ref[2] and got[2]
    np.testing.assert_array_equal(got[0], ref[0])
    np.testing.assert_array_equal(got[1], ref[1])


def test_muon_grid_matches_archived_winner_and_preserves_rejection():
    # rg_optimizers 9503cc3, grid/dyadic/out/matrices_AD.csv, row K1.
    path = Path(__file__).parent / "fixtures" / "muon_l1_k_spectrum.csv"
    x = np.loadtxt(path, skiprows=1)
    with pytest.raises(ss.NoValidStarts) as exc:
        ss.fit_silverstein(x[::-1], (128, 128), init="full_ad")
    d = exc.value.diagnostics
    assert d["alpha_at_bound"] and d["n_starts"] == 1
    assert d["init_source"] == "full_ad" and d["grid_candidates"] == 13300
    assert d["grid_null_model"] == "two_atom"
    assert d["grid_null_ad"] == pytest.approx(.0007231954546, abs=1e-10)
    assert d["grid_ad"] == pytest.approx(.001075881862, abs=1e-10)
    assert d["grid_null_ad"] < d["grid_ad"]
    center = [d[k + "_center"] for k in ss._SEED_KEYS]
    np.testing.assert_allclose(center, [6.5, 127/128, .3207956814, 20.], rtol=1e-8)
    # Reuse the dimensionless CDFs, while changing the input eigenvalue units.
    seed, scores = ss._full_ad_seed(x * 8, 1.)
    np.testing.assert_allclose(seed, [6.5, 127/128, center[2] * 8, 20.])
    assert scores["grid_ad"] == pytest.approx(d["grid_ad"], abs=1e-12)


def test_full_ad_exact_grid_population_and_single_refinement():
    tau = np.r_[1., 6. * np.exp(ss._LOG_QUANTILES / 1.5)]
    z, cdf, valid = ss._forward(tau, np.r_[.75, .25 * ss._MASSES], 1., np,
                                refine_bulk=True, bulk_points=2048)
    assert valid
    x = np.interp((np.arange(129) + .5) / 129, cdf, z)
    fit = ss.fit_silverstein(x, (129, 129), init="full_ad")
    assert fit["n_starts"] == fit["n_valid_starts"] == 1
    assert fit["grid_ad"] < fit["grid_null_ad"]
    np.testing.assert_allclose([fit[k + "_center"] for k in ss._SEED_KEYS],
                               [2.5, .25, 1., 6.], atol=1e-10)
    assert np.isfinite(fit["tail_ks"]) and fit["objective"] == "cdf"


def test_full_ad_cannot_anchor_scales_at_zero():
    with pytest.raises(ValueError, match="median"):
        ss.fit_silverstein(np.r_[np.zeros(25), np.arange(1., 21.)], (45, 50),
                           init="full_ad")
