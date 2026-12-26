"""Silverstein clipping must retain the chosen population fit and its diagnostics."""
from unittest.mock import patch

import numpy as np
import pytest

from weightwatcher import WeightWatcher, WW_silverstein as ss


SHAPE = (64, 128)
INIT = dict(alpha=2., fraction=.3, scale=1., onset_ratio=1.5, local_search=False)


@pytest.fixture(scope="module")
def spectrum():
    # Deterministic quantiles from a point mass and 40 Pareto population atoms.
    u = (np.arange(40) + .5) / 40
    z, cdf = ss.silverstein_cdf(np.r_[1., 1.5 / (1. - u)], np.r_[.7, np.full(40, .3 / 40)], .5)
    return np.interp((np.arange(64) + .5) / 64, cdf, z)


@pytest.fixture(scope="module")
def references(spectrum):
    # Keep real rank, CDF and optimization diagnostics for every possible winner.
    return [ss.fit_silverstein(spectrum, SHAPE, omit_top=n, init=INIT.copy(),
                               objective="joint", onset_l2=.001) for n in range(3)]


@pytest.mark.parametrize("limit,expected", [(1, 0), (3, 2)])
def test_clip_selects_first_qualifying_silverstein_refit(spectrum, references, limit, expected):
    calls = []
    # The first drop equals the threshold. Only the second exceeds it.
    alphas = (3.75, 3.25, 3.)

    def solve(eigenvalues, matrix_shape, *, omit_top, backend, init, objective,
              fix_alpha=False, onset_l2=0.):
        np.testing.assert_array_equal(eigenvalues, spectrum)
        assert tuple(matrix_shape) == SHAPE
        assert backend == "gpu" and init == INIT and objective == "joint"
        assert not fix_alpha and onset_l2 == .001
        calls.append(omit_top)
        return dict(references[omit_top], alpha=alphas[omit_top],
                    population_alpha=alphas[omit_top], fit_backend=backend)

    details = {}
    with patch.object(ss, "fit_silverstein", side_effect=solve):
        result = WeightWatcher().fit_powerlaw(
            spectrum.copy(), matrix_shape=SHAPE, plot=False, pl_package="silverstein",
            pl_backend="gpu", silverstein_init=INIT.copy(), silverstein_objective="joint",
            silverstein_onset_l2=.001, silverstein_details=details,
            fix_fingers="clip_xmax", max_fingers=limit, finger_thresh=.5)

    assert calls == ([0, 1] if limit == 1 else [0, 1, 2])
    alpha, _, xmin, xmax, D, _, k, fingers, raw, status, _ = result
    assert status == "success" and raw == alphas[0]
    assert fingers == details["silverstein_omitted_top"] == expected
    assert fingers == np.count_nonzero(spectrum > xmax)
    assert alpha == details["silverstein_population_alpha"] == alphas[expected]
    chosen = references[expected]
    assert xmin == details["silverstein_empirical_cutoff"] == chosen["empirical_cutoff"]
    assert k == details["silverstein_population_k"] == chosen["k"]
    assert D == details["silverstein_cdf_ks"] == chosen["cdf_ks"]
    assert details["silverstein_fit_rank"] == SHAPE[0] - expected
    assert details["silverstein_original_rank"] == SHAPE[0]
    assert details["silverstein_q"] == chosen["q"]
    assert details["silverstein_objective"] == "joint"
    assert details["pl_backend_used"] == "gpu"


def test_high_threshold_keeps_real_untrimmed_silverstein_fit(spectrum):
    torch = pytest.importorskip("torch")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        layer = torch.nn.Linear(128, 64, bias=False, dtype=torch.float64)
        layer.weight.zero_()
        layer.weight[:, :64].copy_(torch.diag(torch.from_numpy(np.sqrt(spectrum))))
    watcher = WeightWatcher(model=torch.nn.Sequential(layer))
    row = watcher.analyze(
        pl_package="silverstein", silverstein_init=INIT.copy(), svd_method="accurate",
        fix_fingers="clip_xmax", max_fingers=1, finger_thresh=100.,
        plot=False, savefig=False).iloc[0]
    assert row.status == "success" and row.silverstein_converged
    assert row.num_fingers == row.silverstein_omitted_top == 0
    assert row.raw_alpha == row.alpha == row.silverstein_population_alpha
    assert row.xmax == pytest.approx(spectrum.max(), rel=1e-6)
    assert row.silverstein_fit_rank == row.silverstein_original_rank == SHAPE[0]
    assert row.D == row.silverstein_cdf_ks
    assert row.num_pl_spikes == row.silverstein_population_k
    assert row.silverstein_init_source == "explicit" and row.silverstein_n_starts == 1
    assert row.pl_backend_used == "cpu"


@pytest.mark.parametrize("alias", [True, "clip_xmax"])
def test_fixed_alpha_cannot_be_used_for_an_alpha_drop(alias):
    watcher = WeightWatcher()
    with patch.object(watcher, "make_layer_iterator") as layers, \
            pytest.raises(ValueError, match="silverstein_fix_alpha"):
        watcher.analyze(pl_package="silverstein", silverstein_fix_alpha=True, fix_fingers=alias)
    layers.assert_not_called()
