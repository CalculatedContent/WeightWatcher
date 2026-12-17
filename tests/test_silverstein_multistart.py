"""The multi-start selector must compare the same observed tail for every fit."""
import numpy as np
import pytest

from weightwatcher import WeightWatcher, WW_sharp_mp as mp
from weightwatcher import WW_silverstein as ss


SEED = {"alpha": 2.5, "fraction": .2, "scale": 1., "onset_ratio": 2.}
BOUNDS = ((1.08, .001, .1, 1.), (6.5, .999, 20., 20.))


def test_exact_local_search():
    starts = list(ss._local_starts(tuple(SEED.values()), *BOUNDS, False))
    np.testing.assert_allclose(starts, [
        [2.5, .2, 1., 2.],
        [2., .2, 1., 2.], [3., .2, 1., 2.],
        [2.5, .1, 1., 2.], [2.5, .4, 1., 2.],
        [2.5, .2, .8, 2.], [2.5, .2, 1.25, 2.],
        [2.5, .2, 1., 1.6], [2.5, .2, 1., 2.5],
    ])


@pytest.mark.parametrize("center", BOUNDS)
def test_bound_starts_are_unique(center):
    starts = list(ss._local_starts(center, *BOUNDS, False))
    assert starts[0] == center and len(starts) == len(set(starts)) == 5
    assert np.all(np.array(starts) >= BOUNDS[0])
    assert np.all(np.array(starts) <= BOUNDS[1])


def test_tail_ks_matches_both_sides_of_ecdf_jumps():
    # The conditional model CDF is [.1, .4, .9].
    assert ss._conditional_ks(np.array([.5, .55, .70, .95])) == pytest.approx(2/3 - .4)
    assert ss._conditional_ks(np.array([.2, .76, .84, .92])) == pytest.approx(.7)
    assert np.isnan(ss._conditional_ks(np.ones(5)))
    assert np.isnan(ss._conditional_ks(np.array([.4, .6])))


def test_stratified_tail_quadrature():
    masses = ss._MASSES
    assert len(masses) == len(ss._LOG_QUANTILES) == 130
    assert np.all(masses > 0) and masses.sum() == pytest.approx(1.)
    np.testing.assert_allclose(1. - np.exp(-ss._LOG_QUANTILES),
                               np.cumsum(masses) - .5 * masses)


def test_selection_is_conditional_ks_then_cost(monkeypatch):
    # First four starts fail in different ways. Among eligible starts the
    # cheapest fit and smallest whole-spectrum KS both lose to the tail fit.
    seen = []
    def solve(y, n, omit, device, start, objective, **kwargs):
        i = len(seen)
        seen.append(start)
        if i == 0:
            raise ss._UnresolvedCDF()
        if i == 1:
            raise FloatingPointError()
        return dict(alpha=2. + i / 10, converged=i != 2, k=1 if i == 3 else 10,
                    cost=[0., 0., 0., 0., np.inf, 1., 2., 5., 3.][i], cdf_ks=i / 100,
                    index=i, alpha_init=start[0])

    def score(window, aspect, row):
        np.testing.assert_array_equal(window, np.arange(346., 386.))
        assert aspect == .375
        assert row["index"] >= 5
        return [np.nan, .2, .08, .08][row["index"] - 5]

    monkeypatch.setattr(ss, "_fit_one", solve)
    monkeypatch.setattr(ss, "_tail_score", score)
    r = ss.fit_silverstein(np.arange(2., 386.), (384, 1024), init=SEED)
    assert len(seen) == r["n_starts"] == 9
    assert r["index"] == 8 and r["tail_ks"] == .08 and r["cost"] == 3.
    assert r["n_valid_starts"] == 3 and r["tail_count"] == 39
    assert r["alpha_spread"] == pytest.approx(.2)


def test_no_valid_start(monkeypatch):
    def fail(*args, **kwargs):
        return dict(converged=False, k=12, cost=.001)
    monkeypatch.setattr(ss, "_fit_one", fail)
    with pytest.raises(ValueError, match="No valid Silverstein"):
        ss.fit_silverstein(np.arange(1., 33.), (32, 64), init=SEED)

    details = {}
    result = WeightWatcher().fit_powerlaw(
        np.arange(1., 33.), plot=False, pl_package="silverstein",
        matrix_shape=(32, 64), silverstein_init=SEED, silverstein_details=details)
    assert result[-2] == "failed" and details["silverstein_n_starts"] == 9
    assert details["silverstein_init_source"] == "explicit"
    assert details["silverstein_n_valid_starts"] == 0
    assert details["silverstein_tail_count"] == 4


def test_threshold_ties_and_minimum_window(monkeypatch):
    def solve(*args, **kwargs):
        return dict(alpha=2., converged=True, k=2, cost=.01)
    def score(window, aspect, row):
        np.testing.assert_array_equal(window, [27., 30., 31.])
        return .1
    monkeypatch.setattr(ss, "_fit_one", solve)
    monkeypatch.setattr(ss, "_tail_score", score)
    y = np.r_[np.arange(1., 28.), 27., 27., 30., 31.]
    assert ss.fit_silverstein(y, (31, 42), init=SEED)["tail_count"] == 2
    with pytest.raises(ValueError, match="strict exceedances"):
        ss.fit_silverstein(np.ones(20), (20, 25), init=SEED)


def test_slope_parameters_use_true_aspect_and_retained_scale(monkeypatch):
    def slope(x, shape, backend):
        np.testing.assert_array_equal(x, np.arange(1., 49.))
        assert shape == (48, 80)
        assert backend == "cpu"
        return dict(converged=True, alpha=1.05, tail_weight=.0005, bulk_mean=2.,
                    tail_onset=1.9, q=.2, posterior_k=29)
    monkeypatch.setattr(mp, "fit_sharp_mp", slope)
    def solve(y, n, omit, device, start, objective, **kwargs):
        assert objective == "cdf"
        assert start == (1.08, .001, 2., 1.)
        return dict(alpha=2., converged=True, k=4, cost=.04)
    monkeypatch.setattr(ss, "_fit_one", solve)
    monkeypatch.setattr(ss, "_tail_score", lambda *args: .1)
    r = ss.fit_silverstein(np.arange(50., 0., -1), (80, 50), omit_top=2,
                           init={"local_search": False})
    assert r["init_clipped"] and r["init_raw"] == 1.05
    assert r["fraction_center"] == .001 and r["onset_ratio_center"] == 1.


@pytest.mark.parametrize("field,bad", [
    ("alpha", np.nan), ("alpha", .9), ("tail_weight", np.nan),
    ("tail_weight", 1.), ("bulk_mean", 0.), ("tail_onset", np.inf),
])
def test_unusable_slope_does_not_enter_solver(monkeypatch, field, bad):
    seed = dict(converged=True, alpha=2., tail_weight=.25, bulk_mean=1., tail_onset=2.)
    seed[field] = bad
    monkeypatch.setattr(mp, "fit_sharp_mp", lambda *a, **kw: seed)
    with pytest.raises(ValueError, match="Slope-MP"):
        ss.fit_silverstein(np.arange(1., 33.), (32, 64))


@pytest.mark.parametrize("backend", ["cpu", "jax_cpu"])
def test_recover_known_population_and_replay_winner(backend):
    if backend == "jax_cpu":
        pytest.importorskip("jax")
    tau, w = ss._population(np.array([2., .3, 0., np.log(1.5)]), np)
    z, F = ss.silverstein_cdf(tau, w, .5)
    x = np.interp((np.arange(128) + .5) / 128, F, z)
    r = ss.fit_silverstein(x, (128, 256), backend=backend)
    assert r["init_source"] == "sharp_mp" and r["fit_backend"] == backend
    assert r["cdf_ks"] < .03 and r["alpha"] == pytest.approx(2., abs=.01)
    assert r["score"] == pytest.approx(4 * r["cdf_rmse"])
    assert r["tail_count"] == 13 and 0 <= r["tail_ks"] <= 1
    start = {name: r[name + "_init"] for name in SEED}
    result = ss.fit_silverstein(x, (128, 256), backend=backend,
                                init=dict(start, local_search=False))
    assert result["init_source"] == "explicit" and result["n_starts"] == 1
    for key in ("alpha", "cost", "k", "tail_ks", "cdf_ks"):
        assert result[key] == pytest.approx(r[key], rel=1.e-6)


@pytest.mark.parametrize("aspect", [.25, .5, 1.])
def test_cdf_grid_resolves_mp_bulk_at_fixed_size(aspect):
    """Repeated unit atoms must yield the analytic MP curve."""
    from weightwatcher.WW_silverstein import _forward
    from weightwatcher.WW_sharp_mp import mp_table
    x, ref = mp_table(aspect)
    atoms = np.ones(41)
    weights = atoms / len(atoms)
    old, old_cdf, ok = _forward(atoms, weights, aspect, np)
    new, new_cdf, valid = _forward(atoms, weights, aspect, np, refine_bulk=True)
    assert ok and valid and len(new) == len(old)
    assert np.all(np.diff(new_cdf) >= 0)
    old_error = np.max(np.abs(np.interp(x, old, old_cdf) - ref))
    new_error = np.max(np.abs(np.interp(x, new, new_cdf) - ref))
    assert new_error < .001
    assert new_error < old_error / 4


def test_refinement_preserves_small_aspect_grid():
    from weightwatcher.WW_silverstein import _forward
    tau = np.array([1., 3., 5.])
    w = np.array([.75, .15, .1])
    old = _forward(tau, w, .01, np)
    new = _forward(tau, w, .01, np, refine_bulk=True)
    for a, b in zip(old, new):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("bound", [1.08, 6.5])
def test_bound_winner_does_not_promote_runner_up(monkeypatch, bound):
    def solve(y, n, omit, device, start, objective, **kwargs):
        pinned = start[0] == SEED["alpha"]
        return dict(alpha=bound if pinned else start[0], alpha_at_bound=pinned,
                    converged=True, k=10, cost=.01)

    monkeypatch.setattr(ss, "_fit_one", solve)
    monkeypatch.setattr(ss, "_tail_score", lambda w, c, r: .01 if r["alpha_at_bound"]
                        else 1. / r["alpha"])
    with pytest.raises(ss.NoValidStarts, match="unresolved") as error:
        ss.fit_silverstein(np.arange(1., 33.), (32, 32), init=SEED)
    assert error.value.diagnostics["tail_ks"] == .01
    assert error.value.diagnostics["n_valid_starts"] == 9


def test_all_pinned_fails_but_fixed_bound_is_allowed(monkeypatch):
    def solve(*args, **kwargs):
        return dict(alpha=6.5, alpha_at_bound=True, converged=True, k=10, cost=.01)

    monkeypatch.setattr(ss, "_fit_one", solve)
    monkeypatch.setattr(ss, "_tail_score", lambda *args: .01)
    y = np.arange(1., 33.)
    init = dict(SEED, alpha=6.5, local_search=False)
    details = {}
    result = WeightWatcher().fit_powerlaw(
        y, plot=False, pl_package="silverstein", matrix_shape=(32, 32),
        silverstein_init=init, silverstein_details=details)
    assert result[-2] == "failed"
    assert details["silverstein_alpha_at_bound"]
    assert details["silverstein_n_valid_starts"] == 1
    assert "alpha bound" in details["silverstein_error"]
    assert ss.fit_silverstein(y, (32, 32), init=init, fix_alpha=True)["alpha"] == 6.5
