import numpy as np
import pytest
from weightwatcher import WeightWatcher
from weightwatcher.WW_silverstein import fit_silverstein, DEFAULT_ALPHA_STARTS


@pytest.mark.parametrize("init", [[], [1.4, np.nan], 7., 1., [[2.4]]])
def test_start_validation(init):
    with pytest.raises(ValueError, match="alpha_init"):
        fit_silverstein(np.arange(1, 33), (32, 64), alpha_init=init)


def test_multistart_selection():
    x = np.geomspace(.1, 20., 64)
    starts = [1.5, 2.4, 4.]
    rows = [fit_silverstein(x, (64, 128), alpha_init=a) for a in starts]
    ok = [r for r in rows if r['converged'] and r['k'] >= 2]
    best = min(ok, key=lambda r: r['cost'])
    multi = fit_silverstein(x, (64, 128), alpha_init=starts[::-1])
    assert multi['alpha_init'] == best['alpha_init']
    assert multi['alpha'] == pytest.approx(best['alpha'])
    assert multi['cost'] == pytest.approx(best['cost'])
    assert multi['n_valid_starts'] == len(ok)
    assert multi['alpha_spread'] == pytest.approx(np.ptp([r['alpha'] for r in ok]))


def test_analyze_default_and_legacy():
    torch = pytest.importorskip('torch')
    layer = torch.nn.Linear(96, 48, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(np.random.default_rng(17).normal(size=(48, 96))))
    watcher = WeightWatcher(model=torch.nn.Sequential(layer))
    def analyze(init):
        return watcher.analyze(pl_package='silverstein', silverstein_alpha_init=init,
                               plot=False, savefig=False).iloc[0]
    legacy = analyze(2.4)
    default = analyze(None)
    assert legacy.silverstein_n_starts == 1
    assert legacy.silverstein_alpha_init == 2.4
    assert default.silverstein_n_starts == 1
    assert default.silverstein_init_source in ("sharp_mp", "mle")
    assert default.silverstein_objective == "joint"
    multi = analyze("multistart")
    assert multi.silverstein_n_starts == len(DEFAULT_ALPHA_STARTS)
    assert multi.silverstein_cost <= legacy.silverstein_cost
    cdf = watcher.analyze(pl_package="silverstein", silverstein_alpha_init="mle",
                          silverstein_objective="cdf", plot=False, savefig=False).iloc[0]
    assert cdf.silverstein_objective == "cdf"
    assert cdf.silverstein_init_source == "mle"
    assert cdf.silverstein_n_starts == 1


@pytest.mark.parametrize("method", ["sharp_mp", "mle"])
def test_seed_uses_retained_spectrum_and_runs_the_solver(method):
    from weightwatcher.WW_sharp_mp import fit_sharp_mp
    from weightwatcher.WW_powerlaw import WWFit
    from weightwatcher.WW_silverstein import _population, silverstein_cdf
    tau, w = _population(np.array([2., .3, 0., np.log(1.5)]), np)
    z, F = silverstein_cdf(tau, w, .5)
    x = np.interp((np.arange(128) + .5) / 128, F, z)
    seed = WWFit(x).alpha if method == "mle" else fit_sharp_mp(x, (128, 256))["alpha"]
    result = fit_silverstein(np.r_[1e10, x[::-1]], (256, 129),
                             omit_top=1, alpha_init=method)
    assert result["init_source"] == method
    assert result["init_raw"] == pytest.approx(seed)
    assert result["n_starts"] == 1
    ref = fit_silverstein(x, (128, 256), alpha_init=np.clip(seed, 1.08, 6.5))
    assert result["alpha"] == pytest.approx(ref["alpha"])
    assert result["cost"] == pytest.approx(ref["cost"])


def test_fallback_is_only_for_seed_failure(monkeypatch):
    import weightwatcher.WW_sharp_mp as mp
    monkeypatch.setattr(mp, "fit_sharp_mp", lambda *a, **kw: {"converged": False})
    x = np.geomspace(1., 1.02, 48)
    auto = fit_silverstein(x, (48, 96))
    assert auto["init_source"] == "mle"
    assert auto["init_raw"] > 6.5
    assert auto["init_clipped"]
    assert auto["alpha_init"] == 6.5
    assert auto["n_starts"] == 1
    with pytest.raises(ValueError, match="Slope-MP"):
        fit_silverstein(x, (48, 96), alpha_init="sharp_mp")


def test_bad_method_and_objective():
    x = np.arange(1, 33)
    with pytest.raises(ValueError, match="alpha_init"):
        fit_silverstein(x, (32, 64), alpha_init="invalid")
    with pytest.raises(ValueError, match="objective"):
        fit_silverstein(x, (32, 64), objective="invalid")


@pytest.mark.parametrize("backend", ["cpu", "jax_cpu"])
def test_cdf_only_fit(backend):
    if backend == "jax_cpu":
        pytest.importorskip("jax")
    from weightwatcher.WW_silverstein import _population, silverstein_cdf
    tau, w = _population(np.array([2., .3, 0., np.log(1.5)]), np)
    z, F = silverstein_cdf(tau, w, .5)
    x = np.interp((np.arange(128) + .5) / 128, F, z)
    fixed = fit_silverstein(x, (128, 256), alpha_init=2.4, objective="cdf", backend=backend)
    r = fit_silverstein(x, (128, 256), objective="cdf", backend=backend)
    assert r["init_source"] == "sharp_mp"
    # At this resolution both starts should recover the known exponent.
    # A strict ordering between their tiny errors depends on backend precision.
    assert fixed["converged"] and fixed["cdf_ks"] < .03
    assert fixed["alpha"] == pytest.approx(2., abs=.01)
    assert abs(r["alpha"] - fixed["alpha"]) < .005
    assert r["converged"]
    assert r["fit_backend"] == backend
    assert r["cdf_ks"] < .03
    assert r["alpha"] == pytest.approx(2., abs=.01)
    assert r["score"] == pytest.approx(4 * r["cdf_rmse"])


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
