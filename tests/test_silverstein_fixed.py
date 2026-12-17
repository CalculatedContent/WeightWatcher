"""In fixed mode only three parameters enter the Silverstein optimization."""
import numpy as np
import pytest

from weightwatcher import WeightWatcher
from weightwatcher import WW_silverstein as ss
from weightwatcher import WW_sharp_mp as mp


@pytest.fixture
def spectrum():
    tau, w = ss._population(np.array([2., .3, 0., np.log(1.5)]), np)
    z, F = ss.silverstein_cdf(tau, w, .5)
    return np.interp((np.arange(128) + .5) / 128, F, z)


@pytest.mark.parametrize("objective", ["joint", "cdf"])
@pytest.mark.parametrize("backend", ["cpu", "jax_cpu"])
@pytest.mark.parametrize("weight", [0., .001])
def test_conditional_solve(monkeypatch, spectrum, objective, backend, weight):
    if backend == "jax_cpu":
        pytest.importorskip("jax")
    calls = []
    original = ss.least_squares

    def observe(fun, x0, **kwargs):
        calls.append(x0.size)
        assert all(len(b) == 3 for b in kwargs["bounds"])
        if "jac" in kwargs:
            jac = kwargs["jac"](x0)
            assert jac.shape == (len(fun(x0)), 3)
            if weight:
                np.testing.assert_allclose(jac[-1], [0., 0., np.sqrt(256 * weight)])
        return original(fun, x0, **kwargs)

    monkeypatch.setattr(ss, "least_squares", observe)
    fit = ss.fit_silverstein(spectrum, (128, 256), objective=objective,
                             backend=backend, alpha_init=2., fix_alpha=True,
                             onset_l2=weight)
    assert calls == [3] and fit["n_valid_starts"] == 1
    assert fit["alpha_fixed"] and fit["alpha"] == fit["population_alpha"] == 2.
    assert fit["alpha_init"] == fit["alpha"] and not fit["init_clipped"]
    assert fit["fit_backend"] == backend
    assert fit["penalty_cost"] == pytest.approx(
        128 * weight * np.log(fit["population_onset_ratio"])**2)
    assert fit["cost"] == pytest.approx(fit["data_cost"] + fit["penalty_cost"])
    if backend == "cpu":
        ratio = fit["population_onset_ratio"]
        scale = np.median(spectrum)
        params = np.array([2., fit["population_fraction"],
                           np.log(fit["population_scale"] / scale), np.log(ratio)])
        r = ss._evaluate(params, spectrum / scale, .5, np, objective=objective)[0]
        assert fit["data_cost"] == pytest.approx(np.sum(np.sqrt(1 + r*r) - 1))


@pytest.mark.parametrize("method", [None, "auto", "slope_mp", "sharp_mp"])
def test_strict_slope_on_retained_spectrum(spectrum, method):
    expected = mp.fit_sharp_mp(spectrum, (128, 256))["alpha"]
    details = {}
    result = WeightWatcher().fit_powerlaw(
        np.r_[1e10, spectrum[::-1]], matrix_shape=(256, 129), xmax=1, plot=False,
        pl_package="silverstein", silverstein_details=details,
        silverstein_alpha_init=method, silverstein_objective="cdf",
        silverstein_fix_alpha=True, silverstein_onset_l2=.001)
    assert result[0] == expected == details["silverstein_alpha_init"]
    assert details["silverstein_alpha_fixed"]
    assert details["silverstein_init_source"] == "sharp_mp"
    assert details["silverstein_n_starts"] == 1
    assert details["silverstein_onset_l2"] == .001
    assert details["silverstein_penalty_cost"] >= 0


@pytest.mark.parametrize("bad", ["mle", "ww", "multistart", [2.], [2., 3.], True,
                                 1., 7., np.inf, np.nan])
def test_fixed_rejects_other_seeds(spectrum, bad):
    with pytest.raises(ValueError, match="alpha"):
        ss.fit_silverstein(spectrum, (128, 256), alpha_init=bad, fix_alpha=True)


@pytest.mark.parametrize("bad", [True, -1., "0.1", np.inf, np.nan, None])
def test_invalid_regularization(spectrum, bad):
    with pytest.raises(ValueError, match="onset_l2"):
        ss.fit_silverstein(spectrum, (128, 256), onset_l2=bad)


def test_no_mle_fallback_or_clipping(monkeypatch, spectrum):
    for result in [dict(converged=False), dict(converged=True, tail_ks=.02, alpha=7.)]:
        monkeypatch.setattr(mp, "fit_sharp_mp", lambda *a, **kw: result)
        with pytest.raises(ValueError, match="Slope-MP"):
            ss.fit_silverstein(spectrum, (128, 256), fix_alpha=True)


def test_analyze_conditional():
    torch = pytest.importorskip("torch")
    layer = torch.nn.Linear(96, 48, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(np.random.default_rng(17).normal(size=(48, 96))))
    watcher = WeightWatcher(model=torch.nn.Sequential(layer))
    row = watcher.analyze(pl_package="silverstein", silverstein_alpha_init=2.12345,
                          silverstein_fix_alpha=True, silverstein_onset_l2=.001,
                          silverstein_objective="cdf", plot=False, savefig=False).iloc[0]
    assert row.silverstein_alpha_fixed
    assert row.silverstein_population_alpha == row.silverstein_alpha_init == 2.12345
    assert row.silverstein_onset_l2 == .001
    assert row.silverstein_data_cost + row.silverstein_penalty_cost == pytest.approx(
        row.silverstein_cost)
