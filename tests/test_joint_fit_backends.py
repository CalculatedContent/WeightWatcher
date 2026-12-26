"""Numerical, API, ERG and native-device tests for the two joint fitters."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from weightwatcher import WeightWatcher
from weightwatcher.constants import DEFAULT_PARAMS, PL_PACKAGE, PLOT
from weightwatcher.RMT_Util import detX_constraint
from weightwatcher.WW_sharp_mp import fit_sharp_mp, frobenius_erg, mp_table
from weightwatcher.WW_silverstein import (
    fit_silverstein, silverstein_cdf, _population,
)
from weightwatcher.WW_fit_backends import DeviceResidual, resolve_backend


def slope_fixture(alpha):
    z, F = mp_table(.5)
    bulk = np.interp((np.arange(48) + .5) / 48, F, z)
    tail = .9 * (1 - (np.arange(16) + .5) / 16)**(-1 / (alpha - 1))
    return np.r_[bulk, tail]


def population_fixture(alpha=2.4):
    tau, weights = _population(np.array([alpha, .3, 0., np.log(1.5)]), np)
    z, F = silverstein_cdf(tau, weights, .5)
    return np.interp((np.arange(128) + .5) / 128, F, z)


@pytest.mark.parametrize("c", [.0001, .001, .01, .05, .1, .25, .5, .9, 1.])
def test_silverstein_reduces_to_mp(c):
    z, F = silverstein_cdf([1.], [1.], c)
    exact_z, exact_F = mp_table(c)
    x = np.linspace(exact_z[0], exact_z[-1], 1000)
    assert np.all(np.diff(z) >= 0) and np.all(np.diff(F) >= 0)
    assert np.all((F >= 0) & (F <= 1))
    assert np.max(np.abs(np.interp(x, z, F) - np.interp(x, exact_z, exact_F))) < .025


def test_forward_independent_finite_wishart():
    rng = np.random.default_rng(123)
    m, n = 400, 800
    tau = np.r_[np.ones(280), np.full(120, 5.)]
    W = np.sqrt(tau[:, None]) * rng.standard_normal((m, n)) / np.sqrt(n)
    x = np.linalg.eigvalsh(W @ W.T)
    z, F = silverstein_cdf([1., 5.], [.7, .3], m / n)
    cf = np.interp(x, z, F)
    ks = max(np.max(np.arange(1, m + 1) / m - cf),
             np.max(cf - np.arange(m) / m))
    assert ks < .035


@pytest.mark.parametrize("alpha", [1.6, 2., 2.4, 3.5, 4.])
def test_matched_population_recovery(alpha):
    x = population_fixture(alpha)
    r = fit_silverstein(x, (128, 256))
    assert r["converged"]
    assert r["fit_backend"] == "cpu"
    assert abs(r["alpha"] - alpha) < .6
    assert r["cdf_rmse"] < .02 and r["cdf_ks"] < .05
    assert r["empirical_cutoff"] == np.sort(x)[-r["k"]]
    assert r["k"] == round(r["population_fraction"] * len(x))


@pytest.mark.parametrize("scale", [1e-50, 7., 1e50])
def test_silverstein_scale_order_orientation_and_trim(scale):
    x = population_fixture()
    ref = fit_silverstein(x, (128, 256))
    r = fit_silverstein(scale * np.r_[x[::-1], 1e6], (256, 129), omit_top=1)
    assert r["converged"] and r["omitted_top"] == 1
    assert r["q"] == ref["q"]
    np.testing.assert_allclose(r["alpha"], ref["alpha"], rtol=1e-5)
    np.testing.assert_allclose(r["population_onset"] / scale, ref["population_onset"], rtol=1e-5)
    assert r["k"] == ref["k"]


@pytest.mark.parametrize("x,shape,omit", [
    (np.ones(19), (19, 20), 0),
    (np.ones(32), (31, 64), 0),
    (np.r_[np.ones(31), 0.], (32, 64), 0),
    (np.r_[np.ones(31), np.nan], (32, 64), 0),
    (np.r_[np.ones(31), -1.], (32, 64), 0),
    (np.ones(32), (32, 64), True),
    (np.ones(32), (32, 64), 17),
])
def test_invalid_silverstein_spectra(x, shape, omit):
    with pytest.raises(ValueError):
        fit_silverstein(x, shape, omit_top=omit)


@pytest.mark.parametrize("tau,weights,c", [
    ([0.], [1.], .5), ([1.], [-1.], .5), ([1., 2.], [1.], .5),
    ([1.], [1.], 0.), ([1.], [1.], 1.1),
])
def test_invalid_population(tau, weights, c):
    with pytest.raises(ValueError):
        silverstein_cdf(tau, weights, c)


def test_silverstein_public_fit_tuple_and_failure():
    watcher = WeightWatcher()
    x = population_fixture()
    ref = fit_silverstein(x, (128, 256))
    details = {}
    values = watcher.fit_powerlaw(
        x, plot=False, pl_package="silverstein", matrix_shape=(128, 256),
        silverstein_details=details)
    alpha, _, xmin, xmax, D, sigma, k, _, _, status, _ = values
    assert status == "success"
    assert alpha == pytest.approx(ref["population_alpha"])
    assert xmin == ref["empirical_cutoff"] and xmax == max(x)
    assert D == pytest.approx(ref["cdf_ks"]) and np.isnan(sigma)
    assert k == ref["k"]
    assert details["silverstein_population_onset"] == pytest.approx(ref["population_onset"])
    assert details["pl_backend_used"] == "cpu"
    failed = watcher.fit_powerlaw(np.zeros(32), plot=False, pl_package="silverstein",
                                  matrix_shape=(32, 64))
    assert failed[-2] == "failed"
    with pytest.raises(ValueError):
        watcher.fit_powerlaw(x, plot=False, pl_package="silverstein")
    with pytest.raises(ValueError):
        watcher.fit_powerlaw(x, plot=False, pl_package="silverstein", matrix_shape=(128, 256), xmin=1.)
    with pytest.raises(ValueError):
        watcher.fit_powerlaw(x, plot=False, pl_package="ww", pl_backend="gpu")


@pytest.mark.parametrize("package,fixture", [
    (None, lambda: slope_fixture(2.3)),
    ("sharp_mp", lambda: slope_fixture(2.3)),
    ("silverstein", population_fixture),
])
def test_both_erg_gauges_end_to_end(package, fixture):
    torch = pytest.importorskip("torch")
    x = fixture()
    m, n = len(x), 2 * len(x)
    model = torch.nn.Sequential(torch.nn.Linear(n, m, bias=False, dtype=torch.float64))
    with torch.no_grad():
        model[0].weight.zero_()
        model[0].weight[:, :m].copy_(torch.diag(torch.from_numpy(np.sqrt(x))))
    watcher = WeightWatcher(model=model)
    opts = dict(min_evals=12, plot=False, svd_method="accurate")
    mle = watcher.analyze(pl_package="ww", ERG=True, **opts).iloc[0]
    assert "ERG_gap_new" not in mle.index
    if package is not None:
        opts["pl_package"] = package
    r = watcher.analyze(ERG=True, **opts).iloc[0]
    assert r.status == "success"
    if package is None:
        assert r.index.equals(mle.index)
        for key in ("alpha", "xmin", "sigma", "num_pl_spikes", "num_ERG_spikes", "ERG_gap"):
            np.testing.assert_allclose(r[key], mle[key])
        return
    assert r.pl_backend_used == "cpu"
    old_rank, _ = detX_constraint(np.sort(x))
    assert r.num_ERG_spikes_old == old_rank
    assert r.ERG_gap_old == old_rank - r.num_pl_spikes
    onset = r.silverstein_population_onset if package == "silverstein" else r.xmin
    trace = np.cumsum(np.log(np.sort(x)[::-1]) - np.log(onset) - 1 / (r.alpha - 1))
    idx = np.flatnonzero((trace[:-1] >= 0) & (trace[1:] < 0))
    if len(idx):
        assert r.num_ERG_spikes_new == idx[0] + 2
        assert r.ERG_gap_new == idx[0] + 2 - r.num_pl_spikes
        assert r.ERG_gap == r.ERG_gap_new
    else:
        assert np.isnan(r.ERG_gap_new) and np.isnan(r.ERG_gap)
    if package == "silverstein":
        assert "ERG_gap_new_empirical_cutoff" in r.index


@pytest.mark.parametrize("scale", [1e-100, 1., 1e100])
def test_old_erg_normalization_and_omitted_modes(scale):
    x = scale * 8 * .5**np.arange(12)
    expected, _ = detX_constraint(np.sort(x))
    r = frobenius_erg(x, 5)
    assert r["num_ERG_spikes_old"] == expected
    assert r["ERG_gap_old"] == expected - 5
    assert np.isnan(frobenius_erg(x, -1)["ERG_gap_old"])


def _device_or_skip(name):
    # A mandatory native test can never report success via a skipped device.
    try:
        device = resolve_backend(name)
    except RuntimeError as exc:
        if os.environ.get("WW_REQUIRE_PL_BACKEND") == name:
            pytest.fail(str(exc))
        pytest.skip(str(exc))
    assert device.name == name
    assert device.device.platform == ("cpu" if name == "jax_cpu" else name)
    return device


@pytest.mark.parametrize("name", ["jax_cpu", "gpu", "tpu"])
@pytest.mark.parametrize("alpha", [1.6, 2.3, 3.5])
def test_native_slope_parity(name, alpha):
    _device_or_skip(name)
    x = slope_fixture(alpha)
    ref = fit_sharp_mp(x, (64, 128))
    r = fit_sharp_mp(x, (64, 128), backend=name)
    assert r["converged"] and r["fit_backend"] == name
    assert abs(r["alpha"] - ref["alpha"]) < .08
    assert abs(r["q"] - ref["q"]) < .03
    assert abs(r["tail_onset"] - ref["tail_onset"]) < .05
    assert abs(r["posterior_k"] - ref["posterior_k"]) <= 2
    assert abs(r["score"] - ref["score"]) < .005


@pytest.mark.parametrize("name", ["jax_cpu", "gpu", "tpu"])
@pytest.mark.parametrize("alpha", [1.6, 2.4, 3.5])
def test_native_silverstein_parity(name, alpha):
    _device_or_skip(name)
    x = population_fixture(alpha)
    ref = fit_silverstein(x, (128, 256))
    r = fit_silverstein(x, (128, 256), backend=name)
    assert r["converged"] and r["fit_backend"] == name
    assert abs(r["alpha"] - ref["alpha"]) < .25
    assert abs(r["k"] - ref["k"]) <= 5
    assert abs(r["cdf_rmse"] - ref["cdf_rmse"]) < .01



@pytest.mark.parametrize("name", ["jax_cpu", "gpu", "tpu"])
def test_device_residual_is_writable_for_scipy_robust_loss(name):
    """SciPy's soft_l1 robust solver modifies the residual vector in place."""
    device = _device_or_skip(name)

    def polynomial(p, a):
        import jax.numpy as jnp
        return jnp.stack((a * p[0]**2, p[0] + p[1]**2))

    residual = DeviceResidual(polynomial, device, (3.,), [0., 0.], [1., 2.])
    r = residual(np.array([.2, .5]))
    assert r.flags.writeable
    assert residual.jac(np.array([.2, .5])).flags.writeable


@pytest.mark.parametrize("name", ["jax_cpu", "gpu", "tpu"])
def test_native_forward_and_device_jacobian(name):
    device = _device_or_skip(name)
    tau, w, c = [1., 2., 5.], [.6, .1, .3], .5
    z, F = silverstein_cdf(tau, w, c)
    zd, Fd = silverstein_cdf(tau, w, c, backend=name)
    x = np.linspace(.1, 12., 1000)
    np.testing.assert_allclose(np.interp(x, z, F), np.interp(x, zd, Fd), atol=.002)

    def polynomial(p, a):
        import jax.numpy as jnp
        return jnp.stack((a * p[0]**2, p[0] + p[1]**2))

    r = DeviceResidual(polynomial, device, (3.,), [0., 0.], [1., 2.])
    # Exercise inward finite differences at a bound as well.
    p = np.array([1., .5])
    np.testing.assert_allclose(r(p), [3., 1.25], atol=1e-5)
    np.testing.assert_allclose(r.jac(p), [[6., 0.], [1., 1.]], atol=.035)


def test_no_silent_explicit_device_fallback(monkeypatch):
    jax = pytest.importorskip("jax")
    monkeypatch.setattr(jax, "devices", lambda *args: [])
    assert resolve_backend("auto") is None
    assert resolve_backend("cpu") is None
    with pytest.raises(RuntimeError, match="No JAX device"):
        resolve_backend("gpu")
    with pytest.raises(RuntimeError, match="No JAX device"):
        resolve_backend("tpu")
    with pytest.raises(ValueError):
        resolve_backend("bogus")
