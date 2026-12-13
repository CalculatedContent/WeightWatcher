"""Additional Silverstein numerical, population, and public-API regression tests.

These are checks of the proposed *population covariance* forward model. They
must not be interpreted as proof that empirical neural-network tail membership
or an empirical alpha is recovered from trained weights.
"""
import numpy as np
import pytest

from weightwatcher import WeightWatcher
from weightwatcher.WW_silverstein import _population, fit_silverstein, silverstein_cdf
from weightwatcher.WW_sharp_mp import frobenius_erg, sharp_mp_erg


def quantile_spectrum(alpha=2.6, m=64, n=128, fraction=.3):
    """Deterministic Silverstein-model data with known population parameters."""
    p = np.array([alpha, fraction, np.log(2.), np.log(1.7)])
    atoms, weights = _population(p, np)
    z, F = silverstein_cdf(atoms, weights, m / n)
    return np.interp((np.arange(m) + .5) / m, F, z)


@pytest.mark.parametrize("atoms,weights,c", [
    ([1.], [1.], .0001),
    ([1.], [1.], 1.),
    ([1., 4.], [.75, .25], .25),
    ([1., 4.], [.75, .25], 1.),
    ([.4, 1., 9.], [.2, .7, .1], .5),
    ([.4, 1., 9.], [.2, .7, .1], .95),
    ([1., 2., 5., 12.], [1., 2., 3., 4.], .75),
])
def test_forward_is_a_valid_monotone_distribution(atoms, weights, c):
    z, F = silverstein_cdf(atoms, weights, c)
    assert z.ndim == F.ndim == 1 and len(z) > 100
    assert np.all(np.isfinite(z)) and np.all(np.isfinite(F))
    assert np.all(np.diff(z) >= -1e-12)
    assert np.all(np.diff(F) >= -1e-12)
    assert z[0] >= 0 and z[-1] > z[0]
    assert np.min(F) >= 0 and np.max(F) <= 1
    assert F[0] <= .03 and F[-1] >= .97


@pytest.mark.parametrize("c", [.2, .65])
@pytest.mark.parametrize("factor", [.1, 10.])
def test_forward_respects_positive_covariance_scale(c, factor):
    atoms = np.array([1., 2.5, 7.])
    weights = [3., 2., 5.]
    z, F = silverstein_cdf(atoms, weights, c)
    zz, FF = silverstein_cdf(atoms * factor, weights, c)
    np.testing.assert_allclose(zz, z * factor, rtol=2e-5, atol=2e-7 * factor)
    np.testing.assert_allclose(FF, F, rtol=0, atol=2e-6)


@pytest.mark.parametrize("c", [.12, .5, 1.])
def test_population_weight_normalization_does_not_change_the_cdf(c):
    atoms = [1., 2.5, 8.]
    z, F = silverstein_cdf(atoms, [3., 2., 5.], c)
    zz, FF = silverstein_cdf(atoms, [.3, .2, .5], c)
    np.testing.assert_allclose(zz, z, rtol=2e-7, atol=2e-9)
    np.testing.assert_allclose(FF, F, rtol=0, atol=2e-7)


@pytest.mark.parametrize("alpha", [1.4, 2.2, 4.8])
@pytest.mark.parametrize("fraction", [.05, .85])
def test_population_measure_is_normalized_and_tail_is_positive(alpha, fraction):
    atoms, weights = _population(np.array([alpha, fraction, np.log(3.), np.log(2.)]), np)
    assert len(atoms) == len(weights) == 41
    assert np.all(np.isfinite(atoms)) and np.all(atoms > 0)
    assert np.all(weights > 0)
    assert weights.sum() == pytest.approx(1.)
    assert atoms[0] == pytest.approx(3.)
    assert np.min(atoms[1:]) > atoms[0]
    assert weights[0] == pytest.approx(1. - fraction)


@pytest.mark.parametrize("atoms,weights,c", [
    ([], [], .5),
    ([0.], [1.], .5),
    ([-1.], [1.], .5),
    ([np.nan], [1.], .5),
    ([np.inf], [1.], .5),
    ([1., 2.], [1.], .5),
    ([[1., 2.]], [[.5, .5]], .5),
    ([1.], [0.], .5),
    ([1.], [-1.], .5),
    ([1.], [np.nan], .5),
    ([1.], [np.inf], .5),
    ([1.], [1.], 0.),
    ([1.], [1.], -1.),
    ([1.], [1.], 1.01),
    ([1.], [1.], np.nan),
    ([1.], [1.], np.inf),
])
def test_invalid_covariance_measure_or_aspect_is_rejected(atoms, weights, c):
    with pytest.raises(ValueError):
        silverstein_cdf(atoms, weights, c)


@pytest.mark.parametrize("seed,m,n", [(7, 72, 144), (29, 96, 192), (73, 120, 240)])
def test_forward_against_independent_correlated_wishart_draws(seed, m, n):
    """An independent sample covariance construction, not its fitting fixture."""
    rng = np.random.default_rng(seed)
    k = m // 3
    population = np.r_[np.ones(m - k), np.full(k, 4.)]
    weights = [(m - k) / m, k / m]
    W = np.sqrt(population[:, None]) * rng.standard_normal((m, n)) / np.sqrt(n)
    eigs = np.linalg.eigvalsh(W @ W.T)
    z, F = silverstein_cdf([1., 4.], weights, m / n)
    modeled = np.interp(eigs, z, F)
    error = max(np.max(np.arange(1, m + 1) / m - modeled),
                np.max(modeled - np.arange(m) / m))
    # Deliberately finite-size tolerant; statistical fluctuations are not errors.
    assert error < .12


@pytest.mark.parametrize("case", [
    "empty", "too_short", "wrong_length", "two_dimensional", "zero",
    "negative", "nan", "infinite", "rank_deficient", "below_resolution",
    "omit_boolean", "omit_negative", "omit_too_many", "shape_float",
])
def test_invalid_empirical_spectra_fail_without_any_mle_fallback(case):
    x = np.geomspace(.02, 10., 40)
    shape, omit = (40, 80), 0
    if case == "empty":
        x = np.array([])
    elif case == "too_short":
        x, shape = x[:19], (19, 80)
    elif case == "wrong_length":
        shape = (39, 80)
    elif case == "two_dimensional":
        x = x[:, None]
    elif case == "zero":
        x = np.zeros(40)
    elif case == "negative":
        x[0] = -1
    elif case == "nan":
        x[0] = np.nan
    elif case == "infinite":
        x[0] = np.inf
    elif case == "rank_deficient":
        x[0] = 0
    elif case == "below_resolution":
        x[0] = x[-1] * 1e-15
    elif case == "omit_boolean":
        omit = True
    elif case == "omit_negative":
        omit = -1
    elif case == "omit_too_many":
        omit = 21
    elif case == "shape_float":
        shape = (40., 80)
    with pytest.raises(ValueError):
        fit_silverstein(x, shape, omit_top=omit)


def test_fitted_population_alpha_is_not_forced_to_two_and_units_are_preserved():
    x = quantile_spectrum(alpha=3.5, m=80, n=160)
    row = fit_silverstein(x, (80, 160))
    assert row["converged"]
    assert 2.5 < row["alpha"] < 4.5
    assert row["alpha"] == row["population_alpha"]
    assert .001 <= row["population_fraction"] <= .999
    assert row["population_scale"] > 0 and row["population_onset"] > 0
    assert row["population_onset_ratio"] >= 1
    assert row["empirical_cutoff"] == np.sort(x)[-row["k"]]
    assert row["k"] == round(row["population_fraction"] * len(x))
    assert row["q"] == pytest.approx(.5)
    assert row["fit_backend"] == "cpu"
    assert row["cdf_ks"] < .08 and row["cdf_rmse"] < .03
    assert np.all(np.diff(row["cdf_x"]) >= 0)
    assert np.all(np.diff(row["cdf"]) >= 0)


def test_fitted_population_is_permutation_invariant():
    x = quantile_spectrum(alpha=2.4, m=48, n=96)
    a = fit_silverstein(x, (48, 96))
    b = fit_silverstein(x[::-1], (96, 48))
    for key in ("alpha", "population_fraction", "population_scale",
                "population_onset", "cdf_ks", "cdf_rmse", "k"):
        assert a[key] == pytest.approx(b[key], rel=1e-5, abs=1e-7)


@pytest.mark.parametrize("factor", [1e-12, 1., 1e12])
def test_old_and_new_erg_rank_gaps_are_scale_invariant(factor):
    x = np.array([45., 16., 8., 3., 1., .3, .08, .02]) * factor
    old = frobenius_erg(x, retained=3)
    new = sharp_mp_erg(x, alpha=2.3, onset=1. * factor, posterior_k=3)
    reference_old = frobenius_erg(x / factor, retained=3)
    reference_new = sharp_mp_erg(x / factor, alpha=2.3, onset=1.,
                                 posterior_k=3)
    for key in ("num_ERG_spikes_old", "ERG_gap_old"):
        assert old[key] == pytest.approx(reference_old[key], nan_ok=True)
    for key in ("num_ERG_spikes", "ERG_gap", "sharp_mp_erg_retained"):
        assert new[key] == pytest.approx(reference_new[key], nan_ok=True)


@pytest.mark.parametrize("package", ["silverstein", "sharp_mp"])
def test_public_fit_rejects_an_unavailable_explicit_accelerator(package, monkeypatch):
    """Requesting GPU must never silently run the CPU estimator."""
    jax = pytest.importorskip("jax")
    monkeypatch.setattr(jax, "devices", lambda *args: [])
    x = quantile_spectrum()
    with pytest.raises(RuntimeError, match="No JAX device"):
        if package == "silverstein":
            fit_silverstein(x, (64, 128), backend="gpu")
        else:
            from weightwatcher.WW_sharp_mp import fit_sharp_mp
            fit_sharp_mp(x, (64, 128), backend="gpu")
