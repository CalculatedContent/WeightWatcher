"""Independent numerical checks for the full joint MLP Gaussian projection."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.special import expit, ndtr, roots_hermitenorm

from weightwatcher import WW_joint_mlp as mlp


def _project_response(up, down, gate, a, b):
    """Integrate the function itself against the five orthonormal first-
    and second-order Gaussian polynomials in two dimensions.
    """
    nodes, weights = roots_hermitenorm(96)
    x, y = (v.ravel() for v in np.meshgrid(nodes, nodes))
    weight = np.outer(weights, weights).ravel() / (2 * np.pi)
    inputs = np.stack([x, y])
    hidden = up @ inputs + a[:, None]
    if gate is None:
        hidden *= ndtr(hidden)
    else:
        z = gate @ inputs + b[:, None]
        hidden *= z * expit(z)
    basis = np.stack([x, y, (x*x - 1) / np.sqrt(2), x*y, (y*y - 1) / np.sqrt(2)])
    coefficients = (down @ hidden * weight) @ basis.T
    return coefficients @ coefficients.T


@pytest.mark.parametrize("activation", ["gelu", "silu", "swiglu"])
def test_full_joint_matches_independent_gaussian_projection(activation, monkeypatch):
    rng = np.random.default_rng(96)
    up = rng.normal(size=(5, 2)) * 0.4
    down = rng.normal(size=(2, 5))
    a = rng.normal(size=5)
    gate = b = None
    if activation != "gelu":
        gate = rng.normal(size=(5, 2)) * 0.35
        b = rng.normal(size=5)
    expected = _project_response(up, down, gate, a, b)
    # Exercise both a single tile and multiple uneven tiles.
    for limit in (100, 10):
        monkeypatch.setattr(mlp, "_TILE_ELEMENTS", limit)
        cov = mlp.joint_mlp_covariance(up, down, gate, a, b, activation)
        assert cov.shape == (2, 2)
        assert_allclose(cov, expected, atol=1e-12)
        assert_allclose(cov, cov.T)
        assert np.linalg.eigvalsh(cov).min() >= -1e-13


def test_exchange_term_is_present():
    # The two channels have the same centered quadratic term x1*x2/2.
    # Only the exchange contraction contributes to their covariance.
    up = np.eye(2)
    cov = mlp.joint_mlp_covariance(up, np.eye(2), gate=up[::-1])
    assert_allclose(cov[0, 1], 0.25, atol=1e-14)


def test_constant_gate_returns_covariance_without_rescaling_or_squaring():
    up = np.eye(2, dtype=np.float32)
    down = np.diag([2, 3])
    cov = mlp.joint_mlp_covariance(up, down, np.zeros_like(up),
                                   up_bias=[10, 20], gate_bias=[1, 1])
    assert cov.dtype == np.float64
    assert_allclose(np.linalg.eigvalsh(cov), expit(1)**2 * np.array([4, 9]))


def test_high_variance_gate_with_bias():
    def integrand(x):
        z = 30*x - 0.3
        return (2*x + 0.7) * z * expit(z) * np.exp(-x*x/2) / np.sqrt(2*np.pi)

    linear = quad(lambda x: integrand(x)*x, -np.inf, np.inf, epsrel=1e-12)[0]
    quadratic = quad(lambda x: integrand(x)*(x*x - 1), -np.inf, np.inf, epsrel=1e-12)[0]
    cov = mlp.joint_mlp_covariance([[2]], [[1]], [[30]], [0.7], [-0.3])
    assert_allclose(cov[0, 0], linear**2 + 0.5*quadratic**2, rtol=1e-11)


@pytest.mark.parametrize("changes", [
    {"gate": None}, {"gate": np.ones((1, 2))}, {"up": np.ones((3, 2))},
    {"down": [1, 2]}, {"gate_bias": [[1], [1]]}, {"up_bias": [1]},
    {"up": np.full((2, 2), np.nan)}, {"gate": np.eye(2, dtype=complex)},
    {"down": np.full((2, 2), np.inf)}, {"activation": "relu"},
    {"activation": "gelu"}, {"activation": "gelu", "gate": None, "gate_bias": [0, 1]},
])
def test_reject_incompatible_projections(changes):
    args = dict(up=np.eye(2), down=np.eye(2), gate=np.eye(2))
    args.update(changes)
    with pytest.raises(ValueError):
        mlp.joint_mlp_covariance(**args)
