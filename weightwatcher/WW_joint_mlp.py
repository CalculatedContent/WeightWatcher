"""Gaussian response covariance for one SwiGLU or GELU feed-forward block.

The Slope-MP sweep used the first two nonconstant Gaussian projections of
the response. For SwiGLU this follows the full joint variant in rg_optimizers,
commit 324cdf3f108d1405861c2af8ef6b74d8599eb6c7. The quadratic term includes
both Wick contractions. No activation samples or model execution are needed.
"""
import numpy as np
from scipy.special import expit, ndtr, roots_hermitenorm, roots_legendre


_SQRT_2PI = np.sqrt(2 * np.pi)
# Bound the size of each hidden-space Gram temporary to about 32 MiB.
_TILE_ELEMENTS = 4 * 1024 * 1024


def _silu_moments(sd, bias):
    """Means of SiLU and its first three derivatives under N(bias, sd²)."""
    x, w = roots_hermitenorm(128)
    w /= _SQRT_2PI
    z = sd[:, None] * x + bias[:, None]
    s = expit(z)
    p = s * (1 - s)
    q = p * (1 - 2 * s)
    r = p * ((1 - 2 * s)**2 - 2 * p)
    f0 = (z * s) @ w
    f1 = (s + z * p) @ w
    f2 = (2 * p + z * q) @ w
    f3 = (3 * q + z * r) @ w

    # At high variance the Hermite nodes miss the narrow transition at zero.
    # Integrate SiLU - ReLU on [-40, 40] and add the analytic ReLU moments.
    wide = sd > 1.5
    if wide.any():
        nodes, weights = roots_legendre(64)
        pos = 20 * (nodes + 1)
        grid = np.r_[pos, -pos]
        w = -np.abs(grid) * expit(-np.abs(grid)) * np.tile(weights * 20, 2)
        sigma, mu = sd[wide], bias[wide]
        t = mu / sigma
        pdf = np.exp(-0.5 * t**2) / _SQRT_2PI
        v = (grid - mu[:, None]) / sigma[:, None]
        density = np.exp(-0.5 * v**2) / _SQRT_2PI / sigma[:, None]
        f0[wide] = mu * ndtr(t) + sigma * pdf + density @ w
        f1[wide] = ndtr(t) + (density * v) @ w / sigma
        f2[wide] = pdf / sigma + (density * (v**2 - 1)) @ w / sigma**2
        f3[wide] = -t * pdf / sigma**2 + (density * (v**3 - 3 * v)) @ w / sigma**3
    return f0, f1, f2, f3


def _add_quadratic(cov, down, left, right=None):
    """Accumulate down @ Q @ down.T in tiles without building all of Q."""
    hidden = len(left)
    width = max(1, _TILE_ELEMENTS // hidden)
    for start in range(0, hidden, width):
        part = slice(start, start + width)
        q = left @ left[part].T
        if right is None:
            # GELU uses the centered square of a single projection.
            q *= q
            q *= 0.5
        else:
            # Cov[(l_i·x)(r_i·x), (l_j·x)(r_j·x)] for Gaussian x.
            q *= right @ right[part].T
            exchange = left @ right[part].T
            exchange *= right @ left[part].T
            q += exchange
        cov += down @ q @ down[:, part].T


def _array(value, name):
    value = np.asarray(value)
    if value.dtype.kind not in "fiu" or not np.isfinite(value).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return value.astype(np.float64, copy=False)


def _bias(value, hidden, name):
    if value is None:
        return np.zeros(hidden)
    value = _array(value, name)
    if value.shape != (hidden,):
        raise ValueError(f"{name} must have shape ({hidden},)")
    return value


def joint_mlp_covariance(up, down, gate=None, up_bias=None, gate_bias=None,
                         activation="silu"):
    """Return the unscaled output covariance for a standard Gaussian input.

    Weights follow the (out, in) convention. The up and gate projections
    have shape (hidden, width), down has shape (width, hidden). Biases are
    hidden-length vectors. The final additive bias cancels under centering.
    Use activation="gelu" for an ungated MLP.

    This is already a covariance. The sweep fits its eigenvalues divided by
    the output width, without an additional Gram product or squaring.
    """
    up = _array(up, "up")
    down = _array(down, "down")
    if up.ndim != 2 or not up.size or up.shape != down.T.shape:
        raise ValueError("up and down must be nonempty matrices with transposed shapes")
    hidden = len(up)
    a = _bias(up_bias, hidden, "up_bias")
    if activation in ("silu", "swiglu"):
        if gate is None:
            raise ValueError("SwiGLU requires a gate projection")
        gate = _array(gate, "gate")
        if up.shape != gate.shape:
            raise ValueError("gate and up must have the same shape")
        b = _bias(gate_bias, hidden, "gate_bias")
        c = np.sum(up * gate, axis=1)
        f0, f1, f2, f3 = _silu_moments(np.linalg.norm(gate, axis=1), b)
        linear = down @ (f0[:, None] * up + (a * f1 + c * f2)[:, None] * gate)
        left = f1[:, None] * up + (0.5 * (a * f2 + c * f3))[:, None] * gate
        cov = linear @ linear.T
        _add_quadratic(cov, down, left, gate)
    elif activation == "gelu":
        if gate is not None or gate_bias is not None:
            raise ValueError("GELU requires an ungated MLP")
        # Use the same 64-point projection as the Shakespeare reference.
        x, w = roots_hermitenorm(64)
        w /= _SQRT_2PI
        z = np.linalg.norm(up, axis=1)[:, None] * x + a[:, None]
        phi = np.exp(-0.5 * z**2) / _SQRT_2PI
        f1 = (ndtr(z) + z * phi) @ w
        f2 = ((2 - z**2) * phi) @ w
        linear = down @ (f1[:, None] * up)
        cov = linear @ linear.T
        _add_quadratic(cov, down * f2, up)
    else:
        raise ValueError("activation must be 'silu', 'swiglu' or 'gelu'")
    return 0.5 * (cov + cov.T)
