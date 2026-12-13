"""Optional JAX kernels for spectral fit objectives (not only the SVD).

SciPy's bounded optimizer runs on the host. Residuals and batched numerical
Jacobians execute on the selected device. Explicit accelerator requests
never silently fall back to CPU.
"""
from functools import lru_cache
from typing import NamedTuple

import numpy as np

BACKENDS = ("cpu", "gpu", "tpu", "auto", "jax_cpu")


class FitDevice(NamedTuple):
    name: str
    device: object
    dtype: object


def resolve_backend(name):
    if name not in BACKENDS:
        raise ValueError("pl_backend must be one of " + ", ".join(BACKENDS))
    if name == "cpu":
        return None
    try:
        import jax
    except ImportError as exc:
        if name == "auto":
            return None
        raise RuntimeError("The requested fit backend requires JAX") from exc
    platforms = ("gpu", "tpu") if name == "auto" else (
        "cpu" if name == "jax_cpu" else name,)
    for platform in platforms:
        try:
            devices = jax.devices(platform)
        except (RuntimeError, ValueError):
            devices = []
        if devices:
            dtype = (np.float64 if jax.config.jax_enable_x64 and platform != "tpu"
                     else np.float32)
            return FitDevice("jax_cpu" if platform == "cpu" else platform,
                             devices[0], dtype)
    if name == "auto":
        return None
    raise RuntimeError("No JAX device available for pl_backend=" + name)


@lru_cache(maxsize=16)
def _compiled(kernel, nargs):
    import jax
    return jax.jit(kernel), jax.jit(jax.vmap(kernel, in_axes=(0,) + (None,) * nargs))


class DeviceResidual:
    """Reuse device inputs and compiled kernels across optimizer evaluations."""

    def __init__(self, kernel, device, args, lower, upper, diff_step=None):
        import jax
        self.jax = jax
        self.device = device
        self.args = tuple(jax.device_put(np.asarray(a, dtype=device.dtype),
                                         device.device) for a in args)
        self.single, self.batched = _compiled(kernel, len(args))
        self.lower, self.upper = np.asarray(lower), np.asarray(upper)
        self.step = (diff_step if diff_step is not None else
                     np.cbrt(np.finfo(device.dtype).eps))

    def _put(self, p):
        return self.jax.device_put(np.asarray(p, dtype=self.device.dtype),
                                   self.device.device)

    def __call__(self, p):
        # JAX-backed NumPy views are read-only. SciPy's robust least_squares
        # modifies residual arrays in place when applying the loss function.
        return np.array(self.single(self._put(p), *self.args),
                        dtype=np.float64, copy=True)

    def jac(self, p):
        # Larger, representable finite differences on float32 accelerators.
        p = np.asarray(p, dtype=self.device.dtype)
        h = self.step * np.maximum(np.abs(p), 1.)
        h = np.where(p + h <= self.upper, h, -h)
        shifted = np.clip(p[None, :] + np.diag(h), self.lower, self.upper)
        shifted = shifted.astype(self.device.dtype)
        delta = np.diag(shifted - p[None, :]).astype(np.float64)
        if np.any(delta == 0):
            raise FloatingPointError("Device Jacobian step collapsed at a bound")
        values = np.asarray(self.batched(self._put(np.vstack((p, shifted))),
                                         *self.args), dtype=np.float64)
        return ((values[1:] - values[0]) / delta[:, None]).T


def sharp_residual_jax(p, x):
    """Frozen sharp/effective/free/survival_slope objective on a JAX device."""
    import jax.numpy as jnp
    n = x.shape[0]
    mu, q, alpha, onset, pi = jnp.exp(p[0]), p[1], p[2], jnp.exp(p[3]), p[4]
    q = jnp.clip(q, .0001, 1.)
    theta = jnp.linspace(0., jnp.pi, 1025, dtype=x.dtype)
    # Stable near the hard edge even when using float32.
    z = (1 - jnp.sqrt(q))**2 + 4 * jnp.sqrt(q) * jnp.sin(theta / 2)**2
    d = jnp.where(z > 1e-15, 2 * jnp.sin(theta)**2 /
                  (jnp.pi * jnp.maximum(z, 1e-15)), 0.)
    d = d.at[0].set(jnp.where(q > 1 - 1e-12, 2 / jnp.pi, d[0]))
    F = jnp.concatenate((jnp.zeros(1, dtype=x.dtype),
                         jnp.cumsum((d[:-1] + d[1:]) * jnp.diff(theta) / 2)))
    F = F / F[-1]
    mc = jnp.interp(jnp.sqrt(x / mu), jnp.sqrt(z), F, left=0., right=1.)
    log_tail_survival = -(alpha - 1) * jnp.maximum(jnp.log(x / onset), 0.)
    tc = -jnp.expm1(log_tail_survival)
    c = jnp.clip((1 - pi) * mc + pi * tc, 0., 1.)
    u = (jnp.arange(n, dtype=x.dtype) + .5) / n
    # Algebraically equivalent to 1-c; avoid cancellation in float32 tails.
    survival = (1 - pi) * (1 - mc) + pi * jnp.exp(log_tail_survival)
    logS = jnp.log(jnp.maximum(survival, 1e-10))
    logsu = jnp.log1p(-u)
    logx = jnp.log(x)
    parts = [4 * (c - u), jnp.zeros(3, dtype=x.dtype)]
    for w in sorted(set((min(8, max(3, n // 6)), min(16, max(4, n // 4))))):
        delta = jnp.maximum(logx[w:] - logx[:-w], .12)
        parts.append(.25 * ((logS[w:] - logS[:-w]) -
                            (logsu[w:] - logsu[:-w])) / delta)
    parts.append(.15 * (logS[n // 2:] - logsu[n // 2:]))
    return jnp.concatenate(parts)
