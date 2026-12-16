"""Experimental Silverstein covariance-spectrum fit.

Adapted from rg_optimizers experiments/power_law_fit/population_evt.py.
H is a point mass plus a 40-midpoint-quantile approximation to an unbounded
Pareto population tail. The forward map is the Silverstein companion
Stieltjes equation, integrated via its log potential. No alpha=2 or ERG
target is used. The population rank is only a proxy for an empirical ECS.
"""
import operator

import numpy as np
from scipy.optimize import least_squares

from .WW_fit_backends import DeviceResidual, resolve_backend


def _forward(tau, w, c, xp, jax=None, *, refine_bulk=False):
    """Real boundary parameterization of the Silverstein equation.

    Solve c E[tau**2/|u-tau|**2]=1 for Im(u)>=0. Evaluate the imaginary
    log potential directly using angles (no complex128 dependency on TPU).
    Fixed-shape grids and bisection permit XLA compilation.
    """
    w = w / xp.sum(w)
    tmax = xp.max(tau)
    low = xp.maximum(xp.min(tau) * 1e-7, 1e-12)
    high = tmax * (2 + 2 * xp.sqrt(c))
    # A logarithmic grid alone under-resolves narrow bands when c is small.
    # Refine in real-u coordinates around each population atom. Above c=.1
    # the added knots coincide with the historical grid's existing atoms.
    offsets = xp.asarray([-1., -.75, -.5, -.25, .25, .5, .75, 1.], dtype=tau.dtype)
    local = xp.where(c < .1, 1 + xp.sqrt(c) * offsets, xp.ones_like(offsets))
    extra = (tau[:, None] * local).reshape(-1)
    if refine_bulk:
        # For c >= .1, the eight local points per atom all coincide with
        # the atom itself. Reuse those slots on a log grid tied to the
        # bulk scale. Its resolution is independent of the largest atom,
        # which moves by many orders of magnitude as alpha varies.
        dense = xp.min(tau) * xp.exp(xp.linspace(-3.5, 4., extra.size, dtype=tau.dtype))
        extra = xp.where(c < .1, extra, dense)
    a = xp.sort(xp.concatenate((
        xp.exp(xp.linspace(xp.log(low), xp.log(high), 110)),
        (tau[:, None] * xp.asarray([.96, 1., 1.04], dtype=tau.dtype)).reshape(-1),
        extra)))
    d = a[:, None] - tau[None, :]
    # Scale by tau before squaring; the population can span many decades.
    dn = d / tau[None, :]
    tiny = xp.asarray(1e-30, dtype=tau.dtype)
    active = c * xp.sum(w / xp.maximum(dn * dn, tiny), axis=1) > 1
    floor = xp.maximum(a * 1e-13, 1e-16)
    ceiling = xp.maximum(tmax * xp.sqrt(c * xp.sum(w * (tau / tmax)**2)),
                         floor * 2)

    def step(_, bounds):
        lo, hi = bounds
        b = xp.sqrt(lo) * xp.sqrt(hi)
        bn = b[:, None] / tau[None, :]
        value = c * xp.sum(w / xp.maximum(dn * dn + bn * bn, tiny), axis=1)
        return xp.where(value > 1, b, lo), xp.where(value > 1, hi, b)

    if jax is None:
        for i in range(34):
            floor, ceiling = step(i, (floor, ceiling))
    else:
        floor, ceiling = jax.lax.fori_loop(0, 34, step, (floor, ceiling))
    b = xp.where(active, xp.sqrt(floor) * xp.sqrt(ceiling),
                 xp.maximum(a * 1e-13, 1e-16))
    # Re(u*tau/(u-tau)), using scaled real arithmetic.
    s = xp.maximum(xp.abs(d), b[:, None])
    ds, bs = d / s, b[:, None] / s
    real = tau[None, :] * ((a[:, None] / s) * ds + bs * bs) / (ds * ds + bs * bs)
    z = a + c * xp.sum(w * real, axis=1)
    vscale = xp.maximum(a, b)
    vden = (a / vscale)**2 + (b / vscale)**2
    vz_im = (b / vscale) * (z / vscale) / vden
    arg_v = xp.arctan2(b, -a)
    arg_ratio = xp.arctan2(b[:, None], d) - xp.arctan2(b, a)[:, None]
    J_im = -vz_im - arg_v + c * xp.sum(w * arg_ratio, axis=1)
    F = -(J_im + (1 - c) * xp.pi) / (xp.pi * c)
    good = (z > 0) & xp.isfinite(z) & xp.isfinite(F)
    z = xp.where(good, z, 0.)
    F = xp.where(good, xp.clip(F, 0., 1.), 0.)
    order = xp.argsort(z)
    z, F = z[order], F[order]
    if jax is None:
        F = np.maximum.accumulate(F)
    else:
        F = jax.lax.associative_scan(xp.maximum, F)
    valid = (xp.sum(good) >= 5) & (F[0] <= .03) & (F[-1] >= .97)
    return z, F, valid


def _forward_jax(tau, w, c):
    import jax
    import jax.numpy as jnp
    return _forward(tau, w, c, jnp, jax)


def silverstein_cdf(tau, weights, c, *, backend="cpu"):
    """Return CDF knots for a discrete, strictly positive population measure."""
    tau, weights = np.asarray(tau, float), np.asarray(weights, float)
    if (tau.ndim != 1 or not len(tau) or tau.shape != weights.shape
            or not np.isfinite(tau).all() or not np.isfinite(weights).all()
            or np.any(tau <= 0) or np.any(weights <= 0) or not 0 < c <= 1):
        raise ValueError("Invalid positive covariance measure or aspect ratio")
    device = resolve_backend(backend)
    if device is None:
        z, F, valid = _forward(tau, weights, c, np)
    else:
        import jax
        from .WW_fit_backends import _compiled
        fun, _ = _compiled(_forward_jax, 2)
        args = [jax.device_put(np.asarray(a, dtype=device.dtype), device.device)
                for a in (tau, weights, c)]
        z, F, valid = fun(*args)
        z, F, valid = np.asarray(z, float), np.asarray(F, float), bool(valid)
    if not valid:
        raise ValueError("Silverstein forward grid misses probability mass")
    return z, F


def _population(p, xp):
    a, fraction, log_scale, log_ratio = p
    scale = xp.exp(log_scale)
    u = (xp.arange(40, dtype=p.dtype) + .5) / 40
    tau = xp.concatenate((xp.reshape(scale, (1,)),
                          scale * xp.exp(log_ratio - xp.log1p(-u) / (a - 1))))
    w = xp.concatenate((xp.reshape(1 - fraction, (1,)),
                        xp.full((40,), fraction / 40, dtype=p.dtype)))
    return tau, w


def _evaluate(p, x, c, xp, jax=None, *, objective="joint"):
    tau, w = _population(p, xp)
    z, F, valid = _forward(tau, w, c, xp, jax, refine_bulk=(objective == "cdf"))
    cf = xp.interp(x, z, F, left=0., right=1.)
    n = x.shape[0]
    u = (xp.arange(n, dtype=x.dtype) + .5) / n
    residual = 4 * (cf - u)
    if objective == "joint":
        win = min(12, max(3, n // 8))
        residual = xp.concatenate((residual, .25 * xp.log(
            xp.maximum(cf[win:] - cf[:-win], 1e-9) / (win / n))))
    valid = valid & xp.all(xp.isfinite(residual))
    return xp.where(valid, residual, xp.full_like(residual, 8.)), cf, z, F, valid


def _residual_jax(p, x, c):
    import jax
    import jax.numpy as jnp
    return _evaluate(p, x, c, jnp, jax)[0]


def _cdf_residual_jax(p, x, c):
    import jax
    import jax.numpy as jnp
    return _evaluate(p, x, c, jnp, jax, objective="cdf")[0]


DEFAULT_ALPHA_STARTS = (1.2, 1.5, 2.0, 2.4, 3.0, 4.0, 5.0, 6.0)


def _data_start(method, y, n, backend):
    """Use one tail estimate as a starting exponent, never as the final fit."""
    from .WW_sharp_mp import fit_sharp_mp
    from .WW_powerlaw import WWFit
    from .constants import EVALS_THRESH

    if method in ("auto", "sharp_mp", "slope_mp"):
        try:
            mp = fit_sharp_mp(y, (len(y), n), backend=backend)
            if (mp["converged"] and np.isfinite(mp["tail_ks"])
                    and np.isfinite(mp["alpha"]) and mp["alpha"] > 1):
                return "sharp_mp", float(mp["alpha"])
        except (ValueError, FloatingPointError, OverflowError):
            if method != "auto":
                raise
        if method != "auto":
            raise ValueError("Slope-MP did not provide a usable Silverstein start")
    elif method not in ("mle", "ww"):
        raise ValueError("Unknown Silverstein alpha_init: " + method)

    # Match the standard WeightWatcher MLE cutoff on the retained spectrum.
    data = y[y > EVALS_THRESH]
    if len(data) < 8 or data[0] == data[-1]:
        raise ValueError("Insufficient resolved eigenvalues for an MLE start")
    alpha = float(WWFit(data).alpha)
    if not np.isfinite(alpha) or alpha <= 1:
        raise ValueError("Invalid MLE estimate for Silverstein initialization")
    return "mle", alpha


def fit_silverstein(eigenvalues, matrix_shape, *, omit_top=0, backend="cpu",
                    alpha_init=None, objective="joint"):
    """Fit one positive spectrum with a data-driven or explicit alpha start.

    None or "auto" tries Slope-MP, then WW MLE if the seed fails. Pass
    "sharp_mp" or "mle" for a strict seed, 2.4 for the release 0.9.1 start,
    or "multistart" or a sequence to minimize cost over several starts.
    The joint objective uses the CDF and log spacings. Set objective="cdf"
    to fit just the CDF with the same solver and population family.
    """
    if objective not in ("joint", "cdf"):
        raise ValueError("Silverstein objective must be 'joint' or 'cdf'")
    device = resolve_backend(backend)
    try:
        m, n = sorted(operator.index(d) for d in matrix_shape)
        if isinstance(omit_top, (bool, np.bool_)):
            raise TypeError("Boolean trim")
        omit_top = operator.index(omit_top)
    except (TypeError, ValueError) as exc:
        raise ValueError("Silverstein requires one complete 2-D spectrum") from exc
    full = np.asarray(eigenvalues, dtype=np.float64)
    if (m <= 0 or n <= 0 or full.ndim != 1 or len(full) != m
            or not np.isfinite(full).all() or np.any(full < 0)
            or not 0 <= omit_top <= m // 2):
        raise ValueError("Invalid complete spectrum or leading-mode omission")
    y = np.sort(full)[::-1][omit_top:][::-1]
    if len(y) < 20 or y[-1] <= 0 or np.any(y <= y[-1] * 1e-12):
        raise ValueError("Silverstein requires at least 20 positive, resolved modes; "
                         "rank-deficient spectra are not supported")
    method = "auto" if alpha_init is None else alpha_init
    if isinstance(method, str) and method != "multistart":
        source, raw = _data_start(method, y, n, backend)
        starts = np.array([np.clip(raw, 1.08, 6.5)])
    else:
        source = "explicit"
        if isinstance(method, str):
            method = DEFAULT_ALPHA_STARTS
        starts = np.atleast_1d(np.asarray(method, dtype=float))
        if (starts.ndim != 1 or not starts.size or not np.isfinite(starts).all()
                or np.any(starts < 1.08) or np.any(starts > 6.5)):
            raise ValueError("alpha_init requires finite starts in [1.08, 6.5]")
        starts = np.unique(starts)
        if len(starts) > 1:
            source = "multistart"
        raw = None
    fits = []
    last_error = None
    for start in starts:
        try:
            row = _fit_one(y, n, omit_top, device, float(start), objective)
        except (_UnresolvedCDF, FloatingPointError, OverflowError) as exc:
            last_error = exc
            continue
        fits.append(row)
    if not fits:
        raise last_error
    usable = [r for r in fits if r["converged"] and r["k"] >= 2
              and np.isfinite(r["cost"])]
    # Preserve the public failure diagnostics if no candidate qualifies.
    best = min(usable or fits, key=lambda r: r["cost"])
    best.update(objective=objective, init_source=source,
                init_raw=best["alpha_init"] if raw is None else raw,
                init_clipped=raw is not None and raw != best["alpha_init"],
                n_starts=len(starts), n_valid_starts=len(usable),
                alpha_spread=float(np.ptp([r["alpha"] for r in usable]))
                if len(usable) >= 2 else np.nan)
    return best


class _UnresolvedCDF(ValueError):
    pass


def _fit_one(y, n, omit_top, device, alpha_init, objective):
    """Optimize one start using the retained (M - omit_top) / N geometry."""
    scale = float(np.median(y))
    x = y / scale
    c = len(x) / n
    lower = np.array([1.08, .001, np.log(max(x[0] * .1, 1e-10)), 0.])
    upper = np.array([6.5, .999, np.log(x[-1] * 2), np.log(20.)])
    init = np.array([alpha_init, .25, np.log(x[:max(1, int(.75 * len(x)))].mean()),
                     np.log(1.5)])
    p0 = np.clip(init, lower + 1e-6, upper - 1e-6)

    def evaluate(p):
        with np.errstate(over="ignore", under="ignore", invalid="ignore",
                         divide="ignore"):
            return _evaluate(p, x, c, np, objective=objective)

    kwargs = {}
    if device is None:
        residual = lambda p: evaluate(p)[0]
        kwargs["diff_step"] = 3e-3
    else:
        kernel = _residual_jax if objective == "joint" else _cdf_residual_jax
        residual = DeviceResidual(kernel, device, (x, c), lower, upper,
                                  diff_step=3e-3)
        kwargs["jac"] = residual.jac
    opt = least_squares(residual, p0, bounds=(lower, upper), max_nfev=120,
                        ftol=5e-4, loss="soft_l1", **kwargs)
    r, cf, z, F, valid = evaluate(opt.x)
    if not valid:
        raise _UnresolvedCDF("Silverstein forward CDF is unresolved")
    alpha, fraction, ls, lt = opt.x
    k = int(round(fraction * len(x)))
    pop_scale = float(scale * np.exp(ls))
    pop_onset = float(pop_scale * np.exp(lt))
    empirical_cutoff = float(y[-k]) if k else np.nan
    u = (np.arange(len(x)) + .5) / len(x)
    ks = max(np.max(np.arange(1, len(x) + 1) / len(x) - cf),
             np.max(cf - np.arange(len(x)) / len(x)))
    return dict(alpha_init=alpha_init, cost=float(opt.cost),
                alpha=float(alpha), population_alpha=float(alpha),
                alpha_at_bound=bool(alpha <= lower[0] + 1e-5 or
                                    alpha >= upper[0] - 1e-5),
                population_scale=pop_scale, population_onset=pop_onset,
                population_onset_ratio=float(np.exp(lt)),
                population_fraction=float(fraction), k=k,
                empirical_cutoff=empirical_cutoff, q=c,
                cdf_rmse=float(np.sqrt(np.mean((cf - u)**2))),
                cdf_ks=float(ks), score=float(np.sqrt(np.mean(r**2))),
                converged=bool(opt.success), xmax=float(y[-1]), omitted_top=omit_top,
                cdf_x=z * scale, cdf=F,
                fit_backend=device.name if device else "cpu",
                fit_precision=np.dtype(device.dtype).name if device else "float64")
