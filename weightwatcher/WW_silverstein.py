"""Experimental Silverstein covariance-spectrum fit.

Adapted from rg_optimizers experiments/power_law_fit/population_evt.py.
H is a point mass plus a discretized Pareto population tail. The forward
map is the Silverstein companion Stieltjes equation, integrated via its log potential. No alpha=2 or ERG
target is used. Population mass does not identify the observed ECS.
"""
import json
import operator
from collections.abc import Mapping
from functools import lru_cache
from itertools import product
from numbers import Real

import numpy as np
from scipy.optimize import least_squares

from .WW_fit_backends import DeviceResidual, resolve_backend


def _forward(tau, w, c, xp, jax=None, *, refine_bulk=False, bulk_points=None,
             active_only=False):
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
        dense = xp.min(tau) * xp.exp(xp.linspace(-3.5, 4., bulk_points or extra.size, dtype=tau.dtype))
        if bulk_points is None:
            extra = xp.where(c < .1, extra, dense)
        else:
            # Host-only scoring can afford a larger grid. Keep the local
            # atom neighborhoods for narrow bands at small aspect ratios.
            extra = xp.concatenate((extra, dense)) if c < .1 else dense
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

    # In float64 the small finite differences near the log-onset bound
    # must resolve the forward CDF beyond the old 34-step bisection error.
    # In float32, 34 steps already reach the arithmetic precision limit.
    iterations = 52 if np.dtype(tau.dtype).itemsize >= 8 else 34
    if active_only:
        # Dense CPU grid only. Inactive knots use the floor below, so skip
        # their bisections and reuse one buffer for the active denominators.
        lo, hi = floor[active], ceiling[active]
        squared = np.square(dn[active])
        tmp = np.empty_like(squared)
        for _ in range(iterations):
            mid = np.sqrt(lo) * np.sqrt(hi)
            np.divide(mid[:, None], tau, out=tmp)
            np.square(tmp, out=tmp)
            np.add(squared, tmp, out=tmp)
            np.maximum(tmp, tiny, out=tmp)
            np.divide(w, tmp, out=tmp)
            above = c * tmp.sum(axis=1) > 1
            lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
        floor[active], ceiling[active] = lo, hi
    elif jax is None:
        for i in range(iterations):
            floor, ceiling = step(i, (floor, ceiling))
    else:
        floor, ceiling = jax.lax.fori_loop(0, iterations, step, (floor, ceiling))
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


def _fixed_residual_jax(q, x, c, alpha):
    import jax.numpy as jnp
    return _residual_jax(jnp.concatenate((alpha.reshape(1), q)), x, c)


def _fixed_cdf_residual_jax(q, x, c, alpha):
    import jax.numpy as jnp
    return _cdf_residual_jax(jnp.concatenate((alpha.reshape(1), q)), x, c)


_GRID_METHODS = ("full_ad", "full_ad_fine", "grid_only")
_SEED_KEYS = ("alpha", "fraction", "scale", "onset_ratio")
_LIMITS = {"alpha": (1.08, 6.5), "fraction": (.001, .999), "onset_ratio": (1., 20.)}


def validate_init(init):
    """Parse a named method, inline JSON object or mapping without mutation."""
    if init is None:
        return {}
    if isinstance(init, str):
        if init in _GRID_METHODS:
            return {"method": init}
        try:
            init = json.loads(init)
        except ValueError as exc:
            raise ValueError("Silverstein init must be a named grid method or a JSON object") from exc
    if not isinstance(init, Mapping):
        raise ValueError("Silverstein init must be a mapping or JSON object")
    result = {}
    for key, value in init.items():
        if key == "method":
            if not isinstance(value, str) or value not in _GRID_METHODS:
                raise ValueError(f"Silverstein init method must be one of {_GRID_METHODS}")
            result[key] = value
            continue
        if key == "local_search":
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError("Silverstein init local_search must be boolean")
            result[key] = bool(value)
            continue
        if key not in _SEED_KEYS:
            raise ValueError(f"Unknown Silverstein init field: {key}")
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"Silverstein init {key} must be numeric")
        try:
            number = float(value)
        except OverflowError as exc:
            raise ValueError(f"Silverstein init {key} must be finite") from exc
        if not np.isfinite(number) or number <= 0:
            raise ValueError(f"Silverstein init {key} must be positive and finite")
        if key in _LIMITS:
            lo, hi = _LIMITS[key]
            if not lo <= number <= hi:
                raise ValueError(f"Silverstein init {key} must be in [{lo}, {hi}]")
        result[key] = number
    if "method" in result and any(k in result for k in _SEED_KEYS):
        raise ValueError("Silverstein full_ad cannot be combined with numeric seed overrides")
    return result


def _seed(y, n, backend, overrides, fix_alpha):
    """Map Slope-MP sample parameters to population starting guesses."""
    if all(k in overrides for k in _SEED_KEYS):
        return "explicit", tuple(overrides[k] for k in _SEED_KEYS)
    from .WW_sharp_mp import fit_sharp_mp

    mp = fit_sharp_mp(y, (len(y), n), backend=backend)
    if not mp.get("converged"):
        raise ValueError("Slope-MP did not converge for Silverstein initialization")
    scale = mp.get("bulk_mean", np.nan)
    onset = mp.get("tail_onset", np.nan)
    if not all(isinstance(v, Real) and 0 < v < np.inf for v in (scale, onset)):
        raise ValueError("Slope-MP returned an invalid scale or onset")
    params = dict(alpha=mp.get("alpha"), fraction=mp.get("tail_weight"),
                  scale=scale, onset_ratio=onset / scale)
    params.update(overrides)
    raw = tuple(params[k] for k in _SEED_KEYS)
    if (not all(isinstance(v, Real) and np.isfinite(v) for v in raw)
            or raw[0] <= 1 or not 0 < raw[1] < 1
            or raw[3] <= 0):
        raise ValueError("Slope-MP returned an invalid Silverstein seed")
    if fix_alpha and not 1.08 <= raw[0] <= 6.5:
        raise ValueError("Fixed Slope-MP alpha is outside Silverstein bounds")
    return ("sharp_mp+override" if overrides else "sharp_mp"), raw


def _local_starts(center, lower, upper, fix_alpha):
    """Change one coordinate at a time, skipping duplicates at the bounds."""
    seen = {center}
    yield center
    for i, step in enumerate((.5, 2., 1.25, 1.25)):
        if i == 0 and fix_alpha:
            continue
        for sign in (-1, 1):
            p = list(center)
            p[i] = p[i] + sign * step if i == 0 else p[i] * step**sign
            p[i] = min(upper[i], max(lower[i], p[i]))
            start = tuple(p)
            if start not in seen:
                seen.add(start)
                yield start


# Resolve the upper tail for selection without changing the 40-atom solver.
# Each dyadic survival interval contributes ten midpoint quadrature nodes.
def _tail_quadrature():
    knots = 1. - np.r_[2.**(-np.arange(13)), 0.]
    edges = np.r_[np.linspace(knots[:-1], knots[1:], 10, endpoint=False,
                              axis=1).ravel(), 1.]
    return -np.log1p(-.5 * (edges[1:] + edges[:-1])), np.diff(edges)


_LOG_QUANTILES, _MASSES = _tail_quadrature()


# rg_optimizers #202, grid/dyadic/panel.py. Fractions are normalized
# population masses, independent of the number of observed eigenvalues.
_AD_ALPHAS = (1.1, 1.4, 1.65, 1.9, 2., 2.25, 2.5, 3., 4., 5., 6.5)
_AD_FRACTIONS = tuple(k / 128 for k in (1, 3, 8, 16, 32, 48, 80, 112, 127))
_AD_RATIOS = (1., 1.5, 3., 6., 20.)
_AD_STEPS = np.array([.01, .02, .035, .05, .075, .1, .15, .2, .3, .5, .8, 1.6])
_AD_SCALES = np.exp(np.r_[-_AD_STEPS[::-1], 0., _AD_STEPS])


def _full_ad(cdf):
    """Anderson-Darling A² / n on the entire ordered sample, along the last axis."""
    n = cdf.shape[-1]
    p = np.clip(cdf, 1e-12, 1. - 1e-12)
    terms = (2 * np.arange(n) + 1) * (np.log(p) + np.log1p(-p[..., ::-1]))
    return np.maximum(0., -1. - np.sum(terms, axis=-1) / n**2)


@lru_cache(maxsize=2)
def _ad_bank(aspect):
    """Cache dimensionless CDFs for two aspect ratios, never layer data."""
    bank = []

    def add(model, alpha, fraction, ratio, tau, weights):
        z, cdf, valid = _forward(tau, weights, aspect, np, refine_bulk=True,
                                 bulk_points=2048, active_only=True)
        median = np.interp(.5, cdf, z)
        if not valid or not np.isfinite(median) or median <= 0:
            raise ValueError(f"Invalid Silverstein full_ad grid CDF for aspect {aspect}")
        bank.append((model, alpha, fraction, ratio, median, z, cdf))

    for a, f, r in product(_AD_ALPHAS, _AD_FRACTIONS, _AD_RATIOS):
        tau = np.r_[1., r * np.exp(_LOG_QUANTILES / (a - 1))]
        add("pareto", a, f, r, tau, np.r_[1. - f, f * _MASSES])
    for f, r in product(_AD_FRACTIONS, _AD_RATIOS[1:]):
        add("two_atom", None, f, r, np.array([1., r]), np.array([1. - f, f]))
    add("mp", None, 0., 1., np.ones(1), np.ones(1))
    return tuple(bank)


def _full_ad_seed(sample, aspect):
    """Select the best Pareto seed and score the best competing null separately."""
    median = np.median(sample)
    if not np.isfinite(median) or median <= 0:
        raise ValueError("Silverstein full_ad needs a positive finite sample median")
    bank = _ad_bank(aspect)
    best_ad = null_ad = np.inf
    seed = null_model = None
    for model, a, f, r, grid_median, z, cdf in bank:
        scales = (median / grid_median) * _AD_SCALES
        p = np.interp(sample / scales[:, None], z, cdf, left=0., right=1.)
        scores = _full_ad(p)
        i = np.argmin(scores)
        # Strict comparison and increasing scales preserve the benchmark tie order.
        if model == "pareto":
            if scores[i] < best_ad:
                best_ad = float(scores[i])
                seed = (a, f, float(scales[i]), r)
        elif scores[i] < null_ad:
            null_ad, null_model = float(scores[i]), model
    if seed is None or null_model is None:
        raise ValueError("No finite Silverstein full_ad grid comparison")
    return seed, dict(grid_ad=best_ad, grid_null_ad=null_ad, grid_null_model=null_model,
                      grid_candidates=len(bank) * len(_AD_SCALES))


def _conditional_ks(cdf):
    """Two-sided KS for the points strictly above the first (threshold) value."""
    if len(cdf) < 3 or 1. - cdf[0] <= np.finfo(float).eps:
        return np.nan
    survival = 1. - cdf[0]
    conditional = (cdf[1:] - cdf[0]) / survival
    n = len(conditional)
    return float(np.max(np.abs(conditional - (np.arange(n) + .5) / n)) + .5 / n)


def _tail_score(window, aspect, row):
    """Score a fixed sample window with a denser, stratified population CDF."""
    f = row["population_fraction"]
    ratio = row["population_onset_ratio"]
    tau = np.r_[1., ratio * np.exp(_LOG_QUANTILES / (row["alpha"] - 1))]
    weights = np.r_[1. - f, f * _MASSES]
    z, F, valid = _forward(tau, weights, aspect, np, refine_bulk=True, bulk_points=2048)
    if not valid:
        return np.nan
    cf = np.interp(window / row["population_scale"], z, F, left=0., right=1.)
    return _conditional_ks(cf)


def _rank_profile(eigenvalues, omit_top=0):
    """Return the resolved fit sample and full-spectrum energy diagnostics."""
    full = np.sort(np.asarray(eigenvalues, dtype=np.float64))
    if (full.ndim != 1 or not full.size or not np.isfinite(full).all()
            or full[0] < 0 or not 0 <= omit_top <= len(full) // 2):
        raise ValueError("Invalid spectrum for rank diagnostics")
    sample = full[:len(full) - omit_top]
    cutoff = float(sample[-1] * 1e-12)
    first = int(np.searchsorted(sample, cutoff, side="right"))
    # Energy probabilities are squared singular values normalized by their sum.
    # Keep small modes and omitted leading modes in this independent diagnostic.
    if full[-1] > 0:
        p = full[::-1] / full[-1]
        p = p[p > 0]
        p /= p.sum()
        effective = float(np.exp(-np.dot(p, np.log(p))))
        rank99 = int(np.searchsorted(np.cumsum(p), .99) + 1)
    else:
        effective, rank99 = 0., 0
    return sample[first:], dict(
        original_rank=len(full), fit_rank=len(sample) - first,
        excluded_modes=first, resolution_cutoff=cutoff,
        rank_deficient=bool(np.any(full <= full[-1] * 1e-12)),
        energy_effective_rank=effective, energy_rank99=rank99,
        rank_collapse=effective / len(full) <= .10)


def fit_silverstein(eigenvalues, matrix_shape, *, omit_top=0, backend="cpu",
                    init=None, objective="cdf", fix_alpha=False, onset_l2=0.):
    """Initialize a population fit from Slope-MP or the full AD grid.

    Filter modes at or below 1e-12 times the retained maximum before
    Slope-MP initialization and fitting. Use resolved dimension / larger dimension
    as the conditional aspect ratio. This is a reduced-rank approximation.
    The optional init mapping or JSON object overrides alpha, fraction, scale
    (in eigenvalue units) and onset_ratio. Supplying all four skips Slope-MP.
    init="full_ad" uses one Pareto start selected by full-spectrum AD
    before rank filtering and after omit_top. The grid always runs on CPU.
    Set local_search in the mapping to override the default search behavior.
    objective="ad" uses a CPU trust-region solve and ranks starts by dense
    full-spectrum AD. Its default is a Slope-MP center and eight reproducible
    perturbations. To refine a grid winner use "full_ad" or "full_ad_fine"
    (adds a local grid). Use "grid_only" to score without local optimization.
    For legacy objectives, minimize CDF residuals with optional log spacings.
    These legacy fits select by upper-decile conditional KS, then cost.
    If the winning free exponent hits a bound, report the fit as unresolved.
    fix_alpha removes the exponent from the search and optimization.
    """
    overrides = validate_init(init)
    method = overrides.pop("method", None)
    search = overrides.pop("local_search", method is None)
    if objective not in ("joint", "cdf", "ad"):
        raise ValueError("Silverstein objective must be 'joint', 'cdf' or 'ad'")
    if method in ("full_ad_fine", "grid_only") and objective != "ad":
        raise ValueError(f"{method} requires the Silverstein objective 'ad'")
    if objective == "ad":
        if backend not in ("cpu", "auto"):
            raise ValueError("Silverstein objective 'ad' currently requires the CPU backend")
        backend = "cpu"
    if not isinstance(fix_alpha, (bool, np.bool_)):
        raise ValueError("fix_alpha must be boolean")
    if (isinstance(onset_l2, (bool, np.bool_))
            or not isinstance(onset_l2, (int, float, np.integer, np.floating))
            or not np.isfinite(onset_l2) or onset_l2 < 0):
        raise ValueError("onset_l2 must be a finite nonnegative number")
    if method == "grid_only" and (search or fix_alpha or onset_l2):
        raise ValueError("grid_only cannot use local_search, fix_alpha or onset_l2")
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
    y, rank = _rank_profile(full, omit_top)
    if len(y) < 20:
        raise ValueError("Silverstein requires at least 20 positive, resolved modes")

    # Reject unusable tails before building any grid. Strict exceedances
    # exclude ties at the threshold.
    threshold = y[-1 - (len(y) + 9) // 10]
    window = y[np.searchsorted(y, threshold, side="right") - 1:]
    if len(window) < 3:
        raise ValueError("Silverstein tail KS requires at least two strict exceedances")

    grid = {}
    if method in _GRID_METHODS:
        source = method
        sample = np.sort(full)[:m - omit_top]
        raw, grid = _full_ad_seed(sample, len(sample) / n)
    else:
        source, raw = _seed(y, n, backend, overrides, fix_alpha)
    median = float(np.median(y))
    lower = (1.08, .001, max(y[0] * .1, median * 1e-10), 1.)
    upper = (6.5, .999, y[-1] * 2, 20.)
    center = tuple(float(v) for v in np.clip(raw, lower, upper))
    if objective == "ad":
        from .WW_silverstein_ad import fit_ad
        return fit_ad(y, n, omit_top, window, center, search, fix_alpha, onset_l2,
                      source, raw, rank, grid)
    starts = list(_local_starts(center, lower, upper, fix_alpha)) if search else [center]

    fits = []
    for start in starts:
        try:
            row = _fit_one(y, n, omit_top, device, start, objective,
                           fix_alpha=fix_alpha, onset_l2=onset_l2)
            if not (row["converged"] and row["k"] >= 2 and np.isfinite(row["cost"])):
                continue
            row["tail_ks"] = _tail_score(window, len(y) / n, row)
            if np.isfinite(row["tail_ks"]):
                fits.append(row)
        except (_UnresolvedCDF, FloatingPointError, OverflowError):
            continue
    diagnostics = dict(init_source=source, init_raw=raw[0], init_clipped=raw != center,
                       n_starts=len(starts), n_valid_starts=len(fits),
                       tail_count=len(window) - 1)
    diagnostics.update(rank)
    diagnostics.update(grid)
    diagnostics.update({key + "_center": value for key, value in zip(_SEED_KEYS, center)})
    if not fits:
        raise NoValidStarts(diagnostics)
    best = min(fits, key=lambda r: (r["tail_ks"], r["cost"]))
    if not fix_alpha and best.get("alpha_at_bound", False):
        diagnostics.update(alpha_at_bound=True, tail_ks=best["tail_ks"], cost=best["cost"])
        raise NoValidStarts(diagnostics)
    best.update(diagnostics, objective=objective,
                alpha_spread=float(np.ptp([r["alpha"] for r in fits]))
                if len(fits) >= 2 else np.nan)
    return best


class NoValidStarts(ValueError):
    """Carry the attempted search into a failed per-layer result."""

    def __init__(self, diagnostics):
        if diagnostics.get("alpha_at_bound"):
            super().__init__("Silverstein exponent unresolved: best fit hit an alpha bound")
        else:
            super().__init__(f"No valid Silverstein fit from {diagnostics['n_starts']} starts")
        self.diagnostics = diagnostics


class _UnresolvedCDF(ValueError):
    pass


def _penalized_loss(z):
    """SciPy soft_l1 on the data, exact quadratic loss on the final residual."""
    t = 1. + z
    rho = np.vstack((2 * (np.sqrt(t) - 1), t**(-.5), -.5 * t**(-1.5)))
    rho[:, -1] = (z[-1], 1., 0.)
    return rho


def _fit_one(y, n, omit_top, device, seed, objective, *,
             fix_alpha=False, onset_l2=0.):
    """Optimize one start using the retained (M - omit_top) / N geometry."""
    scale = float(np.median(y))
    x = y / scale
    c = len(x) / n
    lower = np.array([1.08, .001, np.log(max(x[0] * .1, 1e-10)), 0.])
    upper = np.array([6.5, .999, np.log(x[-1] * 2), np.log(20.)])
    alpha_init, fraction_init, scale_init, ratio_init = seed
    init = np.array([alpha_init, fraction_init, np.log(scale_init / scale),
                     np.log(ratio_init)])
    p0 = np.clip(init, lower + 1e-6, upper - 1e-6)

    def evaluate(p):
        with np.errstate(over="ignore", under="ignore", invalid="ignore",
                         divide="ignore"):
            return _evaluate(p, x, c, np, objective=objective)

    # Eliminate the alpha coordinate. Equal bounds and tiny intervals still
    # leave a spurious variable or cause scipy.optimize to reject the fit.
    start = int(fix_alpha)
    penalty_scale = np.sqrt(2. * len(x) * onset_l2)

    def full(q):
        return np.r_[alpha_init, q] if fix_alpha else q

    kwargs = {}
    if device is None:
        def values(q):
            return evaluate(full(q))[0]
        kwargs["diff_step"] = 3e-3
    else:
        if fix_alpha:
            # Keep the exponent out of device finite differences as well.
            kernel = _fixed_residual_jax if objective == "joint" else _fixed_cdf_residual_jax
            args = (x, c, alpha_init)
        else:
            kernel = _residual_jax if objective == "joint" else _cdf_residual_jax
            args = (x, c)
        values = DeviceResidual(kernel, device, args, lower[start:], upper[start:],
                                diff_step=3e-3)

        def jac(q):
            j = values.jac(q)
            if onset_l2:
                extra = np.zeros(len(q))
                extra[-1] = penalty_scale
                j = np.vstack((j, extra))
            return j

        kwargs["jac"] = jac

    def residual(q):
        data = values(q)
        return np.r_[data, penalty_scale * q[-1]] if onset_l2 else data

    opt = least_squares(residual, p0[start:], bounds=(lower[start:], upper[start:]),
                        max_nfev=120, ftol=5e-4,
                        loss=_penalized_loss if onset_l2 else "soft_l1", **kwargs)
    solution = full(opt.x)
    r, cf, z, F, valid = evaluate(solution)
    if not valid:
        raise _UnresolvedCDF("Silverstein forward CDF is unresolved")
    alpha, fraction, ls, lt = solution
    penalty = float(len(x) * onset_l2 * lt**2)
    k = int(round(fraction * len(x)))
    pop_scale = float(scale * np.exp(ls))
    pop_onset = float(pop_scale * np.exp(lt))
    empirical_cutoff = float(y[-k]) if k else np.nan
    u = (np.arange(len(x)) + .5) / len(x)
    ks = max(np.max(np.arange(1, len(x) + 1) / len(x) - cf),
             np.max(cf - np.arange(len(x)) / len(x)))
    return dict(alpha_init=alpha_init, fraction_init=fraction_init,
                scale_init=scale_init, onset_ratio_init=ratio_init, cost=float(opt.cost),
                alpha_fixed=bool(fix_alpha), onset_l2=float(onset_l2),
                penalty_cost=penalty, data_cost=float(opt.cost) - penalty,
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
