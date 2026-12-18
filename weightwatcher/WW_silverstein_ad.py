"""CPU Silverstein estimator with a bounded full-spectrum AD objective.

The atom grid and CDF match WW_silverstein._forward. A rational Newton
solve and analytic derivatives avoid repeated bisections per parameter.
"""
from itertools import product

import numpy as np
from scipy.optimize import least_squares
from scipy.special import kl_div

from .WW_silverstein import (_LOG_QUANTILES, _MASSES, _SEED_KEYS,
                             _conditional_ks, _full_ad, NoValidStarts)


def _curve(v, c, dense, *, jac=False):
    """Return dimensionless z, CDF, and optionally their four derivatives."""
    alpha, f, _, log_ratio = v
    tau = np.r_[1., np.exp(log_ratio) * np.exp(_LOG_QUANTILES / (alpha - 1))]
    w = np.r_[1 - f, f * _MASSES]
    # Differentiate the moving knots as well as the covariance atoms.
    da = np.r_[0., -_LOG_QUANTILES / (alpha - 1)**2]
    dr = np.r_[0., np.ones_like(_MASSES)]
    offsets = np.array([.96, 1., 1.04])
    if c < .1:
        offsets = np.r_[offsets, 1 + np.sqrt(c)*np.r_[-4:0, 1:5]/4.]
    h = np.arange(110) / 109.
    high = tau[-1] * (2 + 2*np.sqrt(c))
    a = np.r_[(tau[:, None]*offsets).ravel(), np.exp(np.linspace(-3.5, 4., dense)),
              np.exp(np.log(1e-7)*(1-h) + np.log(high)*h)]
    order = np.argsort(a)
    a = a[order]
    d = a[:, None] - tau
    d2 = d*d
    wt = c*w*tau
    wt2 = wt*tau

    # Solve sum(c*w*tau² / ((a-tau)² + y)) = 1 for y = Im(u)².
    # Start at a lower bound. Newton on the concave reciprocal sum
    # approaches its root from below. In gaps the solution stays at zero.
    y = np.maximum(0., (wt2 - d2).max(axis=1))
    for _ in range(40):
        inv = 1. / (d2 + y[:, None])
        weights = wt2*inv
        total = weights.sum(axis=1)
        active = total > 1 + 2e-14
        if not active.any():
            break
        slope = np.einsum("ij,ij->i", weights, inv)
        y[active] += (total[active] * (total[active]-1)) / slope[active]
    else:
        raise FloatingPointError("Unresolved Silverstein boundary")
    b = np.sqrt(y)
    real = (a[:, None]*d + y[:, None])*inv
    z = a + (wt*real).sum(axis=1)
    rho = b / (np.pi*c*(a*a+y))
    angles = np.arctan2(b[:, None], d)
    p = 1 + z*rho - ((1-c)/c*np.arctan2(b, a) + (angles*w).sum(axis=1))/np.pi

    keep = np.flatnonzero(z > 0.)
    if np.any(np.diff(z[keep]) < 0.):
        keep = keep[np.argsort(z[keep])]
    cdf = np.maximum.accumulate(np.clip(p[keep], 0., 1.))
    if len(cdf) < 5 or not (cdf[0] <= .03 and cdf[-1] >= .97):
        raise FloatingPointError("Silverstein CDF misses probability mass")
    if not jac:
        return z[keep], cdf

    # Implicit differentiation on the boundary Im(z) = 0.
    A = 1 - total + 2*y*np.einsum("ij,ij->i", weights, inv)
    B = 2*b*np.einsum("ij,ij,ij->i", weights, d, inv)
    H = np.divide(B, A, out=np.zeros_like(A), where=y > 0)
    move = (A + B*H)*a
    imag = -b[:, None]*tau*inv
    dt = wt*(real**2 - imag**2 + (2*H)[:, None]*real*imag)
    df = c*tau*np.r_[-1., _MASSES]
    knot_a = np.r_[np.repeat(da, len(offsets)), np.zeros(dense), h*da[-1]][order]
    knot_r = np.r_[np.repeat(dr, len(offsets)), np.zeros(dense), h][order]
    dz = np.column_stack((move*knot_a + (dt*da).sum(axis=1),
                          ((real + H[:, None]*imag)*df).sum(axis=1), z,
                          move*knot_r + dt[:, 1:].sum(axis=1)))
    dp = np.column_stack(((imag*(w*da)).sum(axis=1),
                          angles[:, 0] - (angles[:, 1:]*_MASSES).sum(axis=1),
                          (imag*w).sum(axis=1), (imag[:, 1:]*w[1:]).sum(axis=1)))
    dp = dp/np.pi + rho[:, None]*dz
    return z[keep], cdf, dz[keep], dp[keep]


def _evaluate(v, x, c, dense=256):
    """Interpolate between moving knots and apply the chain rule there."""
    z, F, dz, dF = _curve(v, c, dense, jac=True)
    y = x / np.exp(v[2])
    p = np.interp(y, z, F, left=0., right=1.)
    hi = np.searchsorted(z, y, side="right")
    inside = (hi > 0) & (hi < len(z))
    hi = hi[inside]
    lo = hi - 1
    span = z[hi] - z[lo]
    t = ((y[inside] - z[lo]) / span)[:, None]
    slope = ((F[hi] - F[lo]) / span)[:, None]
    J = np.zeros((len(x), 4))
    J[inside] = (1-t)*(dF[lo] - slope*dz[lo]) + t*(dF[hi] - slope*dz[hi])
    return p, J


def _ad_residual(p, q):
    """Squared norm equals full AD minus its value at the midpoints q."""
    n = len(p)
    clipped = (p <= 1e-12) | (p >= 1 - 1e-12)
    p = np.clip(p, 1e-12, 1 - 1e-12)
    d = kl_div(q, p) + kl_div(1-q, 1-p)
    e = np.sign(p-q)*np.sqrt(np.maximum(0., 2/n*d))
    # Use the continuous limit when the two KL terms lose precision.
    small = (abs(p-q) < 1e-7*q*(1-q)) | (d <= 0.)
    g = 1./np.sqrt(n*q*(1-q))
    e[small] = ((p-q)*g)[small]
    np.divide(p-q, n*e*p*(1-p), out=g, where=~small)
    g[clipped] = 0.
    return e, g


def _positions(center, lo, hi, search, fixed):
    """Benchmark perturbations, reproducible without changing global RNG."""
    yield center
    if search:
        for a, f, r, s in np.random.default_rng(42).uniform(-1, 1, (8, 4)):
            v = center.copy()
            if not fixed:
                v[0] += .5*a
            v[1] *= 2**f
            v[2:] += np.log(1.5)*np.array([s, r])
            yield np.clip(v, lo, hi)


def _score(v, x, c):
    z, F = _curve(v, c, 2048)
    p = np.interp(x/np.exp(v[2]), z, F, left=0., right=1.)
    return float(_full_ad(p)), p, z, F


def _fine_grid(center, x, c, lo, hi, fixed):
    """Local grid of up to 3^4 candidates around the coarse AD winner."""
    a, f, s, r = center
    steps = [0., -.10, .10]
    axes = ([a] if fixed else a + np.array(steps), f*2**np.array(steps),
            s + np.array([0., -.01, .01]), r + np.array(steps))
    best = center
    score = np.inf
    for v in product(*axes):
        v = np.asarray(v)
        if np.all((lo <= v) & (v <= hi)):
            value = _score(v, x, c)[0]
            if value < score:
                best, score = v, value
    return best, score


def fit_ad(y, n, omit_top, window, center, search, fix_alpha, onset_l2,
           source, raw, rank, grid):
    """Fit resolved sorted eigenvalues, preserving the fit_silverstein schema."""
    m, scale = len(y), float(np.median(y))
    x, c = y/scale, m/n
    q = (np.arange(m) + .5)/m
    lo = np.array([1.08, .001, np.log(max(x[0]*.1, 1e-10)), 0.])
    hi = np.array([6.5, .999, np.log(2*x[-1]), np.log(20.)])
    grid_only = source == "grid_only"
    v0 = np.clip([*center[:2], np.log(center[2]/scale), np.log(center[3])], lo, hi)
    info = dict(rank, **grid, init_source=source, init_raw=raw[0],
                init_clipped=raw != center, tail_count=len(window)-1)
    if source == "full_ad_fine":
        v0, info["fine_grid_ad"] = _fine_grid(v0, x, c, lo, hi, fix_alpha)

    def unpack(v):
        return float(v[0]), float(v[1]), float(scale*np.exp(v[2])), float(np.exp(v[3]))

    info.update({k + "_center": v for k, v in zip(_SEED_KEYS, unpack(v0))})
    skip = int(fix_alpha)
    penalty_scale = np.sqrt(2.*m*onset_l2)

    def full(u):
        return np.r_[v0[0], u] if fix_alpha else u

    def residual(u):
        p, J = _evaluate(full(u), x, c)
        e, g = _ad_residual(p, q)
        J = J[:, skip:]*g[:, None]
        if onset_l2:
            e = np.r_[e, penalty_scale*u[-1]]
            J = np.vstack([J, np.zeros(len(u))])
            J[-1, -1] = penalty_scale
        residual.point, residual.derivative = u.copy(), J
        return e

    def jac(u):
        if not np.array_equal(u, residual.point):
            residual(u)
        return residual.derivative

    fits = []
    starts = list(_positions(v0, lo, hi, search and not grid_only, fix_alpha))
    for i, start in enumerate(starts):
        try:
            v = start
            if not grid_only:
                fit = least_squares(residual, start[skip:], jac=jac,
                                    bounds=(lo[skip:], hi[skip:]), method="trf",
                                    max_nfev=55, ftol=2e-6, xtol=1e-7, gtol=1e-7)
                if not fit.success:
                    continue
                v = full(fit.x)
            if round(v[1]*m) < 2:
                continue
            ad = _score(v, x, c)[0]
            penalty = float(m*onset_l2*v[-1]**2)
            if np.isfinite(ad):
                local_ad = ad if grid_only else float(_full_ad(q) + 2*(fit.cost-penalty))
                fits.append((ad + 2*penalty, i, v, local_ad, 0 if grid_only else fit.nfev))
        except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError):
            continue

    info.update(n_starts=len(starts), n_valid_starts=len(fits))
    if not fits:
        raise NoValidStarts(info)
    _, winner, v, local_ad, nfev = min(fits, key=lambda item: item[0])
    a, f, pop_scale, ratio = unpack(v)
    ad, p, z, F = _score(v, x, c)
    k = round(f*m)
    ks = float(np.max(abs(p-q)) + .5/m)
    tail_ks = _conditional_ks(p[-len(window):])
    bound = min(a-lo[0], hi[0]-a) <= 1e-5
    penalty = float(m*onset_l2*v[-1]**2)
    cost = .5*ad + penalty
    info.update(winner=winner, nfev=nfev, ad=ad, local_ad=local_ad,
                alpha_at_bound=bool(bound), tail_ks=tail_ks, cost=cost)
    if bound and not fix_alpha:
        raise NoValidStarts(info)
    info.update({k + "_init": t for k, t in zip(_SEED_KEYS, unpack(starts[winner]))})
    return dict(info, objective="ad", alpha=a, population_alpha=a, alpha_fixed=bool(fix_alpha),
                alpha_spread=float(np.ptp([r[2][0] for r in fits])) if len(fits)>1 else np.nan,
                population_scale=pop_scale, population_fraction=f, population_onset_ratio=ratio,
                population_onset=pop_scale*ratio, k=k, empirical_cutoff=float(y[-k]),
                onset_l2=onset_l2, penalty_cost=penalty, data_cost=.5*ad,
                cdf_ks=ks, cdf_rmse=float(np.sqrt(np.mean((p-q)**2))), score=ad,
                q=c, converged=True, xmax=float(y[-1]), omitted_top=omit_top,
                cdf_x=z*pop_scale, cdf=F, fit_backend="cpu", fit_precision="float64")
