"""Experimental CPU Slope-MP with a joint, paired singular-vector entropy loss.

The public functions in this module leave the default Slope-MP estimator intact.
Inputs are complete, paired spectra and legacy WW histogram entropies in nats.
"""
from functools import lru_cache
import operator

import numpy as np

from .WW_sharp_mp import (_fit, _CONFIG, fit_sharp_mp, mp_values, tail_values,
                          selected_tail_ks)


def _histograms(rows):
    """Vectorized WW 100-bin entropy for real vectors, including constant magnitudes."""
    from .constants import EPSILON
    vals = []
    for begin in range(0, len(rows), 64):
        x = np.abs(rows[begin:begin+64]).astype(np.float64)
        constant = np.ptp(x, axis=1) <= 32 * np.finfo(float).eps * x.max(axis=1)
        x -= x.mean(axis=1, keepdims=True)
        lo, hi = x.min(axis=1), x.max(axis=1)
        lo[constant], hi[constant] = -.5, .5
        bins = np.linspace(lo, hi, 101, axis=1)
        ids = np.clip(((x-lo[:, None]) / (hi-lo)[:, None] * 100).astype(int), 0, 99)
        j = np.arange(len(x))[:, None]
        ids -= (x < bins[j, ids])
        ids += (x >= bins[j, ids+1]) & (ids < 99)
        h = np.bincount((ids + 100*j).ravel(), minlength=100*len(x)).reshape(-1, 100)
        p = h / np.diff(bins, axis=1) / x.shape[1] + EPSILON
        p /= p.sum(axis=1, keepdims=True)
        ent = -(p*np.log(p)).sum(axis=1)
        ent[constant] = 0.
        vals.append(ent)
    return np.concatenate(vals)


@lru_cache(maxsize=64)
def _reference(length):
    """Marginal null of one singular vector of a real i.i.d. Gaussian matrix."""
    rng = np.random.default_rng(817319 + length)
    values = []
    for _ in range(32):
        a = rng.normal(size=(64, length))
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        values.append(_histograms(a))
    return np.sort(np.concatenate(values))


def _percentile(h, length):
    ref = _reference(length)
    return (np.searchsorted(ref, h, 'left') + np.searchsorted(ref, h, 'right')) / (2*len(ref))


def _prepare(eigenvalues, matrix_shape, u, v):
    try:
        m, n = [operator.index(j) for j in matrix_shape]
    except (TypeError, ValueError) as exc:
        raise ValueError('Expected the original two matrix dimensions') from exc
    r = min(m, n)
    x, u, v = [np.asarray(t, dtype=float) for t in (eigenvalues, u, v)]
    if r < 12 or any(t.shape != (r,) or not np.isfinite(t).all() or np.any(t < 0)
                     for t in (x, u, v)):
        raise ValueError('Need a complete, finite nonnegative ESD and paired U/V entropies, at least 12 modes')
    order = np.argsort(x)[::-1]
    x, u, v = x[order], u[order], v[order]
    good = x > max(x[0], 1.e-300) * 1.e-12
    if good.sum() < 12:
        raise ValueError('Fewer than 12 resolved modes')
    z = np.array([_percentile(u[good], m), _percentile(v[good], n)])
    return x, x[good], z


def _evidence(z):
    low, high = np.maximum(1.-2*z, 0.).mean(axis=0), np.maximum(2*z-1., 0.).mean(axis=0)
    if min(low.sum(), high.sum()) <= 1.e-12:
        return None
    return low/low.sum(), high/high.sum()


def _prob(x, mu, q, a, t, pi, width):
    """Posterior using probability in a small log window to soften sharp edges."""
    bounds = x[None, :] * np.exp([[-width], [width]])
    mc = mp_values(bounds, q, mu)[0]
    tc = tail_values(bounds, "sharp", a, t, 1.)[0]
    mp = (1.-pi)*np.maximum(mc[1]-mc[0], 0.)
    pl = pi*np.maximum(tc[1]-tc[0], 0.)
    # An unsupported gap has neutral responsibility; the CDF still penalizes it.
    return np.divide(pl, mp+pl, out=np.full_like(x, .5), where=mp+pl > 1.e-15)


def _metrics(post, z):
    ev = _evidence(z)
    if ev is None:
        return dict(low_recall=np.nan, high_inclusion=np.nan, separation=np.nan, entropy_loss=0.)
    low, high = ev
    recall, inclusion = float(low@post), float(high@post)
    return dict(low_recall=recall, high_inclusion=inclusion,
                separation=recall-inclusion, entropy_loss=float(low@(1.-post)+high@post))


def probabilities(result, resolved_eigenvalues, width=.04):
    """Window-based responsibilities, preserving input order."""
    return _prob(np.asarray(resolved_eigenvalues, dtype=float), result['bulk_mean'], result['q'],
                 result['alpha'], result['tail_onset'], result['tail_weight'], width)


def _joint(full, x, z, shape, base, gamma, width):
    """x and z are ordered largest first, while _fit evaluates smallest first."""
    base_post = probabilities(base, x, width)
    initial = _metrics(base_post, z)
    ev = _evidence(z)
    weight = gamma * base['score']
    best = base.copy()
    attempted = False
    if weight > 0 and ev is not None:
        low, high = (t[::-1] for t in ev)
        def extra(y, parts):
            post = _prob(y, *parts[:5], width)
            return weight*float(low@(1.-post) + high@post)
        med = np.median(x)
        warm = [np.log(base['bulk_mean']/med), base['q'], base['alpha'],
                np.log(base['tail_onset']/med), base['tail_weight']]
        attempt = _fit(full, shape, _CONFIG, extra_loss=extra, warm_start=warm)
        attempted = True
        candidate = _metrics(probabilities(attempt, x, width), z)
        if (attempt['converged'] and
                attempt['score'] + weight*candidate['entropy_loss'] <=
                base['score'] + weight*initial['entropy_loss']):
            best = attempt
            idx = np.asarray(best['posterior_indices'], dtype=int)
            best.update(fit_backend='cpu', fit_precision='float64',
                        tail_ks=selected_tail_ks(full[idx],best['alpha']),
                        count_above_onset=int(sum(full >= best['tail_onset'])),
                        xmax=float(full[0]), omitted_top=0,
                        alpha_at_bound=bool(best['alpha'] <= 1.02001 or best['alpha'] >= 6.49999))
    post = probabilities(best, x, width)
    metrics = _metrics(post, z)
    best.update(metrics, gamma=float(gamma), window=width, entropy_weight=weight,
                entropy_available=ev is not None, ee_attempted=attempted,
                kept_baseline=best['method']==base['method'] and best['score']==base['score']
                              and best['alpha']==base['alpha'],
                joint_loss=best['score'] + weight*metrics['entropy_loss'],
                baseline_joint_loss=base['score'] + weight*initial['entropy_loss'],
                resolved_modes=len(x))
    return best


def fit_entropy_mp(eigenvalues, matrix_shape, u_entropy, v_entropy, *, gamma=.25,
                   window=.04):
    """Joint CPU fit. Supply aligned eigenvalues and histogram entropies.

    matrix_shape must use (length of U, length of V). gamma is relative to
    the original fit score. At gamma=0 all original fit fields are preserved.
    Neither histogram entropy nor the posterior rank establishes task utility.
    """
    if not np.isfinite(gamma) or gamma < 0 or not np.isfinite(window) or not 0 < window < 1:
        raise ValueError('Need finite gamma >= 0 and log window in (0,1)')
    shape = tuple(matrix_shape)
    full, x, z = _prepare(eigenvalues, shape, u_entropy, v_entropy)
    base = fit_sharp_mp(full, shape)
    return _joint(full, x, z, shape, base, gamma, window)


def fit_entropy_mp_matrix(W, *, gamma=.25, window=.04):
    """Compute one reduced SVD of a real matrix and fit the joint model."""
    W = np.asarray(W)
    if W.ndim != 2 or not np.isrealobj(W) or min(W.shape) < 12 or not np.isfinite(W).all():
        raise ValueError('Expected a finite real matrix with at least 12 modes')
    u, s, vh = np.linalg.svd(W.astype(float, copy=False), full_matrices=False)
    return fit_entropy_mp(s*s, W.shape, _histograms(u.T), _histograms(vh), gamma=gamma, window=window)
