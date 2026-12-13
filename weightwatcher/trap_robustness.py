"""Compare independently detected traps in the original weight coordinates."""

from copy import copy
from dataclasses import dataclass
from itertools import combinations
from numbers import Integral, Real

import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles
from scipy.optimize import linear_sum_assignment

from . import RMT_Util as rmt
from . import constants as c
from .trap_analysis import _original_trap_matrix


_KEYS = ["layer_id", "name", "run_1", "run_2"]
_SUMMARY = _KEYS + [
    "n_traps_1", "n_traps_2", "n_matched", "n_unmatched_1", "n_unmatched_2",
    "mean_matched_overlap", "mean_left_overlap", "mean_right_overlap",
    "left_subspace_overlap", "right_subspace_overlap", "reproducibility",
]
_MATCHES = _KEYS + [
    "trap_id_1", "trap_id_2", "matched", "overlap", "left_overlap",
    "right_overlap", "peak_1", "peak_2",
]


@dataclass
class _Run:
    # One index map per shuffle and two pairs of unit vectors per trap.
    inverse: np.ndarray
    perm_left: np.ndarray
    perm_right: np.ndarray
    left: np.ndarray
    right: np.ndarray
    peaks: list

    def entries(self, start, stop):
        """Block of vec(T)/||T|| in original order. The positive sigma cancels."""
        rows, cols = np.divmod(self.inverse[start:stop], self.perm_right.shape[1])
        return self.perm_left[:, rows] * self.perm_right[:, cols]


def _unit_rows(vectors):
    vectors = np.asarray(vectors, dtype=float)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _detect(watcher, layer, params, rng):
    """Fit the usual MP/TW detector with the same decomposition used for all modes."""
    shuffled, ids = rmt.permute_matrix(layer.Wmats[0], rng=rng)
    method = params[c.SVD_METHOD]
    u, s, vh = rmt.svd_reduced(shuffled.astype(float, copy=False), method=method)
    modes = []
    if s.size and s[0] > 0:
        spectrum = s ** 2
        layer.evals = spectrum[:layer.num_components][::-1]
        watcher.apply_mp_fit(layer, random=False, params=params)
        if not all(np.isfinite(x) and x > 0 for x in (layer.sigma_mp, layer.W_scale)):
            raise ValueError(f"MP fit failed for layer {layer.layer_id}")
        modes = watcher.identify_trap_mode_indices(
            layer, params=params, svals=s, evals_desc=spectrum,
        )

    pu, pv = _unit_rows(u[:, modes].T), _unit_rows(vh[modes])
    del u, vh, shuffled
    left, right = np.empty_like(pu), np.empty_like(pv)
    peaks = []
    for i, mode in enumerate(modes):
        trap = _original_trap_matrix(s[mode], pu[i], pv[i], ids)
        peaks.append(np.unravel_index(np.abs(trap).argmax(), trap.shape))
        # Entry permutations do not preserve rank. Recompute both leading vectors.
        ut, _, vht = rmt.svd_reduced(trap, method=method)
        left[i], right[i] = ut[:, 0], vht[0]
        del ut, vht, trap

    inverse = np.empty_like(ids) if modes else np.empty(0, dtype=int)
    if modes:
        inverse[ids] = np.arange(ids.size)
    return _Run(inverse, pu, pv, _unit_rows(left), _unit_rows(right), peaks)


def _overlaps(a, b):
    """Absolute Frobenius and leading-vector cosines for every cross-run pair."""
    matrix = np.zeros((len(a.left), len(b.left)))
    if matrix.size:
        # Bound temporary storage even for layers with many traps.
        block = max(1, 2**20 // sum(matrix.shape))
        for start in range(0, a.inverse.size, block):
            matrix += a.entries(start, start + block) @ b.entries(start, start + block).T
    def cosine(x):
        # Keep a threshold of 1 inclusive under floating-point roundoff.
        x = np.abs(x)
        x[x >= 1.0 - 1e-12] = 1.0
        return x

    return cosine(matrix), cosine(a.left @ b.left.T), cosine(a.right @ b.right.T)


def _match(matrix, left, right, threshold):
    """Maximize eligible pair count first, then their total matrix overlap."""
    valid = (matrix >= threshold) & (left >= threshold) & (right >= threshold)
    # A bonus larger than all possible cosines combined prioritizes cardinality.
    reward = np.where(valid, min(matrix.shape) + 1 + matrix, 0.0)
    rows, cols = linear_sum_assignment(-reward)
    keep = valid[rows, cols]
    return rows[keep], cols[keep]


def _subspace_overlap(x, y):
    """Mean squared principal cosine. This diagnostic never creates a match."""
    if not len(x) or not len(y):
        return np.nan
    return np.mean(np.cos(subspace_angles(x.T, y.T)) ** 2)


def _compare(key, a, b, threshold, details):
    matrix, left, right = _overlaps(a, b)
    rows, cols = _match(matrix, left, right, threshold)
    n, m = matrix.shape
    count = len(rows)
    if details is not None:
        for i, j in zip(rows, cols):
            details.append(key + [i + 1, j + 1, True, matrix[i, j], left[i, j],
                                  right[i, j], a.peaks[i], b.peaks[j]])
        for i in sorted(set(range(n)) - set(rows)):
            details.append(key + [i + 1, None, False, np.nan, np.nan, np.nan, a.peaks[i], None])
        for j in sorted(set(range(m)) - set(cols)):
            details.append(key + [None, j + 1, False, np.nan, np.nan, np.nan, None, b.peaks[j]])

    means = [x[rows, cols].mean() if count else np.nan for x in (matrix, left, right)]
    return key + [n, m, count, n - count, m - count] + means + [
        _subspace_overlap(a.left, b.left), _subspace_overlap(a.right, b.right),
        2 * count / (n + m) if n + m else np.nan,
    ]


def analyze_trap_robustness(watcher, *, model, layers, n_permutations, overlap_threshold,
                            seed, return_matches, svd_method, start_ids, min_evals,
                            max_evals, max_N):
    """Shuffle each eligible layer once per run and reuse the results for every pair."""
    if not isinstance(n_permutations, Integral) or n_permutations < 2:
        raise ValueError("n_permutations must be an integer >= 2")
    if (not isinstance(overlap_threshold, Real) or isinstance(overlap_threshold, bool)
            or not 0 <= overlap_threshold <= 1):
        raise ValueError("overlap_threshold must be between 0 and 1")
    if model is None and watcher.model is None:
        raise ValueError("analyze_trap_robustness requires a model")
    rng = np.random.RandomState(seed)
    if layers is None:
        layers = []
    elif not isinstance(layers, (str, Integral)):
        layers = list(layers)
    params = c.DEFAULT_PARAMS.copy()
    params.update({
        c.LAYERS: layers, c.START_IDS: start_ids, c.SVD_METHOD: svd_method,
        c.MIN_EVALS: min_evals, c.MAX_EVALS: max_evals, c.MAX_N: max_N,
        c.MP_FIT: True, c.DETX: False, c.PLOT: False, c.SAVEFIG: False,
    })
    # make_layer_iterator binds the supplied model. Preserve the caller's watcher.
    watcher = copy(watcher)
    if model is not None and model is not watcher.model:
        watcher.framework = watcher.infer_framework(model)
        watcher.load_framework_imports(watcher.framework)
    watcher.set_model_(model, watcher.base_model)
    iterator = watcher.make_layer_iterator(
        model=watcher.model, layers=layers, params=params, base_model=watcher.base_model,
    )
    summaries = []
    details = [] if return_matches else None
    for layer in iterator:
        if layer.skipped or not layer.has_weights or len(layer.Wmats) != 1:
            continue
        if layer.Wmats[0].ndim != 2:
            continue
        watcher.apply_normalize_Wmats(layer, params)
        runs = [_detect(watcher, layer, params, rng) for _ in range(n_permutations)]
        for i, j in combinations(range(n_permutations), 2):
            key = [int(layer.layer_id), layer.name, i + 1, j + 1]
            summaries.append(_compare(key, runs[i], runs[j], overlap_threshold, details))
        del runs

    summary = pd.DataFrame(summaries, columns=_SUMMARY)
    if not return_matches:
        return summary
    matches = pd.DataFrame(details, columns=_MATCHES)
    return summary, matches.astype({"trap_id_1": "Int64", "trap_id_2": "Int64"})
