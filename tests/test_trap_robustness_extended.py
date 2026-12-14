"""Extended CPU robustness tests and seeded characterization experiments.

All detection calls use the real MP/TW detector. Forced permutations in the
collision and rank-switch fixtures are valid bijections, not mocked detections.
The statistical studies report observed rates rather than assuming a null rate.
"""
import json
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

import weightwatcher as ww
from weightwatcher import RMT_Util as rmt
from weightwatcher import trap_robustness as tr


A, B, C = (2, 3), (12, 17), (8, 11)
PLANTS = {A: 5.0, B: -3.0, C: 2.0}
SHAPE = (32, 48)
SD = 0.01


def _weights(shape=SHAPE, seed=123, plants=None):
    w = np.random.default_rng(seed).normal(0, SD, shape).astype(np.float32)
    for loc, value in (plants or {}).items():
        w[loc] = value
    return w


def _model(w):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        layer = torch.nn.Linear(w.shape[1], w.shape[0], bias=False)
        layer.weight.copy_(torch.from_numpy(np.ascontiguousarray(w)))
    return torch.nn.Sequential(layer)


def _probe(w, seed=42, n_permutations=2, threshold=0.9):
    watcher = ww.WeightWatcher(model=_model(w))
    summary, matches = watcher.analyze_trap_robustness(
        n_permutations=n_permutations, seed=seed, svd_method="accurate",
        overlap_threshold=threshold, return_matches=True,
        match_method="matrix", center_traps=False,
    )
    assert len(summary) == n_permutations * (n_permutations - 1) // 2
    assert set(zip(summary.run_1, summary.run_2)) == set(
        combinations(range(1, n_permutations + 1), 2)
    )
    assert summary.layer_id.nunique() == 1
    for row in summary.itertuples():
        part = matches.loc[(matches.run_1 == row.run_1) &
                           (matches.run_2 == row.run_2)]
        matched = part.loc[part.matched == True]
        n, m, k = row.n_traps_1, row.n_traps_2, row.n_matched
        assert 0 <= k <= min(n, m)
        assert (row.n_unmatched_1, row.n_unmatched_2) == (n - k, m - k)
        assert len(part) == n + m - k
        assert len(matched) == k
        for side, count in ((1, n), (2, m)):
            ids = part["trap_id_" + str(side)].dropna()
            assert sorted(ids.tolist()) == list(range(1, count + 1))
        assert part.loc[part.matched == False,
                        ["overlap", "left_overlap", "right_overlap"]].isna().all().all()
        for col, mean in (("overlap", row.mean_matched_overlap),
                          ("left_overlap", row.mean_left_overlap),
                          ("right_overlap", row.mean_right_overlap)):
            if k:
                assert matched[col].between(threshold - 1e-12, 1 + 1e-12).all()
                assert mean == pytest.approx(matched[col].mean())
            else:
                assert np.isnan(mean)
        if n + m:
            assert row.reproducibility == pytest.approx(2 * k / (n + m))
        else:
            assert np.isnan(row.reproducibility)
        for value in (row.left_subspace_overlap, row.right_subspace_overlap):
            if n and m:
                assert 0 <= value <= 1 + 1e-12
            else:
                assert np.isnan(value)
    return summary, matches


def _rows(frame):
    # Convert NumPy scalars, nullable integer IDs and NaNs to valid JSON.
    return json.loads(frame.to_json(orient="records"))


def _emit(study, **values):
    print("TRAP_STUDY " + json.dumps({"study": study, **values}, allow_nan=False,
                                     sort_keys=True))


def _pin_shuffle(w, seed, placements):
    """Shuffle all entries, then pin specified original locations to new ones."""
    ids = np.random.RandomState(seed).permutation(w.size)
    for source, target in placements:
        src = np.ravel_multi_index(source, w.shape)
        dst = np.ravel_multi_index(target, w.shape)
        current = np.flatnonzero(ids == src)[0]
        ids[current], ids[dst] = ids[dst], ids[current]
    assert np.array_equal(np.sort(ids), np.arange(w.size))
    assert all(ids[np.ravel_multi_index(t, w.shape)] ==
               np.ravel_multi_index(s, w.shape) for s, t in placements)
    return ids


def _force_two_shuffles(monkeypatch, w, first, second):
    """Replace only permutation generation; exercise the real fit and SVD."""
    calls = []
    perms = [_pin_shuffle(w, 14, first), _pin_shuffle(w, 15, second)]
    assert not np.array_equal(*perms)

    def permute(actual, rng=None):
        assert len(calls) < 2, "must shuffle once per run, not once per trap"
        assert actual.shape == w.shape
        ids = perms[len(calls)]
        calls.append(ids.copy())
        return actual.reshape(-1)[ids].reshape(actual.shape), ids.copy()

    monkeypatch.setattr(rmt, "permute_matrix", permute)
    return calls


@pytest.fixture
def captured_runs(monkeypatch):
    seen = []
    original = tr._detect

    def record(watcher, layer, params, rng):
        result = original(watcher, layer, params, rng)
        seen.append(result)
        return result

    monkeypatch.setattr(tr, "_detect", record)
    return seen


# 1. Strength sweep: use the SAME background and permutation seeds at each strength.
def test_trap_strength_sweep():
    results = []
    for amplitude in (0, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5):
        w = _weights(plants={A: amplitude, B: -0.6 * amplitude, C: 0.4 * amplitude})
        summary, matches = _probe(w)
        row = _rows(summary)[0]
        true_matches = sum(x.peak_1 == x.peak_2 and x.peak_1 in PLANTS
                           for x in matches.loc[matches.matched == True].itertuples())
        results.append({"amplitude": amplitude, "snr_per_entry": amplitude / SD,
                        "planted_matches": true_matches, **row})
    assert results[0]["n_matched"] == 0
    assert results[-1]["planted_matches"] == 3
    assert results[-1]["n_matched"] == 3
    assert results[-1]["mean_matched_overlap"] > 0.99
    # Do not impose strict monotonicity on finite-size MP/TW detections.
    _emit("strength_sweep", rows=results)


# 2. A row/column collision merges two strong entries into one shuffled mode.
@pytest.mark.parametrize("collision", ["row", "column"])
def test_permutation_collision(monkeypatch, collision):
    w = _weights(plants={A: 5.0, B: 2.0})
    target = (0, 2) if collision == "row" else (2, 0)
    calls = _force_two_shuffles(monkeypatch, w,
                                [(A, (0, 0)), (B, (1, 1))],
                                [(A, (0, 0)), (B, target)])
    summary, matches = _probe(w)
    row = summary.iloc[0]
    assert len(calls) == 2
    assert (row.n_traps_1, row.n_traps_2, row.n_matched) == (2, 1, 1)
    match = matches.loc[matches.matched == True].iloc[0]
    assert match.peak_1 == match.peak_2 == A
    assert row.reproducibility == pytest.approx(2 / 3)
    assert matches.loc[matches.matched == False, "peak_1"].tolist() == [B]
    _emit("collision", collision=collision, rows=_rows(summary), matches=_rows(matches))


# 3. Near-degenerate singular values: the two-dimensional left/right spaces
# recur even when individual modes rotate. The exact original-weight-space
# matrix subspace need not recur, so measure it independently rather than
# confuse it with the two leading-vector subspaces reported by the API.
def test_nearly_degenerate_traps(monkeypatch, captured_runs):
    w = _weights(plants={A: 5.0, B: 4.9995})
    placement = [(A, (0, 0)), (B, (1, 1))]
    calls = _force_two_shuffles(monkeypatch, w, placement, placement)
    summary, _ = _probe(w)
    row = summary.iloc[0]
    assert len(calls) == len(captured_runs) == 2
    assert (row.n_traps_1, row.n_traps_2, row.n_matched) == (2, 2, 0)
    assert min(row.left_subspace_overlap, row.right_subspace_overlap) > 0.99
    mats = [run.entries(0, w.size) for run in captured_runs]
    from scipy.linalg import subspace_angles
    matrix_space = float(np.mean(np.cos(subspace_angles(mats[0].T, mats[1].T)) ** 2))
    _emit("near_degeneracy", rows=_rows(summary), matrix_subspace_overlap=matrix_space)


def _wilson(k, n):
    """95% Wilson interval for independent matrix-level Bernoulli trials."""
    p, z = k / n, 1.959963984540054
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    radius = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, float(center - radius)), min(1.0, float(center + radius))]


# 4. Empirical null calibration. The 100 matrices are independent; the two
# permutations within each matrix are paired, not 200 independent trials.
def test_gaussian_false_positive_rate_100_matrices():
    counts = []
    for seed in range(1000, 1100):
        row = _probe(_weights(seed=seed), seed=seed + 10000)[0].iloc[0]
        counts.append((int(row.n_traps_1), int(row.n_traps_2), int(row.n_matched)))
    any_detection = sum(n + m > 0 for n, m, _ in counts)
    recurrent = sum(k > 0 for _, _, k in counts)
    positive_shuffles = sum(int(n > 0) + int(m > 0) for n, m, _ in counts)
    assert len(counts) == 100
    assert 0 <= recurrent <= any_detection <= 100
    _emit("gaussian_null", matrices=100, shuffles=200,
          matrices_with_detection=any_detection, matrices_with_recurrent_trap=recurrent,
          any_detection_rate=any_detection / 100, recurrent_rate=recurrent / 100,
          any_detection_wilson95=_wilson(any_detection, 100),
          recurrent_wilson95=_wilson(recurrent, 100),
          positive_shuffles=positive_shuffles, per_matrix_counts=counts)


# 5. Five shuffles are reused for all ten comparisons.
def test_five_permutations_all_pairs(monkeypatch):
    seen = []
    original = rmt.permute_matrix

    def record(*args, **kwargs):
        shuffled, ids = original(*args, **kwargs)
        seen.append(ids.copy())
        return shuffled, ids

    monkeypatch.setattr(rmt, "permute_matrix", record)
    summary, matches = _probe(_weights(plants=PLANTS), n_permutations=5)
    assert len(seen) == 5 and len(summary) == 10
    assert len({ids.tobytes() for ids in seen}) == 5
    # Trap counts for a fixed run must agree across all pairs containing that run.
    for i in range(1, 6):
        counts = summary.loc[summary.run_1 == i, "n_traps_1"].tolist()
        counts += summary.loc[summary.run_2 == i, "n_traps_2"].tolist()
        assert len(counts) == 4 and len(set(counts)) == 1
    assert summary.n_matched.max() == 3
    _emit("five_permutations", rows=_rows(summary), matches=_rows(matches),
          mean_pair_reproducibility=float(summary.reproducibility.mean()))


# 6. Equal-strength entries plus a modest satellite change the ordering.
def test_trap_rank_switching(monkeypatch):
    w = _weights(plants={A: 5.0, B: 5.0, C: 1.5})
    calls = _force_two_shuffles(
        monkeypatch, w, [(A, (0, 0)), (B, (1, 1)), (C, (0, 5))],
        [(A, (0, 0)), (B, (1, 1)), (C, (1, 5))],
    )
    summary, matches = _probe(w)
    assert len(calls) == 2
    row = summary.iloc[0]
    assert (row.n_traps_1, row.n_traps_2, row.n_matched) == (2, 2, 2)
    assert set(zip(matches.trap_id_1, matches.trap_id_2)) == {(1, 2), (2, 1)}
    assert set(zip(matches.peak_1, matches.peak_2)) == {(A, A), (B, B)}
    _emit("rank_switching", rows=_rows(summary), matches=_rows(matches))


# 7. Include both orientations and Q=1, 1.5 and 4. The same input sites
# must be recovered in the actual coordinates used by the layer iterator.
@pytest.mark.parametrize("shape", [(32, 32), (32, 48), (48, 32), (24, 96), (96, 24)])
def test_matrix_geometry(shape, captured_runs):
    summary, matches = _probe(_weights(shape=shape, plants=PLANTS))
    row = summary.iloc[0]
    assert (row.n_traps_1, row.n_traps_2, row.n_matched) == (3, 3, 3)
    actual = (captured_runs[0].left.shape[1], captured_runs[0].right.shape[1])
    assert actual in (shape, shape[::-1])
    sites = set(PLANTS) if actual == shape else {(j, i) for i, j in PLANTS}
    assert set(zip(matches.peak_1, matches.peak_2)) == {(p, p) for p in sites}
    _emit("geometry", shape=list(shape), Q=max(shape) / min(shape), rows=_rows(summary))


# 8. Two spatially structured low-rank blocks, not isolated individual weights.
@pytest.mark.parametrize("size", [2, 3, 4])
def test_distributed_traps(size, captured_runs):
    w = _weights()
    support = np.zeros(w.shape, dtype=bool)
    blocks = [
        (3, 4, 2 * np.outer(np.linspace(1, .7, size), np.linspace(1, .6, size))),
        (16, 22, -1.2 * np.outer(np.linspace(1, .8, size), np.linspace(1, .6, size))),
    ]
    for i, j, block in blocks:
        w[i:i + size, j:j + size] += block
        support[i:i + size, j:j + size] = True
    summary, matches = _probe(w)
    assert len(captured_runs) == 2
    energies = []
    for run in captured_runs:
        assert len(run.left) > 0
        modes = run.entries(0, w.size)
        np.testing.assert_allclose(np.sum(modes ** 2, axis=1), 1, atol=1e-10)
        if (run.left.shape[1], run.right.shape[1]) == w.shape:
            mask = support.ravel()
        else:
            mask = support.T.ravel()
        # Capture the entire mapped mode, not just its peak.
        mass = np.sum(modes[:, mask] ** 2, axis=1)
        assert np.all((mass >= 0) & (mass <= 1 + 1e-10))
        assert np.mean(mass) > np.mean(mask)
        energies.append(mass.tolist())
    _emit("distributed_traps", block_size=size, planted_entries=int(support.sum()),
          planted_support_energy=energies, rows=_rows(summary), matches=_rows(matches))


# 9. IID Student-t entries have no planted dependence, but extreme entries
# can be repeatable spectral traps. Report this instead of declaring that
# a high robustness score necessarily implies harmful overfitting.
@pytest.mark.parametrize("df", [3, 5])
def test_heavy_tailed_iid_null(df):
    counts = []
    for seed in range(2000, 2020):
        rng = np.random.default_rng(seed)
        w = (rng.standard_t(df, size=SHAPE) * SD * np.sqrt((df - 2) / df)).astype(np.float32)
        summary, _ = _probe(w, seed=seed + 10000)
        row = summary.iloc[0]
        counts.append((int(row.n_traps_1), int(row.n_traps_2), int(row.n_matched)))
    any_detection = sum(n + m > 0 for n, m, _ in counts)
    recurrent = sum(k > 0 for _, _, k in counts)
    assert len(counts) == 20
    assert 0 <= recurrent <= any_detection <= 20
    _emit("heavy_tailed_iid_null", df=df, matrices=20,
          any_detection_rate=any_detection / 20, recurrent_rate=recurrent / 20,
          recurrent_wilson95=_wilson(recurrent, 20), per_matrix_counts=counts)


# 10. Global scaling should preserve all match identities and cosine metrics.
@pytest.mark.parametrize("scale", [2.0 ** -8, 2.0 ** 8])
def test_scale_invariance(scale):
    w = _weights(plants=PLANTS)
    baseline = _probe(w)
    scaled = _probe(w * np.float32(scale))
    for a, b in zip(baseline, scaled):
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-6, atol=1e-7)


# 11. Independent-matrix negative control.
def test_independent_matrix_overlap_null(captured_runs):
    """Cross-matrix overlap distribution versus matched-shuffle positive control."""
    rng = np.random.default_rng(303)
    between, within, raw_between, counts = [], [], [], []
    for trial in range(20):
        first_run = len(captured_runs)
        for side in range(2):
            w = _weights(seed=3000 + 2 * trial + side)
            positions = rng.choice(w.size, 3, replace=False)
            w.ravel()[positions] = [5.0, -3.0, 2.0]
            _probe(w, seed=4000 + 2 * trial + side)
        a, aa, b, bb = captured_runs[first_run:first_run + 4]
        # All candidate-pair Frobenius overlaps, not only selected matches.
        cross = tr._overlaps(a, b)
        if cross[0].size:
            between.append(float(cross[0].max()))
            raw_between.extend(cross[0].ravel().tolist())
            ids, _ = tr._match(*cross, 0.9)
            counts.append(int(len(ids)))
        for x, y in ((a, aa), (b, bb)):
            same = tr._overlaps(x, y)[0]
            if same.size:
                within.append(float(same.max()))
    assert len(captured_runs) == 80
    assert between and within
    assert np.median(within) > np.median(between)
    _emit("independent_matrix_null", independent_pairs=20,
          nonempty_cross_pairs=len(between), cross_matched_counts=counts,
          cross_candidate_overlaps=raw_between, cross_max_overlaps=between,
          within_matrix_max_overlaps=within,
          median_cross_max=float(np.median(between)),
          median_within_max=float(np.median(within)))
