"""End-to-end checks of original-coordinate trap matching with the real detector."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

import weightwatcher as ww
import weightwatcher.RMT_Util as rmt


PLANTED = {(2, 3): 5.0, (12, 17): -3.0, (8, 11): 2.0}
# Preserve the previous matching/centering contract as an explicit regression.
OPTIONS = dict(seed=42, svd_method="accurate", match_method="matrix", center_traps=False)


def _model(planted=True, depth=1):
    weights = np.random.default_rng(123).normal(0, 0.01, (32, 48))
    if planted:
        for site, value in PLANTED.items():
            weights[site] = value
    layers = []
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        for _ in range(depth):
            rows, cols = weights.shape
            layer = torch.nn.Linear(cols, rows, bias=False)
            layer.weight.copy_(torch.from_numpy(weights))
            layers.append(layer)
            weights = weights.T
    return torch.nn.Sequential(*layers)


@pytest.fixture
def permutations(monkeypatch):
    seen = []
    permute = rmt.permute_matrix

    def record(*args, **kwargs):
        shuffled, ids = permute(*args, **kwargs)
        seen.append(ids.copy())
        return shuffled, ids

    monkeypatch.setattr(rmt, "permute_matrix", record)
    return seen


def _reference(weights, ids):
    """Scatter the three leading rank-one terms back into the original matrix."""
    shuffled = weights.ravel()[ids].reshape(weights.shape)
    u, s, vh = np.linalg.svd(shuffled, full_matrices=False)
    modes = []
    for k in range(len(PLANTED)):
        trap = np.empty_like(weights)
        trap.flat[ids] = (s[k] * np.outer(u[:, k], vh[k])).ravel()
        left, _, right = np.linalg.svd(trap, full_matrices=False)
        modes.append((trap / np.linalg.norm(trap), left[:, 0], right[0]))
    return modes


def test_recovers_planted_entries_and_original_vectors(permutations):
    model = _model()
    weights = model[0].weight.detach().double().numpy()
    watcher = ww.WeightWatcher(model=model)
    summary, matches = watcher.analyze_trap_robustness(return_matches=True, **OPTIONS)
    assert len(permutations) == 2
    assert not np.array_equal(*permutations)
    assert len(summary) == 1
    row = summary.iloc[0]
    assert (row.layer_id, row.run_1, row.run_2) == (1, 1, 2)
    assert (row.n_traps_1, row.n_traps_2, row.n_matched) == (3, 3, 3)
    assert (row.n_unmatched_1, row.n_unmatched_2, row.reproducibility) == (0, 0, 1)
    assert len(matches) == 3 and matches.matched.all()
    assert set(zip(matches.peak_1, matches.peak_2)) == {(p, p) for p in PLANTED}
    assert set(matches.trap_id_1) == set(matches.trap_id_2) == {1, 2, 3}

    first, second = [_reference(weights, ids) for ids in permutations]
    for match in matches.itertuples():
        a, b = first[int(match.trap_id_1) - 1], second[int(match.trap_id_2) - 1]
        expected = [abs(np.vdot(x, y)) for x, y in zip(a, b)]
        assert min(expected) > 0.99
        actual = [match.overlap, match.left_overlap, match.right_overlap]
        np.testing.assert_allclose(actual, expected, atol=2e-6)
    assert row.mean_matched_overlap == pytest.approx(matches.overlap.mean())
    assert row.mean_left_overlap == pytest.approx(matches.left_overlap.mean())
    assert row.mean_right_overlap == pytest.approx(matches.right_overlap.mean())
    assert min(row.left_subspace_overlap, row.right_subspace_overlap) > 0.99


def test_equal_counts_can_hide_a_weak_match():
    watcher = ww.WeightWatcher(model=_model())
    row = watcher.analyze_trap_robustness(overlap_threshold=0.999, **OPTIONS).iloc[0]
    assert (row.n_traps_1, row.n_traps_2, row.n_matched) == (3, 3, 2)
    assert (row.n_unmatched_1, row.n_unmatched_2) == (1, 1)
    assert row.reproducibility == pytest.approx(2 / 3)


def test_same_noise_without_plants_has_no_detections():
    watcher = ww.WeightWatcher(model=_model(planted=False))
    summary, matches = watcher.analyze_trap_robustness(return_matches=True, **OPTIONS)
    assert len(summary) == 1 and matches.empty
    row = summary.iloc[0]
    assert (row.n_traps_1, row.n_traps_2, row.n_matched) == (0, 0, 0)
    assert pd.isna(row.mean_matched_overlap) and pd.isna(row.reproducibility)


def test_seed_replays_without_changing_model():
    model = _model()
    before = model[0].weight.detach().clone()
    watcher = ww.WeightWatcher(model=model)
    first = watcher.analyze_trap_robustness(return_matches=True, **OPTIONS)
    second = watcher.analyze_trap_robustness(return_matches=True, **OPTIONS)
    for a, b in zip(first, second):
        pd.testing.assert_frame_equal(a, b)
    assert watcher.model is model
    assert torch.equal(model[0].weight, before)


def test_override_model_and_filter_do_not_rebind_watcher():
    original = _model(planted=False)
    watcher = ww.WeightWatcher(model=original)
    summary = watcher.analyze_trap_robustness(model=_model(depth=2), layers=(1,), seed=42)
    assert summary.layer_id.tolist() == [1]
    assert summary.n_matched.tolist() == [3]
    assert watcher.model is original


def test_identical_base_model_has_no_delta_traps():
    watcher = ww.WeightWatcher(model=_model(), base_model=_model())
    summary = watcher.analyze_trap_robustness(layers=[1], **OPTIONS)
    assert summary.n_traps_1.tolist() == summary.n_traps_2.tolist() == [0]


def test_one_shuffle_per_selected_layer_per_run(permutations):
    watcher = ww.WeightWatcher(model=_model(depth=3))
    summary = watcher.analyze_trap_robustness(layers=[1, 3], n_permutations=3, **OPTIONS)
    assert len(permutations) == 6
    pairs = [(1, 2), (1, 3), (2, 3)]
    assert sorted(zip(summary.layer_id, summary.run_1, summary.run_2)) == [
        (layer, i, j) for layer in (1, 3) for i, j in pairs
    ]
    assert (summary.n_matched == 3).all()
