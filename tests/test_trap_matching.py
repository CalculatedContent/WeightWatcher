"""Tests of cross-permutation matching, independent of the spectral fit."""
import numpy as np
import pytest

from weightwatcher import WeightWatcher
from weightwatcher import trap_robustness as tr


def _run(vectors):
    """Unit rank-one projectors in an unshuffled two-dimensional example."""
    vectors = np.asarray(vectors, dtype=float).reshape(-1, 2)
    peaks = [(i, i) for i in np.abs(vectors).argmax(axis=1)]
    return tr._Run(np.arange(4), vectors, vectors, vectors, vectors, peaks)


def _compare(a, b):
    details = []
    row = tr._compare([1, "fc", 1, 2], _run(a), _run(b), 0.9, details)
    return dict(zip(tr._SUMMARY, row)), [dict(zip(tr._MATCHES, d)) for d in details]


def test_reordered_modes_with_sign_flips_and_missing_trap():
    summary, details = _compare(np.eye(2), [[0, -1]])
    assert summary["n_matched"] == summary["n_unmatched_1"] == 1
    assert summary["n_unmatched_2"] == 0
    assert summary["reproducibility"] == pytest.approx(2 / 3)
    assert summary["mean_matched_overlap"] == 1
    assert [(d["trap_id_1"], d["trap_id_2"]) for d in details] == [(2, 1), (1, None)]


def test_equal_counts_and_equal_subspaces_do_not_imply_repeated_vectors():
    rotated = np.array([[1, 1], [-1, 1]]) / np.sqrt(2)
    summary, details = _compare(np.eye(2), rotated)
    assert summary["n_matched"] == summary["reproducibility"] == 0
    assert np.isnan(summary["mean_matched_overlap"])
    assert summary["left_subspace_overlap"] == pytest.approx(1)
    assert summary["right_subspace_overlap"] == pytest.approx(1)
    assert len(details) == 4 and not any(d["matched"] for d in details)


def test_only_second_run_has_traps():
    summary, details = _compare([], np.eye(2))
    assert summary["n_matched"] == summary["reproducibility"] == 0
    assert summary["n_unmatched_2"] == 2
    assert all(d["trap_id_1"] is None for d in details)


def test_exact_match_with_roundoff():
    run = _run(np.array([[1, 1]]) / np.sqrt(2))
    rows, cols = tr._match(*tr._overlaps(run, run), 1.0)
    assert list(zip(rows, cols)) == [(0, 0)]


@pytest.mark.parametrize("bad", range(3))
def test_every_overlap_must_meet_the_inclusive_threshold(bad):
    scores = [np.array([[0.9, 0.99]]) for _ in range(3)]
    scores[bad][0, 1] = 0.899
    rows, cols = tr._match(*scores, 0.9)
    assert list(zip(rows, cols)) == [(0, 0)]


def test_one_to_one_matching_maximizes_valid_count_before_overlap():
    # Greedy matching selects the top left and loses the second eligible pair.
    scores = np.array([[1.0, 0.91], [0.92, 0.89]])
    rows, cols = tr._match(scores, scores, scores, 0.9)
    assert list(zip(rows, cols)) == [(0, 1), (1, 0)]
    # With two candidates for just one detection, the higher overlap wins.
    scores = scores[:, :1]
    rows, cols = tr._match(scores, scores, scores, 0.9)
    assert list(zip(rows, cols)) == [(0, 0)]


@pytest.mark.parametrize("option, value", [
    ("n_permutations", 1), ("n_permutations", 2.5),
    ("overlap_threshold", -0.1), ("overlap_threshold", 1.1),
    ("overlap_threshold", np.nan), ("overlap_threshold", True),
])
def test_invalid_parameters(option, value):
    with pytest.raises(ValueError, match=option):
        WeightWatcher().analyze_trap_robustness(**{option: value})
