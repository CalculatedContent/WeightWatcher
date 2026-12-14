"""Independent numerical checks of default centered, original-basis matching."""
import numpy as np
import pytest
from weightwatcher import WeightWatcher
from weightwatcher import trap_robustness as tr
from weightwatcher.trap_basis import (center_randomized_matrix, original_basis,
                                    basis_signature, match_basis)


def signature(t, w, rtol=1e-6):
    u, s, vh = np.linalg.svd(w, full_matrices=False)
    l, _, r = np.linalg.svd(t, full_matrices=False)
    return basis_signature(t, l[:, 0], r[0], original_basis(u, s, vh, rtol))


def test_centering_preserves_entries_and_input():
    w = np.arange(30, dtype=np.float32).reshape(5, 6) + 12
    old = w.copy()
    c = center_randomized_matrix(w)
    assert c.dtype == np.float64
    assert c.mean() == pytest.approx(0, abs=1e-14)
    np.testing.assert_array_equal(w, old)
    np.testing.assert_array_equal(c, w.astype(float) - w.mean(dtype=float))
    np.testing.assert_array_equal(center_randomized_matrix(w, False), old)


def test_paired_mode_can_recur_despite_different_reconstructed_matrices():
    w = np.diag([9., 6., 3., 1.])
    a = np.diag([0., 1., 0., 0.])
    b = a.copy()
    a[0, 2] = .9
    b[2, 0] = .9
    assert abs(np.vdot(a,b))/(np.linalg.norm(a)*np.linalg.norm(b)) < .9
    x, y = signature(a, w), signature(b, w)
    assert x["original_mode"] == y["original_mode"] == 1
    assert x["projection_mass"] == pytest.approx(1/1.81)
    assert y["projection_mass"] == pytest.approx(1/1.81)
    i, j, sa, sb = match_basis([x], [y])
    assert list(zip(i,j)) == [(0,0)] and sa == sb == ["matched"]
    assert not len(match_basis([x], [y], .6)[0])


def test_paired_projection_matches_direct_svd_reference():
    rng = np.random.default_rng(882)
    w = rng.normal(size=(11, 8))
    t = rng.normal(size=w.shape)
    u, s, vh = np.linalg.svd(w, full_matrices=False)
    scores = np.diag(u.T @ t @ vh.T)**2 / np.linalg.norm(t)**2
    r = signature(t, w)
    assert r["original_mode"] == int(scores.argmax())
    assert r["projection_mass"] == pytest.approx(scores.max())
    assert r["diagonal_mass"] == pytest.approx(scores.sum())
    assert signature(-t, w)["original_mode"] == r["original_mode"]


def test_collision_and_degenerate_blocks_are_not_individual_matches():
    w = np.diag([9., 5., 2.])
    t = np.diag([0., 1., 0.])
    x = signature(t, w)
    i, j, sa, sb = match_basis([x, x], [x])
    assert not len(i) and sa == ["collision", "collision"] and sb == ["collision"]
    w = np.diag([9., 5., 5.])
    y = signature(t, w)
    assert y["basis_status"] == "degenerate"
    assert y["original_mode"] is None
    assert y["original_mode_block"] == (1, 2)
    assert not len(match_basis([y], [y])[0])
    u, s, vh = np.linalg.svd(w)
    rot = np.array([[.6,-.8],[.8,.6]])
    u[:,1:] = u[:,1:] @ rot
    vh[1:] = rot.T @ vh[1:]
    l, _, r = np.linalg.svd(t)
    z = basis_signature(t, l[:,0], r[0], original_basis(u,s,vh))
    assert z["projection_mass"] == pytest.approx(y["projection_mass"])


def test_tie_and_nullspace_cannot_create_an_identity():
    w = np.diag([9., 5., 0.])
    assert signature(np.diag([1., 1., 0.]), w)["basis_status"] == "tied"
    assert signature(np.diag([0., 0., 1.]), w)["original_mode"] is None
    assert signature(np.zeros_like(w), w)["original_mode"] is None


@pytest.mark.parametrize("kw", [
    {"center_traps": "yes"}, {"match_method": "bogus"},
    {"min_projection_mass": -1}, {"degeneracy_rtol": float("nan")},
])
def test_new_api_validation(kw):
    with pytest.raises(ValueError):
        WeightWatcher().analyze_trap_robustness(**kw)


def model_for(w):
    torch = pytest.importorskip("torch")
    with torch.no_grad():
        layer = torch.nn.Linear(w.shape[1], w.shape[0], bias=False)
        layer.weight.copy_(torch.from_numpy(np.asarray(w, dtype=np.float32)))
    return torch.nn.Sequential(layer)


def test_default_centering_removes_mean_only_spike_and_preserves_model():
    torch = pytest.importorskip("torch")
    w = np.ones((32, 48), dtype=np.float32)
    model = model_for(w)
    before = model[0].weight.detach().clone()
    watcher = WeightWatcher(model=model)
    summary, matches = watcher.analyze_trap_robustness(
        n_permutations=4, seed=123, return_matches=True, svd_method="accurate")
    assert len(summary) == 6 and matches.empty
    assert (summary.n_traps_1 == 0).all() and (summary.n_traps_2 == 0).all()
    assert summary.center_traps.all()
    assert torch.equal(before, model[0].weight)


def test_centered_planted_trap_matches_original_mode_and_optout():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(123)
    w = rng.normal(0, .01, (32, 48))
    w[7, 13] = 5
    model = model_for(w)
    before = model[0].weight.detach().clone()
    watcher = WeightWatcher(model=model)
    summary, matches = watcher.analyze_trap_robustness(
        seed=42, n_permutations=4, return_matches=True, svd_method="accurate")
    assert len(summary) == 6
    assert (summary.n_matched == 1).all()
    assert matches.matched.all()
    assert set(matches.original_mode_1) == set(matches.original_mode_2) == {0}
    assert min(matches.projection_mass_1.min(), matches.projection_mass_2.min()) > .9
    assert torch.equal(before, model[0].weight)
    old = watcher.analyze_trap_robustness(seed=42, center_traps=False, match_method="matrix")
    assert not old.center_traps.any()
    assert (old.match_method == "matrix").all()


def test_cached_centered_svd_uses_actual_shuffled_matrix_but_keeps_weights():
    torch = pytest.importorskip("torch")
    w = np.random.default_rng(10).normal(.1, .01, (32, 48))
    w[7,13] = 5
    model = model_for(w)
    watcher = WeightWatcher(model=model)
    shuffled, state = watcher.randomize_model(rng=42, return_state=True)
    before = shuffled[0].weight.detach().clone()
    _, state = watcher.analyze_traps(randomized_model=shuffled, trap_state=state,
        return_artifacts=True, svd_method="accurate")
    cache = next(iter(state["layers"].values()))
    assert cache["center_traps"] is True
    x = before.double().numpy()
    k = len(cache["S_perm"])
    reconstructed = (cache["U_perm"][:, :k] * cache["S_perm"]) @ cache["Vh_perm"][:k]
    np.testing.assert_allclose(reconstructed, x - x.mean(), atol=1e-8)
    assert torch.equal(before, shuffled[0].weight)
    _, raw_state = watcher.analyze_traps(randomized_model=shuffled, trap_state=state,
        return_artifacts=True, svd_method="accurate", center_traps=False)
    cache = next(iter(raw_state["layers"].values()))
    reconstructed = (cache["U_perm"][:, :k] * cache["S_perm"]) @ cache["Vh_perm"][:k]
    np.testing.assert_allclose(reconstructed, x, atol=1e-8)
    assert torch.equal(before, shuffled[0].weight)
