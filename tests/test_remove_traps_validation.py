"""Regression tests for selecting cached modes across multiple layers."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from weightwatcher import WeightWatcher

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def analyzed():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(403)
        model = torch.nn.Sequential(*(torch.nn.Linear(16, 16, bias=False) for _ in range(2)))
        for layer in model:
            layer.weight[0, 0] = 10.  # A trap survives shuffling in both layers.
    watcher = WeightWatcher(model=model)
    shuffled, state = watcher.randomize_model(rng=123, return_state=True)
    rows, state = watcher.analyze_traps(randomized_model=shuffled, trap_state=state,
                                        return_artifacts=True, return_bulk_ids=True, plot=False)
    assert set(rows.loc[rows.mode_type == "trap", "layer_id"]) == {1, 2}
    return shuffled, state, rows


@pytest.fixture
def removal(analyzed):
    model, state = deepcopy(analyzed[:2])
    return WeightWatcher(model=model), dict(randomized_model=model, trap_state=state, plot=False)


def test_public_trap_ids_map_to_zero_based_svd_indices(analyzed):
    _, state, rows = analyzed
    for lid, layer in state["layers"].items():
        traps = rows[(rows.layer_id == lid) & (rows.mode_type == "trap")]
        indices = traps.svd_mode_index.astype(int).tolist()
        assert indices == layer["trap_svd_indices"] == layer["trap_mode_indices_0based"]
        assert layer["trap_id_to_svd_index"] == dict(enumerate(indices, start=1))
        assert layer["trap_mode_indices"] == [i + 1 for i in indices]
        assert set(indices).isdisjoint(layer["bulk_svd_indices"])


def test_bulk_ids_without_artifacts_match_cached_analysis(analyzed, removal):
    watcher, options = removal
    options["trap_state"] = {"permuted_ids": options["trap_state"]["permuted_ids"], "layers": {}}
    rows = watcher.analyze_traps(return_bulk_ids=True, return_artifacts=False, **options)
    assert isinstance(rows, pd.DataFrame)
    assert not options["trap_state"]["layers"]
    columns = ["layer_id", "bulk_id", "svd_mode_index", "eigenvalue"]
    expected = analyzed[2]
    pd.testing.assert_frame_equal(rows.loc[rows.mode_type == "bulk", columns],
                                  expected.loc[expected.mode_type == "bulk", columns])


@pytest.mark.parametrize("error", ["unknown bulk_id", "SVD/MP state", "trap mode", "outside cached SVD"])
def test_bad_second_layer_leaves_both_layers_unchanged(analyzed, removal, error):
    watcher, options = removal
    second = options["trap_state"]["layers"][2]
    ids = {1: [1], "2": [1]}
    if error == "unknown bulk_id":
        ids["2"] = [999]
    elif error == "SVD/MP state":
        second.pop("Vh_perm")
    elif error == "outside cached SVD":
        second["bulk_id_to_svd_index"][1] = -1
    else:
        second["trap_svd_indices"] = [second["bulk_id_to_svd_index"][1]]
    with pytest.raises(ValueError, match=error):
        watcher.remove_modes(ids, mode_type="bulk", **options)
    for layer, original in zip(options["randomized_model"], analyzed[0]):
        assert torch.equal(layer.weight, original.weight)


@pytest.mark.parametrize("bad_layer, bad_id", [(999, 1), (2, 999)])
def test_bad_trap_selection_preserves_all_layers(analyzed, removal, bad_layer, bad_id):
    watcher, options = removal
    with pytest.raises(ValueError, match="unknown layer_id|out of range"):
        watcher.remove_modes({1: [1], bad_layer: [bad_id]}, mode_type="trap", **options)
    for layer, original in zip(options["randomized_model"], analyzed[0]):
        assert torch.equal(layer.weight, original.weight)


@pytest.mark.parametrize("column, value", [
    ("trap_mode_index", 999), ("sigma_perm", -1.), ("permute_fingerprint", "stale")
])
def test_stale_second_layer_identity_preserves_both_layers(analyzed, removal, column, value):
    watcher, options = removal
    rows = analyzed[2]
    selected = rows[rows.mode_type == "trap"].copy()
    selected.loc[selected.layer_id == 2, column] = value
    with pytest.raises(ValueError, match=column):
        watcher.remove_traps(traps=selected, **options)
    for layer, original in zip(options["randomized_model"], analyzed[0]):
        assert torch.equal(layer.weight, original.weight)


def test_missing_second_layer_artifact_preserves_both_layers(analyzed, removal):
    watcher, options = removal
    artifact = options["trap_state"]["layers"][2]["artifacts"][0]
    artifact.pop("T_perm", None)
    artifact.pop("u_trap_perm")
    with pytest.raises(ValueError, match="Missing trap artifact tensor"):
        watcher.remove_modes({1: [1], 2: [1]}, mode_type="trap", **options)
    for layer, original in zip(options["randomized_model"], analyzed[0]):
        assert torch.equal(layer.weight, original.weight)


def test_bulk_selection_removes_only_requested_modes_once(analyzed, removal):
    watcher, options = removal
    out = watcher.remove_modes({"2": [1, 2, 1]}, mode_type="bulk", **options)
    original, state, _ = analyzed
    assert torch.equal(out[0].weight, original[0].weight)
    indices = [state["layers"][2]["bulk_id_to_svd_index"][i] for i in (1, 2)]
    matrix = original[1].weight.detach().numpy().astype(float)
    u, s, vh = np.linalg.svd(matrix - matrix.mean(), full_matrices=False)
    s[indices] = 0
    np.testing.assert_allclose(out[1].weight.detach().numpy(), (u * s) @ vh + matrix.mean(), atol=1e-6)


@pytest.mark.parametrize("by_id", [False, True], ids=["dataframe", "mode-ids"])
def test_trap_selection_changes_only_its_own_layer(analyzed, removal, by_id):
    watcher, options = removal
    original, _, rows = analyzed
    selected = rows[(rows.layer_id == 2) & (rows.mode_type == "trap")]
    if by_id:
        out = watcher.remove_modes({2: selected.trap_index.astype(int).tolist()},
                                   mode_type="trap", **options)
    else:
        out = watcher.remove_traps(traps=selected, **options)
    assert torch.equal(out[0].weight, original[0].weight)
    assert not torch.equal(out[1].weight, original[1].weight)


def test_cannot_mix_trap_rows_and_bulk_selection(analyzed, removal):
    watcher, options = removal
    rows = analyzed[2]
    with pytest.raises(ValueError, match="either trap_indices/traps or bulk_ids_by_layer"):
        watcher.remove_traps(traps=rows[rows.mode_type == "trap"], bulk_ids_by_layer={1: [1]},
                             **options)


def test_empty_traps_or_missing_bulk_state_are_rejected(removal):
    watcher, options = removal
    with pytest.raises(ValueError, match="non-empty"):
        watcher.remove_modes({}, mode_type="trap", **options)
    options.pop("trap_state")
    with pytest.raises(ValueError, match="requires trap_state"):
        watcher.remove_modes({1: [1]}, mode_type="bulk", **options)
