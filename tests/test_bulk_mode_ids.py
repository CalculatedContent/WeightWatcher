import numpy as np
import pytest

torch = pytest.importorskip('torch')
import weightwatcher as ww

class OneLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(32, 32, bias=False)
        with torch.no_grad():
            W = 0.02 * torch.randn(32, 32)
            u = torch.zeros(32); u[:3] = 1.0
            v = torch.zeros(32); v[:2] = 1.0
            W += 5.0 * torch.outer(u, v)
            self.fc.weight.copy_(W)

def test_bulk_ids_returned_and_start_at_one():
    model = OneLayer()
    watcher = ww.WeightWatcher(model=model)
    randomized_model, state = watcher.randomize_model(model=model, rng=123, return_state=True)
    df, state = watcher.analyze_traps(randomized_model=randomized_model, trap_state=state, return_artifacts=True, return_bulk_ids=True, plot=False)
    assert 'mode_type' in df.columns
    assert ((df[df['mode_type']=='trap']['trap_id'].dropna() >= 1).all())
    bulk = df[df['mode_type']=='bulk']
    assert len(bulk) > 0
    assert (bulk['bulk_id'] >= 1).all()
    for lid, layer_state in state['layers'].items():
        assert set(layer_state.get('trap_svd_indices', [])).isdisjoint(set(layer_state.get('bulk_svd_indices', [])))

def test_bulk_sampling_deterministic_and_remove_bulk_changes_layer_only():
    model = OneLayer()
    watcher = ww.WeightWatcher(model=model)
    randomized_model, state = watcher.randomize_model(model=model, rng=123, return_state=True)
    df1, state1 = watcher.analyze_traps(randomized_model=randomized_model, trap_state=state, return_artifacts=True, return_bulk_ids=True, max_bulk_modes_per_layer=5, bulk_sampling_seed=123, plot=False)
    df2, _ = watcher.analyze_traps(randomized_model=randomized_model, trap_state=state, return_artifacts=True, return_bulk_ids=True, max_bulk_modes_per_layer=5, bulk_sampling_seed=123, plot=False)
    b1 = df1[df1['mode_type']=='bulk'][['layer_id','bulk_id']].sort_values(['layer_id','bulk_id']).reset_index(drop=True)
    b2 = df2[df2['mode_type']=='bulk'][['layer_id','bulk_id']].sort_values(['layer_id','bulk_id']).reset_index(drop=True)
    assert b1.equals(b2)
    lid = int(b1.iloc[0]['layer_id'])
    bid = int(b1.iloc[0]['bulk_id'])
    old = randomized_model.fc.weight.detach().clone()
    out = watcher.remove_modes(mode_ids_by_layer={lid:[bid]}, mode_type='bulk', randomized_model=randomized_model, trap_state=state1, plot=False)
    assert not torch.allclose(old, out.fc.weight.detach())


def test_invalid_bulk_id_errors():
    model = OneLayer()
    watcher = ww.WeightWatcher(model=model)
    randomized_model, state = watcher.randomize_model(model=model, rng=123, return_state=True)
    _, state = watcher.analyze_traps(randomized_model=randomized_model, trap_state=state, return_artifacts=True, return_bulk_ids=True, plot=False)
    lid = next(iter(state["layers"]))
    before = randomized_model.fc.weight.detach().clone()
    for ids in ({999: [1]}, {str(lid): [1], "999": [1]}):
        with pytest.raises(ValueError, match="unknown layer_id for bulk ids: 999"):
            watcher.remove_modes(mode_ids_by_layer=ids, mode_type='bulk',
                                 randomized_model=randomized_model, trap_state=state, plot=False)
        assert torch.equal(randomized_model.fc.weight, before)


def test_bulk_only_has_mp_edges_and_nonempty():
    model = OneLayer()
    watcher = ww.WeightWatcher(model=model)
    randomized_model, state = watcher.randomize_model(model=model, rng=123, return_state=True)
    bulk_df, out_state = watcher.analyze_traps(
        randomized_model=randomized_model,
        trap_state=state,
        return_artifacts=True,
        return_bulk_ids=True,
        bulk_only=True,
        max_bulk_modes_per_layer=5,
        bulk_sampling_seed=123,
        plot=False,
    )
    assert len(bulk_df) > 0
    assert set(bulk_df["mode_type"]) == {"bulk"}
    for _lid, layer_state in out_state["layers"].items():
        assert np.isfinite(layer_state["mp_bulk_min"])
        assert np.isfinite(layer_state["mp_bulk_max"])
        assert len(layer_state["bulk_svd_indices"]) > 0
