"""Public paired-vector API checks across layers, calls and plots."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from tests.test_vector_thresholds import projection, watcher_for
from weightwatcher import WeightWatcher


def test_state_dict_transpose_swaps_sides_and_preserves_layer_identity():
    w = projection()
    watcher = WeightWatcher(model=watcher_for(w, w.T).model.state_dict())
    opts = dict(plot=False, svd_method="accurate", vector_entropy_thresholds={"u": 3.3, "v": 3.3})
    modes = watcher.analyze_vectors(**opts)
    assert modes.index.equals(pd.RangeIndex(2 * len(w)))
    assert not modes.duplicated(["layer_id", "matrix_id", "mode"]).any()
    left, right = [group for _, group in modes.groupby("layer_id")]
    assert left.u_length.eq(w.shape[0]).all() and right.u_length.eq(w.shape[1]).all()
    for side, opposite in [("u", "v"), ("v", "u")]:
        np.testing.assert_allclose(left[f"{side}_vec_entropy"], right[f"{opposite}_vec_entropy"])
        np.testing.assert_array_equal(left[f"{side}_high_entropy"], right[f"{opposite}_high_entropy"])
    selected = watcher.analyze_vectors(layers=[-int(left.layer_id.iloc[0])], **opts)
    pd.testing.assert_frame_equal(selected, right.reset_index(drop=True))


def test_thresholds_are_per_call_and_vectors_are_opt_in(monkeypatch):
    watcher = watcher_for(projection())
    opts = dict(plot=False, svd_method="accurate")
    u = watcher.analyze(vectors=True, vector_entropy_thresholds={"u": 0.}, **opts)
    v = watcher.analyze(vectors=True, vector_entropy_thresholds={"v": 10.}, **opts)
    assert u.all_u_high_entropy_pct.iloc[0] == 100
    assert v.all_v_high_entropy_pct.iloc[0] == 0
    assert "u_entropy_threshold" not in v and "all_u_high_entropy_count" not in v
    assert "v_entropy_threshold" not in u and "all_v_high_entropy_count" not in u
    monkeypatch.setattr(watcher, "apply_analyze_eigenvectors",
                        lambda *args, **kwargs: pytest.fail("unexpected vector analysis"))
    default = watcher.analyze(**opts)
    assert "num_vector_modes" not in default
    assert not any("high_entropy" in col for col in default)
    pd.testing.assert_frame_equal(default, u[default.columns])
    pd.testing.assert_frame_equal(default, v[default.columns])


@pytest.mark.parametrize("fit_tail", [True, False])
def test_vector_plots_save_only_available_regions_and_close_figures(tmp_path, monkeypatch, fit_tail):
    watcher = watcher_for(projection())
    monkeypatch.setattr(plt, "show", lambda: None)
    before = plt.get_fignums()
    rows = watcher.analyze_vectors(plot=True, savefig=str(tmp_path), fit_tail=fit_tail,
                                   svd_method="accurate")
    assert plt.get_fignums() == before
    assert set(rows.region) == ({"bulk", "tail"} if fit_tail else {"unclassified"})
    expected = {"vector_metrics", "vector_histograms"} if fit_tail else {"vector_metrics"}
    assert {file.name for file in tmp_path.iterdir()} == {
        f"ww.layer{rows.layer_id.iloc[0]}.{name}.png" for name in expected
    }
    for file in tmp_path.iterdir():
        assert plt.imread(file).size > 0
