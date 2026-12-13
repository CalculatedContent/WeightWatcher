"""CPU regressions for paired singular-vector metrics."""
import numpy as np
import pytest

from weightwatcher import WeightWatcher
from weightwatcher.RMT_Util import (
    svd_reduced, discrete_entropy, localization_ratio, participation_ratio,
)
from weightwatcher.constants import DEFAULT_PARAMS, PLOT, SAVEFIG, SVD_METHOD


class Layer:
    def __init__(self, matrices, xmin=5.0, status=None):
        self.Wmats = matrices
        self.layer_id = 1
        self.plot_id = 1
        self.name = "test"
        self.longname = "test.weight"
        self.xmin = xmin
        self.status = status
        self.num_components = max(min(w.shape) for w in matrices)

    def add_column(self, name, value):
        setattr(self, name, value)


def params(method="accurate", **options):
    p = DEFAULT_PARAMS.copy()
    p.update({PLOT: False, SAVEFIG: False, SVD_METHOD: method, **options})
    return p


@pytest.mark.parametrize("shape", [(3, 7), (7, 3), (4, 4)])
@pytest.mark.parametrize("method", ["accurate", "fast"])
def test_reduced_svd(shape, method):
    w = np.random.default_rng(21).normal(size=shape)
    u, s, vh = svd_reduced(w, method=method)
    k = min(shape)
    assert u.shape == (shape[0], k)
    assert vh.shape == (k, shape[1])
    np.testing.assert_allclose((u * s) @ vh, w, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("transpose", [False, True])
def test_paired_metrics_and_tail_summary(transpose):
    rng = np.random.default_rng(4)
    u = np.linalg.qr(rng.normal(size=(7, 3)))[0]
    v = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    s = np.array([4., 3., 1.])
    w = (u * s) @ v.T
    if transpose:
        w, u, v = w.T, v, u
    layer = Layer([w])
    rows = WeightWatcher().apply_analyze_eigenvectors(layer, params())
    assert len(rows) == 3
    assert rows.region.tolist() == ["bulk", "tail", "tail"]
    np.testing.assert_allclose(rows.eigenvalue, [1., 9., 16.])
    for side, vectors in (("u", u), ("v", v)):
        assert (rows[f"{side}_length"] == vectors.shape[0]).all()
        for name, metric in (("vec_entropy", discrete_entropy),
                             ("loc_ratio", localization_ratio),
                             ("part_ratio", participation_ratio)):
            expected = [metric(vectors[:, i]) for i in [2, 1, 0]]
            np.testing.assert_allclose(rows[f"{side}_{name}"], expected, atol=1e-8)
            assert getattr(layer, f"tail_mean_{side}_{name}") == pytest.approx(np.mean(expected[1:]))
            assert getattr(layer, f"bulk_var_{side}_{name}") == pytest.approx(0.)
        bm = getattr(layer, f"bulk_mean_{side}_vec_entropy")
        tm = getattr(layer, f"tail_mean_{side}_vec_entropy")
        assert getattr(layer, f"tail_minus_bulk_{side}_vec_entropy") == pytest.approx(tm - bm)
        assert getattr(layer, f"tail_to_bulk_{side}_vec_entropy") == pytest.approx(tm / bm)
    small = "u" if w.shape[0] <= w.shape[1] else "v"
    assert layer.tail_mean_vec_entropy == pytest.approx(getattr(layer, f"tail_mean_{small}_vec_entropy"))


def test_pooled_modes_and_threshold_counts():
    rng = np.random.default_rng(11)
    a, b = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
    layer = Layer([a, b], xmin=2.)
    rows = WeightWatcher().apply_analyze_eigenvectors(
        layer, params(vector_entropy_thresholds={"u": .7, "v": .7}))
    assert len(rows) == 6
    assert rows.groupby("matrix_id").size().tolist() == [3, 3]
    for region in ("bulk", "tail"):
        selected = rows.loc[rows.region == region]
        for side in ("u", "v"):
            expected = int((selected[f"{side}_vec_entropy"] > .7).sum())
            assert getattr(layer, f"{region}_{side}_high_entropy_count") == expected
            if len(selected):
                assert getattr(layer, f"{region}_{side}_high_entropy_pct") == pytest.approx(100 * expected / len(selected))


def test_threshold_at_fitted_boundary():
    layer = Layer([np.diag([4., 3., 1.])], xmin=9.)
    layer.evals = np.array([1., 9., 16.])
    rows = WeightWatcher().apply_analyze_eigenvectors(layer, params())
    assert rows.region.tolist() == ["bulk", "tail", "tail"]


@pytest.mark.parametrize("xmin", [None, -1., np.nan])
def test_missing_fit_does_not_invent_tail(xmin):
    layer = Layer([np.diag([4., 3., 1.])], xmin=xmin)
    rows = WeightWatcher().apply_analyze_eigenvectors(layer, params())
    assert (rows.region == "unclassified").all()
    assert not hasattr(layer, "tail_mean_u_vec_entropy")
    assert "u_high_entropy" not in rows


def test_empty_bulk_and_invalid_threshold():
    layer = Layer([np.diag([4., 3., 1.])], xmin=.5)
    rows = WeightWatcher().apply_analyze_eigenvectors(
        layer, params(vector_entropy_thresholds={"u": 1.}))
    assert (rows.region == "tail").all()
    assert layer.num_bulk_vector_modes == 0
    assert layer.bulk_u_high_entropy_count == 0
    assert np.isnan(layer.bulk_u_high_entropy_pct)
    assert np.isnan(layer.tail_to_bulk_u_vec_entropy)
    with pytest.raises(ValueError, match="vector_entropy_thresholds"):
        WeightWatcher().apply_analyze_eigenvectors(layer, params(vector_entropy_thresholds={"u": -1.}))


def test_standalone_fit_uses_paired_spectrum(monkeypatch):
    layer = Layer([np.diag([4., 3., 1.])], xmin=None)
    watcher = WeightWatcher()
    def fit(ww_layer, fit_params):
        assert not fit_params[PLOT]
        np.testing.assert_allclose(ww_layer.evals, [1., 9., 16.])
        ww_layer.xmin = 9.
    monkeypatch.setattr(watcher, "apply_powerlaw", fit)
    rows = watcher.apply_analyze_eigenvectors(layer, params(), fit_tail=True)
    assert rows.region.tolist() == ["bulk", "tail", "tail"]
