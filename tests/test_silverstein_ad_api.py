"""Check the full-AD initialization contract without rebuilding the CDF grid."""
import numpy as np
import pytest

from weightwatcher import WeightWatcher, WW_sharp_mp as mp, WW_silverstein as ss


SEED = (2.2, .29, 2.25, 1.45)
GRID = dict(grid_ad=.123, grid_null_ad=.234, grid_null_model="mp", grid_candidates=13300)


@pytest.fixture
def grid(monkeypatch):
    calls = []

    def seed(sample, aspect):
        calls.append((sample.copy(), aspect))
        return SEED, GRID.copy()

    monkeypatch.setattr(ss, "_full_ad_seed", seed)
    monkeypatch.setattr(mp, "fit_sharp_mp", lambda *a, **kw: pytest.fail("Unexpected Slope-MP"))
    return calls


def test_analyze_full_ad_json(grid):
    torch = pytest.importorskip("torch")
    tau, w = ss._population(np.array([2., .3, np.log(2.), np.log(1.5)]), np)
    z, cdf = ss.silverstein_cdf(tau, w, .5)
    x = np.interp((np.arange(128) + .5) / 128, cdf, z)
    layer = torch.nn.Linear(256, 128, bias=False, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[:, :128].copy_(torch.diag(torch.from_numpy(np.sqrt(x))))
    watcher = WeightWatcher(model=torch.nn.Sequential(layer))
    row = watcher.analyze(pl_package="silverstein", silverstein_init='{"method":"full_ad"}',
                          plot=False, savefig=False, svd_method="accurate").iloc[0]
    assert len(grid) == 1 and grid[0][1] == .5
    assert row.status == "success" and row.silverstein_init_source == "full_ad"
    assert row.silverstein_n_starts == row.silverstein_n_valid_starts == 1
    assert row.silverstein_objective == "cdf" and not row.silverstein_alpha_fixed
    assert row.silverstein_alpha_init == SEED[0]
    assert row.D == row.silverstein_cdf_ks and 0 <= row.silverstein_tail_ks <= 1
    for key, value in GRID.items():
        assert row["silverstein_" + key] == value


@pytest.mark.parametrize("init,starts", [
    ("full_ad", 1), ({"method": "full_ad", "local_search": True}, 9),
])
def test_grid_precedes_rank_filter_and_survives_bound_failure(grid, monkeypatch, init, starts):
    def solve(y, n, omit, device, start, objective, **kwargs):
        np.testing.assert_array_equal(y, np.arange(1., 33.))
        assert n == 64 and omit == 1
        return dict(alpha=6.5, alpha_at_bound=True, converged=True, k=10, cost=.01)

    monkeypatch.setattr(ss, "_fit_one", solve)
    monkeypatch.setattr(ss, "_tail_score", lambda *args: .1)
    data = np.r_[100., np.arange(32., -1., -1.)]
    details = {}
    result = WeightWatcher().fit_powerlaw(
        data, plot=False, xmax=1, matrix_shape=(64, 34), pl_package="silverstein",
        silverstein_init=init, silverstein_details=details)
    assert len(grid) == 1 and grid[0][1] == 33 / 64
    np.testing.assert_array_equal(grid[0][0], np.arange(33.))
    assert result[-2] == "failed" and details["silverstein_alpha_at_bound"]
    assert details["silverstein_n_starts"] == starts
    assert details["silverstein_init_source"] == "full_ad"
    for key, value in GRID.items():
        assert details["silverstein_" + key] == value


@pytest.mark.parametrize("field", [*ss._SEED_KEYS, "local_search"])
def test_grid_rejects_numeric_overrides(field):
    with pytest.raises(ValueError):
        ss.validate_init({"method": "full_ad", field: .5 if field == "fraction" else 2.})


def test_invalid_tail_exits_before_search_and_details_reset(grid):
    details = {}
    watcher = WeightWatcher()
    kwargs = dict(pl_package="silverstein", matrix_shape=(32, 64),
                  plot=False, silverstein_details=details)
    assert watcher.fit_powerlaw(np.ones(32), silverstein_init="full_ad", **kwargs)[-2] == "failed"
    assert grid == [] and details["silverstein_grid_candidates"] == 0
    assert "strict exceedances" in details["silverstein_error"]
    watcher.fit_powerlaw(np.zeros(32), **kwargs)
    assert not any(k.startswith("silverstein_grid_") for k in details)


@pytest.mark.parametrize("method", [None, "ad", "ks", True, 1, []])
def test_unknown_grid_method_rejected(method):
    with pytest.raises(ValueError, match="method"):
        ss.validate_init({"method": method})
