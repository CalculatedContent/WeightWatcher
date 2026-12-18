"""Public API checks for the full-spectrum AD objective."""
import numpy as np
import pytest

from weightwatcher import WeightWatcher
from weightwatcher import WW_silverstein as ss


def spectrum():
    tau = np.r_[1., 3.*np.exp(ss._LOG_QUANTILES / 1.5)]
    z, F, valid = ss._forward(tau, np.r_[.75, .25*ss._MASSES], .5, np,
                              refine_bulk=True, bulk_points=2048, active_only=True)
    assert valid
    return np.interp((np.arange(128)+.5)/128, F, z)


@pytest.mark.parametrize("option", [
    {"backend": "gpu", "objective": "ad"},
    {"backend": "tpu", "objective": "ad"},
    {"backend": "jax_cpu", "objective": "ad"},
    {"init": "grid_only"},
    {"init": "full_ad_fine", "objective": "joint"},
    {"init": "grid_only", "objective": "ad", "fix_alpha": True},
    {"init": "grid_only", "objective": "ad", "onset_l2": 1.e-4},
    {"init": {"method": "grid_only", "local_search": True}, "objective": "ad"},
    {"init": {"method": "full_ad_fine", "fraction": .2}, "objective": "ad"},
])
def test_incompatible_options(option):
    with pytest.raises(ValueError):
        ss.fit_silverstein(np.arange(1., 33.), (32, 64), **option)


def test_analyze_direct_ad():
    torch = pytest.importorskip("torch")
    x = spectrum()
    layer = torch.nn.Linear(256, 128, bias=False, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[:, :128].copy_(torch.diag(torch.from_numpy(np.sqrt(x))))
    row = WeightWatcher(model=torch.nn.Sequential(layer)).analyze(
        pl_package="silverstein", silverstein_objective="ad",
        plot=False, savefig=False, svd_method="accurate").iloc[0]
    assert row.status == "success" and row.silverstein_objective == "ad"
    assert row.silverstein_init_source == "sharp_mp"
    assert row.silverstein_n_starts == 9 and row.silverstein_n_valid_starts > 0
    assert 0 <= row.silverstein_winner < 9 and row.silverstein_nfev > 0
    assert row.silverstein_ad >= 0 and np.isfinite(row.silverstein_local_ad)
    assert row.D == row.silverstein_cdf_ks and abs(row.alpha-2.5) < .1


def test_reused_details_and_rank_filter(monkeypatch):
    watcher = WeightWatcher()
    x = np.r_[np.zeros(4), spectrum()]
    detail = {}
    options = dict(pl_package="silverstein", plot=False, matrix_shape=(132, 256),
                   silverstein_details=detail)
    monkeypatch.setattr(ss, "_full_ad_seed", lambda *args: (
        (2.5, .25, 1., 3.), {"grid_candidates": 13300}))
    res = watcher.fit_powerlaw(x, silverstein_objective="ad",
                               silverstein_init='{"method":"grid_only"}', **options)
    assert res[-2] == "success" and res[0] == 2.5
    assert detail["silverstein_nfev"] == 0 and detail["silverstein_fit_rank"] == 128
    assert detail["silverstein_grid_candidates"] == 13300
    watcher.fit_powerlaw(np.zeros_like(x), **options)
    assert "silverstein_ad" not in detail and "silverstein_grid_candidates" not in detail
    assert not detail["silverstein_converged"]
