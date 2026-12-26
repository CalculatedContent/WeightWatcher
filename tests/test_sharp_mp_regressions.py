"""Failure propagation and rank validation for the Sharp MP estimator."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from tests.test_sharp_mp import mixture_fixture
from tests.test_vector_thresholds import watcher_for
from weightwatcher import WeightWatcher, WW_sharp_mp as sharp


@pytest.mark.parametrize("options", [
    dict(inverse=True), dict(intra=True), dict(xmax="force"), dict(fix_fingers="xmin_peak"), dict(fix_fingers="clip_xmax", xmax=-1),
])
def test_unsupported_sharp_options_fail_before_layer_iteration(options):
    watcher = watcher_for(np.eye(32))
    with patch.object(watcher, "make_layer_iterator") as iterate, pytest.raises(
            ValueError, match="Invalid option"):
        watcher.analyze(pl_package="sharp_mp", plot=False, **options)
    iterate.assert_not_called()


def test_oversized_omission_fails_without_fitting():
    details = {}
    with patch.object(sharp, "fit_sharp_mp") as fit:
        result = WeightWatcher().fit_powerlaw(
            mixture_fixture(), matrix_shape=(64, 128), pl_package="sharp_mp", xmax=-33,
            sharp_mp_details=details, plot=False)
    fit.assert_not_called()
    assert result[-2] == "failed"
    assert "more than half" in details["sharp_mp_error"]


@pytest.mark.parametrize("package", ["sharp_mp", "ww"])
def test_save_spectrum_and_erg_plots(tmp_path, monkeypatch, package):
    import matplotlib.pyplot as plt

    watcher = watcher_for(np.pad(np.diag(np.sqrt(mixture_fixture())), ((0, 0), (0, 64))))
    monkeypatch.setattr(plt, "show", lambda: None)
    figure = plt.figure()
    try:
        row = watcher.analyze(pl_package=package, ERG=True, svd_method="accurate",
                              plot=True, savefig=str(tmp_path)).iloc[0]
        assert row.status == "success"
        for kind in ("esd", "detX"):
            files = list(tmp_path.glob(f"ww.layer*.{kind}.png"))
            assert len(files) == 1
            assert plt.imread(files[0]).size > 0
    finally:
        plt.close(figure)


@pytest.mark.parametrize("k, omitted", [
    (1.5, 0), (True, 0), (1, np.bool_(True)), (1, 0.5), (1, np.nan),
])
def test_invalid_rank_cannot_produce_an_erg_crossing(k, omitted):
    result = sharp.sharp_mp_erg([2., 1., .25], 2., 1 / np.e, k, omit_top=omitted)
    assert all(np.isnan(value) for value in result.values())


def test_integer_valued_ranks_from_dataframe_rows_are_accepted():
    result = sharp.sharp_mp_erg([2., 1., .25], 2., 1 / np.e, np.float64(1), omit_top=1.)
    assert result["sharp_mp_erg_retained"] == 2
    assert result["num_ERG_spikes"] == 3
    assert result["ERG_gap"] == 1


@pytest.mark.parametrize("converged, outliers, error", [
    (False, [4., 5.], "did not converge"),
    (True, [5.], "Insufficient posterior"),
])
def test_unresolved_candidate_is_diagnostic_only(converged, outliers, error):
    # Only the outliers exceed the fitted onset of 2.5 times the median.
    spectrum = np.r_[np.linspace(.3, 1.7, 15), outliers]
    candidate = SimpleNamespace(x=[0., .25, 2.3, np.log(2.5), .25], cost=0., success=converged)
    details = {}
    with patch.object(sharp, "least_squares", return_value=candidate):
        fit = WeightWatcher().fit_powerlaw(
            spectrum, matrix_shape=(len(spectrum), 64), pl_package="sharp_mp",
            sharp_mp_details=details, plot=False)
    assert fit[-2] == "failed"
    assert fit[0] == fit[6] == -1
    assert details["sharp_mp_candidate_alpha"] == 2.3
    assert details["sharp_mp_posterior_k"] == len(outliers)
    assert error in details["sharp_mp_error"]


@pytest.mark.parametrize("options", [{}, {"pl_package": "sharp_mp"}],
                         ids=["default", "explicit-slope-mp"])
def test_pooled_convolution_uses_wwfit_by_default_and_rejects_slope_mp(options):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = torch.nn.Sequential(torch.nn.Conv2d(16, 32, 2, bias=False))
    with patch.object(sharp, "least_squares") as solver:
        row = WeightWatcher(model=model).analyze(
            ERG=True, svd_method="accurate", plot=False, **options).iloc[0]
    solver.assert_not_called()
    if not options:
        assert row.status == "success"
        assert "sharp_mp_error" not in row.index
        assert np.isfinite(row.sigma) and row.num_evals == 64
        return
    assert row.status == "failed"
    assert "one complete" in row.sharp_mp_error
    assert np.isnan(row.ERG_gap)


@pytest.mark.parametrize("rank", [0, 8])
def test_failed_layer_does_not_contaminate_alpha_metrics_or_summary(rank):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        first = torch.nn.Linear(128, 64, bias=False)
        first.weight.zero_()
        first.weight[:, :64].copy_(torch.diag(torch.from_numpy(np.sqrt(mixture_fixture()))))
        second = torch.nn.Linear(64, 64, bias=False)
        second.weight.zero_()
        second.weight[:rank, :rank].copy_(torch.eye(rank))
    watcher = WeightWatcher(model=torch.nn.Sequential(first, second))
    # An invalid alpha of -1 would raise on the second layer's zero modes.
    with np.errstate(divide="raise", invalid="raise"):
        rows = watcher.analyze(pl_package="sharp_mp", ERG=True, svd_method="accurate", plot=False)
    assert rows.status.tolist() == ["success", "failed"]
    assert rows.iloc[1].matrix_rank == rank
    assert np.isnan(rows.iloc[1].alpha_weighted)
    assert np.isnan(rows.iloc[1].log_alpha_norm)
    summary = watcher.get_summary()
    for key in ("alpha", "alpha_weighted", "log_alpha_norm"):
        assert summary[key] == pytest.approx(rows.iloc[0][key])
    if rank == 0:
        assert rows.iloc[1].norm == rows.iloc[1].spectral_norm == 0
        assert np.isnan(rows.iloc[1].entropy)
    for key in ("log_norm", "log_spectral_norm", "stable_rank"):
        if rank == 0:
            assert np.isnan(rows.iloc[1][key])
            assert summary[key] == pytest.approx(rows.iloc[0][key])
        else:
            assert np.isfinite(rows.iloc[1][key])
            assert summary[key] == pytest.approx(rows[key].mean())
