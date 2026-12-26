"""Compare multi-fit layer results with independent single-estimator runs."""
from unittest.mock import patch

import pandas as pd
import pytest

from weightwatcher import WeightWatcher
from tests.test_joint_fit_details import model_for


def _model(fixture):
    torch = pytest.importorskip("torch")
    model = model_for(fixture)
    # The second layer has enough distinct modes for WWFit but too few for
    # either joint estimator. Failure of one fit must not spoil the others.
    with torch.no_grad():
        values = torch.linspace(.1, 3., 10, dtype=torch.float64)
        model[1].weight[:10, :10].copy_(torch.diag(values.sqrt()))
    return model


def _joint_columns(frame, package, prefix):
    """Derive expected secondary columns from the single fit, including all ERG gauges."""
    fields = ["alpha", "alpha_weighted", "log_alpha_norm", "xmin", "xmax", "D", "sigma",
              "num_pl_spikes", "status", "warning", "pl_backend_used", "pl_fit_precision"]
    if "num_fingers" in frame:
        fields.extend(["num_fingers", "raw_alpha"])
    fields.extend(key for key in frame if key.startswith(
        (package + "_", "detX_", "ERG_gap", "num_ERG_spikes")))
    assert frame.status.tolist() == ["success", "failed"]
    assert frame.loc[1, ["alpha_weighted", "log_alpha_norm", "ERG_gap",
                         package + "_score"]].isna().all()
    return frame[fields].rename(columns=lambda key: prefix + (key[len(package) + 1:] if key.startswith(package + "_") else key))


def _compare_shared_run(model, packages, options, expected):
    watcher = WeightWatcher(model=model)
    with patch.object(watcher, "apply_esd", wraps=watcher.apply_esd) as esd, \
            patch.object(watcher, "combined_eigenvalues", wraps=watcher.combined_eigenvalues) as svd:
        result = watcher.analyze(pl_package=packages, **options)
        pd.testing.assert_frame_equal(watcher.get_details(), result)
    assert [call.args[0].layer_id for call in esd.call_args_list] == expected.layer_id.tolist()
    assert svd.call_count == len(model)
    assert len(result) == len(model) and result.layer_id.is_unique and result.columns.is_unique
    assert set(result) == set(expected)
    pd.testing.assert_frame_equal(result, expected, check_like=True)


@pytest.mark.parametrize("mode", [False, True, "clip_xmax"])
def test_slope_and_mle_share_one_esd_and_match_independent_runs(mode):
    model = _model("sharp_mp")
    options = dict(min_evals=12, svd_method="accurate", plot=False, savefig=False,
                   ERG=True, fix_fingers=mode, max_fingers=3)
    slope = WeightWatcher(model=model).analyze(pl_package="sharp_mp", **options)
    mle = WeightWatcher(model=model).analyze(pl_package="ww", **options)
    assert mle.status.tolist() == ["success", "success"]
    pd.testing.assert_series_equal(slope.layer_id, mle.layer_id)
    if mode:
        # This layer clips at different endpoints, so sharing a fit would be detectable.
        assert slope.num_fingers.iloc[0] > 0 and mle.num_fingers.iloc[0] > 0
        assert slope.xmax.iloc[0] != mle.xmax.iloc[0]
    # The configured default owns the unprefixed fields even when requested last.
    expected = pd.concat([mle, _joint_columns(slope, "sharp_mp", "slp_mp_")], axis=1)
    _compare_shared_run(model, ["sharp_mp", "ww"], options, expected)


@pytest.mark.parametrize("clip", [False, True])
def test_mle_with_two_joint_estimators_and_all_diagnostics(clip):
    model = _model("silverstein")
    options = dict(min_evals=12, svd_method="accurate", plot=False, savefig=False,
                   ERG=True, fix_fingers=clip, max_fingers=1)
    # Limit this test to one local Silverstein start per candidate.
    init = dict(alpha=2.4, fraction=.3, scale=1., onset_ratio=1.5, local_search=False)
    mle = WeightWatcher(model=model).analyze(pl_package="ww", **options)
    default = WeightWatcher(model=model).analyze(**options)
    pd.testing.assert_frame_equal(default, mle)
    assert mle.status.tolist() == ["success", "success"]
    slope = WeightWatcher(model=model).analyze(pl_package="sharp_mp", **options)
    silver = WeightWatcher(model=model).analyze(
        pl_package="silverstein", silverstein_init=init, **options)
    for frame in (slope, silver):
        pd.testing.assert_series_equal(frame.layer_id, mle.layer_id)
        assert ("raw_alpha" in frame) == ("num_fingers" in frame) == clip
    expected = pd.concat([mle, _joint_columns(slope, "sharp_mp", "slp_mp_"),
                          _joint_columns(silver, "silverstein", "slv_stn_")], axis=1)
    _compare_shared_run(model, ["ww", "sharp_mp", "silverstein"],
                        dict(options, silverstein_init=init), expected)
