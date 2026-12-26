"""Public estimator selection, naming, and compatibility checks."""
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import weightwatcher as ww
from weightwatcher import weightwatcher as api
from tests.test_joint_multi_fit import _model
from tests.test_sharp_mp import mixture_fixture
from tests.test_vector_thresholds import watcher_for


OPTS = dict(min_evals=12, svd_method="accurate", plot=False, savefig=False)


@pytest.mark.parametrize("packages", [
    [], (), ["ww", "ww"], ["ww", "unknown"], [""], [None], [123],
    "unknown", {"ww", "sharp_mp"}, [["ww"]], np.array("ww"),
    np.array([]), np.array([["sharp_mp", "ww"]]), np.array(["ww", "ww"]),
])
def test_invalid_estimator_selection_stops_before_model_access(packages):
    assert not ww.WeightWatcher.valid_params({**ww.DEFAULT_PARAMS, ww.PL_PACKAGE: packages})
    watcher = ww.WeightWatcher()
    with patch.object(watcher, "set_model_") as load, pytest.raises(ValueError, match="pl_package"):
        watcher.analyze(pl_package=packages)
    load.assert_not_called()


@pytest.mark.parametrize("packages,extra,invalid", [
    (["ww", "sharp_mp"], {"inverse": True}, "inverse"),
    (["powerlaw", "sharp_mp"], {"fit": "TPL"}, "fit"),
    (["ww", "silverstein"], {"fix_fingers": "xmin_peak"}, "fix_fingers"),
    (["ww", "silverstein"], {"fix_fingers": True, "silverstein_fix_alpha": True}, "silverstein_fix_alpha"),
    (["sharp_mp", "ww"], {"pl_backend": "gpu"}, "pl_backend"),
    (["ww", "sharp_mp"], {"silverstein_init": "full_ad"}, "silverstein_init"),
    (["ww", "sharp_mp"], {"fix_fingers": True, "xmax": -1}, "xmax"),
    (["ww"], {"all_prefixes": 1}, "all_prefixes"),
    (["ww"], {"all_prefixes": "false"}, "all_prefixes"),
])
def test_every_method_and_shared_option_validated_up_front(packages, extra, invalid):
    watcher = ww.WeightWatcher()
    with patch.object(watcher, "set_model_") as load, pytest.raises(ValueError, match=invalid):
        watcher.analyze(pl_package=packages, **extra)
    load.assert_not_called()


@pytest.mark.parametrize("sequence", [list, tuple, np.array])
def test_scalar_and_singleton_have_identical_schema(sequence):
    watcher = ww.WeightWatcher(model=_model("sharp_mp"))
    default = watcher.analyze(**OPTS)
    for package in ["ww", "sharp_mp"]:
        scalar = watcher.analyze(pl_package=package, **OPTS)
        actual = watcher.analyze(pl_package=sequence([package]), all_prefixes=False, **OPTS)
        pd.testing.assert_frame_equal(actual, scalar)
        if package == "ww":
            pd.testing.assert_frame_equal(actual, default)


@pytest.mark.parametrize("packages", [
    ["ww", "powerlaw"], ("powerlaw", "ww"), np.array(["ww", "powerlaw"]),
])
def test_both_mle_implementations_keep_their_own_columns(packages):
    watcher = watcher_for(np.diag(np.sqrt(mixture_fixture())))
    names = list(packages)
    explicit = watcher.analyze(pl_package=packages, all_prefixes=True, **OPTS)
    assert list(packages) == names
    assert explicit.columns.is_unique
    assert {"alpha", "D", "status"}.isdisjoint(explicit)
    assert {"layer_id", "name", "spectral_norm", "num_evals"} <= set(explicit)
    for package, prefix in (("ww", "ww_mle_"), ("powerlaw", "pl_mle_")):
        ref = watcher.analyze(pl_package=package, **OPTS)
        assert ref.loc[0, "status"] == "success"
        for name in ("alpha", "xmin", "xmax", "status", "D", "sigma", "num_pl_spikes",
                     "warning", "alpha_weighted", "log_alpha_norm"):
            pd.testing.assert_series_equal(explicit[prefix + name], ref[name], check_names=False)


def test_default_switch_and_stable_all_prefixes(monkeypatch):
    watcher = ww.WeightWatcher(model=_model("sharp_mp"))
    opts = dict(**OPTS, fix_fingers=True, max_fingers=1, ERG=True,
                pl_package=np.array(["sharp_mp", "ww"]))
    usual = watcher.analyze(**opts)
    named = watcher.analyze(**opts, all_prefixes=True)
    pd.testing.assert_frame_equal(named, watcher.get_details())
    assert {"alpha", "slp_mp_alpha"} <= set(usual)
    assert "ww_mle_alpha" not in usual
    assert "alpha" not in named and named.columns.is_unique
    for key in ("alpha", "raw_alpha", "xmin", "num_fingers", "D", "ERG_gap", "alpha_weighted"):
        pd.testing.assert_series_equal(named["ww_mle_" + key], usual[key], check_names=False)
        pd.testing.assert_series_equal(named["slp_mp_" + key], usual["slp_mp_" + key])
    summary = watcher.get_summary()
    assert summary["ww_mle_alpha"] == pytest.approx(named.ww_mle_alpha.mean())
    assert summary["slp_mp_alpha"] == named.slp_mp_alpha.iloc[0]
    assert "alpha" not in summary
    monkeypatch.setattr(api, "DEFAULT_POWERLAW_PACKAGE", "sharp_mp")
    swapped = watcher.analyze(**opts)
    assert "slp_mp_alpha" not in swapped and "ww_mle_alpha" in swapped
    pd.testing.assert_series_equal(swapped.alpha, usual.slp_mp_alpha, check_names=False)
    pd.testing.assert_series_equal(swapped.ww_mle_alpha, usual.alpha, check_names=False)
    pd.testing.assert_frame_equal(watcher.analyze(**opts, all_prefixes=True), named, check_like=True)


def test_single_default_can_be_labeled_for_exports():
    watcher = ww.WeightWatcher(model=_model("sharp_mp"))
    plain = watcher.analyze(**OPTS)
    named = watcher.analyze(all_prefixes=True, **OPTS)
    assert "alpha" in plain and "alpha" not in named
    assert "ww_mle_alpha" not in plain and "ww_mle_alpha" in named
    pd.testing.assert_frame_equal(named.rename(columns=lambda key: key.replace("ww_mle_", "")), plain, check_like=True)


def test_fit_failure_is_independent_and_does_not_pollute_summary():
    x = mixture_fixture() * 1e-12
    watcher = watcher_for(np.pad(np.diag(np.sqrt(x)), ((0, 0), (0, 64))))
    row = watcher.analyze(pl_package=["ww", "sharp_mp"], ERG=True, **OPTS).iloc[0]
    assert row.status == "failed" and row.slp_mp_status == "success"
    assert np.isnan(row.alpha_weighted) and np.isnan(row.ERG_gap)
    summary = watcher.get_summary()
    assert np.isnan(summary["alpha"])
    assert summary["slp_mp_alpha"] == row.slp_mp_alpha


def test_vector_cutoff_stays_on_default_and_plots_are_distinct(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    watcher = watcher_for(np.pad(np.diag(np.sqrt(mixture_fixture())), ((0, 0), (0, 64))))
    ref = watcher.analyze(vectors=True, **OPTS)
    monkeypatch.setattr(plt, "show", lambda: None)
    try:
        actual = watcher.analyze(pl_package=["sharp_mp", "ww"], vectors=True, ERG=True,
                                 svd_method="accurate", savefig=str(tmp_path), plot=True)
        pd.testing.assert_frame_equal(actual[ref.columns], ref)
        for kind in ("esd", "detX"):
            assert len(list(tmp_path.glob(f"ww.layer*.{kind}.png"))) == 2
    finally:
        plt.close("all")


def test_multi_selection_is_limited_to_analyze():
    watcher = ww.WeightWatcher()
    for selection in (["ww", "sharp_mp"], np.array(["ww", "sharp_mp"])):
        with pytest.raises(ValueError, match="pl_package"):
            watcher.fit_powerlaw(mixture_fixture(), pl_package=selection)
        with pytest.raises(ValueError, match="pl_package"):
            watcher.analyze_vectors(pl_package=selection)


def test_prefix_constants_control_every_fit_field_and_summary(monkeypatch):
    from weightwatcher import constants

    assert constants.DEFAULT_PARAMS[constants.ALL_PREFIXES] is False
    assert constants.POWERLAW_PREFIXES == {
        "ww": "ww_mle_", "powerlaw": "pl_mle_", "sharp_mp": "slp_mp_", "silverstein": "slv_stn_"}
    watcher = ww.WeightWatcher(model=_model("sharp_mp"))
    args = dict(**OPTS, pl_package=["ww", "sharp_mp"], all_prefixes=True,
                fix_fingers=True, max_fingers=1, ERG=True)
    baseline = watcher.analyze(**args)
    monkeypatch.setitem(constants.POWERLAW_PREFIXES, "sharp_mp", "custom_")
    monkeypatch.setitem(constants.POWERLAW_PREFIXES, "ww", "primary_")
    result = watcher.analyze(**args)
    expected = baseline.rename(columns=lambda col: col.replace("slp_mp_", "custom_").replace("ww_mle_", "primary_"))
    pd.testing.assert_frame_equal(result, expected, check_like=True)
    assert {"primary_alpha", "custom_alpha"} <= watcher.get_summary().keys()


@pytest.mark.parametrize("package,prefix", [
    ("ww", "ww_mle_"), ("powerlaw", "pl_mle_"),
    ("sharp_mp", "slp_mp_"), ("silverstein", "slv_stn_"),
])
@pytest.mark.parametrize("all_prefixes", [False, True])
@pytest.mark.parametrize("default", ["ww", "sharp_mp"])
def test_set_powerlaw_prefix_is_pure(monkeypatch, package, prefix, all_prefixes, default):
    monkeypatch.setattr(api, "DEFAULT_POWERLAW_PACKAGE", default)
    params = {ww.PL_PACKAGE: package, ww.ALL_PREFIXES: all_prefixes}
    saved = params.copy()
    expected = "" if package == default and not all_prefixes else prefix
    assert ww.WeightWatcher.set_powerlaw_prefix(params) == expected
    assert ww.WeightWatcher.set_powerlaw_prefix(params, primary=package) == (prefix if all_prefixes else "")
    assert params == saved


@pytest.mark.parametrize("package", ["unknown", ["ww", "sharp_mp"], None])
def test_set_powerlaw_prefix_takes_one_known_method(package):
    with pytest.raises(ValueError, match="pl_package"):
        ww.WeightWatcher.set_powerlaw_prefix({ww.PL_PACKAGE: package})


def test_custom_visitor_prefix_does_not_replace_existing_fields():
    watcher = ww.WeightWatcher(model=_model("sharp_mp"))
    params = watcher.normalize_params({**ww.DEFAULT_PARAMS, ww.PLOT: False, ww.SAVEFIG: False})
    layer = next(iter(watcher.make_layer_iterator(model=watcher.model, params=params)))
    watcher.apply_esd(layer, params)
    watcher.apply_powerlaw(layer, params)
    before = layer.get_row()
    watcher.apply_powerlaw(layer, {**params, ww.PL_PACKAGE: "sharp_mp"}, prefix="experiment_")
    after = layer.get_row()
    assert all(after[k] == v for k, v in before.items())
    assert after["experiment_status"] == "success"
    assert "experiment_alpha" in after and "experiment_score" in after
    assert "experiment_sharp_mp_score" not in after


@pytest.mark.parametrize("kwargs", [{}, {"prefix": ""}, {"prefix": "experiment_"}])
@pytest.mark.parametrize("package", ["ww", "powerlaw", "sharp_mp", "silverstein"])
def test_apply_powerlaw_writes_every_fit_output_with_exact_prefix(package, kwargs):
    layer = api.WWLayer(api.FrameworkLayer(None, 1, "demo"), make_weights=False)
    layer.evals = np.arange(1., 25.)
    layer.Wmats = [np.eye(24)]
    layer.add_column("shared", 123)
    watcher = ww.WeightWatcher()
    params = {**ww.DEFAULT_PARAMS, ww.PL_PACKAGE: package, ww.PLOT: False,
              ww.FIX_FINGERS: ww.CLIP_XMAX}
    prefix = kwargs.get("prefix", "")

    def fit(data, **options):
        assert data is layer.evals
        assert options["pl_package"] == package
        if package in ("sharp_mp", "silverstein"):
            options[package + "_details"].update({package + "_score": .3, "pl_backend_used": "cpu"})
        return 2.3, -1, 3., 23., .1, .22, 21, 1, 6.2, "success", "sample"

    expected = dict(alpha=2.3, xmin=3., xmax=23., D=.1, sigma=.22, num_pl_spikes=21,
                    num_fingers=1, raw_alpha=6.2, status="success", warning="sample")
    expected = {prefix + key: value for key, value in expected.items()}
    if package in ("sharp_mp", "silverstein"):
        expected[(prefix or package + "_") + "score"] = .3
        expected[prefix + "pl_backend_used"] = "cpu"
    with patch.object(watcher, "fit_powerlaw", side_effect=fit) as solver:
        watcher.apply_powerlaw(layer, params, **kwargs)
    solver.assert_called_once()
    assert layer.shared == 123
    assert len(layer.columns) == 1 + len(expected)
    assert {key: layer.get_column(key) for key in layer.columns if key != "shared"} == expected


def test_shared_metrics_require_no_fit_and_run_once_per_layer():
    watcher = ww.WeightWatcher(model=_model("sharp_mp"))
    layer = api.WWLayer(api.FrameworkLayer(None, 1, "demo"), make_weights=False)
    layer.N = 3
    layer.evals = np.array([1., 4., 9.])
    watcher.apply_spectral_methods(layer)
    shared = {"norm", "log_norm", "spectral_norm", "log_spectral_norm", "matrix_rank",
              "entropy", "stable_rank", "original_rank", "rank_deficient", "energy_effective_rank",
              "energy_rank99", "rank_collapse"}
    assert set(layer.columns) == shared
    assert layer.norm == 14 and layer.spectral_norm == 9
    assert layer.stable_rank == pytest.approx(14 / 9)

    plain = watcher.analyze(**OPTS)
    with patch.object(watcher, "apply_spectral_methods", wraps=watcher.apply_spectral_methods) as metrics:
        both = watcher.analyze(pl_package=["ww", "sharp_mp"], all_prefixes=True, **OPTS)
    assert metrics.call_count == len(plain)
    shared.update(["rank_loss", "weak_rank_loss", "lambda_max", "sv_min", "sv_max", "num_evals"])
    pd.testing.assert_frame_equal(both[sorted(shared)], plain[sorted(shared)])
    for prefix in ww.POWERLAW_PREFIXES.values():
        assert not {prefix + key for key in shared}.intersection(both)
    for prefix in ("ww_mle_", "slp_mp_"):
        assert {prefix + "alpha_weighted", prefix + "log_alpha_norm"} <= set(both)


@pytest.mark.parametrize("labels", [False, True])
def test_none_runs_shared_spectrum_without_fitting_or_stale_columns(labels):
    watcher = ww.WeightWatcher(model=_model("sharp_mp"))
    assert ww.WeightWatcher.valid_params({**ww.DEFAULT_PARAMS, ww.PL_PACKAGE: None})
    default = watcher.analyze(**OPTS)
    multiple = watcher.analyze(pl_package=["ww", "sharp_mp"], all_prefixes=labels, **OPTS)
    with patch.object(watcher, "apply_powerlaw", side_effect=AssertionError("unexpected fit")), \
            patch.object(watcher, "fit_powerlaw", side_effect=AssertionError("unexpected fit")), \
            patch.object(watcher, "apply_spectral_methods", wraps=watcher.apply_spectral_methods) as metrics:
        shared = watcher.analyze(pl_package=None, all_prefixes=labels, **OPTS)
    assert metrics.call_count == len(default)
    assert not any(key.endswith(("alpha", "alpha_weighted", "log_alpha_norm", "xmin",
                                 "status", "warning", "num_pl_spikes")) for key in shared)
    assert not {"sigma", "D", "xmax"}.intersection(shared)
    assert {"norm", "spectral_norm", "entropy", "stable_rank", "matrix_rank"} <= set(shared)
    for frame in (default, multiple, watcher.get_details()):
        pd.testing.assert_frame_equal(shared, frame[shared.columns])
    assert not any("alpha" in key for key in watcher.get_summary())
    pd.testing.assert_frame_equal(default, watcher.analyze(**OPTS))


def test_none_preserves_independent_analyses_and_leaves_modes_unclassified():
    watcher = watcher_for(np.pad(np.diag(np.sqrt(mixture_fixture())), ((0, 0), (0, 64))))
    with patch.object(watcher, "apply_powerlaw", side_effect=AssertionError("unexpected fit")):
        result = watcher.analyze(pl_package=None, ERG=True, vectors=True, **OPTS)
        modes = watcher.analyze_vectors(pl_package=None, **OPTS)
    assert "num_ERG_spikes" in result and "ERG_gap" not in result
    assert "num_vector_modes" in result and "num_tail_vector_modes" not in result
    assert modes.region.eq("unclassified").all() and modes.xmin.isna().all()


@pytest.mark.parametrize("options", [
    {"fix_fingers": True}, {"xmax": -1}, {"fit": "TPL"}, {"pl_backend": "gpu"},
    {"xmin_max": 2.}, {"silverstein_init": "full_ad"},
])
def test_none_rejects_fit_options_before_loading_model(options):
    watcher = ww.WeightWatcher()
    with patch.object(watcher, "set_model_") as load, pytest.raises(ValueError, match="pl_package"):
        watcher.analyze(pl_package=None, **options)
    load.assert_not_called()
