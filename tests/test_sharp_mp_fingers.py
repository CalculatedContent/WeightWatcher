"""Power-law option compatibility at the dispatcher, fit and clipping boundaries."""
from unittest.mock import patch

import numpy as np
import pytest

import weightwatcher as ww
from weightwatcher import WW_powerlaw as power, WW_sharp_mp as sharp
from weightwatcher.RMT_Util import fit_clipped_powerlaw
from tests.test_sharp_mp import mixture_fixture


SHAPE = (64, 128)
CLIP = dict(fix_fingers="clip_xmax")


def direct(x, **opts):
    opts.setdefault("pl_package", "sharp_mp")
    return ww.WeightWatcher().fit_powerlaw(x, matrix_shape=SHAPE, plot=False, **opts)


@pytest.mark.parametrize("package", ["ww", "powerlaw", "sharp_mp"])
@pytest.mark.parametrize("xmax", [None, -1, 2])
def test_common_fit_options(package, xmax):
    x = np.sort(mixture_fixture())
    args = dict(pl_package=package, xmax=xmax)
    result = direct(x.copy(), **args)
    assert len(result) == 11 and result[-2] == "success"
    assert np.isfinite(result[0]) and result[0] > 1
    assert result[7:9] == (0, -1)
    if package == "sharp_mp":
        assert result[3] == x[-1 - abs(xmax or 0)]
    assert ww.WeightWatcher.valid_params({**ww.DEFAULT_PARAMS, ww.PL_PACKAGE: package,
                                          ww.XMAX: xmax})


@pytest.mark.parametrize("package", ["ww", "powerlaw", "sharp_mp"])
def test_clip_option_available_on_all_estimators(package):
    x = np.sort(mixture_fixture())
    assert ww.WeightWatcher.valid_params({**ww.DEFAULT_PARAMS, ww.PL_PACKAGE: package,
                                          ww.FIX_FINGERS: ww.CLIP_XMAX})
    raw = direct(x.copy(), pl_package=package)
    clipped = direct(x.copy(), pl_package=package, **CLIP, finger_thresh=100.)
    assert raw[-2] == clipped[-2] == "success"
    assert clipped[7] == 0
    assert clipped[0] == pytest.approx(raw[0])
    assert clipped[8] == pytest.approx(raw[0])


def test_slope_plugin_returns_the_common_fit_attributes():
    x = mixture_fixture()
    fit = power.pl_fit(x, pl_package="sharp_mp", matrix_shape=SHAPE)
    expected = sharp.fit_sharp_mp(x, SHAPE)
    assert fit.alpha == pytest.approx(expected["alpha"])
    assert fit.xmin == pytest.approx(expected["tail_onset"])
    assert fit.xmax == x.max()
    assert fit.D == pytest.approx(expected["tail_ks"])
    assert np.isnan(fit.sigma)


@pytest.mark.parametrize("options", [
    dict(max_fingers=0), dict(max_fingers=-1), dict(max_fingers=1.5), dict(max_fingers=True),
    dict(finger_thresh=-1), dict(finger_thresh=np.inf), dict(finger_thresh=np.nan),
    dict(finger_thresh=False), dict(xmax=-1), dict(xmax=1), dict(xmax="force"),
])
def test_invalid_clip_settings_rejected_before_any_fit(options):
    with patch.object(sharp, "fit_sharp_mp") as solver, pytest.raises(ValueError):
        direct(mixture_fixture(), **CLIP, **options)
    solver.assert_not_called()
    params = {**ww.DEFAULT_PARAMS, ww.PL_PACKAGE: "sharp_mp", ww.FIX_FINGERS: ww.CLIP_XMAX}
    params.update({ww.MAX_FINGERS if k == "max_fingers" else k: v for k, v in options.items()})
    assert not ww.WeightWatcher.valid_params(params)


@pytest.mark.parametrize("package", ["ww", "powerlaw", "sharp_mp"])
def test_cannot_combine_manual_and_automatic_removal(package):
    assert not ww.WeightWatcher.valid_params({**ww.DEFAULT_PARAMS, ww.PL_PACKAGE: package,
                                              ww.XMAX: -2, ww.FIX_FINGERS: ww.CLIP_XMAX})


@pytest.mark.parametrize("drop_at,limit,expected", [
    (1, 1, 1), (2, 1, 0), (2, 2, 2), (3, 3, 3), (10, None, 10),
])
def test_first_qualifying_drop_honors_limit_and_preserves_original_indices(drop_at, limit, expected):
    x = mixture_fixture()[::-1]
    x.flags.writeable = False
    ref = sharp.fit_sharp_mp(x, SHAPE)
    calls = []

    def solve(data, shape, *, omit_top, backend):
        np.testing.assert_array_equal(data, x)
        assert shape == SHAPE and backend == "gpu"
        calls.append(omit_top)
        # A drop exactly equal to finger_thresh must not trigger clipping.
        alpha = 5. if not omit_top else (3.5 if omit_top >= drop_at else 4.)
        return dict(ref, alpha=alpha, omitted_top=omit_top, fit_backend=backend,
                    posterior_k=20 - omit_top, xmax=np.sort(x)[-1-omit_top])

    details = {}
    with patch.object(sharp, "fit_sharp_mp", side_effect=solve), \
            patch.object(power, "WWFit") as mle, patch.object(power.powerlaw, "Fit") as external:
        result = direct(x, **CLIP, max_fingers=limit, finger_thresh=1., pl_backend="gpu",
                        sharp_mp_details=details)
        mle.assert_not_called()
        external.assert_not_called()
    assert calls == list(range(1 + (expected or limit)))
    assert result[-2] == "success"
    assert result[0] == (3.5 if expected else 5.)
    assert result[7:9] == (expected, 5.)
    assert result[3] == np.sort(x)[-1-expected]
    assert result[6] == details["sharp_mp_posterior_k"] == 20 - expected
    assert details["sharp_mp_candidate_alpha"] == result[0]
    assert details["pl_backend_used"] == "gpu"
    assert details["sharp_mp_omitted_top"] == expected


def test_common_clipper_uses_slope_dispatch_and_never_exceeds_half():
    x = mixture_fixture()
    ref = sharp.fit_sharp_mp(x, SHAPE)
    with patch.object(sharp, "fit_sharp_mp", return_value=dict(ref, alpha=4.)) as solver:
        result, count, raw = fit_clipped_powerlaw(
            x, pl_package="sharp_mp", matrix_shape=SHAPE, max_fingers=1000)
    assert count == 0 and result is raw
    assert [c.kwargs["omit_top"] for c in solver.call_args_list] == list(range(33))


@pytest.mark.parametrize("bad", ["unconverged", "empty", "failure"])
def test_failed_optional_refit_retains_the_valid_original(bad):
    x = mixture_fixture()
    raw = sharp.fit_sharp_mp(x, SHAPE)
    candidate = {"unconverged": dict(raw, alpha=1.03, converged=False),
                 "empty": dict(raw, alpha=1.03, tail_ks=np.nan),
                 "failure": ValueError("Insufficient modes")}[bad]
    details = {}
    with patch.object(sharp, "fit_sharp_mp", side_effect=[raw, candidate]):
        result = direct(x, **CLIP, max_fingers=1, sharp_mp_details=details)
    assert result[-2] == "success" and result[7] == 0
    assert result[0] == result[8] == raw["alpha"]
    assert details["sharp_mp_converged"] and not details["sharp_mp_error"]


def test_failed_baseline_preserves_failure_and_does_not_try_other_estimators():
    details = {}
    with patch.object(power, "WWFit") as mle, patch.object(power.powerlaw, "Fit") as external:
        result = direct(np.zeros(64), **CLIP, sharp_mp_details=details)
    mle.assert_not_called()
    external.assert_not_called()
    assert result[-2] == "failed"
    assert result[7:9] == (0, -1)
    assert details["sharp_mp_error"]


def test_backend_failure_does_not_silently_fall_back():
    with patch.object(sharp, "resolve_backend", side_effect=RuntimeError("no device")), \
            pytest.raises(RuntimeError, match="no device"):
        direct(mixture_fixture(), **CLIP, pl_backend="tpu")


@pytest.mark.parametrize("package", ["sharp_mp", "silverstein"])
@pytest.mark.parametrize("kwargs, name", [
    (dict(fix_fingers="xmin_peak"), "fix_fingers"),
    (dict(fix_fingers="typo"), "fix_fingers"),
    (dict(fix_fingers=1), "fix_fingers"),
    (dict(fix_fingers="clip_xmax", xmax=1), "xmax"),
    (dict(fix_fingers="clip_xmax", max_fingers="2"), "max_fingers"),
    (dict(fix_fingers="clip_xmax", finger_thresh=np.nan), "finger_thresh"),
    (dict(xmin_max=3.), "xmin_max"), (dict(xmax="force"), "xmax"),
    (dict(xmax=True), "xmax"), (dict(xmax=0), "xmax"),
    (dict(fit="TPL"), "fit"), (dict(fit="E_TPL"), "fit"),
    (dict(fit="truncated_power_law"), "fit"),
    (dict(pl_backend="bogus"), "pl_backend"),
    (dict(inverse=True), "inverse"), (dict(intra=True), "intra"),
])
def test_invalid_options_report_the_name_before_touching_model(package, kwargs, name, caplog):
    watcher = ww.WeightWatcher()
    with patch.object(watcher, "set_model_") as model, \
            patch.object(watcher, "make_layer_iterator") as layers, \
            patch.object(sharp, "fit_sharp_mp") as solver, \
            pytest.raises(ValueError, match="Invalid option") as error:
        watcher.analyze(pl_package=package, **kwargs)
    assert name in str(error.value) and package in str(error.value)
    assert name in caplog.text
    model.assert_not_called()
    layers.assert_not_called()
    solver.assert_not_called()


@pytest.mark.parametrize("package", ["sharp_mp", "silverstein"])
@pytest.mark.parametrize("kwargs, name", [
    (dict(xmin=2.), "xmin"), (dict(sample=True), "sample"),
    (dict(sample_size=25), "sample_size"), (dict(thresh=0.2), "thresh"),
    (dict(fix_fingers="xmin_peak"), "fix_fingers"), (dict(xmax="force"), "xmax"),
    (dict(fit_type="TPL"), "fit"),
])
def test_invalid_direct_options_name_the_problem(package, kwargs, name):
    with patch.object(sharp, "fit_sharp_mp") as solver, pytest.raises(ValueError) as error:
        direct(mixture_fixture(), pl_package=package, **kwargs)
    assert name in str(error.value) and package in str(error.value)
    solver.assert_not_called()


def test_other_estimators_keep_their_options():
    for extra in ({ww.XMAX: "force"}, {ww.FIT: "TPL"}, {ww.FIT: "E_TPL"},
                  {ww.FIX_FINGERS: "xmin_peak", ww.XMIN_MAX: 2.}):
        assert ww.WeightWatcher.valid_params({**ww.DEFAULT_PARAMS, ww.PL_PACKAGE: "powerlaw", **extra})
    assert ww.WeightWatcher.valid_params({**ww.DEFAULT_PARAMS, ww.PL_PACKAGE: "silverstein",
                                              ww.FIX_FINGERS: ww.CLIP_XMAX})


@pytest.mark.parametrize("package", ["ww", "powerlaw", "sharp_mp", "silverstein"])
def test_boolean_alias_matches_explicit_option(package):
    from tests.test_joint_fit_backends import population_fixture
    x = population_fixture() if package == "silverstein" else np.sort(mixture_fixture())
    opts = dict(pl_package=package, matrix_shape=(len(x), 2 * len(x)), plot=False,
                max_fingers=3, finger_thresh=10.)
    if package == "silverstein":
        opts["silverstein_init"] = {"local_search": False}
    watcher = ww.WeightWatcher()
    assert ww.WeightWatcher.valid_params({**ww.DEFAULT_PARAMS, ww.PL_PACKAGE: package,
                                          ww.FIX_FINGERS: True})
    explicit = watcher.fit_powerlaw(x.copy(), fix_fingers="clip_xmax", **opts)
    alias = watcher.fit_powerlaw(x.copy(), fix_fingers=True, **opts)
    assert explicit[-2] == alias[-2] == "success"
    for actual, expected in zip(alias[:9], explicit[:9]):
        if expected is None:  # The external powerlaw package leaves xmax unset.
            assert actual is None
        else:
            np.testing.assert_allclose(actual, expected, equal_nan=True)
    assert alias[9:] == explicit[9:]
    assert alias[8] == alias[0] and alias[7] == 0


@pytest.mark.parametrize("package", ["sharp_mp", "silverstein", "ww", "powerlaw"])
@pytest.mark.parametrize("value,expected", [(True, "clip_xmax"), ("clip_xmax", "clip_xmax"),
                                             (False, False), (None, None)])
def test_validate_then_normalize_finger_alias(package, value, expected):
    params = {**ww.DEFAULT_PARAMS, ww.PL_PACKAGE: package, ww.FIX_FINGERS: value}
    assert ww.WeightWatcher.valid_params(params)
    assert ww.WeightWatcher().normalize_params(params)[ww.FIX_FINGERS] == expected


@pytest.mark.parametrize("package", ["sharp_mp", "silverstein"])
@pytest.mark.parametrize("value", [True, "clip_xmax"])
def test_manual_xmax_is_independent_of_automatic_mode(package, value):
    opts = dict(pl_package=package, fix_fingers=value, xmax=-1)
    with pytest.raises(ValueError, match="xmax"):
        ww.WeightWatcher().analyze(**opts)
    with pytest.raises(ValueError, match="xmax"):
        direct(mixture_fixture(), **opts)
    with pytest.raises(ValueError, match="xmax"):
        ww.WeightWatcher().analyze_vectors(**opts)
