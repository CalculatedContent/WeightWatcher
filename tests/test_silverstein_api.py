"""End-to-end tests of the Silverstein initialization contract."""
import json
from types import MappingProxyType

import numpy as np
import pytest

from weightwatcher import WeightWatcher
from weightwatcher import WW_sharp_mp as mp
from weightwatcher import WW_silverstein as ss


@pytest.fixture
def spectrum():
    # Deliberately non-unit scale to catch leaking internal normalization.
    tau, weights = ss._population(np.array([2., .3, np.log(2.), np.log(1.5)]), np)
    z, F = ss.silverstein_cdf(tau, weights, .5)
    return np.interp((np.arange(128) + .5) / 128, F, z)


@pytest.fixture
def watcher(spectrum):
    torch = pytest.importorskip("torch")
    layer = torch.nn.Linear(256, 128, bias=False, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[:, :128].copy_(torch.diag(torch.from_numpy(np.sqrt(spectrum))))
    return WeightWatcher(model=torch.nn.Sequential(layer))


def test_analyze_default_uses_slope_mp_once_per_layer(monkeypatch, watcher):
    calls = []
    original = mp.fit_sharp_mp

    def record(values, shape, **kwargs):
        calls.append((tuple(shape), kwargs.get("backend")))
        return original(values, shape, **kwargs)

    monkeypatch.setattr(mp, "fit_sharp_mp", record)
    row = watcher.analyze(pl_package="silverstein", plot=False, savefig=False).iloc[0]
    assert calls == [((128, 256), "cpu")]
    assert row.status == "success"
    assert row.silverstein_objective == "cdf"
    assert row.silverstein_init_source == "sharp_mp"
    assert row.silverstein_n_starts == 9
    assert 1 <= row.silverstein_n_valid_starts <= row.silverstein_n_starts
    assert row.silverstein_tail_count == 13
    assert 0 <= row.silverstein_tail_ks <= 1
    assert row.D == row.silverstein_cdf_ks
    assert row.num_pl_spikes == row.silverstein_population_k
    assert row.pl_backend_used == "cpu"


def test_complete_json_bypasses_slope_and_preserves_units(monkeypatch, watcher, spectrum):
    def unexpected(*args, **kwargs):
        pytest.fail("A complete override must bypass Slope-MP")

    monkeypatch.setattr(mp, "fit_sharp_mp", unexpected)
    config = {"alpha": 2.2, "fraction": .29, "scale": 2.25,
              "onset_ratio": 1.45, "local_search": False}
    # Send a JSON object through analyze and a read-only mapping through the fitter.
    ref = ss.fit_silverstein(spectrum, (128, 256), init=MappingProxyType(config))
    row = watcher.analyze(pl_package="silverstein", silverstein_init=json.dumps(config),
                          plot=False, savefig=False, svd_method="accurate").iloc[0]
    assert row.status == "success"
    assert row.silverstein_init_source == "explicit"
    assert row.silverstein_n_starts == row.silverstein_n_valid_starts == 1
    assert not row.silverstein_alpha_fixed
    for key in ("alpha", "fraction", "scale", "onset_ratio"):
        assert row["silverstein_" + key + "_center"] == pytest.approx(config[key])
        assert row["silverstein_" + key + "_init"] == pytest.approx(config[key])
    assert row.alpha == pytest.approx(ref["alpha"], rel=1e-4)
    assert row.silverstein_population_scale == pytest.approx(ref["population_scale"], rel=1e-4)
    assert row.D == pytest.approx(ref["cdf_ks"], abs=1e-5)


def test_partial_override_uses_retained_spectrum_without_mutation(spectrum):
    expected = mp.fit_sharp_mp(spectrum, (128, 256))
    data = np.r_[1e10, spectrum[::-1]]
    data.setflags(write=False)
    override = {"fraction": .32, "local_search": False}
    details = {}
    result = WeightWatcher().fit_powerlaw(
        data, plot=False, xmax=1, matrix_shape=(256, 129), pl_package="silverstein",
        silverstein_init=override, silverstein_details=details)
    assert result[-2] == "success"
    assert override == {"fraction": .32, "local_search": False}
    assert details["silverstein_init_source"] == "sharp_mp+override"
    assert details["silverstein_n_starts"] == 1
    assert details["silverstein_omitted_top"] == 1
    assert details["silverstein_q"] == .5
    assert details["silverstein_alpha_init"] == pytest.approx(expected["alpha"])
    assert details["silverstein_fraction_init"] == pytest.approx(.32)
    assert details["silverstein_scale_init"] == pytest.approx(expected["bulk_mean"])
    assert details["silverstein_onset_ratio_init"] == pytest.approx(
        expected["tail_onset"] / expected["bulk_mean"])


@pytest.mark.parametrize("bad", [
    "auto", "multistart", "init.json", '{"alpha":', "3", "[]", "null", '["alpha",2]',
    2.4, [1., 2.], False, {"typo": .5}, {"alpha": True}, {"alpha": 1.079},
    {"alpha": 6.501}, {"fraction": 0.}, {"fraction": 1.}, {"fraction": "0.3"},
    {"scale": 0.}, {"scale": -1.}, {"scale": np.inf}, {"scale": None},
    {"onset_ratio": .99}, {"onset_ratio": 20.01}, {"onset_ratio": np.nan},
    {"local_search": 1}, {"local_search": "false"}, '{"fraction": NaN}',
])
def test_bad_override_fails_before_any_fit(monkeypatch, bad):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid configuration reached the solver")

    monkeypatch.setattr(mp, "fit_sharp_mp", unexpected)
    monkeypatch.setattr(ss, "least_squares", unexpected)
    with pytest.raises(ValueError):
        WeightWatcher().fit_powerlaw(np.arange(1., 33.), plot=False, pl_package="silverstein",
                                     matrix_shape=(32, 64), silverstein_init=bad)


def test_bad_analyze_override_is_rejected_before_svd(monkeypatch, watcher):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid configuration reached spectral analysis")

    monkeypatch.setattr(watcher, "apply_esd", unexpected)
    with pytest.raises(ValueError, match="fraction|init"):
        watcher.analyze(pl_package="silverstein", silverstein_init='{"fraction": -0.1}',
                        plot=False, savefig=False)


@pytest.mark.parametrize("package", ["ww", "sharp_mp"])
def test_silverstein_options_cannot_be_silently_ignored(watcher, package, spectrum):
    options = {"pl_package": package, "silverstein_init": {"alpha": 2.2}, "plot": False}
    with pytest.raises(ValueError, match="silverstein_init"):
        watcher.analyze(**options)
    with pytest.raises(ValueError, match="silverstein_init"):
        watcher.fit_powerlaw(spectrum, matrix_shape=(128, 256), **options)


def test_slope_failure_is_reported_without_fallback(monkeypatch, watcher, spectrum):
    monkeypatch.setattr(mp, "fit_sharp_mp", lambda *a, **kw: {"converged": False})
    with pytest.raises(ValueError, match="Slope-MP"):
        ss.fit_silverstein(spectrum, (128, 256))
    row = watcher.analyze(pl_package="silverstein", plot=False, savefig=False).iloc[0]
    assert row.status == "failed"
    assert "Slope-MP" in row.silverstein_error
    assert not row.silverstein_converged
    assert row.silverstein_n_valid_starts == 0
    assert np.isnan(row.silverstein_tail_ks)
