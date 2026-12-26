"""Exercise finger clipping through layer analysis and paired singular vectors."""
from unittest.mock import patch

import numpy as np
import pytest
import torch

from weightwatcher import WeightWatcher
from weightwatcher.WW_sharp_mp import mp_table


OPTIONS = dict(plot=False, min_evals=12, svd_method="accurate")


@pytest.fixture
def watcher():
    # The first omission lowers the fitted exponent by more than one.
    # Compare against explicit fits instead of hardcoding optimizer output.
    z, cdf = mp_table(.25)
    bulk = np.interp((np.arange(18) + .5) / 18, cdf, z)
    spectrum = np.r_[bulk, bulk[-1] * np.linspace(1.01, 1.25, 6)]
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        layer = torch.nn.Linear(96, 24, bias=False, dtype=torch.float64)
        layer.weight.zero_()
        layer.weight[:, :24].copy_(torch.diag(torch.from_numpy(np.sqrt(spectrum))))
    return WeightWatcher(model=torch.nn.Sequential(layer))


def test_clipping_matches_manual_slope_fit_and_propagates_to_vectors(watcher):
    before = watcher.model[0].weight.detach().clone()
    clip = dict(pl_package="sharp_mp", fix_fingers=True, max_fingers=1)
    with patch("weightwatcher.WW_powerlaw.WWFit") as mle:
        raw = watcher.analyze(pl_package="sharp_mp", **OPTIONS).iloc[0]
        manual = watcher.analyze(pl_package="sharp_mp", xmax=-1, ERG=True, **OPTIONS).iloc[0]
        row = watcher.analyze(vectors=True, ERG=True, **clip, **OPTIONS).iloc[0]
        modes = watcher.analyze_vectors(**clip, **OPTIONS)
        mle.assert_not_called()

    assert raw.status == manual.status == row.status == "success"
    assert "num_fingers" not in raw and "raw_alpha" not in raw
    assert raw.sharp_mp_omitted_top == 0
    assert row.raw_alpha == pytest.approx(raw.alpha)
    assert row.raw_alpha - row.alpha > 1.
    assert row.num_fingers == row.sharp_mp_omitted_top == 1
    assert row.pl_backend_used == "cpu" and row.sharp_mp_converged
    assert row.lambda_max == pytest.approx(raw.xmax)
    assert row.xmax < row.lambda_max
    for field in ("alpha", "xmin", "xmax", "D", "num_pl_spikes", "sharp_mp_tail_onset",
                  "sharp_mp_posterior_k", "sharp_mp_erg_log_scale", "num_ERG_spikes", "ERG_gap"):
        np.testing.assert_allclose(row[field], manual[field], rtol=1e-5, equal_nan=True)
    # ERG and paired-vector summaries still describe the complete matrix.
    assert row.sharp_mp_erg_retained == row.num_pl_spikes + 1
    assert row.num_vector_modes == len(modes) == 24
    np.testing.assert_allclose(modes.xmin, manual.xmin, rtol=1e-3)
    assert row.num_tail_vector_modes == (modes.region == "tail").sum()
    assert torch.equal(before, watcher.model[0].weight)


@pytest.mark.parametrize("package", ["sharp_mp", "ww"])
def test_high_finger_threshold_preserves_the_selected_estimator(watcher, package):
    raw = watcher.analyze(pl_package=package, **OPTIONS).iloc[0]
    row = watcher.analyze(pl_package=package, fix_fingers="clip_xmax",
                          finger_thresh=100., **OPTIONS).iloc[0]
    assert raw.status == row.status == "success"
    assert row.num_fingers == 0
    assert row.raw_alpha == pytest.approx(raw.alpha)
    for field in ("alpha", "xmin", "xmax", "D", "num_pl_spikes"):
        assert row[field] == pytest.approx(raw[field])
    if package == "sharp_mp":
        assert row.sharp_mp_omitted_top == 0
    else:
        assert not any(key.startswith("sharp_mp_") for key in row.index)
