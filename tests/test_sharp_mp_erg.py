"""Independent checks of the fitted Pareto ERG condition and its public API."""
import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from weightwatcher import WeightWatcher
from weightwatcher import WW_sharp_mp as sharp
from weightwatcher.constants import DEFAULT_PARAMS, PL_PACKAGE, PLOT

CROSSING = ("detX_num", "num_ERG_spikes", "ERG_gap", "detX_val", "detX_val_unrescaled")
DIAGNOSTICS = ("sharp_mp_erg_log_scale", "sharp_mp_erg_retained")


@pytest.mark.parametrize("alpha", [1.4, 2., 2.7, 5.])
@pytest.mark.parametrize("units", [1e-250, 1., 1e250])
def test_geometric_spectrum_has_closed_form_crossing(alpha, units):
    # log(lambda_i/g) = (3-i)/2, i=0,...,9. Thus T_j=j*(7-j)/4.
    # T_7=0, T_8<0, and the crossing must include that eighth mode.
    onset = units * math.exp(-1 / (alpha - 1))
    x = units * np.exp((3. - np.arange(10)) / 2)
    x = np.r_[x[::2], 0., x[1::2]]
    x.flags.writeable = False
    row = sharp.sharp_mp_erg(x, alpha, onset, 6, omit_top=2)
    assert row["sharp_mp_erg_log_scale"] == pytest.approx(math.log(units), abs=1e-12)
    assert row["detX_num"] == row["num_ERG_spikes"] == row["sharp_mp_erg_retained"] == 8
    assert row["ERG_gap"] == 0
    assert row["detX_val"] / units == pytest.approx(math.exp(-2))
    assert row["detX_val_unrescaled"] == pytest.approx(math.exp(-2))


@pytest.mark.parametrize("alpha", [1.65, 2., 2.65])
def test_signed_gap_matches_prefix_geometric_means(alpha):
    # Independent reference: compare each prefix geometric mean to the scale.
    rng = np.random.default_rng(403)
    x = rng.lognormal(0., 1.5, size=96)
    ordered = sorted(x, reverse=True)
    onset = .7
    scale = onset * math.exp(1 / (alpha - 1))
    logs = list(map(math.log, ordered))
    rank = next(j for j in range(1, len(x)+1) if math.exp(math.fsum(logs[:j])/j) < scale)
    assert 2 <= rank < len(x)
    for expected_gap in (-1, 0, 1):
        row = sharp.sharp_mp_erg(rng.permutation(x), alpha, onset, rank - expected_gap)
        assert row["detX_num"] == row["num_ERG_spikes"] == rank
        assert row["ERG_gap"] == expected_gap
        assert row["detX_val"] == ordered[rank - 1]
        assert row["detX_val_unrescaled"] == pytest.approx(ordered[rank - 1] / scale)


def test_long_trace_with_ties_would_overflow_a_direct_determinant():
    # The product after 2048 modes is 2**2048. Rank 4096 is exactly neutral.
    x = np.repeat([2., .5], [2048, 2049])
    with np.errstate(over="raise", invalid="raise"):
        row = sharp.sharp_mp_erg(x, 2., 1 / math.e, 2048)
    assert row["num_ERG_spikes"] == 4097
    assert row["ERG_gap"] == 2049


def test_rank_boundary_and_first_eligible_prefix():
    # A mode exactly at the relative rank cutoff cannot create a crossing.
    cutoff = 1e-12
    at = sharp.sharp_mp_erg([1., cutoff, 0.], 2., 1 / math.e, 1)
    assert all(np.isnan(at[key]) for key in CROSSING)
    above = sharp.sharp_mp_erg([1., np.nextafter(cutoff, 1.), 0.], 2., 1 / math.e, 1)
    assert above["detX_num"] == 2
    assert above["ERG_gap"] == 1


@pytest.mark.parametrize("x,alpha,onset", [
    ([1.], 2., 1.),                   # A one-mode spectrum cannot cross.
    ([1., 1., 1.], 2., 1 / math.e),   # No strictly negative prefix.
    ([2., 1., .5], 2., 1 / math.e),   # Neutral only on the final mode.
    ([.5, .25], 2., 1 / math.e),      # Already negative on the first mode.
    ([2., 1.], 1.0001, 1.),           # g overflows, log(g) is still finite.
])
def test_no_crossing_preserves_valid_fit_diagnostics(x, alpha, onset):
    with np.errstate(over="raise", invalid="raise"):
        row = sharp.sharp_mp_erg(x, alpha, onset, 1)
    assert all(np.isnan(row[key]) for key in CROSSING)
    assert row["sharp_mp_erg_retained"] == 1
    assert row["sharp_mp_erg_log_scale"] == pytest.approx(math.log(onset) + 1/(alpha-1))


@pytest.mark.parametrize("x,k,omit", [
    ([], 1, 0), ([[5., 1.]], 1, 0), ([0., 0.], 1, 0),
    ([5., -1.], 1, 0), ([5., np.nan], 1, 0), ([np.inf, 1.], 1, 0),
    ([5., 1.], np.nan, 0), ([5., 1.], 1, -1), ([5., 1., 0.], 2, 1),
])
def test_bad_spectrum_or_infeasible_retained_rank_is_undefined(x, k, omit):
    row = sharp.sharp_mp_erg(x, 2., 1., k, omit_top=omit)
    assert all(np.isnan(row[key]) for key in CROSSING + DIAGNOSTICS)


def test_layer_dispatch_uses_fit_onset_and_posterior_count():
    layer = SimpleNamespace(
        evals=np.array([.125, .25, 4.]), alpha=3., xmin=.25,
        sharp_mp_tail_onset=math.exp(-.5), sharp_mp_omitted_top=1,
        num_pl_spikes=1, sharp_mp_count_above_onset=1, sharp_mp_top_k=3,
    )
    values = {}
    layer.add_column = values.__setitem__
    params = {**DEFAULT_PARAMS, PL_PACKAGE: "sharp_mp", PLOT: False}
    WeightWatcher().apply_detX(layer, params)
    assert values["sharp_mp_erg_log_scale"] == pytest.approx(0.)
    assert values["sharp_mp_erg_retained"] == 2
    assert values["detX_num"] == 3
    assert values["ERG_gap"] == 1


@pytest.mark.parametrize("options", [
    dict(sample=True), dict(xmin_max=1.), dict(fix_fingers="xmin_peak"), dict(fix_fingers="clip_xmax", xmax=-1),
    dict(fit_type="truncated_power_law"), dict(xmax=0), dict(xmax=True), dict(xmax=1.5),
])
def test_unsupported_fit_arguments_do_not_start_an_optimizer(options):
    with patch.object(sharp, "fit_sharp_mp") as fit, pytest.raises(ValueError):
        WeightWatcher().fit_powerlaw(np.arange(1., 33.), matrix_shape=(32, 64),
                                     pl_package="sharp_mp", plot=False, **options)
    fit.assert_not_called()


@pytest.mark.parametrize("flags", [dict(randomize=True), dict(traps=True, vectors=True)],
                         ids=["randomize", "traps-with-paired-vectors"])
def test_erg_uses_one_fit_and_leaves_model_and_legacy_results_intact(flags):
    # A dense matrix avoids a degenerate randomized control.
    rng = np.random.default_rng(403)
    w = rng.standard_normal((64, 128))
    w[:12] *= np.linspace(2., 6., 12)[:, None]
    model = torch.nn.Sequential(torch.nn.Linear(128, 64, bias=False))
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor(w))
    before = model[0].weight.detach().clone()
    watcher = WeightWatcher(model=model)
    opts = dict(plot=False, min_evals=12, svd_method="accurate", ERG=True)
    original = watcher.analyze(pl_package="ww", **opts)
    with patch.object(sharp, "fit_sharp_mp", wraps=sharp.fit_sharp_mp) as fit, \
            patch.object(np.random, "shuffle", np.random.RandomState(403).shuffle):
        row = watcher.analyze(pl_package="sharp_mp", detX=True, mp_fit=True, **flags, **opts).iloc[0]
        fit.assert_called_once()
    assert row.status == "success"
    assert row.num_traps == row.rand_num_spikes
    x = np.linalg.svd(before.numpy().astype(float), compute_uv=False)**2
    if flags.get("vectors"):
        assert row.num_vector_modes == len(x)
        assert row.num_tail_vector_modes == np.count_nonzero(x >= row.xmin)
    scale = row.xmin * math.exp(1 / (row.alpha - 1))
    prefix = np.cumsum(np.log(x/scale))
    rank = np.flatnonzero((prefix[:-1] >= 0) & (prefix[1:] < 0))[0] + 2
    assert row.num_ERG_spikes == rank
    assert row.ERG_gap == rank - row.num_pl_spikes
    assert torch.equal(before, model[0].weight)
    legacy = watcher.analyze(pl_package="ww", **opts)
    assert not any(col.startswith("sharp_mp_") for col in legacy)
    for key in ("alpha", "xmin", "num_pl_spikes") + CROSSING:
        np.testing.assert_allclose(original[key], legacy[key])
