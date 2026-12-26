"""Check the public fit dictionaries and the per-layer DataFrame independently."""
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from weightwatcher import WeightWatcher
from weightwatcher.WW_sharp_mp import mp_table
from tests.test_joint_fit_backends import population_fixture


# Require the known fields even if a regression drops a key from both interfaces.
# Also compare any new diagnostics the fitter supplies in the future.
FIELDS = {
    "sharp_mp": """
        converged error candidate_alpha alpha_at_bound q bulk_mean tail_weight
        tail_onset bulk_ks cdf_rmse slope_rmse score overlap count_above_onset
        posterior_k top_k omitted_top
    """,
    "silverstein": """
        converged error objective alpha_fixed onset_l2 penalty_cost data_cost
        init_source init_raw init_clipped alpha_init fraction_init scale_init
        onset_ratio_init alpha_center fraction_center scale_center onset_ratio_center
        tail_ks tail_count cost n_starts n_valid_starts alpha_spread population_alpha
        alpha_at_bound population_scale population_onset population_fraction
        population_k empirical_cutoff q cdf_ks cdf_rmse score omitted_top original_rank
        fit_rank excluded_modes resolution_cutoff rank_deficient energy_effective_rank
        energy_rank99 rank_collapse
    """,
}


def model_for(package):
    """Pair a real, successful fit with a deficient second layer to catch stale rows."""
    torch = pytest.importorskip("torch")
    if package == "sharp_mp":
        z, cdf = mp_table(.25)
        bulk = np.interp((np.arange(18) + .5) / 18, cdf, z)
        # The first omission clears the default alpha-drop threshold.
        x = np.r_[bulk, bulk[-1] * np.linspace(1.01, 1.25, 6)]
        n = 4 * len(x)
    else:
        x = population_fixture()
        n = 2 * len(x)
    m = len(x)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        first = torch.nn.Linear(n, m, bias=False, dtype=torch.float64)
        first.weight.zero_()
        first.weight[:, :m].copy_(torch.diag(torch.from_numpy(np.sqrt(x))))
        second = torch.nn.Linear(m, m, bias=False, dtype=torch.float64)
        second.weight.zero_()
        second.weight[:8, :8].copy_(torch.eye(8))
    return torch.nn.Sequential(first, second)


@pytest.mark.parametrize("package", ["sharp_mp", "silverstein"])
@pytest.mark.parametrize("mode", [False, True, "clip_xmax"])
def test_direct_diagnostics_reach_each_details_row(package, mode):
    model = model_for(package)
    options = dict(pl_package=package, plot=False, savefig=False, fix_fingers=mode, max_fingers=1)
    if package == "silverstein":
        options["silverstein_init"] = dict(alpha=2.4, fraction=.3, scale=1.,
                                           onset_ratio=1.5, local_search=False)
    required = {f"{package}_{suffix}" for suffix in FIELDS[package].split()}
    required.update(("pl_backend_used", "pl_fit_precision"))

    # Record the actual spectra after framework conversion. Recomputing the
    # SVD on the original tensor can introduce unrelated rounding differences.
    watcher = WeightWatcher(model=model)
    with patch.object(watcher, "fit_powerlaw", wraps=watcher.fit_powerlaw) as calls:
        details = watcher.analyze(min_evals=12, svd_method="accurate", **options)
    assert calls.call_count == len(model)
    pd.testing.assert_frame_equal(watcher.get_details(), details)
    assert details.columns.is_unique and details.layer_id.is_unique
    assert details.status.tolist() == ["success", "failed"]
    # Direct Silverstein calls retain their historical keys, while analyze
    # reports these full-spectrum properties once for every method.
    shared = {f"silverstein_{key}": key for key in ("original_rank", "rank_deficient",
              "energy_effective_rank", "energy_rank99", "rank_collapse")}
    assert {shared.get(key, key) for key in required} <= set(details.columns)
    assert not set(shared).intersection(details)
    other = "silverstein" if package == "sharp_mp" else "sharp_mp"
    assert not any(name.startswith(other + "_") for name in details.columns)
    assert ("num_fingers" in details) == ("raw_alpha" in details) == bool(mode)

    for index, call in enumerate(calls.call_args_list):
        # Fit the same spectrum independently, with a fresh diagnostics dict.
        diagnostics = {}
        result = WeightWatcher().fit_powerlaw(
            call.args[0].copy(), matrix_shape=tuple(model[index].weight.shape),
            **{f"{package}_details": diagnostics}, **options)
        assert len(result) == 11
        assert required <= diagnostics.keys()
        row = details.iloc[index]
        assert row.status == result[9] and row.warning == result[10]
        for key, value in diagnostics.items():
            np.testing.assert_equal(row[shared.get(key, key)], value, err_msg=f"layer {index}: {key}")
        for key, pos in (("alpha", 0), ("xmin", 2), ("xmax", 3), ("D", 4),
                         ("sigma", 5), ("num_pl_spikes", 6)):
            np.testing.assert_equal(row[key], result[pos], err_msg=f"layer {index}: {key}")
        if mode:
            assert row.num_fingers == result[7] == row[f"{package}_omitted_top"]
            assert row.raw_alpha == result[8]

    assert np.isfinite(details.loc[0, f"{package}_score"])
    assert np.isnan(details.loc[1, f"{package}_score"])
    assert details.loc[1, f"{package}_error"]
    if package == "sharp_mp" and mode:
        assert details.loc[0, "num_fingers"] == 1
