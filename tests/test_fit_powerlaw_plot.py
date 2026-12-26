import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

import weightwatcher as ww
from weightwatcher.constants import (
    POWER_LAW,
    POWERLAW_PACKAGE,
    SUCCESS,
    TRUNCATED_POWER_LAW,
    WW_POWERLAW_PACKAGE,
)


def _heavy_tailed_evals(seed=0):
    rng = np.random.default_rng(seed)
    W = rng.standard_t(3, size=(500, 1000)) / np.sqrt(1000)
    return np.linalg.svd(W, compute_uv=False) ** 2


@pytest.mark.parametrize(
    "fit_type, pl_package",
    [
        (POWER_LAW, POWERLAW_PACKAGE),
        (TRUNCATED_POWER_LAW, POWERLAW_PACKAGE),
        (TRUNCATED_POWER_LAW, WW_POWERLAW_PACKAGE),
    ],
)
def test_fit_powerlaw_plot_with_unset_xmax(fit_type, pl_package):
    """Plotting must not fail when the fit has no xmax (issue #294)."""
    watcher = ww.WeightWatcher()
    result = watcher.fit_powerlaw(
        _heavy_tailed_evals(),
        plot=True,
        savefig=False,
        fit_type=fit_type,
        pl_package=pl_package,
    )
    status = result[-2]
    assert status == SUCCESS
