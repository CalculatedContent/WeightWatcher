"""Float64 forward-map precision regression for a real square spectrum."""
from pathlib import Path

import numpy as np
import pytest

from weightwatcher import WW_silverstein as ss


# Shakespeare Muon-control, seed 1340, step 547250, block 1 key (128x128).
# Source and derivation: https://github.com/CalculatedContent/rg_optimizers/tree/experiment/kq-atlas-093/experiments/kq_atlas/muon_l1k
SPECTRUM = Path(__file__).parent / "fixtures" / "muon_l1_k_spectrum.csv"
SEEDS = [
    (1.1527651866191844, .024776669994537922, 7.7059807429620095),
    (1.1528094023954047, .024779353296268763, 7.705984767622773),
]


@pytest.mark.parametrize("seed", SEEDS)
def test_muon_log_onset_derivative_is_resolved(seed):
    x = np.loadtxt(SPECTRUM, skiprows=1)
    alpha, fraction, scale = seed
    median = np.median(x)
    # The third local start adds 0.5 to the Slope-MP exponent. The
    # clipped onset ratio maps to log ratio 1e-6 inside the bound.
    p = np.array([alpha + .5, fraction, np.log(scale / median), 1e-6])
    def residual(q):
        r, _, _, _, valid = ss._evaluate(q, x / median, 1., np,
                                         objective="cdf")
        assert valid
        return r
    base = residual(p)
    def derivative(h):
        q = p.copy()
        q[-1] += h
        return (residual(q) - base) / (q[-1] - p[-1])
    small = derivative(3e-9)
    reference = derivative(3e-6)
    # The old 34 bisections had discrepancies of 8-17% in this test.
    # The larger step is a numerical reference, not an analytic derivative.
    assert np.linalg.norm(reference) > .1
    assert np.linalg.norm(small - reference) / np.linalg.norm(reference) < .01


@pytest.mark.parametrize("aspect", [.25, .5, 1.])
def test_float64_refinement_preserves_mp(aspect):
    from weightwatcher.WW_sharp_mp import mp_table
    x, ref = mp_table(aspect)
    z, cdf, valid = ss._forward(np.ones(41), np.full(41, 1/41),
                                aspect, np, refine_bulk=True)
    assert valid
    assert np.max(np.abs(np.interp(x, z, cdf) - ref)) < .001


def test_identifiable_population_still_recovers_exponent():
    tau, w = ss._population(np.array([2., .3, 0., np.log(1.5)]), np)
    z, F = ss.silverstein_cdf(tau, w, .5)
    x = np.interp((np.arange(128) + .5) / 128, F, z)
    r = ss.fit_silverstein(x, (128, 256))
    assert r["init_source"] == "sharp_mp"
    assert r["alpha"] == pytest.approx(2., abs=.01)
    assert not r["alpha_at_bound"]
    assert r["cdf_ks"] < .03
