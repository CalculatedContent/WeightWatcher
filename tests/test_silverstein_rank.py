import numpy as np
import pytest

from weightwatcher import WeightWatcher, WW_silverstein as ss


def test_threshold_omission_scale_and_no_mutation():
    x = np.array([1e9, 1., 0., 1e-12, 2e-12, .5])
    original = x.copy()
    for scale in [1., 1024.]:
        y, d = ss._rank_profile(x * scale, 1)
        np.testing.assert_array_equal(y, np.array([2e-12, .5, 1.]) * scale)
        assert d['fit_rank'] == 3 and d['excluded_modes'] == 2
        assert d['original_rank'] == 6 and d['energy_rank99'] == 1
    np.testing.assert_array_equal(x, original)


def test_deficiency_and_collapse_are_independent():
    _, d = ss._rank_profile(np.r_[0., np.ones(99)])
    assert d['rank_deficient'] and not d['rank_collapse']
    assert d['energy_effective_rank'] == pytest.approx(99)
    _, d = ss._rank_profile(np.r_[1., np.full(99, 1e-7)])
    assert d['rank_collapse'] and not d['rank_deficient']
    assert d['energy_rank99'] == 1


def test_rank_diagnostics_survive_insufficient_modes():
    details = {}
    r = WeightWatcher().fit_powerlaw(np.r_[np.zeros(100), np.arange(1., 20.)],
        matrix_shape=(119, 128), plot=False, pl_package='silverstein',
        silverstein_details=details)
    assert r[-2] == 'failed'
    assert details['silverstein_fit_rank'] == 19
    assert details['silverstein_excluded_modes'] == 100
    assert '20 positive' in details['silverstein_error']


def test_resolved_fit_matches_direct_reduced_problem():
    tau, w = ss._population(np.array([2., .3, np.log(2.), np.log(1.5)]), np)
    z, F = ss.silverstein_cdf(tau, w, .5)
    x = np.interp((np.arange(128) + .5) / 128, F, z)
    opts = dict(local_search=False)
    ref = ss.fit_silverstein(x, (128, 256), init=opts, fix_alpha=True)
    details = {}
    fit = WeightWatcher().fit_powerlaw(np.r_[0., x, x.max()*1e-14],
        matrix_shape=(256, 130), plot=False, pl_package='silverstein',
        silverstein_details=details, silverstein_init=opts, silverstein_fix_alpha=True)
    assert fit[-2] == 'success'
    assert fit[0] == ref['alpha'] and fit[6] == ref['k']
    assert details['silverstein_q'] == .5
    assert details['silverstein_cdf_ks'] == ref['cdf_ks']
    assert details['silverstein_fit_rank'] == 128
    assert details['silverstein_excluded_modes'] == 2
    assert details['silverstein_rank_deficient']
