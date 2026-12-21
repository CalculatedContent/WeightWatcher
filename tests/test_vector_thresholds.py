"""Public API and numerical boundary tests for paired singular-vector entropy."""
from types import MappingProxyType
from unittest.mock import patch

import numpy as np
import pytest
import torch

from tests.test_singular_vectors import Layer, params
from weightwatcher import WeightWatcher
from weightwatcher import weightwatcher as implementation


def projection(rows=48, cols=96, seed=43):
    w = np.random.default_rng(seed).standard_normal((rows, cols)) / np.sqrt(max(rows, cols))
    i = np.arange(20)
    w[i, i] += (20 / (i + .5)) ** .48
    return w


def watcher_for(*matrices):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        layers = []
        for w in matrices:
            layer = torch.nn.Linear(w.shape[1], w.shape[0], bias=False)
            layer.weight.copy_(torch.from_numpy(w))
            layers.append(layer)
    return WeightWatcher(model=torch.nn.Sequential(*layers))


@pytest.mark.parametrize('backend', ['ww', 'sharp_mp', None],
                         ids=['mle', 'slope-mp', 'default'])
@pytest.mark.parametrize('method', ['accurate', 'fast'])
def test_mode_table_and_analysis_agree_without_changing_fit_or_erg(backend, method):
    watcher = watcher_for(projection())
    weights = watcher.model[0].weight.detach().clone()
    opts = dict(plot=False, svd_method=method)
    reference = watcher.analyze(ERG=True, pl_package=backend or 'sharp_mp', **opts).iloc[0]
    if backend is not None:
        opts['pl_package'] = backend
    thresholds = MappingProxyType({'u': 3.3, 'v': 3.6})
    modes = watcher.analyze_vectors(vector_entropy_thresholds=thresholds, **opts)
    row = watcher.analyze(vectors=True, ERG=True, vector_entropy_thresholds=thresholds, **opts).iloc[0]
    assert row.status == reference.status == 'success'
    assert row.num_vector_modes == len(modes) == 48
    assert row.num_bulk_vector_modes + row.num_tail_vector_modes == len(modes)
    assert modes.eigenvalue.is_monotonic_increasing
    np.testing.assert_allclose(modes.xmin, row.xmin, rtol=1e-4)
    for field in ('alpha', 'xmin', 'D', 'num_pl_spikes', 'num_ERG_spikes', 'ERG_gap'):
        np.testing.assert_allclose(row[field], reference[field], equal_nan=True)
    for side, limit in thresholds.items():
        assert row[f'{side}_entropy_threshold'] == limit
        flags = modes[f'{side}_vec_entropy'] > limit
        np.testing.assert_array_equal(modes[f'{side}_high_entropy'], flags)
        assert 0 < flags.sum() < len(flags)
        for region in ('all', 'bulk', 'tail'):
            subset = flags if region == 'all' else flags[modes.region == region]
            assert len(subset) > 0
            assert row[f'{region}_{side}_high_entropy_count'] == subset.sum()
            assert row[f'{region}_{side}_high_entropy_pct'] == pytest.approx(100 * subset.mean())
    assert torch.equal(watcher.model[0].weight, weights)


@pytest.mark.parametrize('side', ['u', 'v'])
def test_threshold_is_strict_and_only_requested_side_is_reported(side):
    watcher = watcher_for(projection())
    opts = dict(plot=False, fit_tail=False, svd_method='accurate')
    plain = watcher.analyze_vectors(**opts)
    assert not any('high_entropy' in col for col in plain)
    cutoff = plain[f'{side}_vec_entropy'].iloc[7]
    other = 'v' if side == 'u' else 'u'
    for boundary, expected in ((cutoff, False), (np.nextafter(cutoff, 0.), True)):
        data = watcher.analyze_vectors(vector_entropy_thresholds={side: boundary}, **opts)
        assert bool(data[f'{side}_high_entropy'].iloc[7]) == expected
        assert f'{other}_high_entropy' not in data
        assert data.region.eq('unclassified').all() and data.xmin.isna().all()


@pytest.mark.parametrize('bad', [True, 3., ['u'], {'U': 1}, {'left': .5}, {'u': True},
                                 {'u': -.01}, {'v': np.nan}, {'v': np.inf}, {'v': '3'},
                                 {'u': .5, 'v': None}, {'u': .5, 'v': -np.inf}])
@pytest.mark.parametrize('standalone', [True, False], ids=['mode-table', 'layer-analysis'])
def test_invalid_entropy_options_fail_before_decomposition(bad, standalone):
    watcher = watcher_for(projection())
    with patch.object(implementation, 'svd_reduced') as reduced, \
            patch.object(watcher, 'apply_esd') as esd:
        with pytest.raises(ValueError, match='vector_entropy_thresholds'):
            if standalone:
                watcher.analyze_vectors(plot=False, vector_entropy_thresholds=bad)
            else:
                watcher.analyze(plot=False, vectors=True, vector_entropy_thresholds=bad)
    reduced.assert_not_called()
    esd.assert_not_called()


@pytest.mark.parametrize('scale', [1e-10, 1., 1e10])
@pytest.mark.parametrize('match', [True, False], ids=['solver-roundoff', 'unrelated-reference'])
def test_cutoff_rank_matching_is_relative_to_spectral_units(scale, match):
    # A matching reference moves the top value onto the fitted cutoff.
    # An unrelated reference would incorrectly put the smaller mode there too.
    x = scale**2
    w = scale * np.diag([5., 3.])
    layer = Layer([w], xmin=(25. + 1e-8) * x)
    layer.evals = np.array([layer.xmin, 9. * x] if match else [36. * x, 30. * x])
    modes = WeightWatcher().apply_analyze_eigenvectors(layer, params())
    assert modes.region.tolist() == ['bulk', 'tail' if match else 'bulk']
    assert layer.num_tail_vector_modes == int(match)


@pytest.mark.parametrize('scale', [2.**-12, 2.**12, -4.])
def test_rescaling_weights_preserves_vector_flags_and_fit_regions(scale):
    w = projection()
    opts = dict(plot=False, svd_method='accurate', pl_package='sharp_mp',
                vector_entropy_thresholds={'u': 3.3, 'v': 3.6})
    x = watcher_for(w).analyze_vectors(**opts)
    y = watcher_for(scale * w).analyze_vectors(**opts)
    assert set(x.region) == {'bulk', 'tail'}
    np.testing.assert_allclose(y.eigenvalue, x.eigenvalue * scale**2, rtol=1e-6)
    np.testing.assert_allclose(y.xmin, x.xmin * scale**2, atol=0., rtol=1e-4)
    for col in ('region', 'u_high_entropy', 'v_high_entropy'):
        np.testing.assert_array_equal(x[col], y[col])
    for col in ('u_vec_entropy', 'v_vec_entropy', 'u_loc_ratio', 'v_loc_ratio'):
        np.testing.assert_allclose(x[col], y[col], atol=1e-9)


def test_pooled_convolution_normalization_and_one_reduced_svd_per_slice():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        model = torch.nn.Sequential(torch.nn.Conv2d(8, 12, (2, 3), bias=False))
    w = model[0].weight.detach().numpy().astype(float)
    watcher = WeightWatcher(model=model)
    with patch.object(implementation, 'svd_reduced', wraps=implementation.svd_reduced) as reduced, \
            patch.object(watcher, 'apply_powerlaw') as fit:
        rows = watcher.analyze_vectors(plot=False, fit_tail=False, svd_method='accurate')
    fit.assert_not_called()
    assert reduced.call_count == 6
    assert len(rows) == 6 * 8
    for i, j in np.ndindex(2, 3):
        actual = rows.loc[rows.matrix_id == i*3+j].sort_values('mode')
        singular_values = np.linalg.svd(w[:, :, i, j], compute_uv=False)
        # The pooled iterator counts the layer once. Only the legacy slice
        # iterator uses the number of kernel positions for conv2d_count.
        np.testing.assert_allclose(actual.singular_value, singular_values / np.sqrt(2), rtol=1e-6)
        np.testing.assert_allclose(actual.eigenvalue, singular_values**2 / 2, rtol=1e-6)
        assert actual.u_length.eq(12).all() and actual.v_length.eq(8).all()


def test_failed_middle_layer_keeps_overall_counts_without_inventing_a_tail():
    first = projection()
    middle = projection(48, 48)
    middle[8:] *= 1e-10
    watcher = watcher_for(first, middle, projection(48, 48))
    opts = dict(plot=False, pl_package='sharp_mp', svd_method='accurate',
                vector_entropy_thresholds={'v': 3.1})
    summary = watcher.analyze(vectors=True, ERG=True, **opts)
    assert summary.status.tolist() == ['success', 'failed', 'success']
    failed = summary.iloc[1]
    assert np.isfinite(failed.all_v_high_entropy_pct)
    assert np.isnan(failed.ERG_gap) and np.isnan(failed.num_tail_vector_modes)
    assert np.isnan(failed.tail_v_high_entropy_pct)
    data = watcher.analyze_vectors(layers=[int(failed.layer_id)], **opts)
    assert data.layer_id.unique().tolist() == [failed.layer_id]
    assert data.region.eq('unclassified').all()
    assert failed.all_v_high_entropy_count == data.v_high_entropy.sum()
    assert 'u_high_entropy' not in data


def test_posterior_count_and_onset_split_remain_distinct():
    from tests.test_sharp_mp import mixture_fixture
    x = mixture_fixture()
    w = np.pad(np.diag(np.sqrt(x)), ((0, 0), (0, 64)))
    opts = dict(plot=False, pl_package='sharp_mp', svd_method='accurate')
    row = watcher_for(w).analyze(vectors=True, ERG=True, xmax=-1, **opts).iloc[0]
    assert row.status == 'success'
    assert row.num_tail_vector_modes == np.count_nonzero(x >= row.xmin)
    assert row.num_tail_vector_modes != row.num_pl_spikes
    assert row.sharp_mp_erg_retained == row.num_pl_spikes + 1
    assert row.ERG_gap == row.num_ERG_spikes - row.sharp_mp_erg_retained
