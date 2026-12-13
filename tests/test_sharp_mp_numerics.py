"""CPU regression tests for the Sharp MP distribution and fit diagnostics."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad
import torch

from weightwatcher import WeightWatcher
from weightwatcher.WW_sharp_mp import (
    fit_sharp_mp, mixture_density, mp_values, selected_tail_ks, tail_values,
)


class DistributionTest(unittest.TestCase):
    def test_square_hard_edge_matches_exact_cdf(self):
        # At q=1 the substitution x=4*mu*sin(theta)**2 gives a closed form.
        mu = 3.5
        theta = np.r_[0., 1e-8, 1e-5, np.linspace(.001, np.pi / 2, 256)]
        x = 4 * mu * np.sin(theta)**2
        with np.errstate(divide="raise", invalid="raise"):
            cdf, density = mp_values(x, 1., mu)
        np.testing.assert_allclose(cdf, (2*theta + np.sin(2*theta))/np.pi, atol=1e-6)
        self.assertTrue(np.all(np.diff(cdf) > 0))
        np.testing.assert_allclose(density[1:-1], 1/(2*np.pi*mu*np.tan(theta[1:-1])))

    def test_rectangular_support_and_mixture_masses(self):
        # q=1/4, mu=4 gives support [1,9] in eigenvalue units.
        row = dict(q=.25, bulk_mean=4., alpha=3., tail_onset=2., tail_weight=.25)
        x = np.array([0., 1., 4., 9., 16.])
        cdf, density = mp_values(x, row["q"], row["bulk_mean"])
        np.testing.assert_array_equal(cdf[[0, 1, 3, 4]], [0., 0., 1., 1.])
        np.testing.assert_allclose(density, [0., 0., np.sqrt(15)/(8*np.pi), 0., 0.])
        bulk_mass = quad(lambda z: mixture_density(z, row)[0], 1., 9.)[0]
        tail_mass = quad(lambda z: mixture_density(z, row)[1], 2., np.inf)[0]
        np.testing.assert_allclose([bulk_mass, tail_mass], [.75, .25])

    def test_sharp_onset_includes_endpoint(self):
        x = np.array([np.nextafter(2., 0.), 2., 4., 8.])
        cdf, density = tail_values(x, "sharp", 3., 2., 1.)
        np.testing.assert_allclose(cdf, [0., 0., .75, .9375])
        np.testing.assert_allclose(density, [0., 1., .125, 1/64])

    def test_conditional_ks_both_sides_and_ties(self):
        # Only one minimum is removed. The two examples maximize opposite
        # sides of the empirical jump, respectively.
        for scale in (1e-80, 1., 1e80):
            with self.subTest(scale=scale):
                self.assertAlmostEqual(selected_tail_ks(scale*np.array([4., 1., 2.]), 3.), .75)
                self.assertAlmostEqual(selected_tail_ks(scale*np.array([1., 2., 1., 1.]), 2.), 2/3)

    def test_undefined_conditional_ks(self):
        for x, alpha in (([], 2.), ([2.], 2.), ([0., 1.], 2.), ([1., 2.], 1.),
                         ([1., 2.], np.inf), ([1., 2.], np.nan)):
            with self.subTest(x=x, alpha=alpha):
                self.assertTrue(np.isnan(selected_tail_ks(x, alpha)))


class DiagnosticTest(unittest.TestCase):
    # Fixed parameters isolate the diagnostics from optimizer variability.
    # The retained eigenvalues have median 1, so fitted scales need no conversion.
    x = np.array([.25, .3125, .4, .5, .6, .75, .89, 1., 1.3, 1.5, 1.75, 2., 2.5, 3., 5.])

    def fixed_fit(self, alpha=4.):
        solution = SimpleNamespace(x=[0., .25, alpha, np.log(.5), .25], cost=0., success=True)
        with patch("weightwatcher.WW_sharp_mp.least_squares", return_value=solution):
            # Even very large omitted values must not set the numerical cutoff.
            return fit_sharp_mp(np.r_[self.x, 1e20, 2e20], (17, 64), omit_top=np.int64(2))

    def test_noncontiguous_selection_in_original_descending_coordinates(self):
        row = self.fixed_fit()
        # The modes at .5 and .6 belong to the tail even though a band of
        # larger eigenvalues belongs to the bulk.
        self.assertEqual(row["posterior_indices"], [2, 3, 4, 12, 13])
        self.assertEqual(row["posterior_k"], 5)
        self.assertEqual(row["k"], 3)
        self.assertEqual(row["count_above_onset"], 12)
        self.assertEqual(row["xmax"], 5.)
        # Max KS discrepancy immediately before 2.5, conditional on .5.
        self.assertAlmostEqual(row["tail_ks"], 1 - (.5/2.5)**3 - .25)

    @staticmethod
    def bulk_density(x):
        return np.sqrt(np.maximum(0., (2.25-x)*(x-.25))) / (.5*np.pi*x)

    def test_bulk_and_posterior_diagnostics(self):
        row = self.fixed_fit()
        x = self.x
        bulk = .75 * self.bulk_density(x)
        tail = np.where(x >= .5, .25 * 6 * (.5/x)**4, 0.)
        # At the lower support endpoint both densities vanish.
        post = np.divide(tail, bulk+tail, out=np.zeros_like(x), where=(bulk+tail) > 0)
        self.assertAlmostEqual(row["expected_tail_count"], post.sum())
        self.assertAlmostEqual(row["overlap"], np.mean(1 - np.abs(2*post - 1)))
        self.assertAlmostEqual(row["bulk_mean_ratio"], np.average(x, weights=1-post))
        weights = (1-post) / (1-post).sum()
        empirical = np.cumsum(weights) - weights/2
        expected = self.bulk_cdf()
        self.assertAlmostEqual(row["bulk_weighted_ks"], max(abs(empirical-expected)), delta=3e-6)

    def bulk_cdf(self):
        # Integrate independently of the production lookup table.
        return np.array([quad(self.bulk_density, .25, min(y, 2.25))[0] for y in self.x])

    def test_cdf_and_survival_slope_errors(self):
        row = self.fixed_fit()
        x = self.x
        cdf = .75*self.bulk_cdf() + .25*(1 - (.5/np.maximum(x, .5))**3)
        empirical = (np.arange(len(x)) + .5) / len(x)
        log_error = np.log((1-cdf)/(1-empirical))
        # For 15 retained observations the two slope windows span 3 and 4 ranks.
        slopes = np.concatenate([
            (log_error[w:] - log_error[:-w]) / np.maximum(.12, np.log(x[w:]/x[:-w]))
            for w in (3, 4)
        ])
        self.assertAlmostEqual(row["cdf_rmse"], np.sqrt(np.mean((cdf-empirical)**2)), delta=3e-6)
        self.assertAlmostEqual(row["slope_rmse"], np.sqrt(np.mean(slopes**2)), delta=3e-6)
        # Soft L1 score includes three zero anchor penalties in free-scale mode.
        residuals = np.r_[4*(cdf-empirical), np.zeros(3), slopes/4,
                          .15*log_error[empirical >= .5]]
        score = np.mean(np.hypot(.5, residuals) - .5)
        self.assertAlmostEqual(row["score"], score, delta=3e-6)

    def test_exponent_bound_flag_is_two_sided(self):
        for alpha, at_bound in ((1.02, True), (1.5, False), (2., False), (6.5, True)):
            with self.subTest(alpha=alpha):
                self.assertEqual(self.fixed_fit(alpha)["alpha_at_bound"], at_bound)


class SpectrumTest(unittest.TestCase):
    def test_strict_relative_rank_cutoff_after_omission(self):
        x = np.r_[1e20, 1., np.linspace(.2, .9, 10), 1e-12, 0.]
        with self.assertRaisesRegex(ValueError, "12 positive"):
            fit_sharp_mp(x, (14, 40), omit_top=1)
        x[-2] = np.nextafter(1e-12, 1.)
        # Exactly twelve effective modes suffice to attempt the optimization.
        row = fit_sharp_mp(x, (14, 40), omit_top=1)
        self.assertTrue(np.isfinite(row["score"]))

    def test_omit_top_requires_a_valid_integer_count(self):
        for count in (True, np.bool_(False), -1, 1., 2.5, "1", 24, 25):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "omit_top"):
                fit_sharp_mp(np.ones(24), (24, 32), omit_top=count)

    def test_matrix_dimensions_and_esd_shape(self):
        for shape in (None, (), (16,), (16, 16, 1), (16., 32), (16, 0), (16, -2)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                fit_sharp_mp(np.ones(16), shape)
        with self.assertRaises(ValueError):
            fit_sharp_mp(np.ones((16, 1)), (16, 32))

    @staticmethod
    def projection(shape):
        # Dense Gaussian weights plus a decaying rank-20 signal.
        w = np.random.default_rng(43).standard_normal(shape) / np.sqrt(max(shape))
        i = np.arange(20)
        w[i, i] += (20/(i+.5))**.48
        return w

    def test_dimensionless_diagnostics_survive_extreme_unit_changes(self):
        shape = (96, 192)
        x = np.linalg.svd(self.projection(shape), compute_uv=False)**2
        ref = fit_sharp_mp(x, shape)
        for factor in (2.**-240, 2.**240):
            with self.subTest(factor=factor):
                y = np.random.default_rng(17).permutation(factor*x)
                y.flags.writeable = False
                row = fit_sharp_mp(y, shape)
                for key in ("score", "bulk_mean_ratio", "bulk_weighted_ks", "overlap",
                            "expected_tail_count", "cdf_rmse", "slope_rmse"):
                    self.assertAlmostEqual(row[key], ref[key], msg=key)

    def test_analyze_keeps_success_and_failure_diagnostics_local_to_each_layer(self):
        layers = []
        for shape in ((96, 384), (96, 96), (96, 96)):
            w = self.projection(shape)
            if len(layers) == 1:
                w[8:] *= 1e-10
            with torch.random.fork_rng(devices=[]):
                layer = torch.nn.Linear(shape[1], shape[0], bias=False, dtype=torch.float64)
            with torch.no_grad():
                layer.weight.copy_(torch.from_numpy(w))
            layers.append(layer)
        watcher = WeightWatcher(model=torch.nn.Sequential(*layers))
        df = watcher.analyze(pl_package="sharp_mp", min_evals=12, svd_method="accurate",
                             plot=False, xmax=-2)
        self.assertEqual(df.status.tolist(), ["success", "failed", "success"])
        self.assertEqual(df.sharp_mp_omitted_top.tolist(), [2, 2, 2])
        self.assertEqual(df.sharp_mp_converged.tolist(), [True, False, True])
        failed = df.iloc[1]
        self.assertIn("12 positive", failed.sharp_mp_error)
        self.assertTrue(np.isnan(failed.sharp_mp_candidate_alpha))
        self.assertEqual(failed.sharp_mp_posterior_k, -1)
        for i in (0, 2):
            row = df.iloc[i]
            self.assertEqual(row.sharp_mp_error, "")
            self.assertEqual(row.sharp_mp_candidate_alpha, row.alpha)
            self.assertEqual(row.sharp_mp_tail_onset, row.xmin)
            self.assertLess(row.sharp_mp_cdf_rmse, .05)
            self.assertGreater(row.sharp_mp_top_k, 0)
            self.assertLessEqual(row.sharp_mp_top_k, row.num_pl_spikes)
        self.assertLess(df.iloc[0].sharp_mp_q, .4)
        self.assertGreater(df.iloc[2].sharp_mp_q, .8)


if __name__ == "__main__":
    unittest.main()
