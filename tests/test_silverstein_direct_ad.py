"""Numerical and policy checks for the direct Silverstein AD solver."""
import unittest
from unittest.mock import patch

import numpy as np

from weightwatcher import WW_silverstein as ss, WW_silverstein_ad as ad


def sample():
    """Use the independent bisection implementation to construct the sample."""
    tau = np.r_[1., 3.*np.exp(ss._LOG_QUANTILES / 1.5)]
    z, F, valid = ss._forward(tau, np.r_[.75, .25*ss._MASSES], .5, np,
                             refine_bulk=True, bulk_points=2048, active_only=True)
    assert valid
    return np.interp((np.arange(65)+.5)/65, F, z)


class TestDirectAD(unittest.TestCase):
    def test_ad_identity_including_clips_and_midpoints(self):
        q = (np.arange(100)+.5)/100
        for p in (q, q+1e-13, np.linspace(0, 1, len(q)), q**3):
            residual, slope = ad._ad_residual(p, q)
            self.assertAlmostEqual(residual @ residual + ss._full_ad(q),
                                   ss._full_ad(p), places=11)
            self.assertTrue(np.all(np.isfinite(slope)))
        p = np.linspace(0, 1, len(q))
        self.assertTrue((ad._ad_residual(p, q)[1][[0, -1]] == 0).all())

    def test_forward_against_bisection(self):
        x = np.geomspace(1e-4, 1e4, 123)
        for c, alpha in ((1., 1.10), (.25, 2.2), (.025, 6.5)):
            tau = np.r_[1., 2.*np.exp(ss._LOG_QUANTILES / (alpha-1))]
            w = np.r_[.75, .25*ss._MASSES]
            for dense in (256, 2048):
                z, F, valid = ss._forward(tau, w, c, np, refine_bulk=True,
                                         bulk_points=dense, active_only=True)
                self.assertTrue(valid)
                expected = np.interp(x, z, F, left=0., right=1.)
                p, _ = ad._evaluate([alpha, .25, 0., np.log(2.)], x, c, dense)
                np.testing.assert_allclose(p, expected, rtol=0., atol=1e-9)

    def test_moving_knot_jacobian(self):
        x = np.geomspace(.8, 3., 41)
        for c, a, f, r in ((.063, 1.56, .2, 1.26), (.25, 2.25, .4, 1.5),
                           (.70, 3.21, .3, 1.02), (1., 2.22, .74, 1.34)):
            v = np.array([a, f, -.0321, np.log(r)])
            p, J = ad._evaluate(v, x, c)
            q = (np.arange(len(x))+.5)/len(x)
            def both(u):
                probs = ad._evaluate(u, x, c)[0]
                return np.r_[probs, ad._ad_residual(probs, q)[0]]
            approx = np.column_stack([(both(v+d) - both(v-d))/2e-6
                                      for d in 1e-6*np.eye(4)])
            exact = np.vstack((J, J*ad._ad_residual(p, q)[1][:, None]))
            np.testing.assert_allclose(exact, approx, rtol=0., atol=1e-6)

    def test_dense_selection_and_parameter_units(self):
        x = sample()
        seed = dict(alpha=2.4, fraction=.27, scale=1., onset_ratio=3.)
        scores = []
        def record(*args):
            result = score(*args)
            scores.append(result[0])
            return result
        score = ad._score
        with patch.object(ad, "_score", record):
            fit = ss.fit_silverstein(x, (65, 130), objective="ad", init=seed)
        self.assertEqual(fit["n_starts"], 9)
        self.assertGreater(fit["n_valid_starts"], 1)
        self.assertAlmostEqual(fit["ad"], min(scores[:-1]), places=12)
        self.assertAlmostEqual(fit["ad"], ss._full_ad(np.interp(x, fit["cdf_x"], fit["cdf"])))
        self.assertLess(abs(fit["alpha"]-2.5), .10)
        self.assertEqual(fit["fit_backend"], "cpu")

    def test_fixed_alpha_and_penalty(self):
        x = sample()
        seed = dict(alpha=2.5, fraction=.25, scale=1., onset_ratio=3., local_search=False)
        fit = ss.fit_silverstein(x, (130, 65), objective="ad", init=seed,
                                 fix_alpha=True, onset_l2=1.e-6)
        self.assertEqual(fit["alpha"], 2.5)
        self.assertEqual(fit["n_starts"], 1)
        self.assertAlmostEqual(fit["cost"], fit["ad"]/2 + fit["penalty_cost"])
        self.assertGreater(fit["penalty_cost"], 0.)

    def test_grid_and_fine_grid(self):
        x = sample()
        init = (2.4, .25, 1., 3.)
        with patch.object(ss, "_full_ad_seed", return_value=(init, {})):
            coarse = ss.fit_silverstein(x, (65, 130), objective="ad", init="grid_only")
            fine = ss.fit_silverstein(x, (65, 130), objective="ad", init="full_ad_fine")
        self.assertEqual(coarse["nfev"], 0)
        self.assertAlmostEqual(coarse["alpha"], 2.4)
        self.assertGreater(fine["nfev"], 0)
        self.assertLess(fine["fine_grid_ad"], coarse["ad"])
        self.assertAlmostEqual(fine["alpha_center"], 2.5)

    def test_reject_unresolved_winner(self):
        x = sample()
        for seed in ((6.5, .25, 1., 3.), (2.5, .001, 1., 3.)):
            with patch.object(ss, "_full_ad_seed", return_value=(seed, {})):
                with self.assertRaises(ss.NoValidStarts) as exc:
                    ss.fit_silverstein(x, (65, 130), objective="ad", init="grid_only")
            diag = exc.exception.diagnostics
            self.assertEqual(diag["n_starts"], 1)
            self.assertEqual(bool(diag.get("alpha_at_bound")), seed[0] == 6.5)
