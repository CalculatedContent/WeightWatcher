"""Regression tests for the opt-in joint MP/Pareto survival-slope fit."""
import unittest

import numpy as np
import torch

from weightwatcher import WeightWatcher
from weightwatcher.WW_sharp_mp import fit_sharp_mp, mp_table, selected_tail_ks


def mixture_fixture(alpha=2.3, onset=.9):
    # Deterministic quantiles of MP(q=.5, mean=1) and a Pareto tail;
    # labels are not used by the estimator.
    z, cdf = mp_table(.5)
    bulk = np.interp((np.arange(48) + .5) / 48, cdf, z)
    tail = onset * (1 - (np.arange(16) + .5) / 16) ** (-1 / (alpha - 1))
    return np.r_[bulk, tail]


class SharpMPTest(unittest.TestCase):
    def test_overlap_and_free_exponent(self):
        for alpha in (1.6, 2.3, 3.5):
            with self.subTest(alpha=alpha):
                x = mixture_fixture(alpha)
                row = fit_sharp_mp(x, (64, 128))
                self.assertTrue(row["converged"])
                self.assertAlmostEqual(row["alpha"], alpha, delta=.08)
                self.assertAlmostEqual(row["q"], .5, delta=.03)
                self.assertAlmostEqual(row["bulk_mean"], 1., delta=.03)
                self.assertAlmostEqual(row["tail_onset"], .9, delta=.03)
                self.assertNotEqual(row["posterior_k"], row["count_above_onset"])
                selected = np.sort(x)[::-1][row["posterior_indices"]]
                self.assertAlmostEqual(row["tail_ks"], selected_tail_ks(selected, row["alpha"]))

    def test_scale_order_and_orientation(self):
        x = mixture_fixture()
        a = fit_sharp_mp(x, (64, 128))
        b = fit_sharp_mp(7. * x[::-1], (128, 64))
        for key in ("alpha", "q", "tail_weight", "tail_ks"):
            self.assertAlmostEqual(a[key], b[key], delta=1e-4)
        for key in ("bulk_mean", "tail_onset"):
            self.assertAlmostEqual(7. * a[key], b[key], delta=1e-3)
        self.assertEqual(a["posterior_indices"], b["posterior_indices"])

    def test_explicit_leading_omission(self):
        x = mixture_fixture()
        a = fit_sharp_mp(x, (64, 128))
        b = fit_sharp_mp(np.r_[x, 1e6], (65, 128), omit_top=1)
        self.assertAlmostEqual(a["alpha"], b["alpha"], places=10)
        self.assertEqual(b["posterior_indices"], [j + 1 for j in a["posterior_indices"]])
        self.assertEqual(a["posterior_k"], b["posterior_k"])
        self.assertEqual(b["omitted_top"], 1)

    def test_invalid_or_incomplete_spectrum(self):
        for x, shape in ((np.arange(10.), (10, 20)),
                         (np.ones(64), (32, 128)),
                         (np.r_[np.ones(63), -1.], (64, 128)),
                         (np.r_[np.ones(63), np.nan], (64, 128)),
                         (np.zeros(64), (64, 128))):
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    fit_sharp_mp(x, shape)

    def test_fit_powerlaw_api(self):
        x = mixture_fixture()
        row = fit_sharp_mp(x, (64, 128))
        details = {}
        values = WeightWatcher().fit_powerlaw(
            x, plot=False, pl_package="sharp_mp", matrix_shape=(64, 128),
            sharp_mp_details=details)
        alpha, _, xmin, xmax, D, sigma, k, _, _, status, _ = values
        self.assertEqual(status, "success")
        self.assertAlmostEqual(alpha, row["alpha"])
        self.assertAlmostEqual(xmin, row["tail_onset"])
        self.assertAlmostEqual(xmax, x.max())
        self.assertAlmostEqual(D, row["tail_ks"])
        self.assertTrue(np.isnan(sigma))
        self.assertEqual(k, row["posterior_k"])
        self.assertEqual(details["sharp_mp_count_above_onset"], row["count_above_onset"])
        failed = WeightWatcher().fit_powerlaw(
            np.arange(1., 11.), plot=False, pl_package="sharp_mp",
            matrix_shape=(10, 20))
        self.assertEqual(failed[-2], "failed")
        with self.assertRaises(ValueError):
            WeightWatcher().fit_powerlaw(x, plot=False, pl_package="sharp_mp")
        with self.assertRaises(ValueError):
            WeightWatcher().fit_powerlaw(x, plot=False, pl_package="sharp_mp",
                                         matrix_shape=(64, 128), xmin=1.)

    def test_analyze_opt_in_and_unchanged_default(self):
        x = mixture_fixture()
        model = torch.nn.Sequential(torch.nn.Linear(128, 64, bias=False, dtype=torch.float64))
        with torch.no_grad():
            model[0].weight.zero_()
            model[0].weight[:, :64].copy_(torch.diag(torch.from_numpy(np.sqrt(x))))
        watcher = WeightWatcher(model=model)
        defaults = dict(min_evals=12, plot=False, svd_method="accurate")
        legacy = watcher.analyze(**defaults)
        explicit = watcher.analyze(pl_package="ww", **defaults)
        for column in ("alpha", "xmin", "D", "num_pl_spikes"):
            np.testing.assert_allclose(legacy[column], explicit[column])
        self.assertNotIn("sharp_mp_q", legacy.columns)
        result = watcher.analyze(pl_package="sharp_mp", ERG=True, **defaults)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.status.iloc[0], "success")
        self.assertAlmostEqual(result.alpha.iloc[0], 2.3, delta=.08)
        self.assertEqual(result.num_pl_spikes.iloc[0], result.sharp_mp_posterior_k.iloc[0])
        self.assertIn("ERG_gap", result.columns)
        self.assertTrue(np.isnan(result.sigma.iloc[0]))


if __name__ == "__main__":
    unittest.main()
