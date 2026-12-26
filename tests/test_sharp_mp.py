"""Regression tests for the joint MP/Pareto survival-slope fit."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from weightwatcher import WeightWatcher
from weightwatcher.RMT_Util import detX_constraint
from weightwatcher.WW_sharp_mp import fit_sharp_mp, mp_table, selected_tail_ks, sharp_mp_erg


def mixture_fixture(alpha=2.3, onset=.9):
    # Deterministic quantiles of MP(q=.5, mean=1) and a Pareto tail;
    # labels are not used by the estimator.
    z, cdf = mp_table(.5)
    bulk = np.interp((np.arange(48) + .5) / 48, cdf, z)
    tail = onset * (1 - (np.arange(16) + .5) / 16) ** (-1 / (alpha - 1))
    return np.r_[bulk, tail]


class SharpMPTest(unittest.TestCase):
    def test_erg_first_negative_and_signed_gap(self):
        # The closest trace to zero is at 5, but the first negative is at 6.
        x = 8. * .5 ** np.arange(12)
        for scale in (1e-100, 1., 1e100):
            with self.subTest(scale=scale):
                y = np.r_[0., x[::-1] * scale, 1e-14 * scale]
                r = sharp_mp_erg(y, 2., 1.9 * scale / np.e, 3)
                self.assertEqual(r["detX_num"], 6)
                self.assertEqual(r["num_ERG_spikes"], 6)
                self.assertEqual(r["ERG_gap"], 3)
                self.assertAlmostEqual(r["detX_val"] / scale, .25)
                self.assertAlmostEqual(r["detX_val_unrescaled"], .25 / 1.9)
        self.assertEqual(sharp_mp_erg(x, 2., 1.9 / np.e, 8)["ERG_gap"], -2)
        # An exact zero is still in the nonnegative prefix.
        self.assertEqual(sharp_mp_erg([4., .25, .125], 3., np.exp(-.5), 2)["detX_num"], 3)

    def test_erg_missing_crossing_or_failed_fit(self):
        for alpha, onset, k in ((2., 10., 2), (2., .01, 2), (1., 1., 2),
                                (np.nan, 1., 2), (2., 0., 2), (-1., -1., -1),
                                (2., 1., 0)):
            with self.subTest(alpha=alpha, onset=onset, k=k):
                r = sharp_mp_erg([8., 6., 5., 4., 1e-14, 0.], alpha, onset, k)
                for key in ("detX_num", "num_ERG_spikes", "ERG_gap",
                            "detX_val", "detX_val_unrescaled"):
                    self.assertTrue(np.isnan(r[key]), key)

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

    @staticmethod
    def _model_fixture():
        x = mixture_fixture()
        model = torch.nn.Sequential(torch.nn.Linear(128, 64, bias=False, dtype=torch.float64))
        with torch.no_grad():
            model[0].weight.zero_()
            model[0].weight[:, :64].copy_(torch.diag(torch.from_numpy(np.sqrt(x))))
        watcher = WeightWatcher(model=model)
        defaults = dict(min_evals=12, plot=False, svd_method="accurate")
        return x, watcher, defaults

    def test_analyze_defaults_to_wwfit_and_slope_mp_is_opt_in(self):
        _, watcher, defaults = self._model_fixture()
        default = watcher.analyze(ERG=True, **defaults)
        explicit = watcher.analyze(pl_package="ww", ERG=True, **defaults)
        self.assertTrue(default.equals(explicit))
        self.assertTrue(np.isfinite(default.sigma.iloc[0]))
        self.assertNotIn("sharp_mp_q", default)
        result = watcher.analyze(pl_package="sharp_mp", ERG=True, **defaults)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.status.iloc[0], "success")
        self.assertAlmostEqual(result.alpha.iloc[0], 2.3, delta=.08)
        self.assertEqual(result.num_pl_spikes.iloc[0], result.sharp_mp_posterior_k.iloc[0])
        self.assertIn("ERG_gap", result.columns)
        self.assertTrue(np.isnan(result.sigma.iloc[0]))
        self.assertNotIn("ERG_gap", watcher.analyze(pl_package="sharp_mp", **defaults))

    def test_explicit_ww_preserves_mle_on_overlapping_bulk_and_tail(self):
        _, watcher, defaults = self._model_fixture()
        legacy = watcher.analyze(pl_package="ww", **defaults)
        self.assertNotIn("sharp_mp_q", legacy.columns)
        row = legacy.iloc[0]
        self.assertEqual(row.status, "success")
        # WeightWatcher 0.9.3's MLE selected 19 modes on this same fixture.
        self.assertEqual(row.num_pl_spikes, 19)
        np.testing.assert_allclose(
            [row.alpha, row.xmin, row.D, row.sigma],
            [3.28369758, 1.59280965, .05049747, .52391616], rtol=1e-5)

    def test_analyze_erg_and_detx_share_fitted_gauge(self):
        x, watcher, defaults = self._model_fixture()
        # Compare against an independent trace using the *fitted* onset.
        for omit in (0, 1, 2):
            with self.subTest(omit=omit):
                opts = dict(defaults, pl_package="sharp_mp", xmax=-omit or None)
                row = watcher.analyze(ERG=True, **opts).iloc[0]
                alias = watcher.analyze(detX=True, **opts).iloc[0]
                desc = np.sort(x)[::-1]
                g = row.xmin * np.exp(1 / (row.alpha - 1))
                trace = np.cumsum(np.log(desc / g))
                rank = np.flatnonzero((trace[:-1] >= 0) & (trace[1:] < 0))[0] + 2
                self.assertNotEqual(row.sharp_mp_count_above_onset, row.num_pl_spikes)
                self.assertEqual(row.sharp_mp_erg_retained, row.num_pl_spikes + omit)
                self.assertEqual(row.detX_num, rank)
                self.assertEqual(row.num_ERG_spikes, rank)
                self.assertEqual(row.ERG_gap, rank - row.num_pl_spikes - omit)
                self.assertEqual(alias.ERG_gap, row.ERG_gap)
                # Model extraction may round the input weights to float32.
                np.testing.assert_allclose(row.detX_val, desc[rank - 1], rtol=1e-6)
                self.assertAlmostEqual(row.detX_val_unrescaled, row.detX_val / g)

    def test_erg_plot_uses_fitted_scale_with_leading_omission(self):
        import matplotlib.pyplot as plt

        _, watcher, defaults = self._model_fixture()
        defaults.update(plot=True, savefig=False)
        with patch.object(plt, "show"), patch.object(plt, "axvline", wraps=plt.axvline) as lines:
            row = watcher.analyze(pl_package="sharp_mp", xmax=-1, ERG=True, **defaults).iloc[0]
        # The final two lines mark the ERG cutoff and Pareto onset.
        plotted = [call.args[0] for call in lines.call_args_list[-2:]]
        scale = row.xmin * np.exp(1 / (row.alpha - 1))
        np.testing.assert_allclose(plotted, np.log10([row.detX_val / scale, row.xmin / scale]))

    def test_explicit_mle_erg_keeps_frobenius_scale(self):
        x, watcher, defaults = self._model_fixture()
        old = watcher.analyze(pl_package="ww", ERG=True, **defaults).iloc[0]
        rank, idx = detX_constraint(np.sort(x))
        self.assertEqual(old.detX_num, rank)
        self.assertEqual(old.ERG_gap, rank - old.num_pl_spikes)
        np.testing.assert_allclose(old.detX_val, np.sort(x)[idx], rtol=1e-6)
        self.assertNotIn("sharp_mp_erg_log_scale", old)

    def test_failed_fit_has_no_erg_fallback(self):
        _, watcher, defaults = self._model_fixture()
        with torch.no_grad():
            watcher.model[0].weight[8:].mul_(1e-10)
        failed = watcher.analyze(pl_package="sharp_mp", ERG=True, **defaults).iloc[0]
        self.assertEqual(failed.status, "failed")
        self.assertTrue(np.isnan(failed.ERG_gap))
        self.assertTrue(np.isnan(failed.num_ERG_spikes))


if __name__ == "__main__":
    unittest.main()
