"""Estimator selection at the public API boundary, including raw spectra."""
import inspect
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import weightwatcher as ww
from weightwatcher.WW_powerlaw import WWFit
from weightwatcher.WW_sharp_mp import fit_sharp_mp


class TestEstimatorDefaults(unittest.TestCase):
    def test_public_defaults_are_consistent(self):
        self.assertEqual(ww.DEFAULT_POWERLAW_PACKAGE, "ww")
        self.assertEqual(ww.DEFAULT_PARAMS[ww.PL_PACKAGE], "ww")
        for entry in (ww.WeightWatcher.analyze, ww.WeightWatcher.analyze_vectors,
                      ww.WeightWatcher.fit_powerlaw):
            with self.subTest(method=entry.__name__):
                self.assertEqual(inspect.signature(entry).parameters["pl_package"].default,
                                 "ww")

    def test_direct_fit_on_muon_key_spectrum(self):
        # A real 128x128 Shakespeare key matrix. Compare both public paths
        # with their own estimator without assuming the same tail cutoff.
        path = Path(__file__).parent / "fixtures" / "muon_l1_k_spectrum.csv"
        x = np.loadtxt(path, skiprows=1)
        watcher = ww.WeightWatcher()
        mle = watcher.fit_powerlaw(x.copy(), pl_package="ww", plot=False)
        reference = WWFit(x.copy())
        self.assertEqual(mle[-2], "success")
        np.testing.assert_allclose([mle[0], mle[2], mle[4], mle[5]],
                                   [reference.alpha, reference.xmin, reference.D, reference.sigma])
        self.assertEqual(mle[6], np.count_nonzero(x >= reference.xmin))

        shape = (128, 128)
        slope = fit_sharp_mp(x, shape)
        for options in ({}, {"matrix_shape": shape}):
            with self.subTest(options=options):
                self.assertEqual(watcher.fit_powerlaw(x.copy(), plot=False, **options), mle)
        diagnostics = {}
        result = watcher.fit_powerlaw(x, plot=False, matrix_shape=shape,
                                      sharp_mp_details=diagnostics, pl_package="sharp_mp")
        self.assertEqual(result[-2], "success", diagnostics["sharp_mp_error"])
        np.testing.assert_allclose([result[0], result[2], result[4]],
                                   [slope["alpha"], slope["tail_onset"], slope["tail_ks"]])
        self.assertEqual(result[6], slope["posterior_k"])
        self.assertTrue(np.isnan(result[5]))
        self.assertTrue(diagnostics["sharp_mp_converged"])

    def test_missing_shape_or_short_spectrum_never_silently_changes_estimator(self):
        watcher = ww.WeightWatcher()
        x = np.geomspace(1., 10., 10)
        with patch("weightwatcher.WW_powerlaw.WWFit") as mle:
            with self.assertRaisesRegex(ValueError, "matrix_shape"):
                watcher.fit_powerlaw(x, plot=False, pl_package="sharp_mp")
            diagnostics = {}
            failed = watcher.fit_powerlaw(x, matrix_shape=(10, 32), plot=False,
                                          sharp_mp_details=diagnostics, pl_package="sharp_mp")
            self.assertEqual(failed[-2], "failed")
            self.assertEqual(failed[0], -1)
            self.assertIn("12 positive modes", diagnostics["sharp_mp_error"])
            mle.assert_not_called()
        legacy = watcher.fit_powerlaw(x, pl_package="ww", plot=False)
        self.assertEqual(watcher.fit_powerlaw(x, plot=False), legacy)
        self.assertEqual(legacy[-2], "success")
        self.assertGreater(legacy[0], 1.)
