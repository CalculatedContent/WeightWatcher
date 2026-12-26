import io
import numbers

# for powerlaw warnings
import warnings
from contextlib import redirect_stdout, redirect_stderr

# remove warnings from powerlaw unless testing
import sys
if not sys.warnoptions:
    warnings.simplefilter("ignore")

import powerlaw
import numpy as np

from .constants import *

supported_distributions = {
    'power_law':                powerlaw.Power_Law,
    'lognormal':                powerlaw.Lognormal,
    'exponential':              powerlaw.Exponential,
    'truncated_power_law':      powerlaw.Truncated_Power_Law,
    'stretched_exponential':    powerlaw.Stretched_Exponential,
    'lognormal_positive':       powerlaw.Lognormal_Positive,
}

SMALL_N_CUTOFF = 20

import logging
logger = logging.getLogger(WW_NAME) 


class WWFit(object):
    def __init__(self, data, xmin=None, xmax=None, distribution=POWER_LAW):
        assert distribution in [POWER_LAW], distribution
        super(WWFit, self).__init__()

        data = np.asarray(np.sort(data), dtype=np.float64)
        def find_limit(data, x, default):
            if x is None: return default
            return np.argmin(np.abs(data - x))
        self.i_min = find_limit(data, xmin, 0)
        self.i_max = find_limit(data, xmax, len(data) - 1)
        self.xmin = data[self.i_min]
        self.xmax = data[self.i_max]

        self.data = data[self.i_min:self.i_max+1]
        self.N = len(self.data)
        self.xmins = self.data[:-1]
        self.distribution = distribution

        self.dists = {}
        if   self.distribution == POWER_LAW:
            self.fit_power_law()
            self.dists[POWER_LAW] = self

        i = np.argmin(self.Ds)
        self.xmin = self.xmins[i]
        self.alpha = self.alphas[i]
        self.sigma = self.sigmas[i]
        self.D = self.Ds[i]

        # powerlaw package does this, so we replicate it here.
        self.data = self.data[self.data >= self.xmin]

    def __str__(self):
        return f"WWFit({self.distribution} xmin: {self.xmin:0.04f}, alpha: {self.alpha:0.04f}, sigma: {self.sigma:0.04f}, data: {len(self.data)})"

    def fit_power_law(self):
        if self.N < SMALL_N_CUTOFF:
            print("SMALL N PL FIT")
            logger.info("SMALL N PL FIT")
            self.fit_powerlaw_smallN()
            return 
        
        return self.fit_power_law_standard()

    def fit_power_law_standard(self):
        log_data    = np. log(self.data, dtype=np.float64)
        self.alphas = np.zeros(self.N-1, dtype=np.float64)
        self.Ds     = np. ones(self.N-1, dtype=np.float64)

        for i, xmin in enumerate(self.data[:-1]):
            n = float(self.N - i)
            alpha = 1 + n / (np.sum(log_data[i:]) - n * log_data[i])
            self.alphas[i] = alpha
            if alpha > 1:
                self.Ds[i] = np.max(np.abs(
                    1 - (self.data[i:] / xmin) ** (-alpha + 1) -    # Theoretical CDF\
                    np.arange(n) / n                                # Actual CDF
                ))

        self.sigmas = (self.alphas - 1) / np.sqrt(self.N - np.arange(self.N-1))
        
            
    
    def fit_powerlaw_smallN(self, k_min: int = 8, lambda_prior: float = 0.0):
        """
        Small-N continuous power-law fit:

          - Bias-corrected MLE: alpha_bc = 1 + (n - 1) / sum_j log(x_j / xmin)
          - Objective for xmin selection:
                J = D_ks - 0.868 / sqrt(n_tail) + lambda_prior * prior_pen
            where prior_pen = (alpha_bc - 2)^2  (ultra-local prior, off if lambda_prior=0)

        No trace-log gate, no eigenvalue rescaling, no lock-to-2.
        """

        log_data = np.log(self.data, dtype=np.float64)

        # Arrays similar to fit_power_law
        self.alphas = np.zeros(self.N - 1, dtype=np.float64)
        self.Ds     = np.ones(self.N - 1, dtype=np.float64)
        # Objective values (for internal selection)
        self.Js     = np.full(self.N - 1, np.inf, dtype=np.float64)

        for i, xmin in enumerate(self.data[:-1]):
            n_int = self.N - i        # tail size as int
            if n_int < k_min:
                continue
            n = float(n_int)

            # sum_j log(x_j / xmin) for j >= i
            s = np.sum(log_data[i:]) - n * log_data[i]
            if s <= 1e-12:
                # degenerate tail; skip
                continue

            # --- bias-corrected MLE (n-1 correction) ---
            alpha_bc = 1.0 + (n - 1.0) / s
            self.alphas[i] = alpha_bc

            if alpha_bc <= 1.0:
                # invalid exponent for continuous power law; skip
                continue

            # Tail data for this xmin
            tail = self.data[i:]

            # Theoretical CDF for continuous power law on [xmin, ∞):
            # F_fit(x) = 1 - (x/xmin)^(1 - alpha), x >= xmin
            F_fit = 1.0 - (tail / xmin) ** (1.0 - alpha_bc)

            # Empirical CDF: 0, 1/n, ..., (n-1)/n  (matches your original style)
            F_emp = np.arange(n_int, dtype=np.float64) / n
            Dks = float(np.max(np.abs(F_emp - F_fit)))
            self.Ds[i] = Dks

            # --- Objective 1A: KS-scaled tail-size encouragement ---
            prior_pen = (alpha_bc - 2.0) ** 2   # ultra-local prior (if lambda_prior > 0)
            J = Dks - 0.868 / np.sqrt(n) + lambda_prior * prior_pen
            self.Js[i] = J

        # Sigma like the original code (for reporting)
        self.sigmas = (self.alphas - 1.0) / np.sqrt(self.N - np.arange(self.N - 1))

        # ----- Choose best xmin by J; no fallback to fit_power_law -----
        if np.isfinite(self.Js).any():
            j_best = int(np.nanargmin(self.Js))
        else:
            # If k_min was too strict and no candidate survived, use all data as tail (i=0)
            j_best = 0
            xmin = self.data[0]
            n_int = self.N
            n = float(n_int)
            s = np.sum(log_data) - n * log_data[0]
            if s <= 1e-12:
                # pathological case; keep trivial defaults
                self.xmin  = xmin
                self.alpha = 1.0
                self.sigma = 0.0
                self.D     = 1.0
                self.data  = self.data[self.data >= self.xmin]
                return

            alpha_bc = 1.0 + (n - 1.0) / s
            self.alphas[j_best] = alpha_bc

            tail = self.data
            F_fit = 1.0 - (tail / xmin) ** (1.0 - alpha_bc)
            F_emp = np.arange(n_int, dtype=np.float64) / n
            Dks = float(np.max(np.abs(F_emp - F_fit)))
            self.Ds[j_best] = Dks

            prior_pen = (alpha_bc - 2.0) ** 2
            self.Js[j_best] = Dks - 0.868 / np.sqrt(n) + lambda_prior * prior_pen

        # Commit winner (similar to what __init__ does after fit_power_law)
        self.xmin  = self.data[j_best]
        self.alpha = self.alphas[j_best]
        self.sigma = self.sigmas[j_best]
        self.D     = self.Ds[j_best]

        # Match powerlaw package behavior: restrict data to data >= xmin
        self.data = self.data[self.data >= self.xmin]

    def __getattr__(self, item):
        """ Needed for replicating the behavior of the powerlaw.Fit class"""
        if item in self.dists: return self.dists[item]
        raise AttributeError(item)

    def plot_pdf(self, **kwargs):
        """ Needed for replicating the behavior of the powerlaw.Fit class"""
        return powerlaw.plot_pdf(data=self.data, linear_bins=False, **kwargs)

    def plot_power_law_pdf(self, ax, **kwargs):
        """ Needed for replicating the behavior of the powerlaw.Power_Law class"""
        assert ax is not None

        # Formula taken directly from the powerlaw package.
        bins = np.unique(self.data)
        PDF = (bins ** -self.alpha) * (self.alpha-1) * (self.xmin**(self.alpha-1))

        assert np.min(PDF) > 0

        ax.plot(bins, PDF, **kwargs)
        ax.set_xscale("log")
        ax.set_yscale("log")

    def distribution_compare(self, _dist1, _dist2, **kwargs):
        """
        Mimics the interface of a powerlaw.Fit object by passing through to powerlaw's functional API.
        """
        def get_loglikelihoods(_dist):
            if _dist in ["power_law"]:
                return np.log((self.data ** -self.alpha) * (self.alpha - 1) * self.xmin**(self.alpha-1))
            else:
                if _dist in self.dists: dist = self.dists[_dist]
                else:
                    dist = supported_distributions[_dist](
                        data = self.data, xmin=self.xmin, xmax=None, discrete=False, fit_method="Likelihood",
                        parameter_range=None, parent_Fit=None
                    )
                    self.dists[_dist] = dist

                return dist.loglikelihoods(self.data)

        return powerlaw.loglikelihood_ratio(
            get_loglikelihoods(_dist1),
            get_loglikelihoods(_dist2),
            nested=_dist1 in _dist2, **kwargs
        )

Fit = WWFit


def normalize_fix_fingers(value):
    """True is the short spelling of clip_xmax. Do not coerce integers or strings."""
    if isinstance(value, (bool, np.bool_)):
        return CLIP_XMAX if value else False
    return value


def validate_joint_options(package, *, fit=POWER_LAW, fix_fingers=False,
                           max_fingers=DEFAULT_MAX_FINGERS, finger_thresh=DEFAULT_FINGER_THRESH,
                           xmin=None, xmin_max=None, xmax=None, inverse=False, intra=False,
                           sample=False, sample_size=None, thresh=EVALS_THRESH, backend="cpu",
                           fix_alpha=False):
    """Validate before model access. The same contract applies to direct spectra."""
    from .WW_fit_backends import BACKENDS

    def invalid(name, value, reason):
        message = f"Invalid option {name}={value!r} for pl_package={package!r}. {reason}"
        logger.error(message)
        raise ValueError(message)

    mode = normalize_fix_fingers(fix_fingers)
    if mode is not None and mode is not False and (not isinstance(mode, str) or mode != CLIP_XMAX):
        invalid("fix_fingers", mode, "Use False, True or 'clip_xmax'.")
    if fit not in (PL, POWER_LAW):
        invalid("fit", fit, "Use 'PL' or select pl_package='powerlaw' for truncated fits.")
    if backend not in BACKENDS:
        invalid("pl_backend", backend, "Choose one of " + ", ".join(BACKENDS) + ".")
    if xmin is not None and xmin != -1:
        invalid("xmin", xmin, "The fit estimates the onset automatically.")
    if xmin_max is not None:
        invalid("xmin_max", xmin_max, "Only the powerlaw xmin_peak fit uses xmin_max.")
    if inverse or intra:
        invalid("inverse" if inverse else "intra", True, "Use pl_package='ww' for transformed spectra.")
    if sample or sample_size is not None:
        invalid("sample" if sample else "sample_size", sample if sample else sample_size,
                "Supply the complete matrix spectrum.")
    if thresh != EVALS_THRESH:
        invalid("thresh", thresh, "Joint fits use their own relative resolution cutoff.")
    if xmax is not None and xmax is not False:
        if mode == CLIP_XMAX:
            invalid("xmax", xmax, "Choose manual xmax or automatic fix_fingers, not both.")
        if isinstance(xmax, bool) or not isinstance(xmax, numbers.Integral) or xmax == 0:
            invalid("xmax", xmax, "Use None or a nonzero integer count of leading modes.")
    if mode == CLIP_XMAX:
        if max_fingers is not None and (isinstance(max_fingers, bool)
                or not isinstance(max_fingers, numbers.Integral) or max_fingers < 1):
            invalid("max_fingers", max_fingers, "Use a positive integer or None.")
        if (isinstance(finger_thresh, bool) or not isinstance(finger_thresh, numbers.Real)
                or not np.isfinite(finger_thresh) or finger_thresh < 0):
            invalid("finger_thresh", finger_thresh, "Use a finite nonnegative number.")
        if package == SILVERSTEIN_POWERLAW_PACKAGE and fix_alpha:
            invalid("silverstein_fix_alpha", True, "Finger detection requires a free exponent.")


class JointFit:
    """Expose a joint solver result through the same attributes as WWFit."""

    def __init__(self, row, package):
        self.row = row
        self.alpha = row["alpha"]
        self.xmax = row["xmax"]
        self.sigma = np.nan  # There is no MLE standard error for these estimators.
        if package == SHARP_MP_POWERLAW_PACKAGE:
            self.xmin = row["tail_onset"]
            self.D = row["tail_ks"]
        else:
            self.xmin = row["empirical_cutoff"]
            self.D = row["cdf_ks"]
        self.valid = bool(row["converged"] and np.isfinite(self.D) and np.isfinite(self.alpha))


def pl_fit(data=None, xmin=None, xmax=None, verbose=False, distribution=POWER_LAW,
           pl_package=WW_POWERLAW_PACKAGE, *, matrix_shape=None, pl_backend="cpu",
           silverstein_options=None):
    """Select the estimator for a single fit, including each clipping trial."""
    if pl_package in JOINT_POWERLAW_PACKAGES:
        options = silverstein_options or {}
        validate_joint_options(pl_package, xmin=xmin, xmax=xmax, fit=distribution, backend=pl_backend)
        if matrix_shape is None:
            raise ValueError("matrix_shape is required for joint fits")
        omit = abs(int(xmax or 0))
        if omit > len(data) // 2:
            raise ValueError("Cannot omit more than half the spectrum")
        if pl_package == SHARP_MP_POWERLAW_PACKAGE:
            from .WW_sharp_mp import fit_sharp_mp
            row = fit_sharp_mp(data, matrix_shape, omit_top=omit, backend=pl_backend)
        else:
            from .WW_silverstein import fit_silverstein
            row = fit_silverstein(data, matrix_shape, omit_top=omit, backend=pl_backend, **options)
        return JointFit(row, pl_package)

    # Trap output from the external powerlaw package.
    if xmax==FORCE:
        xmax=np.max(data)
    
    if pl_package==WW_POWERLAW_PACKAGE and distribution==POWER_LAW:
        logger.info("PL FIT running NEW power law method")
        return WWFit(data, xmin=xmin, xmax=xmax, distribution=distribution)
        
    else:
        
        logger.info(f"PL FIT running OLD power law method with  xmax={xmax}")
        f = io.StringIO()
        with redirect_stdout(f), redirect_stderr(f), warnings.catch_warnings():
            warnings.simplefilter(action='ignore', category=RuntimeWarning)
            return powerlaw.Fit(data, xmin=xmin, xmax=xmax, verbose=verbose, distribution=distribution,
                                xmin_distribution=distribution)
            
            

def pl_compare(fit, dist):
    f = io.StringIO()
    with redirect_stdout(f), redirect_stderr(f), warnings.catch_warnings():
        warnings.simplefilter(action='ignore', category=RuntimeWarning)
        return fit.distribution_compare(dist, TRUNCATED_POWER_LAW, normalized_ratio=True)
