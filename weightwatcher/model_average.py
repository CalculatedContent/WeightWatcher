"""Model averages from a single checkpoint's analyze() DataFrame.

The effective-rank mean pools individual eligible matrices. Each Q and K
projection appears once, each learned OV head once and each joint MLP once.
The weights are exp(entropy) of the normalized energy spectra. Tail size is
an eligibility check for Slope-MP, not an additional confidence weight.
"""
import numpy as np
import pandas as pd

from .constants import FAILED, POWERLAW_PREFIXES, SHARP_MP_POWERLAW_PACKAGE, SUCCESS


def resolve_model_average(model_average, attention_blocks):
    """Validate the analyze() option before loading any model weights."""
    if not isinstance(model_average, str) or model_average not in ("auto", "effective_rank", "legacy"):
        raise ValueError("model_average must be 'auto', 'effective_rank' or 'legacy'")
    if model_average == "auto":
        return "effective_rank" if attention_blocks else "legacy"
    if model_average == "effective_rank" and not attention_blocks:
        raise ValueError("model_average='effective_rank' requires attention_blocks=True")
    return model_average


def _contributors(frame):
    """Select roles by provenance, independent of row ordering or layer IDs."""
    def matches(key, value, default=False):
        if key not in frame:
            return default
        return frame[key].eq(value).to_numpy(dtype=bool, na_value=False)

    native = matches("attention_projection", "Q") | matches("attention_projection", "K")
    ov = (matches("attention_pair", "OV") &
          matches("attention_rotated", False, default=True) &
          matches("spectrum_type", "squared", default=True))
    joint = matches("mlp_projection", "joint")
    if "is_synthetic" in frame:
        native &= matches("is_synthetic", False)
        synthetic = matches("is_synthetic", True)
        ov &= synthetic
        joint &= synthetic
    return ((native | ov) & matches("is_attention", True, default=True)) | (
        joint & matches("is_mlp", True, default=True))


def _numbers(frame, key):
    if key not in frame:
        return np.full(len(frame), np.nan)
    return pd.to_numeric(frame[key], errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _eligible(frame, prefix):
    """Filter each estimator independently, including contiguous Slope-MP tails."""
    alpha = _numbers(frame, prefix + "alpha")
    valid = np.isfinite(alpha) & (alpha > 0)
    if prefix + "status" in frame:
        valid &= frame[prefix + "status"].eq(SUCCESS).to_numpy(dtype=bool, na_value=False)

    sharp = SHARP_MP_POWERLAW_PACKAGE
    # The primary solver retains its original diagnostic names. Named fits
    # replace "sharp_mp_" with the public estimator prefix.
    if prefix == POWERLAW_PREFIXES[sharp] or (
            not prefix and any(str(col).startswith(sharp + "_") for col in frame.columns)):
        diag = prefix or sharp + "_"
        for name, expected in (("converged", True), ("alpha_at_bound", False)):
            key = diag + name
            if key in frame:
                valid &= frame[key].eq(expected).to_numpy(dtype=bool, na_value=False)
        if diag + "top_k" in frame:
            k = _numbers(frame, diag + "top_k")
            valid &= np.isfinite(k) & (k >= 2)
        if prefix + "D" in frame:
            valid &= np.isfinite(_numbers(frame, prefix + "D"))
    return valid


def get_summary(details, model_average="auto", include_synthetic=False):
    """Summarize a details frame without model access or re-running any fit.

    Auto honors the method saved in DataFrame.attrs by analyze(), falling
    back to block provenance when reloading a CSV. Shared diagnostics retain
    their native means. Passing include_synthetic=True explicitly requests
    the historical arithmetic mean over all rows, including diagnostics.
    A weighted fit with no eligible contributors has NaN alpha and count 0.
    """
    if details is None or details.columns.empty:
        return {}
    if isinstance(model_average, str) and model_average == "auto":
        model_average = details.attrs.get("model_average", "auto")
    provenance = ("is_attention", "is_mlp", "attention_projection", "attention_pair", "mlp_projection")
    has_blocks = any(key in details for key in provenance)
    method = resolve_model_average(model_average, has_blocks)
    ordinary = details
    if not include_synthetic and "is_synthetic" in details:
        ordinary = details.loc[~details["is_synthetic"].eq(True)]
    summary = {key: ordinary[key].mean()
               for key in ("log_norm", "log_spectral_norm", "stable_rank", "mp_softrank")
               if key in ordinary}

    weighted = method == "effective_rank" and not include_synthetic
    if weighted:
        weights = _numbers(details, "energy_effective_rank")
        usable = np.isfinite(weights) & (weights > 0) & _contributors(details)

    for prefix in ("", *POWERLAW_PREFIXES.values()):
        if weighted and prefix + "alpha" not in details:
            continue
        if weighted:
            eligible = usable & _eligible(details, prefix)
            summary[prefix + "alpha_count"] = int(eligible.sum())
        for metric in ("alpha", "alpha_weighted", "log_alpha_norm"):
            key = prefix + metric
            if key not in details:
                continue
            if weighted:
                values = _numbers(details, key)
                use = eligible & np.isfinite(values)
                summary[key] = (float(np.average(values[use], weights=weights[use]))
                                if use.any() else np.nan)
            else:
                values = ordinary[key]
                status = prefix + "status"
                if status in ordinary:
                    values = values[ordinary[status] != FAILED]
                summary[key] = values.mean()
    return summary


def model_average(details, method="auto", prefix=""):
    """Return a scalar mean alpha, e.g. prefix='slp_mp_' for named Slope-MP."""
    return get_summary(details, model_average=method).get(prefix + "alpha", np.nan)
