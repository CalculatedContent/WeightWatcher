"""DataFrame-only model averages. No model, iterator or spectral fit needed."""
import numpy as np
import pandas as pd
import pytest

from weightwatcher.model_average import get_summary, model_average, resolve_model_average


@pytest.fixture
def frame():
    # Different rank for each contributor, plus very high-rank diagnostics.
    return pd.DataFrame({
        "attention_projection": ["Q", "K", "V", "O"] + [None] * 8,
        "attention_pair": [None] * 4 + ["OV", "QK", "OV"] + [None] * 5,
        "mlp_projection": [None] * 7 + ["up", "gate", "down", "joint", None],
        "is_attention": [True] * 7 + [False] * 5,
        "is_mlp": [False] * 7 + [True] * 4 + [False],
        "is_synthetic": [False] * 4 + [True] * 3 + [False] * 3 + [True, False],
        "spectrum_type": [None] * 4 + ["squared"] * 3 + [None] * 5,
        "attention_rotated": [None] * 4 + [False] * 3 + [None] * 5,
        "energy_effective_rank": [1, 2, 99, 99, 3, 99, 4, 99, 99, 99, 5, 99],
        "alpha": [2., 3., 9., 9., 1., 9., 4., 9., 9., 9., 5., 9.],
        "stable_rank": np.arange(12, dtype=float),
        "status": ["success"] * 12,
    })


def test_rank_weighted_includes_only_q_k_ov_and_joint_mlp(frame):
    frame["alpha_weighted"] = -2 * frame.alpha
    frame["log_alpha_norm"] = frame.alpha + 1
    before = frame.copy(deep=True)
    expected = (1*2 + 2*3 + 3*1 + 4*4 + 5*5) / 15
    result = get_summary(frame)
    assert result["alpha_count"] == 5
    assert result["alpha"] == pytest.approx(expected)
    assert result["alpha_weighted"] == pytest.approx(-2 * expected)
    assert result["log_alpha_norm"] == pytest.approx(expected + 1)
    assert result["stable_rank"] == frame.loc[~frame.is_synthetic, "stable_rank"].mean()
    assert model_average(frame.sample(frac=1, random_state=7)) == pytest.approx(expected)
    pd.testing.assert_frame_equal(frame, before)


def test_legacy_choice_and_include_synthetic_preserve_native_schema(frame):
    frame.at[0, "status"] = "failed"
    frame.attrs["model_average"] = "legacy"
    native = frame.loc[~frame.is_synthetic]
    assert get_summary(frame) == {
        "alpha": native.loc[native.status != "failed", "alpha"].mean(),
        "stable_rank": native.stable_rank.mean(),
    }
    assert model_average(frame, method="effective_rank") == pytest.approx(50 / 14)
    frame.attrs["model_average"] = "effective_rank"
    assert model_average(frame, method="legacy") == native.loc[native.status != "failed", "alpha"].mean()
    assert get_summary(frame, include_synthetic=True) == {
        "alpha": frame.loc[frame.status != "failed", "alpha"].mean(),
        "stable_rank": frame.stable_rank.mean(),
    }


def test_ordinary_data_and_empty_input():
    ordinary = pd.DataFrame({"alpha": [1., 3., 100.], "status": ["success", "success", "failed"],
                             "slp_mp_alpha": [2., 4., 6.], "slp_mp_status": ["failed", "success", "success"]})
    assert get_summary(ordinary) == {"alpha": 2., "slp_mp_alpha": 5.}
    assert get_summary(None) == get_summary(pd.DataFrame()) == {}
    empty = pd.DataFrame()
    empty.attrs["model_average"] = "effective_rank"
    assert np.isnan(model_average(empty))


@pytest.mark.parametrize("bad", ["mean", None, False, ["auto"]])
def test_validate_before_analysis(bad):
    with pytest.raises(ValueError, match="model_average"):
        resolve_model_average(bad, True)


def test_auto_and_forced_modes():
    assert resolve_model_average("auto", True) == "effective_rank"
    assert resolve_model_average("auto", False) == "legacy"
    assert resolve_model_average("legacy", True) == "legacy"
    with pytest.raises(ValueError, match="attention_blocks"):
        resolve_model_average("effective_rank", False)


def test_only_controls_or_no_valid_weights_do_not_fall_back(frame):
    frame.loc[4, "attention_rotated"] = True
    frame.loc[6, "spectrum_type"] = "singular"
    for subset in (frame.loc[[4, 5, 6, 7, 11]], frame.drop(columns="energy_effective_rank"),
                   frame.iloc[:0]):
        result = get_summary(subset)
        assert np.isnan(result["alpha"])
        assert result["alpha_count"] == 0


def test_checks_independent_for_each_fit_and_metric(frame):
    frame["energy_effective_rank"] = frame.energy_effective_rank.astype("Float64")
    frame.loc[[0, 1, 4], "energy_effective_rank"] = [0, np.inf, pd.NA]
    frame["slp_mp_alpha"] = 2.
    frame.at[6, "alpha"] = np.nan
    frame["slp_mp_status"] = "success"
    frame.at[10, "slp_mp_status"] = "failed"
    frame["slp_mp_alpha_weighted"] = np.inf
    result = get_summary(frame)
    assert result["alpha_count"] == result["slp_mp_alpha_count"] == 1
    assert result["alpha"] == 5.
    assert model_average(frame, prefix="slp_mp_") == 2.
    assert np.isnan(result["slp_mp_alpha_weighted"])


@pytest.mark.parametrize("prefix,diag", [("", "sharp_mp_"), ("slp_mp_", "slp_mp_")])
def test_slope_mp_eligibility_uses_contiguous_tail(frame, prefix, diag):
    if prefix:
        frame = frame.rename(columns={"alpha": prefix+"alpha", "status": prefix+"status"})
    frame[diag+"top_k"] = 2
    frame[diag+"posterior_k"] = 60
    frame[diag+"converged"] = True
    frame[diag+"alpha_at_bound"] = False
    frame[prefix+"D"] = 0.2
    frame.at[0, diag+"top_k"] = 1
    frame.at[1, diag+"converged"] = False
    frame.at[4, diag+"alpha_at_bound"] = True
    frame.at[6, prefix+"D"] = np.nan
    result = get_summary(frame)
    assert result[prefix+"alpha_count"] == 1
    assert result[prefix+"alpha"] == 5.


def test_filtered_frames_keep_provenance_without_adjacent_rows(frame):
    joint = frame.iloc[[10]].dropna(axis=1, how="all")
    heads = frame.iloc[[4, 6]].dropna(axis=1, how="all")
    assert model_average(joint) == 5.
    assert model_average(heads) == pytest.approx((3 + 4 * 4) / 7)
    combined = pd.concat([heads.reset_index(drop=True), joint.reset_index(drop=True)])
    assert model_average(combined) == pytest.approx((3 + 4 * 4 + 5 * 5) / 12)


def test_nonpositive_estimates_and_rank_do_not_contribute(frame):
    frame.at[0, "alpha"] = -1
    frame.at[1, "alpha"] = 0
    frame.at[4, "energy_effective_rank"] = -1
    frame.at[6, "alpha"] = np.inf
    assert model_average(frame) == 5.
