[![Downloads](http://pepy.tech/badge/weightwatcher)](http://pepy.tech/project/weightwatcher)
[![PyPI](https://img.shields.io/pypi/v/weightwatcher?color=teal&label=release)](https://pypi.org/project/weightwatcher/)
[![GitHub](https://img.shields.io/github/license/calculatedcontent/weightwatcher?color=blue)](./LICENSE.txt)
[![Published in Nature](https://img.shields.io/badge/Published%20in-Nature-teal)](https://nature.com/articles/s41467-021-24025-8)
[![Video Tutorial](https://img.shields.io/badge/Video-Tutorial-blue)](https://www.youtube.com/watch?v=Tnafo6JVoJs)
[![Discord](https://img.shields.io/discord/1026957040133873745?color=teal&label=discord)](https://discord.gg/uVVsEAcfyF)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-blue)](https://www.linkedin.com/in/charlesmartin14/)
[![Blog CalculatedContent](https://img.shields.io/badge/Blog-teal)](https://www.calculatedcontent.com)


[![WeightWatcher Logo](./img/WW-logo-long.jpg)](https://weightwatcher.ai)

**WeightWatcher** compares neural network layers and detects correlation traps
using only model weights. No training or test data is required.

[Install](#installation) · [Run an example](#usage) · [Analyze an LLM](#llms-and-attention-blocks) · [Read the results](#reading-fit-diagnostics) · [More examples](https://github.com/CalculatedContent/WeightWatcher-examples)

## Installation

```sh
python -m pip install weightwatcher
```

Install the framework your model uses. WeightWatcher runs on CPU.
For the unreleased 0.9.6 examples, run `python -m pip install -e .` from
a 0.9.6 source checkout.

## Usage

Start with a trained model loaded as `model`. WeightWatcher 0.9.6 uses
WWFit, its maximum likelihood estimator (MLE), by default.

```python
import weightwatcher as ww

watcher = ww.WeightWatcher(model=model)
details = watcher.analyze()
print(details[["name", "alpha", "status"]].round(3))
```

Each row describes one layer. When `status` is `"success"`, `alpha` estimates
the power-law exponent of the largest eigenvalues of the layer’s weight
correlation matrix. A failed fit has `alpha = -1`. Compare the same layer
across checkpoints using the same estimator.

<details>
<summary>Try a pretrained model with Torchvision</summary>

Install PyTorch and Torchvision first. The first run downloads the pretrained weights.

```python
import torchvision.models as models
import weightwatcher as ww

model = models.vgg19_bn(weights="DEFAULT")
watcher = ww.WeightWatcher(model=model)
# Fit the dense layers with Slope-MP. Use pl_package="ww" for pooled Conv2D.
details = watcher.analyze(layers=[ww.LAYER_TYPE.DENSE], pl_package="sharp_mp", traps=True)
cols = ["name", "alpha", "status", "num_traps"]
print(details[cols].round(3))
print(watcher.get_summary(details))
```

</details>

### LLMs and attention blocks

In WeightWatcher 0.9.6, set `attention_blocks=True` to see how the weights
in a transformer work together. WeightWatcher keeps the query, key, value
and output projections (Q, K, V, O) and adds two **synthetic layers** per
query head. **OV** combines the value and output projections to show what
that head can write to the residual stream. **QK** describes how queries
and keys interact before scaling and softmax.
For supported SwiGLU and GELU feed-forward blocks, a **joint MLP** layer
estimates the output covariance under a Gaussian input. These calculations
use only the weights and leave the checkpoint unchanged.

**Inspect the heads and MLPs.** Use a loaded PyTorch LLM or the path to a
local safetensors checkpoint directory as `model`. This example uses Slope-MP.

```python
import weightwatcher as ww

watcher = ww.WeightWatcher(model=model)
blocks = watcher.analyze(attention_blocks=True, pl_package="sharp_mp", enable_stats=False)
derived = blocks.loc[blocks["is_synthetic"]]
cols = ["name", "alpha", "status"]
print(derived.loc[derived["is_attention"], cols].head(4))
print(derived.loc[derived["is_mlp"], cols].head(2))
```

**Compare model averages without refitting.** The default block average
weights each eligible Q, K, learned OV head and joint MLP by its effective
rank. V, O, QK and the individual MLP projections remain available for
inspection. `alpha_count` tells you how many fits contributed. A head can
have too few tail modes for Slope-MP. If no fits qualify, the count is
zero and the average is `NaN`.

```python
summary = watcher.get_summary(blocks)
print("Block α", summary["alpha"], "from", summary["alpha_count"], "fits")
print("Native-layer α", watcher.get_summary(blocks, model_average="legacy")["alpha"])
```

[Select heads and inspect spectra](#attention-blocks) · [Joint MLPs and averaging rules](#joint-mlp-layers-and-model-averages)

### Correlation traps

Set `traps=True` to count correlation traps. This example uses
[Slope-MP](#slope-mp) to estimate `alpha`.

```python
details = watcher.analyze(pl_package="sharp_mp", traps=True)
print(details[["name", "alpha", "status", "num_traps"]].round(3))
```

For this example, we trained a small network on handwritten digits, then set one weight in `fc2` to 5.0.

| name | alpha | status | num_traps |
| :--- | ---: | :--- | ---: |
| fc1 | 2.832 | success | 0 |
| **fc2** | 2.269 | success | **1** |
| fc3 | 2.463 | success | 0 |
| fc4 | -1.000 | failed | 0 |

Only **fc2** shows a trap. All four layers had zero traps before the change.
The output layer `fc4` has 10 modes. Slope-MP requires at least 12 positive
modes, so `-1` marks a failed fit. Trap counts are computed independently.

A correlation trap is a spike above the fitted bulk edge after shuffling a
layer’s weights. Use `num_traps` to find layers worth inspecting.

```python
flagged = details[details["num_traps"] > 0]
print(flagged[["layer_id", "name", "num_traps"]])
```

For one row per candidate, run `watcher.analyze_traps(return_artifacts=False)`.
The [correlation trap guide](./docs_trap_features.md) shows how to inspect
individual traps and reuse a permutation.

<details>
<summary>How WeightWatcher counts traps</summary>

`traps=True` and `randomize=True` enable the same analysis. Both default to
`False`. Enabling both runs it once. Older code can still read the same count
from `rand_num_spikes`. The separate `num_spikes` column from `mp_fit=True`
counts spikes in the original spectrum.

For fewer than 100 components, the randomized bulk fit pools five shuffles.
The distance metrics use the first shuffle. The per-trap analysis uses one
permutation, so its count can differ.

```python
trap_df = watcher.analyze_traps(
    layers=[ww.LAYER_TYPE.DENSE], rng=123, return_artifacts=False,
    trap_burden=True, trap_burden_mode="full", plot=False,
)
```

</details>

<details>
<summary>Trap variance burden and example spectra</summary>

#### Trap variance burden

Use `trap_burden_mode="full"` to compare unpermuted trap vectors with the
original weight matrix’s singular vectors. The default `"fast"` mode reuses
the permuted basis and samples bulk modes. Its overlap values describe the
permuted basis only.

The `trap_burden_variant` option selects the score reported in
`trap_variance_burden`.

| Score | Formula |
| --- | --- |
| `trap_variance_burden_old` (PR #359) | `trap_delta^2 * trap_q * trap_top_sector_overlap^2` |
| `trap_variance_burden_ipr` | `spectral_excess_abs * ipr_lift_excess_pos * ov_lam_weighted_var` |
| `trap_variance_burden_top5` | `spectral_excess_abs * log1p_top_5_lift * ov_rank_mean` |

- `spectral_excess_abs` measures trap strength above the MP bulk edge.
- `ipr_lift_excess_pos` measures localization relative to bulk modes.
- `top_5_lift` measures concentration of the trap matrix relative to bulk modes.
- `ov_lam_weighted_var` measures how broadly the trap overlaps eigenvalue scales of `X = W^T W`.
- `ov_rank_mean` measures where the trap lives in the eigenbasis rank ordering of `X`.

In panel (b), the orange eigenvalue sits beyond the red bulk of the
shuffled spectrum. This is the correlation trap. Compare it with panel (a).

![Panel (b) shows an isolated spike beyond the shuffled bulk.](./img/correlation_trap.jpeg)

To apply the SVD sharpness transform, use `watcher.SVDSharpness(model=model)`
on a copy of the model.

</details>

### Filtering

Use `describe()` to list layers without fitting their spectra. Both
`describe()` and `analyze()` default to `min_evals=8` and `max_evals=15000`.

```python
dense = [ww.LAYER_TYPE.DENSE]
print(watcher.describe(layers=dense)[["layer_id", "name", "M", "N"]])
```

To combine Slope-MP with trap counts and the ERG gap, select dense layers
with at least 12 eigenvalues and check the fit status.

```python
fits = watcher.analyze(
    layers=dense, min_evals=12, pl_package="sharp_mp", ERG=True, traps=True
)
print(fits[["layer_id", "status", "alpha", "xmin", "num_traps", "ERG_gap"]])
```

<a id="analysis-options-in-092"></a>

## Analysis options

<details>
<summary>Choose layers, estimators, and other analyses</summary>

Combine options in one call, such as `watcher.analyze(traps=True, ERG=True)`.
Use `pl_package` to choose one estimator or [compare several](#reading-fit-diagnostics).

| Option | What you get |
| --- | --- |
| `attention_blocks=True` | [Per-head OV and QK products and joint MLP layers](#llms-and-attention-blocks) |
| `mlp_blocks=False` | Keep [attention products](#attention-blocks) and skip joint MLPs in block mode |
| `model_average="auto"` | [Effective-rank weighting](#choosing-the-average) in block mode and native-layer means otherwise |
| `traps=True` | [Correlation traps](#correlation-traps) per layer (`num_traps`) |
| `pl_package=None` | [Weight and spectral statistics](#shared-spectral-metrics) without a power-law fit |
| `pl_package="ww"` | **[WWFit MLE](#power-law-fits) (default)** estimates the power-law tail |
| `pl_package="sharp_mp"` | [Slope-MP](#slope-mp) fits the bulk and tail together |
| `pl_package=["ww", "sharp_mp"]` | Both fits in one row per layer |
| `all_prefixes=True` | Label every fit column with its estimator |
| `fix_fingers=True` | [Check for an unstable tail fit](#optional-finger-correction) and compare `raw_alpha` with `alpha` |
| `mp_fit=True` | [MP fit](#fit-the-mp-bulk-separately) and `num_spikes` before shuffling |
| `ERG=True` | [Trace-log crossing](#erg-gap) and `ERG_gap` |
| `plot=True` | [Plots](#plotting-the-spectrum) of each layer’s spectrum and fit |
| `layers=[...]` | [Selected layers](#filtering) by ID, name or type |
| `vectors=True` | [Singular vector entropy and localization](#paired-singular-vectors-and-entropy) |
| `pl_package="silverstein"` | [Silverstein population fit](#silverstein-experimental) (experimental) |
| `include_moe_experts=True` | [Individual experts](#mixture-of-experts-checkpoints) in MoE checkpoints |

[LoRA adapters](#peft-and-lora-models) · [SVD backends](#svd-backends) · [CPU, GPU and TPU fitting](#cpu-gpu-and-tpu-spectral-fitting) · [Changelog](./Changelog.txt)

</details>

<details>
<summary>Version and documentation links</summary>

**WeightWatcher 0.9.6** · [Analysis options](#analysis-options) · [Changelog](./Changelog.txt) · [Correlation trap guide](./docs_trap_features.md) · [Silverstein changes in PR #408](https://github.com/CalculatedContent/WeightWatcher/pull/408)

</details>

### Shared spectral metrics

Use `describe()` to list layers and their dimensions. To inspect weights
and spectra without fitting a power law, pass `pl_package=None` by name.

```python
spectra = watcher.analyze(pl_package=None)
print(spectra[["name", "weight_mean", "weight_variance", "weight_excess_kurtosis"]])
print(spectra[["name", "stable_rank", "energy_effective_rank", "energy_rank99"]])
```

By default, `enable_stats=True` adds each shared statistic once per row.
Weight statistics use the matrix entries before normalization and exclude
biases. Spectral statistics use the full spectrum before finger correction.
With fitting disabled, the table omits `alpha`, `xmin`, fit status and
exponent-dependent columns.

<details>
<summary>Choose which calculations to run</summary>

| Call | Result in addition to layer metadata |
| --- | --- |
| `watcher.analyze()` | Weight and spectral statistics plus the default WWFit results |
| `watcher.analyze(pl_package=None)` | Weight and spectral statistics |
| `watcher.analyze(enable_stats=False)` | WWFit results, including exponent-dependent metrics |
| `watcher.analyze(pl_package=None, enable_stats=False)` | Metadata only, matching `describe()` with the same layer filters |

The last call skips the SVD and updates `get_details()`. An explicitly
requested fit, plot, vector analysis or other spectral calculation still
runs the decomposition it needs. The reserved `tail_stats` flag defaults
to `False`. Setting it to `True` has no effect in 0.9.5.

</details>

<details>
<summary>Read weight, rank, energy and norm columns</summary>

| Column | Meaning |
| --- | --- |
| `weight_mean` | Arithmetic mean of the weight entries |
| `weight_variance` | Population variance, using the number of entries as the divisor |
| `weight_excess_kurtosis` | Fourth central moment divided by squared variance, minus three. A Gaussian has zero excess kurtosis. Constant weights give `NaN` |
| `original_rank` | Number of modes in the input spectrum, including zeros |
| `matrix_rank` | Numerical rank at WeightWatcher's singular-value tolerance |
| `rank_deficient` | At least one eigenvalue is at or below 1e-12 times the largest |
| `energy_effective_rank` | exp(−Σ p log p), with p equal to each eigenvalue divided by the full trace |
| `energy_rank99` | Fewest leading modes needed to retain 99% of the trace |
| `rank_collapse` | Effective rank at or below 10% of the mode count, a concentration heuristic for one checkpoint |

For a zero spectrum both energy ranks are zero. These flags do not filter
the fit. For an ordinary weight matrix, `norm` is the sum of squared singular
values and `spectral_norm` is the largest squared singular value. Their ratio
is `stable_rank`.

Use `traps=True` separately to request trap counts. Without a power-law fit,
`ERG=True` reports the Frobenius-normalized crossing and omits the tail gap.
Vector summaries remain available without a bulk/tail split.

</details>

## Power-law fits

Version 0.9.5 restores the 0.9.3 default, WWFit (`pl_package="ww"`), for
`analyze()`, `analyze_vectors()` and `fit_powerlaw()`. To reproduce the
0.9.4 default, select Slope-MP explicitly. The estimator can change
`xmin`, `alpha`, the tail count and the ERG gap for the same weights.

```python
mle = watcher.analyze()
slope = watcher.analyze(pl_package="sharp_mp")
```

Choose MLE for pooled Conv2D spectra, inverse spectra or intra-layer analysis.
For precomputed eigenvalues, supply the original matrix dimensions to Slope-MP.
MLE also works without the shape.

```python
mle_fit = watcher.fit_powerlaw(evals, plot=False)
slope_fit = watcher.fit_powerlaw(evals, pl_package="sharp_mp", matrix_shape=(M, N), plot=False)
```

Use `watcher.get_summary(details)` for averages across layers.

### Reading fit diagnostics

`analyze()` computes each layer’s spectrum once and returns one row per layer
in a flat pandas DataFrame. `watcher.get_details()` retrieves the most recent
result without repeating the analysis.

<details>
<summary>Compare WWFit and Slope-MP before and after finger correction</summary>

Each estimator checks the same spectrum independently. Use both status
columns to select layers where both fits succeeded.

```python
fits = watcher.analyze(pl_package=["ww", "sharp_mp"], fix_fingers=True,
                       all_prefixes=True)
ok = (fits["ww_mle_status"] == "success") & (fits["slp_mp_status"] == "success")
cols = ["name", "ww_mle_raw_alpha", "ww_mle_alpha", "ww_mle_xmax",
        "slp_mp_raw_alpha", "slp_mp_alpha", "slp_mp_xmax"]
print(fits.loc[ok, cols].round(3).to_string(index=False))
print(watcher.get_summary(fits.loc[ok]))
```

Compare each method’s `raw_alpha` with its selected `alpha`. A zero
`num_fingers` means it kept the original fit. Compare `xmax` to see whether
the methods retained the same upper endpoint. Their finger counts follow
[different conventions](#optional-finger-correction).

`get_summary(fits)` excludes failed fits separately for each estimator’s
exponent averages. Passing `fits.loc[ok]` compares the same layers.

| `pl_package` name | Estimator | Prefix |
| --- | --- | --- |
| `"ww"` | WWFit MLE | `ww_mle_` |
| `"powerlaw"` | External powerlaw package | `pl_mle_` |
| `"sharp_mp"` | Slope-MP | `slp_mp_` |
| `"silverstein"` | Silverstein | `slv_stn_` |

With `all_prefixes=False` (the default), the primary fit keeps its usual
column names. The configured default is primary whenever selected, regardless
of order. Otherwise, the first estimator is primary. For example,
`["sharp_mp", "ww"]` gives `alpha` for WWFit and `slp_mp_alpha` for Slope-MP.
The primary fit sets the vector cutoff when `vectors=True`.

`all_prefixes=True` labels every fit, even a single one. A diagnostic such as
`sharp_mp_score` becomes `slp_mp_score`. Shared columns like `layer_id` and
`name` keep their names.

Only `analyze()` accepts multiple estimators. Pass distinct names in a
nonempty list, tuple or one-dimensional NumPy array. Shared options must
work with every selected estimator. `analyze_vectors()` takes one name or
`None` to skip fitting. `fit_powerlaw()` takes one estimator name.

</details>

<details>
<summary>Read Slope-MP and Silverstein diagnostics by layer</summary>

These single-estimator examples use the original diagnostic names.
Choose a successful layer and check how many modes contributed to its fit.

```python
slope = watcher.analyze(pl_package="sharp_mp")
ok = slope["status"] == "success"
print(slope.loc[ok, ["name", "alpha", "num_pl_spikes", "D",
                     "sharp_mp_slope_rmse", "sharp_mp_score"]])

silver = watcher.analyze(pl_package="silverstein")
ok = silver["status"] == "success"
print(silver.loc[ok, ["name", "alpha", "num_pl_spikes", "D",
                      "silverstein_tail_ks", "silverstein_score"]])
print(silver.loc[~ok, ["name", "silverstein_error"]])
```

| What to check | Slope-MP | Silverstein |
| --- | --- | --- |
| What does `alpha` describe? | The Pareto component of the observed spectrum | The fitted population distribution |
| Which modes contribute to `num_pl_spikes`? | Modes with posterior tail probability at least 0.5 | Fitted population tail fraction times the resolved dimension, rounded to a count |
| What does `D` measure? | Conditional KS distance on the selected tail | KS distance on the full resolved spectrum, also in `silverstein_cdf_ks` |
| How well does the tail fit? | `sharp_mp_slope_rmse` measures error in the log-survival slope | `silverstein_tail_ks` measures conditional KS distance in the upper tail |
| What does the score summarize? | `sharp_mp_score` combines CDF, slope and log-survival errors using a robust loss | `silverstein_score` is the root mean square of the fit residuals |

Smaller distances mean closer agreement on the measured region. Compare scores
within one method and configuration. The two scores use different scales.
To list all diagnostics for a method, use `slope.filter(regex="^sharp_mp_")`
or `silver.filter(regex="^silverstein_")`. Both include `pl_backend_used`
and `pl_fit_precision` in the full DataFrame.

</details>

<details>
<summary>Get the same diagnostics from a single spectrum</summary>

For a complete array of squared singular values `evals` from an `M` by `N`
weight matrix, pass an empty dictionary for the selected estimator.
`fit_powerlaw()` fills it and returns the same eleven values as before.

```python
extra = {}
result = watcher.fit_powerlaw(evals, matrix_shape=(M, N), plot=False,
                              pl_package="sharp_mp", sharp_mp_details=extra)
(alpha, Lambda, xmin, xmax, D, sigma, num_pl_spikes,
 num_fingers, raw_alpha, status, warning) = result
print(status, alpha, extra["sharp_mp_score"])

extra = {}
result = watcher.fit_powerlaw(evals, matrix_shape=(M, N), plot=False,
                              pl_package="silverstein", silverstein_details=extra)
alpha, *_, status, warning = result
print(status, alpha, extra["silverstein_tail_ks"])
```

</details>

### Optional finger correction

`fix_fingers=True` is shorthand for `fix_fingers="clip_xmax"` with any
of the four estimators. The default is `False`. When comparing estimators,
each selects its own fit.

```python
details = watcher.analyze(pl_package="sharp_mp", fix_fingers=True)
print(details[["name", "status", "raw_alpha", "alpha", "num_fingers", "xmax"]])

# The explicit spelling also works with Silverstein.
details = watcher.analyze(pl_package="silverstein", fix_fingers="clip_xmax",
                          max_fingers=3, finger_thresh=1.0)
```

For a successful fit, compare `raw_alpha` with the selected `alpha`. If
`num_fingers` is zero, the original fit was kept. Otherwise, `xmax` gives
the largest eigenvalue retained for fitting.

Slope-MP and Silverstein refit the same spectrum, omitting one more leading
eigenvalue per trial. The first fit whose exponent drops by more than
`finger_thresh` (default 1.0) from `raw_alpha` wins. The search stops after
a valid trial at or below 2 or after `max_fingers` trials (default 10, at
most half the spectrum). If no trial qualifies, the original fit stands.
Clipping leaves the weights and original spectrum unchanged. The diagnostics
and plots describe the selected fit. The joint estimators report the actual
number omitted in `num_fingers`. WWFit and powerlaw retain their historical
counting convention.

For both joint estimators, choose either automatic correction or a manual
integer `xmax` such as `-2`. Automatic clipping requires a free exponent.
Use `pl_package="powerlaw"` for `xmin_peak`, forced `xmax` and truncated
fits. Incompatible options raise a `ValueError` before layer analysis.

<a id="sharp-mp"></a>

### Slope-MP

Slope-MP (`pl_package="sharp_mp"`) fits a Marchenko–Pastur (MP) bulk
and a Pareto tail together. Use it on a complete 2-D matrix spectrum.
Where the two overlap, a mode above `xmin` can still belong to the bulk.

<details>
<summary>Slope-MP output columns, fit requirements and diagnostics</summary>

The fit estimates the bulk mean, effective aspect ratio,
tail weight, onset and exponent jointly.
The survival-slope fit leaves $\alpha$ free. It uses the objective from
the research implementation in `rg_optimizers` at commit
`214f973dbe8a2e0b9d0c2cd7512dfccce3ef3d67`.

| Column | Interpretation |
| --- | --- |
| `alpha`, `xmin` | Fitted Pareto exponent and the onset of the tail. Only the onset has eigenvalue units. |
| `sharp_mp_q`, `sharp_mp_bulk_mean` | Effective MP aspect ratio and bulk mean |
| `num_pl_spikes` | Number of modes with posterior tail probability of at least 0.5 |
| `sharp_mp_count_above_onset` | Number of fitted eigenvalues at or above `xmin` |
| `sharp_mp_top_k` | Number of consecutive posterior-selected modes starting at the largest fitted eigenvalue |
| `D` | Conditional Kolmogorov–Smirnov distance for the posterior-selected tail. Smaller values indicate a closer fit. |
| `sharp_mp_converged`, `sharp_mp_alpha_at_bound` | Whether the optimizer converged and whether the exponent reached a fit bound |

The three counts can differ where the bulk and tail overlap.
A bootstrap p-value requires a separate calculation. The MLE
standard error formula does not apply, so `sigma` is NaN.

Use one complete 2-D matrix spectrum. To omit the largest eigenvalue
from the fit, pass `xmax=-1`. The fit can omit at most half the spectrum.
After omission, at least 12 eigenvalues must exceed $10^{-12}$ times the
largest remaining eigenvalue. A successful fit requires convergence and
at least two posterior-selected modes. If a layer fails, `status` is
`"failed"`, `alpha` is −1 and `sharp_mp_error` explains why. `get_summary()` excludes
failed fits from exponent averages. WeightWatcher never substitutes an MLE fit.

Slope-MP does not support pooled or partial spectra, fixed onset,
`xmax="force"`, `fix_fingers="xmin_peak"`, sampling, inverse or intra-layer
spectra, or truncated power laws.

</details>

### ERG gap

`ERG=True` (also `detX=True`) reports the rank of the trace-log crossing
in `num_ERG_spikes`. The signed `ERG_gap` compares that rank with the
number of retained modes.

<details>
<summary>Normalization, crossing rule and worked example</summary>

Slope-MP uses $g=x_{\min}\exp(1/(\alpha-1))$, which equals $e\,x_{\min}$
at $\alpha=2$. WWFit uses Frobenius normalization.
For Slope-MP and Silverstein, both the old and new rank gaps are reported.

Slope-MP scans the full spectrum in descending order, retaining eigenvalues
above $10^{-12}\lambda_{\max}$. At each rank it computes
$T(r)=\sum_{i=1}^{r}(\log\lambda_i-\log g)$.
The first crossing from a nonnegative sum to a negative sum gives
`num_ERG_spikes` (also `detX_num`). The implementation treats absolute
sums below $10^{-9}$ as zero. This tolerance can shift a near-zero crossing
by one rank.

```text
sharp_mp_erg_retained = num_pl_spikes + sharp_mp_omitted_top
ERG_gap = num_ERG_spikes - sharp_mp_erg_retained
```

For example, if the fit omits one leading mode and selects 20 tail modes,
a crossing at rank 23 gives a gap of +2. A failed fit or missing crossing
gives NaN for the rank, gap and cutoffs. `sharp_mp_erg_log_scale` records
$\log g$. `detX_val` is the crossing eigenvalue in its original units and
`detX_val_unrescaled` is that eigenvalue divided by $g$.

</details>

### Silverstein (experimental)

`pl_package="silverstein"` estimates a population exponent from the
observed spectrum. The default search starts from Slope-MP. Check `status`
and `silverstein_alpha_spread` to see whether different starts agree.

<details>
<summary>Silverstein initialization, grid search, examples and diagnostics</summary>

~~~python
details = watcher.analyze(pl_package="silverstein", ERG=True, plot=False)
print(details[["status", "alpha", "silverstein_alpha_center",
               "silverstein_alpha_init", "silverstein_n_valid_starts",
               "silverstein_alpha_spread", "silverstein_tail_ks", "D"]])
~~~

#### How the fit starts

By default, Silverstein calls Slope-MP once per fit on the retained eigenvalues
after any manual or automatic omission. Slope-MP supplies four initial estimates.
The Silverstein solver refits them using the actual retained aspect ratio.
It needs no singular vectors or extra SVD.

| Initialization field | Source in Slope-MP | Allowed override | Nearby starts |
|---|---|---|---|
| `alpha` | Exponent | 1.08 to 6.5 | Add or subtract 0.5 |
| `fraction` | Fitted mixture weight | 0.001 to 0.999 | Halve or double |
| `scale` | Bulk mean in eigenvalue units | Positive and finite | Multiply by 0.8 or 1.25 |
| `onset_ratio` | Tail onset divided by bulk mean | 1 to 20 | Multiply by 0.8 or 1.25 |

The default search starts at the center and changes one coordinate at a
time. The solver clips the center and trial points to its bounds and drops
duplicates, leaving up to nine starts. Scale bounds depend on the retained
spectrum. A trial point only initializes a solve. All four parameters can
move during each solve.

Each solve minimizes the full-spectrum CDF residual with a robust soft-L1
loss. Use `silverstein_objective="joint"` to include log spacings. The
default `"cdf"` grid concentrates more points in the bulk for aspect
ratios of at least 0.1. Both objectives use 40 midpoint Pareto quantiles.

#### Full-spectrum Anderson–Darling grid search

Select `silverstein_init="full_ad"` to start the
Silverstein fit from the [full AD benchmark](https://github.com/CalculatedContent/rg_optimizers/blob/9503cc3998c04668955457349aa6d22733e95a0a/experiments/shakespeare_muon_silverstein_profile/grid/dyadic/starts/README.md).

~~~python
details = watcher.analyze(pl_package="silverstein", silverstein_init="full_ad",
                          plot=False)
print(details[["status", "silverstein_alpha_center", "alpha", "silverstein_grid_ad",
               "silverstein_grid_null_model", "silverstein_grid_null_ad",
               "silverstein_tail_ks", "D"]])
~~~

The grid scores 495 Pareto shapes, 36 two-atom shapes and one Marchenko–Pastur
(MP) model at 25 median-matched scales each. It minimizes the normalized
Anderson–Darling distance `A²/n` over the entire ordered spectrum after any
`xmax` omission, including small modes that the local solver later removes.
A nonpositive sample median prevents scale matching and fails the layer.

The best Pareto candidate supplies one starting point. The existing CDF
solver then refines all four parameters on the resolved spectrum. Compare
`silverstein_alpha_center` with the refined `alpha`. A lower
`silverstein_grid_null_ad` than `silverstein_grid_ad` means the best MP or
two-atom model fit the grid data better. This comparison is descriptive.
It neither vetoes the Pareto refinement nor supplies a p-value. A free
exponent that reaches a bound still reports an unresolved fit.

The grid runs on CPU in float64, even when `pl_backend` selects a device
for refinement. Building the first 532 CDFs for an aspect ratio can take
tens of seconds. Two aspect ratios are cached per process. Each layer
scores all 13,300 candidates again in its own eigenvalue units.

Use `init="full_ad"` with `fit_silverstein`. For nearby starts around
the grid winner, pass `{"method": "full_ad", "local_search": True}` as
the initialization argument. Numeric seed overrides and grid selection
are mutually exclusive.

#### Choosing a fit

The solver compares converged fits with at least two candidate population
modes on the **same upper tenth** of the sample spectrum. For m retained
eigenvalues, take the next eigenvalue below the largest ceil(m/10) as the
threshold u. Only values strictly above u enter the comparison. For example,
384 distinct eigenvalues give 39 observations above the 40th largest.

The conditional model CDF is `(F(x) - F(u)) / (1 - F(u))`. For this
diagnostic, a denser 130-point stratified population grid resolves the upper
quantiles. The smallest two-sided conditional KS wins, with solver cost
breaking ties. `silverstein_tail_ks` and `silverstein_tail_count` describe
that comparison. `D` remains the full-spectrum KS of the 40-point fit.
Conditioning tests tail shape and removes the error in the predicted number
of exceedances. These distances are descriptive, without calibrated p-values.

#### Override the starting point

Pass a dictionary or an inline JSON object string to `silverstein_init` in
`analyze` or `fit_powerlaw`. The low-level `fit_silverstein` accepts the
same object as `init`. A partial override fills missing fields from
Slope-MP. Providing all four skips Slope-MP. Set `local_search` to false
to run just the center. This still lets the solver refine all four parameters.
To read a JSON file, pass the parsed object to `analyze`.

~~~python
import json

with open("silverstein.json", encoding="utf-8") as stream:
    seed = json.load(stream)  # For example, {"fraction": 0.15}
details = watcher.analyze(pl_package="silverstein", silverstein_init=seed,
                          plot=False)
~~~

~~~python
# Supply a fraction and let Slope-MP estimate the other three values.
details = watcher.analyze(pl_package="silverstein",
                          silverstein_init={"fraction": 0.15}, plot=False)

# Replay one supplied starting point in the eigenvalue units of this layer.
seed = '{"alpha": 2.4, "fraction": 0.25, "scale": 1.0, "onset_ratio": 1.5, "local_search": false}'
details = watcher.analyze(pl_package="silverstein", silverstein_init=seed,
                          plot=False)
~~~

This replaces the 0.9.2 `silverstein_alpha_init` argument and alpha-only
grid. For a single custom exponent use
`silverstein_init={"alpha": 2.4, "local_search": False}`. An unusable
Slope-MP seed fails the layer unless all four values are supplied. The
estimator no longer substitutes an MLE seed. A layer also fails if fewer
than two strict exceedances are available or no valid candidate survives.
Check `status` and `silverstein_error`. A winning free exponent at either alpha bound
reports an unresolved fit. The solver uses 52 bisections for float64
and 34 for float32 to improve the accuracy of the forward CDF.
Numerical precision cannot guarantee a unique population fit.

- `silverstein_init_source` identifies Slope-MP, a partial override, explicit input or `full_ad`.
- `silverstein_{alpha,fraction,scale,onset_ratio}_center` records the bounded
  center. The corresponding `_init` fields give the winning starting point
  before the solver moves free variables just inside its bounds.
- `silverstein_n_starts`, `silverstein_n_valid_starts` and
  `silverstein_alpha_spread` report the search size, valid count and range of
  fitted exponents. The range is undefined for fewer than two valid starts.

A small `silverstein_tail_ks` means the selected fit closely matches the
observed tail shape. If `silverstein_alpha_spread` is large, other starts
led to different exponents. Treat the reported exponent and candidate ECS
rank as sensitive to initialization. The spread measures sensitivity and
does not give a confidence interval.

**Optional fixed exponent.** `silverstein_fix_alpha=True` holds the
initial exponent fixed and excludes it from the perturbations and Jacobian.
A fixed Slope-MP exponent must already lie within bounds. To hold your own
exponent fixed, specify `alpha` inside `silverstein_init`. The optional
`silverstein_onset_l2` adds `m * silverstein_onset_l2 * log(onset_ratio)**2`
to the robust fit cost. The default weight is zero. Inspect
`silverstein_data_cost` and `silverstein_penalty_cost` separately.

#### Interpreting the population fit

The Silverstein equation maps a population covariance distribution with
one bulk atom and a Pareto component into a sample spectrum. The exponent
describes the population model. Several parameter combinations may agree
closely with the observed spectrum.

- `silverstein_population_onset` and `silverstein_population_scale` use
  eigenvalue units. `silverstein_population_fraction` gives the fitted mixture mass.
- `num_pl_spikes` and `silverstein_population_k` give the fitted population
  fraction times the retained dimension, rounded to an integer. Treat this
  as a candidate ECS rank. Validating retained modes requires a separate test.
- `xmin` and `silverstein_empirical_cutoff` give the eigenvalue at that rank.
- Silverstein takes a complete, finite, nonnegative spectrum. After any
  leading-mode omission, it excludes eigenvalues at or below 1e-12 times
  the remaining maximum before Slope-MP initialization, optimization and
  scoring. At least 20 resolved modes must remain. It reports `sigma` as NaN.
  This reduced-rank approximation uses the retained count divided by the
  larger matrix dimension for q. KS and the population fraction refer to
  that conditional spectrum. The original ESD stays intact.
- `silverstein_fit_rank`, `silverstein_excluded_modes` and
  `silverstein_resolution_cutoff` describe the resolved sample. Excluded
  modes count only the small eigenvalues, separately from `silverstein_omitted_top`.
- In the DataFrame use the [shared spectral metrics](#shared-spectral-metrics)
  for the original spectrum. For example, read `energy_rank99` in place of
  `silverstein_energy_rank99`. The direct `silverstein_details` dictionary
  keeps its original keys for compatibility.

With ERG enabled, both joint estimators report:

- `ERG_gap_old` / `num_ERG_spikes_old`: legacy Frobenius normalization.
- `ERG_gap_new` / `num_ERG_spikes_new`: the first-negative trace-log
  crossing with fitted onset times exp(1/(alpha-1)), minus the retained
  count (including explicitly omitted leading modes).
- `ERG_gap` remains an alias for the new formula on these estimators.

For Silverstein the new formula uses the fitted **population** onset.
This is a provisional diagnostic, not a derived Silverstein-specific ERG law.
`ERG_gap_new_empirical_cutoff` also reports sensitivity to using the empirical
rank cutoff instead. Missing new-formula crossings return NaN.

</details>

## Transformer block reference

### Attention blocks

With `attention_blocks=True`, each recognized block appears once in the
order **Q, K, V, O**, then **OV, QK** for head 0, head 1 and so on. A block
with eight query heads occupies 20 consecutive IDs before filtering. This
order holds even when a checkpoint stores O first or splits the projections
across files. Pass the whole checkpoint directory for a sharded model.

WeightWatcher exposes packed QKV weights as three separate projection rows.
Use `get_Weights()` to retrieve one matrix in (output, input) orientation.
The original checkpoint stays intact. With the option off, the original
packed layer and ordinary IDs are unchanged.

- `is_attention` marks all rows of a recognized block. Its projections and
  products share `attention_block_id` and `attention_block_name`. The MLP
  has separate provenance and shares the transformer path.
- `is_synthetic` marks derived products and joint MLPs. Attention rows record
  `attention_projection` and `attention_source`. For packed QKV, three rows
  refer to the same source key. Keras uses logical projection paths.
- IDs are assigned before filtering. Filtered layers, norms and framework
  containers can leave gaps. Regenerate IDs from `describe()` using the same
  model, head settings, layer map and `start_ids` as `analyze()`. Earlier
  catalogs and ordinary-only APIs such as `remove_traps()` use different IDs.
  When combining checkpoints, retain checkpoint identity, full block name
  and either projection role or query head and product type.
- A sliding window reuses the same weights. It creates no extra block or
  product rows. These weight products do not encode runtime masks.

To fit only the product rows with Slope-MP, select their IDs from the catalog.

```python
catalog = watcher.describe(attention_blocks=True)
ids = catalog.loc[catalog["is_attention"] & catalog["is_synthetic"], "layer_id"].tolist()
if ids:
    heads = watcher.analyze(
        attention_blocks=True, layers=ids, pl_package="sharp_mp", pl_backend="cpu"
    )
    print(heads[["attention_block_name", "attention_head_id", "attention_pair",
                 "alpha", "status", "sharp_mp_top_k", "sharp_mp_posterior_k",
                 "energy_effective_rank", "alignment_pct"]])
    spectrum = watcher.get_ESD(layer=ids[0], attention_blocks=True)
    product = watcher.get_Weights(layer=ids[0], attention_blocks=True)[0]
```

| Pair | Product in PyTorch storage order | Interpretation |
| --- | --- | --- |
| `OV` | `O[:, h] @ V[g, :]` | Value-to-output map. Its transpose is VO in row-vector notation. |
| `QK` | `Q[h, :].T @ K[g, :]` | Raw query-key bilinear form, before scaling, normalization, positional encoding or softmax. |

Here `h` selects a query head's channels and `g` selects the corresponding
key/value channels. With grouped-query attention, consecutive query heads
share the same KV head. The products use weights only and omit biases.

- Use a PyTorch model, built Keras model, or local safetensors checkpoint
  (including indexed shards). Supported layouts include separate projections,
  BERT, nanoGPT, GPT-2, PyTorch MultiheadAttention and GPT-NeoX. Supply
  `num_heads` and `num_kv_heads` if the model or `config.json` lacks the counts.
  Repeat overrides on each call. Ambiguous or incomplete blocks produce warnings.
- The default spectrum contains squared singular values. A thin QR decomposition
  reduces the product to a head-sized matrix, omitting the structural zeros
  from the larger model width. `min_evals` applies to that smaller dimension.
  Experimental `attention_spectrum="singular"` changes units only for product rows.
  For fit-only scans, `enable_stats=False` avoids forming dense products.
- For a product $LR$ with shared dimension $d$, `weighted_alignment` is
  $d\lVert LR\rVert_F^2/(\lVert L\rVert_F^2\lVert R\rVert_F^2)$.
  `alignment_pct` is `100 * (weighted_alignment - 1)`. Its expected value
  under a random orthogonal rotation between the factors is zero.
  `alignment` is the cosine between the two shared-space Gram matrices.
  `top_k_alignment` measures their leading subspace overlap and is undefined
  for a tie at the cutoff. These diagnostics depend on the factors.
- Check fit status and tail counts before averaging. `sharp_mp_top_k` counts
  consecutive selected modes from the top. `sharp_mp_posterior_k` counts all
  posterior-selected modes. See [model averages](#joint-mlp-layers-and-model-averages)
  for the default selection of Q, K, OV and joint MLP rows.
- `randomize=True` and `traps=True` shuffle entries of the full product.
  For the OpenSci control, pass `attention_rotation` to insert an orthogonal
  matrix between the two factors. This preserves each factor's singular values.
  The option accepts a square matrix or a function of the block ID, query head
  ID, pair and head dimension. The result is marked `attention_rotated=True`.

For example, the following control reuses a reproducible random rotation for
each head and pair across checkpoints. Change the draw number to resample.

```python
import numpy as np

def rotation(block, head, pair, dim, draw=1):
    seed = np.random.SeedSequence([42, block, head, int(pair == "QK"), draw])
    u, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((dim, dim)))
    return u * np.where(np.diag(r) < 0, -1.0, 1.0)

if ids:
    control = watcher.analyze(
        attention_blocks=True, layers=ids, attention_rotation=rotation,
        pl_package="sharp_mp", pl_backend="cpu"
    )
```

### Joint MLP layers and model averages

With `attention_blocks=True`, WeightWatcher 0.9.6 also discovers supported
feed-forward blocks. A transformer layer with gated projections emits the
following rows, with IDs assigned before filtering.

| Rows in order | Role in the default exponent average |
| --- | --- |
| Q, K, V, O | Include the full Q and K projections once each. Keep V and O as diagnostics. |
| OV, QK for each query head | Include each learned OV in squared units. Keep QK, rotated controls and singular-unit products as diagnostics. |
| Up, gate, down | Keep each native projection as a diagnostic. Ungated MLPs omit the gate. |
| Joint MLP | Include one synthetic response per feed-forward block, regardless of head count. |

This selection counts the value-to-output map once and represents the gated
nonlinearity as a single response. In a standard attention head, inserting an
invertible change of basis between V and O leaves their product unchanged.
For the MLP, a gate changes how the input projection reaches the output.
A separate exponent for each factor cannot describe that interaction.

`transformer_block_name` links sibling attention and MLP rows by full path.
`is_mlp`, `mlp_block_name`, `mlp_block_id`, `mlp_activation`, `mlp_projection`
and `mlp_source` identify the MLP and its inputs. For a joint row,
`is_synthetic=True`, `mlp_projection="joint"` and `spectrum_type="covariance"`.
For example, `model.layers.3.mlp.joint` follows that MLP's projections. Joint
rows have no attention head ID. For the earlier attention-only catalog, pass
`mlp_blocks=False` to every block API, including ID lookups.

The joint calculation approximates the response to a standard Gaussian
input using its linear and centered quadratic terms. For SwiGLU it includes
both quadratic contractions, including the up–gate exchange term. Input
biases enter the calculation. An additive output bias cancels on centering.
If the resulting output covariance is $C$ and the output width is $d$,
`get_ESD()` returns the eigenvalues of $C/d$ directly. A second squaring
would fit a different exponent. `get_Weights()` returns the symmetric positive
semidefinite square root of $C/d$, so its squared singular values reproduce
the same ESD. The covariance describes a Gaussian approximation to the
weights' response. No token activations or perplexities enter the calculation.

Supported MLP sources are PyTorch modules and safetensors, including indexed
shards. The recognized families include up/gate/down, Pico SwiGLU, Llama
feed_forward, GPT-2 and nanoGPT, GPT-NeoX and BERT GELU projections.
GELU variants with tanh approximations use the exact GELU reference function
in this analysis. For unannotated layouts, the projection names determine
the activation family. Unsupported or incomplete recognized layouts issue a
warning and keep their native layers. Keras MLPs and routed experts are
outside this calculation. Only eligible rows present in the supplied frame
contribute, so filtered runs and unsupported modules can yield partial averages.

#### Choosing the average

```python
from weightwatcher.model_average import model_average

# Use the Slope-MP estimator from the joint MLP study.
details = watcher.analyze(
    attention_blocks=True, pl_package="sharp_mp",
    model_average="auto", enable_stats=False,
)
summary = watcher.get_summary(details)
print(summary["alpha"], summary["alpha_count"])

# Both paths reuse the existing DataFrame. No model or refitting is needed.
print(model_average(details, method="effective_rank"))
print(watcher.get_summary(details, model_average="legacy")["alpha"])
```

- `"auto"` selects `"effective_rank"` for block analyses and `"legacy"` for
  ordinary analyses. The DataFrame records the choice in
  `details.attrs["model_average"]`. After CSV export, pass the method explicitly
  to override the default inferred from the block columns.
- `"effective_rank"` computes $\sum_i r_i\alpha_i / \sum_i r_i$ over eligible
  rows. Here $r_i=\exp(-\sum_j p_{ij}\log p_{ij})$ and $p_{ij}$ is the share
  of total spectral energy in mode $j$. Each head has its own rank weight.
  All eligible rows are pooled directly, with no separate mean by role or
  depth. The weight uses the complete spectrum. This is an experimental
  summary whose predictive value must be tested separately.
- A fit needs a finite positive exponent, a positive finite rank and a
  successful fit status. Slope-MP also requires convergence, an interior
  estimate, finite tail KS and at least two consecutive leading tail modes.
  The tail cutoff is an eligibility rule. No extra confidence multiplier
  is applied. Each estimator has its own mask and `alpha_count`. No eligible
  fits gives a NaN exponent and count zero. For a prefixed fit use, for
  example, `model_average(details, prefix="slp_mp_")`.
- `"legacy"` restores the arithmetic mean over successful native rows.
  `include_synthetic=True` in `get_summary()` requests an arithmetic mean
  across native and synthetic rows. Shared diagnostics such as stable rank retain their historical
  means. The method changes exponent-related averages and leaves individual
  estimates intact. The estimator itself still defaults to WWFit MLE.
- `enable_stats=False` retains `energy_effective_rank` for block fits and
  avoids constructing the dense OV products and MLP square roots unless
  another requested analysis needs them. For a metadata-only pass, use
  `describe()` or turn off both fits and statistics.

#### Block regressions

For the offline Pico Large regression, set `WW_PICO_LARGE_125000` to the
directory containing `config.json` and `model.safetensors` from
[Pico Large at step 125000](https://huggingface.co/pico-lm/pico-decoder-large/tree/dc35be996509151e2b2a2066a545a54a6e4900cb).
Run `python -m pytest tests/test_joint_mlp_layers.py -k pico_large`. The test
validates the checkpoint hash and compares the Slope-MP exponent, tail counts
and effective rank of block 2 against the archived joint calculation.

Run `WW_RUN_DOWNLOADS=1 python -m pytest tests/test_attention_download.py`
to check a pinned SmolLM2 checkpoint with two safetensors files (538 MB).
The test verifies both shard hashes and compares projections and products
with direct tensor reads. The local tests in `tests/test_attention.py` also
cover blocks with their Q, K, V and O weights split between shards.

To repeat the offline regressions, set `WW_OPENSCI_ARCHIVE` to the path of
`OpenSci_VO_QK_experiment.zip` for the learned and first-rotation checks or
`WW_OPENSCI_STUDY` to the path of `GPT_VO_study.zip` for the wider VO refit.
Run `python -m pytest tests/test_attention_opensci.py` with NumPy 2.3.5 and
SciPy 1.17.0. The archive tests use the original experiment seeds. Other
numerical libraries can change borderline fits and tail counts.

## Model and device options

### CPU, GPU and TPU spectral fitting

Both `sharp_mp` and `silverstein` accept
`pl_backend="cpu"` (default), `"gpu"`, `"tpu"`, `"auto"`, and
`"jax_cpu"` (for testing). GPU and TPU fits require a compatible JAX runtime.

<details>
<summary>Device selection, precision and testing</summary>

JAX compiles the residual and
batches numerical Jacobian evaluations on the chosen device. The bounded
SciPy trust-region solver, final diagnostics and reporting remain on the
host. Compilation and transfer overhead can dominate small spectra.

`pl_backend_used` and `pl_fit_precision` report the actual fit device
and precision. Explicit GPU or TPU requests raise if unavailable. Auto
tries GPU, then TPU, then the NumPy CPU reference. JAX CPU/GPU use float64
if enabled in JAX, otherwise float32; TPU uses float32. This setting is
independent of `svd_method`, which controls the spectral decomposition.

~~~python
watcher.analyze(pl_package="sharp_mp", pl_backend="gpu", svd_method="fast",
                ERG=True, plot=False)
watcher.analyze(pl_package="silverstein", pl_backend="tpu", svd_method="fast",
                ERG=True, plot=False)
~~~

Actual device parity and performance must be tested on native hardware.
The CPU CI also exercises compiled JAX kernels on CPU in both precisions.
To require native hardware instead of skipping unavailable-device tests, run
`WW_REQUIRE_PL_BACKEND=gpu pytest -q tests/test_joint_fit_backends.py`
(or `tpu`). There is no silent CPU fallback for those tests.

</details>

### Paired singular vectors and entropy

<details>
<summary>Analyze paired singular vectors by layer or by mode</summary>

`analyze_vectors()` returns one row per singular mode. `analyze(vectors=True)`
reports layer summaries. Both measure histogram entropy in nats, localization
and participation for the left (U) and right (V) singular vectors.

```python
options = dict(
    layers=[ww.LAYER_TYPE.DENSE],
    pl_package="sharp_mp",
    plot=False,
    vector_entropy_thresholds={"u": 3.3, "v": 3.6},
)
modes = watcher.analyze_vectors(**options)
print(modes[["layer_id", "mode", "region", "u_vec_entropy", "v_vec_entropy"]].head())
layers = watcher.analyze(vectors=True, ERG=True, **options)
print(layers[["layer_id", "all_u_high_entropy_pct", "all_v_high_entropy_pct"]])
```

The cutoffs above are examples. By default neither side has a cutoff.
Specify `"u"`, `"v"` or both with finite, nonnegative values. A flag is true
only when the entropy strictly exceeds its cutoff. The thresholds do not
adjust for vector length or affect the fit or ERG gap.

Each percentage uses the mode count in that group. For example,
`tail_u_high_entropy_pct` is the percentage of tail modes whose left
vectors exceed the U cutoff. `tail_u_high_entropy_count` gives the count.
Empty groups have a NaN percentage. The `tail` region includes eigenvalues
at or above `xmin`, so its size can differ from the posterior count used
for ERG. A failed fit or `analyze_vectors(fit_tail=False)` leaves modes
unclassified.

</details>

### Mixture-of-experts checkpoints

<details>
<summary>List and select individual experts in a safetensors checkpoint</summary>

Pass `include_moe_experts=True` to both calls for an ERGO-style safetensors
directory. `describe()` reads expert shapes from metadata. Select an expert
by name or layer ID to load only the requested expert slice for analysis.

```python
moe = ww.WeightWatcher(model="/path/to/ergo-safetensors")
experts = moe.describe(include_moe_experts=True)
print(experts[["layer_id", "name"]])
expert = moe.analyze(
    include_moe_experts=True,
    layers=["layers.1.feed_forward.up_proj.expert_001"],
    ERG=True,
    traps=True,
)
```

Packed `up_proj` and `down_proj` matrices use zero-based expert numbers.
`expert_001` selects the second expert. Shared projections and the router
matrix keep their checkpoint names. Enabling experts preserves ordinary
layer IDs across shards, including checkpoints without an index.

</details>

### SVD backends

<details>
<summary>Choose an SVD solver with svd_method</summary>

The default `svd_method="fast"` selects CUDA first, then a local TPU if
the optional `torch_tpu` package registers one, then CPU. Install the
TorchTPU package that matches your PyTorch environment on a TPU host.
On TPU, WeightWatcher computes Gram eigenpairs from the SVD and uses a
CPU eigensolver for ambiguous signed eigenpairs. Pass
`watcher.analyze(svd_method="accurate")` to use the CPU solvers explicitly.

The deprecated `conv2d_fft=True` path discards the imaginary part of FFT
coefficients before computing the spectrum. This can change the eigenvalues.
Paired vector analysis requires 2-D matrices.

</details>

<a id="peft--lora-models--experimental"></a>

### PEFT and LoRA models

<details>
<summary>Inspect a low-rank adapter or include its base layer (experimental)</summary>

Use `watcher.analyze(peft=True, pl_package="ww")` for the partial spectrum of the LoRA update `BA`. WeightWatcher
labels these layers with `lora_BA`. Use `watcher.analyze(peft="with_base", pl_package="ww")`
to include the base and combined weights when the base layer is available.

Keep the layer names and checkpoint formats aligned. WeightWatcher skips
unmatched layers and ignores biases in this comparison. To select by ID,
call `watcher.describe(peft=False)` and include both `lora_A` and `lora_B`.

#### Usage: Base Model

![Base model and adapter example](./img/ww0.7.4.jpeg)

</details>

<a id="plotting-and-fitting-the-empirical-spectral-density-esd"></a>

## Plotting the spectrum

```python
details = watcher.analyze(plot=True)
```

Each plot shows the empirical spectral density (ESD) of the correlation
matrix $X=W^\top W$ and the fitted tail. Inspect where the fit begins
and how many eigenvalues it covers before interpreting `alpha`.

<details>
<summary>Example spectra and first-time checks</summary>

![Example layer spectra and power-law fits](./img/ESD-plots.png)

### Tips for First Time Users

Start with a trained model. Check for a broad tail and a plausible cutoff.
A very large `alpha` can arise when a fit covers only a few extreme values.
Compare the linear and log-log plots to see whether one power law describes
the tail or whether the spectrum has several peaks.

</details>

### Fit the MP bulk separately

`mp_fit=True` fits the bulk of the original spectrum. To compare it with
the shuffled spectrum, enable both options in the same call.

```python
details = watcher.analyze(mp_fit=True, traps=True)
print(details[["layer_id", "num_spikes", "num_traps"]])
```

## Generalization metrics

WeightWatcher draws on [heavy-tailed self-regularization](https://jmlr.org/papers/volume22/20-410/20-410.pdf).
Compare related models or checkpoints using layer-level metrics and their averages.

<details>
<summary>Shape, scale and correlation metrics</summary>

| Column | Meaning |
| --- | --- |
| `alpha`, `xmin` | Fitted exponent and tail cutoff for the default power-law fit |
| `D` | Kolmogorov–Smirnov distance for the fit |
| `alpha_weighted` | $\alpha\log_{10}\lambda_{\max}$ |
| `log_norm` | Base-10 logarithm of the squared Frobenius norm |
| `log_spectral_norm` | $\log_{10}\lambda_{\max}$ |
| `stable_rank` | Squared Frobenius norm divided by the squared spectral norm |
| `mp_softrank` | Ratio of the fitted MP upper edge to the largest eigenvalue |
| `M`, `N` | Smaller and larger matrix dimensions |

With `traps=True`, WeightWatcher also compares the observed and shuffled spectra.

- `rand_distance` measures the Jensen–Shannon distance between the spectra.
- `ww_maxdist` subtracts the shuffled maximum eigenvalue from the observed maximum.
- `ww_softrank` divides the shuffled maximum by the observed maximum.

The [original experiments](https://calculatedcontent.com/2021/10/17/fantastic-measures-of-generalization-that-actually-work-part-1/) describe this approach.

#### Summary statistics

```python
summary = watcher.get_summary(details)
```

Use `watcher.get_summary()` for the most recent analysis. Compare
`alpha` across models of similar depth. For models of different depths,
inspect scale metrics and `alpha_weighted` as well.

#### Predicting the Generalization Error

The plot compares pretrained VGG models using `alpha_weighted` computed
from the weights alone.

<img src="https://github.com/CalculatedContent/PredictingTestAccuracies/blob/master/img/vgg-w_alphas.png" width='600px' height='auto' />

See the [VGG](./examples/WW-VGG.ipynb) and [ResNet](./examples/WW-ResNet.ipynb) notebooks.

</details>

<a id="detecting-signs-of-over-fitting-and-under-fitting"></a>

### Early stopping

<details>
<summary>Compare loss and the average exponent across checkpoints (experimental)</summary>

In this Transformer run, the average `alpha` dropped below 2 as test loss
began to rise. Check this pattern against your own validation curve before
using it to stop training.

![Training and test loss alongside mean alpha](./img/early_stopping.png)

</details>

## Additional features

<details>
<summary>Filter layers, save plots, compare models and select other fits</summary>

### Filtering examples

```python
details = watcher.analyze(layers=[ww.LAYER_TYPE.CONV2D, ww.LAYER_TYPE.DENSE], pl_package="ww")
details = watcher.analyze(layers=[20])
details = watcher.analyze(min_evals=50, max_evals=500)
```

#### Choose a power-law fit

Use the default WWFit MLE or select [Slope-MP](#slope-mp) with
`pl_package="sharp_mp"`. To estimate a population exponent, use
[Silverstein](#silverstein-experimental) with
`pl_package="silverstein"`. For a truncated
power law, use `pl_package="powerlaw"` with `fit="TPL"` or `fit="E_TPL"`.
These fits report both the exponent `alpha` and the cutoff parameter `Lambda`.

```python
details = watcher.analyze(pl_package="powerlaw", fit="TPL")
```

### Visualization

---

#### Save model figures

```python
watcher.analyze(plot=True, savefig="plot_save_directory")
```

`traps=True` adds randomized spectrum plots. Slope-MP plots the fitted
bulk and tail densities alongside the empirical spectrum.

#### Fetch the spectrum of a specific layer

```python
layer_id = int(watcher.describe().iloc[0]["layer_id"])
esd = watcher.get_ESD(layer=layer_id)
```

### Model analysis

`watcher.describe()` lists layers without computing spectra.
Use `watcher.distances(initial_model, trained_model)` to compare weights
before and after training.

### Compatibility

WeightWatcher pools Conv2D slices into one spectrum per layer by default.
Use `pl_package="ww"` for pooled convolution spectra or `pool=False` to analyze individual slices.

</details>

## Requirements

Use Python 3.7+ with PyTorch or TensorFlow 2.x / Keras. WeightWatcher also reads
Hugging Face checkpoints. Supported layer types include dense (linear), Conv1D and Conv2D.

<details>
<summary>Install from source and check the version</summary>

```sh
git clone https://github.com/CalculatedContent/WeightWatcher.git
cd WeightWatcher
python -m pip install .
python -c "import weightwatcher as ww; print(ww.__version__)"
```

Use a JAX runtime for the target device when selecting
`pl_backend="jax_cpu"`, `"gpu"` or `"tpu"`.

</details>

## How to Release
<details>
<summary>Publish to PyPI</summary>

```sh
# 1. Check in the latest code with the correct revision number (__version__ in __init__.py)
vi weightwatcher/__init__.py # Increase release number, remove -dev to revision number
git commit
# 2. Check out latest version from the repo in a fresh directory
cd ~/temp/
git clone https://github.com/CalculatedContent/WeightWatcher
cd WeightWatcher/
# 3. Use the latest version of the tools
python -m pip install --upgrade setuptools wheel twine
# 4. Create the package
python setup.py sdist bdist_wheel
# 5. Test the package
twine check dist/*
# 7. Upload the package to TestPyPI first
twine upload --repository testpypi dist/*.whl
# 8. Test the TestPyPI install
python3 -m pip install --index-url https://test.pypi.org/simple/ weightwatcher
...
# 9. Upload to actual PyPI
twine upload dist/*.whl
# 10. Tag/Release in github by creating a new release (https://github.com/CalculatedContent/WeightWatcher/releases/new)
```

</details>

## License

[Apache License 2.0](LICENSE.txt)

## Quick Links

[WeightWatcher](https://weightwatcher.ai) · [WeightWatcher Pro](https://weightwatcher-ai.com) · [Discord](https://discord.gg/uVVsEAcfyF) · [Blog](https://calculatedcontent.com/) · [Example notebooks](https://github.com/CalculatedContent/WeightWatcher-examples)

<details>
<summary>Talks, papers and podcasts</summary>

- [Cohere for AI](https://www.youtube.com/watch?v=NXqO4nDNIwo) and [NeurIPS 2023](https://youtu.be/xEuBwBj_Ov4)
- [SETOL monograph](https://arxiv.org/abs/2507.17912) and [Grokking paper](https://arxiv.org/abs/2506.04434)
- [Practical AI](https://changelog.com/practicalai/194), [The Prompt Desk](https://smartlink.ausha.co/the-prompt-desk/data-free-quality-analysis-of-deep-neural-nets-with-charles-h-martin) and [The TWIML AI Podcast](https://www.youtube.com/watch?v=pxPCKR6ED4s)

</details>

## Academic Presentations and Media Appearances

<details>
<summary>
Research papers and collaborations with UC Berkeley
</summary>

#### Latest papers and talks

- [SETOL: A Semi-Empirical Theory of (Deep) Learning](https://arxiv.org/abs/2507.17912)

- [Post-mortem on a deep learning contest: a Simpson's paradox and the complementary roles of scale metrics versus shape metrics](https://arxiv.org/abs/2106.00734)

- [Evaluating natural language processing models with robust generalization metrics that do not need access to any training or testing data](https://arxiv.org/abs/2202.02842)

- [(Nature paper) Predicting trends in the quality of state-of-the-art neural networks without access to training or testing data](https://www.nature.com/articles/s41467-021-24025-8)

  - [Repo for Nature paper](https://github.com/CalculatedContent/ww-trends-2020)

- [(JMLR) Implicit Self-Regularization in Deep Neural Networks: Evidence from Random Matrix Theory and Implications for Learning](https://arxiv.org/abs/1810.01075)

- [Traditional and Heavy Tailed Self Regularization in Neural Network Models](https://arxiv.org/abs/1901.08276)

  - Notebook for above 2 papers (https://github.com/CalculatedContent/ImplicitSelfRegularization)

- [ICML 2019 Theoretical Physics Workshop Paper](https://github.com/CalculatedContent/PredictingTestAccuracies/blob/master/ICMLPhysicsWorkshop/icml_prl_TPDLW2019_fin.pdf)

- [Heavy-Tailed Universality Predicts Trends in Test Accuracies for Very Large Pre-Trained Deep Neural Networks](https://arxiv.org/abs/1901.08278)

  - Notebook for paper (https://github.com/CalculatedContent/PredictingTestAccuracies)

- [Rethinking generalization requires revisiting old ideas: statistical mechanics approaches and complex learning behavior](https://arxiv.org/abs/1710.09553)

</details>

<details>
<summary>
Presentations at Stanford, UC Berkeley and KDD
</summary>

- [NERSC Summer 2018](https://www.youtube.com/watch?v=_Ni5UDrVwYU)
- [UC Berkeley/ICSI 12/13/2018](https://www.youtube.com/watch?v=6Zgul4oygMc)

- [Institute for Pure & Applied Mathematics (IPAM)](https://www.youtube.com/watch?v=fmVuNRKsQa8)
- [Physics Informed Machine Learning](https://www.youtube.com/watch?v=eXhwLtjtUsI)

- [Talk at Stanford ICME 2020](https://www.youtube.com/watch?v=PQUItQi-B-I)

- [Talk at UCL (UK) 2022](https://www.youtube.com/watch?v=sOXROWJ70Pg)

#### KDD2019 Workshop

- [KDD 2019 Workshop: Statistical Mechanics Methods for Discovering
  Knowledge from Production-Scale Neural Networks](https://dl.acm.org/doi/abs/10.1145/3292500.3332294)

- [KDD 2019 Workshop: Slides](https://www.stat.berkeley.edu/~mmahoney/talks/dnn_kdd19_fin.pdf)

</details>

<details>
<summary>
WeightWatcher has also been featured at local meetups and many popular podcasts
</summary>

#### Popular Podcasts and Blogs

- [This Week in ML](https://twimlai.com/meetups/implicit-self-regularization-in-deep-neural-networks/)

- [Data Science at Home Podcast](https://podcast.datascienceathome.com/e/episode-70-validate-neural-networks-without-data-with-dr-charles-martin/)

- [Aggregate Intellect VLog](https://aisc.ai.science/events/2019-11-06)

- [Rebellion Research VLog](https://blog.rebellionresearch.com/blog/theoretical-physicist-dr-charles-martin-on-deep-learning)

- [Rebellion Research BLog](https://www.rebellionresearch.com/why-does-deep-learning-work)

- [LightOn AI Meetup](https://www.youtube.com/watch?v=tciq7t3rj98)

- [The Sillicon Valley ACM meetup](https://www.youtube.com/watch?v=Tnafo6JVoJs)

- [Applied AI Community](https://www.youtube.com/watch?v=xLZOf2IDLkc&feature=youtu.be)

- [Practical AI](https://changelog.com/practicalai/194)

- [Latest Results](https://www.youtube.com/watch?v=rojbXvK9mJg)

#### 2021 Short Presentations

- [MLC Research Jam  March 2021](presentations/ww_5min_talk.pdf)

- [PyTorch2021 Poster  April 2021](presentations/pytorch2021_poster.pdf)

#### Recent talk(s) by Mike Mahoney, UC Berkeley

- [IARAI, the Institute for Advanced Research in Artificial Intelligence](https://www.youtube.com/watch?v=Pirni67ZmRQ)

</details>

<hr>

## Contributors

[Charles H Martin, PhD](https://www.linkedin.com/in/charlesmartin14)
[Calculation Consulting](https://calculationconsulting.com)

[Serena Peng](https://www.linkedin.com/in/serenapeng)
[Christopher Hinrichs](https://www.linkedin.com/in/chris-hinrichs-203a222b/)

<hr>

#### Consulting Practice

[Calculation Consulting homepage](https://calculationconsulting.com)

[Calculated Content Blog](https://calculatedcontent.com)
