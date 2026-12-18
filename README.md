[![Downloads](http://pepy.tech/badge/weightwatcher)](http://pepy.tech/project/weightwatcher)
[![PyPI](https://img.shields.io/pypi/v/weightwatcher?color=teal&label=release)](https://pypi.org/project/weightwatcher/)
[![GitHub](https://img.shields.io/github/license/calculatedcontent/weightwatcher?color=blue)](./LICENSE.txt)
[![Published in Nature](https://img.shields.io/badge/Published%20in-Nature-teal)](https://nature.com/articles/s41467-021-24025-8)
[![Video Tutorial](https://img.shields.io/badge/Video-Tutorial-blue)](https://www.youtube.com/watch?v=Tnafo6JVoJs)
[![Discord](https://img.shields.io/discord/1026957040133873745?color=teal&label=discord)](https://discord.gg/uVVsEAcfyF)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-blue)](https://www.linkedin.com/in/charlesmartin14/)
[![Blog CalculatedContent](https://img.shields.io/badge/Blog-teal)](https://www.calculatedcontent.com)


[![WeightWatcher Logo](./img/WW-logo-long.jpg)](https://weightwatcher.ai)



**WeightWatcher** (WW) is an open-source, diagnostic tool for analyzing Deep Neural Networks (DNN), without needing access to training or even test data.  It is based on theoretical research into Why Deep Learning Works, based on our Theory of Heavy-Tailed Self-Regularization (HT-SR).  It uses ideas from Random Matrix Theory (RMT), Statistical Mechanics, and Strongly Correlated Systems.

It can be used to:

- analyze pre/trained pyTorch, Keras, DNN models (Conv2D and Dense layers)
- monitor models, and the model layers, to see if they are over-trained or over-parameterized
- predict test accuracies across different models, with or without training data
- detect potential problems when compressing or fine-tuning pretrained models
- layer warning labels: over-trained; under-trained


**WeightWatcher 0.9.4** · [Analysis options](#analysis-options) · [Changelog](./Changelog.txt) · [Correlation trap guide](./docs_trap_features.md) · [Silverstein changes in PR #408](https://github.com/CalculatedContent/WeightWatcher/pull/408)

## Quick Links

- Please see [our latest talk from Cohere for AI](https://www.youtube.com/watch?v=NXqO4nDNIwo)

- Join the [Discord Server](https://discord.gg/uVVsEAcfyF) 

- For a deeper dive into the theory,
  - Dr. Martin's [invited talk at NeurIPS 2023](https://youtu.be/xEuBwBj_Ov4)
  - the deep theory [SETOL monograph] (https://arxiv.org/abs/2507.17912)
  - the most recent [Grokking paper] (https://arxiv.org/abs/2506.04434)

- and some of the most recent Podcasts:

  - [Practical AI](https://changelog.com/practicalai/194)
  - [The Prompt Desk](https://smartlink.ausha.co/the-prompt-desk/data-free-quality-analysis-of-deep-neural-nets-with-charles-h-martin)
  - [The TWIML AI Podcast with Sam Charrington](https://www.youtube.com/watch?v=pxPCKR6ED4s)

- More details and demos can be found on the [Calculated Content Blog](https://calculatedcontent.com/) and
- and on the open-souce landing page [weightwatcher.ai] (https://weightwatcher.ai)

And in the notebooks provided in the [WeightWatcher-examples github repo](https://github.com/CalculatedContent/WeightWatcher-examples) 
(the examples folder here is quite old )

If you have some models you would like to analyze and get feedback on, check out  [WeightWatcher-Pro](https://weightwatcher-ai.com).  It's currently in beta and free.

## Installation

Install the latest published package from PyPI.

```sh
python -m pip install weightwatcher
```

The Silverstein examples use the `silverstein_init` API introduced in 0.9.3.
To install the development version from GitHub, run the following commands.

```sh
git clone https://github.com/CalculatedContent/WeightWatcher.git
cd WeightWatcher
python -m pip install .
python -c "import weightwatcher as ww; print(ww.__version__)"
```

If you already have a checkout, update it to the latest `master` before installing.
Optional JAX is required for `pl_backend="jax_cpu"`, `"gpu"`, or `"tpu"`;
install an appropriate JAX runtime separately for the selected device.

```sh
python -c "import weightwatcher as ww; print(ww.__version__)"
```

## Usage

```python
import weightwatcher as ww
import torchvision.models as models

model = models.vgg19_bn(weights="DEFAULT")
watcher = ww.WeightWatcher(model=model)
details = watcher.analyze()
summary = watcher.get_summary(details)
```

`analyze()` returns a pandas DataFrame with one row per analyzed layer. Use `plot=True` to generate plots.

![Sample Details Dataframe](./img/sample-ww-details.png)

`get_summary(details)` returns a dictionary of averages across layers.

```python
    {'log_norm': 2.11,      'alpha': 3.06,
      'alpha_weighted': 2.78,
      'log_alpha_norm': 3.21,
      'log_spectral_norm': 0.89,
      'stable_rank': 20.90}
```

<a id="analysis-options-in-092"></a>

## Analysis options

The default estimator is still `pl_package="ww"`, the WeightWatcher
maximum likelihood fit. You can enable each diagnostic independently.

| Goal | Option or method | Results |
| --- | --- | --- |
| [Count correlation traps](#correlation-traps) | `analyze(traps=True)` | `num_traps`, `rand_distance`, `max_rand_eval` |
| [Fit an effective MP bulk + Pareto tail](#sharp-mp) | `analyze(pl_package="sharp_mp")` | Empirical tail `alpha`, `xmin`, fit diagnostics |
| [Fit a correlated covariance population](#silverstein-experimental) | `analyze(pl_package="silverstein")` | *Population* `alpha`, `silverstein_alpha_spread`, conditional tail KS and full-spectrum KS |
| [Measure the ERG gap](#erg-gap) | `analyze(ERG=True)` or `analyze(detX=True)` | `num_ERG_spikes` and signed `ERG_gap` |
| [Compare left and right singular vectors](#paired-singular-vectors-and-entropy) | `analyze(vectors=True)` or `analyze_vectors()` | Layer summaries or one row per mode |
| [Inspect an individual expert](#mixture-of-experts-checkpoints) | `include_moe_experts=True` in `describe()` and `analyze()` | Named, read-only expert projections |
| [Choose the SVD backend](#svd-backends) | `svd_method="fast"` or `"accurate"` | Automatic device selection or CPU solvers |

The following examples use the `watcher` from [Usage](#usage).
`describe()` lists layers without fitting their spectra. Both `describe()`
and `analyze()` default to `min_evals=8` and `max_evals=15000`.
Pass `layers` to select layer IDs, names or layer types.

```python
dense = [ww.LAYER_TYPE.DENSE]
print(watcher.describe(layers=dense)[["layer_id", "name", "M", "N"]])

details = watcher.analyze(
    layers=dense, pl_package="sharp_mp", ERG=True, traps=True, plot=False
)
print(details[["layer_id", "status", "alpha", "xmin", "num_pl_spikes",
               "num_ERG_spikes", "ERG_gap", "num_traps"]])
```

### Sharp MP

The experimental `pl_package="sharp_mp"` estimator fits a Marchenko–Pastur
(MP) bulk and a Pareto tail to the same spectrum. It estimates the bulk
mean, effective aspect ratio, tail weight, onset and exponent jointly.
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

Where the bulk and tail overlap, some eigenvalues above `xmin` can have
a low posterior tail probability. This is why the three counts can differ.
A bootstrap p-value requires a separate calculation. The MLE
standard error formula does not apply, so `sigma` is NaN.

Use one complete 2-D matrix spectrum. To omit the largest eigenvalue
from the fit, pass `xmax=-1`. The fit can omit at most half the spectrum.
After omission, at least 12 eigenvalues must exceed $10^{-12}$ times the
largest remaining eigenvalue. A successful fit requires convergence and
at least two posterior-selected modes. If a layer fails, `status` is
`"failed"`, `alpha` is −1 and `sharp_mp_error` explains why. `get_summary()` excludes
failed fits from exponent averages. WeightWatcher never substitutes an MLE fit.

Sharp MP does not support pooled or partial spectra, fixed onset,
`xmax="force"`, automatic finger clipping, sampling, inverse or intra-layer
spectra, or truncated power laws. For a precomputed spectrum of squared
singular values, use
`watcher.fit_powerlaw(evals, pl_package="sharp_mp", matrix_shape=(M, N), plot=False)`.

### ERG gap

Enable `ERG=True` or `detX=True` to compute the trace-log crossing.
Sharp MP uses $g=x_{\min}\exp(1/(\alpha-1))$, which equals $e\,x_{\min}$
at $\alpha=2$. The default MLE estimators keep their Frobenius normalization.
For Sharp MP and Silverstein, both the old and new rank gaps are reported.

Sharp MP scans the full spectrum in descending order, retaining eigenvalues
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

### Silverstein (experimental)

Select `pl_package="silverstein"` to fit a population covariance model. The
standard WeightWatcher estimator remains `pl_package="ww"`.

~~~python
details = watcher.analyze(pl_package="silverstein", ERG=True, plot=False)
print(details[["status", "alpha", "silverstein_alpha_center",
               "silverstein_alpha_init", "silverstein_n_valid_starts",
               "silverstein_alpha_spread", "silverstein_tail_ks", "D"]])
~~~

#### Direct Anderson–Darling optimization in 0.9.4

To estimate a **population exponent** by full-spectrum Anderson–Darling
(AD) distance, use the CPU objective below. The existing CDF and joint
objectives remain available. Calls without an objective retain the CDF
default.

~~~python
details = watcher.analyze(pl_package="silverstein",
                          silverstein_objective="ad", plot=False)
print(details[["status", "alpha", "silverstein_ad", "silverstein_winner",
               "silverstein_n_valid_starts", "silverstein_alpha_spread"]])
~~~

This mode fits four population parameters. Slope MP supplies the first
start. A local generator with seed 42 supplies eight reproducible perturbations.
Each perturbation moves the exponent by up to 0.5 and multiplies the fraction
by 0.5 to 2 and the scale and onset ratio by 2/3 to 1.5, uniformly in log space.
A bounded trust-region solve uses analytic derivatives and 130 Pareto nodes.
The sparse solve uses 256 extra bulk knots. The final comparison uses 2,048.
The lowest dense AD wins among converged fits with at least two candidate
population modes. A nonzero onset penalty contributes to selection.
A free exponent at either bound leaves the result unresolved.

| `silverstein_init` with objective `"ad"` | Search |
|---|---|
| Omitted | Slope MP and eight perturbations |
| `{"local_search": False}` | One Slope MP start |
| `"grid_only"` | Best Pareto grid point with no nonlinear solve |
| `"full_ad"` | Grid winner followed by one nonlinear solve |
| `"full_ad_fine"` | Grid winner, up to 81 local grid points, one nonlinear solve |

Set `local_search` to true in a grid method mapping to add perturbations
after grid selection. Grid-only mode excludes perturbations, fixed alpha
and onset penalties. At the lower level use `fit_silverstein(x, shape,
objective="ad", init="full_ad_fine")`. Direct AD runs in NumPy/SciPy
float64 with `pl_backend="cpu"` or `"auto"`. Explicit device requests
require one of the other objectives.

`silverstein_ad` gives normalized full-spectrum AD at the final resolution.
`silverstein_local_ad` gives the local score and `silverstein_winner` the
zero-based start. `silverstein_nfev` counts the winning solve's evaluations.
`silverstein_fine_grid_ad` records the local grid score when requested.
`D` and `silverstein_tail_ks` remain descriptive KS distances. Small score
differences may accompany large exponent changes. Check stability across
starts. Use sample-level methods to propose an observed boundary and
validate truncation with held-out predictions.

#### How the CDF and joint fits start

By default, Silverstein calls Slope-MP once on the retained eigenvalues of each
matrix, after any `xmax` omission. Slope-MP supplies four initial estimates.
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

#### Choosing a CDF or joint fit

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

- `silverstein_init_source` identifies Slope-MP, a partial override, explicit input or a named grid.
- `silverstein_{alpha,fraction,scale,onset_ratio}_center` records the bounded
  center. The corresponding `_init` fields give the winning starting point
  before the solver moves free variables just inside its bounds.
- `silverstein_n_starts`, `silverstein_n_valid_starts` and
  `silverstein_alpha_spread` report the search size, valid count and range of
  fitted exponents. The range is undefined for fewer than two valid starts.

A small `silverstein_tail_ks` means the selected fit closely matches the
observed tail shape. If `silverstein_alpha_spread` is large, other starts
led to different exponents. Treat the reported exponent
as sensitive to initialization. The spread measures sensitivity and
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
  as a population-model diagnostic. The observed tail and the rank that
  preserves performance each need an independent check.
- `xmin` and `silverstein_empirical_cutoff` give the eigenvalue at that rank.
- Silverstein takes a complete, finite, nonnegative spectrum. After any
  leading-mode omission, it excludes eigenvalues at or below 1e-12 times
  the remaining maximum before Slope-MP initialization, optimization and
  scoring. At least 20 resolved modes must remain. It reports `sigma` as NaN.
  This reduced-rank approximation uses the retained count divided by the
  larger matrix dimension for q. KS and the population fraction refer to
  that conditional spectrum. The original ESD stays intact.
- In Silverstein output, `silverstein_original_rank` is the smaller matrix
  dimension. `silverstein_fit_rank`, `silverstein_excluded_modes` and
  `silverstein_resolution_cutoff` describe the fit sample. Excluded modes
  count only the small eigenvalues, separately from `silverstein_omitted_top`.
- `silverstein_rank_deficient` flags any unresolved mode in the original
  spectrum. `silverstein_energy_effective_rank` is exp(−sum p log p) with
  p equal to each eigenvalue divided by the full trace. For zero trace it
  is zero. `silverstein_energy_rank99` counts leading modes carrying 99%
  of that trace. `silverstein_rank_collapse` flags effective rank at or below
  10% of the original dimension. This heuristic measures concentration at a
  single checkpoint. It neither establishes rank loss during training nor
  controls which modes enter the fit.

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

### CPU, GPU and TPU spectral fitting

For `sharp_mp` and the Silverstein CDF and joint objectives, use
`pl_backend="cpu"` (default), `"gpu"`, `"tpu"`, `"auto"`, and
`"jax_cpu"` (JAX CPU parity/testing). The existing NumPy/SciPy slope
reference is unchanged. GPU/TPU require a compatible optional JAX runtime
installed for the appropriate platform. JAX compiles the residual and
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

### Paired singular vectors and entropy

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

### Mixture-of-experts checkpoints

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

### SVD backends

The default `svd_method="fast"` selects CUDA first, then a local TPU if
the optional `torch_tpu` package registers one, then CPU. Install the
TorchTPU package that matches your PyTorch environment on a TPU host.
On TPU, WeightWatcher computes Gram eigenpairs from the SVD and uses a
CPU eigensolver for ambiguous signed eigenpairs. Pass
`watcher.analyze(svd_method="accurate")` to use the CPU solvers explicitly.

The deprecated `conv2d_fft=True` path discards the imaginary part of FFT
coefficients before computing the spectrum. This can change the eigenvalues.
Paired vector analysis requires 2-D matrices.

## PEFT / LORA models  (experimental)
To analyze an PEFT / LORA fine-tuned model, specify the peft option.

 - peft = True:  Forms the BA low rank matric and analyzes the delta layers, with 'lora_BA" tag in name
 
   ```details = watcher.analyze(peft='peft_only')```

 - peft = 'with_base':  Analyes the base_model, the delta, and the combined layer weight matrices.  
 
   ```details = watcher.analyze(peft=True)```
   

The base_model and fine-tuned model must have the same layer names.  And weightwatcher will ignore layers that do not share the same name.
Also,at this point, biases are not considered.  Finally, both models should be stored in the same format (i.e safetensors)

Note: If you want to select by layer_ids, you must first run describe(peft=False), and then select *both* the lora_A and lora_B layers

#### Usage: Base Model
![Usage: Base Model](./img/ww0.7.4.jpeg)


## Plotting and Fitting the Empirical Spectral Density (ESD)

WW creates plots for each layer weight matrix to observe how well the power law fits work

```python
details = watcher.analyze(plot=True)
```

For each layer, WeightWatcher plots the ESD--a histogram of the eigenvalues of the layer correlation matrix **X=W<sup>T</sup>W**.  It then fits the tail of ESD to a (Truncated) Power Law, and plots these fits on different axes. The summary metrics (above) characterize the Shape and Scale of each ESD.  Here's an example:

<img src="./img/ESD-plots.png" width='800px'  height='auto' />

Generally speaking, the ESDs in the best layers, in the best DNNs can be fit to a Power Law (PL), with PL exponents `alpha` closer to `2.0`.
Visually, the ESD looks like a straight line on a log-log plot (above left).

## Generalization Metrics

<details>
  <summary>
The goal of the WeightWatcher project is find generalization metrics that most accurately reflect observed test accuracies, across many different models and architectures, for pre-trained models and models undergoing training.
	  
</summary>
	

[Our HTSR theory](https://jmlr.org/papers/volume22/20-410/20-410.pdf) says that well trained, well correlated layers should be signficantly different from the MP (Marchenko-Pastur) random bulk, and specifically to be heavy tailed. There are different layer metrics in WeightWatcher for this, including:

- `rand_distance` : the  distance in distribution from the randomized layer
- `alpha` : the slope of the tail of the ESD, on a log-log scale
- `alpha-hat` or `alpha_weighted` : a scale-adjusted form of `alpha` (similar to the alpha-shatten-Norm)
- `stable_rank` : a norm-adjusted measure of the scale of the ESD
- `num_spikes` : the number of spikes outside the MP bulk region
- `max_rand_eval` : scale of the random noise etc

All of these attempt to measure how on-random and/or non-heavy-tailed the layer ESDs are.  


#### Scale Metrics 

- log Frobenius norm :  <img src="https://render.githubusercontent.com/render/math?math=\log_{10}\Vert\mathbf{W}\Vert^{2}_{F}">
- `log_spectral_norm` :   <img src="https://render.githubusercontent.com/render/math?math=\log_{10}\lambda_{max}=\log_{10}\Vert\mathbf{W}\Vert^{2}_{\infty}">

- `stable_rank` :  <img src="https://render.githubusercontent.com/render/math?math=R_{stable}=\Vert\mathbf{W}\Vert^{2}_{F}/\Vert\mathbf{W}\Vert^{2}_{\infty}">
- `mp_softrank` :  <img src="https://render.githubusercontent.com/render/math?math=R_{MP}=\lambda_{MP}/\lambda_{max}">
 
#### Shape Metrics

 - `alpha` : <img src="https://render.githubusercontent.com/render/math?math=\alpha"> Power Law (PL) exponent 
 - (Truncated) PL quality of fit `D` : <img src="https://render.githubusercontent.com/render/math?math=\D"> (the Kolmogorov Smirnov Distance metric)




(advanced usage)
 - TPL : (alpha and Lambda) Truncated Power Law Fit
 - E_TPL : (alpha and Lambda) Extended Truncated Power Law Fit


 
#### Scale-adjusted Shape Metrics

- `alpha_weighted` :  <img src="https://render.githubusercontent.com/render/math?math=\hat{\alpha}=\alpha\log_{10}\lambda_{max}">
- `log_alpha_norm` : (Shatten norm): <img src="https://render.githubusercontent.com/render/math?math=\log_{10}\Vert\mathbf{X}\Vert^{\alpha}_{\alpha}">

#### Direct Correlation Metrics

With `traps=True` or `randomize=True`, WeightWatcher compares the observed
spectrum to a shuffled spectrum from the same layer.

- `rand_distance` measures the Jensen–Shannon distance between the spectra.
- `ww_maxdist` subtracts the shuffled maximum eigenvalue from the observed maximum.
- `ww_softrank` divides the shuffled maximum by the observed maximum.

The [original experiments](https://calculatedcontent.com/2021/10/17/fantastic-measures-of-generalization-that-actually-work-part-1/) describe this approach.

#### Misc Details

- `N, M` :  Matrix or Tensor Slice Dimensions
- `num_spikes` :  number of spikes outside the bulk region of the ESD, when fit to an MP distribution
- `num_traps` (also reported as `rand_num_spikes`) counts correlation traps.
- `max_rand_eval` : scale of the random noise in the layer


#### Summary Statistics: 
The layer metrics are averaged in the **summary** statistics:

Get the average metrics, as a `summary` (dict), from the given (or current) `details` dataframe

```python
details = watcher.analyze(model=model)
summary = watcher.get_summary(details)
```
or just
```python
summary = watcher.get_summary()
```

The summary statistics can be used to gauge the test error of a series of pre/trained models, without needing access to training or test data.

- average `alpha` can be used to compare one or more DNN models with different hyperparemeter settings **&theta;**, when depth is not a driving factor (i.e transformer models)
- average `log_spectral_norm` is useful to compare models of different depths **L** at a coarse grain level
- average `alpha_weighted` and `log_alpha_norm` are suitable for DNNs of differing hyperparemeters **&theta;** and depths **L** simultaneously. (i.e CV models like VGG and ResNet)


#### Predicting the Generalization Error


WeightWatcher (WW) can be used to compare the test error for a series of models, trained on the similar dataset, but with different hyperparameters **&theta;**, or even different but related architectures.  
	
Our Theory of HT-SR predicts that models with smaller PL exponents `alpha`, on average, correspond to models that generalize better.

Here is an example of the `alpha_weighted` capacity metric for all the current pretrained VGG models.

<img src="https://github.com/CalculatedContent/PredictingTestAccuracies/blob/master/img/vgg-w_alphas.png" width='600px' height='auto' />

Notice: we *did not peek* at the ImageNet test data to build this plot.
	
This can be reproduced with the Examples Notebooks for [VGG](https://github.com/CalculatedContent/WeightWatcher/blob/master/examples/WW-VGG.ipynb) and also for [ResNet](https://github.com/CalculatedContent/WeightWatcher/blob/master/examples/WW-ResNet.ipynb)

</details>

## Detecting signs of Over-Fitting and Under-Fitting

WeightWatcher can help you detect the signatures of over-fitting and under-fitting in specific layers of a pre/trained Deep Neural Networks.

WeightWatcher will analyze your model, layer-by-layer, and show you where these kind of problems may be lurking.

### Correlation Traps

Use `traps=True` for a count per layer. It aliases `randomize=True`.
Both default to `False`. Enabling both runs the randomized analysis once.

```python
details = watcher.analyze(traps=True, plot=False)
print(details[["layer_id", "num_traps", "rand_distance", "max_rand_eval"]])
```

`num_traps` counts spikes in the randomized spectrum and matches
`rand_num_spikes`. For fewer than 100 components the randomized MP fit
pools five shuffles. The distance metrics use the first shuffle.

Use `analyze_traps()` for one row per detected trap. Set
`return_artifacts=False` for a standalone DataFrame. To reuse a permutation
for removal, see the [cached trap workflow](./docs_trap_features.md).

```python
trap_df = watcher.analyze_traps(
    layers=[ww.LAYER_TYPE.DENSE], rng=123, return_artifacts=False,
    trap_burden=True, trap_burden_mode="full", plot=False,
)
```

<details>
<summary>Trap burden metrics and example spectra</summary>

#### Trap variance burden

Use `trap_burden_mode="full"` to compare unpermuted trap vectors with the
original weight matrix’s singular vectors. The default `"fast"` mode reuses
the permuted basis and samples bulk modes. Its overlap values describe the
permuted basis only.

PR359 paper burden:
`trap_variance_burden_old = trap_delta^2 * trap_q * trap_top_sector_overlap^2`

New IPR burden:
`trap_variance_burden_ipr = spectral_excess_abs * ipr_lift_excess_pos * ov_lam_weighted_var`

New Top5 burden:
`trap_variance_burden_top5 = spectral_excess_abs * log1p_top_5_lift * ov_rank_mean`

Canonical selected burden:
`trap_variance_burden` is controlled by `trap_burden_variant`.

`trap_variance_burden_old` is provided for PR359 compatibility and comparison against the newer burden formulations.

Where:
- `spectral_excess_abs` measures trap strength above the MP bulk edge.
- `ipr_lift_excess_pos` measures localization relative to bulk modes.
- `top_5_lift` measures concentration of the trap matrix relative to bulk modes.
- `ov_lam_weighted_var` measures how broadly the trap overlaps eigenvalue scales of `X = W^T W`.
- `ov_rank_mean` measures where the trap lives in the eigenbasis rank ordering of `X`.

Fig (a) is well trained; Fig (b) may be over-fit.
	
That orange spike on the far right is the tell-tale clue; it's caled a **Correlation Trap**.  

A **Correlation Trap** is characterized by Fig (b); here the actual (green) and random (red) ESDs look almost identical, except for a small shelf of correlation (just right of 0). And random (red) ESD, the largest eigenvalue (orange) is far to the right of and seperated from the bulk of the ESD.
	
![Correlation Traps](./img/correlation_trap.jpeg)
	
When layers look like Figure (b) above, then they have not been trained properly because they look almost random, with only a little bit of information present. And the information the layer learned may even be spurious.
	
The `SVDSharpness` transform can be used to remove Correlation Traps during training (after each epoch) or after training using 
	
```python
sharpened_model = watcher.SVDSharpness(model=...)
```
	
Sharpening a model is similar to clipping the layer weight matrices, but uses Random Matrix Theory to do this in a more principle way than simple clipping.
	
</details>

### Early Stopping
<details>
 <summary>
	 <b>Note:</b> This is experimental but we have seen some success here
 </summary>
	
The WeightWatcher `alpha` metric may be used to detect when to apply early stopping.  When the average `alpha` (summary statistic) drops below `2.0`, this indicates that the model may be over-trained and early stopping is necesary.

Below is an example of this, showing training loss and test lost curves for a small Transformer model, trained from scratch, along with the average `alpha` summary statistic.

![Early Stopping](./img/early_stopping.png)

We can see that as the training and test losses decrease, so does `alpha`. But when the test loss saturates and then starts to increase, `alpha` drops below `2.0`.
	
**Note:** this only work for very well trained models, where the optimal `alpha=2.0` is obtained
	
</details>



<hr>



## Additional Features

<details>
<summary>
There are many advanced features, described below
</summary>

<hr>

### Filtering

---

#### Filter by layer type

```python
details = watcher.analyze(layers=[ww.LAYER_TYPE.CONV2D, ww.LAYER_TYPE.DENSE])
```

#### filter by layer ID or name
	
```python
details=watcher.analyze(layers=[20])
```

### Calculations

---

#### minimum, maximum number of eigenvalues of the layer weight matrix

Sets the minimum and maximum size of the weight matrices analyzed.
Setting max is useful for a quick debugging.

```python
details = watcher.analyze(min_evals=50, max_evals=500)
```

#### Choose a power-law fit

Use the default `pl_package="ww"` for maximum likelihood estimation or
[Sharp MP](#sharp-mp) for a joint bulk and tail fit. To estimate a population
exponent, use [Silverstein](#silverstein-experimental) with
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

`traps=True` adds randomized spectrum plots. Sharp MP plots the fitted
bulk and tail densities alongside the empirical spectrum.

#### Fit the MP bulk separately

`mp_fit=True` adds a separate Marchenko–Pastur bulk fit to the observed
spectrum. It leaves the power-law estimator unchanged. For a joint fit,
use [Sharp MP](#sharp-mp).

```python
details = watcher.analyze(mp_fit=True, traps=True)
print(details[["num_spikes", "sigma_mp", "mp_softrank",
               "rand_num_spikes", "rand_sigma_mp", "rand_mp_softrank"]])
```

#### Fetch the spectrum of a specific layer

```python
layer_id = int(watcher.describe().iloc[0]["layer_id"])
esd = watcher.get_ESD(layer=layer_id)
```

### Model Analysis

---

#### describe a model 
Describe a model and report the `details` dataframe, without analyzing it

```python
details = watcher.describe(model=model)
```

#### comparing two models 
The new distances method reports the distances between two models, such as the norm between the initial weight matrices and the final, trained weight matrices

```python
details = watcher.distances(initial_model, trained_model)
```

### Compatability

---

#### compatability with version 0.2.x

The new 0.4.x version of WeightWatcher treats each layer as a single, unified set of eigenvalues.
In contrast, the 0.2.x versions split the Conv2D layers into n slices, one for each receptive field.
The `pool=False` option provides results which are back-compatable with the 0.2.x version of WeightWatcher,
(which used to be called `ww2x=True`) with details provide for each slice for each layer.
Otherwise, the eigenvalues from each slice of th3 Conv2D layer are pooled into one ESD.

```python
details = watcher.analyze(pool=False)
```

</details>

<hr>

## Requirements

- Python 3.7+

### Frameworks supported

- TensorFlow 2.x / Keras
- PyTorch
- Hugging Face checkpoints

Install the framework used by your model. CPU analysis works without CUDA or TorchTPU.

### Layers supported 

- Dense / Linear / Fully Connected (and Conv1D)
- Conv2D

## Tips for First Time Users

<details>
<summary>
On using WeighWtatcher for the first time.  I recommend selecting at least one trained model, and running `weightwatcher` with all analyze options enabled, including the plots.  From this, look for:
</summary>

- if the layers ESDs are well formed and heavy tailed
- if any layers are nearly random, indicating they are not well trained
- if all the power law a fits appear reasonable, and `xmin` is small enough that the fit captures a reasonable section of the ESD tail

Moreover, the Power Laws and alpha fit only work well when the ESDs are both heavy tailed *and* can be easily fit to a single power law.
Occasionally the power law and/or alpha fits don't work.  This happens when
- the ESD is random (not heavy tailed), `alpha > 8.0`
- the ESD is multimodal (rare, but does occur)
- the ESD is heavy tailed, but not well described by a single power law.  In these cases, sometimes `alpha` only fits the the **very last** part of the tail, and is **too** large. This is easily seen on the Lin-Lin plots

In any of these cases, I usually throw away results where `alpha > 8.0` because they are spurious. If you suspect your layers are undertrained, you have to look both at `alpha` and a plot of the ESD itself (to see if it is heavy tailed or just random-like).

</details>
	
<hr>

## How to Release
<details>
<summary>
Publishing to the PyPI repository:
</summary>

```sh
# 1. Check in the latest code with the correct revision number (__version__ in __init__.py)
vi weightwatcher/__init__.py # Increse release number, remove -dev to revision number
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

<hr>

## License

[Apache License 2.0](LICENSE.txt)

<hr>

## Academic Presentations and Media Appearances

This tool is based on state-of-the-art research done in collaboration with UC Berkeley:

<details>
<summary>
WeightWatcher has been featured in top journals like JMLR and Nature:	
</summary>
#### Latest papers and talks

- [SETOL: A Semi-Empirical Theory of (Deep) Learning] (in progress)

- [Post-mortem on a deep learning contest: a Simpson's paradox and the complementary roles of scale metrics versus shape metrics](https://arxiv.org/abs/2106.00734)

- [Evaluating natural language processing models with robust generalization metrics that do not need access to any training or testing data](https://arxiv.org/abs/2202.02842)

- [(Nature paper) Predicting trends in the quality of state-of-the-art neural networks without access to training or testing data](https://www.nature.com/articles/s41467-021-24025-8)

  - [Repo for Nature paper](https://github.com/CalculatedContent/ww-trends-2020)

- [(JMLR in press) Implicit Self-Regularization in Deep Neural Networks: Evidence from Random Matrix Theory and Implications for Learning](https://arxiv.org/abs/1810.01075)

- [Traditional and Heavy Tailed Self Regularization in Neural Network Models](https://arxiv.org/abs/1901.08276)

  - Notebook for above 2 papers (https://github.com/CalculatedContent/ImplicitSelfRegularization)

- [ICML 2019 Theoretical Physics Workshop Paper](https://github.com/CalculatedContent/PredictingTestAccuracies/blob/master/ICMLPhysicsWorkshop/icml_prl_TPDLW2019_fin.pdf)

- [Heavy-Tailed Universality Predicts Trends in Test Accuracies for Very Large Pre-Trained Deep Neural Networks](https://arxiv.org/abs/1901.08278)

  - Notebook for paper (https://github.com/CalculatedContent/PredictingTestAccuracies)

- [Rethinking generalization requires revisiting old ideas: statistical mechanics approaches and complex learning behavior](https://arxiv.org/abs/1710.09553)
	
</details>

<details>
<summary>
and has been presented at Stanford, UC Berkeley, KDD, etc:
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
	
#### Popular Popdcasts and Blogs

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

#### Recent talk(s) by Mike Mahoney, UC Berekely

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
