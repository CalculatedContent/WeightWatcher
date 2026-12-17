# Entropy-enhanced Slope-MP

[GitHub Actions benchmark](https://github.com/CalculatedContent/WeightWatcher/actions/runs/49957103588) · [Frozen measurements](https://github.com/CalculatedContent/WeightWatcher/tree/082e3e75f4601126bfbdec7071f5d809c29b3aee/paired) · [Tested source](https://github.com/CalculatedContent/WeightWatcher/commit/0042384517b47cfcec2b851eaab06b1953cfdd42)

This CPU experiment adds singular-vector entropy to the existing Slope-MP spectral objective. It leaves the default estimator, the public analyze method and Silverstein unchanged. It does not establish a better default for WeightWatcher.

## Use

From this branch, install the source with `python -m pip install .` and run `python -m pytest -q tests/test_ee_slope.py`.

```python
import numpy as np
from weightwatcher.WW_entropy_mp import fit_entropy_mp_matrix

W = np.random.default_rng(3).normal(size=(128, 384))
W[:20] *= 4
fit = fit_entropy_mp_matrix(W, gamma=0.25)
print({key: fit[key] for key in ("alpha", "k", "posterior_k", "separation", "converged")})
```

For precomputed values, use `fit_entropy_mp(s**2, W.shape, u_entropy, v_entropy, gamma=0.25)`. All three arrays must use the same mode order. Supply one value per mode of the thin SVD, including unresolved modes. The fitter requires at least 12 resolved modes.

## Loss and cutoff

For each side of each singular pair, measure the 100-bin histogram entropy of absolute entries in nats. Calibrate against 2,048 seeded real random unit vectors of the same length. For percentile z, use low evidence max(1 − 2z, 0) and high evidence max(2z − 1, 0). Average across the two sides and normalize each evidence vector to unit sum. Call them L and H.

For each positive eigenvalue, p is the fitted Pareto fraction of probability within ±0.04 log units. Empty intervals receive 0.5. The entropy separation is S = (L − H) · p. Positive S favors low-entropy vectors. The objective minimizes

    J(θ) = SlopeMP(θ) + γ × SlopeMP(θ₀) × (1 − S(θ)).

The initial estimate θ₀ comes from ordinary Slope-MP. The joint fit uses both original starts and θ₀, and retains θ₀ if the candidate fails or worsens the joint loss. Missing low or high evidence disables the entropy penalty. At γ = 0 the original fit is preserved exactly. Check convergence, the boundary flag, posterior count and k before interpreting a fit.

The published Slope-MP cutoff convention remains unchanged. The unsmoothed posterior threshold of 0.5 defines the selected modes. The contiguous prefix length k is used for top-k reconstruction. The total posterior count can include separate intervals. Low and high counts use the bottom and top 5% of the reference distribution, respectively, counting U and V separately.

## Run the benchmark

Follow [the workflow](../../.github/workflows/ee-slope.yml) for pinned packages. From the tested source tree, check out the data in a second directory and run the panels sequentially or use the workflow shards.

```bash
git worktree add --detach benchdata 082e3e75f4601126bfbdec7071f5d809c29b3aee
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for group in ijepa shakespeare_all modern29m setol fashion vgg11 vgg16 synthetic
do
    python experiments/ee_slope/run.py "$group" || exit 1
done
python experiments/ee_slope/summarize.py
```

Use an empty output directory for a fresh run. The runner verifies SHA-256 and data shape before fitting. The six conditions are baseline, γ = 0.25, γ = 1, a single seeded permutation preserving each U/V pair, U only and V only. The latter three use γ = 0.25. The entropy diagnostics always use the original mode labels. U and V come from the same weights. Scoring the opposite side checks agreement across sides.

## Results at γ = 0.25

The linked run includes 794 real weight matrices from 73 checkpoints, 48 synthetic controls and 4,782 output records. The 54 ten-mode classifiers have entropy measurements only. Of 740 eligible real matrices, 14 baseline fits failed to converge and 64 had too few posterior modes to score. Each comparison below uses the same 662 valid pairs. The comparator throughout is original Slope-MP.

| Model group | Matrices | Valid pairs | Changed k |
| --- | ---: | ---: | ---: |
| VGG11 and VGG16 FC1–FC3 | 6 | 6 | 5 |
| SETOL MNIST | 90 | 60 | 3 |
| Fashion-MNIST | 72 | 48 | 0 |
| Shakespeare SGDM | 130 | 130 | 5 |
| Shakespeare AdamW | 130 | 130 | 8 |
| Shakespeare Muon | 130 | 69 | 2 |
| WikiText-103 Modern-29M, step 43,452 | 43 | 40 | 2 |
| I-JEPA ViT-H/14 | 193 | 179 | 52 |

Mean separation rose 0.227 percentage points versus 0.017 for shuffled pairs. Median absolute change in α was 0.000064. Only block 17 K and Q in I-JEPA simultaneously improved weighted low-entropy recall, high-entropy exclusion, bulk KS and tail KS by more than 1e−8. Both still had negative separation. At the hard thresholds, no matrix added low-entropy vectors while dropping high-entropy vectors. If both selected sets are prefixes, moving the cutoff cannot do both.

In follow-up local checks, truncated MNIST test accuracy and Shakespeare validation perplexity changed little. Rescoring all six parameter sets at the same true-pair joint objective found a loss more than 1% lower on 37 matrices. For Modern-29M L4_MLP_IN, changing the extra start at fixed γ = 0.25 moved α from 5.099 to 6.139 and k from 59 to 25. Treat both fit quality and numerical stability as open issues.
