# Silverstein spectral density sensitivity on I-JEPA

This branch studies one deliberately difficult weight matrix from [Meta I-JEPA ViT-H/14](https://huggingface.co/facebook/ijepa_vith14_1k/tree/f157467ea509bc356ff9f61fd3c0d840eec5e04e). The tensor `encoder.layer.31.output.dense.weight` has 1,280 rows and 5,120 columns. Earlier CDF-only fits on this matrix produced two separated solutions. The experiment measures how initialization affects the **fitted sample spectral density** for this one matrix. The empirical eigenvalues of WWᵀ are fixed.

## Reproduction

Run this from the experiment directory with Python 3.12.

```bash
python -m pip install numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.8
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python study.py --out results
```

The script requests just this tensor from the pinned Hugging Face checkpoint and verifies its SHA-256. It recomputes the squared singular values and checks agreement against the saved double-precision spectrum. The fit always uses that exact spectrum to remove differences between BLAS builds. Use `--checkpoint /path/to/model.safetensors` for a local copy or `--offline` to use the spectrum alone. If byte-range downloading fails, the manifest records use of the saved spectrum. A hash mismatch fails the job.

[GitHub Actions run](https://github.com/CalculatedContent/WeightWatcher/actions/runs/49912258984) · [Workflow](../../.github/workflows/ijepa-density.yml)

## Fit and controls

The independent NumPy/SciPy solver uses no WeightWatcher imports. For population eigenvalues τ and weights w it parameterizes the negative reciprocal companion Stieltjes transform as u = a + ib. With c = 1/4 it solves the imaginary boundary condition by bisection,

```math
c \sum_j \frac{w_j \tau_j^2}{(a-\tau_j)^2+b^2}=1.
```

Outside the support b is zero. The real part of the inverse map gives λ. The complex log potential supplies the CDF. Stieltjes inversion gives the sample density

```math
\rho(\lambda)=\frac{b}{\pi c(a^2+b^2)}.
```

The population model contains a bulk atom and 40 midpoint quantiles of a Pareto tail. The experiment fits two objectives from PR #407 at commit aee2597abd31c3f1838c61f71e4488ab82f74910. The joint objective uses the original grid and CDF plus log-spacing residuals. The CDF-only objective uses the refined bulk grid. A cross-panel difference can reflect both changes.

Each objective has 18 runs. Ten change only the starting exponent. The eight fixed starts are 1.2, 1.5, 2.0, 2.4, 3.0, 4.0, 5.0 and 6.0. The two other starts are previously measured Slope-MP and WW MLE estimates, 2.8019176541 and 2.9355120000. All ten start with tail fraction 0.25, scale equal to the mean of the smallest 75% of the eigenvalues and onset-to-scale ratio 1.5. The remaining eight runs change one of those three quantities at a time with the Slope-MP exponent held fixed at initialization. All four parameters remain free during optimization.

## Reading the results

- `density.png` shows probability per log10 decade using 0.1-decade bins. Shading spans the ten exponent starts. Narrow spikes can come from quadrature.
- `distances.png` compares the same ten starts within each objective. Binned total variation is half the sum of the absolute differences in bin probabilities.
- `pairs.csv` reports 306 within-objective comparisons. Raw total variation integrates half the absolute density difference. `ks_between` is the largest distance between two fitted CDFs. All distances use the full modeled support, including mass beyond the largest observation.
- `fits.csv` reports fitted parameters, termination diagnostics, probability above and below the observations, mass integral, errors, and KS against the empirical spectrum. Solver success means the numerical stopping rule was satisfied. A large optimality value can still indicate a poor stationary point.
- `quadrature.csv` varies the number of Pareto atoms from 40 to 160 with fitted parameters held fixed. For α below two the unbounded population has infinite mean, so the finite-grid mean cannot be interpreted as a converged moment.
- `density.npz` stores every PDF and CDF on one 65,537-point logarithmic grid. `mass_by_bin.csv` stores the empirical and fitted bin probabilities.
- `manifest.json` records the input verification path, package versions and analytic Marchenko–Pastur control. The study also checks PDF area, the first moment of the finite quadrature and consistency of the integrated PDF with the independently computed CDF.

An optional cross-check, `python verify_pr.py results`, requires WeightWatcher from the PR on the Python path. It compares the ten CDF-only exponent starts with the independent implementation. The script writes `check_pr.csv` and runs separately from the dependency-light GitHub job.
