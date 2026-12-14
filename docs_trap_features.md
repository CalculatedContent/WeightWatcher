# Correlation traps in WeightWatcher

A correlation trap is a spectral spike that survives shuffling the entries of a weight matrix. By default the shuffled matrix is globally mean-centered before fitting the spectrum and identifying traps. Use `center_traps=False` to retain the historical uncentered detector. This does not center the original model or alter its weights. Individual reconstructed rank-one modes of a centered matrix need not each have zero mean. Use `analyze(traps=True)` for a layer summary, `analyze_traps()` for individual candidates, and `remove_traps()` to ablate selected candidates in a randomized copy.

## Screen layers

This example uses a small PyTorch layer with one deliberately large weight. The examples run in order.

```python
import torch
import weightwatcher as ww

torch.manual_seed(403)
model = torch.nn.Sequential(torch.nn.Linear(16, 16, bias=False))
with torch.no_grad():
    model[0].weight[0, 0] = 10.0

watcher = ww.WeightWatcher(model=model)
layers = [1]
summary = watcher.analyze(layers=layers, traps=True, plot=False)
print(summary[["layer_id", "name", "num_traps", "max_rand_eval", "rand_distance"]])
```

`traps=True` and `randomize=True` enable the same analysis. Either flag suffices. `num_traps` and `rand_num_spikes` report the same count. For fewer than 100 components, the randomized bulk fit pools five shuffles. The per-trap analysis below uses one permutation, so its count can differ.

## Inspect candidates without caching

Set `return_artifacts=False` to get a DataFrame directly from the original model. An integer `rng` makes the permutation reproducible.

```python
candidates = watcher.analyze_traps(
    model=model, layers=layers, rng=123, return_artifacts=False, plot=False,
)
print(candidates[["layer_id", "name", "trap_index", "eval_perm", "mp_bulk_max"]])
```

An empty table means no traps were detected. Each row identifies a candidate by `layer_id` and **1-based** `trap_index` within that layer. Compare its shuffled eigenvalue (`eval_perm`) with the fitted Marchenko–Pastur upper edge (`mp_bulk_max`). Set `plot=True, savefig="trap_images"` for plots.

## Check which traps recur

Two shuffles can produce the same count while identifying different traps.
`analyze_trap_robustness()` matches individual traps across shuffles of the
same original layer. It leaves the model and its weights unchanged.

```python
robustness, matches = watcher.analyze_trap_robustness(
    model=model, layers=layers, n_permutations=2, seed=42,
    center_traps=True, return_matches=True,
)
print(robustness[["layer_id", "n_traps_1", "n_traps_2", "n_matched",
                  "mean_matched_overlap", "reproducibility"]])
print(matches[["trap_id_1", "trap_id_2", "matched", "original_mode_1",
               "original_mode_2", "projection_mass_1", "projection_mass_2"]])
```

For each selected layer with a single 2-D weight matrix, compute the SVD
of the original, uncentered weight matrix once. Independently shuffle and
center the entries for each run, then fit MP and detect traps using the
same centered spectrum. For each trap reconstruct `sigma * outer(u, v)`
and reverse the entry permutation. Entry shuffling can change rank, so
recompute the leading left and right singular vectors in original coordinates.

The default `match_method="original_basis"` assigns each trap to the paired
original SVD mode maximizing `abs(u0[:, i].T @ T @ v0[i, :])**2 / ||T||_F**2`.
A match requires the same unique, nondegenerate original mode in both
runs. The projection mass measures how much of the entire trap lies in
that original rank-one direction; separate left/right maxima and paired
factor scores are also reported. Mode IDs are zero-based, with 0 the largest
original singular value. No original zero-singular-value mode can be
matched. Nearly equal singular values (relative tolerance
`degeneracy_rtol=1e-6`) are considered a block; block energy is reported
but individual identities are ambiguous. Many-to-one collisions and tied
dominant scores are also ambiguous. `min_projection_mass` is an optional
absolute floor on both projection masses (default 0, no calibrated floor).
Recurrence alone does not establish statistical significance or harmful
correlation.

Use `match_method="matrix"` for the previous criterion: the absolute
Frobenius cosine of the unpermuted matrices and both leading-vector cosines
must meet `overlap_threshold` (default 0.9). These three overlap metrics
remain diagnostic columns in either method. To reproduce old results,
also pass `center_traps=False`.

- The default result has one row per layer and pair of runs. Five permutations
  give ten pairwise comparisons per layer using only five shuffles.
- `reproducibility` is `2 * n_matched / (n_traps_1 + n_traps_2)`. It is
  undefined (`NaN`) if both runs are empty. Mean overlaps include matched
  pairs only and are `NaN` when none match.
- `left_subspace_overlap` and `right_subspace_overlap` average the squared
  cosines of the principal angles between the two sets of leading vectors.
  A score of 1 can mean the smaller space lies inside the larger one, even
  when individual vectors differ. These scores do not determine matches.
- `return_matches=True` adds a second table with matched and unmatched traps.
  Run and trap IDs start at 1. Each trap ID is local to its run and layer.
  A missing ID indicates an unmatched trap. Each peak gives the zero-based
  row and column of the largest absolute entry in the reconstructed matrix.

Two permutations give one comparison. The score describes agreement for
those draws and does not estimate a significance level.

## Cache the decomposition and remove one trap

`randomize_model()` deep-copies the model and shuffles eligible matrices. The watcher now points to the randomized copy. Keep `pool` and `start_ids` consistent and restrict analysis to the layer IDs in the returned state. The default `return_artifacts=True` requires the randomized model and returns both the table and the updated state.

```python
from copy import deepcopy

options = dict(pool=True, start_ids=0)
shuffled, state = watcher.randomize_model(
    model=model, layers=layers, rng=123, return_state=True, **options,
)
active = sorted(state["permuted_ids"])
if not active:
    print("No eligible layers were randomized.")
else:
    rows, state = watcher.analyze_traps(
        randomized_model=shuffled, trap_state=state, layers=active,
        return_artifacts=True, trap_burden=True, trap_burden_mode="fast",
        bulk_mode_sample=10, plot=False, **options,
    )
    if rows.empty:
        print("No traps detected.")
    else:
        selected = rows.iloc[[0]]
        print(selected[["layer_id", "trap_index", "trap_variance_burden"]])
        trial = deepcopy(shuffled)
        ablated = watcher.remove_traps(
            randomized_model=trial, trap_state=state, layers=active,
            traps=selected, plot=False, **options,
        )
        assert ablated is trial
```

`remove_traps()` subtracts the selected rank-one components **in place** from the supplied randomized model. Its weights remain in shuffled order. The example keeps both the original model and the untouched shuffled baseline for comparison. For independent trials, copy that baseline again and reuse the matching state and rows. Cached removal reuses the singular vectors without another SVD. With centering enabled the cache represents the centered shuffled matrix, while the randomized model retains its original mean; cached subtraction removes the selected centered-spectrum rank-one components from the raw randomized model. For uncached detection in removal, use the same `center_traps` setting as analysis.

## Interpret the diagnostics

- With `trap_burden=True`, the default `"fast"` mode measures overlaps in the permuted basis and samples bulk modes. Use `trap_burden_mode="full"` to compare unpermuted trap vectors with the original matrix’s singular vectors and compute the full bulk reference.
- To include bulk controls, add `return_bulk_ids=True` to the cached analysis. Filter `rows[rows["mode_type"] == "trap"]` before selecting traps. Public `trap_id` and `bulk_id` start at 1 within each layer. `svd_mode_index` is zero-based.
- To select trap 1 in layer 1 by ID, use `watcher.remove_modes({1: [1]}, mode_type="trap", randomized_model=deepcopy(shuffled), trap_state=state, plot=False)` when that ID exists. Use a separate call with `mode_type="bulk"` for bulk controls.

## Focused tests

```bash
python -m pytest -q tests/test_analyze_traps.py tests/test_remove_traps.py \
    tests/test_remove_traps_validation.py tests/test_trap_ablation_workflow.py \
    tests/test_trap_compute_efficiency.py tests/test_bulk_mode_ids.py \
    tests/test_trap_robustness.py tests/test_trap_matching.py
```
