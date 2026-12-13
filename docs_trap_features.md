# Correlation traps in WeightWatcher 0.9.0

A correlation trap is a spectral spike that survives shuffling the entries of a weight matrix. Use `analyze(traps=True)` for a layer summary, `analyze_traps()` for individual candidates, and `remove_traps()` to ablate selected candidates in a randomized copy.

## Screen layers

This example uses a small PyTorch layer with one deliberately large weight. The three examples run in order.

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

`remove_traps()` subtracts the selected rank-one components **in place** from the supplied randomized model. Its weights remain in shuffled order. The example keeps both the original model and the untouched shuffled baseline for comparison. For independent trials, copy that baseline again and reuse the matching state and rows. Cached removal reuses the singular vectors without another SVD.

## Interpret the diagnostics

- With `trap_burden=True`, the default `"fast"` mode measures overlaps in the permuted basis and samples bulk modes. Use `trap_burden_mode="full"` to compare unpermuted trap vectors with the original matrix’s singular vectors and compute the full bulk reference.
- To include bulk controls, add `return_bulk_ids=True` to the cached analysis. Filter `rows[rows["mode_type"] == "trap"]` before selecting traps. Public `trap_id` and `bulk_id` start at 1 within each layer. `svd_mode_index` is zero-based.
- To select trap 1 in layer 1 by ID, use `watcher.remove_modes({1: [1]}, mode_type="trap", randomized_model=deepcopy(shuffled), trap_state=state, plot=False)` when that ID exists. Use a separate call with `mode_type="bulk"` for bulk controls.

## Focused tests

```bash
python -m pytest -q tests/test_analyze_traps.py tests/test_remove_traps.py \
    tests/test_remove_traps_validation.py tests/test_trap_ablation_workflow.py \
    tests/test_trap_compute_efficiency.py tests/test_bulk_mode_ids.py
```
