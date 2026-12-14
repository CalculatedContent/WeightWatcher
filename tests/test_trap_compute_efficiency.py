import inspect
import json
import numpy as np
import pytest

torch = pytest.importorskip("torch")

import weightwatcher as ww
import weightwatcher.RMT_Util as rmt
import weightwatcher.weightwatcher as wwcore
import weightwatcher.remove_traps as rt


class OneLayer(torch.nn.Module):
    def __init__(self, inputs=32):
        super().__init__()
        self.fc = torch.nn.Linear(inputs, 32, bias=False)
        with torch.no_grad():
            W = 0.02 * torch.randn(32, inputs)
            u = torch.zeros(32); u[:3] = 1.0
            v = torch.zeros(inputs); v[:2] = 1.0
            W += 5.0 * torch.outer(u, v)
            self.fc.weight.copy_(W)

    def forward(self, x):
        return self.fc(x)


class SVDCallCounter:
    def __init__(self, real_fn):
        self.real_fn = real_fn
        self.calls = []

    def __call__(self, W, *args, **kwargs):
        arr = np.asarray(W)
        self.calls.append({"shape": tuple(arr.shape), "dtype": str(arr.dtype), "kwargs": dict(kwargs)})
        return self.real_fn(W, *args, **kwargs)

    def reset(self):
        self.calls.clear()

    @property
    def count(self):
        return len(self.calls)


def _normalize_selected(df):
    return df.copy()


def _workflow(monkeypatch):
    model = OneLayer()
    watcher = ww.WeightWatcher(model=model)
    counter = SVDCallCounter(rmt.svd_full)
    monkeypatch.setattr(rmt, "svd_full", counter)
    monkeypatch.setattr(wwcore, "svd_full", counter)
    monkeypatch.setattr(rt, "svd_full", counter)
    return model, watcher, counter


@pytest.mark.parametrize("flags", [dict(randomize=True), dict(traps=True), dict(randomize=True, traps=True)],
                         ids=["randomize", "traps", "both"])
@pytest.mark.parametrize(("n_comp", "shuffles"), [(99, 5), (100, 1)])
def test_randomized_analysis_reuses_a_shuffle(monkeypatch, n_comp, shuffles, flags):
    model = torch.nn.Sequential(torch.nn.Linear(128, n_comp, bias=False))
    watcher = ww.WeightWatcher(model=model)
    spectra = []
    svd_vals = wwcore.svd_vals

    def record_svd(matrix, **kwargs):
        values = svd_vals(matrix, **kwargs)
        spectra.append(np.sort(values ** 2))
        return values

    monkeypatch.setattr(wwcore, "svd_vals", record_svd)
    detail = watcher.analyze(ERG=True, svd_method="fast", **flags).iloc[0]
    assert len(spectra) == 1 + shuffles
    observed, reference = spectra[:2]
    assert detail.max_rand_eval == pytest.approx(np.max(spectra[1:]))
    assert detail.rand_distance == pytest.approx(rmt.jensen_shannon_distance(observed, reference), abs=1e-7)
    assert detail.ww_softrank == pytest.approx(reference.max() / observed.max())
    assert detail.ww_maxdist == pytest.approx(observed.max() - reference.max())
    assert detail.num_traps == detail.rand_num_spikes


def test_remove_traps_is_primary_public_ablation_api():
    assert hasattr(ww.WeightWatcher, "remove_traps")
    assert hasattr(ww.WeightWatcher, "randomize_model")
    assert hasattr(ww.WeightWatcher, "analyze_traps")
    assert not hasattr(ww.WeightWatcher, "move_traps")
    sig = inspect.signature(ww.WeightWatcher.remove_traps)
    for name in ["randomized_model", "trap_state", "trap_artifacts", "traps", "trap_indices"]:
        assert name in sig.parameters


def test_cached_remove_traps_does_not_call_svd_or_recollect(monkeypatch):
    _, watcher, counter = _workflow(monkeypatch)
    counter.reset()
    randomized_model, trap_state = watcher.randomize_model(model=watcher.model, rng=123, return_state=True, pool=False)
    assert counter.count == 0
    counter.reset()
    trap_df, trap_state = watcher.analyze_traps(randomized_model=randomized_model, layers=sorted(trap_state["permuted_ids"].keys()), trap_state=trap_state, permuted_ids=trap_state["permuted_ids"], return_artifacts=True, trap_burden=True, trap_burden_mode="fast", bulk_mode_sample=10, plot=False, pool=False)
    assert len(trap_df) > 0 and counter.count > 0
    monkeypatch.setattr(rt, "collect_trap_artifacts", lambda *a, **k: (_ for _ in ()).throw(AssertionError("cached remove_traps must not call collect_trap_artifacts")))
    selected = _normalize_selected(trap_df.iloc[[0]].copy())
    counter.reset()
    watcher.remove_traps(randomized_model=randomized_model, traps=selected, trap_state=trap_state, plot=False, pool=False)
    assert counter.count == 0


def test_repeated_cached_remove_traps_stays_zero_svd(monkeypatch):
    _, watcher, counter = _workflow(monkeypatch)
    randomized_model, trap_state = watcher.randomize_model(model=watcher.model, rng=123, return_state=True, pool=False)
    trap_df, trap_state = watcher.analyze_traps(randomized_model=randomized_model, trap_state=trap_state, return_artifacts=True, trap_burden=True, trap_burden_mode="fast", bulk_mode_sample=10, plot=False, pool=False)
    for i in range(min(3, len(trap_df))):
        selected = _normalize_selected(trap_df.iloc[[i]].copy())
        counter.reset()
        watcher.remove_traps(randomized_model=randomized_model, traps=selected, trap_state=trap_state, plot=False, pool=False)
        assert counter.count == 0


def test_compute_trace_records_svd_calls(tmp_path):
    model = OneLayer(); watcher = ww.WeightWatcher(model=model)
    with ww.ComputeTrace(enabled=True, log_path=str(tmp_path / "trace.jsonl")) as trace:
        randomized_model, trap_state = watcher.randomize_model(model=model, rng=123, return_state=True, pool=False)
        watcher.analyze_traps(randomized_model=randomized_model, trap_state=trap_state, return_artifacts=True, trap_burden=True, trap_burden_mode="fast", bulk_mode_sample=10, plot=False, pool=False)
    summary = trace.summary()
    assert summary["total_svd_calls"] >= 1
    svd_events = [e for e in trace.events if e.get("event_type") == "svd_full_end"]
    assert svd_events and all("matrix_shape" in e and "elapsed_ms" in e for e in svd_events)


def test_trace_jsonl_does_not_log_arrays(tmp_path):
    model = OneLayer(); watcher = ww.WeightWatcher(model=model)
    out = tmp_path / "trace.jsonl"
    with ww.ComputeTrace(enabled=True, log_path=str(out)) as trace:
        randomized_model, trap_state = watcher.randomize_model(model=model, rng=123, return_state=True, pool=False)
        trap_df, trap_state = watcher.analyze_traps(randomized_model=randomized_model, trap_state=trap_state, return_artifacts=True, trap_burden=True, trap_burden_mode="fast", bulk_mode_sample=10, plot=False, pool=False)
        watcher.remove_traps(randomized_model=randomized_model, traps=_normalize_selected(trap_df.iloc[[0]].copy()), trap_state=trap_state, plot=False, pool=False)
    for line in out.read_text().splitlines():
        evt = json.loads(line)
        for bad in ["W", "U", "Vh", "matrix", "weights", "T_perm"]:
            assert bad not in evt


def test_cached_remove_trace_has_zero_svd():
    model = OneLayer(); watcher = ww.WeightWatcher(model=model)
    randomized_model, trap_state = watcher.randomize_model(model=model, rng=123, return_state=True, pool=False)
    trap_df, trap_state = watcher.analyze_traps(randomized_model=randomized_model, trap_state=trap_state, return_artifacts=True, trap_burden=True, trap_burden_mode="fast", bulk_mode_sample=10, plot=False, pool=False)
    with ww.ComputeTrace(enabled=True) as trace:
        watcher.remove_traps(randomized_model=randomized_model, traps=_normalize_selected(trap_df.iloc[[0]].copy()), trap_state=trap_state, plot=False, pool=False)
    summary = trace.summary()
    assert summary["total_svd_calls"] == 0
    assert summary["collect_trap_artifacts_calls"] == 0


def test_fast_trace_has_no_full_bulk_or_original_basis():
    model = OneLayer(); watcher = ww.WeightWatcher(model=model)
    randomized_model, trap_state = watcher.randomize_model(model=model, rng=123, return_state=True, pool=False)
    with ww.ComputeTrace(enabled=True) as trace:
        watcher.analyze_traps(randomized_model=randomized_model, trap_state=trap_state, return_artifacts=True, trap_burden=True, trap_burden_mode="fast", bulk_mode_sample=10, plot=False, pool=False)
    summary = trace.summary()
    assert summary["full_bulk_metric_calls"] == 0
    assert summary["original_basis_metric_calls"] == 0
    assert summary["fast_bulk_metric_calls"] == 1
    assert summary["max_sampled_bulk_modes"] == 10
    assert summary["total_svd_calls"] == 1


@pytest.mark.parametrize("inputs", [32, 48])
def test_full_trap_overlap_uses_the_original_unpermuted_basis(inputs):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(403)
        model = OneLayer(inputs)
    original = model.fc.weight.detach().double().numpy().copy()
    watcher = ww.WeightWatcher(model=model)
    randomized, state = watcher.randomize_model(model=model, rng=123, return_state=True)
    permuted = randomized.fc.weight.detach().double().numpy().copy()
    with ww.ComputeTrace(enabled=True) as trace:
        rows = watcher.analyze_traps(randomized_model=randomized, trap_state=state, return_artifacts=False, trap_burden=True,
                                     trap_burden_mode="full", plot=False, svd_method="accurate")
    assert not rows.empty
    permutation = state["permuted_ids"][int(rows.iloc[0].layer_id)]
    np.testing.assert_allclose(permuted.ravel(), original.ravel()[permutation])
    u0, s0, vh0 = np.linalg.svd(original)
    u, s, vh = np.linalg.svd(permuted - permuted.mean())
    for row in rows.itertuples():
        i = int(row.perm_mode_index) - 1
        trap = s[i] * np.outer(u[:, i], vh[i])
        restored = np.empty_like(trap)
        restored.ravel()[permutation] = trap.ravel()
        left, _, right = np.linalg.svd(restored)
        assert row.left_top_mass == pytest.approx(np.max((u0.T @ left[:, 0]) ** 2))
        p = (vh0 @ right[0]) ** 2
        assert row.right_top_mass == pytest.approx(np.max(p))
        assert row.ov_lam_weighted_mean == pytest.approx(np.dot(p[:len(s0)], s0 ** 2))
        assert row.ov_rank_mean == pytest.approx(np.dot(p, np.arange(1, len(p) + 1)))
    assert trace.summary()["original_basis_metric_calls"] == 1
    assert trace.summary()["full_bulk_metric_calls"] == 1
    assert trace.summary()["fast_bulk_metric_calls"] == 0
    np.testing.assert_array_equal(randomized.fc.weight.detach().numpy(), permuted)
