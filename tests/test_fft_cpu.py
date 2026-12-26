"""CPU regression tests for the batched SVD used by conv2d_fft."""
import numpy as np
import pytest
from scipy.linalg import svdvals

from weightwatcher import RMT_Util, WeightWatcher


@pytest.mark.parametrize("shape", [(3, 4, 6), (2, 3, 6, 4)])
@pytest.mark.parametrize("dtype", [np.float32, np.complex128])
def test_batched_singular_values_match_individual_matrices(shape, dtype):
    rng = np.random.default_rng(111)
    matrices = rng.standard_normal(shape)
    if np.issubdtype(dtype, np.complexfloating):
        matrices = matrices + 1j * rng.standard_normal(shape)
    matrices = matrices.astype(dtype)[..., ::-1]
    expected = np.array([svdvals(matrices[i]) for i in np.ndindex(shape[:-2])])
    expected = expected.reshape(shape[:-2] + (min(shape[-2:]),))
    values = RMT_Util.svd_vals(matrices, method="accurate")
    assert values.dtype == matrices.real.dtype
    np.testing.assert_allclose(values, expected, rtol=2e-6, atol=1e-6)


@pytest.mark.parametrize("state_dict", [False, True])
def test_filtered_convolution_fft_only_transforms_requested_layer(monkeypatch, state_dict):
    torch = pytest.importorskip("torch")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        model = torch.nn.Sequential(
            torch.nn.Conv2d(3, 8, 3, bias=False),
            torch.nn.Conv2d(8, 16, 3, bias=False),
        )
    calls = []
    fft2 = np.fft.fft2

    def record_fft(matrix, *args, **kwargs):
        calls.append(matrix.shape)
        return fft2(matrix, *args, **kwargs)

    monkeypatch.setattr(np.fft, "fft2", record_fft)
    watcher = WeightWatcher(model=model.state_dict() if state_dict else model)
    # The FFT pools several slices, so this historical alpha uses the MLE.
    rows = watcher.analyze(layers=[1], conv2d_fft=True, plot=False, svd_method="accurate",
                           pl_package="ww")
    assert calls == [(8, 3, 3, 3)]
    assert rows.layer_id.tolist() == [1]
    assert rows.num_evals.tolist() == [3 * 8 * 3]
    assert np.isfinite(rows.alpha.iloc[0]) and rows.alpha.iloc[0] > 1
