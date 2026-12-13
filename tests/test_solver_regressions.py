"""CPU tests for spectral solver selection and ambiguous TPU eigenvectors."""
import numpy as np
import pytest

from tests.test_spectral_backends_cpu import load_backend, unexpected_solver
from weightwatcher import WeightWatcher
from weightwatcher import weightwatcher as core
from weightwatcher.constants import DEFAULT_PARAMS, SVD_METHOD


def test_accelerate_branch_uses_numpy_for_reduced_svd(monkeypatch):
    import ctypes
    import platform

    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(ctypes.cdll, "LoadLibrary", lambda path: object())
    rmt, _ = load_backend(monkeypatch, registered=False)
    monkeypatch.setattr(rmt.sp.linalg, "svd", unexpected_solver)
    matrix = np.array([[2., 1j, 3.], [1., 0., -1j]])
    u, s, vh = rmt.svd_reduced(matrix, method="accurate")
    assert u.shape == (2, 2) and vh.shape == (2, 3)
    np.testing.assert_allclose((u * s) @ vh, matrix, atol=1e-12)


def test_cuda_dispatch_retains_full_and_low_rank_solvers(monkeypatch):
    rmt, _ = load_backend(monkeypatch, cuda=True)
    torch = rmt.torch
    to = torch.Tensor.to
    transfers = []

    def place_on_cpu(tensor, *args, **kwargs):
        if args and args[0] == "cuda":
            transfers.append(tuple(tensor.shape))
            return tensor
        return to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", place_on_cpu)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    matrix = np.diag([4., 2., 0.]).astype(np.float32)
    np.testing.assert_allclose(rmt.svd_vals(matrix, method="fast"), [4., 2., 0.])
    u, s, vh = rmt.svd_full(matrix, method="fast")
    np.testing.assert_allclose((u * s) @ vh, matrix)
    values, vectors = rmt.eig_full(matrix, method="fast")
    np.testing.assert_allclose(np.sort(values), [0., 2., 4.])
    np.testing.assert_allclose(matrix @ vectors, vectors * values)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(403)
        u, s, vh = rmt.svd_lowrank(matrix, 2, method="fast")
        np.testing.assert_allclose((u * s) @ vh, matrix, atol=2e-5)
        np.testing.assert_allclose(rmt.svd_values(matrix, 2, method="fast"), [4., 2.], atol=2e-5)
        np.testing.assert_allclose(rmt.smooth_W_switch(matrix, 2, method="fast"), matrix, atol=2e-5)
    assert transfers == [matrix.shape] * 5


def test_native_accelerator_spectrum_and_reconstruction():
    from weightwatcher import RMT_Util as rmt

    if rmt._tpu_device is None and not rmt._cuda_available:
        pytest.skip("Requires a native TorchTPU or CUDA device")
    matrix = np.random.default_rng(403).standard_normal((128, 64)).astype(np.float32)
    expected = np.linalg.svd(matrix.astype(float), compute_uv=False)
    u, s, vh = rmt.svd_reduced(matrix, method="fast")
    np.testing.assert_allclose(s, expected, rtol=2e-4)
    np.testing.assert_allclose(rmt.svd_vals(matrix, method="fast"), expected, rtol=2e-4)
    np.testing.assert_allclose((u * s) @ vh, matrix, rtol=2e-4, atol=2e-4)
    if rmt._tpu_device is not None:
        gram = matrix.T @ matrix
        values, vectors = rmt.eig_full(gram, method="fast")
        np.testing.assert_allclose(values, expected[::-1] ** 2, rtol=5e-4)
        np.testing.assert_allclose(gram @ vectors, vectors * values, atol=1e-3)


@pytest.mark.parametrize("complex_input", [False, True], ids=["bfloat16", "lazy-conjugate"])
def test_cuda_reduced_svd_accepts_tensors_without_numpy_conversion(monkeypatch, complex_input):
    rmt, _ = load_backend(monkeypatch, cuda=True)
    torch = rmt.torch
    dtype = torch.complex128 if complex_input else torch.bfloat16
    matrix = torch.tensor([[1., 0., -2.], [0., 3., 1.]], dtype=dtype, requires_grad=True)
    if complex_input:
        matrix = (1j * matrix).conj()
    expected = matrix.detach().to(torch.complex64 if complex_input else torch.float32).numpy(force=True)
    to = torch.Tensor.to

    def place_on_cpu(tensor, *, device, dtype):
        assert device == "cuda"
        return to(tensor, device="cpu", dtype=dtype)

    monkeypatch.setattr(torch.Tensor, "to", place_on_cpu)
    monkeypatch.setattr(rmt, "_svd_reduced_accurate", unexpected_solver)
    u, s, vh = rmt.svd_reduced(matrix, method="fast")
    np.testing.assert_allclose((u * s) @ vh, expected, atol=2e-6)
    assert matrix.requires_grad and matrix.dtype == dtype


@pytest.mark.parametrize("entry", [1., 1j])
def test_leading_outlier_cannot_hide_mixed_opposite_sign_modes(monkeypatch, entry):
    rmt, _ = load_backend(monkeypatch)
    matrix = np.array([[2.**20, 0., 0.], [0., 0., entry], [0., np.conj(entry), 0.]])
    # An exact SVD. The last two right vectors mix the +1 and -1 eigenvectors.
    # These residuals are small relative to the outlier but large for the pair.
    def mixed_svd(a):
        s = np.array([2.**20, 1., 1.], dtype=np.float32)
        return a / s, s, np.eye(3, dtype=a.dtype)

    monkeypatch.setattr(rmt, "_svd_full_fast", mixed_svd)
    values, vectors = rmt.eig_full(matrix, method="fast")
    np.testing.assert_allclose(values, [-1., 1., 2.**20])
    np.testing.assert_allclose(matrix @ vectors, vectors * values, atol=1e-6)


def test_unrelated_null_bases_do_not_require_cpu_eigh(monkeypatch):
    rmt, _ = load_backend(monkeypatch)
    matrix = np.diag([8., 0., 0.])
    # The two null spaces may use independent orthonormal bases.
    def null_svd(a):
        return np.eye(3)[:, [0, 2, 1]], np.diag(a).copy(), np.eye(3)

    monkeypatch.setattr(rmt, "_svd_full_fast", null_svd)
    monkeypatch.setattr(np.linalg, "eigh", unexpected_solver)
    values, vectors = rmt.eig_full(matrix, method="fast")
    np.testing.assert_array_equal(values, [0., 0., 8.])
    np.testing.assert_allclose(matrix @ vectors, vectors * values)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(3))


def test_almost_symmetric_input_checked_before_float32_conversion(monkeypatch):
    rmt, _ = load_backend(monkeypatch)
    matrix = np.array([[2., 1.], [1. + 1e-8, 2.]])
    monkeypatch.setattr(rmt, "_to_tpu", unexpected_solver)
    values, vectors = rmt.eig_full(matrix, method="fast")
    np.testing.assert_allclose(matrix @ vectors, vectors * values, rtol=1e-12)


@pytest.mark.parametrize("error", [AttributeError("missing API"), TypeError("old signature")])
def test_incompatible_optional_accelerator_api_keeps_cpu_available(monkeypatch, error):
    rmt, _ = load_backend(monkeypatch, error=error)
    assert rmt._tpu_device is None
    np.testing.assert_allclose(rmt.svd_vals(np.diag([1., 3.]), method="fast"), [3., 1.])


@pytest.mark.parametrize("method", ["fast", "accurate"])
def test_partial_spectrum_respects_selected_backend(monkeypatch, method):
    rmt, _ = load_backend(monkeypatch)
    unused = "accurate" if method == "fast" else "fast"
    monkeypatch.setattr(rmt, f"_svd_values_{unused}", unexpected_solver)
    monkeypatch.setattr(core, "svd_values", rmt.svd_values)
    matrix = np.diag([1., 3., 5., 7.])
    params = {**DEFAULT_PARAMS, SVD_METHOD: method}
    evals, largest, smallest, _ = WeightWatcher().combined_eigenvalues(
        [matrix], 4, 4, 2, params=params)
    np.testing.assert_allclose(evals, [25., 49.])
    np.testing.assert_allclose([largest, smallest], [7., 5.])
