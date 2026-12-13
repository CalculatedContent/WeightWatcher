"""Exercise import-time backend selection and TorchTPU math on CPU PyTorch."""

import importlib.util
import platform
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from weightwatcher import RMT_Util

torch = pytest.importorskip("torch")
RTOL = 2e-5
ATOL = 4e-6


def load_backend(monkeypatch, *, cuda=False, device_type="tpu", registered=True,
                 error=None, torch_installed=True):
    """Run detection in a private module without reloading the shared RMT_Util."""
    device = SimpleNamespace(type=device_type) if device_type else None
    accelerator = SimpleNamespace(
        current_accelerator=Mock(return_value=device, side_effect=error),
        current_device_index=Mock(return_value=3),
    )
    # Only device discovery is simulated. Tensor operations use real CPU kernels.
    backend = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda),
        accelerator=accelerator,
        device=Mock(return_value=torch.device("cpu")),
    )
    spec = importlib.util.spec_from_file_location(
        "weightwatcher._test_rmt", RMT_Util.__file__
    )
    rmt = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "torch", backend if torch_installed else None)
        patch.setitem(sys.modules, "torch_tpu", SimpleNamespace() if registered else None)
        spec.loader.exec_module(rmt)
    if torch_installed:
        rmt.torch = torch
    return rmt, backend


@pytest.fixture
def tpu(monkeypatch):
    rmt, backend = load_backend(monkeypatch)
    backend.accelerator.current_accelerator.assert_called_once_with(check_available=True)
    backend.accelerator.current_device_index.assert_called_once_with()
    backend.device.assert_called_once_with("tpu", 3)
    assert rmt._tpu_device == torch.device("cpu")
    return rmt


@pytest.mark.parametrize("options", [
    pytest.param({"torch_installed": False}, id="no-pytorch"),
    pytest.param({"registered": False}, id="missing-torch-tpu"),
    pytest.param({"device_type": None}, id="no-device"),
    pytest.param({"device_type": "xpu"}, id="other-accelerator"),
    pytest.param({"error": RuntimeError("no runtime")}, id="runtime-error"),
    pytest.param({"error": OSError("driver unavailable")}, id="driver-error"),
])
def test_cpu_fallback(monkeypatch, options):
    rmt, backend = load_backend(monkeypatch, **options)
    assert rmt._tpu_device is None
    backend.accelerator.current_device_index.assert_not_called()
    for name in ("eig_full", "svd_full", "svd_vals", "svd_lowrank", "svd_values", "smooth_W"):
        assert getattr(rmt, f"_{name}_fast") is getattr(rmt, f"_{name}_accurate")
    np.testing.assert_allclose(rmt.svd_vals(np.diag([-2., 3.]), method="fast"), [3, 2])


def test_cuda_has_priority_without_probing_tpu(monkeypatch):
    rmt, backend = load_backend(monkeypatch, cuda=True)
    backend.accelerator.current_accelerator.assert_not_called()
    assert rmt._tpu_device is None
    assert rmt._cuda_available
    assert rmt._svd_vals_fast is not rmt._svd_vals_accurate


def unexpected_solver(*args, **kwargs):
    pytest.fail("unexpected solver invocation")


def test_non_arm_mac_accelerate_detection_returns_false(monkeypatch):
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(RMT_Util, "check_accelerate", unexpected_solver)
    assert RMT_Util.has_mac_accelerate() is False


def test_accurate_is_still_default_on_tpu(tpu, monkeypatch):
    monkeypatch.setattr(tpu, "_to_tpu", unexpected_solver)
    matrix = np.diag([-3., 2., 1.])
    np.testing.assert_allclose(tpu.svd_vals(matrix), [3, 2, 1])
    np.testing.assert_allclose(tpu.svd_full(matrix, method="accurate")[1], [3, 2, 1])
    np.testing.assert_allclose(np.sort(tpu.eig_full(matrix)[0]), [-3, 1, 2])


@pytest.mark.parametrize("shape, complex_input", [
    ((5, 3), False),
    ((3, 5), True),
    ((2, 3, 5), False),
    ((2, 5, 3), True),
    ((2, 2, 3, 3), False),
])
def test_full_and_truncated_reconstruction(tpu, shape, complex_input):
    rng = np.random.default_rng(17)
    matrix = rng.standard_normal(shape)
    if complex_input:
        matrix = matrix + 1j * rng.standard_normal(shape)
    matrix = matrix[..., ::-1]  # Negative strides require conversion before torch.as_tensor.
    original = matrix.copy()
    batch, (m, n) = shape[:-2], shape[-2:]
    r = min(m, n)
    ref_u, ref_s, ref_vh = np.linalg.svd(matrix, full_matrices=False)
    u, s, vh = tpu.svd_full(matrix, method="fast")
    assert u.shape == batch + (m, m)
    assert vh.shape == batch + (n, n)
    assert u.dtype == vh.dtype == (np.complex64 if complex_input else np.float32)
    assert s.dtype == np.float32
    np.testing.assert_allclose(s, ref_s, rtol=RTOL, atol=ATOL)
    reconstructed = (u[..., :r] * s[..., None, :]) @ vh[..., :r, :]
    np.testing.assert_allclose(reconstructed, original, rtol=RTOL, atol=ATOL)

    for k in (np.int64(2), r):
        u, s, vh = tpu.svd_lowrank(matrix, k, method="fast")
        assert u.shape == batch + (m, k)
        assert vh.shape == batch + (k, n)
        np.testing.assert_allclose(s, ref_s[..., :k], rtol=RTOL, atol=ATOL)
        expected = (ref_u[..., :k] * ref_s[..., None, :k]) @ ref_vh[..., :k, :]
        np.testing.assert_allclose((u * s[..., None, :]) @ vh, expected, rtol=RTOL, atol=ATOL)
        smoothed = tpu.smooth_W_switch(matrix, k, method="fast")
        np.testing.assert_allclose(smoothed, expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_array_equal(matrix, original)


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16, torch.complex128])
def test_values_only_detaches_tensor_and_skips_vectors(tpu, monkeypatch, dtype):
    matrix = torch.tensor([[0, -1, 0], [3, 0, 0]], dtype=dtype, requires_grad=True)
    if matrix.is_complex():
        matrix = matrix * 1j
    monkeypatch.setattr(torch.linalg, "svd", unexpected_solver)
    values = tpu.svd_vals(matrix, method="fast")
    assert values.dtype == np.float32
    np.testing.assert_allclose(values, [3, 1], rtol=RTOL)
    np.testing.assert_allclose(tpu.svd_values(matrix, 1, method="fast"), [3], rtol=RTOL)
    assert matrix.requires_grad


@pytest.mark.parametrize("solver", ["svd_full", "eig_full"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16, torch.complex128])
def test_full_solvers_accept_tensor_inputs(tpu, monkeypatch, solver, dtype):
    requires_grad = dtype != torch.bfloat16
    if dtype == torch.complex128:
        # A lazy conjugate view requires resolving the conjugate bit for NumPy.
        matrix = torch.tensor([[0, 2j], [-2j, 3]], dtype=dtype, requires_grad=True).conj()
        expected = np.array([[0, -2j], [2j, 3]])
    else:
        matrix = torch.tensor([[0, 2], [2, 3]], dtype=dtype, requires_grad=requires_grad)
        expected = np.array([[0., 2.], [2., 3.]])
    trace = Mock()
    monkeypatch.setattr(tpu, "trace_event", trace)
    if solver == "svd_full":
        u, values, vh = tpu.svd_full(matrix, method="fast")
        np.testing.assert_allclose(values, [4, 1], rtol=RTOL)
        np.testing.assert_allclose((u * values) @ vh, expected, rtol=RTOL, atol=ATOL)
        assert [call.kwargs["matrix_shape"] for call in trace.call_args_list] == [(2, 2)] * 2
    else:
        values, vectors = tpu.eig_full(matrix, method="fast")
        np.testing.assert_allclose(values, [-1, 4], rtol=RTOL)
        np.testing.assert_allclose(expected @ vectors, vectors * values, rtol=RTOL, atol=ATOL)
    assert matrix.requires_grad == requires_grad


def test_zero_rank_batched_complex_needs_no_solver(tpu, monkeypatch):
    monkeypatch.setattr(torch.linalg, "svd", unexpected_solver)
    monkeypatch.setattr(torch.linalg, "svdvals", unexpected_solver)
    matrix = np.ones((2, 4, 3), dtype=np.complex128)
    u, s, vh = tpu.svd_lowrank(matrix, 0, method="fast")
    assert (u.shape, s.shape, vh.shape) == ((2, 4, 0), (2, 0), (2, 0, 3))
    assert s.dtype == np.float32
    assert tpu.svd_values(matrix, 0, method="fast").shape == (2, 0)
    np.testing.assert_array_equal(tpu.smooth_W_switch(matrix, 0, method="fast"),
                                  np.zeros_like(matrix))


@pytest.mark.parametrize("rank, error", [(-1, ValueError), (4, ValueError), (1.5, TypeError)])
def test_invalid_rank_rejected_before_transfer(tpu, monkeypatch, rank, error):
    monkeypatch.setattr(tpu, "_to_tpu", unexpected_solver)
    for solver in (tpu.svd_lowrank, tpu.svd_values, tpu.smooth_W_switch):
        with pytest.raises(error):
            solver(np.ones((2, 3, 5)), rank, method="fast")


@pytest.mark.parametrize("matrix", [
    pytest.param(np.array([[4., 2.], [2., 1.]]), id="rank-deficient-gram"),
    pytest.param(np.zeros((3, 3)), id="zero"),
    pytest.param(np.array([[1, 2j], [-2j, -4]]), id="complex-indefinite"),
    pytest.param(np.stack([np.diag([1., -7., 4.]), np.diag([-1., 9., -2.])]),
                 id="batched-different-order"),
])
def test_hermitian_signed_eigenpairs_from_svd(tpu, monkeypatch, matrix):
    expected = np.linalg.eigvalsh(matrix)
    monkeypatch.setattr(np.linalg, "eigh", unexpected_solver)
    monkeypatch.setattr(tpu, "_eig_full_accurate", unexpected_solver)
    values, vectors = tpu.eig_full(matrix, method="fast")
    np.testing.assert_allclose(values, expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(matrix @ vectors, vectors * values[..., None, :],
                               rtol=RTOL, atol=ATOL)
    gram = vectors.conj().swapaxes(-1, -2) @ vectors
    np.testing.assert_allclose(gram, np.broadcast_to(np.eye(matrix.shape[-1]), gram.shape),
                               rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("entry, dtype", [(1, np.float64), (1j, np.complex128)])
def test_mixed_opposite_signs_fall_back_to_double_eigh(tpu, monkeypatch, entry, dtype):
    matrix = np.array([[0, entry], [np.conj(entry), 0]],
                      dtype=np.float32 if entry == 1 else np.complex64)
    # Both singular values are 1. U=A and V=I give an exact SVD whose right
    # singular vectors are mixtures of the two opposite eigenvectors.
    def mixed_svd(a):
        return a.copy(), np.ones(2, dtype=np.float32), np.eye(2, dtype=a.dtype)

    monkeypatch.setattr(tpu, "_svd_full_fast", mixed_svd)
    eigh = Mock(wraps=np.linalg.eigh)
    monkeypatch.setattr(np.linalg, "eigh", eigh)
    values, vectors = tpu.eig_full(matrix, method="fast")
    eigh.assert_called_once()
    assert eigh.call_args[0][0].dtype == dtype
    np.testing.assert_allclose(values, [-1, 1])
    np.testing.assert_allclose(matrix @ vectors, vectors * values, atol=1e-12)


def test_non_hermitian_uses_general_eigensolver(tpu, monkeypatch):
    monkeypatch.setattr(tpu, "_svd_full_fast", unexpected_solver)
    matrix = np.array([[0., -1.], [1., 0.]])
    values, vectors = tpu.eig_full(matrix, method="fast")
    np.testing.assert_allclose(np.sort_complex(values), [-1j, 1j])
    np.testing.assert_allclose(matrix @ vectors, vectors * values, atol=1e-12)
