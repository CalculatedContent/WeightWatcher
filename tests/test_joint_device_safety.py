"""Device-executed joint-estimator objective and Jacobian regressions.

No test is allowed to pass by silently using NumPy when a requested native
JAX device is absent. With WW_REQUIRE_PL_BACKEND set, absence is an error.
"""
import os

import numpy as np
import pytest
from scipy.optimize import least_squares

from weightwatcher.WW_fit_backends import DeviceResidual, resolve_backend


def native_device(name):
    pytest.importorskip("jax")
    try:
        device = resolve_backend(name)
    except RuntimeError as exc:
        if os.environ.get("WW_REQUIRE_PL_BACKEND") == name:
            pytest.fail(str(exc))
        pytest.skip(str(exc))
    assert device.name == name
    assert device.device.platform == ("cpu" if name == "jax_cpu" else name)
    return device


def polynomial(p, scale):
    import jax.numpy as jnp
    return jnp.stack((scale * p[0]**2, p[0] + p[1]**2))


@pytest.mark.parametrize("name", ["jax_cpu", "gpu", "tpu"])
def test_device_outputs_are_writable_and_repeatable(name):
    device = native_device(name)
    model = DeviceResidual(polynomial, device, (3.,), [0., 0.], [1., 2.])
    p = np.array([.65, .8], dtype=np.float64)
    first, second = model(p), model(p)
    assert first.dtype == np.dtype("float64")
    assert first.flags.writeable
    assert first.shape == (2,)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(first, [3 * .65**2, .65 + .8**2],
                               rtol=.002, atol=.003)
    assert model.jac(p).flags.writeable


@pytest.mark.parametrize("name", ["jax_cpu", "gpu", "tpu"])
@pytest.mark.parametrize("position", ["interior", "lower", "upper"])
def test_native_numerical_jacobian_at_parameter_bounds(name, position):
    device = native_device(name)
    model = DeviceResidual(polynomial, device, (3.,), [0., 0.], [1., 2.])
    p = np.array({"interior": [.7, .8], "lower": [0., .5],
                  "upper": [1., .5]}[position], dtype=float)
    expected = np.array([[6 * p[0], 0.], [1., 2 * p[1]]])
    np.testing.assert_allclose(model.jac(p), expected, atol=.04, rtol=.04)


@pytest.mark.parametrize("name", ["jax_cpu", "gpu", "tpu"])
def test_actual_scipy_robust_solver_can_modify_jax_residuals(name):
    """Integration test for the original read-only JAX/SciPy regression."""
    device = native_device(name)

    def root(p, gain):
        import jax.numpy as jnp
        return jnp.stack((gain * (p[0] - .3),
                          p[1]**2 - 1.44, .3 * (p[0] - .3)))

    worker = DeviceResidual(root, device, (2.,), [.01, .1], [.99, 2.])
    fit = least_squares(worker, [.55, 1.5], jac=worker.jac,
                        bounds=([.01, .1], [.99, 2.]),
                        loss="soft_l1", max_nfev=80)
    assert fit.success
    np.testing.assert_allclose(fit.x, [.3, 1.2], rtol=.02, atol=.02)
    assert np.linalg.norm(worker(fit.x)) < .02


@pytest.mark.parametrize("name", ["jax_cpu", "gpu", "tpu"])
def test_dtype_and_kernel_arguments_use_requested_hardware(name):
    device = native_device(name)
    worker = DeviceResidual(polynomial, device, (3.,), [0., 0.], [1., 2.])
    assert worker.args[0].device.platform == (
        "cpu" if name == "jax_cpu" else name)
    jax = pytest.importorskip("jax")
    expected = "float64" if jax.config.jax_enable_x64 and name != "tpu" else "float32"
    assert np.dtype(device.dtype).name == expected
    assert np.isfinite(worker([.25, .5])).all()


@pytest.mark.parametrize("name", ["garbage", "cuda", "opencl", "numpy"])
def test_unsupported_backend_selection_fails_loudly(name):
    with pytest.raises(ValueError, match="pl_backend"):
        resolve_backend(name)


def test_explicit_cpu_does_not_require_jax():
    assert resolve_backend("cpu") is None


@pytest.mark.parametrize("unavailable", ["gpu", "tpu"])
def test_explicit_accelerator_never_falls_back_to_cpu(monkeypatch, unavailable):
    jax = pytest.importorskip("jax")
    monkeypatch.setattr(jax, "devices", lambda *args: [])
    assert resolve_backend("auto") is None
    with pytest.raises(RuntimeError, match="No JAX device"):
        resolve_backend(unavailable)


@pytest.mark.parametrize("name", ["jax_cpu", "gpu", "tpu"])
def test_native_device_residual_agrees_with_numpy(name):
    device = native_device(name)
    worker = DeviceResidual(polynomial, device, (3.,), [0., 0.], [1., 2.])
    for x in ([.2, .3], [.4, .7], [.9, 1.4]):
        np.testing.assert_allclose(worker(x),
                                   [3 * x[0]**2, x[0] + x[1]**2],
                                   atol=.005, rtol=.002)
