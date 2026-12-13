"""Independent numerical checks for paired singular vectors on CPU."""
import numpy as np
import pytest
from scipy.linalg import hadamard

from weightwatcher import WeightWatcher
from weightwatcher.RMT_Util import svd_reduced
from weightwatcher.constants import FAILED
from tests.test_singular_vectors import Layer, params


METRICS = ("vec_entropy", "loc_ratio", "part_ratio")


def analyze(layer):
    return WeightWatcher().apply_analyze_eigenvectors(layer, params("accurate"))


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("complex_input", [False, True])
def test_rank_one_metrics_have_closed_forms(transpose, complex_input):
    # The left and right vectors have norms 5 and 13. Their histogram
    # frequencies are (1/2, 1/4, 1/4) and (1/3, 1/3, 1/3), respectively.
    left = np.array([3., 4j if complex_input else -4., 0., 0.])
    right = np.array([0., -5., 12j if complex_input else 12.])
    w = np.outer(left, right.conj())
    expected = [
        (4, 1.5 * np.log(2), 7 / 4, 5 / (3**4 + 4**4)**.25),
        (3, np.log(3), 17 / 12, 13 / (5**4 + 12**4)**.25),
    ]
    if transpose:
        w = w.conj().T
        expected.reverse()
    layer = Layer([w])
    layer.num_components = 1
    rows = analyze(layer)
    assert len(rows) == 1
    row = rows.iloc[0]
    assert row.singular_value == pytest.approx(65.)
    assert row.eigenvalue == pytest.approx(65**2)
    for side, values in zip(("u", "v"), expected):
        actual = [row[f"{side}_{name}"] for name in ("length", *METRICS)]
        np.testing.assert_allclose(actual, values, rtol=0, atol=1e-8)


@pytest.mark.parametrize("transpose", [False, True])
def test_uniform_magnitudes_do_not_amplify_roundoff_into_entropy(transpose):
    # Distinct singular values fix the vectors up to sign. A Hadamard column
    # has constant magnitude, so SVD roundoff cannot create extra occupied bins.
    w = hadamard(4) @ np.diag([4., 3., 2., 1.])
    rows = analyze(Layer([w.T if transpose else w]))
    flat, sparse = ("v", "u") if transpose else ("u", "v")
    np.testing.assert_allclose(rows[f"{flat}_vec_entropy"], 0., atol=1e-8)
    np.testing.assert_allclose(rows[f"{flat}_loc_ratio"], 4.)
    np.testing.assert_allclose(rows[f"{flat}_part_ratio"], np.sqrt(2))
    h = -.75 * np.log(.75) - .25 * np.log(.25)
    np.testing.assert_allclose(rows[f"{sparse}_vec_entropy"], h, atol=1e-8)


def test_small_resolvable_magnitude_difference_survives_roundoff_guard():
    w = np.array([[1., 1., 1., 1. + 1e-6]])
    row = analyze(Layer([w])).iloc[0]
    expected = -.75 * np.log(.75) - .25 * np.log(.25)
    assert row.v_vec_entropy == pytest.approx(expected, abs=1e-8)


@pytest.mark.parametrize("shape", [(3, 8), (8, 3), (5, 5)])
@pytest.mark.parametrize("complex_input", [False, True])
def test_phase_permutation_and_adjoint_symmetry(shape, complex_input):
    rng = np.random.default_rng(203)
    w = rng.normal(size=shape)
    if complex_input:
        w = w + 1j * rng.normal(size=shape)
    phase = [rng.choice([1., -1., 1j, -1j] if complex_input else [1., -1.], n)
             for n in shape]
    transformed = w[::-1, ::-1] * phase[0][:, None] * phase[1]
    # Keep the cutoff away from eigenvalues when testing basis transformations.
    eigenvalues = np.linalg.svd(w, compute_uv=False)**2
    xmin = eigenvalues[:2].mean()
    baseline, permuted, adjoint = [analyze(Layer([x], xmin=xmin))
                                   for x in (w, transformed, w.conj().T)]
    for other in (permuted, adjoint):
        np.testing.assert_array_equal(other.region, baseline.region)
        np.testing.assert_allclose(other.eigenvalue, baseline.eigenvalue)
    for side, opposite in (("u", "v"), ("v", "u")):
        for metric in ("length", *METRICS):
            key = f"{side}_{metric}"
            np.testing.assert_allclose(permuted[key], baseline[key], atol=1e-8)
            np.testing.assert_allclose(adjoint[f"{opposite}_{metric}"], baseline[key], atol=1e-8)


@pytest.mark.parametrize("shape", [(2, 7), (7, 2), (1, 4), (4, 1)])
def test_zero_matrix_only_reports_paired_modes(shape):
    layer = Layer([np.zeros(shape)], xmin=1.)
    rows = analyze(layer)
    assert len(rows) == min(shape) == layer.num_vector_modes
    np.testing.assert_array_equal(rows.eigenvalue, 0.)
    assert layer.num_bulk_vector_modes == min(shape)
    assert layer.num_tail_vector_modes == 0
    for side in ("u", "v"):
        for name in METRICS:
            assert np.isfinite(rows[f"{side}_{name}"]).all()
            assert np.isnan(getattr(layer, f"tail_mean_{side}_{name}"))
            assert np.isnan(getattr(layer, f"tail_var_{side}_{name}"))


@pytest.mark.parametrize("shape", [(4, 7), (7, 4)])
def test_repeated_singular_values_preserve_complex_subspaces(shape):
    # Degenerate modes can rotate freely. Compare their projectors rather
    # than individual vectors or their basis-dependent localization scores.
    rng = np.random.default_rng(319)
    left, right = [np.linalg.qr(rng.normal(size=(n, 2)) + 1j * rng.normal(size=(n, 2)))[0]
                   for n in shape]
    w = 3 * left @ right.conj().T
    w.flags.writeable = False
    u, s, vh = svd_reduced(w, method="accurate")
    np.testing.assert_allclose(s, [3., 3., 0., 0.], atol=1e-12)
    for vectors, basis in ((u, left), (vh.conj().T, right)):
        np.testing.assert_allclose(vectors.conj().T @ vectors, np.eye(4), atol=1e-12)
        selected = vectors[:, :2]
        np.testing.assert_allclose(selected @ selected.conj().T, basis @ basis.conj().T,
                                   atol=1e-12)
    np.testing.assert_allclose((u * s) @ vh, w, atol=1e-12)


@pytest.mark.parametrize("backend", ["cuda", "tpu"])
@pytest.mark.parametrize("complex_input", [False, True])
def test_fast_reduced_factors_with_cpu_placement(monkeypatch, backend, complex_input):
    # Use the same private backend loader as the full solver tests. Only
    # placement changes, so the actual reduced factorization runs on CPU.
    from tests.test_spectral_backends_cpu import load_backend, unexpected_solver

    rmt, _ = load_backend(monkeypatch, cuda=backend == "cuda")
    monkeypatch.setattr(rmt, "_svd_reduced_accurate", unexpected_solver)
    if backend == "cuda":
        as_tensor = rmt.torch.as_tensor

        def place_on_cpu(data, *, device):
            assert device == "cuda"
            return as_tensor(data, device="cpu")

        monkeypatch.setattr(rmt.torch, "as_tensor", place_on_cpu)
    w = np.random.default_rng(80).normal(size=(4, 7))
    if complex_input:
        w = w + 1j * w[::-1]
    w = w[:, ::-1]
    u, s, vh = rmt.svd_reduced(w, method="fast")
    assert (u.shape, s.shape, vh.shape) == ((4, 4), (4,), (4, 7))
    assert u.dtype == vh.dtype == (np.complex64 if complex_input else np.float32)
    assert s.dtype == np.float32
    np.testing.assert_allclose((u * s) @ vh, w, atol=5e-6, rtol=2e-5)


def test_pool_preserves_matrix_and_mode_ids_at_ties():
    layer = Layer([np.diag([7., 3., 3., 0.]), np.diag([9., 3.])], xmin=9.)
    rows = analyze(layer)
    np.testing.assert_array_equal(rows.eigenvalue, [0., 9., 9., 9., 49., 81.])
    assert list(zip(rows.matrix_id, rows["mode"])) == [
        (0, 3), (0, 1), (0, 2), (1, 1), (0, 0), (1, 0),
    ]
    assert rows.region.tolist() == ["bulk"] + ["tail"] * 5


def test_partial_spectrum_is_truncated_per_matrix_before_pooling():
    layer = Layer([np.diag([10., 8., 7.]), np.diag([4., 3., 2.]), np.array([[1.]])])
    layer.num_components = 2
    rows = analyze(layer)
    np.testing.assert_array_equal(rows.singular_value, [1., 3., 4., 8., 10.])
    assert list(zip(rows.matrix_id, rows["mode"])) == [
        (2, 0), (1, 1), (1, 0), (0, 1), (0, 0),
    ]


def test_pooled_statistics_weight_each_mode_and_choose_the_smaller_side_per_matrix():
    rng = np.random.default_rng(32)
    matrices = [rng.normal(size=shape) for shape in ((7, 3), (2, 8), (3, 3))]
    layer = Layer(matrices, xmin=4.)
    rows = analyze(layer)
    assert rows.groupby("matrix_id").size().tolist() == [3, 2, 3]
    # The matrices contribute unequal numbers of modes to the population.
    for metric in METRICS:
        for side in ("u", "v"):
            values = rows[f"{side}_{metric}"]
            assert getattr(layer, f"mean_{side}_{metric}") == pytest.approx(values.mean())
            assert getattr(layer, f"var_{side}_{metric}") == pytest.approx(values.var(ddof=0))
        for region in ("bulk", "tail"):
            part = rows[rows.region == region]
            assert len(part) >= 2
            for side in ("u", "v"):
                values = part[f"{side}_{metric}"]
                assert getattr(layer, f"{region}_mean_{side}_{metric}") == pytest.approx(values.mean())
                assert getattr(layer, f"{region}_var_{side}_{metric}") == pytest.approx(values.var(ddof=0))
            # The tall matrix uses V, the wide and square matrices use U.
            values = part[f"u_{metric}"].where(part.matrix_id != 0, part[f"v_{metric}"])
            assert getattr(layer, f"{region}_mean_{metric}") == pytest.approx(np.mean(values))
            assert getattr(layer, f"{region}_var_{metric}") == pytest.approx(np.var(values))


def test_failed_status_overrides_stale_positive_xmin():
    layer = Layer([np.diag([4., 2., 1.])], xmin=2., status=FAILED)
    rows = analyze(layer)
    assert rows.xmin.isna().all()
    assert (rows.region == "unclassified").all()
    assert layer.num_vector_modes == 3
    assert not hasattr(layer, "num_tail_vector_modes")
    assert not hasattr(layer, "num_bulk_vector_modes")


@pytest.mark.parametrize("shape", [(), (3,), (2, 3, 4)])
def test_invalid_matrix_shape_rejected(shape):
    layer = Layer([np.eye(2)])
    layer.Wmats = np.zeros(shape)
    with pytest.raises(ValueError, match="two-dimensional"):
        analyze(layer)
