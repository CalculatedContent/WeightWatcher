"""Read-only synthetic attention layers for WeightWatcher."""
import os
from numbers import Integral
from pathlib import Path

import numpy as np

from .attention_sources import _disk_projections, _files, discover
from .constants import DEFAULT_PARAMS, FRAMEWORK, LAYER_TYPE, MAX_EVALS, MIN_EVALS, MAX_N
from .weightwatcher import FrameworkLayer, PyStateDictDir, WWLayer, WWLayerIterator


def configure(params, enabled, spectrum, num_heads, num_kv_heads, rotation, *, metadata=False):
    if spectrum not in ("squared", "singular"):
        raise ValueError("attention_spectrum must be 'squared' or 'singular'")
    if enabled is not True:
        raise ValueError("Attention options require attention_blocks=True")
    params.update(attention_blocks=True, attention_spectrum=spectrum,
                  num_heads=num_heads, num_kv_heads=num_kv_heads,
                  attention_metadata=metadata, attention_rotation=rotation)


def lookup(watcher, layer, params, enabled, spectrum, heads, kv_heads, rotation, *, full_product):
    """Use exactly the same names and IDs as describe() without caching payloads."""
    options = {**DEFAULT_PARAMS, **params}
    configure(options, enabled, spectrum, heads, kv_heads, rotation)
    if not ((isinstance(layer, Integral) and layer >= 0) or
            (isinstance(layer, str) and layer and not layer.startswith("-"))):
        return None
    options[MIN_EVALS] = 1
    options["attention_full_product"] = full_product
    iterator = watcher.make_layer_iterator(model=watcher.model, layers=[layer], params=options)
    return next((item for item in iterator if layer in (item.layer_id, item.name)), None)


def _rotation(rotation, block, head, pair):
    """Resolve a shared-space control without changing the source weights."""
    dim = block.head_dim
    if callable(rotation):
        rotation = rotation(block.block_id, head, pair, dim)
    matrix = np.asarray(rotation)
    if matrix.shape != (dim, dim) or matrix.dtype.kind not in "fiu":
        raise ValueError(f"attention_rotation must be a real {dim} by {dim} matrix")
    matrix = matrix.astype(float, copy=False)
    if not np.isfinite(matrix).all() or not np.allclose(
            matrix.T @ matrix, np.eye(dim), atol=1e-6, rtol=1e-6):
        raise ValueError("attention_rotation must be orthogonal")
    return matrix


def _alignment(left, right):
    """Measure agreement in the shared head space. No width-by-width SVD."""
    x, y = left.astype(float, copy=False), right.astype(float, copy=False)
    a, b = x.T @ x, y @ y.T
    n = len(a)
    k = min(5, max(1, n // 2))
    dot = np.sum(a * b)
    if np.trace(a) == 0 or np.trace(b) == 0:
        return np.nan, np.nan, np.nan
    la, u = np.linalg.eigh(a)
    lb, v = np.linalg.eigh(b)
    # A tie across the cutoff leaves the selected subspace ambiguous.
    tied = k < n and any(np.isclose(s[-k], s[-k-1], rtol=1e-7, atol=0)
                         for s in (la, lb))
    top = np.nan if tied else np.sum((u[:, -k:].T @ v[:, -k:]) ** 2) / k
    return (dot / (np.linalg.norm(a) * np.linalg.norm(b)),
            n * dot / (np.trace(a) * np.trace(b)), top)


class WWSyntheticLayer(WWLayer):
    """Expose a full product for weights/shuffling and a compact core for its ESD."""

    def __init__(self, block, head, pair, layer_id, framework, params):
        name = f"{block.name}.head.{head}.{pair}"
        source = FrameworkLayer(name, layer_id, name, longname=name,
                                the_type=LAYER_TYPE.DENSE, framework=framework)
        super().__init__(source, layer_id, make_weights=False, params=params)
        self.N = self.M = self.num_components = block.width
        self.has_weights = True
        self.head_dim = min(block.width, block.head_dim)
        self.add_column("is_synthetic", True)
        self.add_column("attention_block_id", block.block_id)
        self.add_column("attention_block_name", block.name)
        self.add_column("attention_head_id", head)
        self.add_column("attention_kv_head_id", head // (block.num_heads // block.num_kv_heads))
        self.add_column("attention_pair", pair)
        self.add_column("attention_rotated", params.get("attention_rotation") is not None)
        self.add_column("spectrum_type", params["attention_spectrum"])
        self.add_column("attention_head_dim", block.head_dim)

    def add_expected_num_evals(self, pool, conv2d_fft):
        self.add_column("num_evals", self.head_dim)

    def materialize(self, block):
        left, right = block.load_pair(self.attention_pair, self.attention_head_id)
        # L = Q1 R1, R.T = Q2 R2. Insert U *after* both QR reductions
        # so that the numerical path matches the OpenSci rotation control.
        lcore = np.linalg.qr(left.astype(float, copy=False), mode="r")
        rcore = np.linalg.qr(right.T.astype(float, copy=False), mode="r")
        if self.attention_rotated:
            u = _rotation(self.params["attention_rotation"], block,
                          self.attention_head_id, self.attention_pair)
            lcore = lcore @ u
            left = left @ u
        self.spectral_core = lcore @ rcore.T
        alignment, weighted, top = _alignment(left, right)
        self.add_column("alignment", alignment)
        self.add_column("weighted_alignment", weighted)
        self.add_column("alignment_pct", 100. * (weighted - 1.))
        self.add_column("top_k_alignment", top)
        if self.params.get("attention_full_product", True):
            self.weights = left @ right
            self.set_weight_matrices(self.weights)


class _DiskMatrix(FrameworkLayer):
    """Lazy 2-D checkpoint weight for the ordinary pass in attention mode."""
    def __init__(self, projection, layer_id):
        name = projection.key.removesuffix(".weight")
        super().__init__(name, layer_id, name, longname=name, lazy=True,
                         the_type=LAYER_TYPE.DENSE, framework=FRAMEWORK.PYSTATEDICT)
        self.projection = projection
        self.M, self.N = sorted(projection.shape)
        self.rf = 1
        self.has_weights = True

    def get_weights_and_biases(self):
        return True, self.projection.read(slice(None), slice(None)), False, None


class WWAttentionBlockIterator(WWLayerIterator):
    """Keep the existing layer loop and append two products per query head."""

    def __init__(self, model, framework, params, filters=(), layer_map=None):
        self.blocks = discover(model, params.get("num_heads"), params.get("num_kv_heads"))
        if isinstance(filters, (np.ndarray, tuple)):
            filters = list(filters)
        super().__init__(model, framework, params=params, filters=filters, layer_map=layer_map)

    def model_iter_(self, model, start_id=0, layer_map=None):
        self.next_id = start_id
        if isinstance(model, (str, os.PathLike)):
            # Preserve checkpoint order, including unused IDs for norm weights.
            path = Path(model)
            projections = [p for p, _ in _disk_projections(_files(path))
                           if p.key.endswith(".weight")]
            if path.is_dir() and layer_map is None:
                layer_map = PyStateDictDir.get_layer_map(str(path / "model*safetensors"))
            if layer_map:
                # A custom map can use layer names in place of tensor keys.
                by_key = {p.key: p for p in projections}
                if not any(key.endswith(".weight") for key in layer_map):
                    layer_map = [key + ".weight" for key in layer_map]
                projections = [by_key[key] for key in layer_map if key in by_key]
            for p in projections:
                if len(p.shape) == 2 and p.shape[0] >= 2:
                    yield _DiskMatrix(p, self.next_id)
                self.next_id += 1
            return
        for layer in super().model_iter_(model, start_id, layer_map):
            self.next_id = max(self.next_id, layer.layer_id + 1)
            yield layer

    def make_layer_iter_(self):
        for layer in self.ww_layer_iter_():
            layer.add_column("is_synthetic", False)
            yield layer
        for block in self.blocks:
            for head in range(block.num_heads):
                for pair in ("OV", "QK"):
                    layer = WWSyntheticLayer(block, head, pair, self.next_id,
                                             self.framework, self.params)
                    self.next_id += 1
                    if self.apply_filters(layer):
                        continue
                    lo, hi = self.params[MIN_EVALS], self.params[MAX_EVALS]
                    if ((lo and layer.head_dim < lo) or (hi and hi > 0 and layer.head_dim > hi)
                            or (self.params[MAX_N] and layer.N > self.params[MAX_N])):
                        continue
                    if not self.params.get("attention_metadata"):
                        layer.materialize(block)
                    yield layer
