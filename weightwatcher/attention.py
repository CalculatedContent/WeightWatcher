"""Read-only synthetic attention layers for WeightWatcher."""
import os
from itertools import count
from numbers import Integral
from pathlib import Path

import numpy as np

from .attention_sources import Block, _disk_projections, _files, discover
from .mlp_sources import MLPBlock, discover_mlp
from .constants import DEFAULT_PARAMS, FRAMEWORK, LAYER_TYPE, MAX_EVALS, MIN_EVALS, MAX_N
from .weightwatcher import FrameworkLayer, PyStateDictDir, WWLayer, WWLayerIterator


def configure(params, enabled, spectrum, num_heads, num_kv_heads, rotation, *, metadata=False, mlp_blocks=None):
    if spectrum not in ("squared", "singular"):
        raise ValueError("attention_spectrum must be 'squared' or 'singular'")
    if enabled is not True:
        raise ValueError("Attention options require attention_blocks=True")
    if mlp_blocks is not None and type(mlp_blocks) is not bool:
        raise ValueError("mlp_blocks must be a boolean or None")
    params.update(attention_blocks=True, mlp_blocks=mlp_blocks is not False,
                  attention_spectrum=spectrum,
                  num_heads=num_heads, num_kv_heads=num_kv_heads,
                  attention_metadata=metadata, attention_rotation=rotation)


def lookup(watcher, layer, params, enabled, spectrum, heads, kv_heads, rotation, *, full_product, mlp_blocks=None):
    """Use exactly the same names and IDs as describe() without caching payloads."""
    options = {**DEFAULT_PARAMS, **params}
    configure(options, enabled, spectrum, heads, kv_heads, rotation, mlp_blocks=mlp_blocks)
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


def _parent(block):
    # Direct projections can live on the transformer layer itself. In that case
    # keep the entire path so layers.0 and layers.1 never share a bundle.
    parent, _, leaf = block.name.rpartition(".")
    if leaf.lower() in ("self_attn", "attn", "attention", "self_attention", "cross_attn",
                        "cross_attention", "mlp", "swiglu", "ffn", "feed_forward"):
        return parent or "<root>"
    return block.name


def _mark(layer, block=None, *, synthetic=False, role=None, source=None, mlp=None):
    """Keep provenance on each row even if its neighbors were filtered out."""
    layer.add_column("is_attention", block is not None)
    layer.add_column("is_synthetic", synthetic)
    layer.add_column("attention_block_id", block.block_id if block else None)
    layer.add_column("attention_block_name", block.name if block else None)
    layer.add_column("attention_projection", role if block else None)
    layer.add_column("attention_source", source if block else None)
    layer.add_column("is_mlp", mlp is not None)
    layer.add_column("mlp_block_id", mlp.block_id if mlp else None)
    layer.add_column("mlp_block_name", mlp.name if mlp else None)
    layer.add_column("mlp_projection", role if mlp else None)
    layer.add_column("mlp_source", source if mlp else None)
    layer.add_column("mlp_activation", mlp.activation if mlp else None)
    layer.add_column("transformer_block_name", _parent(block or mlp) if block or mlp else None)
    return layer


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
        _mark(self, block, synthetic=True)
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


class WWJointMLPLayer(WWLayer):
    """The joint spectrum is already in Gram units, including the width divisor."""

    def __init__(self, block, layer_id, framework, params):
        name = f"{block.name}.joint"
        source = FrameworkLayer(name, layer_id, name, longname=name,
                                the_type=LAYER_TYPE.DENSE, framework=framework)
        super().__init__(source, layer_id, make_weights=False, params=params)
        self.N = self.M = self.num_components = block.width
        self.has_weights = True
        _mark(self, mlp=block, role="joint", synthetic=True)
        self.add_column("spectrum_type", "covariance")

    def materialize(self, block):
        covariance = block.covariance()
        # Keep the same symmetric eigensolver in fit-only and full scans.
        # In particular, do not square this covariance a second time.
        values = np.linalg.eigvalsh(covariance)
        if not np.isfinite(values).all() or values[0] < -1e-7 * abs(values[-1]):
            raise ValueError(f"Invalid joint covariance for {block.name}")
        self.gram_evals = np.maximum(values, 0.) / block.width
        if self.params.get("attention_full_product", True):
            # The canonical symmetric square root is a W with W.T @ W = C / width.
            # Only weights, entry statistics, shuffles and vectors need this matrix.
            eig, basis = np.linalg.eigh(covariance)
            self.weights = (basis * np.sqrt(np.maximum(eig, 0.) / block.width)) @ basis.T
            self.set_weight_matrices(self.weights)


class _ProjectionLayer(FrameworkLayer):
    """Lazy native matrix, including a slice of a packed attention weight."""

    def __init__(self, projection, layer_id, framework, name=None):
        name = name or projection.key.removesuffix(".weight")
        super().__init__(name, layer_id, name, longname=name, lazy=True,
                         the_type=LAYER_TYPE.DENSE, framework=framework)
        self.projection = projection
        self.M, self.N = sorted(projection.shape)
        self.rf = 1
        self.has_weights = True

    def get_weights_and_biases(self):
        return True, self.projection.read(slice(None), slice(None)), False, None


def _disk_slots(path, layer_map):
    """Use the checkpoint order for ordinary layers and the first sight of each block."""
    projections = [p for p, _ in _disk_projections(_files(path))]
    if path.is_dir() and layer_map is None:
        layer_map = PyStateDictDir.get_layer_map(str(path / "model*safetensors"))
    if layer_map:
        by_key = {p.key: p for p in projections}
        keys = (key if key in by_key else key + ".weight" for key in layer_map)
        projections = [by_key[key] for key in keys if key in by_key]
    for p in projections:
        yield p.key, p


class WWAttentionBlockIterator(WWLayerIterator):
    """Emit each complete block once, with its products before the next layer."""

    def __init__(self, model, framework, params, filters=(), layer_map=None):
        self.blocks = discover(model, params.get("num_heads"), params.get("num_kv_heads"))
        self.mlps = discover_mlp(model) if params.get("mlp_blocks", True) else []
        if isinstance(filters, (np.ndarray, tuple)):
            filters = list(filters)
        super().__init__(model, framework, params=params, filters=filters, layer_map=layer_map)

    def model_iter_(self, model, start_id=0, layer_map=None):
        # Match by full checkpoint key or the actual module. Short names recur
        # in every transformer block. A single Keras container can own several.
        disk = isinstance(model, (str, os.PathLike))
        anchors = {}
        # Pair siblings by their full owning path, never by a repeated integer
        # depth. Shards can contain an MLP weight before the first attention key.
        groups = {}
        blocks = self.blocks + self.mlps
        for block in blocks:
            groups.setdefault(_parent(block), []).append(block)
        for block in blocks:
            siblings = groups[_parent(block)]
            # Opaque containers can expose several distinct attention modules.
            # Preserve their existing order unless an MLP shares this path.
            bundle = siblings if any(isinstance(b, MLPBlock) for b in siblings) else [block]
            for p in block.projections:
                if disk:
                    key = p.key
                elif self.framework == FRAMEWORK.KERAS:
                    key = id(p.keras_anchor)
                else:
                    key = id(model.get_submodule(p.key.rpartition(".")[0]))
                for member in bundle:
                    anchors.setdefault(key, {})[id(member)] = member

        if disk:
            slots = _disk_slots(Path(model), layer_map)
        else:
            native = super().model_iter_(model, start_id, layer_map)
            slots = ((id(layer.layer), layer) for layer in native)

        emitted = set()
        self.ids = count(start_id)
        for key, source in slots:
            if key in anchors:
                for block in anchors[key].values():
                    if id(block) not in emitted:
                        emitted.add(id(block))
                        yield block
                continue
            if disk:
                if not key.endswith(".weight"):
                    continue
                # Preserve reserved IDs for norms and other non-matrix tensors.
                layer_id = next(self.ids)
                if len(source.shape) == 2 and source.shape[0] >= 2:
                    yield _ProjectionLayer(source, layer_id, FRAMEWORK.PYSTATEDICT)
            else:
                source.layer_id = next(self.ids)
                source.plot_id = str(source.layer_id)
                yield source

    def make_layer_iter_(self):
        for source in self.model_iter:
            if isinstance(source, Block):
                yield from self._block_layers(source)
            elif isinstance(source, MLPBlock):
                yield from self._mlp_layers(source)
            else:
                for layer in self.ww_layer_iter_((source,)):
                    yield _mark(layer)

    def _mlp_layers(self, block):
        for role, p in zip(block.roles, block.projections):
            native = _ProjectionLayer(p, next(self.ids), self.framework)
            for layer in self.ww_layer_iter_((native,)):
                yield _mark(layer, mlp=block, role=role, source=p.key)

        layer = WWJointMLPLayer(block, next(self.ids), self.framework, self.params)
        if self.apply_filters(layer) or not self.layer_supported(layer):
            return
        if not self.params.get("attention_metadata"):
            layer.materialize(block)
        yield layer

    def _block_layers(self, block):
        # Reserve every ID before applying name, ID or size filters. Discovery
        # has already resolved the four projections across any shard boundaries.
        fused = block.projections[0].key == block.projections[1].key
        for role, p in zip("QKVO", block.projections):
            name = f"{block.name}.{role.lower()}_proj" if fused and role != "O" else None
            native = _ProjectionLayer(p, next(self.ids), self.framework, name)
            for layer in self.ww_layer_iter_((native,)):
                yield _mark(layer, block, role=role, source=p.key)

        lo, hi = self.params[MIN_EVALS], self.params[MAX_EVALS]
        for head in range(block.num_heads):
            for pair in ("OV", "QK"):
                layer = WWSyntheticLayer(block, head, pair, next(self.ids),
                                         self.framework, self.params)
                if self.apply_filters(layer):
                    continue
                if ((lo and layer.head_dim < lo) or (hi and hi > 0 and layer.head_dim > hi)
                        or (self.params[MAX_N] and layer.N > self.params[MAX_N])):
                    continue
                if not self.params.get("attention_metadata"):
                    layer.materialize(block)
                yield layer
