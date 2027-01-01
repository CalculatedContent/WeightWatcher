"""Read-only attention descriptors. Discovery reads shapes, never tensor payloads."""
from dataclasses import dataclass, field, replace
from functools import partial
import json
import os
from pathlib import Path
import re
from typing import Callable
import warnings

import numpy as np


@dataclass(frozen=True)
class _Projection:
    key: str
    shape: tuple
    read: Callable
    # The object exposed by KerasLayer.get_layer_iterator, including when
    # several projections belong to one opaque native container.
    keras_anchor: object = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Block:
    """Projection descriptors in PyTorch (output, input) convention."""
    name: str
    block_id: int
    width: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    projections: tuple

    @property
    def source_names(self):
        return tuple(p.key for p in self.projections)

    def load_pair(self, pair, head):
        """Read only the requested head, including its shared KV group."""
        if not isinstance(head, (int, np.integer)) or not 0 <= head < self.num_heads:
            raise IndexError("Invalid query head")
        r = self.head_dim
        kv = head // (self.num_heads // self.num_kv_heads)
        rows = slice(head * r, (head + 1) * r)
        shared = slice(kv * r, (kv + 1) * r)
        q, k, v, o = self.projections
        if pair == "OV":
            left, right = o.read(slice(None), rows), v.read(shared, slice(None))
        elif pair == "QK":
            left, right = q.read(rows, slice(None)).T, k.read(shared, slice(None))
        else:
            raise ValueError("Expected attention pair OV or QK")
        if left.shape != (self.width, r) or right.shape != (r, self.width):
            raise ValueError(f"Head shape changed since discovery in {self.name}")
        return left, right


def _array(x):
    # Make an independent copy, avoiding a view that pins a full checkpoint.
    if hasattr(x, "detach"):
        x = x.detach().cpu()
        if str(x.dtype) == "torch.bfloat16":
            x = x.float()
    if hasattr(x, "numpy"):
        x = x.numpy()
    if x.dtype.kind != "f" and str(x.dtype) != "bfloat16":
        raise ValueError("Attention products require real floating-point projections")
    return np.array(x, dtype=np.float64 if x.dtype == np.float64 else np.float32,
                    copy=True, order="C")


def _disk_read(path, key, rows, cols):
    from safetensors import safe_open
    with safe_open(str(path), framework="numpy") as f:
        view = f.get_slice(key)
        if view.get_dtype() != "BF16":
            return _array(view[rows, cols])
    # NumPy has no native bfloat16. Convert after slicing the requested head.
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return _array(f.get_slice(key)[rows, cols])


def _files(path):
    if path.is_file() and path.suffix == ".safetensors":
        return [path]
    if path.is_dir():
        index = path / "model.safetensors.index.json"
        if index.is_file():
            files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
            if any(Path(f).name != f or not f.endswith(".safetensors") for f in files):
                raise ValueError("Invalid shard name in safetensors index")
            if files:
                return [path / f for f in files]
        shards = sorted(path.glob("*.safetensors"))
        if shards:
            return shards
    raise ValueError("Attention analysis requires a local safetensors file or directory")


def _disk_projections(files):
    from safetensors import safe_open
    for path in files:
        with safe_open(str(path), framework="numpy") as f:
            for key in f.keys():
                if key.endswith((".weight", "in_proj_weight")):
                    shape = tuple(f.get_slice(key).get_shape())
                    yield _Projection(key, shape, partial(_disk_read, path, key)), None


def _torch_read(model, key, rows, cols):
    parent, _, attr = key.rpartition(".")
    weight = getattr(model.get_submodule(parent), attr)
    return _array(weight.detach()[rows, cols])


def _torch_projections(model):
    for name, module in model.named_modules():
        for attr in ("weight", "in_proj_weight"):
            key = (name + "." if name else "") + attr
            match = _role(key)
            if match is None:
                continue
            weight = getattr(module, attr, None)
            if weight is None:
                continue
            parent = match[0]
            owner = model.get_submodule(parent) if parent else model
            yield _Projection(key, tuple(weight.shape), partial(_torch_read, model, key)), owner


def _keras_dense_read(layer, rows, cols):
    return _array(layer.kernel[cols, rows]).T


def _keras_mha_read(dense, output, rows, cols):
    # Built Keras MHA kernels are [in, heads, dim] or [heads, dim, out].
    kernel = dense.kernel
    if output:
        if cols == slice(None):
            data = _array(kernel[:, :, rows])
            return data.reshape(-1, data.shape[2]).T
        return _array(kernel[cols.start // int(kernel.shape[1]), :, rows]).T
    if rows == slice(None):
        return _array(kernel[cols, :, :]).reshape(-1, int(kernel.shape[1]) * int(kernel.shape[2])).T
    return _array(kernel[cols, rows.start // int(kernel.shape[2]), :]).T


def _keras_projections(model):
    seen = set()

    def visit(layer, prefix, owner, anchor, visible):
        if id(layer) in seen:
            return
        seen.add(id(layer))
        if id(layer) in visible:
            anchor = layer
        name = ".".join(filter(None, (prefix, layer.name)))
        if any(cls.__name__ == "MultiHeadAttention" for cls in type(layer).__mro__):
            for label, role in (("query", "q"), ("key", "k"), ("value", "v"), ("output", "o")):
                dense = getattr(layer, label + "_dense", None)
                if dense is None:
                    dense = getattr(layer, "_" + label + "_dense", None)
                kernel = getattr(dense, "kernel", None)
                if kernel is None or len(kernel.shape) != 3:
                    warnings.warn(f"Skipping unbuilt or unsupported Keras attention {name}")
                    return
                a, b, c = map(int, kernel.shape)
                shape = (c, a * b) if role == "o" else (b * c, a)
                key = f"{name}.{role}_proj.weight"
                native = dense if id(dense) in visible else anchor
                yield _Projection(key, shape, partial(_keras_mha_read, dense, role == "o"), native), layer
            return
        if hasattr(layer, "kernel") and len(layer.kernel.shape) == 2:
            key = name + ".weight"
            yield _Projection(key, tuple(reversed(layer.kernel.shape)),
                              partial(_keras_dense_read, layer), anchor), owner
        children = getattr(layer, "layers", None)
        if children is None:
            children = getattr(layer, "_layers", ())
        for child in children:
            yield from visit(child, name, layer, anchor, visible)

    for layer in model.layers:
        # Match the legacy TF submodule traversal and Keras 3's top-level
        # traversal without relying on names shared across nested models.
        submodules = getattr(layer, "submodules", ())
        visible = {id(child) for child in submodules} if submodules else {id(layer)}
        yield from visit(layer, "", model, None, visible)


_ALIASES = {
    "q_proj": "Q", "query": "Q", "wq": "Q",
    "k_proj": "K", "key": "K", "wk": "K",
    "v_proj": "V", "value": "V", "wv": "V",
    "o_proj": "O", "out_proj": "O", "wo": "O",
    "c_attn": "QKV", "query_key_value": "QKV",
}


def _role(key):
    if key.rpartition(".")[2] == "in_proj_weight":
        return key.rpartition(".")[0], "QKV"
    if not key.endswith(".weight"):
        return None
    parent, _, name = key[:-7].rpartition(".")
    role = _ALIASES.get(name.lower())
    if name == "c_proj" and (not parent or "attn" in parent.lower()):
        role = "O"
    if parent.endswith("attention.self") and name in ("query", "key", "value"):
        parent = parent[:-5]
    if parent.endswith("attention.output") and name == "dense":
        parent, role = parent[:-7], "O"
    elif name == "dense" and (not parent or parent.split(".")[-1] == "attention"):
        role = "O"  # GPT-NeoX output projection
    return (parent, role) if role else None


def _heads(sources, fields):
    for obj in sources:
        counts = set()
        for key in fields:
            value = obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
            if value is not None:
                if isinstance(value, str) and value.isdecimal():
                    value = int(value)
                if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
                        or value <= 0):
                    raise ValueError(f"invalid attention head count in {key}")
                counts.add(int(value))
        if len(counts) > 1:
            raise ValueError("conflicting attention head counts")
        if counts:
            return counts.pop()


def _fused_read(fused, offset, height, transposed, rows, cols):
    # PyTorch MHA, GPT-2 and nanoGPT store contiguous Q, K and V sections.
    start, stop, step = rows.indices(height)
    if step != 1:
        raise ValueError("Expected a contiguous projection slice")
    part = slice(offset + start, offset + stop)
    return fused.read(cols, part).T if transposed else fused.read(part, cols)


def _neox_read(fused, role, height, dim, rows, cols):
    # NeoX stores [head, QKV, dim, width]. Gather only this role's rows.
    start, stop, step = rows.indices(height)
    if step != 1 or start >= stop:
        raise ValueError("Expected nonempty contiguous NeoX rows")
    result = None
    pos = start
    while pos < stop:
        head, within = divmod(pos, dim)
        count = min(dim - within, stop - pos)
        offset = (3 * head + role) * dim + within
        part = fused.read(slice(offset, offset + count), cols)
        if count == stop - start:
            return part
        if result is None:
            result = np.empty((stop - start, part.shape[1]), dtype=part.dtype)
        result[pos - start:pos - start + count] = part
        pos += count
    return result


def _is_neox(name, owner, config):
    model_type = (config.get("model_type") if isinstance(config, dict)
                  else getattr(config, "model_type", None))
    if model_type:
        return model_type == "gpt_neox"
    return (any(cls.__name__ == "GPTNeoXAttention" for cls in type(owner).__mro__)
            or bool(re.search(r"(?:^|\.)gpt_neox\.layers\.\d+\.attention$", name)))


def _block(name, index, parts, heads, kv_heads, owner, config):
    if not heads or heads < 1 or not kv_heads or kv_heads < 1 or heads % kv_heads:
        raise ValueError("missing or inconsistent attention head counts")
    if any(len(p.shape) != 2 for p in parts.values()):
        raise ValueError("ambiguous or non-matrix attention projections")
    if "QKV" in parts:
        if set(parts) != {"QKV", "O"}:
            raise ValueError("incomplete or ambiguous fused projections")
        fused, o = parts["QKV"], parts["O"]
        interleaved = fused.key.lower().endswith("query_key_value.weight")
        if interleaved and not _is_neox(name, owner, config):
            raise ValueError("ambiguous query_key_value packing without GPT-NeoX metadata")
        # nanoGPT uses Linear. GPT-2 Conv1D stores both matrices transposed.
        orientations = (False, True) if fused.key.lower().endswith("c_attn.weight") else (False,)
        layouts = []
        for transposed in orientations:
            packed, width = fused.shape[::-1] if transposed else fused.shape
            out, qwidth = o.shape[::-1] if transposed else o.shape
            dim, remainder = divmod(qwidth, heads)
            kvwidth = kv_heads * dim
            if width == out and dim and not remainder and packed == qwidth + 2 * kvwidth:
                layouts.append((transposed, width, qwidth, kvwidth, dim))
        if len(layouts) != 1 or (interleaved and kv_heads != heads):
            raise ValueError("unsupported fused QKV layout")
        transposed, width, qwidth, kvwidth, dim = layouts[0]
        projections = []
        offset = 0
        for role, height in enumerate((qwidth, kvwidth, kvwidth)):
            read = (partial(_neox_read, fused, role, height, dim) if interleaved else
                    partial(_fused_read, fused, offset, height, transposed))
            projections.append(_Projection(fused.key, (height, width), read, fused.keras_anchor))
            offset += height
        q, k, v = projections
        if transposed:
            original = o
            o = _Projection(original.key, original.shape[::-1],
                            lambda rows, cols: original.read(cols, rows).T, original.keras_anchor)
    else:
        if set(parts) != set("QKVO"):
            raise ValueError("incomplete projections")
        q, k, v, o = (parts[x] for x in "QKVO")
    qwidth, width = q.shape
    dim, remainder = divmod(qwidth, heads)
    if (not width or remainder or not dim or k.shape != (kv_heads * dim, width)
            or v.shape != k.shape or o.shape != (width, qwidth)):
        raise ValueError("inconsistent projection shapes")
    return Block(name or "attention", _block_number(name, index),
                 width, heads, kv_heads, dim, (q, k, v, o))


def _block_number(name, fallback):
    numbers = re.findall(r"(?:^|\.)(\d+)(?=\.|$)", name)
    return int(numbers[-1]) if numbers else fallback


def _unique_ids(blocks):
    # Encoder and decoder blocks can share a layer number. Reserve explicit
    # numbers before assigning discovery-order fallbacks and resolving ties.
    first = {}
    for i, block in enumerate(blocks):
        if _block_number(block.name, None) is not None:
            first.setdefault(block.block_id, i)
    next_id = max((b.block_id for b in blocks), default=-1) + 1
    for i, block in enumerate(blocks):
        if first.setdefault(block.block_id, i) != i:
            blocks[i] = replace(block, block_id=next_id)
            next_id += 1
    return blocks


def discover(model, num_heads=None, num_kv_heads=None):
    """Find complete self-attention blocks without relying on tensor order."""
    for value in (num_heads, num_kv_heads):
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError("Attention head counts must be positive integers")
    if isinstance(model, (str, os.PathLike)):
        path = Path(model)
        files = _files(path)
        config_path = files[0].parent / "config.json"
        config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        source = _disk_projections(files)
    elif hasattr(model, "named_modules") and hasattr(model, "get_submodule"):
        config = getattr(model, "config", None)
        source = _torch_projections(model)
    elif hasattr(model, "layers") and hasattr(model, "trainable_variables"):
        config = getattr(model, "config", None)
        source = _keras_projections(model)
    else:
        raise ValueError("Attention analysis supports safetensors, in-memory PyTorch or Keras models")

    groups, owners, ambiguous = {}, {}, set()
    for projection, owner in source:
        match = _role(projection.key)
        if match is None:
            continue
        name, role = match
        parts = groups.setdefault(name, {})
        if role in parts:
            ambiguous.add(name)
        parts[role] = projection
        owners[name] = owner
    # Keras names the first ordinary Dense "dense". A top-level dense.weight
    # can belong to standalone GPT-NeoX attention only alongside its QKV.
    if (groups.get("", {}).keys() == {"O"}
            and groups[""]["O"].key == "dense.weight"):
        del groups[""]
    blocks = []
    for name in sorted(groups, key=lambda x: re.sub(r"\d+", lambda m: m.group().zfill(12), x)):
        sources = (owners[name], config, model)
        try:
            if name in ambiguous:
                raise ValueError("duplicate projection role")
            heads = num_heads or _heads(sources, ("num_attention_heads", "n_head", "num_heads",
                                                 "_num_heads", "n_heads", "attention_n_heads"))
            kv = num_kv_heads or _heads(sources, ("num_key_value_heads", "num_kv_heads",
                                                  "n_kv_heads", "attention_n_kv_heads"))
            block = _block(name, len(blocks), groups[name], heads,
                           heads if kv is None else kv, owners[name], config)
            # The fallback name for a bare root must not shadow a real
            # child named "attention", including in generated head names.
            if not name:
                while block.name in groups:
                    block = replace(block, name="<root>." + block.name)
            blocks.append(block)
        except ValueError as exc:
            warnings.warn(f"Skipping attention block {name}: {exc}", stacklevel=2)
    if not groups:
        warnings.warn("No recognized attention projections found", stacklevel=2)
    return _unique_ids(blocks)
