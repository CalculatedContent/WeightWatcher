"""Find complete MLPs by module path, without loading any weights during discovery."""
from dataclasses import dataclass, replace
from functools import partial
import json
import os
from pathlib import Path
import re
from typing import Callable, Optional
import warnings

from .attention_sources import (_Projection, _array, _block_number, _disk_read,
                                _files, _torch_read, _unique_ids)


@dataclass(frozen=True)
class MLPBlock:
    """Canonical (output, input) projections and optional lazy bias readers."""

    name: str
    block_id: int
    width: int
    activation: str
    roles: tuple
    projections: tuple
    up_bias: Optional[Callable] = None
    gate_bias: Optional[Callable] = None

    @property
    def source_names(self):
        return tuple(p.key for p in self.projections)

    def covariance(self):
        """Materialize only this MLP. The final additive bias cancels on centering."""
        from .WW_joint_mlp import joint_mlp_covariance

        matrices = {role: p.read(slice(None), slice(None))
                    for role, p in zip(self.roles, self.projections)}
        return joint_mlp_covariance(
            **matrices, activation=self.activation,
            up_bias=self.up_bias() if self.up_bias else None,
            gate_bias=self.gate_bias() if self.gate_bias else None,
        )


# Projection names in computation order. Pico and Meta number their gates differently.
_LAYOUTS = {
    "hf": ("up_proj", "gate_proj", "down_proj"),
    "swiglu": ("w_1", "w_0", "w_2"),
    "feed_forward": ("w3", "w1", "w2"),
    "gpt": ("c_fc", "c_proj"),
    "neox": ("dense_h_to_4h", "dense_4h_to_h"),
    "bert": ("intermediate", "output"),
}


def _match(path):
    parent, _, leaf = path.rpartition(".")
    scope = parent.rpartition(".")[2]
    if any(name in {"experts", "shared_expert", "shared_experts"} for name in parent.split(".")):
        return None  # A mixture's router must be modeled separately.
    if leaf == "dense" and scope in _LAYOUTS["bert"]:
        owner = parent.rpartition(".")[0]
        # BERT attention.output.dense is O, not the feed-forward projection.
        if re.search(r"(?:^|\.)layer\.\d+$", owner):
            return owner + ".mlp", "bert", scope
    if leaf in _LAYOUTS["hf"]:
        return parent, "hf", leaf
    if scope in ("swiglu", "feed_forward") and leaf in _LAYOUTS[scope]:
        return parent, scope, leaf
    if scope in ("mlp", "ffn"):
        for layout in ("gpt", "neox"):
            if leaf in _LAYOUTS[layout]:
                return parent, layout, leaf


def _disk_bias(path, key):
    from safetensors import safe_open
    with safe_open(str(path), framework="numpy") as f:
        if f.get_slice(key).get_dtype() != "BF16":
            return _array(f.get_tensor(key))
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return _array(f.get_tensor(key))


def _disk_parts(files):
    from safetensors import safe_open
    for path in files:
        with safe_open(str(path), framework="numpy") as f:
            for key in f.keys():
                module, _, attr = key.rpartition(".")
                match = _match(module)
                if match and attr in ("weight", "bias"):
                    shape = tuple(f.get_slice(key).get_shape())
                    read = partial(_disk_read if attr == "weight" else _disk_bias, path, key)
                    yield match, attr, _Projection(key, shape, read)


def _torch_parts(model):
    for path, module in model.named_modules():
        match = _match(path)
        if match:
            for attr in ("weight", "bias"):
                tensor = getattr(module, attr, None)
                if tensor is not None:
                    key = f"{path}.{attr}"
                    read = (partial(_torch_read, model, key) if attr == "weight"
                            else partial(_read_bias, module))
                    yield match, attr, _Projection(key, tuple(tensor.shape), read)


def _read_bias(module):
    return _array(module.bias)


def _check_activation(owner, config, gated):
    # Do not mistake GeGLU or ReGLU for SwiGLU just because the weights fit.
    allowed = ({"silu", "siluactivation", "swiglu", "swish"} if gated else
               {"gelu", "gelu_new", "gelu_pytorch_tanh", "geluactivation", "newgeluactivation"})
    for obj, keys in ((owner, ("act_fn", "act", "activation_fn", "activation")),
                      (config, ("hidden_act", "hidden_activation", "activation_function"))):
        for key in keys:
            act = obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
            if act is None:
                continue
            name = act if isinstance(act, str) else getattr(act, "__name__", type(act).__name__)
            if name.lower() not in allowed:
                raise ValueError(f"unsupported activation {name}")


def _transpose(projection):
    def read(rows, cols):
        return projection.read(cols, rows).T
    return replace(projection, shape=projection.shape[::-1], read=read)


def _conv1d_layout(owner, config, up, bias):
    """Resolve GPT-2 Conv1D [in, out] vs nanoGPT Linear [out, in]."""
    layer = getattr(owner, "c_fc", None)
    if type(layer).__name__ in ("Linear", "Conv1D"):
        return type(layer).__name__ == "Conv1D"
    rows, cols = up.shape
    if rows == cols:
        raise ValueError("ambiguous square c_fc layout")
    for key in ("n_embd", "hidden_size"):
        width = config.get(key) if isinstance(config, dict) else getattr(config, key, None)
        if width is not None:
            if width not in up.shape:
                raise ValueError("configured width disagrees with c_fc")
            return width == rows
    if bias is not None:
        return bias.shape == (cols,)
    # The unannotated GPT and nanoGPT checkpoints use an expanding c_fc.
    return rows < cols


def _block(parent, index, layout, weights, biases, owner, config):
    names = _LAYOUTS[layout]
    if set(weights) != set(names):
        raise ValueError("incomplete MLP projections")
    projections = tuple(weights[key] for key in names)
    if any(len(p.shape) != 2 or min(p.shape) < 1 for p in projections):
        raise ValueError("expected nonempty matrices")
    gated = len(names) == 3
    _check_activation(owner, config, gated)
    if layout == "gpt" and _conv1d_layout(owner, config, projections[0], biases.get("c_fc")):
        projections = tuple(_transpose(p) for p in projections)
    hidden, width = projections[0].shape
    if projections[-1].shape != (width, hidden) or (gated and projections[1].shape != (hidden, width)):
        raise ValueError("inconsistent MLP projection shapes")
    for key, p in zip(names, projections):
        if key in biases and biases[key].shape != (p.shape[0],):
            raise ValueError(f"inconsistent {key} bias shape")
    up = biases.get(names[0])
    gate = biases.get(names[1]) if gated else None
    return MLPBlock(parent or "mlp", _block_number(parent, index), width,
                    "silu" if gated else "gelu",
                    ("up", "gate", "down") if gated else ("up", "down"),
                    projections, up.read if up else None, gate.read if gate else None)


def discover_mlp(model):
    """Resolve SwiGLU and GELU blocks across shards or in a PyTorch module tree."""
    if isinstance(model, (str, os.PathLike)):
        files = _files(Path(model))
        config_path = files[0].parent / "config.json"
        config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        parts = _disk_parts(files)
    elif hasattr(model, "named_modules") and hasattr(model, "get_submodule"):
        config = getattr(model, "config", None)
        parts = _torch_parts(model)
    else:
        return []

    groups, ambiguous = {}, set()
    for (parent, layout, leaf), attr, p in parts:
        found, weights, biases = groups.setdefault(parent, (layout, {}, {}))
        target = weights if attr == "weight" else biases
        if layout != found or leaf in target:
            ambiguous.add(parent)
        target[leaf] = p

    blocks = []
    for parent in sorted(groups, key=lambda s: re.sub(r"\d+", lambda m: m.group().zfill(12), s)):
        # BERT spreads the projections across two sibling submodules.
        path = parent.rpartition(".")[0] if groups[parent][0] == "bert" else parent
        owner = model.get_submodule(path) if hasattr(model, "get_submodule") else None
        try:
            if parent in ambiguous:
                raise ValueError("ambiguous or duplicate MLP projections")
            block = _block(parent, len(blocks), *groups[parent], owner, config)
            if not parent:
                while block.name in groups:
                    block = replace(block, name="<root>." + block.name)
            blocks.append(block)
        except ValueError as exc:
            warnings.warn(f"Skipping MLP block {parent}: {exc}", stacklevel=2)
    return _unique_ids(blocks)
