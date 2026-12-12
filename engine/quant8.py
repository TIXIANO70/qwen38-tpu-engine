"""Per-channel W8A16 quantization with strictly 1D scales and local linear() execution.

Avoids TPU 2D-scale VREG padding waste ([in, 1] / [1, out] -> 128x overhead) by storing:
- Column-parallel / unsharded weights: {"q": int8[in, out], "s_col": float32[out]}
- Row-parallel weights (sharded on axis 0): {"q": int8[in, out], "s_row": float32[in]}

No global dequant_tree() is provided: linear() converts w["q"] to bfloat16 locally right
at the matmul boundary so XLA fuses the int8->bf16 cast directly in VMEM.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from jax import lax
from jax.sharding import PartitionSpec as P

DEFAULT_MIN_SIZE = 1 << 20

# Keys always kept unquantized (bf16/fp32) for numerical accuracy or low-rank / small geometry.
SKIP_KEYS = frozenset(
    {
        "embed",
        "lm_head",
        "k_proj",
        "v_proj",
        "in_proj_ba",
        "conv1d",
        "A_log",
        "dt_bias",
        "ln1",
        "ln2",
    }
)

_Q8_COL_KEYS = frozenset({"q", "s_col"})
_Q8_ROW_KEYS = frozenset({"q", "s_row"})
_ELIGIBLE_DTYPES = (
    np.dtype(np.float32),
    np.dtype(np.float16),
    np.dtype(ml_dtypes.bfloat16),
)


def is_q8(node: Any) -> bool:
    """Return True if node is a 1D-scaled W8A16 weight dictionary."""
    if not isinstance(node, dict):
        return False
    keys = node.keys()
    return keys == _Q8_COL_KEYS or keys == _Q8_ROW_KEYS


def eligible(key: str, arr: Any, spec: Any, min_size: int = DEFAULT_MIN_SIZE) -> bool:
    """Return True if a 2D weight tensor is eligible for W8A16 quantization."""
    if key in SKIP_KEYS or "norm" in key.lower():
        return False
    if not isinstance(spec, P):
        return False
    if getattr(arr, "ndim", 0) != 2:
        return False
    if int(getattr(arr, "size", 0)) < min_size:
        return False
    dtype = np.dtype(arr.dtype)
    return dtype in _ELIGIBLE_DTYPES


def scale_axis(spec: P) -> int:
    """Determine scale axis from PartitionSpec: 0 (s_row) if axis 0 is sharded, else 1 (s_col)."""
    if len(spec) >= 1 and spec[0] is not None:
        return 0
    return 1


def scale_spec_1d(spec: P, axis: int) -> P:
    """Derive a safe 1D PartitionSpec from a 2D weight PartitionSpec (guards spec=P())."""
    ax_spec = spec[axis] if len(spec) > axis else None
    return P() if ax_spec is None else P(ax_spec)


def quantize_host_1d(w_np: np.ndarray, axis: int) -> dict[str, np.ndarray]:
    """Quantize a 2D NumPy weight [in, out] on host in fp32 using 1D absmax scales.

    Args:
        w_np: 2D array of shape (in_dim, out_dim).
        axis: Dimension along which the 1D scale lives:
            - axis=1 -> per-column scale s_col of shape (out_dim,)
            - axis=0 -> per-row scale s_row of shape (in_dim,)

    Returns:
        Dict {"q": int8[in, out], "s_col": float32[out]} or {"q": int8[in, out], "s_row": float32[in]}.
    """
    arr = np.asarray(w_np)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for W8A16 quantization, got shape {arr.shape}")
    if axis not in (0, 1):
        raise ValueError(f"axis must be 0 (s_row) or 1 (s_col), got {axis}")

    w32 = arr.astype(np.float32, copy=False)
    if axis == 1:
        amax = np.max(np.abs(w32), axis=0)
        scale = (np.maximum(amax, 1e-12) / 127.0).astype(np.float32)
        q = np.clip(np.rint(w32 / scale[None, :]), -127, 127).astype(np.int8)
        return {"q": q, "s_col": scale}

    amax = np.max(np.abs(w32), axis=1)
    scale = (np.maximum(amax, 1e-12) / 127.0).astype(np.float32)
    q = np.clip(np.rint(w32 / scale[:, None]), -127, 127).astype(np.int8)
    return {"q": q, "s_row": scale}


def quantize_tree_host(
    tree: Any,
    spec_tree: Any,
    min_size: int = DEFAULT_MIN_SIZE,
) -> tuple[Any, Any]:
    """Recursively quantize eligible 2D leaves on host and return (quantized_tree, expanded_specs)."""
    if isinstance(tree, dict) and isinstance(spec_tree, dict):
        out_p: dict[str, Any] = {}
        out_s: dict[str, Any] = {}
        for k, v in tree.items():
            sp = spec_tree[k]
            if v is None:
                out_p[k] = None
                out_s[k] = sp
            elif is_q8(v):
                out_p[k] = v
                out_s[k] = expand_specs(v, sp)
            elif isinstance(v, (dict, list, tuple)):
                out_p[k], out_s[k] = quantize_tree_host(v, sp, min_size=min_size)
            elif eligible(k, v, sp, min_size=min_size):
                ax = scale_axis(sp)
                qnode = quantize_host_1d(v, axis=ax)
                out_p[k] = qnode
                out_s[k] = expand_specs(qnode, sp)
            else:
                out_p[k] = v
                out_s[k] = sp
        return out_p, out_s

    if isinstance(tree, (list, tuple)) and isinstance(spec_tree, (list, tuple)):
        pairs = [quantize_tree_host(a, b, min_size=min_size) for a, b in zip(tree, spec_tree, strict=True)]
        seq_t = type(tree)
        spec_t = type(spec_tree)
        return seq_t(p for p, _ in pairs), spec_t(s for _, s in pairs)

    return tree, spec_tree


def expand_specs(tree: Any, spec_tree: Any) -> Any:
    """Expand PartitionSpecs for W8A16 dict nodes while guarding spec=P() in TP=1."""
    if tree is None:
        return spec_tree
    if is_q8(tree):
        if isinstance(spec_tree, dict):
            return spec_tree
        if not isinstance(spec_tree, P):
            raise TypeError(f"Expected PartitionSpec for q8 leaf, got {type(spec_tree).__name__}")
        if "s_col" in tree:
            return {"q": spec_tree, "s_col": scale_spec_1d(spec_tree, axis=1)}
        return {"q": spec_tree, "s_row": scale_spec_1d(spec_tree, axis=0)}
    if isinstance(tree, dict) and isinstance(spec_tree, dict):
        return {k: expand_specs(tree[k], spec_tree[k]) for k in tree}
    if isinstance(tree, (list, tuple)) and isinstance(spec_tree, (list, tuple)):
        return type(spec_tree)(expand_specs(a, b) for a, b in zip(tree, spec_tree, strict=True))
    return spec_tree


def linear(x: jax.Array, w: jax.Array | dict[str, jax.Array]) -> jax.Array:
    """Compute x @ W supporting both dense bf16/fp32 weights and 1D-scaled W8A16 dicts.

    Accumulates matmul in float32 and returns x.dtype without global tree dequantization.
    Casts activations to bfloat16 on W8A16 branches to avoid fp32 weight promotion in VMEM,
    and enforces Precision.HIGHEST when both dense operands are float32.
    """
    if isinstance(w, dict):
        q_bf16 = w["q"].astype(jnp.bfloat16)
        if "s_col" in w:
            out = jnp.matmul(x.astype(jnp.bfloat16), q_bf16, preferred_element_type=jnp.float32) * w["s_col"]
            return out.astype(x.dtype)
        x_scaled = (x.astype(jnp.float32) * w["s_row"]).astype(jnp.bfloat16)
        return jnp.matmul(x_scaled, q_bf16, preferred_element_type=jnp.float32).astype(x.dtype)
    if x.dtype != w.dtype:
        w = w.astype(x.dtype)
    prec = lax.Precision.HIGHEST if x.dtype == jnp.float32 else lax.Precision.DEFAULT
    return jnp.matmul(x, w, preferred_element_type=jnp.float32, precision=prec).astype(x.dtype)


def count_bytes(tree: Any) -> int:
    """Return total logical byte footprint of a parameter PyTree (NumPy or JAX)."""
    if tree is None:
        return 0
    if is_q8(tree):
        scale_key = "s_col" if "s_col" in tree else "s_row"
        return int(tree["q"].nbytes) + int(tree[scale_key].nbytes)
    if isinstance(tree, dict):
        return sum(count_bytes(v) for v in tree.values())
    if isinstance(tree, (list, tuple)):
        return sum(count_bytes(v) for v in tree)
    return int(getattr(tree, "nbytes", 0))
