"""Ahead-of-time export cache (`jax.export` -> `.jaxexp`) for qwen38-tpu-engine.

Eliminates Python tracing and StableHLO lowering overhead across runs by serializing
each compiled engine program (StableHLO + Mosaic TPU custom calls, code only — weights
remain runtime arguments) to disk and re-deserializing immediately so both `build-cache`
and `serve` hit identical XLA compilation cache keys (`JAX_COMPILATION_CACHE_DIR`).

Key invariants (Spec §5.2):
- Eagerly imports every traced `engine.*` module in `MODULES` before reading uppercase flags
  so lazy imports (e.g. `pallas_gdn`) never perturb program hashes mid-run.
- `_stable()` and `_flags()` support `enum.Enum` (checked before `int`/`str`), strings,
  collections, dataclasses, `PartitionSpec`, and dtypes deterministically.
- `libtpu` version lookup is guarded with `PackageNotFoundError -> "none"` (CPU-safe).
- `engine_context(eng)` delegates to `eng.aot_context()` (capturing `dict(eng.mesh.shape)`)
  and `_resolve()` always includes `_flags()` even when `context=None`.
- Atomic disk writes via `NamedTemporaryFile(O_EXCL, 0o600)` + `os.replace`, bounded read
  size (`MAX_JAXEXP_BYTES`), immediate re-deserialization, and `RLock` thread safety.
- Safety guard against donated buffers: `_first()` and signature fallback check
  `not any(getattr(x, "is_deleted", lambda: False)() for x in leaves)` before falling
  back to plain `jax.jit`.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import importlib
import importlib.metadata
import os
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

EXT = ".jaxexp"
MAX_JAXEXP_BYTES = 256 * 1024 * 1024  # 256 MiB safety cap per serialized program file

# Explicit allowlist of traced computation modules (excludes scheduler/server so runtime
# edits outside XLA graphs never invalidate multi-minute TPU .jaxexp caches).
MODULES: tuple[str, ...] = (
    "config",
    "quant8",
    "weights",
    "model",
    "pallas_gdn",
    "mtp",
    "engine",
    "aot",
)

_JAX_TRACE_FLAGS: tuple[str, ...] = (
    "jax_enable_x64",
    "jax_default_matmul_precision",
    "jax_use_shardy_partitioner",
    "jax_threefry_partitionable",
    "jax_default_prng_impl",
)


def _stable_dtype(x: Any) -> str | None:
    """Return canonical dtype representation if `x` is a NumPy/JAX dtype, else None."""
    if isinstance(x, np.dtype) or (isinstance(x, type) and issubclass(x, np.generic)):
        return "dtype:" + np.dtype(x).name
    if isinstance(x, type):
        try:
            return "dtype:" + jnp.dtype(x).name
        except (TypeError, ValueError):
            return None
    return None


def _stable_collection(x: Any) -> str | None:
    """Serialize container types deterministically, returning None for non-containers."""
    if isinstance(x, (tuple, list)):
        tag = "tuple" if isinstance(x, tuple) else "list"
        return f"{tag}[" + ",".join(_stable(v) for v in x) + "]"
    if isinstance(x, (set, frozenset)):
        tag = "frozenset" if isinstance(x, frozenset) else "set"
        return f"{tag}{{" + ",".join(sorted(_stable(v) for v in x)) + "}"
    if isinstance(x, dict):
        items = sorted(x.items(), key=lambda kv: _stable(kv[0]))
        return "{" + ",".join(f"{_stable(k)}:{_stable(v)}" for k, v in items) + "}"
    return None


def _stable(x: Any) -> str:
    """Deterministic structural representation free of object addresses or array contents."""
    # Check Enum BEFORE bool/int/str so IntEnum/StrEnum keep distinct type identity.
    if isinstance(x, enum.Enum):
        cls = type(x)
        return f"Enum:{cls.__module__}.{cls.__qualname__}.{x.name}={_stable(x.value)}"
    if x is None:
        return "None"
    if isinstance(x, bool):
        return f"bool:{x}"
    if isinstance(x, (int, float, str, bytes)):
        return repr(x)
    coll = _stable_collection(x)
    if coll is not None:
        return coll
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        fields = {f.name: getattr(x, f.name) for f in dataclasses.fields(x)}
        return f"{type(x).__name__}{_stable(fields)}"
    if isinstance(x, jax.sharding.PartitionSpec):
        return f"P{tuple(x)!r}"
    # Check dtype before callable because scalar dtype classes (e.g. jnp.bfloat16) are callable.
    dt = _stable_dtype(x)
    if dt is not None:
        return dt
    if callable(x):
        return f"{getattr(x, '__module__', '')}.{getattr(x, '__qualname__', type(x).__name__)}"
    return f"<{type(x).__module__}.{type(x).__qualname__}>"


def _flags() -> dict[str, Any]:
    """Collect uppercase module-level configuration values across all traced `engine.*` modules."""
    out: dict[str, Any] = {}
    for mod_name in MODULES:
        mod = sys.modules.get(f"engine.{mod_name}")
        if mod is None:
            continue
        for key, val in vars(mod).items():
            if not key.isupper() or key.startswith("_"):
                continue
            if val is None or isinstance(val, (bool, int, float, str, bytes, tuple, frozenset, enum.Enum)):
                out[f"{mod_name}.{key}"] = val
    return out


def _libtpu_version() -> str:
    """Return installed `libtpu` version or `'none'` on non-TPU / CPU-only environments."""
    try:
        return importlib.metadata.version("libtpu")
    except importlib.metadata.PackageNotFoundError:
        return "none"


def _import_all_modules(log: Callable[..., Any]) -> None:
    """Eagerly import every traced `engine.*` module so `_flags()` is import-order invariant."""
    for mod_name in MODULES:
        full_name = f"engine.{mod_name}"
        if full_name in sys.modules:
            continue
        try:
            importlib.import_module(full_name)
        except Exception as e:  # noqa: BLE001
            log(f"   aot: {full_name} not importable ({type(e).__name__}: {str(e)[:120]}); flags omitted")


def _source_digest() -> str:
    """SHA-256 digest of all traced `engine/*.py` source files on disk."""
    pkg_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for mod_name in MODULES:
        path = pkg_dir / f"{mod_name}.py"
        h.update(f"\0FILE:{mod_name}.py\0".encode("utf-8"))
        h.update(path.read_bytes())
    return h.hexdigest()


def _environment_tag(log: Callable[..., Any]) -> str:
    """Build deterministic tag capturing source digest, JAX/libtpu versions, device kind, and JAX flags."""
    import jaxlib

    _import_all_modules(log)
    src_hash = _source_digest()
    dev = jax.devices()[0]
    jax_flags = [_stable(getattr(jax.config, k, None)) for k in _JAX_TRACE_FLAGS]
    parts = (
        src_hash,
        jax.__version__,
        jaxlib.__version__,
        _libtpu_version(),
        str(dev.platform),
        str(getattr(dev, "device_kind", "")),
        str(jax.device_count()),
        *jax_flags,
    )
    return "|".join(parts)


def engine_context(eng: Any) -> str:
    """Deterministic string capturing everything `eng`'s compiled programs close over."""
    aot_ctx_fn = getattr(eng, "aot_context", None)
    if callable(aot_ctx_fn):
        ctx = dict(aot_ctx_fn())
    else:
        mesh = eng.mesh
        ctx = {
            "class": type(eng).__name__,
            "cfg": eng.cfg,
            "loc": eng.loc,
            "has_mtp": bool(eng.has_mtp),
            "n_cand_target": int(eng.n_cand_target),
            "n_cand_draft": int(eng.n_cand_draft),
            "topk_chunk_size": int(eng.topk_chunk_size),
            "interpret": bool(eng.interpret),
            "act_dtype": jnp.dtype(eng.act_dtype),
            "mesh_shape": dict(mesh.shape),
            "mesh_axes": tuple(mesh.axis_names),
        }
    ctx["flags"] = _flags()
    return _stable(ctx)


def _sharding_key(a: Any) -> str:
    sh = getattr(a, "sharding", None)
    if sh is None:
        return "host"
    if isinstance(sh, jax.sharding.NamedSharding):
        return f"Named({sh.spec!r},shape={dict(sh.mesh.shape)!r},axes={tuple(sh.mesh.axis_names)!r})"
    return f"{type(sh).__name__}({getattr(sh, 'spec', sh)!r})"


def _signature(args: tuple[Any, ...]) -> str:
    """Signature of call arguments: PyTree structure + per-leaf (shape, dtype, sharding, committed)."""
    leaves, treedef = jax.tree_util.tree_flatten(args)
    parts: list[str] = []
    for a in leaves:
        shape = tuple(np.shape(a))
        dtype = getattr(a, "dtype", type(a).__name__)
        committed = getattr(a, "_committed", "")
        parts.append(f"{shape}:{dtype}:{_sharding_key(a)}:{committed}")
    return f"{treedef}|" + ";".join(parts)


def _label(name: str) -> str:
    cleaned = "".join(c if c.isalnum() or c == "_" else "_" for c in str(name))
    return cleaned[:48] or "prog"


def _has_deleted_leaf(args: tuple[Any, ...]) -> bool:
    """Return True if any input leaf is a JAX array whose buffer has already been deleted/donated."""
    for leaf in jax.tree_util.tree_leaves(args):
        is_del = getattr(leaf, "is_deleted", None)
        if callable(is_del) and is_del():
            return True
    return False


def _wrap_exported_call(exp: Any, program_name: str) -> Callable[..., Any]:
    """Bind `exp.call` under the engine's program name for readable XProf / TPU profiles."""

    def _call(*args: Any) -> Any:
        return exp.call(*args)

    fn_name = _label(program_name) if program_name else str(getattr(exp, "fun_name", "prog"))
    _call.__name__ = _call.__qualname__ = fn_name
    return _call


def _normalize_dirs(read_dirs: str | os.PathLike[str] | Sequence[str | os.PathLike[str]]) -> list[str]:
    if isinstance(read_dirs, (str, os.PathLike)):
        return [os.fspath(read_dirs)]
    return [os.fspath(d) for d in read_dirs if d]


def _empty_stats() -> dict[str, int | float]:
    return {
        "loaded": 0,
        "exported": 0,
        "traced": 0,
        "failed": 0,
        "load_s": 0.0,
        "export_s": 0.0,
        "first_loaded_s": 0.0,
        "first_exported_s": 0.0,
        "first_traced_s": 0.0,
    }


class _Program:
    """Single-signature AOT program wrapper resolved lazily on first invocation."""

    def __init__(
        self,
        cache: AOTDiskCache,
        fn: Callable[..., Any],
        name: str,
        donate_argnums: tuple[int, ...],
    ) -> None:
        self._cache = cache
        self._fn = fn
        self._name = name
        self._donate = tuple(int(i) for i in donate_argnums)
        self._f: Callable[..., Any] | None = None
        self._sig: str | None = None
        self.origin: str | None = None  # "loaded" | "exported" | "traced"

    def __call__(self, *args: Any) -> Any:
        f = self._f
        if f is None:
            with self._cache._lock:
                f = self._f
                if f is None:
                    return self._first(args)
        try:
            return f(*args)
        except Exception:
            if _has_deleted_leaf(args):
                raise
            return self._handle_signature_mismatch(args)

    def _handle_signature_mismatch(self, args: tuple[Any, ...]) -> Any:
        try:
            same = self._sig is None or _signature(args) == self._sig
        except Exception:  # noqa: BLE001
            same = True
        if same:
            raise
        if self._cache.strict_single_signature:
            raise RuntimeError(
                f"AOT program {self._name!r} called with a second signature under strict_single_signature=True"
            ) from None
        with self._cache._lock:
            self._cache.log(f"   aot: {_label(self._name)} called with a second signature -> traced")
            self._plain()
            fn = self._f
        if fn is None:
            raise RuntimeError(f"AOT fallback program missing for {self._name!r}")
        return fn(*args)

    def _plain(self) -> None:
        self._cache.stats["traced"] = int(self._cache.stats["traced"]) + 1
        self._f = jax.jit(self._fn, donate_argnums=self._donate)
        self._sig = None
        self.origin = "traced"

    def _first(self, args: tuple[Any, ...]) -> Any:
        """Resolve export (load or trace+serialize+re-deserialize) and run the first call."""
        f = self._resolve(args)
        t0 = time.perf_counter()
        try:
            out = f(*args)
        except Exception as e:  # noqa: BLE001
            if self.origin == "traced":
                raise
            # CRITICAL (Spec §5.2): Never fall back to plain jax.jit if a donated input buffer
            # was already consumed/deleted during the failed execution!
            if _has_deleted_leaf(args):
                self._cache.stats["failed"] = int(self._cache.stats["failed"]) + 1
                self._cache.log(
                    f"   aot: {_label(self._name)} ({self.origin}) failed after consuming donated input "
                    f"({type(e).__name__}: {str(e)[:240]}); cannot retry"
                )
                raise
            self._cache.stats["failed"] = int(self._cache.stats["failed"]) + 1
            self._cache.log(
                f"   aot: {_label(self._name)} ({self.origin}) failed on first call "
                f"({type(e).__name__}: {str(e)[:300]}) -> traced"
            )
            self._plain()
            if self._f is None:
                raise RuntimeError(f"AOT fallback program missing for {self._name!r}") from e
            f = self._f
            out = f(*args)
        origin_key = f"first_{self.origin}_s"
        self._cache.stats[origin_key] = float(self._cache.stats[origin_key]) + (time.perf_counter() - t0)
        self._f = f
        return out

    def _try_load_export(self, fname: str, sig: str) -> Callable[..., Any] | None:
        from jax import export as jex

        cache = self._cache
        for d in cache.read_dirs:
            path = os.path.join(d, fname)
            if not os.path.isfile(path):
                continue
            try:
                t0 = time.perf_counter()
                with open(path, "rb") as fh:
                    size = os.fstat(fh.fileno()).st_size
                    if size <= 0 or size > MAX_JAXEXP_BYTES:
                        raise ValueError(f"invalid .jaxexp size {size} bytes (limit {MAX_JAXEXP_BYTES})")
                    blob = bytearray(fh.read())
                exp = jex.deserialize(blob)
                f = jax.jit(_wrap_exported_call(exp, self._name), donate_argnums=self._donate)
                cache.stats["loaded"] = int(cache.stats["loaded"]) + 1
                cache.stats["load_s"] = float(cache.stats["load_s"]) + (time.perf_counter() - t0)
                self._sig = sig
                self.origin = "loaded"
                return f
            except Exception as e:  # noqa: BLE001
                cache.log(f"   aot: {path} unreadable ({type(e).__name__}: {str(e)[:200]}) -> next/trace")
        return None

    def _export_and_reload(
        self, jf: Callable[..., Any], args: tuple[Any, ...], fname: str, sig: str
    ) -> Callable[..., Any] | None:
        from jax import export as jex

        cache = self._cache
        if not cache.write_dir:
            return None
        tmp_path: str | None = None
        final_path = os.path.join(cache.write_dir, fname)
        try:
            t0 = time.perf_counter()
            exported = jex.export(jf)(*args)
            blob = exported.serialize()
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=cache.write_dir,
                prefix=f".{fname}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = fh.name
                fh.write(blob)
            os.replace(tmp_path, final_path)
            tmp_path = None
            # Re-deserialize immediately so XLA compilation cache keys match serve-time loads.
            exp_reloaded = jex.deserialize(bytearray(blob))
            f = jax.jit(_wrap_exported_call(exp_reloaded, self._name), donate_argnums=self._donate)
            cache.stats["exported"] = int(cache.stats["exported"]) + 1
            cache.stats["export_s"] = float(cache.stats["export_s"]) + (time.perf_counter() - t0)
            self._sig = sig
            self.origin = "exported"
            return f
        except Exception as e:  # noqa: BLE001
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            cache.stats["failed"] = int(cache.stats["failed"]) + 1
            cache.log(f"   aot: export of {fname} failed ({type(e).__name__}: {str(e)[:360]}) -> traced")
            return None

    def _resolve(self, args: tuple[Any, ...]) -> Callable[..., Any]:
        cache = self._cache
        sig = _signature(args)
        ctx = cache.context() if cache.context is not None else _stable({"flags": _flags()})
        payload = "\n".join((cache.tag, ctx, _stable(self._name), _stable(self._donate), sig))
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        fname = f"{_label(self._name)}-{digest[:24]}{EXT}"

        loaded = self._try_load_export(fname, sig)
        if loaded is not None:
            return loaded

        jf = jax.jit(self._fn, donate_argnums=self._donate)
        exported = self._export_and_reload(jf, args, fname, sig)
        if exported is not None:
            return exported

        cache.stats["traced"] = int(cache.stats["traced"]) + 1
        self.origin = "traced"
        return jf


class AOTDiskCache:
    """Thread-safe disk-backed `.jaxexp` cache exposing `.jit(fn, name, donate_argnums=())`."""

    def __init__(
        self,
        write_dir: str | os.PathLike[str] | None = None,
        read_dirs: str | os.PathLike[str] | Sequence[str | os.PathLike[str]] = (),
        *,
        context: Callable[[], str] | None = None,
        log: Callable[..., Any] = print,
        strict_single_signature: bool = False,
    ) -> None:
        self._lock = threading.RLock()
        self.write_dir: str | None = None
        self.read_dirs: tuple[str, ...] = ()
        self.tag: str = ""
        self.context: Callable[[], str] | None = context
        self.log: Callable[..., Any] = log
        self.strict_single_signature: bool = bool(strict_single_signature)
        self.stats: dict[str, int | float] = _empty_stats()
        self._programs: dict[str, _Program] = {}
        norm_read = _normalize_dirs(read_dirs)
        if write_dir is not None or norm_read:
            self.configure(
                write_dir=write_dir,
                read_dirs=norm_read,
                context=context,
                log=log,
                strict_single_signature=strict_single_signature,
            )

    @property
    def active(self) -> bool:
        return bool(self.write_dir or self.read_dirs)

    def reset_stats(self) -> None:
        with self._lock:
            self.stats = _empty_stats()

    def configure(
        self,
        write_dir: str | os.PathLike[str] | None = None,
        read_dirs: str | os.PathLike[str] | Sequence[str | os.PathLike[str]] = (),
        *,
        context: Callable[[], str] | None = None,
        log: Callable[..., Any] | None = None,
        strict_single_signature: bool | None = None,
    ) -> AOTDiskCache:
        """Enable or reconfigure disk AOT caching; degrades gracefully if `flatbuffers` is missing."""
        with self._lock:
            if log is not None:
                self.log = log
            if strict_single_signature is not None:
                self.strict_single_signature = bool(strict_single_signature)
            norm_read = _normalize_dirs(read_dirs)
            if write_dir is None and not norm_read:
                self.write_dir = None
                self.read_dirs = ()
                self.context = context
                self.tag = ""
                self._programs.clear()
                return self

            try:
                import flatbuffers  # noqa: F401
            except ImportError:
                self.write_dir = None
                self.read_dirs = ()
                self.context = context
                self.tag = ""
                self._programs.clear()
                self.log("   aot: flatbuffers not installed -> falling back to plain jax.jit")
                return self

            self.tag = _environment_tag(self.log)
            self.write_dir = os.fspath(write_dir) if write_dir is not None else None
            dirs = ([self.write_dir] if self.write_dir else []) + norm_read
            self.read_dirs = tuple(dict.fromkeys(dirs))
            self.context = context
            self._programs.clear()
            if self.write_dir:
                os.makedirs(self.write_dir, exist_ok=True)
            return self

    def jit(
        self,
        fn: Callable[..., Any],
        name: str,
        donate_argnums: tuple[int, ...] = (),
    ) -> Callable[..., Any]:
        """Drop-in `JitWrapper` for `Qwen38Engine(..., jit_wrapper=cache.jit)`."""
        donate = tuple(int(i) for i in donate_argnums)
        with self._lock:
            if not self.active:
                return jax.jit(fn, donate_argnums=donate)
            prog = _Program(self, fn, name, donate)
            self._programs[name] = prog
            return prog

    def summary(self) -> str:
        with self._lock:
            s = dict(self.stats)
        return (
            f"{s['loaded']} loaded (read {s['load_s']:.2f}s, first {s['first_loaded_s']:.2f}s), "
            f"{s['exported']} exported (export {s['export_s']:.2f}s, first {s['first_exported_s']:.2f}s), "
            f"{s['traced']} traced (first {s['first_traced_s']:.2f}s), {s['failed']} failed"
        )


STORE = AOTDiskCache()


def configure(
    write_dir: str | os.PathLike[str] | None = None,
    read_dirs: str | os.PathLike[str] | Sequence[str | os.PathLike[str]] = (),
    *,
    context: Callable[[], str] | None = None,
    log: Callable[..., Any] | None = None,
    strict_single_signature: bool | None = None,
) -> AOTDiskCache:
    """Configure the module-level default AOT disk cache (`STORE`) and return it."""
    return STORE.configure(
        write_dir=write_dir,
        read_dirs=read_dirs,
        context=context,
        log=log,
        strict_single_signature=strict_single_signature,
    )


def reset() -> None:
    """Disable and reset the module-level default AOT disk cache (`STORE`)."""
    with STORE._lock:
        STORE.write_dir = None
        STORE.read_dirs = ()
        STORE.tag = ""
        STORE.context = None
        STORE.strict_single_signature = False
        STORE.reset_stats()
        STORE._programs.clear()


def jit(
    fn: Callable[..., Any],
    name: str,
    donate_argnums: tuple[int, ...] = (),
) -> Callable[..., Any]:
    """Module-level `JitWrapper` backed by `STORE`."""
    return STORE.jit(fn, name, donate_argnums)


def summary() -> str:
    """Human-readable summary of `STORE` AOT cache activity."""
    return STORE.summary()


__all__ = [
    "AOTDiskCache",
    "EXT",
    "MAX_JAXEXP_BYTES",
    "MODULES",
    "STORE",
    "configure",
    "engine_context",
    "jit",
    "reset",
    "summary",
]
