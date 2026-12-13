"""Continuous batching scheduler, HBM accounting, SnapStore, and adaptive MTP policy.

Architecture and invariants (Spec §5.1):
- Single engine thread (`Scheduler.run`) owns every JAX/TPU call.
- Per-shard chip-0 HBM accounting (`free_gb_chip0`) accurately accounts for 2D `("kv", "rep")`
  sharding (where KV caches are 2x replicated across `"rep"`), requiring
  `free_gb_chip0(d0) >= kv_set_gb + 1.50` before admitting a new cache set.
- `SnapStore` uses exactly 2 XLA programs (`snapshot_chunk` non-donating, `restore_chunk`
  donating) over `ceil(pos / snap_chunk)` fixed chunks, storing ONLY the `n_kv` (4) unique
  `"kv"` shards in host RAM via `jax.device_get` on global `P("kv", ...)` arrays and
  replicating across `"rep"` on restore; 48 GDN layers store all 8 unique shards.
- Exact prefix matching (`match_prefix`) requires strict `0 < pos < len(prompt)` (zero
  host `logits_last`), selecting `max(best_live, best_snap)`.
- `MtpPolicy` (active for `B >= 1`, including `B = 1`) calibrates `mtp_step_rows` vs
  `decode_rows` discarding step 0; the active batch runs MTP iff all streams satisfy the
  4 `_spec_ok` guards and `MtpPolicy` beats plain decode.
- Deferred reference release (`_grave`) overlaps `Py_DECREF` with TPU execution and is
  explicitly cleared before `_make_room()` and in `stop()`.
"""

from __future__ import annotations

import collections
import gc
import math
import re
import threading
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from engine.config import Cfg
from engine.engine import (
    MAX_STOP_IDS,
    DeviceSampler,
    Qwen38Engine,
    delete_cache,
    gdn_layer_spec,
    kv_layer_spec,
)

DEFAULT_PREFILL_BUCKETS: tuple[int, ...] = (64, 128, 256, 512, 1024)
DEFAULT_HBM_MARGIN_GB: float = 1.50

# Claude Code per-request noise stripped prior to tokenization to preserve KV prefix caching.
STRIP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\s*<total_tokens>[^<]*</total_tokens>\s*"),
    re.compile(r"x-anthropic-billing-header:[^\n]*\n?"),
)


class QueueFullError(RuntimeError):
    """Raised/recorded when the scheduler pending queue exceeds `max_queue` (HTTP 429)."""


class QueueTimeoutError(TimeoutError):
    """Raised/recorded when a request waits longer than `max_wait_s` in queue (HTTP 503)."""


def strip_prompt_noise(text: str) -> str:
    """Strip volatile Claude Code headers/reminders that would otherwise bust prefix caching."""
    for pat in STRIP_PATTERNS:
        text = pat.sub("", text)
    return text


def free_gb_chip0(d0: Any) -> float:
    """Available HBM on chip 0 (GB) via exact per-shard accounting on `d0`.

    Returns `float('inf')` on CPU backends where `memory_stats()` omits `bytes_limit`
    (CPU tests are bounded by `max_sets`). Summing `s.data.nbytes` over `addressable_shards`
    matching `d0` is exact for arbitrary 2D `("kv", "rep")` shardings and skips deleted arrays.
    """
    stats = d0.memory_stats()
    if not stats or "bytes_limit" not in stats:
        return float("inf")
    live_bytes = 0
    for arr in jax.live_arrays():
        try:
            if arr.is_deleted():
                continue
            for shard in arr.addressable_shards:
                if shard.device == d0:
                    live_bytes += int(shard.data.nbytes)
        except Exception:  # noqa: BLE001 (array concurrently freed)
            continue
    return (float(stats["bytes_limit"]) - float(live_bytes)) / 1e9


def in_use_free_gb(d0: Any) -> float | None:
    """Diagnostic `(bytes_limit - bytes_in_use) / 1e9` on chip 0 (includes loaded executables)."""
    stats = d0.memory_stats()
    if not stats or "bytes_limit" not in stats or "bytes_in_use" not in stats:
        return None
    return round((float(stats["bytes_limit"]) - float(stats["bytes_in_use"])) / 1e9, 3)


def estimate_kv_set_gb(cfg: Cfg, mesh: Mesh, *, has_mtp: bool = True, act_bytes: int = 2) -> float:
    """Estimate exact per-chip HBM footprint (GB) of one complete sequence cache set."""
    loc = cfg.local(n_kv=int(mesh.shape["kv"]), n_rep=int(mesh.shape["rep"]))
    n_kv_layers = cfg.num_superblocks + (1 if has_mtp and cfg.num_nextn_predict_layers > 0 else 0)
    if loc.kv_dtype == "int8":
        kv_one = (
            loc.h_kv_local * loc.max_len * (loc.head_dim // 2) * 4
            + 2 * loc.h_kv_local * loc.max_len * 4
        )
    else:
        kv_one = 2 * loc.h_kv_local * loc.max_len * loc.head_dim * act_bytes
    gdn_one = (
        (loc.conv_k - 1) * loc.c_qkv_local * act_bytes
        + loc.h_v_local * loc.hd_gdn * loc.hd_gdn * 4
    )
    h_carry_bytes = (loc.hidden_size * act_bytes) if (has_mtp and cfg.num_nextn_predict_layers > 0) else 0
    total_bytes = n_kv_layers * kv_one + cfg.num_gdn_layers * gdn_one + h_carry_bytes
    return float(total_bytes) / 1e9


def match_prefix(live_ids: Sequence[int], pos: int, prompt: Sequence[int]) -> int:
    """Strict exact prefix match requiring `0 < pos < len(prompt)` (no stored `logits_last`).

    Returns `pos` when `live_ids[:pos] == prompt[:pos]` and at least 1 suffix token remains
    to be prefilled so token #1 is always sampled on-chip via `DeviceSampler`; `0` otherwise.
    """
    if pos <= 0 or len(prompt) <= pos or len(live_ids) < pos:
        return 0
    a = np.asarray(live_ids[:pos], dtype=np.int32)
    b = np.asarray(prompt[:pos], dtype=np.int32)
    if a.shape != b.shape or not np.array_equal(a, b):
        return 0
    return int(pos)


def find_system_end(
    prompt_ids: Sequence[int],
    *,
    system_prefix_ids: Sequence[int],
    im_end_nl_ids: Sequence[int],
    base_min: int = 512,
) -> int:
    """Return end index of the pinned system prompt section, or 0 if not eligible (Spec §5.1.3).

    Only pins when `prompt_ids` begins with `system_prefix_ids` (`<|im_start|>system\\n`),
    cuts right after the first `im_end_nl_ids` (`<|im_end|>\\n`), and satisfies
    `base_min <= end < len(prompt_ids)`.
    """
    prefix = [int(t) for t in system_prefix_ids]
    delim = [int(t) for t in im_end_nl_ids]
    p_len, d_len = len(prefix), len(delim)
    n_prompt = len(prompt_ids)
    if p_len == 0 or d_len == 0 or n_prompt <= p_len + d_len:
        return 0
    if [int(t) for t in prompt_ids[:p_len]] != prefix:
        return 0
    limit = n_prompt - d_len
    for i in range(p_len, limit):
        if int(prompt_ids[i]) == delim[0] and [int(t) for t in prompt_ids[i : i + d_len]] == delim:
            end = i + d_len
            return end if (end >= base_min and end < n_prompt) else 0
    return 0


def make_system_end_fn(
    tokenizer: Any,
    *,
    base_min: int = 512,
    system_prefix: str = "<|im_start|>system\n",
    im_end_nl: str = "<|im_end|>\n",
) -> Callable[[Sequence[int]], int]:
    """Create a `system_end(prompt_ids) -> int` callback from a tokenizer or encode callable."""

    def _encode(text: str) -> list[int]:
        if callable(tokenizer):
            return [int(t) for t in tokenizer(text)]
        enc = tokenizer.encode(text, add_special_tokens=False)
        ids = enc.ids if hasattr(enc, "ids") else enc
        return [int(t) for t in ids]

    prefix_ids = _encode(system_prefix)
    delim_ids = _encode(im_end_nl)

    def _system_end(prompt_ids: Sequence[int]) -> int:
        return find_system_end(
            prompt_ids,
            system_prefix_ids=prefix_ids,
            im_end_nl_ids=delim_ids,
            base_min=base_min,
        )

    return _system_end


# ---------------------------------------------------------------------------
# SnapStore: 2-program host-RAM prefix cache storing 4 unique "kv" shards
# ---------------------------------------------------------------------------


@dataclass
class SnapEntry:
    """Host-memory snapshot of one conversation prefix."""

    ids: tuple[int, ...]
    n: int
    kv_chunks: list[list[dict[str, np.ndarray]]]
    gdn: list[list[dict[str, np.ndarray]]]
    h_carry: np.ndarray | None
    kv_bytes: int
    gdn_bytes: int
    nbytes: int
    pinned: bool = False


def _tree_nbytes(tree: Any) -> int:
    return sum(int(np.asarray(leaf).nbytes) for leaf in jax.tree_util.tree_leaves(tree))


def _ensure_host_numpy(tree: Any) -> Any:
    return jax.tree_util.tree_map(lambda a: np.asarray(a), jax.device_get(tree))


class SnapStore:
    """Host-RAM LRU cache of parked context snapshots keyed by exact backbone-fed token IDs.

    Uses only 2 compiled XLA programs (`eng.snapshot_chunk` non-donating and
    `eng.restore_chunk` donating) in a unified `ceil(pos / snap_chunk)` loop over all KV
    layers. `jax.device_get` over global `P("kv", ...)` arrays transfers and stores strictly
    the `n_kv` (4) unique `"kv"` shards (half the bytes of all 8 TPU chips), replicating each
    shard across `"rep"` on `restore()`.
    """

    def __init__(
        self,
        eng: Qwen38Engine,
        max_bytes: int,
        *,
        match_fn: Callable[[Sequence[int], int, Sequence[int]], int] = match_prefix,
        log: Callable[..., Any] = print,
        state: dict[str, Any] | None = None,
    ) -> None:
        self.eng = eng
        self.max_bytes = max(0, int(max_bytes))
        self.match_fn = match_fn
        self.log = log
        self.state: dict[str, Any] = state if state is not None else {}
        self.entries: collections.OrderedDict[tuple[int, ...], SnapEntry] = collections.OrderedDict()
        self.bytes: int = 0

    def park(
        self,
        ids: Sequence[int],
        caches: dict[str, Any],
        pos: int,
        *,
        pinned: bool = False,
    ) -> SnapEntry | None:
        """Snapshot `caches` (`pos` committed tokens = `ids`) to host RAM; `caches` stays live."""
        pos_i = int(pos)
        if self.max_bytes <= 0 or pos_i <= 0:
            return None
        key = tuple(int(t) for t in ids[:pos_i])
        if len(key) != pos_i:
            raise ValueError(f"SnapStore.park expected {pos_i} token IDs, got {len(key)}")
        if pos_i > self.eng.cfg.max_len:
            raise ValueError(f"SnapStore.park pos={pos_i} exceeds max_len={self.eng.cfg.max_len}")

        existing = self.entries.get(key)
        if existing is not None:
            existing.pinned = existing.pinned or bool(pinned)
            self.entries.move_to_end(key)
            return existing

        t0 = time.perf_counter()
        n_chunks = int(math.ceil(pos_i / self.eng.cfg.snap_chunk))
        kv_chunks: list[list[dict[str, np.ndarray]]] = []
        kv_bytes = 0
        for c_idx in range(n_chunks):
            sl_dev = self.eng.snapshot_chunk(caches, c_idx)
            try:
                # jax.device_get on global P("kv", ...) arrays transfers ONLY the n_kv (4) unique shards.
                host_chunk = _ensure_host_numpy(sl_dev)
            finally:
                delete_cache(sl_dev)
            kv_bytes += _tree_nbytes(host_chunk)
            kv_chunks.append(host_chunk)

        # 48 GDN layers store all 8 unique shards; h_carry (P()) stores 1 copy.
        host_gdn = _ensure_host_numpy(caches["gdn"])
        gdn_bytes = _tree_nbytes(host_gdn)
        host_hc = _ensure_host_numpy(caches["h_carry"]) if self.eng.has_mtp else None
        hc_bytes = int(host_hc.nbytes) if host_hc is not None else 0
        total_bytes = kv_bytes + gdn_bytes + hc_bytes

        if total_bytes > self.max_bytes:
            self.log(
                f"snap skipped: {pos_i} tokens ({total_bytes / 1e6:.1f} MB) exceeds max_bytes "
                f"({self.max_bytes / 1e6:.1f} MB)"
            )
            return None

        entry = SnapEntry(
            ids=key,
            n=pos_i,
            kv_chunks=kv_chunks,
            gdn=host_gdn,
            h_carry=host_hc,
            kv_bytes=kv_bytes,
            gdn_bytes=gdn_bytes,
            nbytes=total_bytes,
            pinned=bool(pinned),
        )

        # Keep the 2 latest unpinned turn boundaries of the same conversation; supersede older prefixes.
        if not entry.pinned:
            older = sorted(
                (k for k, o in self.entries.items() if not o.pinned and len(k) < len(key) and key[: len(k)] == k),
                key=len,
            )
            for old_k in older[:-1]:
                self._drop(old_k)

        self.entries[key] = entry
        self.bytes += entry.nbytes

        while self.bytes > self.max_bytes and len(self.entries) > 1:
            victims = [k for k, o in self.entries.items() if not o.pinned and k != key]
            if not victims:
                victims = [k for k in self.entries if k != key]
            if not victims:
                break
            self._drop(victims[0])

        elapsed = time.perf_counter() - t0
        stat_key = "snap_pins" if entry.pinned else "snap_parks"
        self.state[stat_key] = int(self.state.get(stat_key, 0)) + 1
        self.state["snap_entries"] = len(self.entries)
        self.state["snap_bytes"] = self.bytes
        self.state["snap_s"] = float(self.state.get("snap_s", 0.0)) + elapsed
        self.log(
            f"parked {pos_i} tokens ({n_chunks} chunks, {total_bytes / 1e6:.1f} MB, "
            f"{'pinned' if entry.pinned else 'lru'}) in {elapsed:.2f}s; "
            f"store {len(self.entries)} entries, {self.bytes / 1e9:.2f} GB"
        )
        return entry

    def _drop(self, key: tuple[int, ...]) -> None:
        entry = self.entries.pop(key)
        self.bytes -= entry.nbytes

    def lookup(self, prompt: Sequence[int], *, touch: bool = True) -> tuple[int, SnapEntry | None]:
        """Return `(k, entry)` for the longest exact prefix with `len(prompt) > entry.n`, or `(0, None)`."""
        best_k = 0
        best_entry: SnapEntry | None = None
        for entry in list(self.entries.values()):
            if entry.n <= best_k:
                continue
            k = self.match_fn(entry.ids, entry.n, prompt)
            if k > best_k and k < len(prompt):
                best_k = k
                best_entry = entry
        if best_entry is not None and touch:
            self.entries.move_to_end(best_entry.ids)
        return best_k, best_entry

    def restore(self, entry: SnapEntry) -> dict[str, Any]:
        """Restore `entry` into a freshly allocated device cache set (replicates `"kv"` across `"rep"`)."""
        t0 = time.perf_counter()
        eng = self.eng
        mesh = eng.mesh
        kv_sh = jax.tree_util.tree_map(lambda sp: NamedSharding(mesh, sp), kv_layer_spec(eng.cfg))
        gdn_sh = jax.tree_util.tree_map(lambda sp: NamedSharding(mesh, sp), gdn_layer_spec())
        hc_sh = NamedSharding(mesh, P())

        caches = eng.alloc_cache()
        try:
            for c_idx, host_chunk in enumerate(entry.kv_chunks):
                sl_dev = [
                    jax.tree_util.tree_map(lambda arr, sh: jax.device_put(arr, sh), layer_d, kv_sh)
                    for layer_d in host_chunk
                ]
                try:
                    eng.restore_chunk(caches, sl_dev, c_idx)
                    # Wait for this chunk's restore before freeing sl_dev / queuing the next H2D chunk
                    # so peak transient HBM stays strictly bounded to 1 chunk (~72 MB/chip in bf16).
                    jax.block_until_ready(caches["kv"][-1])
                finally:
                    delete_cache(sl_dev)

            delete_cache(caches["gdn"])
            caches["gdn"] = [
                [
                    jax.tree_util.tree_map(lambda arr, sh: jax.device_put(arr, sh), g_layer, gdn_sh)
                    for g_layer in blk_gdn
                ]
                for blk_gdn in entry.gdn
            ]
            if eng.has_mtp:
                delete_cache(caches["h_carry"])
                assert entry.h_carry is not None
                caches["h_carry"] = jax.device_put(entry.h_carry, hc_sh)
        except Exception:
            delete_cache(caches)
            raise

        elapsed = time.perf_counter() - t0
        self.state["snap_hits"] = int(self.state.get("snap_hits", 0)) + 1
        self.state["snap_s"] = float(self.state.get("snap_s", 0.0)) + elapsed
        return caches


# ---------------------------------------------------------------------------
# Adaptive MTP Policy (active for B >= 1, calibrated discarding step 0)
# ---------------------------------------------------------------------------


class MtpPolicy:
    """Adaptive speculative decoding policy deciding MTP (`k=3`) vs plain `decode_rows` for `B >= 1`.

    `costs` maps batch size `B -> (mtp_ms, plain_ms)`. Each active stream maintains an EMA
    of tokens emitted per MTP cycle (`1..4`). MTP runs when expected tokens/ms beats
    `margin * B / plain_ms`, with sticky hysteresis (`hold`, `stay`) and periodic `probe`.
    """

    def __init__(
        self,
        costs: Mapping[int, tuple[float, float]] | None = None,
        *,
        prior: float = 2.6,
        alpha: float = 0.15,
        hold: int = 8,
        stay: float = 0.9,
        probe: int = 32,
    ) -> None:
        self.costs: dict[int, tuple[float, float]] = {
            int(b): (float(c[0]), float(c[1])) for b, c in (costs or {}).items()
        }
        self.prior = float(prior)
        self.alpha = float(alpha)
        self.hold = max(0, int(hold))
        self.stay = float(stay)
        self.probe = max(1, int(probe))

    def start_stream(self, stream: _Stream) -> None:
        stream.mtp_ema = self.prior

    def update_stream(self, stream: _Stream, n_emitted: int) -> None:
        if stream.mtp_ema is None:
            stream.mtp_ema = self.prior
        stream.mtp_ema += self.alpha * (float(n_emitted) - stream.mtp_ema)

    def beats_plain(self, streams: Sequence[_Stream], *, margin: float = 1.0) -> bool:
        bsz = len(streams)
        pair = self.costs.get(bsz)
        if pair is None:
            return False
        mtp_ms, plain_ms = pair
        if mtp_ms <= 0.0 or plain_ms <= 0.0:
            return False
        expected_toks = sum(self.prior if s.mtp_ema is None else s.mtp_ema for s in streams)
        return (expected_toks / mtp_ms) > (margin * float(bsz) / plain_ms)

    def calibrate(
        self,
        eng: Qwen38Engine,
        batch_sizes: Sequence[int] = (1,),
        *,
        warmup_discard: int = 1,
        measure_steps: int = 3,
        log: Callable[..., Any] | None = None,
    ) -> dict[int, tuple[float, float]]:
        """Measure `(mtp_ms, plain_ms)` per batch size on `eng`, discarding initial step(s) (step 0)."""
        if not eng.has_mtp or not batch_sizes:
            return self.costs
        discard = max(1, int(warmup_discard))
        steps = max(1, int(measure_steps))
        sizes = sorted({int(b) for b in batch_sizes if int(b) >= 1})
        if not sizes:
            return self.costs

        max_b = max(sizes)
        caches = [eng.alloc_cache() for _ in range(max_b)]
        sampler = DeviceSampler(temperature=0.0, top_p=1.0, top_k=0, seed=0)
        try:
            for bsz in sizes:
                sub = caches[:bsz]
                toks = [0] * bsz
                pos = [1] * bsz

                # Plain decode_rows: discard step 0..discard-1, then time `steps`.
                for _ in range(discard):
                    _ = eng.decode_rows(sub, toks, pos, sampler)
                t0 = time.perf_counter()
                for _ in range(steps):
                    _ = eng.decode_rows(sub, toks, pos, sampler)
                plain_ms = ((time.perf_counter() - t0) / steps) * 1000.0

                # MTP: bootstrap once, discard step 0..discard-1, then time `steps`.
                dr, ca, q_p = eng.mtp_start_rows(sub, toks, pos, sampler)
                try:
                    for _ in range(discard):
                        _, _, nd, nc, nq = eng.mtp_step_rows(sub, toks, dr, ca, q_p, pos, sampler)
                        jax.block_until_ready(nd)
                        delete_cache((dr, ca, q_p))
                        dr, ca, q_p = nd, nc, nq
                    t0 = time.perf_counter()
                    for _ in range(steps):
                        _, _, nd, nc, nq = eng.mtp_step_rows(sub, toks, dr, ca, q_p, pos, sampler)
                        jax.block_until_ready(nd)
                        delete_cache((dr, ca, q_p))
                        dr, ca, q_p = nd, nc, nq
                    mtp_ms = ((time.perf_counter() - t0) / steps) * 1000.0
                finally:
                    delete_cache((dr, ca, q_p))

                self.costs[bsz] = (mtp_ms, plain_ms)
                if log is not None:
                    log(f"mtp calibrate B={bsz}: mtp={mtp_ms:.2f}ms, plain={plain_ms:.2f}ms")
        finally:
            for c in caches:
                delete_cache(c)
        return self.costs


# ---------------------------------------------------------------------------
# Request, Stream, and Continuous Batching Scheduler
# ---------------------------------------------------------------------------


class Request:
    """One text-generation request submitted to `Scheduler`.

    `budget` (optional): `(max_think_tokens, think_end_id, forced_ids)` — if `think_end_id`
    has not been emitted within `max_think_tokens` output tokens, the scheduler forces
    `forced_ids` in plain decode mode.
    """

    def __init__(
        self,
        prompt: Sequence[int],
        max_new: int,
        *,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: int | None = None,
        on_token: Callable[[int], None] | None = None,
        on_done: Callable[[], None] | None = None,
        rid: str | None = None,
        budget: tuple[int, int, Sequence[int]] | None = None,
    ) -> None:
        self.prompt: list[int] = [int(t) for t in prompt]
        self.max_new: int = int(max_new)
        self.temperature: float = float(temperature)
        self.top_p: float = float(top_p)
        self.top_k: int = int(top_k)
        self.seed: int | None = None if seed is None else int(seed)
        self.on_token = on_token
        self.on_done = on_done
        self.rid = rid
        self.budget = budget

        self.out: list[int] = []
        self.done = threading.Event()
        self.error: BaseException | None = None
        self.cancelled: bool = False
        self.stop_reason: str | None = None
        self.reused: int = 0
        self.prefill_s: float = 0.0
        self.t_submit: float = time.time()
        self._t_submit_mono: float = time.monotonic()
        self.t_first: float | None = None
        self.t_end: float | None = None

    def cancel(self) -> None:
        self.cancelled = True

    @property
    def decode_s(self) -> float:
        end = self.t_end if self.t_end is not None else time.time()
        start = self.t_first if self.t_first is not None else self.t_submit
        return max(0.0, end - start)


class _Stream:
    """Admitted active stream owning its device cache set, backbone-fed IDs, and pending anchor token."""

    def __init__(
        self,
        req: Request,
        caches: dict[str, Any],
        pos: int,
        fed: Sequence[int],
        tok: int,
        max_new: int,
    ) -> None:
        self.req = req
        self.caches = caches
        self.pos = int(pos)
        self.fed: list[int] = [int(t) for t in fed]
        self.seen: list[int] = []  # Tokens fed to backbone after `fed` (len(fed)+len(seen) == pos)
        self.tok: int = int(tok)  # Last emitted token (NOT yet fed to backbone)
        self.max_new: int = int(max_new)
        self.open: bool = req.budget is not None
        self.force: list[int] = []
        self.mtp_ema: float | None = None


def _shallow_cache_refs(streams: Sequence[_Stream]) -> list[tuple[list[Any], list[Any], Any, Any]]:
    """Capture current cache handles before an in-place step so `Py_DECREF` overlaps the next dispatch."""
    return [
        (list(s.caches["kv"]), [list(b) for b in s.caches["gdn"]], s.caches["mtp_kv"], s.caches["h_carry"])
        for s in streams
    ]


def _resolve_prefill_buckets(max_len: int, prefill_buckets: Sequence[int] | None) -> tuple[int, ...]:
    if prefill_buckets is not None:
        buckets = tuple(sorted({int(b) for b in prefill_buckets}))
        if not buckets or buckets[0] <= 0 or buckets[-1] > max_len:
            raise ValueError(f"prefill_buckets {buckets} must be positive ints <= max_len ({max_len})")
        return buckets
    filtered = tuple(b for b in DEFAULT_PREFILL_BUCKETS if b <= max_len)
    return filtered if filtered else (int(max_len),)


class Scheduler:
    """Single-threaded JAX continuous-batching scheduler with LRU HBM cache, SnapStore, and MTP."""

    def __init__(
        self,
        eng: Qwen38Engine,
        stop_ids: Sequence[int] = (),
        *,
        max_streams: int = 4,
        max_sets: int | None = None,
        max_queue: int = 8,
        max_wait_s: float = 90.0,
        min_free_gb: float | None = None,
        hbm_margin_gb: float = DEFAULT_HBM_MARGIN_GB,
        prefill_buckets: Sequence[int] | None = None,
        match_fn: Callable[[Sequence[int], int, Sequence[int]], int] = match_prefix,
        system_end: Callable[[Sequence[int]], int] | None = None,
        snaps: SnapStore | None = None,
        snap_host_gb: float = 48.0,
        base_min: int = 512,
        snap_min: int = 256,
        spec: MtpPolicy | None = None,
        seed: int | None = None,
        log: Callable[..., Any] = print,
        state: dict[str, Any] | None = None,
    ) -> None:
        stop_tuple = tuple(sorted({int(t) for t in stop_ids}))
        if len(stop_tuple) > MAX_STOP_IDS:
            raise ValueError(f"At most {MAX_STOP_IDS} stop_ids supported, got {len(stop_tuple)}")

        self.eng = eng
        self.stop_ids: frozenset[int] = frozenset(stop_tuple)
        self._stop_ids_tuple: tuple[int, ...] = stop_tuple
        self.max_streams = max(1, int(max_streams))
        self.max_sets = max(self.max_streams, int(max_sets if max_sets is not None else self.max_streams + 1))
        self.max_queue = max(0, int(max_queue))
        self.max_wait_s = max(0.0, float(max_wait_s))
        self.prefill_buckets: tuple[int, ...] = _resolve_prefill_buckets(eng.cfg.max_len, prefill_buckets)
        self.piece: int = self.prefill_buckets[-1]
        self.match_fn = match_fn
        self.system_end: Callable[[Sequence[int]], int] = system_end or (lambda _p: 0)
        self.base_min = max(0, int(base_min))
        self.snap_min = max(0, int(snap_min))
        self.log = log
        self.state: dict[str, Any] = state if state is not None else {}

        self.kv_set_gb: float = estimate_kv_set_gb(eng.cfg, eng.mesh, has_mtp=eng.has_mtp)
        self.min_free_gb: float = (
            float(min_free_gb)
            if min_free_gb is not None
            else (self.kv_set_gb + max(0.0, float(hbm_margin_gb)))
        )

        self.snaps: SnapStore = (
            snaps
            if snaps is not None
            else SnapStore(
                eng,
                int(max(0.0, float(snap_host_gb)) * 1e9),
                match_fn=match_fn,
                log=log,
                state=self.state,
            )
        )
        self.spec: MtpPolicy | None = spec if (spec is not None and eng.has_mtp) else None
        self.seed = seed

        self.live: collections.OrderedDict[int, dict[str, Any]] = collections.OrderedDict()
        self._live_n: int = 0
        self.active: list[_Stream] = []
        self.pending: collections.deque[Request] = collections.deque()
        self.cond = threading.Condition()

        self.sampler = DeviceSampler(1.0, 0.95, 20, seed=seed)
        self._first_sampler = DeviceSampler(1.0, 0.95, 20, seed=None if seed is None else seed + 1)
        self._members: tuple[int, ...] | None = None
        self._mtp_batch: dict[str, Any] | None = None
        self._mtp_hold: int = 0
        self._mtp_skip: int = 0
        self._grave: Any = None

        self._stop: bool = False
        self._paused: bool = False
        self._idle = threading.Event()
        self._waits: int = 0
        self._t_step: float | None = None
        self.thread: threading.Thread | None = None
        self.steps: int = 0

    # ---- Client API ----

    def submit(self, req: Request) -> Request:
        """Validate and atomically enqueue `req` (enforcing `max_queue` inside `self.cond`)."""
        if len(req.prompt) == 0:
            self._fail(req, ValueError("prompt must be non-empty"))
            return req
        if req.max_new <= 0:
            self._fail(req, ValueError(f"max_new must be > 0, got {req.max_new}"))
            return req
        if len(req.prompt) + 1 >= self.eng.cfg.max_len:
            self._fail(
                req,
                ValueError(
                    f"prompt length {len(req.prompt)} leaves no generation room for max_len={self.eng.cfg.max_len}"
                ),
            )
            return req

        with self.cond:
            if self._stop:
                self._fail(req, RuntimeError("Scheduler is stopped"), "error")
                return req
            if self.max_queue > 0 and len(self.pending) >= self.max_queue:
                self._fail(
                    req,
                    QueueFullError(f"Queue full ({len(self.pending)}/{self.max_queue} pending requests)"),
                    "queue_full",
                )
                return req
            self.pending.append(req)
            self.cond.notify()
        return req

    def start(self) -> threading.Thread:
        if self.thread is not None and self.thread.is_alive():
            return self.thread
        self._stop = False
        self.thread = threading.Thread(target=self.run, daemon=True, name="qwen38-scheduler")
        self.thread.start()
        return self.thread

    def stop(self, timeout: float = 60.0) -> None:
        with self.cond:
            self._stop = True
            self._paused = False
            while self.pending:
                req = self.pending.popleft()
                self._fail(req, None, "cancelled")
            self.cond.notify_all()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=timeout)
        self._clear_mtp_batch()
        self._grave = None
        for ctx in self.live.values():
            self._free_set(ctx["caches"])
        for s in list(self.active):
            self._free_set(s.caches)
            if not s.req.done.is_set():
                self._fail(s.req, None, "cancelled")
        self.live.clear()
        self.active.clear()
        self._members = None

    def pause(self, timeout: float = 60.0) -> bool:
        with self.cond:
            self._paused = True
            self.cond.notify_all()
        return self._idle.wait(timeout)

    def resume(self) -> None:
        with self.cond:
            self._paused = False
            self.cond.notify_all()

    @staticmethod
    def _free_set(caches: Any) -> None:
        delete_cache(caches)

    @property
    def n_sets(self) -> int:
        return len(self.active) + len(self.live)

    def free_gb(self) -> float:
        return free_gb_chip0(self.eng.mesh.devices.flat[0])

    def _clear_mtp_batch(self) -> None:
        batch = self._mtp_batch
        if batch is not None:
            delete_cache((batch["drafts"], batch["cand"], batch["q"]))
            self._mtp_batch = None

    def _pick_bucket(self, valid_len: int) -> int:
        for b in self.prefill_buckets:
            if b >= valid_len:
                return b
        return self.prefill_buckets[-1]

    def _find_best_live(self, prompt: Sequence[int]) -> tuple[int, int | None]:
        best_k = 0
        best_key: int | None = None
        for key, ctx in self.live.items():
            if ctx["pos"] <= best_k:
                continue
            k = self.match_fn(ctx["ids"], ctx["pos"], prompt)
            if k > best_k and k < len(prompt):
                best_k = k
                best_key = key
        return best_k, best_key

    def _make_room(self) -> None:
        """Clear `_grave` and park LRU live contexts until both `max_sets` and HBM margin allow allocation."""
        self._grave = None
        while self.live:
            f_gb = self.free_gb()
            if self.n_sets < self.max_sets and (self.min_free_gb <= 0.0 or f_gb >= self.min_free_gb):
                break
            _, ctx = self.live.popitem(last=False)
            if ctx["pos"] >= self.snap_min:
                self.snaps.park(ctx["ids"], ctx["caches"], ctx["pos"], pinned=False)
            self._free_set(ctx["caches"])
            del ctx

    def _headroom(self, next_req: Request | None = None) -> bool:
        """Return True if `next_req` can be admitted (reusing live HBM or allocating with HBM headroom)."""
        if next_req is not None and self.live:
            k_live, live_key = self._find_best_live(next_req.prompt)
            if live_key is not None:
                k_snap, _ = self.snaps.lookup(next_req.prompt, touch=False)
                if k_live >= k_snap:
                    # Reuses an existing live HBM set without allocating a new one.
                    return True
        self._make_room()
        if self.n_sets >= self.max_sets:
            return False
        if self.min_free_gb <= 0.0:
            return True
        return self.free_gb() >= self.min_free_gb

    # ---- Engine Thread Loop ----

    def run(self) -> None:
        while not self._stop:
            req: Request | None = None
            with self.cond:
                while not self._stop and (self._paused or (not self.pending and not self.active)):
                    if self._paused:
                        self._idle.set()
                    self._t_step = None
                    self.cond.wait(timeout=1.0)
                self._idle.clear()
                if self._stop:
                    break

                # Expire queued requests exceeding max_wait_s (-> HTTP 503).
                if self.max_wait_s > 0.0:
                    now = time.monotonic()
                    while self.pending and (now - self.pending[0]._t_submit_mono) > self.max_wait_s:
                        old = self.pending.popleft()
                        waited = now - old._t_submit_mono
                        self._fail(
                            old,
                            QueueTimeoutError(f"Queued for {waited:.1f}s without an available cache set"),
                            "queue_timeout",
                        )

                if self.pending and len(self.active) < self.max_streams:
                    if self._headroom(self.pending[0]):
                        req = self.pending.popleft()
                    elif not self.active:
                        if self._waits % 10 == 0:
                            f_gb = self.free_gb()
                            in_use = in_use_free_gb(self.eng.mesh.devices.flat[0])
                            self.log(
                                f"admission waits: {len(self.live)} live, free HBM {f_gb:.3f} GB "
                                f"(need >= {self.min_free_gb:.2f} GB, in-use free {in_use} GB)"
                            )
                        self._waits += 1
                        wait_s = min(1.0, max(0.01, self.max_wait_s / 4.0)) if self.max_wait_s > 0.0 else 1.0
                        self.cond.wait(timeout=wait_s)
                        continue
                elif self.pending and not self.active:
                    wait_s = min(1.0, max(0.01, self.max_wait_s / 4.0)) if self.max_wait_s > 0.0 else 1.0
                    self.cond.wait(timeout=wait_s)
                    continue

            if req is not None:
                if req.cancelled:
                    self._fail(req, None, "cancelled")
                    continue
                try:
                    self._admit(req)
                except Exception as e:  # noqa: BLE001
                    self.log("admission failed:\n" + traceback.format_exc()[-1500:])
                    err_msg = f"{type(e).__name__}: {str(e)[:800]}"
                    del e
                    self._fail(req, RuntimeError(err_msg), "error")
                    gc.collect()
                continue

            if self.active:
                self._safe_step()

    def _safe_step(self) -> None:
        try:
            self._step()
        except Exception as e:  # noqa: BLE001
            self.log("decode step failed:\n" + traceback.format_exc()[-1500:])
            err = RuntimeError(f"{type(e).__name__}: {str(e)[:800]}")
            del e
            self._clear_mtp_batch()
            self._grave = None
            for s in list(self.active):
                s.req.error = err
                self._finish(s, "error", keep=False)
            self.active.clear()
            self._members = None
            gc.collect()

    def _fail(self, req: Request, error: BaseException | None, reason: str = "error") -> None:
        req.error = error
        req.stop_reason = req.stop_reason or reason
        req.t_end = time.time()
        if req.on_done is not None:
            try:
                req.on_done()
            except Exception:  # noqa: BLE001
                pass
        req.done.set()

    def _prefill_range(
        self,
        req: Request,
        start: int,
        end: int,
        caches: dict[str, Any],
        pos: int,
    ) -> tuple[jax.Array | None, int]:
        """Prefill `req.prompt[start:end]` in bucketed pieces, checking cancellation and interleaving decode."""
        logits_last: jax.Array | None = None
        prompt = req.prompt
        try:
            for x in range(start, end, self.piece):
                if req.cancelled:
                    delete_cache(logits_last)
                    return None, pos
                y = min(end, x + self.piece)
                chunk = prompt[x:y]
                valid_len = len(chunk)
                bucket_len = self._pick_bucket(valid_len)
                buf = np.zeros((bucket_len,), dtype=np.int32)
                buf[:valid_len] = chunk
                prev_logits = logits_last
                logits_last = self.eng.prefill_piece(caches, buf, pos=pos, valid_len=valid_len)
                if prev_logits is not None:
                    delete_cache(prev_logits)
                pos += valid_len
                if y < end and self.active:
                    self._safe_step()
            return logits_last, pos
        except Exception:
            delete_cache(logits_last)
            raise

    def _admit(self, req: Request) -> None:
        prompt = req.prompt
        t0 = time.perf_counter()
        st = self.state

        # Choose max(best_live, best_snap); ties prefer live HBM (zero restore overhead).
        k_live, live_key = self._find_best_live(prompt)
        k_snap, snap_entry = self.snaps.lookup(prompt, touch=False)

        owned_caches: dict[str, Any] | None = None
        logits_last: jax.Array | None = None
        try:
            if k_live > 0 and k_live >= k_snap and live_key is not None:
                ctx = self.live.pop(live_key)
                owned_caches = ctx["caches"]
                pos = int(ctx["pos"])
                del ctx
                st["prefix_hits"] = int(st.get("prefix_hits", 0)) + 1
                st["prefix_tokens_reused"] = int(st.get("prefix_tokens_reused", 0)) + k_live
                req.reused = k_live
                logits_last, pos = self._prefill_range(req, k_live, len(prompt), owned_caches, pos)
            elif k_snap > 0 and snap_entry is not None:
                self._make_room()
                self.snaps.entries.move_to_end(snap_entry.ids)
                owned_caches = self.snaps.restore(snap_entry)
                pos = int(snap_entry.n)
                st["prefix_tokens_reused"] = int(st.get("prefix_tokens_reused", 0)) + k_snap
                req.reused = k_snap
                logits_last, pos = self._prefill_range(req, k_snap, len(prompt), owned_caches, pos)
            else:
                self._make_room()
                owned_caches = self.eng.alloc_cache()
                pos = 0
                n_sys = self.system_end(prompt) if self.snaps.max_bytes > 0 else 0
                if n_sys >= self.base_min and n_sys < len(prompt):
                    sys_logits, pos = self._prefill_range(req, 0, n_sys, owned_caches, 0)
                    delete_cache(sys_logits)
                    if req.cancelled:
                        self._fail(req, None, "cancelled")
                        return
                    self.snaps.park(prompt[:n_sys], owned_caches, pos, pinned=True)
                    logits_last, pos = self._prefill_range(req, n_sys, len(prompt), owned_caches, pos)
                else:
                    logits_last, pos = self._prefill_range(req, 0, len(prompt), owned_caches, 0)

            if req.cancelled or logits_last is None:
                self._fail(req, None, "cancelled")
                return

            # Sample token #1 strictly on-chip via DeviceSampler (Spec §4.4.6).
            if req.seed is not None:
                first_samp = DeviceSampler(req.temperature, req.top_p, req.top_k, seed=req.seed)
            else:
                self._first_sampler.set(req.temperature, req.top_p, req.top_k)
                first_samp = self._first_sampler

            tok = self.eng.sample_first_token(logits_last, first_samp)
            delete_cache(logits_last)
            logits_last = None

            self._t_step = None
            req.prefill_s = time.perf_counter() - t0
            st["prefill_s"] = float(st.get("prefill_s", 0.0)) + req.prefill_s

            max_new = max(1, min(req.max_new, self.eng.cfg.max_len - pos - 1))
            stream = _Stream(req, owned_caches, pos, prompt, tok, max_new)
            # Ownership transferred cleanly to `stream`.
            owned_caches = None
            req.t_first = time.time()
            self.active.append(stream)
            self._members = None
            self._clear_mtp_batch()
            self._emit(stream, tok)
        finally:
            delete_cache(logits_last)
            if owned_caches is not None:
                self._free_set(owned_caches)

    def _emit(self, s: _Stream, tok: int) -> None:
        req = s.req
        req.out.append(int(tok))
        if s.open and req.budget is not None and tok == req.budget[1]:
            s.open = False
        if req.on_token is not None and not req.cancelled:
            try:
                req.on_token(int(tok))
            except Exception as e:  # noqa: BLE001
                self.log(f"on_token failed ({type(e).__name__}: {str(e)[:200]}): cancelling {req.rid}")
                req.cancelled = True
        if tok in self.stop_ids:
            self._finish(s, "stop")
        elif len(req.out) >= s.max_new or s.pos + 1 >= self.eng.cfg.max_len:
            self._finish(s, "length")
        elif req.cancelled:
            self._finish(s, "cancelled")

    def _finish(self, s: _Stream, reason: str, *, keep: bool = True) -> None:
        req = s.req
        self._clear_mtp_batch()
        if s in self.active:
            self.active.remove(s)
            self._members = None
        if keep:
            self._live_n += 1
            # Invariant (Spec §5.1.3): `ids` stores strictly the exact `s.pos` tokens fed to the backbone.
            self.live[self._live_n] = {
                "ids": s.fed + s.seen,
                "caches": s.caches,
                "pos": s.pos,
            }
        else:
            self._free_set(s.caches)
        req.stop_reason = req.stop_reason or reason
        req.t_end = time.time()
        self.state["tokens"] = int(self.state.get("tokens", 0)) + len(req.out)
        if req.on_done is not None:
            try:
                req.on_done()
            except Exception as e:  # noqa: BLE001
                self.log(f"on_done failed ({type(e).__name__}: {str(e)[:200]}) for {req.rid}")
        req.done.set()

    # ---- Decoding (4 _spec_ok guards + unified B >= 1 MTP vs plain decode_rows) ----

    def _spec_ok(self, s: _Stream) -> bool:
        """All 4 Spec §5.1.2 guards required for stream `s` to participate in an MTP k=3 cycle."""
        if self.spec is None or not self.eng.has_mtp:
            return False
        if s.force:
            return False
        if s.open and s.req.budget is not None and len(s.req.out) + 4 >= s.req.budget[0]:
            return False
        if len(s.req.out) + 4 >= s.max_new:
            return False
        if s.pos + 6 >= self.eng.cfg.max_len:
            return False
        return True

    def _use_mtp_for_batch(self, act: list[_Stream]) -> bool:
        pol = self.spec
        if pol is None or not self.eng.has_mtp:
            return False
        if len(act) not in pol.costs or not all(self._spec_ok(s) for s in act):
            return False
        for s in act:
            if s.mtp_ema is None:
                pol.start_stream(s)
        same_batch = (
            self._mtp_batch is not None
            and [id(x) for x in self._mtp_batch["streams"]] == [id(x) for x in act]
        )
        if same_batch:
            self._mtp_hold -= 1
            ok = self._mtp_hold >= 0 or pol.beats_plain(act, margin=pol.stay)
        else:
            ok = pol.beats_plain(act, margin=1.0) or self._mtp_skip >= pol.probe
            self._mtp_hold = pol.hold
        self._mtp_skip = 0 if ok else (self._mtp_skip + 1)
        return ok

    def _step(self) -> None:
        for s in list(self.active):
            if s.req.cancelled:
                self._finish(s, "cancelled")
        act = list(self.active)
        if not act:
            return
        if self._use_mtp_for_batch(act):
            self._mtp_step_batch(act)
        else:
            self._plain_step_batch(act)

    def _record_step_stats(self, n_tokens: int, dt_s: float, t_end: float, *, is_mtp: bool) -> None:
        self.steps += 1
        st = self.state
        st["steps"] = self.steps
        st["step_tokens"] = int(st.get("step_tokens", 0)) + n_tokens
        st["decode_s"] = float(st.get("decode_s", 0.0)) + dt_s
        if is_mtp:
            st["mtp_steps"] = int(st.get("mtp_steps", 0)) + 1
            st["mtp_tokens"] = int(st.get("mtp_tokens", 0)) + n_tokens
        else:
            st["plain_steps"] = int(st.get("plain_steps", 0)) + 1
        if self._t_step is not None:
            st["step_s"] = float(st.get("step_s", 0.0)) + (t_end - self._t_step)
            st["steps_busy"] = int(st.get("steps_busy", 0)) + 1
        self._t_step = t_end

    def _sync_batch_sampler(self, act: list[_Stream]) -> None:
        members = tuple(id(s) for s in act)
        if members != self._members:
            self.sampler.set(
                [s.req.temperature for s in act],
                [s.req.top_p for s in act],
                [s.req.top_k for s in act],
            )
            self._members = members

    def _plain_step_batch(self, act: list[_Stream]) -> None:
        self._clear_mtp_batch()
        self._sync_batch_sampler(act)
        old_refs = _shallow_cache_refs(act)
        t0 = time.perf_counter()
        self._grave = None
        next_toks = self.eng.decode_rows(
            [s.caches for s in act],
            [s.tok for s in act],
            [s.pos for s in act],
            self.sampler,
        )
        t1 = time.perf_counter()
        self._grave = old_refs
        self._record_step_stats(len(act), t1 - t0, t1, is_mtp=False)

        for r, s in enumerate(act):
            tok = int(next_toks[r])
            if s.open and not s.force and s.req.budget is not None and len(s.req.out) >= s.req.budget[0]:
                s.force = [int(x) for x in s.req.budget[2]]
            if s.force:
                tok = int(s.force.pop(0))
            s.seen.append(s.tok)
            s.pos += 1
            s.tok = tok
        for s in act:
            self._emit(s, s.tok)

    def _mtp_step_batch(self, act: list[_Stream]) -> None:
        assert self.spec is not None
        self._sync_batch_sampler(act)
        if (
            self._mtp_batch is None
            or [id(x) for x in self._mtp_batch["streams"]] != [id(x) for x in act]
        ):
            self._clear_mtp_batch()
            drafts, cand, q_p = self.eng.mtp_start_rows(
                [s.caches for s in act],
                [s.tok for s in act],
                [s.pos for s in act],
                self.sampler,
            )
            self._mtp_batch = {
                "streams": list(act),
                "drafts": drafts,
                "cand": cand,
                "q": q_p,
            }
            self.state["mtp_starts"] = int(self.state.get("mtp_starts", 0)) + 1

        batch = self._mtp_batch
        prev_drafts, prev_cand, prev_q = batch["drafts"], batch["cand"], batch["q"]
        old_refs = _shallow_cache_refs(act)
        t0 = time.perf_counter()
        self._grave = None
        a_np, bonus_np, next_d, next_c, next_q = self.eng.mtp_step_rows(
            [s.caches for s in act],
            [s.tok for s in act],
            prev_drafts,
            prev_cand,
            prev_q,
            [s.pos for s in act],
            self.sampler,
            stop_ids=self._stop_ids_tuple,
        )
        prev_drafts_np = np.asarray(prev_drafts, dtype=np.int32)
        t1 = time.perf_counter()

        delete_cache((prev_drafts, prev_cand, prev_q))
        batch["drafts"], batch["cand"], batch["q"] = next_d, next_c, next_q
        self._grave = old_refs

        # Update every stream's committed backbone state BEFORE calling `_emit` (which may finish streams).
        bursts: list[tuple[_Stream, list[int]]] = []
        n_total = 0
        for r, s in enumerate(act):
            acc = int(a_np[r])
            bonus = int(bonus_np[r])
            accepted_drafts = prev_drafts_np[r, :acc].tolist()
            emitted = accepted_drafts + [bonus]
            self.spec.update_stream(s, len(emitted))
            s.seen.append(s.tok)
            s.seen.extend(accepted_drafts)
            s.pos += acc + 1
            s.tok = bonus
            n_total += len(emitted)
            bursts.append((s, emitted))

        self._record_step_stats(n_total, t1 - t0, t1, is_mtp=True)

        for s, emitted in bursts:
            for tok in emitted:
                if s not in self.active:
                    break
                self._emit(s, tok)

    # ---- Warmup & Calibration ----

    def warmup(
        self,
        *,
        batch_sizes: Sequence[int] | None = None,
        with_snapstore: bool = True,
        calibrate_mtp: bool = True,
        measure_steps: int = 2,
    ) -> None:
        """Pre-compile engine programs for `1..max_streams` and optionally calibrate `MtpPolicy`."""
        sizes = tuple(range(1, self.max_streams + 1)) if batch_sizes is None else tuple(int(b) for b in batch_sizes)
        self.eng.warmup(
            batch_sizes=sizes,
            prefill_buckets=self.prefill_buckets,
            with_mtp=self.spec is not None and self.eng.has_mtp,
            with_snapstore=with_snapstore,
        )
        if calibrate_mtp and self.spec is not None and self.eng.has_mtp and sizes:
            self.spec.calibrate(
                self.eng,
                sizes,
                warmup_discard=1,
                measure_steps=measure_steps,
                log=self.log,
            )


__all__ = [
    "DEFAULT_HBM_MARGIN_GB",
    "DEFAULT_PREFILL_BUCKETS",
    "MtpPolicy",
    "QueueFullError",
    "QueueTimeoutError",
    "Request",
    "STRIP_PATTERNS",
    "Scheduler",
    "SnapEntry",
    "SnapStore",
    "estimate_kv_set_gb",
    "find_system_end",
    "free_gb_chip0",
    "in_use_free_gb",
    "make_system_end_fn",
    "match_prefix",
    "strip_prompt_noise",
]
