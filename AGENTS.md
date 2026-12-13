# AGENTS.md — `qwen38-tpu-engine`

Local engineering constitution for `/home/tixiano/Projects/agy-projects/qwen38-tpu-engine/`.
These rules take precedence over workspace defaults when working inside this repository.

## 1. Closed Module Architecture (Spec §2)
Do **not** create additional runtime `.py` files inside `engine/`, `server/`, or `kaggle/` outside this map (keeps deterministic AOT source hashing in `engine/aot.py` and Kaggle `< 500 KB` script packaging clean):
- `engine/`: `__init__.py` (lazy), `config.py`, `quant8.py`, `weights.py`, `model.py`, `pallas_gdn.py`, `mtp.py`, `engine.py`, `aot.py`, `scheduler.py`
- `server/`: `__init__.py` (lazy), `parsers.py`, `api.py`
- `kaggle/`: `serve_kaggle.py`, `launch.py` (**NEVER** add `kaggle/__init__.py` — it shadows `python -m kaggle`!)

## 2. Hard Production & TPU `v5e-8` Invariants
- **Pure-JAX Production Runtime:** `[project].dependencies` and `/tmp/venv` on Kaggle MUST contain **zero** `torch` and **zero** `transformers`. Keep parity tools isolated in `[dependency-groups] parity` (CPU-only PyTorch wheels via explicit `pytorch-cpu` index). Preserve `libtpu==0.0.42.*` (`explicit = true`), `flatbuffers`, `tokenizers`, and `jinja2>=3.1.6,<4`.
- **JAX-Free Parsers:** `server/parsers.py` must remain importable without `jax` (shared pure-stdlib helpers like `strip_prompt_noise` live in `engine/config.py`, with lazy `__getattr__` in `engine/__init__.py` and `server/__init__.py`).
- **AOT Single-Signature & `donate_argnums`:**
  - Never replace the 16× Python super-block loop with `lax.scan` stacking 3D weights.
  - Never wrap `dynamic_update_slice` in `jnp.where` over an entire cache or `jnp.stack` over `B` in `spec_accept_and_replay_local` (breaks HBM buffer donation).
  - Always wire `aot.configure(..., context=lambda: aot.engine_context(eng_holder["eng"]))` + `Qwen38Engine(..., jit_wrapper=aot.jit)` before `warmup()`.
  - Keep `stop_ids` runtime (`int32[16]` padded with `-1`), unique bucket names `prefill_*_t{T}`, and `warmup(pos=[1]*B)`.
- **Security & Kaggle Runtime Hygiene:**
  - Keep lexical path confinement (`os.path.abspath` + `commonpath`, NOT `Path.resolve()` / `O_NOFOLLOW`) on read-only Kaggle / HF Hub mount paths so symlinks keep working.
  - Never send `api_key` over `ntfy.sh`, never write `api_key` into `manifest.json` or `/kaggle/working/*`, and always store `~/.qwen38-tpu-engine.json` and `runtime_cfg.json` atomically with mode `0o600`.
  - Keep `kaggle/serve_kaggle.py` and `kaggle/launch.py` strictly stdlib-only at top level (never import `jax` before spawning `/tmp/venv/bin/python`).

## 3. Verification Commands
```bash
# Full virtual 8-chip CPU test suite (Fases 1-6)
XLA_FLAGS=--xla_force_host_platform_device_count=8 uv run pytest -v

# Standalone E2E smoke harness (< 60 s on CPU TP=8)
XLA_FLAGS=--xla_force_host_platform_device_count=8 uv run python tests/harness_serve.py

# Pure-JAX isolated test pass (zero PyTorch / transformers)
uv run --isolated --no-group parity pytest -v tests/test_parsers.py tests/test_kaggle_deploy.py -m "not parity"

# Production runtime purity check
uv run --isolated --no-default-groups python -c "import sys, importlib.util, server.parsers; assert 'jax' not in sys.modules; import engine, server, server.api; assert importlib.util.find_spec('torch') is None and importlib.util.find_spec('transformers') is None; print('PROD PURE OK')"

# Dry-run Kaggle launcher packaging (< 500 KB + ast.parse)
python3 kaggle/launch.py serve --dry-run /tmp/qwen38_dry_serve
python3 kaggle/launch.py build-cache --dry-run /tmp/qwen38_dry_cache
```

## 4. Style & Git Conventions
- Code, docstrings, tests, and git commits strictly in **English** (concise commits, **no emojis**).
- `README.md` maintained bilingual (**English / Español**).
- Python PEP 8 (`snake_case` functions/vars, `PascalCase` classes, `UPPER_SNAKE_CASE` constants); keep function cyclomatic complexity low via cohesive internal helpers/collaborators within existing modules.
