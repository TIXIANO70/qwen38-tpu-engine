# qwen38-tpu-engine

> Pure-text **JAX + Pallas/Mosaic** inference engine for **`Qwen/Qwen3.8-27B`** (`Qwen3_5ForConditionalGeneration`) targeting free **Kaggle TPU VM `v5e-8`** (`8 chips × 16.90 GB HBM`), developed and verified 100% locally on CPU (`XLA_FLAGS=--xla_force_host_platform_device_count=8`).

---

## English

### Overview & Architecture
`qwen38-tpu-engine` replaces heavyweight PyTorch/vLLM serving on Kaggle TPU `v5e-8` with a purpose-built, pure-JAX engine tailored to `Qwen/Qwen3.8-27B`'s hybrid **Gated DeltaNet (`48` layers) + Full Gated Attention (`16` layers)** architecture and native **Multi-Token Prediction (`k = 3`)**:

```text
Client (Claude Code / Codex CLI / curl)
  └─ HTTPS + SSE (15s ping) ──► Cloudflare Tunnel
       └─ 127.0.0.1:8000 (HTTP/1.0 + chunked) ──► server/api.py + server/parsers.py
            └─ Request + Bounded Queue ──► engine/scheduler.py (Single JAX thread + SnapStore + MtpPolicy)
                 └─ AOT .jaxexp + XLA Cache ──► engine/aot.py
                      └─ 2D Mesh ("kv","rep") 4x2 ──► engine/engine.py (16x Super-Block, DeviceSampler)
                           ├─ 48x GDN: engine/model.py + engine/pallas_gdn.py (Mosaic TPU / interpret=True)
                           ├─ 16x Full Attn: chunked while_loop + dual bf16 / 32-bit int8 KV cache (262k)
                           └─ 3-Phase MTP (k=3): engine/mtp.py (verify -> accept + kin GDN replay -> propose)
```

### Completed Milestones (Phases 1–6)
- **Phase 1:** `pyproject.toml` (pure-JAX production deps, PEP 735 `dev`/`parity` with CPU-only PyTorch), `engine/config.py`, `engine/quant8.py` (per-channel `W8A16` with 1D scales `s_col`/`s_row`, local `linear()`), `engine/weights.py` (pure-Python thread-safe `SafeTensorsMmap`, `model.visual.*` omission, per-chip GDN permutations).
- **Phase 2:** `engine/pallas_gdn.py` (parametrized Mosaic TPU kernel + `interpret=True`), `engine/model.py` (`gdn_chunked`, `gdn_recurrent_xla`, `gdn_replay`, partial RoPE `fp32`, 32-bit `int8` KV cache, causal chunked `while_loop` Full Attention), offline numerical parity vs `transformers.Qwen3_5ForCausalLM`.
- **Phase 3:** `engine/engine.py` (`Mesh(4, 2)` 2D `("kv","rep")`, on-chip `DeviceSampler` with 32-bit `uint32` radix `top_k`/`top_p`, SnapStore chunk hooks) & `engine/mtp.py` (3-phase lossless MTP `k = 3` with exact `kin` replay and `decode_rows` KV synchronization).
- **Phase 4:** `engine/aot.py` (`.jaxexp` AOT disk cache with deterministic SHA-256 hashing) & `engine/scheduler.py` (`free_gb_chip0`, 4-unique-`"kv"`-shard host-RAM `SnapStore`, adaptive `MtpPolicy`, lock-free continuous-batching `Scheduler`).
- **Phase 5:** `server/parsers.py` (`ImmutableSandboxedEnvironment` Jinja2 with `transformers` parity, Turn-2 bit-exact prefix-cache `TokenStream`, O(N) `qwen3_coder` XML parser, `StopFilter`) & `server/api.py` (hardened stdlib HTTP/1.0 OpenAI `/v1` + Anthropic `/v1/messages` + `/v1/messages/count_tokens`, `_DeadlineReader` anti-Slowloris, RFC 9112 chunked transfer, CWE-444 guards, `hmac.compare_digest` auth).
- **Phase 6:** `kaggle/serve_kaggle.py` (stdlib bootstrap, ephemeral TPU pre-flight, pure-JAX `/tmp/venv`, `build-cache` & `serve` modes, `TunnelManager`), `kaggle/launch.py` (stdlib CLI, deterministic `< 500 KB` packaging, `0o600` local credentials), `tests/harness_serve.py` (`< 60 s` CPU `TP=8` E2E harness), `tests/test_kaggle_deploy.py`, and repo `AGENTS.md`.

### Local Development & Verification (`uv`)
```bash
# Install dev + parity groups (CPU-only PyTorch for offline parity tests)
uv sync

# Run full virtual 8-chip CPU test suite
XLA_FLAGS=--xla_force_host_platform_device_count=8 uv run pytest -v

# Run standalone E2E smoke harness (< 60 s on CPU TP=8)
XLA_FLAGS=--xla_force_host_platform_device_count=8 uv run python tests/harness_serve.py

# Verify pure-JAX production runtime (zero torch, zero transformers, JAX-free parsers)
uv run --isolated --no-default-groups python -c \
  "import sys, importlib.util, server.parsers; assert 'jax' not in sys.modules; import engine, server, server.api; assert importlib.util.find_spec('torch') is None and importlib.util.find_spec('transformers') is None; print('PROD PURE OK')"
```

### Kaggle TPU `v5e-8` Deployment
Requires an authenticated Kaggle CLI (`uv tool install --with six kaggle` for `kaggle==2.2.5`, using `~/.kaggle/access_token` or legacy `~/.kaggle/kaggle.json` with mode `0600`) and a phone-verified Kaggle account (Internet enabled). By default, weights mount from the SHA-256-verified Kaggle Model `ugvfpdcuwfnh/qwen3-8-27b/transformers/transformers-bf16/1` via `model_sources` (override with `--weights-model` or `--weights-dataset`).

```bash
# 1. Optional one-time build of reusable AOT (.jaxexp) + XLA cache_bundle dataset (< 20.5 GB)
python3 kaggle/launch.py build-cache --user <user> --precision w8a16 --kv-dtype bf16 --streams 3 --mtp 3
# Download kernel output and publish `out/cache_bundle` preserving nested `exported/` and `jax_cache/` dirs:
kaggle kernels output <user>/qwen38-cache-builder -p out
kaggle datasets init -p out/cache_bundle  # edit dataset-metadata.json (id: "<user>/qwen38-cache-bundle")
kaggle datasets create -p out/cache_bundle --dir-mode tar

# 2. Launch serving session on Kaggle TPU v5e-8 (with or without --cache-dataset)
python3 kaggle/launch.py serve --user <user> --precision w8a16 --kv-dtype bf16 --streams 3 --mtp 3 \
  --cache-dataset <user>/qwen38-cache-bundle

# 3. Inspect status / re-attach / stop session
python3 kaggle/launch.py status --follow
python3 kaggle/launch.py stop

# Offline dry-run (verifies < 500 KB bundle + syntax without touching Kaggle API)
python3 kaggle/launch.py serve --dry-run /tmp/qwen38_dry
```

### Connecting Coding Clients
Once `launch.py serve` prints the `READY` banner (reading the API key strictly from local `~/.qwen38-tpu-engine.json`):

```bash
# Claude Code (Anthropic Messages API + count_tokens + adaptive thinking)
ANTHROPIC_BASE_URL=https://<your-tunnel>.trycloudflare.com \
ANTHROPIC_AUTH_TOKEN=<your-local-api-key> \
ANTHROPIC_MODEL=qwen3.8-27b \
ANTHROPIC_SMALL_FAST_MODEL=qwen3.8-27b \
CLAUDE_CODE_MAX_CONTEXT_TOKENS=262144 \
claude

# OpenAI-compatible clients (Codex CLI / opencode / curl)
OPENAI_BASE_URL=https://<your-tunnel>.trycloudflare.com/v1 \
OPENAI_API_KEY=<your-local-api-key>
```

### Real TPU `v5e-8` Validation Checklist (Spec §6)
1. **Numerical parity (`bf16`):** `12/12` greedy prompts identical to `vllm-tpu` / HuggingFace PyTorch with both `--mtp 0` and `--mtp 3`.
2. **Long-context `W8A16` accuracy:** needle-in-a-haystack verified at `64k`, `131k`, and `262k` tokens (KV `bf16` and KV `int8`).
3. **Measured throughput & startup:** `W8A16` + MTP exceeds `vllm-tpu 0.28.0` (~130 tok/s single-stream), AOT cached startup `< 6 min`, `27k`-token multi-turn `SnapStore` restore in `~1 s`.
4. **Empirical Pallas gate:** enable `--gdn-backend pallas` by default only if microbenchmarks on `v5e-8` beat `gdn_recurrent_xla` end-to-end.

---

## Español

### Resumen y Arquitectura
`qwen38-tpu-engine` es un motor de inferencia **texto-puro en JAX + Pallas/Mosaic** escrito desde cero para servir **`Qwen/Qwen3.8-27B`** sobre la cuota gratuita de **Kaggle TPU VM `v5e-8`** (`8 chips × 16.90 GB HBM`), superando las limitaciones de `vllm-tpu 0.28.0` (ausencia de *prefix caching* híbrido, arranque lento con PyTorch y límite de memoria/velocidad en `bf16` fijo):

- **Interfaz Dual de Pesos (`bf16` / `W8A16` 1D):** oráculo `bf16` (`6.881 GB/chip`) y cuantización por canal `W8A16` (`3.815 GB/chip`) con escalas estrictamente 1D (`s_col`/`s_row`) y `linear()` local.
- **Malla 2D `("kv", "rep")` (`4 × 2`) + KV Cache Dual `bf16`/`int8` 32-bit:** maneja $H_{kv}=4 < \text{TP}=8$ sin padding desperdiciado hasta **262,144 tokens**.
- **MTP Nativo (`k = 3`) sin pérdida + `SnapStore`:** 3 fases AOT con rollback exacto `kin` en las 48 capas Gated DeltaNet, política adaptativa `MtpPolicy` y estacionamiento en RAM host con 4 shards `"kv"` únicos.
- **Servidor HTTP/1.0 + SSE stdlib endurecido:** compatible con **Claude Code** (`/v1/messages`, `/v1/messages/count_tokens`, `output_config.effort`, prefix cache Turno 2 bit-exacto) y clientes OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) detrás de Cloudflare Tunnel, con cero PyTorch ni `transformers` en producción.

### Desarrollo Local y Verificación (`uv`)
```bash
uv sync
XLA_FLAGS=--xla_force_host_platform_device_count=8 uv run pytest -v
XLA_FLAGS=--xla_force_host_platform_device_count=8 uv run python tests/harness_serve.py
```

### Despliegue en Kaggle TPU `v5e-8`
Requiere Kaggle CLI autenticado (`uv tool install --with six kaggle` en `kaggle==2.2.5`, con `~/.kaggle/access_token` o `~/.kaggle/kaggle.json` en `0600`) y cuenta verificada con Internet habilitado. Por defecto monta los pesos BF16 verificados desde Kaggle Models (`ugvfpdcuwfnh/qwen3-8-27b/transformers/transformers-bf16/1` vía `model_sources`; opcionalmente `--weights-model` o `--weights-dataset`):

```bash
# 1. (Opcional, una sola vez) Compilar dataset reutilizable de caché AOT + XLA (< 20.5 GB)
python3 kaggle/launch.py build-cache --user <usuario> --precision w8a16 --kv-dtype bf16 --streams 3 --mtp 3
# Descargar salida del kernel y subir `out/cache_bundle` preservando subdirectorios `exported/` y `jax_cache/`:
kaggle kernels output <usuario>/qwen38-cache-builder -p out
kaggle datasets init -p out/cache_bundle  # editar dataset-metadata.json (id: "<usuario>/qwen38-cache-bundle")
kaggle datasets create -p out/cache_bundle --dir-mode tar

# 2. Desplegar el servidor en Kaggle TPU v5e-8 (el api_key nunca viaja por ntfy.sh; vive en ~/.qwen38-tpu-engine.json 0600)
python3 kaggle/launch.py serve --user <usuario> --precision w8a16 --kv-dtype bf16 --streams 3 --mtp 3 \
  --cache-dataset <usuario>/qwen38-cache-bundle

# 3. Consultar estado / re-adjuntar logs / detener sesión
python3 kaggle/launch.py status --follow
python3 kaggle/launch.py stop

# Dry-run local (valida script < 500 KB y sintaxis sin llamar a la API de Kaggle)
python3 kaggle/launch.py serve --dry-run /tmp/qwen38_dry
```

### Criterios de Validación Real en TPU `v5e-8` (Spec §6)
1. **Paridad numérica `bf16`:** `12/12` prompts *greedy* idénticos a `vllm-tpu` y PyTorch HF tanto con `--mtp 0` como con `--mtp 3`.
2. **Contexto largo `W8A16`:** recuperación *needle-in-a-haystack* a `64k`, `131k` y `262k` tokens (KV `bf16` e `int8`).
3. **Rendimiento y arranque:** superar `vllm-tpu 0.28.0` (~130 tok/s en 1 stream), arranque con caché AOT `< 6 min` y restauración `SnapStore` de `27k` tokens en `~1 s`.
4. **Decisión empírica `pallas_gdn`:** activar `--gdn-backend pallas` por defecto solo si el microbenchmark real en `v5e-8` vence a `gdn_recurrent_xla`.
