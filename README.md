# qwen38-tpu-engine

> Pure-text **JAX + Pallas/Mosaic** inference engine for **`Qwen/Qwen3.8-27B`** (`Qwen3_5ForConditionalGeneration`) targeting free **Kaggle TPU VM `v5e-8`** (8 chips x 16.90 GB HBM), with 100% local CPU development and verification.

---

## English

### Status
Completed **Phase 1** (config, `W8A16` 1D quantization, streaming `mmap` SafeTensors loader), **Phase 2** (functional JAX model, parametrized Pallas GDN kernel with `interpret=True`, chunked `while_loop` Full Attention + 32-bit `int8` KV cache, offline HuggingFace `Qwen3_5ForCausalLM` numerical parity, and TPU `v5e-8` hardening), **Phase 3** (2D `("kv", "rep")` `Qwen38Engine`, on-chip `DeviceSampler` with radix `uint32` top-k/top-p, 3-phase speculative MTP `k=3` with exact `kin` rollback and mode-switch synchronization, and non-donating/donating SnapStore chunk hooks), **Phase 4** (`.jaxexp` AOT disk cache, per-shard chip-0 HBM accounting, 4-unique-`"kv"`-shard host-RAM `SnapStore`, adaptive `MtpPolicy`, continuous-batching `Scheduler`, and post-audit concurrency/TPU hardening), and **Phase 5** (sandboxed Jinja2 Qwen3.8 renderer with `transformers` parity, Turn-2 prefix-cache-safe CJK `TokenStream`, `StopFilter`, O(N) `qwen3_coder` XML parser, hardened stdlib HTTP/1.0 OpenAI & Anthropic SSE server, and post-audit protocol/security hardening).

### Architecture Highlights
- **Dual Weight Interface:** Exact `bf16` oracle (`6.881 GB/chip`) and per-channel `W8A16` (`3.815 GB/chip`) with 1D scales (`s_col`/`s_row`) and local `linear()` (no global `dequant_tree()`).
- **2D Mesh Sharding (`4x2` `("kv", "rep")`):** Handles `H_kv = 4 < TP = 8` without wasted KV padding, plus per-chip GDN `in_proj_qkv` / `conv1d` / `in_proj_ba` permutations.
- **Production Purity:** Zero PyTorch or `transformers` in `[project].dependencies`; parity oracles live isolated in PEP 735 `[dependency-groups] parity` using CPU-only PyTorch wheels.

### Local Setup (`uv`)
```bash
uv sync
XLA_FLAGS=--xla_force_host_platform_device_count=8 uv run pytest tests/ -v
```

---

## Español

### Estado
Completadas la **Fase 1** (configuración, cuantización `W8A16` 1D, cargador streaming `mmap` de SafeTensors), la **Fase 2** (modelo funcional JAX, kernel Pallas GDN parametrizado con `interpret=True`, Full Attention con `while_loop` + KV `int8` 32-bit, paridad numérica offline contra `Qwen3_5ForCausalLM` y hardening TPU `v5e-8`), la **Fase 3** (`Qwen38Engine` en malla 2D `("kv", "rep")`, `DeviceSampler` on-chip con top-k radix `uint32`/top-p, MTP especulativo `k=3` en 3 fases con rollback exacto vía `kin` y sincronización en `decode_rows`, y hooks `snapshot_chunk`/`restore_chunk` para SnapStore), la **Fase 4** (caché AOT `.jaxexp` en disco, contabilidad HBM por shard en chip 0, `SnapStore` en RAM host con 4 shards `"kv"` únicos, `MtpPolicy` adaptativa, `Scheduler` de batching continuo y hardening concurrente/TPU) y la **Fase 5** (renderizador Jinja2 sandboxed de Qwen3.8 con paridad contra `transformers`, `TokenStream` CJK compatible con prefix cache Turno 2, `StopFilter`, parser XML `qwen3_coder` $O(N)$, servidor HTTP/1.0 + SSE stdlib endurecido para OpenAI/Anthropic y hardening de protocolo/seguridad).

### Características Clave
- **Interfaz Dual de Pesos:** Oráculo exacto `bf16` (`6.881 GB/chip`) y `W8A16` por canal (`3.815 GB/chip`) con escalas 1D (`s_col`/`s_row`) y `linear()` local sin `dequant_tree()` global.
- **Sharding en Malla 2D (`4x2` `("kv", "rep")`):** Maneja `H_kv = 4 < TP = 8` sin desperdicio de padding en KV, más permutaciones por chip de `in_proj_qkv`, `conv1d` e `in_proj_ba` para Gated DeltaNet.
- **Pureza de Producción:** Cero PyTorch ni `transformers` en `[project].dependencies`; las herramientas de paridad viven aisladas en `[dependency-groups] parity` con wheels CPU-only.

### Instalación Local (`uv`)
```bash
uv sync
XLA_FLAGS=--xla_force_host_platform_device_count=8 uv run pytest tests/ -v
```
