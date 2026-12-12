# qwen38-tpu-engine

> Pure-text **JAX + Pallas/Mosaic** inference engine for **`Qwen/Qwen3.8-27B`** (`Qwen3_5ForConditionalGeneration`) targeting free **Kaggle TPU VM `v5e-8`** (8 chips x 16.90 GB HBM), with 100% local CPU development and verification.

---

## English

### Status
Currently completing **Phase 1** (scaffolding, immutable `Cfg`, `bf16`/`W8A16` 1D-scaled quantization, and streaming `mmap` SafeTensors weight loader).

### Architecture Highlights
- **Dual Weight Interface:** Exact `bf16` oracle (`6.881 GB/chip`) and per-channel `W8A16` (`3.815 GB/chip`) with 1D scales (`s_col`/`s_row`) and local `linear()` (no global `dequant_tree()`).
- **2D Mesh Sharding (`4x2` `("kv", "rep")`):** Handles `H_kv = 4 < TP = 8` without wasted KV padding, plus per-chip GDN `in_proj_qkv` / `conv1d` / `in_proj_ba` permutations.
- **Production Purity:** Zero PyTorch or `transformers` in `[project].dependencies`; parity oracles live isolated in PEP 735 `[dependency-groups] parity` using CPU-only PyTorch wheels.

### Local Setup (`uv`)
```bash
uv sync
uv run pytest tests/test_weights_loader.py -v
```

---

## Español

### Estado
Completando la **Fase 1** (estructura del paquete, configuración inmutable `Cfg`, cuantización `bf16`/`W8A16` con escalas 1D y cargador streaming `mmap` de SafeTensors).

### Características Clave
- **Interfaz Dual de Pesos:** Oráculo exacto `bf16` (`6.881 GB/chip`) y `W8A16` por canal (`3.815 GB/chip`) con escalas 1D (`s_col`/`s_row`) y `linear()` local sin `dequant_tree()` global.
- **Sharding en Malla 2D (`4x2` `("kv", "rep")`):** Maneja `H_kv = 4 < TP = 8` sin desperdicio de padding en KV, más permutaciones por chip de `in_proj_qkv`, `conv1d` e `in_proj_ba` para Gated DeltaNet.
- **Pureza de Producción:** Cero PyTorch ni `transformers` en `[project].dependencies`; las herramientas de paridad viven aisladas en `[dependency-groups] parity` con wheels CPU-only.

### Instalación Local (`uv`)
```bash
uv sync
uv run pytest tests/test_weights_loader.py -v
```
