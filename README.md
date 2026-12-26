# `dualuse-paged-kv`

**Zero-calibration INT4/INT8 Paged KV-Cache CUDA/Triton library** (Python package: `gb10_paged_kv` **v0.6.0**) with a reference integration pinned to **SGLang v0.5.19**.

Engineered for high-capacity, bandwidth-constrained unified-memory GPUs (**NVIDIA GB10 / DGX Spark**, 128 GB LPDDR5X unified memory, 48 SMs, `sm_121`, measured `227.3 GB/s` DRAM read ceiling).

> **Maintenance Model (Form 3)**: The core `gb10_paged_kv` library (`csrc/dualuse_wpg.cu`, `cuda_wpg_backend.py`, `block_table_cache.py`, `triton_kernels.py`) depends only on PyTorch + `nvcc` (zero `ninja` dependency, SHA-256-cached `.so` auto-built per SM arch). The SGLang adapter (`sglang_backend.py` + `sglang_integration/sglang_hook/sitecustomize.py`) is intentionally **pinned** to SGLang `0.5.19` (`lmsysorg/sglang@sha256:d6e7288627be8b02be88e4bba38e73f6d50e2826869f753c13a4c4385ab3eda9`) as a reproducible reference integration.

---

## Core Architecture

1. **DualUse-BBox INT4/INT8 Single-Copy Layout** (`page_size ∈ {16, 32}`, `k_bits ∈ {4, 8}`, `v_bits=4`): Reuses per-page, per-channel Key bounding boxes `(page_mid, page_half)` for both asymmetric Key quantization and Quest page routing. Splits Value quantization into two halves (`v_group64`) matching packed nibble lanes, and retains Sink Page 0 + active Hot Tail page in lossless BF16 with explicit NaN-tail zeroing.
2. **Generalized CUDA `warp-per-g` Kernels (`head_dim ∈ {128, 256}`, arbitrary `G ∈ [1..16]`)**:
   - Fast path (`K4V4`): 16 lanes/token, FP16 `half2` zero-I2FP `0x6400` (`1024.0h`) unpack for QK, pure FP32 V accumulation, separate `sink_tail` kernel to eliminate I-cache bloat.
   - Exact path (`K8V4` or `OZAKI_Q=true`): 32 lanes/token pure FP32 FMA.
   - **Zero-Sync CUDA-Graph-Safe `OZAKI_Q` Auto-Switch**: `seal` and `quant_pack_extend` atomically `atomicOr` a per-layer GPU flag when `page_half > 32.0`; decode launches `fast_k4` (early-exit if flag set) + `exact` (early-exit if flag clear) back-to-back inside the same captured CUDA Graph with zero host sync.
3. **Zero-Duplicate SGLang `0.5.19` Pool (`GB10ZeroDupFullKVPool`)**: Replaces both `HybridLinearKVPool`'s full-attention sub-pool (`Qwen3.8-27B`) and `MHATokenToKVPool` (`Qwen2.5-7B`, `Llama-3-8B`), reporting exact bytes/token (`+6%` rounding margin) directly to `DefaultPoolConfigurator`. Uses a 1-layer shared BF16 prefix workspace + fused CUDA `quant_pack_extend` / `dequant_prefix` kernels and event+3-step-guarded deferred `free_rows` (race-free under `event_loop_overlap`).

---

## Verified Results on NVIDIA GB10 (`sm_121`)

### 1. Cold-L2 Single-Kernel Microbenchmark vs `FlashInfer 0.6.18` FP8 (64 MB L2 flush, `P32 K4V4`)

| Architecture | Shape (`B × L`) | `GB10_auto` (us) | `GB10_fast` (us) | `FI_FP8` (us) | Speedup vs FI | Eff. BW | VRAM vs FP8 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.8-27B` (`D=256, G=6`) | `1 × 32K` | **296.7** | 328.4 | 368.4 | **1.24×** | 118.1 GB/s | **1.73×** |
| `Qwen3.8-27B` (`D=256, G=6`) | `4 × 16K` | **483.0** | 476.9 | 661.2 | **1.37×** | 162.7 GB/s | **1.73×** |
| `Qwen3.8-27B` (`D=256, G=6`) | `16 × 32K` | **3,045.2** | 3,026.7 | 4,880.1 | **1.60×** | **205.1 GB/s (90.2%)** | **1.73×** |
| `Llama-3-8B` (`D=128, G=4`) | `1 × 8K` | **133.0** | 130.0 | 143.1 | **1.08×** | 76.6 GB/s | **1.68×** |
| `Llama-3-8B` (`D=128, G=4`) | `1 × 32K` | **312.0** | 313.3 | 365.3 | **1.17×** | 127.2 GB/s | **1.68×** |
| `Llama-3-8B` (`D=128, G=4`) | `4 × 16K` | **463.6** | 466.7 | 650.0 | **1.40×** | 170.8 GB/s | **1.68×** |
| `Llama-3-8B` (`D=128, G=4`) | `8 × 16K` | **841.4** | 839.4 | 1,169.1 | **1.39×** | 189.9 GB/s | **1.68×** |
| `Llama-3-8B` (`D=128, G=4`) | `16 × 16K` | **1,583.8** | 1,565.4 | 2,346.7 | **1.48×** | 203.6 GB/s | **1.68×** |
| `Llama-3-8B` (`D=128, G=4`) | `16 × 32K` | **3,068.6** | 2,963.2 | 4,684.4 | **1.53×** | **215.2 GB/s (94.7%)** | **1.68×** |
| `Qwen2.5-7B` (`D=128, G=7`) | `1 × 8K` | 94.0 | 92.0 | **88.9** | 0.95× | 54.1 GB/s | **1.68×** |
| `Qwen2.5-7B` (`D=128, G=7`) | `1 × 32K` | 227.2 | 225.1 | **221.9** | 0.98× | 88.5 GB/s | **1.68×** |
| `Qwen2.5-7B` (`D=128, G=7`) | `4 × 16K` | **319.2** | 315.1 | 370.5 | **1.16×** | 126.5 GB/s | **1.68×** |
| `Qwen2.5-7B` (`D=128, G=7`) | `8 × 16K` | **549.6** | 548.6 | 593.1 | **1.08×** | 145.3 GB/s | **1.68×** |
| `Qwen2.5-7B` (`D=128, G=7`) | `16 × 16K` | **1,027.8** | 1,027.8 | 1,120.0 | **1.09×** | 155.1 GB/s | **1.68×** |
| `Qwen2.5-7B` (`D=128, G=7`) | `16 × 32K` | **1,919.6** | 1,912.5 | 2,345.7 | **1.22×** | 166.7 GB/s | **1.68×** |

### 2. Whole-System SGLang `0.5.19` — Hybrid `RadixArk/Qwen3.8-27B-NVFP4` (`16/64` Full Layers, `--mem-fraction-static 0.65`, 2-req warmup)

| Metric | `sgl_bf16` | `sgl_fp8` | **`gb10_full`** |
| :--- | :---: | :---: | :---: |
| **`max_total_num_tokens`** | 148,873 | 305,075 | **481,610** (**3.24×** vs BF16 / **1.58×** vs FP8) |
| `B=1 L=32K` TTFT / Dec / Wall | 16.69s / 11.14 / 28.10s | 17.69s / 11.49 / 28.75s | 16.93s / **11.90** / **27.60s** |
| `B=1 L=64K` TTFT / Dec / Wall | 39.94s / 9.86 / 52.82s | 45.20s / 11.08 / 56.67s | 40.10s / **11.40** / **51.25s** |
| `B=1 L=128K` TTFT / Dec / Wall | 107.17s / 8.28 / 122.51s | 129.80s / 10.05 / 142.43s | 109.86s / **10.55** / **121.90s** |
| `B=4 L=32K` TTFT / Wall | 65.82s / 81.64s | 70.97s / 84.40s | 67.35s / **80.33s** |
| `B=8 L=16K` TTFT / Wall | 74.83s / 85.77s | 75.04s / 85.82s | **73.39s / 84.01s** |
| `B=8 L=40K` (327,680 tok) | SKIP | SKIP | **8/8 OK, TTFT=189.65s, Wall=200.51s** |
| `D_final` 16-item CoT blind | 16/16 (P14) | 16/16 (P14) | **16/16 (100.0%)** |

### 3. Whole-System SGLang `0.5.19` — Pure Full-Attention `Qwen2.5-7B-Instruct` (`28/28` Full Layers, `D=128, G=7`, `--mem-fraction-static 0.65`)

| Metric | `sgl_bf16` | `sgl_fp8` (uncalibrated*) | **`gb10_full`** |
| :--- | :---: | :---: | :---: |
| **`max_total_num_tokens`** | 322,198 | 678,709 | **950,630** (**2.95×** vs BF16 / **1.40×** vs FP8) |
| `B=1 L=16K` TTFT / CleanDec / Wall | 3.59s / 11.83 / 19.41s | 3.98s / **12.57** / 19.18s | 3.66s / 12.48 / **18.98s** |
| `B=1 L=28K` TTFT / CleanDec / Wall | 6.99s / 11.62 / 23.43s | 7.43s / **12.21** / 23.08s | 7.09s / 12.07 / **22.92s** |
| `B=4 L=16K` TTFT / CleanDec / Wall | 14.20s / 48.52 / 29.60s | 14.84s / **55.47** / 28.53s | 14.37s / 54.04 / **28.17s** |
| `B=8 L=16K` TTFT / CleanDec / Wall | 28.48s / 80.92 / 46.82s | 29.06s / 97.59 / 44.58s | 28.88s / **99.36 (+22.8% vs BF16)** / **43.87s** |
| `B=16 L=16K` TTFT / Wall | 83.02s / 98.80s | 79.54s / 95.19s | **77.45s / 93.03s** |
| `B=16 L=28K` (458K tok) TTFT / Wall | SKIP | 143.62s / 159.58s | **140.16s / 156.24s** |

### 4. Statistical Long-Context Blind Accuracy (`N=64` RULER-Style, `Qwen2.5-7B-Instruct`, `4K/10K/18K/26K` × 4 Types, `temp=0.0`)

| Mode | Passed | Accuracy (95% Wilson CI) | By Tier (`4K/10K/18K/26K`) | By Type (`SN/MN/MH/DK`) | McNemar vs `gb10_full` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `sgl_bf16` | 63 / 64 | 98.4% `[0.9167, 0.9972]` | `16/16, 16/16, 15/16, 16/16` | `16/16, 15/16, 16/16, 16/16` | `a_only=1, b_only=0, p=1.0` |
| `sgl_fp8` (uncalibrated `scale=1.0`*) | 6 / 64 | 9.4% `[0.0437, 0.1898]` | `4/16, 2/16, 0/16, 0/16` | `3/16, 0/16, 0/16, 3/16` | `a_only=58, b_only=0, p<1e-16` |
| **`gb10_full` (`K4V4`, zero-calib)** | **64 / 64** | **100.0% `[0.9434, 1.0000]`** | **`16/16, 16/16, 16/16, 16/16`** | **`16/16, 16/16, 16/16, 16/16`** | — |

*\*`sgl_fp8` used SGLang's default uncalibrated `fp8_e4m3` (`scale=1.0`). Offline-calibrated FP8 scaling factors are expected to recover much higher accuracy; the table specifically demonstrates that `gb10_full` achieves lossless accuracy **without offline calibration**.*

---

## Installation

```bash
git clone https://github.com/Geek-Governor/dualuse-paged-kv.git
cd dualuse-paged-kv
pip install --no-build-isolation -e .
```

Requirements: Linux, Python >= 3.10, PyTorch >= 2.4 with CUDA, Triton >= 3.0, and `nvcc` (auto-compiles `gb10_paged_kv/csrc/dualuse_wpg.cu` on first use into a SHA-256-cached `.so`).

---

## Reproducible Verification Commands

```bash
# Standalone CUDA-Graph, ExtendPack, DequantPrefix & Mid-Graph OZAKI_Q Auto-Switch tests
python3 -m gb10_paged_kv.test_cuda_graph
# Cold-L2 single-kernel benchmark vs FlashInfer 0.6.18 FP8
PYTHONPATH=. python3 benchmarks/phase16_step1_d128_vs_flashinfer.py
# Pinned SGLang 0.5.19 whole-system benchmarks (isolated port 30099; set QWEN7B_MODEL_DIR if local)
python3 benchmarks/phase15_sglang_whole_system_bench.py --modes gb10_full sgl_bf16 sgl_fp8
python3 benchmarks/phase16_step2_qwen7b_whole_system_bench.py --modes gb10_full sgl_bf16 sgl_fp8
# N=64 RULER-style blind evaluation
python3 benchmarks/phase16_step3_qwen7b_ruler64_blind.py --modes sgl_bf16 sgl_fp8 gb10_full
```

---

## Honest Limitations

- **Version-pinned SGLang hooks**: `sitecustomize.py` patches internal SGLang `0.5.19` interfaces (`HybridLinearKVPool`, `KVCacheConfigurator._build_mha_kv_pool`, `DefaultPoolConfigurator._compute_cell_size`). Use the pinned container image SHA-256 above rather than unpinned upgrades.
- **GB10-tuned**: Micro-architecture tuning targets `sm_121` (227 GB/s LPDDR5X); H100/B200 HBM3e Tensor-Core FP8/FP4 speedups require separate evaluation.
- **Feature scope**: Single-GPU (`TP=1`), `--disable-radix-cache`, full-attention models only (no MLA, SWA, speculative `target_verify`, or multimodal vision KV paths yet).
- **Short single-user chat**: At `B=1, L<8K`, decoding is dominated by model weight bandwidth, not KV-Cache bandwidth.
- **Soak & calibration scope**: Tested on fixed benchmark shapes + `N=64` RULER + `N=16` CoT blind suites; 24–72h random-arrival soak tests and offline-calibrated FP8 head-to-head baselines remain future work.

---

## License

Licensed under the [Apache License 2.0](LICENSE).
