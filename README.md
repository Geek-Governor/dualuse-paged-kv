# `dualuse-paged-kv`

**Zero-calibration INT4/INT8 Paged KV-Cache, Multi-Draft Speculative Verification, Adaptive N-gram Speculative Decoding & O(1) Chunked FP8→BF16 Paged Prefill CUDA/Triton library** (Python package: `gb10_paged_kv` **v0.9.1**) with a reference integration pinned to **SGLang v0.5.19**.

Engineered for high-capacity, bandwidth-constrained unified-memory GPUs (**NVIDIA GB10 / DGX Spark**, 128 GB LPDDR5X unified memory, 48 SMs, `sm_121`, measured `227.3 GB/s` DRAM read ceiling).

> **Maintenance Model (Form 3)**: The core `gb10_paged_kv` library (`csrc/dualuse_wpg.cu`, `csrc/dualuse_spec_verify.cu`, `cuda_wpg_backend.py`, `cuda_spec_verify_backend.py`, `block_table_cache.py`, `triton_kernels.py`) depends only on PyTorch + `nvcc` (zero `ninja` dependency, SHA-256-cached `.so` auto-built per SM arch). The SGLang adapter (`sglang_backend.py` + `sglang_integration/sglang_hook/sitecustomize.py`) is intentionally **pinned** to SGLang `0.5.19` (`lmsysorg/sglang@sha256:d6e7288627be8b02be88e4bba38e73f6d50e2826869f753c13a4c4385ab3eda9`) as a reproducible reference integration.

---

## Core Architecture

1. **DualUse-BBox INT4/INT8 Single-Copy Layout** (`page_size ∈ {16, 32}`, `k_bits ∈ {4, 8}`, `v_bits=4`): Reuses per-page, per-channel Key bounding boxes `(page_mid, page_half)` for both asymmetric Key quantization and Quest page routing. Splits Value quantization into two halves (`v_group64`) matching packed nibble lanes, and retains Sink Page 0 + active Hot Tail page in lossless BF16 with explicit NaN-tail zeroing.
2. **Generalized CUDA `warp-per-g` Kernels (`head_dim ∈ {128, 256}`, arbitrary `G ∈ [1..16]`)**:
   - Fast path (`K4V4`): 16 lanes/token, FP16 `half2` zero-I2FP `0x6400` (`1024.0h`) unpack for QK, pure FP32 V accumulation, separate `sink_tail` kernel to eliminate I-cache bloat.
   - Exact path (`K8V4` or `OZAKI_Q=true`): 32 lanes/token pure FP32 FMA.
   - **Zero-Sync CUDA-Graph-Safe `OZAKI_Q` Auto-Switch**: `seal` and `quant_pack_extend` atomically `atomicOr` a per-layer GPU flag when `page_half > 32.0`; decode launches `fast_k4` (early-exit if flag set) + `exact` (early-exit if flag clear) back-to-back inside the same captured CUDA Graph with zero host sync.
3. **Multi-Draft Speculative Verification Kernel (`v0.7.0`, `csrc/dualuse_spec_verify.cu` `v9.1`)**: Non-mutating causal verification over sealed `P32 K4V4 D=128` pages (`q_len ∈ {1..32}`, arbitrary `G ∈ {4, 7, 16}`), direct `scale=1.0` `e4m3` FP8 `m16n8k32` Tensor-Core MMA with `ldmatrix.x4` and `21.5 KB` union SMEM double-buffered software pipeline, fused exact BF16→FP32 TC `sink/tail/causal-draft` in `split_id == 0`, 48-SM wave-aligned Split-K, **0 B register spills** across all 5 kernels, and separate zero-sync `spec_fp8_unsafe_flags_gpu` (`|mid| + half > 32.0`) fallback to BF16 TC.
4. **Adaptive N-gram Drafter & `sm_121` `Q4_G32` Shortlist LM-Head (`v0.8.0`, `spec_drafters.py`, `csrc/q4g32_lm_head.cu`)**: O(1) incremental `AdaptiveNgramDrafter` + symmetric group-32 INT4 packed GEMV/thin-GEMM LM-head (`M>=1`, `max_abs_err=1.907e-6` vs FP32 dequant) integrated into `ContinuousBatchSession.generate_ngram_spec(...)` for zero-external-draft speculative decoding.
5. **O(1)-Memory Chunked FP8→BF16 Gather-Widen Paged Prefill (`v0.9.1`, `fp8_prefill.py`, `csrc/fp8_chunked_prefill.cu`)**: Addresses `FlashInfer #7544` at `262K+` where full `O(L)` shadow pre-widening consumes `1,024 MiB`. Single fused `sm_121` CUDA kernel (`0B` spill, `236.9–246.7 GB/s`, bitwise exact, supports explicit physical page strides for interleaved `[P, 2, H, N, D]` caches) gathers non-contiguous FP8 E4M3 K/V pages into **one fixed `64 MiB` / `32 MiB` BF16 scratch chunk**, paired with FlashInfer FA2 and either `merge_state_in_place` (BF16) or our fused CUDA `merge_state_fp32_log2` kernel (`0B` spill, `1 __syncthreads()` WAR-race safe, contiguous-validated, `240.5 GB/s`, `o_max_abs=1.19e-7`).
6. **Zero-Duplicate SGLang `0.5.19` Pool (`GB10ZeroDupFullKVPool`)**: Replaces both `HybridLinearKVPool`'s full-attention sub-pool (`Qwen3.8-27B`) and `MHATokenToKVPool` (`Qwen2.5-7B`, `Llama-3-8B`), reporting exact bytes/token (`+6%` rounding margin) directly to `DefaultPoolConfigurator`. Uses a 1-layer shared BF16 prefix workspace + fused CUDA `quant_pack_extend` / `dequant_prefix` kernels and event+3-step-guarded deferred `free_rows` (race-free under `event_loop_overlap`).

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

### 5. `v0.7.0` Multi-Draft Speculative Verification (`v9.1`) vs Frozen `FlashInfer 0.7.7` (Cold L2, `P32 K4V4 D=128`)

| Suite / Summary | Metric | Result | Notes |
| :--- | :---: | :---: | :--- |
| **All 13 shapes** | Geomean vs `FI_FP8` | **0.993×** (`5/13` wins) | **1.68×** smaller KV VRAM than FP8 |
| **Primary (`G=16, q=16`, 8 shapes)** | Geomean vs `FI_FP8` / **`FI_BF16`** | 0.951× / **1.270×** | Beats BF16 on **`8/8` primary** (`12/13` total) |
| **OOD `q_len` (`q=4, 8, 32`)** | Geomean vs `FI_FP8` | **1.031×** | `q=4`: **1.173×** FP8 / **1.995×** BF16; `q=8`: **1.001×** FP8 / **1.692×** BF16 |
| **OOD `G` (`G=4, 7`, `q=16`)** | Geomean vs `FI_FP8` | **1.112×** | `Llama-3-8B G=4`: **1.175×** FP8 / **2.161×** BF16; `Qwen2.5-7B G=7`: **1.052×** FP8 / **1.920×** BF16 |
| **High-batch (`B=16, L=16K, q=16`)** | Latency vs `FI_FP8` / `FI_BF16` | **1.221×** / **1.273×** | `935.6 us` vs `1142.5 us` FP8 / `1190.7 us` BF16 |
| **CUDA-Graph replay (`B=4, L=16K, q=16`)** | Cold-L2 replay | **259.8 us** | `max_abs_vs_eager = 0.0` (bit-exact) |

### 6. `v0.7.0` Real-Weights E2E Speculative Verification (`Qwen2.5-1.5B-Instruct`, 28/28 Full-Attn Layers, `q=15`)

| Check | `L=1024` | `L=4096` | `L=8192` |
| :--- | :---: | :---: | :---: |
| Top-1 token match vs BF16 Ref | 238/240 (`99.17%`) | 239/240 (`99.58%`) | 236/240 (`98.33%`) |
| Exact `accepted_len` match (16 rounds) | **16/16 (`100%`)** | **16/16 (`100%`)** | **16/16 (`100%`)** |
| Exact accepted token sequence match | **16/16 (`100%`)** | **16/16 (`100%`)** | **16/16 (`100%`)** |
| Mean KL(`p_ref` \|\| `p_du`) / `seq_len` drift / leaks | `0.00089` / `0` / none | `0.00093` / `0` / none | `0.00151` / `0` / none |
| Zero-sync `spec_fp8_unsafe_flags_gpu` tripped | `[0, 1, 7, 15]` (4/28) | `[0, 1, 7, 15]` (4/28) | `[0, 1, 7, 15]` (4/28) |

- **Needle-in-a-Haystack (`8,045` tok, passkey `739481`)**: Both BF16 Ref and closed-loop `DualUse-BBox v9.1` recovered `739481` identically (`du_spec15_accepted_len = 13`, `exact_match_ref = True`).
- **28-layer KV footprint (`L=8192`)**: `66.5 MB` (`B=1`) / `266.0 MB` (`B=4`) vs BF16 `224.0 MB` / `896.0 MB` (**`3.368×` compression**). Cold-L2 28-layer latency vs PyTorch masked BF16 SDPA: `1.363 ms` vs `13.309 ms` (`B=1`) and `3.311 ms` vs `13.285 ms` (`B=4`). *(Note: PyTorch SDPA with an explicit boolean mask falls back to its slower masked kernel path; compare against `FlashInfer 0.7.7` in Table 5 for a tuned baseline.)*

```python
from gb10_paged_kv import (
    PagedBlockTableQuantKVCache,
    commit_spec_accepted,
    dualuse_spec_verify_forward,
)

# Non-mutating multi-draft causal verification (sealed pages stay untouched)
out = dualuse_spec_verify_forward(cache, req_ids, layer_idx, q_spec, k_spec, v_spec, ozaki_q="auto")
# Commit only accepted prefixes [0..accepted_len); rejected tails are discarded in O(1)
commit_spec_accepted(cache, req_ids, layer_idx, k_spec, v_spec, accepted_lens)
```

### 7. `v0.8.0` Adaptive N-gram Speculative Decoding & `Q4_G32` Shortlist LM-Head (`Qwen2.5-1.5B-Instruct`, `L=4096`)

| Workload / Check | AR Baseline | `K=16` N-gram Spec | Speedup / Metric | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`code_edit`** (128 tok) | `51.06 tok/s` | **`336.60 tok/s`** | **`6.59×`** | `α = 7.471`, **`100%` greedy agreement** |
| **`prose_creative`** (128 tok) | — | — | **`1.08×`** | Zero drag; BF16 `q_len>1` GEMM vs `q_len=1` GEMV near-tie flip at token `49` |
| **`Q4ShortlistLMHead`** (`sm_121`) | — | — | `max_abs_err = 1.907e-6` | Symmetric group-32 INT4 packed GEMV/thin-GEMM (`M>=1`) vs FP32 dequant |
| **Memory & stability** | — | Peak **`4.35 GiB`** | **`0` block leaks** | Full warmup + `code_edit` + `prose_creative` cycle |

```python
from gb10_paged_kv import ContinuousBatchSession, Q4ShortlistLMHead

with ContinuousBatchSession(model, bt_cache) as sess:
    out = sess.generate_ngram_spec(
        req_id="req-0",
        prompt_ids=prompt_ids,  # shape [1, L]
        max_new_tokens=128,
        n_gram=3,
        max_draft_tokens=16,
    )
# Optional: shortlist LM-head using symmetric group-32 INT4 weights on sm_121
short_head = Q4ShortlistLMHead.from_lm_head(model.lm_head, vocab_shortlist=65536)
```

### 8. `v0.9.0` O(1)-Memory Chunked FP8→BF16 Gather-Widen Paged Prefill (`FlashInfer #7544` `262K` Gap, `SM121`)

Measured on NVIDIA GB10 (`sm_121`, `FlashInfer 0.7.7`, `PyTorch 2.15.0+cu134`, random non-contiguous paged KV indices, read-only 64 MiB L2 flush, `0B` spill across all kernels):

| Case (`D=256, page=16`) | `main` FP8 | `main` BF16 | `O(1)` 16K + BF16 merge | `O(1)` 16K / 32K + FP32 CUDA merge | Shadow Memory vs Full `O(L)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`#7544` `HND` `262K`** (`24Q/4KV, q=8192`) | `899.3 ms` | `654.2 ms` (`1.375×`) | **`675.7 ms`** (**`1.331×`**, `max=6.10e-5`) | **`685.2 ms`** (`32K`, **`1.313×`**, **`max=1.53e-5`**, `cos=0.999994`) | **`64 MiB`** / `128 MiB` vs `1,024 MiB` (**`16×` / `8×`**) |
| **`NHD` `131K`** (`24Q/4KV, q=8192`) | `435.4 ms` | `326.6 ms` | **`339.8 ms`** (`1.281×`) | `346.0 ms` (`1.258×`, `max=3.05e-5`) | **`64 MiB`** vs `512 MiB` (**`8×`**) |
| **Gemma-3 `HND` `131K`** (`16Q/2KV, q=8192`) | `293.0 ms` | `221.0 ms` | **`227.2 ms`** (`1.290×`) | `232.0 ms` (`1.263×`, `max=3.05e-5`) | **`32 MiB`** vs `256 MiB` (**`8×`**) |
| **`Batch=4 × 65K = 262K`** (`24Q/4KV, q=2048` ea.) | `222.6 ms` | `167.2 ms` | **`176.6 ms`** (`1.261×`) | `181.8 ms` (`1.225×`, `cos=0.999995`) | **`64 MiB`** vs `1,024 MiB` (**`16×`**) |

```python
from gb10_paged_kv import O1ChunkedFP8PagedPrefill

# flashinfer>=0.7.2 is imported lazily (core gb10_paged_kv stays flashinfer-free)
prefill = O1ChunkedFP8PagedPrefill(
    num_qo_heads=24, num_kv_heads=4, head_dim=256, page_size=16,
    chunk_kv=16384, kv_layout="HND", fp32_accum=False,  # True -> fused CUDA FP32 LSE merge
)
out = prefill.run_batch(q, k_fp8, v_fp8, qo_indptr, kv_indptr, kv_indices, kv_last_page_len, k_scale=1.125, v_scale=0.875)
```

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
# v0.7.0 Multi-draft speculative verification: 42 shapes + +/-200 outliers + 5,000-step rollback fuzzer
PYTHONPATH=. python3 gb10_paged_kv/test_spec_verify.py
# v0.8.0 AdaptiveNgramDrafter parity, Q4_G32 LM-head parity & Qwen2.5-1.5B E2E (set QWEN15B_MODEL_DIR if local)
PYTHONPATH=. QWEN15B_MODEL_DIR=/path/to/Qwen2.5-1.5B-Instruct python3 gb10_paged_kv/test_spec_drafters.py
# v0.9.0 O(1) chunked FP8->BF16 prefill parity & 262K benchmark (requires flashinfer>=0.7.2)
PYTHONPATH=. python3 gb10_paged_kv/test_fp8_prefill.py
PYTHONPATH=. python3 benchmarks/bench_fp8_chunked_prefill_262k.py
# Cold-L2 single-kernel benchmarks vs FlashInfer
PYTHONPATH=. python3 benchmarks/phase16_step1_d128_vs_flashinfer.py
PYTHONPATH=. python3 gb10_paged_kv/bench_spec_verify_vs_flashinfer.py --tag check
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
- **Feature scope**: Single-GPU (`TP=1`), `--disable-radix-cache`, full-attention models only. The SGLang `0.5.19` reference integration currently wires up decode only (`dualuse_wpg.cu`); `v0.7.0`'s speculative verification kernel (`dualuse_spec_verify.cu`) and `v0.8.0`'s `AdaptiveNgramDrafter` + `Q4ShortlistLMHead` (`hf_patch.py`, `spec_drafters.py`, `q4g32_lm_head.cu`) are validated standalone (not yet upstreamed into SGLang/vLLM; live SGLang `DFlashWorkerV2` / `SWAKVPool` integration on `Muse-Glimmer-1.5-30B` has **not** yet been run).
- **Short single-user chat**: At `B=1, L<8K`, decoding is dominated by model weight bandwidth, not KV-Cache bandwidth.
- **Soak & calibration scope**: Tested on fixed benchmark shapes + `N=64` RULER + `N=16` CoT blind suites; 24–72h random-arrival soak tests and offline-calibrated FP8 head-to-head baselines remain future work.
- **`v0.9.0` FP8 chunked prefill scope**: Because each chunked FA2 call returns BF16 before merging, `O1ChunkedFP8PagedPrefill` is **not bitwise-equal** to full-context BF16 (`max_abs=1.53e-5` with fused FP32 merge vs `6.10e-5` with BF16 merge); **SM120** (RTX 5090 / PRO 6000) and end-to-end CUDA-Graph capture remain unbenchmarked.

---

## License

Licensed under the [Apache License 2.0](LICENSE).
