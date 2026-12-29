# `gb10_paged_kv v0.7.0` Technical Report

## 1. Scope & Problem Statement

High-capacity unified-memory desktop supercomputers such as **NVIDIA GB10 (DGX Spark)** expose 128 GB unified LPDDR5X memory at ~`227.3 GB/s` measured sustained DRAM read bandwidth (`uint4` 620 MB stream) and 48 SMs (`sm_121`). Under long-context and multi-request decoding, standard BF16/FP8 KV caches simultaneously exhaust concurrency capacity and saturate memory bandwidth, while naive uncalibrated quantization collapses accuracy on outlier-heavy RoPE Key channels.

`gb10_paged_kv v0.6.0` provides:
1. A standalone **PyTorch + `nvcc` (zero `ninja`) CUDA/Triton KV-Cache library** implementing `DualUse-BBox` INT4/INT8 quantization with lossless BF16 Sink/Tail pages and dynamic zero-sync `OZAKI_Q` precision escalation.
2. A **version-pinned SGLang `0.5.19` reference integration** (`GB10ZeroDupFullKVPool` + `GB10DualUseAttnBackend(FlashInferAttnBackend)`) eliminating duplicate BF16/FP8 KV pools across both hybrid GDN models (`Qwen3.8-27B`) and pure full-attention models (`Qwen2.5-7B`, `Llama-3-8B`).

## 2. Key Technical Contributions (`v0.6.0`)

- **Generalized `dualuse_wpg.cu` (`D ∈ {128, 256}`, arbitrary `G ∈ [1..16]`)**:
  - `D=256`: 16 lanes/token (`uint2`, 4 `half2` `0x6400` unpack pairs, `acc[8]`) reaching **`205.1 GB/s` (90.2% DRAM ceiling)** at `B=16 L=32K` (`1.60×` vs `FlashInfer 0.6.18` FP8).
  - `D=128`: 16 lanes/token (`uint32_t`, 2 `half2` `0x6400` unpack pairs, `acc[4]`) reaching **`215.2 GB/s` (94.7% DRAM ceiling)** on `Llama-3-8B (G=4)` (`1.53×` vs FP8) and `1.08×–1.22×` on concurrent `Qwen2.5-7B (G=7)` shapes.
  - Runtime `G` chunked by 8 warps/CTA (`__launch_bounds__(256, 3)`) preserves register pressure and avoids spills across `G=4/5/6/7/8/16`.
- **Zero-Sync CUDA-Graph-Safe `OZAKI_Q` Auto-Switch**:
  - Both `conditional_quant_seal_page_wpg_kernel` and `quant_pack_extend_wpg_kernel` atomically execute `atomicOr(ozaki_flag, 1)` whenever `page_half > 32.0`.
  - When `ozaki_q == "auto"` (code `2`), stage-1 launches `fast_k4` (`ozaki_mode=1`, early exit if flag != 0) followed by `exact` (`ozaki_mode=2`, early exit if flag == 0) back-to-back on the same CUDA stream. Mid-graph injection of `±200.0` outliers verifies automatic transition to pure FP32 (`rel_err = 0.002702` on `D=256`, `0.002500` on `D=128`).
- **Event+3-Step Deferred Free (`event_loop_overlap` race fix)**:
  - SGLang's overlap scheduler executes forwards on `forward_stream`. Immediate `block_table[slot].fill_(-1)` inside `free_rows` caused cross-stream `cudaErrorIllegalAddress`. Deferring `free_request` behind both a `cuda.Event.query()` and a 3-step guard (synchronizing only on immediate `ridx` reuse or tight capacity) completely eliminates the race with zero decode-path stalls.
- **Universal Zero-Duplicate Pool Hooks**:
  - Hooks both `HybridLinearKVPool.__init__` (hybrid models) and `KVCacheConfigurator._build_mha_kv_pool` (pure full-attention models), plus `DefaultPoolConfigurator._compute_cell_size` (`gb10_bytes_per_token * 1.06`).
  - `Qwen3.8-27B`: `481,610` tok (`3.24×` BF16 / `1.58×` FP8).
  - `Qwen2.5-7B`: `950,630` tok (`2.95×` BF16 / `1.40×` FP8).

## 3. `v0.7.0` Multi-Draft Speculative Verification (`dualuse_spec_verify.cu` `v9.1`)

- **Evolution (`v0 → v9.1`, audited trace in `results/phase17_a3_trace.jsonl`)**:
  - Replaced scalar/dequant-in-SMEM inner loops with **direct `scale=1.0` `e4m3` FP8 `m16n8k32` Tensor-Core MMA** + `ldmatrix.x4` + register-resident `Q` (`16` regs/thread).
  - **`21,504 B` union SMEM double-buffered software pipeline** (1 barrier per page).
  - **Fused exact BF16→FP32 TC `sink/tail/causal-draft` inside `split_id == 0`**, eliminating the standalone Kernel 0 launch.
  - **48-SM wave-aligned Split-K** (`recommended_spec_num_splits`: `<8, 2>` 2-wave DRAM latency hiding, `B=16` `NS=3`).
  - Narrowed live ranges across the FP8 loop in `v9.1` to reach **`0 B` stack / `0 B` spill stores / `0 B` spill loads** on all 5 compiled kernels (`sm_121`).
- **Separate Zero-Sync Outlier Fallback (`spec_fp8_unsafe_flags_gpu`)**:
  - Direct `e4m3` FP8 triggers overflow/precision loss at lower magnitude (`|mid| + half > 32.0`) than `dualuse_wpg.cu`'s decode path (`half > 32.0`). Storing a dedicated per-layer GPU flag routes outlier layers zero-sync to the exact BF16 TC `v5` path without penalizing `dualuse_wpg.cu`.
  - Validated on real `Qwen2.5-1.5B-Instruct` weights (28 layers): automatically tripped exactly layers `[0, 1, 7, 15]` (`ozaki_layers_tripped = []`), achieving **`48/48` (100%)** exact acceptance-length and accepted-sequence match across `L ∈ {1024, 4096, 8192}`, zero drift, zero block leaks, and exact `8,045`-token needle retrieval (`739481`).

## 4. Experimental Evidence Archive

| Artifact | Scope | Key Outcome |
| :--- | :--- | :--- |
| `results/phase14_step1_d256_vs_flashinfer.json` | `D=256, G=6` P16/P32 full sweep | `22/22` vs FlashInfer FP8 (`1.11×–1.56×`) |
| `results/phase15_sglang_whole_system_bench.json` | `Qwen3.8-27B` SGLang `0.5.19` | `481K` tok (`3.24×`), `5/5` fastest wall/decode, sole survivor on `8×40K` |
| `results/phase15_step3_gb10_full_cot_blind.json` | `Qwen3.8-27B` `D_final` 16-item CoT | `16/16 (100.0%)` |
| `results/phase16_step1_d128_vs_flashinfer.json` | `D=256 G=6` & `D=128 G=7/4` vs FlashInfer | `D=256`: `1.60×` (`205.1 GB/s`); `D=128 G=4`: `6/6` up to `1.53×` (`215.2 GB/s`); `D=128 G=7`: `4/6` up to `1.22×` |
| `results/phase16_step2_qwen7b_whole_system_bench.json` | `Qwen2.5-7B` `28/28` full-attn SGLang | `950,630` tok (`2.95×`), `6/6` fastest `wall_s`, `B=8 L=16K` `99.36 tok/s` (`+22.8%` vs BF16) |
| `results/phase16_step3_qwen7b_ruler64_blind.json` | `Qwen2.5-7B` `N=64` RULER blind | `gb10_full` `64/64` vs `sgl_bf16` `63/64` (`p=1.0`) vs uncalibrated `sgl_fp8` `6/64` (`p<1e-16`) |
| `results/phase17_step3_v9_1_fused_nospill_vs_flashinfer.json` | `v9.1` spec-verify vs `FlashInfer 0.7.7` | `0.993×` all geomean vs FP8 (`5/13` wins, `1.68×` smaller VRAM), **`1.270×`** primary vs BF16, `1.031×` OOD `q`, `1.112×` OOD `G`, `259.8 us` CG (`max_abs=0.0`) |
| `results/phase17_a3_trace.jsonl` | Schema v2 `v0→v9.1` epistemic trace | 14 audited runs, `hypothesis_calibration_rate=0.9091`, 9 negative-knowledge entries |
| `results/phase18_qwen15b_e2e_spec_verify.json` | `Qwen2.5-1.5B-Instruct` 28-layer E2E | `48/48` exact accept/seq match, `KL≤0.00151`, `8,045`-tok needle PASS, `3.368×` KV compression, `spec_fp8_unsafe` auto-caught layers `[0,1,7,15]` |

## 5. Known Boundaries & Non-Claims

1. `sgl_fp8` in `N=64` RULER used default uncalibrated `scale=1.0`; offline-calibrated FP8 scales were not benchmarked.
2. `gb10_full` beats `sgl_fp8` on `Qwen2.5-7B` `wall_s` across `6/6` cases, though raw steady-state `clean_dec_agg` at `B=1` and `B=4` (`G=7`, 4 KV heads) is `0.7%–2.6%` behind FP8 due to multi-kernel launch overhead in the dual-dispatch auto path.
3. No claim is made for multi-GPU `TP>1`, `RadixCache` prefix reuse, MLA/SWA, or H100/B200 HBM3e performance.
4. `dualuse_spec_verify` `v9.1` is validated standalone + on `Qwen2.5-1.5B-Instruct` real weights; live serving integration into unpinned `SGLang dev-muse-glimmer-15` (`Muse-Glimmer-1.5-30B` `SWAKVPool` + `DFlashWorkerV2` CUDA graph) has not been executed yet.
5. `gb10_paged_kv` is a TRL 6–7 standalone research/engineering library with a version-pinned SGLang `0.5.19` reference integration, not a drop-in upstreamed multi-engine production plugin.
