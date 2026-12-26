"""Phase 16 Step 1: Cold-L2 Single-Kernel Microbenchmark vs FlashInfer 0.6.18 FP8.

Tests:
  - D=256, G=6 (`Qwen3.8-27B` 24Q:4KV) — regression check vs Phase 14 (`3,072 us` @ B=16 L=32K)
  - D=128, G=7 (`Qwen2.5-7B`  28Q:4KV)
  - D=128, G=4 (`Llama-3-8B`  32Q:8KV)

Runs inside an isolated SGLang container (or host env with FlashInfer 0.6.18) with 64 MB L2 flush between reps.
Saves: `results/phase16_step1_d128_vs_flashinfer.json`
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List

import torch
import flashinfer

from gb10_paged_kv.block_table_cache import PagedBlockTableQuantKVCache

OUT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results",
    "phase16_step1_d128_vs_flashinfer.json",
)


def _flush_l2(buf: torch.Tensor) -> None:
    buf.zero_()


def _bench_cuda(fn, flush_buf: torch.Tensor, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: List[float] = []
    for _ in range(iters):
        _flush_l2(flush_buf)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)  # us
    times.sort()
    return round(times[len(times) // 2], 1)


def _bench_arch(name: str, h_q: int, h_kv: int, d: int, shapes: List[tuple], flush_buf: torch.Tensor) -> Dict[str, Any]:
    print(f"\n=== {name}: h_q={h_q}, h_kv={h_kv}, G={h_q // h_kv}, D={d} ===", flush=True)
    rows = []
    for bsz, L in shapes:
        ps = 32
        n_pages = (L + ps - 1) // ps
        nb = bsz * n_pages + 16
        # GB10 P32 K4V4 (zero-sync auto ozaki_q='auto' + forced fast ozaki_q=False)
        bt = PagedBlockTableQuantKVCache(
            1, h_q, h_kv, d, num_blocks=nb, max_num_seqs=max(16, bsz),
            max_blocks_per_seq=n_pages + 8, page_size=ps, k_bits=4,
            sink_bf16=True, v_group64=True, ozaki_q="auto", device="cuda",
        )
        q = torch.randn((bsz, h_q, 1, d), device="cuda", dtype=torch.bfloat16)
        rids = []
        for b in range(bsz):
            rid = f"r{b}"
            rids.append(rid)
            k = torch.randn((1, h_kv, L, d), device="cuda", dtype=torch.bfloat16)
            v = torch.randn((1, h_kv, L, d), device="cuda", dtype=torch.bfloat16)
            bt.prefill_request(rid, 0, k, v)
        bt.prepare_decode_step(rids, use_quest=False)
        # Re-point seq_lens to exact L (prepare_decode_step sets slens_post = L + 1)
        for li in range(1):
            bt._step_meta_gpu[2, :bsz].fill_(L)
            bt._prepared["slens_post"] = tuple([L] * bsz)
            bt._prepared["slens_pre"] = tuple([L - 1] * bsz)
            bt._prepared["max_ap"] = n_pages
            bt._prepared["req_ids"] = tuple(rids)
        bt.ozaki_flags_gpu.zero_()

        us_gb10_auto = _bench_cuda(lambda: bt.decode_batch(rids, 0, q, use_quest=False), flush_buf)
        bt.ozaki_q = False
        us_gb10_fast = _bench_cuda(lambda: bt.decode_batch(rids, 0, q, use_quest=False), flush_buf)
        gb10_bytes = bsz * n_pages * bt.bytes_per_physical_block()
        gb10_bw = round((gb10_bytes / (us_gb10_fast * 1e-6)) / 1e9, 1)

        # FlashInfer 0.6.18 FP8 (page_size=16, standard NHD)
        fi_ps = 16
        fi_pages = (L + fi_ps - 1) // fi_ps
        total_fi_pages = bsz * fi_pages
        k_fp8 = torch.randn((total_fi_pages, fi_ps, h_kv, d), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        v_fp8 = torch.randn((total_fi_pages, fi_ps, h_kv, d), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        kv_indptr = torch.arange(0, bsz + 1, dtype=torch.int32, device="cuda") * fi_pages
        kv_indices = torch.arange(0, total_fi_pages, dtype=torch.int32, device="cuda")
        kv_last_page_len = torch.full((bsz,), fi_ps, dtype=torch.int32, device="cuda")
        ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        dec_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD", use_tensor_cores=True)
        dec_wrapper.plan(
            kv_indptr, kv_indices, kv_last_page_len, h_q, h_kv, d, fi_ps,
            q_data_type=torch.bfloat16, kv_data_type=torch.float8_e4m3fn,
        )
        q_fi = q.squeeze(2).contiguous()
        us_fi_fp8 = _bench_cuda(lambda: dec_wrapper.run(q_fi, (k_fp8, v_fp8), k_scale=1.0, v_scale=1.0), flush_buf)
        fi_bytes = total_fi_pages * fi_ps * 2 * h_kv * d * 1
        speedup_vs_fi = round(us_fi_fp8 / us_gb10_auto, 2)
        vram_ratio = round(fi_bytes / gb10_bytes, 2)

        row = {
            "B": bsz,
            "L": L,
            "gb10_auto_us": us_gb10_auto,
            "gb10_fast_us": us_gb10_fast,
            "fi_fp8_us": us_fi_fp8,
            "speedup_auto_vs_fi": speedup_vs_fi,
            "gb10_eff_gbs": gb10_bw,
            "vram_x_smaller_than_fp8": vram_ratio,
        }
        rows.append(row)
        print(
            f"  B={bsz:2d} L={L:5d} | GB10_auto={us_gb10_auto:7.1f} us | GB10_fast={us_gb10_fast:7.1f} us "
            f"| FI_FP8={us_fi_fp8:7.1f} us | {speedup_vs_fi:.2f}x vs FI | {gb10_bw:5.1f} GB/s | VRAM {vram_ratio:.2f}x",
            flush=True,
        )
        del bt, k_fp8, v_fp8, ws, dec_wrapper
        torch.cuda.empty_cache()

    return {"name": name, "h_q": h_q, "h_kv": h_kv, "G": h_q // h_kv, "head_dim": d, "rows": rows}


def main() -> None:
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    flush_buf = torch.zeros(16 * 1024 * 1024, dtype=torch.int32, device="cuda")  # 64 MB L2 flush
    shapes = [(1, 8192), (1, 32768), (4, 16384), (8, 16384), (16, 16384), (16, 32768)]
    arches = [
        _bench_arch("Qwen3.8-27B", 24, 4, 256, [(1, 32768), (4, 16384), (16, 32768)], flush_buf),
        _bench_arch("Qwen2.5-7B", 28, 4, 128, shapes, flush_buf),
        _bench_arch("Llama-3-8B", 32, 8, 128, shapes, flush_buf),
    ]
    out = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "arches": arches}
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
