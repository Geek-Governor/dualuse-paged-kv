#!/usr/bin/env python3
"""Reproducible GB10 (SM121) benchmark for O(1) chunked FP8->BF16 gather-widen prefill (v0.9.0).

Targets FlashInfer #7544 shape (24Q/4KV, head_dim=256, page_size=16, HND, q_len=8192) plus
NHD 131K, Gemma-3 16Q/2KV 131K, and Batch=4 x 65K = 262K total KV using non-contiguous pages
and a clean read-only 64 MiB L2 flush (`buf.sum()`, never `zero_()`).
"""
from __future__ import annotations

import gc
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import flashinfer
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gb10_paged_kv.fp8_prefill import (
    O1ChunkedFP8PagedPrefill,
    gather_widen_fp8_to_bf16,
    load_fp8_prefill_lib,
    merge_state_fp32_log2,
)

PAGE_SIZE = 16
HEAD_DIM = 256
SM_SCALE = 1.0 / 16.0
K_SCALE = 1.125
V_SCALE = 0.875


def _flush_l2_readonly(buf: torch.Tensor) -> float:
    return float(buf.sum().item())


def _timed_median_ms(fn, l2_buf: torch.Tensor, warmup: int = 2, iters: int = 7) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples: List[float] = []
    sink = 0.0
    for _ in range(iters):
        sink += _flush_l2_readonly(l2_buf)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1000.0)
    if sink == -987654321.0:
        print(sink)
    return round(statistics.median(samples), 3)


def _errors(ref: torch.Tensor, out: torch.Tensor) -> Dict[str, Any]:
    r, o = ref.float(), out.float()
    max_abs = float((o - r).abs().max().item())
    rel_l2 = float(torch.linalg.norm((o - r).reshape(-1)) / torch.linalg.norm(r.reshape(-1)).clamp_min(1e-12))
    cos = float(torch.nn.functional.cosine_similarity(o.reshape(1, -1), r.reshape(1, -1)).item())
    return {"max_abs": max_abs, "rel_l2": rel_l2, "cosine": cos, "bitwise_eq": bool(torch.equal(ref, out))}


def _rand_perm_indices(pool_pages: int, n_needed: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randperm(pool_pages, generator=g, device="cuda", dtype=torch.int32)[:n_needed].contiguous()


def _kv_shape(n_pages: int, num_kv: int, layout: str):
    return (n_pages, num_kv, PAGE_SIZE, HEAD_DIM) if layout == "HND" else (n_pages, PAGE_SIZE, num_kv, HEAD_DIM)


def _bench_case(label: str, *, num_qo: int, num_kv: int, layout: str, req_specs: List[tuple], l2_buf: torch.Tensor, chunk_kvs: List[int]) -> Dict[str, Any]:
    total_pages = sum((kv + PAGE_SIZE - 1) // PAGE_SIZE for kv, _ in req_specs)
    total_kv_sum = sum(kv for kv, _ in req_specs)
    q_total = sum(ql for _, ql in req_specs)
    full_shadow_mib = round(2 * total_kv_sum * num_kv * HEAD_DIM * 2 / (1024 ** 2), 1)

    torch.manual_seed(7544 + total_kv_sum + num_qo + len(label))
    q = torch.randn((q_total, num_qo, HEAD_DIM), dtype=torch.bfloat16, device="cuda") * 0.5
    kp = (torch.randn(_kv_shape(total_pages, num_kv, layout), dtype=torch.bfloat16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    vp = (torch.randn(_kv_shape(total_pages, num_kv, layout), dtype=torch.bfloat16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    kv_indices = _rand_perm_indices(total_pages, total_pages, seed=900 + total_pages)

    qo_list, kv_list, last_list = [0], [0], []
    for kv, ql in req_specs:
        npr = (kv + PAGE_SIZE - 1) // PAGE_SIZE
        qo_list.append(qo_list[-1] + ql)
        kv_list.append(kv_list[-1] + npr)
        last_list.append(kv - (npr - 1) * PAGE_SIZE)
    qo_indptr = torch.tensor(qo_list, dtype=torch.int32, device="cuda")
    kv_indptr = torch.tensor(kv_list, dtype=torch.int32, device="cuda")
    kv_last = torch.tensor(last_list, dtype=torch.int32, device="cuda")
    out_tmp = torch.empty_like(q)

    ws = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    w_fp8 = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, layout, backend="fa2")
    w_fp8.plan(
        qo_indptr, kv_indptr, kv_indices, kv_last,
        num_qo, num_kv, HEAD_DIM, PAGE_SIZE,
        causal=True, sm_scale=SM_SCALE,
        q_data_type=torch.bfloat16, kv_data_type=torch.float8_e4m3fn, o_data_type=torch.bfloat16,
    )
    ms_fp8 = _timed_median_ms(lambda: w_fp8.run(q, (kp, vp), k_scale=K_SCALE, v_scale=V_SCALE, out=out_tmp), l2_buf)

    kb = torch.empty(_kv_shape(total_pages, num_kv, layout), dtype=torch.bfloat16, device="cuda")
    vb = torch.empty_like(kb)
    gather_widen_fp8_to_bf16(kp, vp, kv_indices, kb, vb, K_SCALE, V_SCALE)
    id_idx = torch.arange(0, total_pages, dtype=torch.int32, device="cuda")
    w_bf16 = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, layout, backend="fa2")
    w_bf16.plan(
        qo_indptr, kv_indptr, id_idx, kv_last,
        num_qo, num_kv, HEAD_DIM, PAGE_SIZE,
        causal=True, sm_scale=SM_SCALE,
        q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16, o_data_type=torch.bfloat16,
    )
    ref_bf16 = torch.empty_like(q)
    ms_bf16 = _timed_median_ms(lambda: w_bf16.run(q, (kb, vb), out=ref_bf16), l2_buf)
    del kb, vb, id_idx
    torch.cuda.empty_cache()

    row: Dict[str, Any] = {
        "label": label, "num_qo": num_qo, "num_kv": num_kv, "layout": layout,
        "full_shadow_mib": full_shadow_mib,
        "arms": {"main_fp8": {"ms": ms_fp8}, "main_bf16": {"ms": ms_bf16}},
    }
    print(f"\n--- {label} ({num_qo}Q/{num_kv}KV, {layout}, full_shadow={full_shadow_mib:.1f} MiB) ---", flush=True)
    print(f"  main_fp8={ms_fp8:.3f} ms | main_bf16={ms_bf16:.3f} ms (fp8/bf16={ms_fp8/ms_bf16:.3f}x)", flush=True)
    for ckv in chunk_kvs:
        for f32 in (False, True):
            runner = O1ChunkedFP8PagedPrefill(
                num_qo_heads=num_qo, num_kv_heads=num_kv, head_dim=HEAD_DIM,
                page_size=PAGE_SIZE, chunk_kv=ckv, kv_layout=layout, fp32_accum=f32,
            )
            smib = round(runner.shadow_bytes / (1024 ** 2), 1)
            tag = f"o1_{ckv//1024}k_{'fp32_cuda' if f32 else 'bf16'}"
            ms = _timed_median_ms(
                lambda: runner.run_batch(q, kp, vp, qo_indptr, kv_indptr, kv_indices, kv_last,
                                         k_scale=K_SCALE, v_scale=V_SCALE, sm_scale=SM_SCALE, out=out_tmp),
                l2_buf,
            )
            err = _errors(ref_bf16, out_tmp)
            row["arms"][tag] = {"ms": ms, "extra_shadow_mib": smib, "speedup_vs_fp8": round(ms_fp8 / ms, 3), "err_vs_bf16": err}
            print(f"  {tag:18s}: {ms:8.3f} ms | shadow={smib:5.1f} MiB ({full_shadow_mib/smib:4.1f}x) | vs_fp8={ms_fp8/ms:.3f}x | max={err['max_abs']:.2e} rel_l2={err['rel_l2']:.2e}", flush=True)
            del runner
            torch.cuda.empty_cache()

    del q, kp, vp, out_tmp, ws, ref_bf16
    gc.collect()
    torch.cuda.empty_cache()
    return row


def main() -> int:
    _, spill = load_fp8_prefill_lib(force_rebuild=True)
    print(f"FlashInfer {flashinfer.__version__} | torch {torch.__version__} | ptxas_spill={spill}", flush=True)
    l2_buf = torch.randn((16 * 1024 * 1024,), dtype=torch.float32, device="cuda")
    cases = [
        _bench_case("7544_HND_262K", num_qo=24, num_kv=4, layout="HND", req_specs=[(262144, 8192)], l2_buf=l2_buf, chunk_kvs=[16384, 32768]),
        _bench_case("NHD_131K", num_qo=24, num_kv=4, layout="NHD", req_specs=[(131072, 8192)], l2_buf=l2_buf, chunk_kvs=[16384]),
        _bench_case("Gemma3_16Q2KV_131K", num_qo=16, num_kv=2, layout="HND", req_specs=[(131072, 8192)], l2_buf=l2_buf, chunk_kvs=[16384]),
        _bench_case("Batch4_65Kx4_262Ktot", num_qo=24, num_kv=4, layout="HND", req_specs=[(65536, 2048)] * 4, l2_buf=l2_buf, chunk_kvs=[16384]),
    ]
    out_path = ROOT / "results" / "v090_fp8_chunked_prefill_gb10.json"
    out_path.write_text(json.dumps({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cases": cases}, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
