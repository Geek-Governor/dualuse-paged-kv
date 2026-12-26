"""Reproducible multi-architecture GB10 cold-L2 benchmark (Qwen2.5 1.5B/7B/14B & Llama-3.1 8B/70B)."""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from typing import Any, Dict

import torch
import torch.nn.functional as F
from transformers.models.qwen2.modeling_qwen2 import repeat_kv

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from gb10_paged_kv import DualUseQuantPagedKVCache, StaticPagedKVCache

OUT_PATH = os.path.join(
    PROJECT_ROOT, "experiments", "kv_cot_gb10", "results", "phase4_multiarch_report.json"
)
GB10_PEAK_BW_GBS = 273.0


@torch.no_grad()
def main() -> None:
    arch_list = [
        ("Qwen2.5-1.5B", 28, 12, 2),
        ("Qwen2.5-7B", 28, 28, 4),
        ("Llama3.1-8B", 32, 32, 8),
        ("Qwen2.5-14B", 48, 40, 8),
        ("Llama3.1-70B", 80, 64, 8),
    ]
    seq_lens = [8192, 32768, 65536]
    budget = 512
    l2_flush = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device="cuda")

    def bench_cold(fn, warmup=4, iters=20) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        tot = 0.0
        es, ee = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(iters):
            l2_flush.zero_()
            torch.cuda.synchronize()
            es.record()
            fn()
            ee.record()
            torch.cuda.synchronize()
            tot += es.elapsed_time(ee)
        return tot / iters

    report: Dict[str, Any] = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "gb10_peak_bw_gbs": GB10_PEAK_BW_GBS,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "architectures": {},
    }

    print("=== GB10 Multi-Architecture Cold-L2 Single-Layer Benchmark ===")
    for name, n_layers, h_q, h_kv in arch_list:
        g = h_q // h_kv
        report["architectures"][name] = {"layers": n_layers, "h_q": h_q, "h_kv": h_kv, "G": g, "seq_lens": {}}
        # Pick split count to saturate 48 GB10 SMs without over-splitting tiny KV
        ns_full = max(6, min(64, 64 // max(1, h_kv // 2)))
        for L in seq_lens:
            q = torch.randn((1, h_q, 1, 128), device="cuda", dtype=torch.bfloat16)
            k = torch.randn((1, h_kv, L, 128), device="cuda", dtype=torch.bfloat16)
            v = torch.randn((1, h_kv, L, 128), device="cuda", dtype=torch.bfloat16)

            cb = StaticPagedKVCache(1, h_q, h_kv, 128, max_seq_len=L + 64, full_num_splits=ns_full, topk_num_splits=8)
            c8 = DualUseQuantPagedKVCache(1, h_q, h_kv, 128, max_seq_len=L + 64, k_bits=8, v_bits=8, sink_bf16=True, v_group64=False, full_num_splits=ns_full)
            c4 = DualUseQuantPagedKVCache(1, h_q, h_kv, 128, max_seq_len=L + 64, k_bits=4, v_bits=4, sink_bf16=True, v_group64=True, full_num_splits=ns_full)
            cb.append_prefill(0, k, v)
            c8.append_prefill(0, k, v)
            c4.append_prefill(0, k, v)

            ms_pt = bench_cold(lambda: F.scaled_dot_product_attention(q, repeat_kv(k, g), repeat_kv(v, g)), warmup=4, iters=16)
            ms_bf = bench_cold(lambda: cb.decode_full(0, q))
            ms_i8 = bench_cold(lambda: c8.decode_full(0, q))
            ms_i4 = bench_cold(lambda: c4.decode_full(0, q))
            ms_i4_q = bench_cold(lambda: c4.decode_minimal_pin_quest(0, q, budget_tokens=budget))

            bf_bytes_1l = 2 * h_kv * L * 128 * 2
            proj_bf_gb = (bf_bytes_1l * n_layers) / (1024 ** 3)
            proj_i8_gb = (c8.total_kv_and_meta_bytes(L) * n_layers) / (1024 ** 3)
            proj_i4_gb = (c4.total_kv_and_meta_bytes(L) * n_layers) / (1024 ** 3)

            row = {
                "splits": ns_full,
                "PT_Full_ms": round(ms_pt, 4),
                "BF16_Triton_ms": round(ms_bf, 4),
                "BF16_Triton_bw_gbs": round((bf_bytes_1l / 1e9) / (ms_bf / 1e3), 2),
                "BF16_Triton_vs_PT_x": round(ms_pt / ms_bf, 2),
                "INT8_Full_ms": round(ms_i8, 4),
                "INT8_Full_vs_PT_x": round(ms_pt / ms_i8, 2),
                "INT4_G64_Full_ms": round(ms_i4, 4),
                "INT4_G64_Full_vs_PT_x": round(ms_pt / ms_i4, 2),
                "INT4_G64_Quest_ms": round(ms_i4_q, 4),
                "INT4_G64_Quest_vs_PT_x": round(ms_pt / ms_i4_q, 2),
                "proj_full_model_bf16_gb": round(proj_bf_gb, 3),
                "proj_full_model_int8_gb": round(proj_i8_gb, 3),
                "proj_full_model_int4_g64_gb": round(proj_i4_gb, 3),
                "int4_vram_ratio": round(proj_bf_gb / proj_i4_gb, 2),
            }
            report["architectures"][name]["seq_lens"][str(L)] = row
            print(
                f"  {name:13s} L={L:5d} | PT={ms_pt:.3f}ms | BF16={ms_bf:.3f}ms ({ms_pt/ms_bf:.1f}x, {row['BF16_Triton_bw_gbs']:.0f}GB/s) | "
                f"INT4={ms_i4:.3f}ms ({ms_pt/ms_i4:.1f}x) | INT4_Q={ms_i4_q:.3f}ms ({ms_pt/ms_i4_q:.1f}x) | "
                f"VRAM {proj_bf_gb:.2f}→{proj_i4_gb:.2f}GB ({row['int4_vram_ratio']:.2f}x)"
            )
            del cb, c8, c4, q, k, v
            gc.collect()
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n=== Saved multi-arch report to {OUT_PATH} ===")


if __name__ == "__main__":
    main()
