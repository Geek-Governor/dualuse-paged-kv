"""Real batched 28-layer Qwen2.5-1.5B-Instruct throughput & VRAM benchmark on NVIDIA GB10."""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from typing import Any, Dict

import torch
from transformers import AutoModelForCausalLM, DynamicCache

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from gb10_paged_kv import DualUseQuantPagedKVCache, StaticPagedKVCache, patch_hf_attention

MODEL_DIR = os.environ.get("GB10_MODEL_DIR", "Qwen/Qwen2.5-1.5B-Instruct")
OUT_PATH = os.path.join(PROJECT_ROOT, "results", "phase5_batched_report.json")


@torch.no_grad()
def main() -> None:
    print("=== GB10 Batched 28-Layer Throughput & Concurrency Benchmark ===")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda",
        use_kernels=False, local_files_only=True,
    )
    model.eval()
    nl = model.config.num_hidden_layers
    hq, hkv = model.config.num_attention_heads, model.config.num_key_value_heads
    dim = model.config.hidden_size // hq
    budget = 512

    def bench_ms(fn, warmup=4, iters=12) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        es, ee = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        es.record()
        for _ in range(iters):
            fn()
        ee.record()
        torch.cuda.synchronize()
        return es.elapsed_time(ee) / iters

    report: Dict[str, Any] = {
        "meta": {"gpu": torch.cuda.get_device_name(0), "model": MODEL_DIR, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")},
        "configs": {},
    }

    combos = [
        (1, 8192),
        (1, 16384),
        (4, 4096),
        (4, 8192),
        (4, 16384),
        (8, 4096),
        (8, 8192),
        (8, 16384),
    ]

    for B, L in combos:
        key = f"B{B}_L{L}"
        report["configs"][key] = {"B": B, "L": L, "methods": {}}
        dummy_tok = torch.full((B, 1), 100, device="cuda", dtype=torch.long)
        pos_t = torch.full((B, 1), L, device="cuda", dtype=torch.long)
        ns_full = max(4, min(64, 64 // B))
        print(f"\n  -- Batch B={B}, SeqLen L={L} (total tokens in KV = {B*L:,}) --")

        # 1. PyTorch DynamicCache + SDPA
        free_b, _ = torch.cuda.mem_get_info()
        est_bf = nl * 2 * B * hkv * L * dim * 2
        if est_bf + 800 * 1024 * 1024 > free_b:
            print(f"    FullCache_PyTorch          | SKIPPED_OOM_RISK (need {est_bf/1e9:.2f}GB, free {free_b/1e9:.2f}GB)")
            report["configs"][key]["methods"]["FullCache_PyTorch"] = {"status": "SKIPPED_OOM_RISK"}
        else:
            cache_pt = DynamicCache()
            for li in range(nl):
                cache_pt.update(
                    torch.randn((B, hkv, L, dim), device="cuda", dtype=torch.bfloat16),
                    torch.randn((B, hkv, L, dim), device="cuda", dtype=torch.bfloat16),
                    li,
                )
            def step_pt():
                for li in range(nl):
                    ly = cache_pt.layers[li]
                    if ly.keys.shape[2] > L:
                        ly.keys = ly.keys[:, :, :L, :]
                        ly.values = ly.values[:, :, :L, :]
                return model(input_ids=dummy_tok, position_ids=pos_t, past_key_values=cache_pt, use_cache=True)
            ms = bench_ms(step_pt)
            tps = B * 1000.0 / ms
            kv_mb = est_bf / (1024 ** 2)
            report["configs"][key]["methods"]["FullCache_PyTorch"] = {"kv_mb": round(kv_mb, 1), "step_ms": round(ms, 2), "agg_tok_s": round(tps, 1)}
            print(f"    FullCache_PyTorch          | kv={kv_mb:6.1f}MB | {ms:6.2f}ms/step | {tps:6.1f} tok/s")
            del cache_pt; gc.collect(); torch.cuda.empty_cache()

        # 2. BF16 Zero-Copy Triton
        free_b, _ = torch.cuda.mem_get_info()
        est_bf_all = int(est_bf * 1.07)
        if est_bf_all + 600 * 1024 * 1024 > free_b:
            print(f"    FullCache_BF16_Triton      | SKIPPED_OOM_RISK (need {est_bf_all/1e9:.2f}GB, free {free_b/1e9:.2f}GB)")
            report["configs"][key]["methods"]["FullCache_BF16_Triton"] = {"status": "SKIPPED_OOM_RISK"}
        else:
            cb = StaticPagedKVCache(nl, hq, hkv, dim, max_seq_len=L + 64, batch_size=B, full_num_splits=ns_full)
            for li in range(nl):
                cb.append_prefill(
                    li,
                    torch.randn((B, hkv, L, dim), device="cuda", dtype=torch.bfloat16),
                    torch.randn((B, hkv, L, dim), device="cuda", dtype=torch.bfloat16),
                )
            with patch_hf_attention(model, cb, use_quest=False):
                def step_bf():
                    for li in range(nl): cb.seq_lens[li] = L
                    return model(input_ids=dummy_tok, position_ids=pos_t, use_cache=False)
                ms = bench_ms(step_bf)
            tps = B * 1000.0 / ms
            kv_mb = cb.allocated_kv_bytes(L) / (1024 ** 2)
            report["configs"][key]["methods"]["FullCache_BF16_Triton"] = {"kv_mb": round(kv_mb, 1), "step_ms": round(ms, 2), "agg_tok_s": round(tps, 1)}
            print(f"    FullCache_BF16_Triton      | kv={kv_mb:6.1f}MB | {ms:6.2f}ms/step | {tps:6.1f} tok/s")
            del cb; gc.collect(); torch.cuda.empty_cache()

        # 3 & 4. DualUse INT4 SinkBF16 G64 (Full & Quest)
        free_b, _ = torch.cuda.mem_get_info()
        est_i4 = int(est_bf * 0.34)
        if est_i4 + 500 * 1024 * 1024 > free_b:
            print(f"    DualUse_INT4_SinkBF16_G64  | SKIPPED_OOM_RISK (need {est_i4/1e9:.2f}GB, free {free_b/1e9:.2f}GB)")
            continue
        c4 = DualUseQuantPagedKVCache(
            nl, hq, hkv, dim, max_seq_len=L + 64, batch_size=B,
            k_bits=4, v_bits=4, sink_bf16=True, v_group64=True, full_num_splits=ns_full, topk_num_splits=8,
        )
        for li in range(nl):
            c4.append_prefill(
                li,
                torch.randn((B, hkv, L, dim), device="cuda", dtype=torch.bfloat16),
                torch.randn((B, hkv, L, dim), device="cuda", dtype=torch.bfloat16),
            )
        kv_mb = c4.total_kv_and_meta_bytes(L) / (1024 ** 2)
        for use_q, mname in [(False, "INT4_SinkBF16_G64_Full"), (True, "INT4_SinkBF16_G64_Quest")]:
            with patch_hf_attention(model, c4, use_quest=use_q, budget_tokens=budget, pin_sink=1, pin_win=1):
                def step_i4():
                    for li in range(nl): c4.seq_lens[li] = L
                    return model(input_ids=dummy_tok, position_ids=pos_t, use_cache=False)
                ms = bench_ms(step_i4)
            tps = B * 1000.0 / ms
            report["configs"][key]["methods"][mname] = {"kv_mb": round(kv_mb, 1), "step_ms": round(ms, 2), "agg_tok_s": round(tps, 1)}
            print(f"    {mname:26s} | kv={kv_mb:6.1f}MB | {ms:6.2f}ms/step | {tps:6.1f} tok/s")
        del c4; gc.collect(); torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n=== Saved batched report to {OUT_PATH} ===")


if __name__ == "__main__":
    main()
