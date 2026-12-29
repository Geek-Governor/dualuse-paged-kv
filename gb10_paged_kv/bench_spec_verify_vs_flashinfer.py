"""Phase 17 Step 3: Cold-L2 Head-to-Head Benchmark of `dualuse_spec_verify` vs Frozen Baseline 0 (FlashInfer 0.7.7).

Compares against `experiments/kv_cot_gb10/results/phase17_step1_baseline0_flashinfer.json` on all 13 shapes
(8 primary Muse-Glimmer-1.5-30B + 3 OOD q_len + 2 OOD G), verifies CUDA-Graph capture/replay bit-exactness,
and appends a structured A3 Unified Versioned Trace record to `phase17_a3_trace.jsonl`.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time
from typing import Any, Dict, List

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from gb10_paged_kv.block_table_cache import PagedBlockTableQuantKVCache
from gb10_paged_kv.cuda_spec_verify_backend import (
    dualuse_spec_verify_forward,
    load_spec_verify_lib,
    recommended_spec_num_splits,
)
from tools.epistemic_trace import (
    SCHEMA_VERSION as TRACE_SCHEMA_VERSION,
    VALID_EPISTEMIC_STATUSES,
    build_repro_manifest,
    paired_bootstrap_geomean_ci95,
)

BASELINE_PATH = os.path.join(
    PROJECT_ROOT, "experiments", "kv_cot_gb10", "results", "phase17_step1_baseline0_flashinfer.json"
)
RESULTS_DIR = os.path.join(PROJECT_ROOT, "experiments", "kv_cot_gb10", "results")
TRACE_PATH = os.path.join(RESULTS_DIR, "phase17_a3_trace.jsonl")
KERNEL_PATH = os.path.join(PROJECT_ROOT, "gb10_paged_kv", "csrc", "dualuse_spec_verify.cu")
GB10_PEAK_BW_GBS = 273.0


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _bench_cold_us(fn, flush_buf: torch.Tensor, warmup: int = 5, iters: int = 20) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: List[float] = []
    for _ in range(iters):
        flush_buf.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)
    times.sort()
    med = times[len(times) // 2]
    q25 = times[len(times) // 4]
    q75 = times[(3 * len(times)) // 4]
    return round(med, 1), round(q75 - q25, 1)


def _geomean(vals: List[float]) -> float:
    if not vals:
        return 0.0
    return round(math.exp(sum(math.log(v) for v in vals) / len(vals)), 3)


@torch.no_grad()
def test_cuda_graph_parity(flush_buf: torch.Tensor) -> Dict[str, Any]:
    bsz, l_total, q_len, h_q, h_kv, d, ps = 4, 16384, 16, 32, 2, 128, 32
    l_pre = l_total - q_len
    n_pages = (l_pre + ps - 1) // ps + 2
    bt = PagedBlockTableQuantKVCache(
        1, h_q, h_kv, d, num_blocks=bsz * n_pages + 8, max_num_seqs=bsz,
        max_blocks_per_seq=n_pages, page_size=ps, k_bits=4,
        sink_bf16=True, v_group64=True, ozaki_q="auto", device="cuda",
    )
    rids = []
    for b in range(bsz):
        rid = f"cg{b}"
        rids.append(rid)
        bt.prefill_request(
            rid, 0,
            torch.randn((1, h_kv, l_pre, d), device="cuda", dtype=torch.bfloat16),
            torch.randn((1, h_kv, l_pre, d), device="cuda", dtype=torch.bfloat16),
        )
    q_spec = torch.randn((bsz, q_len, h_q, d), device="cuda", dtype=torch.bfloat16)
    k_spec = torch.randn((bsz, q_len, h_kv, d), device="cuda", dtype=torch.bfloat16)
    v_spec = torch.randn((bsz, q_len, h_kv, d), device="cuda", dtype=torch.bfloat16)
    active_slots = torch.tensor([bt.req_to_slot[r] for r in rids], dtype=torch.int32, device="cuda")
    seq_lens = torch.tensor([bt._layer_seq_lens[0][r] for r in rids], dtype=torch.int32, device="cuda")
    out_eager = torch.empty((bsz, q_len, h_q, d), device="cuda", dtype=torch.bfloat16)
    out_graph = torch.empty((bsz, q_len, h_q, d), device="cuda", dtype=torch.bfloat16)
    n_sealed = max(1, (l_pre // ps) - 1)
    ns = recommended_spec_num_splits(bsz, h_kv, (h_q // h_kv) * q_len, n_sealed, q_spec.device)

    # Warmup eager & populate mid buffers before capture
    dualuse_spec_verify_forward(
        bt, rids, 0, q_spec, k_spec, v_spec, num_splits=ns, ozaki_q="auto",
        out=out_eager, active_slots=active_slots, seq_lens=seq_lens,
    )
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        dualuse_spec_verify_forward(
            bt, rids, 0, q_spec, k_spec, v_spec, num_splits=ns, ozaki_q="auto",
            out=out_graph, active_slots=active_slots, seq_lens=seq_lens,
        )
    g.replay()
    torch.cuda.synchronize()
    max_abs = float((out_graph.float() - out_eager.float()).abs().max().item())
    us_graph, iqr_graph = _bench_cold_us(lambda: g.replay(), flush_buf)
    print(f"[cuda_graph] B=4 L=16384 q=16 G=16 | max_abs_vs_eager={max_abs:.6f} | cold_L2_replay={us_graph:.1f}us (IQR={iqr_graph:.1f}us)", flush=True)
    del bt, g, q_spec, k_spec, v_spec, out_eager, out_graph, active_slots, seq_lens
    gc.collect()
    torch.cuda.empty_cache()
    return {"shape": "B=4 L=16384 q=16 G=16", "max_abs_vs_eager": max_abs, "cold_l2_replay_us": us_graph, "aleatoric_iqr_us": iqr_graph, "bit_exact": max_abs == 0.0}


@torch.no_grad()
def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v0_smem8w")
    ap.add_argument("--num-splits", type=int, default=0, help="0=auto")
    ap.add_argument("--notes", default="initial cooperative smem 8-warp/CTA INT4 K4V4 speculative verify")
    ap.add_argument("--parent-version", default="")
    ap.add_argument("--hypothesis", default="")
    ap.add_argument("--epistemic-status", choices=VALID_EPISTEMIC_STATUSES, default="ood_verified")
    args = ap.parse_args()

    out_path = os.path.join(RESULTS_DIR, f"phase17_step3_{args.version}_vs_flashinfer.json")
    baseline = json.load(open(BASELINE_PATH, "r", encoding="utf-8"))
    load_spec_verify_lib(force_rebuild=True)
    k_sha = _sha256_file(KERNEL_PATH)

    print(
        f"=== Phase 17 Step 3 | version={args.version} | kernel_sha={k_sha[:12]} | "
        f"{torch.cuda.get_device_name(0)} | torch={torch.__version__} ===",
        flush=True,
    )
    flush_buf = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device="cuda")
    cg_res = test_cuda_graph_parity(flush_buf)

    rows: List[Dict[str, Any]] = []
    suite_vs_fp8: Dict[str, List[float]] = {"primary": [], "ood_q": [], "ood_g": []}
    suite_vs_bf16: Dict[str, List[float]] = {"primary": [], "ood_q": [], "ood_g": []}

    for b_row in baseline["benchmarks"]:
        if b_row.get("skipped"):
            continue
        suite = b_row["suite"]
        name = b_row["name"]
        bsz = b_row["B"]
        l_total = b_row["L"]
        q_len = b_row["q_len"]
        h_q = b_row["H_q"]
        h_kv = b_row["H_kv"]
        g = b_row["G"]
        d = b_row["D"]
        fi_bf16_us = b_row["fi_bf16_us"]
        fi_fp8_us = b_row["fi_fp8_us"]
        fi_fp8_bytes = b_row["kv_fp8_mb"] * 1e6

        ps = 32
        l_pre = l_total - q_len
        n_pages = (l_pre + ps - 1) // ps + 2
        bt = PagedBlockTableQuantKVCache(
            1, h_q, h_kv, d, num_blocks=bsz * n_pages + 8, max_num_seqs=max(4, bsz),
            max_blocks_per_seq=n_pages, page_size=ps, k_bits=4,
            sink_bf16=True, v_group64=True, ozaki_q="auto", device="cuda",
        )
        rids = []
        for bi in range(bsz):
            rid = f"r{bi}"
            rids.append(rid)
            bt.prefill_request(
                rid, 0,
                torch.randn((1, h_kv, l_pre, d), device="cuda", dtype=torch.bfloat16),
                torch.randn((1, h_kv, l_pre, d), device="cuda", dtype=torch.bfloat16),
            )
        q_spec = torch.randn((bsz, q_len, h_q, d), device="cuda", dtype=torch.bfloat16)
        k_spec = torch.randn((bsz, q_len, h_kv, d), device="cuda", dtype=torch.bfloat16)
        v_spec = torch.randn((bsz, q_len, h_kv, d), device="cuda", dtype=torch.bfloat16)
        active_slots = torch.tensor([bt.req_to_slot[r] for r in rids], dtype=torch.int32, device="cuda")
        seq_lens = torch.tensor([bt._layer_seq_lens[0][r] for r in rids], dtype=torch.int32, device="cuda")
        out_buf = torch.empty((bsz, q_len, h_q, d), device="cuda", dtype=torch.bfloat16)
        n_sealed = max(0, (l_pre // ps) - 1)
        ns_arg = args.num_splits if args.num_splits > 0 else None
        ns = args.num_splits if args.num_splits > 0 else recommended_spec_num_splits(bsz, h_kv, g * q_len, n_sealed, q_spec.device)

        us_auto, iqr_auto = _bench_cold_us(
            lambda: dualuse_spec_verify_forward(
                bt, rids, 0, q_spec, k_spec, v_spec, num_splits=ns_arg, ozaki_q="auto",
                out=out_buf, active_slots=active_slots, seq_lens=seq_lens,
            ),
            flush_buf,
        )
        us_fast, _iqr_fast = _bench_cold_us(
            lambda: dualuse_spec_verify_forward(
                bt, rids, 0, q_spec, k_spec, v_spec, num_splits=ns_arg, ozaki_q="fast",
                out=out_buf, active_slots=active_slots, seq_lens=seq_lens,
            ),
            flush_buf,
        )

        n_phys_used = bsz * ((l_pre + ps - 1) // ps)
        gb10_bytes = n_phys_used * bt.bytes_per_physical_block()
        eff_gbs = round((gb10_bytes / (us_auto * 1e-6)) / 1e9, 1)
        pct_peak = round(100.0 * eff_gbs / GB10_PEAK_BW_GBS, 1)
        sp_fp8 = round(fi_fp8_us / us_auto, 3)
        sp_bf16 = round(fi_bf16_us / us_auto, 3)
        vram_x = round(fi_fp8_bytes / gb10_bytes, 2)

        suite_vs_fp8[suite].append(sp_fp8)
        suite_vs_bf16[suite].append(sp_bf16)

        print(
            f"[{suite:7s}] {name:18s} B={bsz:2d} L={l_total:5d} q={q_len:2d} G={g:2d} NS={ns:2d} | "
            f"auto={us_auto:7.1f}us fast={us_fast:7.1f}us ({eff_gbs:5.1f}GB/s,{pct_peak:4.1f}%) | "
            f"FI_FP8={fi_fp8_us:7.1f}us ({sp_fp8:.2f}x) | FI_BF16={fi_bf16_us:7.1f}us ({sp_bf16:.2f}x) | VRAM={vram_x:.2f}x<FP8",
            flush=True,
        )
        rows.append({
            "suite": suite, "name": name, "B": bsz, "L": l_total, "q_len": q_len, "G": g, "D": d, "NS": ns,
            "dualuse_auto_us": us_auto, "dualuse_fast_us": us_fast, "aleatoric_iqr_us": iqr_auto,
            "fi_fp8_us": fi_fp8_us, "fi_bf16_us": fi_bf16_us,
            "speedup_vs_fi_fp8_x": sp_fp8, "speedup_vs_fi_bf16_x": sp_bf16,
            "eff_gbs": eff_gbs, "pct_peak": pct_peak, "vram_x_smaller_than_fp8": vram_x,
        })
        del bt, q_spec, k_spec, v_spec, out_buf, active_slots, seq_lens
        gc.collect()
        torch.cuda.empty_cache()

    summary = {
        "primary_geomean_vs_fi_fp8": _geomean(suite_vs_fp8["primary"]),
        "primary_geomean_vs_fi_bf16": _geomean(suite_vs_bf16["primary"]),
        "primary_wins_vs_fi_fp8": sum(1 for x in suite_vs_fp8["primary"] if x > 1.0),
        "primary_total": len(suite_vs_fp8["primary"]),
        "ood_q_geomean_vs_fi_fp8": _geomean(suite_vs_fp8["ood_q"]),
        "ood_g_geomean_vs_fi_fp8": _geomean(suite_vs_fp8["ood_g"]),
        "all_geomean_vs_fi_fp8": _geomean(suite_vs_fp8["primary"] + suite_vs_fp8["ood_q"] + suite_vs_fp8["ood_g"]),
        "all_wins_vs_fi_fp8": sum(1 for x in (suite_vs_fp8["primary"] + suite_vs_fp8["ood_q"] + suite_vs_fp8["ood_g"]) if x > 1.0),
        "all_total": sum(len(v) for v in suite_vs_fp8.values()),
    }
    print(f"\n=== SUMMARY ({args.version}) === {json.dumps(summary)}", flush=True)

    all_fp8_vals = suite_vs_fp8["primary"] + suite_vs_fp8["ood_q"] + suite_vs_fp8["ood_g"]
    ci95 = {
        "all_vs_fi_fp8": paired_bootstrap_geomean_ci95(all_fp8_vals),
        "primary_vs_fi_fp8": paired_bootstrap_geomean_ci95(suite_vs_fp8["primary"]),
        "primary_vs_fi_bf16": paired_bootstrap_geomean_ci95(suite_vs_bf16["primary"]),
        "delta_vs_parent_fp8": [0.0, 0.0],
    }
    repro = build_repro_manifest(
        KERNEL_PATH,
        BASELINE_PATH,
        list(sys.argv),
        extra={"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda},
    )
    report = {
        "meta": {
            "version": args.version,
            "kernel_sha256": k_sha,
            "baseline_ref": os.path.basename(BASELINE_PATH),
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "notes": args.notes,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "repro_manifest": repro,
        "cuda_graph": cg_res,
        "summary": summary,
        "ci95": ci95,
        "rows": rows,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # Append A3 Unified Versioned Trace record (schema v2)
    parent_sha = ""
    if args.parent_version and os.path.isfile(TRACE_PATH):
        with open(TRACE_PATH, "r", encoding="utf-8") as tf:
            for line in tf:
                if line.strip():
                    prev = json.loads(line)
                    if prev.get("version") == args.parent_version:
                        parent_sha = str(prev.get("kernel_sha256", ""))
    trace_rec = {
        "schema_version": TRACE_SCHEMA_VERSION,
        "timestamp": report["meta"]["timestamp"],
        "version": args.version,
        "kernel_sha256": k_sha[:16],
        "parent_version": args.parent_version,
        "parent_sha": parent_sha,
        "baseline_sha256": repro["baseline_sha256"][:16],
        "hypothesis": args.hypothesis or args.notes,
        "hypothesis_outcome": "inconclusive",
        "epistemic_status": args.epistemic_status,
        "domain_of_validity": "GB10 sm_121 cold-L2 kernel benchmark (D=128, P=32, K4V4); not yet e2e serving verified",
        "hard_gates": {"cuda_graph_bit_exact": cg_res["bit_exact"]},
        "metrics": summary,
        "ci95": ci95,
        "uncertainty": {
            "ood_gap_q": round(summary["ood_q_geomean_vs_fi_fp8"] - summary["primary_geomean_vs_fi_fp8"], 3),
            "ood_gap_g": round(summary["ood_g_geomean_vs_fi_fp8"] - summary["primary_geomean_vs_fi_fp8"], 3),
            "n_shapes": len(all_fp8_vals),
        },
        "decision_action": "probe_telemetry",
        "negative_knowledge": "",
        "notes": args.notes,
    }
    with open(TRACE_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(trace_rec, ensure_ascii=False) + "\n")
    print(f"OK saved report -> {out_path}\nOK appended A3 trace (v2) -> {TRACE_PATH}", flush=True)


if __name__ == "__main__":
    main()
