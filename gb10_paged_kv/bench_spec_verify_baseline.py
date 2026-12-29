"""Phase 17 Step 1: Frozen Baseline 0 for Multi-Draft Speculative Verification on GB10.

Measures FlashInfer `BatchPrefillWithPagedKVCacheWrapper` (causal=True, page_size=16)
on BF16 and uncalibrated FP8 (`float8_e4m3fn`) KV caches across:
  - Primary (`Muse-Glimmer-1.5-30B` full_attention): D=128, H_q=32, H_kv=2 (G=16), q_len=16
  - OOD shapes (A3 meta-optimization generalization suite):
      * q_len in {4, 8, 32} at (B=4, L=32768)
      * Llama-3-8B (H_q=32, H_kv=8, G=4, D=128, q_len=16) at (B=4, L=32768)
      * Qwen2.5-7B (H_q=28, H_kv=4, G=7, D=128, q_len=16) at (B=4, L=32768)

Also locks exact FP32 causal reference semantics and quantifies uncalibrated FP8 accuracy
on normal Gaussian KV and +/-200 outlier-channel K.

Outputs: `experiments/kv_cot_gb10/results/phase17_step1_baseline0_flashinfer.json`
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import time
from typing import Any, Dict, List, Tuple

import torch
import flashinfer

GB10_PEAK_BW_GBS = 273.0
PAGE_SIZE = 16
OUT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "experiments",
    "kv_cot_gb10",
    "results",
    "phase17_step1_baseline0_flashinfer.json",
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def ref_spec_verify_fp32(
    q: torch.Tensor,
    k_hist: torch.Tensor,
    v_hist: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 causal multi-draft verification reference.

    q:      [B, q_len, H_q, D]
    k_hist: [B, L_total, H_kv, D]  (last q_len tokens are draft tokens)
    v_hist: [B, L_total, H_kv, D]
    returns [B, q_len, H_q, D] float32
    """
    bsz, q_len, h_q, d = q.shape
    _, l_total, h_kv, _ = k_hist.shape
    g = h_q // h_kv
    prefix_len = l_total - q_len
    scale = 1.0 / math.sqrt(d)

    qf = q.float()
    kf = k_hist.float()
    vf = v_hist.float()

    # Expand KV heads to Q heads: [B, L_total, H_q, D]
    if g > 1:
        kf = kf.unsqueeze(3).expand(bsz, l_total, h_kv, g, d).reshape(bsz, l_total, h_q, d)
        vf = vf.unsqueeze(3).expand(bsz, l_total, h_kv, g, d).reshape(bsz, l_total, h_q, d)

    # [B, H_q, q_len, L_total]
    scores = torch.einsum("bqhd,bkhd->bhqk", qf, kf) * scale
    q_pos = torch.arange(prefix_len, l_total, device=q.device).unsqueeze(1)  # [q_len, 1]
    k_pos = torch.arange(l_total, device=q.device).unsqueeze(0)             # [1, L_total]
    mask = k_pos > q_pos
    scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("bhqk,bkhd->bqhd", probs, vf)
    return out


def _err_metrics(got: torch.Tensor, ref: torch.Tensor) -> Dict[str, Any]:
    g = got.float()
    r = ref.float()
    diff = g - r
    has_bad = bool(torch.isnan(g).any().item() or torch.isinf(g).any().item())
    max_abs = float(diff.abs().max().item()) if not has_bad else float("nan")
    rel_l2 = float((diff.norm() / (r.norm() + 1e-12)).item()) if not has_bad else float("nan")
    return {
        "max_abs_err": round(max_abs, 6) if not math.isnan(max_abs) else "NaN",
        "rel_l2_err": round(rel_l2, 6) if not math.isnan(rel_l2) else "NaN",
        "has_nan_or_inf": has_bad,
    }


def _pack_paged(
    k_hist: torch.Tensor,
    v_hist: torch.Tensor,
    page_size: int,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack [B, L_total, H_kv, D] into NHD paged tensors (exact multiple or padded last page)."""
    bsz, l_total, h_kv, d = k_hist.shape
    n_pages = (l_total + page_size - 1) // page_size
    pad = n_pages * page_size - l_total
    if pad > 0:
        k_pad = torch.zeros((bsz, pad, h_kv, d), device=k_hist.device, dtype=k_hist.dtype)
        v_pad = torch.zeros((bsz, pad, h_kv, d), device=v_hist.device, dtype=v_hist.dtype)
        k_full = torch.cat([k_hist, k_pad], dim=1)
        v_full = torch.cat([v_hist, v_pad], dim=1)
        last_len = l_total - (n_pages - 1) * page_size
    else:
        k_full, v_full = k_hist, v_hist
        last_len = page_size

    k_paged = k_full.reshape(bsz * n_pages, page_size, h_kv, d).to(dtype).contiguous()
    v_paged = v_full.reshape(bsz * n_pages, page_size, h_kv, d).to(dtype).contiguous()
    kv_indptr = torch.arange(0, bsz + 1, dtype=torch.int32, device=k_hist.device) * n_pages
    kv_indices = torch.arange(0, bsz * n_pages, dtype=torch.int32, device=k_hist.device)
    kv_last_page_len = torch.full((bsz,), last_len, dtype=torch.int32, device=k_hist.device)
    return k_paged, v_paged, kv_indptr, kv_indices, kv_last_page_len


def _run_fi_verify(
    ws: torch.Tensor,
    q: torch.Tensor,
    k_hist: torch.Tensor,
    v_hist: torch.Tensor,
    kv_dtype: torch.dtype,
    page_size: int = PAGE_SIZE,
) -> torch.Tensor:
    bsz, q_len, h_q, d = q.shape
    h_kv = k_hist.shape[2]
    k_p, v_p, kv_indptr, kv_indices, kv_last_page_len = _pack_paged(k_hist, v_hist, page_size, kv_dtype)
    qo_indptr = torch.arange(0, bsz + 1, dtype=torch.int32, device=q.device) * q_len
    q_flat = q.reshape(bsz * q_len, h_q, d).contiguous()
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", backend="auto")
    wrapper.plan(
        qo_indptr, kv_indptr, kv_indices, kv_last_page_len,
        h_q, h_kv, d, page_size, causal=True,
        q_data_type=torch.bfloat16, kv_data_type=kv_dtype,
    )
    if kv_dtype == torch.float8_e4m3fn:
        out = wrapper.run(q_flat, (k_p, v_p), k_scale=1.0, v_scale=1.0)
    else:
        out = wrapper.run(q_flat, (k_p, v_p))
    return out.reshape(bsz, q_len, h_q, d)


def _bench_cold_us(fn, flush_buf: torch.Tensor, warmup: int = 5, iters: int = 20) -> float:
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
    return round(times[len(times) // 2], 1)


@torch.no_grad()
def run_accuracy_checks(ws: torch.Tensor) -> Dict[str, Any]:
    torch.manual_seed(42)
    bsz, l_total, q_len, h_q, h_kv, d = 2, 256, 16, 32, 2, 128
    q = torch.randn((bsz, q_len, h_q, d), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((bsz, l_total, h_kv, d), device="cuda", dtype=torch.bfloat16)
    v = torch.randn((bsz, l_total, h_kv, d), device="cuda", dtype=torch.bfloat16)

    ref_norm = ref_spec_verify_fp32(q, k, v)
    fi_bf16_norm = _run_fi_verify(ws, q, k, v, torch.bfloat16)
    res_bf16_norm = _err_metrics(fi_bf16_norm, ref_norm)
    assert not res_bf16_norm["has_nan_or_inf"] and res_bf16_norm["rel_l2_err"] < 1e-2, (
        f"BF16 causal semantics mismatch: {res_bf16_norm}"
    )

    try:
        fi_fp8_norm = _run_fi_verify(ws, q, k, v, torch.float8_e4m3fn)
        res_fp8_norm = _err_metrics(fi_fp8_norm, ref_norm)
        fp8_supported = True
    except Exception as ex:
        res_fp8_norm = {"error": f"{type(ex).__name__}: {ex}"}
        fp8_supported = False

    # Outlier scenario: 2 channels in K set to +/-200 (mimics real LLM attention outlier channels)
    k_out = k.clone()
    signs = torch.where(torch.randint(0, 2, (bsz, l_total, h_kv, 2), device="cuda") == 0, -200.0, 200.0).to(torch.bfloat16)
    k_out[:, :, :, 3] = signs[:, :, :, 0]
    k_out[:, :, :, 71] = signs[:, :, :, 1]
    ref_out = ref_spec_verify_fp32(q, k_out, v)
    fi_bf16_out = _run_fi_verify(ws, q, k_out, v, torch.bfloat16)
    res_bf16_out = _err_metrics(fi_bf16_out, ref_out)
    if fp8_supported:
        fi_fp8_out = _run_fi_verify(ws, q, k_out, v, torch.float8_e4m3fn)
        res_fp8_out = _err_metrics(fi_fp8_out, ref_out)
    else:
        res_fp8_out = {"skipped": True}

    print(f"[acc] normal  BF16={res_bf16_norm} | FP8={res_fp8_norm}", flush=True)
    print(f"[acc] outlier BF16={res_bf16_out} | FP8={res_fp8_out}", flush=True)
    return {
        "shape": {"B": bsz, "L_total": l_total, "q_len": q_len, "H_q": h_q, "H_kv": h_kv, "D": d},
        "fp8_supported": fp8_supported,
        "normal_bf16_vs_fp32": res_bf16_norm,
        "normal_fp8_uncal_vs_fp32": res_fp8_norm,
        "outlier_pm200_bf16_vs_fp32": res_bf16_out,
        "outlier_pm200_fp8_uncal_vs_fp32": res_fp8_out,
    }


def _available_uma_bytes() -> int:
    """On GB10 unified memory, Linux page cache is reclaimable; prefer MemAvailable."""
    free_cuda = torch.cuda.mem_get_info()[0]
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return max(free_cuda, kb * 1024)
    except Exception:
        pass
    return free_cuda


@torch.no_grad()
def bench_one_shape(
    ws: torch.Tensor,
    flush_buf: torch.Tensor,
    suite: str,
    name: str,
    bsz: int,
    l_total: int,
    q_len: int,
    h_q: int,
    h_kv: int,
    d: int,
    fp8_supported: bool,
) -> Dict[str, Any]:
    n_pages = (l_total + PAGE_SIZE - 1) // PAGE_SIZE
    total_pages = bsz * n_pages
    kv_bf16_bytes = total_pages * PAGE_SIZE * 2 * h_kv * d * 2
    kv_fp8_bytes = total_pages * PAGE_SIZE * 2 * h_kv * d * 1
    free_bytes = _available_uma_bytes()
    need_bytes = int((kv_bf16_bytes + kv_fp8_bytes) * 1.25)
    if need_bytes > min(max(0, free_bytes - 4 * 1024 ** 3), 6 * 1024 ** 3):
        print(f"[skip] {suite}/{name} B={bsz} L={l_total} q={q_len} (need {need_bytes/1e9:.2f}GB, free {free_bytes/1e9:.2f}GB)", flush=True)
        return {
            "suite": suite, "name": name, "B": bsz, "L": l_total, "q_len": q_len,
            "H_q": h_q, "H_kv": h_kv, "G": h_q // h_kv, "D": d, "skipped": True,
            "reason": f"memory_guard need={need_bytes/1e9:.2f}GB free={free_bytes/1e9:.2f}GB",
        }

    q_flat = torch.randn((bsz * q_len, h_q, d), device="cuda", dtype=torch.bfloat16)
    qo_indptr = torch.arange(0, bsz + 1, dtype=torch.int32, device="cuda") * q_len
    kv_indptr = torch.arange(0, bsz + 1, dtype=torch.int32, device="cuda") * n_pages
    kv_indices = torch.arange(0, total_pages, dtype=torch.int32, device="cuda")
    kv_last_page_len = torch.full((bsz,), PAGE_SIZE, dtype=torch.int32, device="cuda")

    # BF16 paged
    k_bf16 = torch.randn((total_pages, PAGE_SIZE, h_kv, d), device="cuda", dtype=torch.bfloat16)
    v_bf16 = torch.randn((total_pages, PAGE_SIZE, h_kv, d), device="cuda", dtype=torch.bfloat16)
    w_bf16 = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", backend="auto")
    w_bf16.plan(
        qo_indptr, kv_indptr, kv_indices, kv_last_page_len,
        h_q, h_kv, d, PAGE_SIZE, causal=True,
        q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
    )
    us_bf16 = _bench_cold_us(lambda: w_bf16.run(q_flat, (k_bf16, v_bf16)), flush_buf)
    bw_bf16 = round((kv_bf16_bytes / (us_bf16 * 1e-6)) / 1e9, 1)
    pct_bf16 = round(100.0 * bw_bf16 / GB10_PEAK_BW_GBS, 1)

    # Free BF16 before allocating FP8 to keep peak low
    k_fp8 = k_bf16.to(torch.float8_e4m3fn)
    v_fp8 = v_bf16.to(torch.float8_e4m3fn)
    del k_bf16, v_bf16, w_bf16
    gc.collect()

    us_fp8: float | None = None
    bw_fp8: float | None = None
    pct_fp8: float | None = None
    fp8_err: str | None = None
    if fp8_supported:
        try:
            w_fp8 = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", backend="auto")
            w_fp8.plan(
                qo_indptr, kv_indptr, kv_indices, kv_last_page_len,
                h_q, h_kv, d, PAGE_SIZE, causal=True,
                q_data_type=torch.bfloat16, kv_data_type=torch.float8_e4m3fn,
            )
            us_fp8 = _bench_cold_us(lambda: w_fp8.run(q_flat, (k_fp8, v_fp8), k_scale=1.0, v_scale=1.0), flush_buf)
            bw_fp8 = round((kv_fp8_bytes / (us_fp8 * 1e-6)) / 1e9, 1)
            pct_fp8 = round(100.0 * bw_fp8 / GB10_PEAK_BW_GBS, 1)
            del w_fp8
        except Exception as ex:
            fp8_err = f"{type(ex).__name__}: {ex}"

    del k_fp8, v_fp8, q_flat, qo_indptr, kv_indptr, kv_indices, kv_last_page_len
    gc.collect()
    torch.cuda.empty_cache()

    speedup = round(us_bf16 / us_fp8, 2) if us_fp8 else None
    print(
        f"[{suite:7s}] {name:18s} B={bsz:2d} L={l_total:5d} q={q_len:2d} G={h_q//h_kv:2d} | "
        f"BF16={us_bf16:7.1f}us ({bw_bf16:5.1f}GB/s, {pct_bf16:4.1f}%) | "
        f"FP8={f'{us_fp8:7.1f}us ({bw_fp8:5.1f}GB/s, {pct_fp8:4.1f}%) {speedup:.2f}x' if us_fp8 else f'ERR:{fp8_err}'}",
        flush=True,
    )
    return {
        "suite": suite,
        "name": name,
        "B": bsz,
        "L": l_total,
        "q_len": q_len,
        "H_q": h_q,
        "H_kv": h_kv,
        "G": h_q // h_kv,
        "D": d,
        "page_size": PAGE_SIZE,
        "kv_bf16_mb": round(kv_bf16_bytes / 1e6, 2),
        "kv_fp8_mb": round(kv_fp8_bytes / 1e6, 2),
        "fi_bf16_us": us_bf16,
        "fi_bf16_eff_gbs": bw_bf16,
        "fi_bf16_pct_peak": pct_bf16,
        "fi_fp8_us": us_fp8,
        "fi_fp8_eff_gbs": bw_fp8,
        "fi_fp8_pct_peak": pct_fp8,
        "fi_fp8_vs_bf16_x": speedup,
        "fp8_error": fp8_err,
    }


@torch.no_grad()
def main() -> None:
    free0, total0 = torch.cuda.mem_get_info()
    print(
        f"=== Phase 17 Step 1 Baseline 0 | {torch.cuda.get_device_name(0)} | "
        f"torch={torch.__version__} | flashinfer={flashinfer.__version__} | "
        f"free={free0/1024**3:.2f}/{total0/1024**3:.2f} GB ===",
        flush=True,
    )
    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    flush_buf = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device="cuda")  # 64 MB L2 flush

    acc = run_accuracy_checks(ws)
    fp8_supported = bool(acc.get("fp8_supported", False))

    configs: List[Tuple[str, str, int, int, int, int, int, int]] = [
        # Primary: Muse-Glimmer-1.5-30B full_attention (D=128, H_q=32, H_kv=2, G=16, q_len=16)
        ("primary", "MuseGlimmer-30B", 1, 8192, 16, 32, 2, 128),
        ("primary", "MuseGlimmer-30B", 1, 32768, 16, 32, 2, 128),
        ("primary", "MuseGlimmer-30B", 1, 65536, 16, 32, 2, 128),
        ("primary", "MuseGlimmer-30B", 4, 16384, 16, 32, 2, 128),
        ("primary", "MuseGlimmer-30B", 4, 32768, 16, 32, 2, 128),
        ("primary", "MuseGlimmer-30B", 8, 16384, 16, 32, 2, 128),
        ("primary", "MuseGlimmer-30B", 8, 32768, 16, 32, 2, 128),
        ("primary", "MuseGlimmer-30B", 16, 16384, 16, 32, 2, 128),
        # OOD shapes (A3 meta-optimization generalization suite)
        ("ood_q", "MuseGlimmer-q4", 4, 32768, 4, 32, 2, 128),
        ("ood_q", "MuseGlimmer-q8", 4, 32768, 8, 32, 2, 128),
        ("ood_q", "MuseGlimmer-q32", 4, 32768, 32, 32, 2, 128),
        ("ood_g", "Llama3-8B-G4", 4, 32768, 16, 32, 8, 128),
        ("ood_g", "Qwen2.5-7B-G7", 4, 32768, 16, 28, 4, 128),
    ]

    rows: List[Dict[str, Any]] = []
    for suite, name, bsz, l_total, q_len, h_q, h_kv, d in configs:
        rows.append(bench_one_shape(ws, flush_buf, suite, name, bsz, l_total, q_len, h_q, h_kv, d, fp8_supported))

    report: Dict[str, Any] = {
        "meta": {
            "phase": "phase17_step1_baseline0_flashinfer",
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "flashinfer": flashinfer.__version__,
            "gb10_peak_bw_gbs": GB10_PEAK_BW_GBS,
            "page_size": PAGE_SIZE,
            "l2_flush_mb": 64,
            "warmup": 5,
            "iters": 20,
            "free_gb_at_start": round(free0 / 1024 ** 3, 2),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "script_sha256": _sha256_file(os.path.abspath(__file__)),
        },
        "accuracy_vs_fp32_ref": acc,
        "benchmarks": rows,
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nOK saved Baseline 0 -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
