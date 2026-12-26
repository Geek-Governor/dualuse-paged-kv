"""Dual-tier hardware profiler for gb10_paged_kv (NVIDIA GB10).

Tier 1: `ncu` (Nsight Compute) hardware counter CSV parser — automatically enabled
        whenever the host permits GPU profiling (`RmProfilingAdminOnly=0` or root).
Tier 2: Rootless GB10 Microscope:
        - `cuobjdump -res-usage` & `-sass` on Triton 3.8.0 compiled `sm_121` cubins
          (hardware REG, STACK, SHARED, HMMA/LDG/STS/LDS/STL/LDL spills, SM occupancy)
        - Warm/Cold-L2 CUDA-Event Roofline profiler (273 GB/s unified memory peak)
"""
from __future__ import annotations

import csv
import io
import os
import re
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

GB10_PEAK_BW_GB_S = 273.0
GB10_REGS_PER_SM = 65536
GB10_MAX_WARPS_PER_SM = 48
DEFAULT_NCU_METRICS: Tuple[str, ...] = (
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sector_hit_rate.pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
)


def _find_cuobjdump() -> Optional[str]:
    return shutil.which("cuobjdump") or (
        "/usr/local/cuda/bin/cuobjdump" if os.path.isfile("/usr/local/cuda/bin/cuobjdump") else None
    )


def analyze_cubin_sass(cubin_bytes: bytes, *, num_warps: int = 4) -> Dict[str, Any]:
    """Run `cuobjdump -res-usage` & `-sass` on compiled cubin bytes (rootless)."""
    cuobjdump = _find_cuobjdump()
    if not cuobjdump:
        return {"ok": False, "reason": "cuobjdump_not_found"}
    res_info: Dict[str, Any] = {}
    sass_info: Dict[str, Any] = {}
    try:
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(cubin_bytes)
            f.flush()
            r_res = subprocess.run([cuobjdump, "-res-usage", f.name], capture_output=True, text=True, timeout=20)
            if r_res.returncode == 0:
                for key in ("REG", "STACK", "SHARED", "LOCAL"):
                    m = re.search(rf"\b{key}:(\d+)", r_res.stdout)
                    if m:
                        res_info[key] = int(m.group(1))
                m_c = re.search(r"CONSTANT\[0\]:(\d+)", r_res.stdout)
                if m_c:
                    res_info["CONSTANT_0"] = int(m_c.group(1))
            r_sass = subprocess.run([cuobjdump, "-sass", f.name], capture_output=True, text=True, timeout=30)
            if r_sass.returncode == 0:
                lines = r_sass.stdout.splitlines()
                inst_lines = [ln for ln in lines if re.match(r"\s*/\*[0-9a-fA-F]+\*/", ln)]
                sass_info = {
                    "total_sass_insts": len(inst_lines),
                    "hmma_insts": sum("HMMA" in ln for ln in inst_lines),
                    "ldg_insts": sum("LDG." in ln or "LDG " in ln for ln in inst_lines),
                    "ldgsts_insts": sum("LDGSTS" in ln for ln in inst_lines),
                    "sts_lds_insts": sum(("STS" in ln or "LDS" in ln) for ln in inst_lines),
                    "stl_ldl_spills": sum(("STL" in ln or "LDL" in ln) for ln in inst_lines),
                    "bar_syncs": sum("BAR" in ln for ln in inst_lines),
                }
    except Exception as exc:
        return {"ok": False, "reason": str(exc)}

    hw_reg = int(res_info.get("REG", 0))
    occ: Dict[str, Any] = {}
    if hw_reg > 0:
        reg_alloc = ((max(1, hw_reg) + 7) // 8) * 8
        regs_per_cta = reg_alloc * (num_warps * 32)
        max_ctas = min(32, GB10_REGS_PER_SM // max(1, regs_per_cta))
        max_warps = min(GB10_MAX_WARPS_PER_SM, max_ctas * num_warps)
        occ = {
            "num_warps": num_warps,
            "reg_alloc_granularity": reg_alloc,
            "regs_per_cta": regs_per_cta,
            "max_ctas_per_sm_by_regs": max_ctas,
            "max_active_warps_per_sm": max_warps,
            "sm_warp_occupancy_pct": round(100.0 * max_warps / GB10_MAX_WARPS_PER_SM, 1),
        }
    return {"ok": True, "res_usage": res_info, "sass": sass_info, "occupancy": occ}


def probe_ncu_status() -> Dict[str, Any]:
    """Detect Nsight Compute (`ncu`), `cuobjdump`, and NVIDIA profiling permission status."""
    ncu_bin = shutil.which("ncu") or ("/usr/local/cuda/bin/ncu" if os.path.isfile("/usr/local/cuda/bin/ncu") else None)
    cuobjdump_bin = _find_cuobjdump()
    rm_admin_only: Optional[int] = None
    params_path = "/proc/driver/nvidia/params"
    if os.path.isfile(params_path):
        try:
            with open(params_path, encoding="utf-8", errors="replace") as f:
                for ln in f:
                    m = re.match(r"RmProfilingAdminOnly:\s*(\d+)", ln.strip())
                    if m:
                        rm_admin_only = int(m.group(1))
                        break
        except OSError:
            pass
    is_root = hasattr(os, "geteuid") and os.geteuid() == 0
    permitted = bool(ncu_bin) and (is_root or rm_admin_only == 0)
    return {
        "ncu_found": bool(ncu_bin),
        "ncu_bin": ncu_bin,
        "cuobjdump_found": bool(cuobjdump_bin),
        "cuobjdump_bin": cuobjdump_bin,
        "rm_profiling_admin_only": rm_admin_only,
        "is_root": is_root,
        "ncu_permitted": permitted,
        "fallback_mode": None if permitted else "cuobjdump_sass_plus_cuda_event_roofline",
        "enable_hint": (
            None
            if permitted
            else "Set NVreg_RestrictProfilingToAdminUsers=0 in /etc/modprobe.d/nvidia-profiler.conf and reboot, or run ncu as root."
        ),
    }


def _parse_ncu_csv(csv_text: str) -> List[Dict[str, Any]]:
    lines = [ln for ln in csv_text.splitlines() if ln.strip() and not ln.startswith("==PROF==")]
    header_idx = None
    for i, ln in enumerate(lines):
        if "Kernel Name" in ln and "Metric Name" in ln:
            header_idx = i
            break
    if header_idx is None:
        return []
    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    rows: List[Dict[str, Any]] = []
    for row in reader:
        raw_val = str(row.get("Metric Value") or "").replace(",", "").strip()
        try:
            val: Any = float(raw_val)
        except ValueError:
            val = raw_val
        rows.append({
            "kernel": row.get("Kernel Name"),
            "metric": row.get("Metric Name"),
            "unit": row.get("Metric Unit"),
            "value": val,
        })
    return rows


def profile_ncu_command(
    cmd: Sequence[str],
    *,
    metrics: Sequence[str] = DEFAULT_NCU_METRICS,
    timeout_s: float = 120.0,
) -> Dict[str, Any]:
    """Run `ncu --csv` on `cmd` if permitted; otherwise return structured permission fallback."""
    status = probe_ncu_status()
    if not status["ncu_found"]:
        return {"ok": False, "reason": "ncu_not_found", "status": status, "metrics": []}
    if not status["ncu_permitted"]:
        return {"ok": False, "reason": "ERR_NVGPUCTRPERM", "status": status, "metrics": []}

    full_cmd = [
        str(status["ncu_bin"]),
        "--csv",
        "--target-processes",
        "all",
        "--metrics",
        ",".join(metrics),
        *list(cmd),
    ]
    try:
        proc = subprocess.run(full_cmd, capture_output=True, text=True, timeout=max(5.0, float(timeout_s)))
    except subprocess.TimeoutExpired:
        return {"ok": False, "reason": "timeout", "status": status, "metrics": []}

    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if "ERR_NVGPUCTRPERM" in combined:
        return {"ok": False, "reason": "ERR_NVGPUCTRPERM", "status": status, "metrics": []}
    parsed = _parse_ncu_csv(combined)
    return {
        "ok": proc.returncode == 0 and len(parsed) > 0,
        "returncode": proc.returncode,
        "status": status,
        "metrics": parsed,
        "stderr_tail": (proc.stderr or "")[-600:] if proc.returncode != 0 else "",
    }


def extract_triton_kernel_stats(
    kernel_obj: Any,
    *,
    num_warps: int = 4,
    include_sass: bool = True,
) -> Dict[str, Any]:
    """Extract Triton 3.x compiled register count, spills, shared memory, and `sm_121` SASS stats."""
    stats: List[Dict[str, Any]] = []
    # Triton 3.8+ stores compiled variants in `device_caches` (device -> (cache_dict, ...)).
    raw_caches: List[Tuple[str, Any]] = []
    dev_caches = getattr(kernel_obj, "device_caches", None)
    if isinstance(dev_caches, dict):
        for device_id, entry in dev_caches.items():
            d0 = entry[0] if isinstance(entry, tuple) and entry else entry
            if isinstance(d0, dict):
                raw_caches.append((str(device_id), d0))
    legacy_cache = getattr(kernel_obj, "cache", None)
    if not raw_caches and isinstance(legacy_cache, dict):
        for device_id, d0 in legacy_cache.items():
            if isinstance(d0, dict):
                raw_caches.append((str(device_id), d0))

    for device_id, dev_cache in raw_caches:
        items = list(dev_cache.values())
        for compiled in items[-4:]:
            n_regs = getattr(compiled, "n_regs", None)
            n_spills = getattr(compiled, "n_spills", None)
            meta = getattr(compiled, "metadata", None)
            shared = getattr(meta, "shared", None) if meta is not None else None
            nw = getattr(meta, "num_warps", num_warps) if meta is not None else num_warps
            entry_info: Dict[str, Any] = {
                "device": device_id,
                "n_regs": n_regs,
                "n_spills": n_spills,
                "shared_bytes": shared,
                "num_warps": int(nw or num_warps),
            }
            if include_sass:
                asm = getattr(compiled, "asm", None)
                cubin = asm.get("cubin") if isinstance(asm, dict) else None
                if cubin:
                    entry_info["sass_microscope"] = analyze_cubin_sass(cubin, num_warps=int(nw or num_warps))
            stats.append(entry_info)
    return {
        "name": getattr(kernel_obj, "__name__", str(kernel_obj)),
        "compiled_variants": len(stats),
        "variants": stats[-4:],
    }


def _time_cuda_us(
    fn: Callable[[], Any],
    warmup: int,
    iters: int,
    *,
    flush_l2_mb: int = 0,
) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    if flush_l2_mb > 0:
        flush_buf = torch.empty(int(flush_l2_mb) * 1024 * 1024, dtype=torch.uint8, device="cuda")
        total_ms = 0.0
        ev_a = torch.cuda.Event(enable_timing=True)
        ev_b = torch.cuda.Event(enable_timing=True)
        for _ in range(max(1, iters)):
            flush_buf.zero_()
            torch.cuda.synchronize()
            ev_a.record()
            fn()
            ev_b.record()
            torch.cuda.synchronize()
            total_ms += ev_a.elapsed_time(ev_b)
        del flush_buf
        return (total_ms * 1000.0) / max(1, iters)

    ev_a = torch.cuda.Event(enable_timing=True)
    ev_b = torch.cuda.Event(enable_timing=True)
    ev_a.record()
    for _ in range(iters):
        fn()
    ev_b.record()
    torch.cuda.synchronize()
    return (ev_a.elapsed_time(ev_b) * 1000.0) / max(1, iters)


def profile_kernel_roofline(
    cache: Any,
    layer_idx: int,
    q: Any,
    *,
    k_one: Optional[Any] = None,
    v_one: Optional[Any] = None,
    use_quest: bool = False,
    budget_tokens: int = 2048,
    pin_sink: int = 1,
    pin_win: int = 1,
    peak_bw_gb_s: float = GB10_PEAK_BW_GB_S,
    cold_l2: bool = False,
    flush_l2_mb: int = 64,
    warmup: int = 5,
    iters: int = 30,
) -> Dict[str, Any]:
    """Measure component-level latency & effective GB10 unified-memory bandwidth (rootless)."""
    from . import triton_kernels

    seq_len = int(cache.seq_lens[layer_idx])
    ncu_info = probe_ncu_status()
    fl = int(flush_l2_mb) if cold_l2 else 0

    if hasattr(cache, "total_kv_and_meta_bytes"):
        layer_total_b = cache.total_kv_and_meta_bytes(seq_len) / max(1, cache.num_layers)
    else:
        layer_total_b = cache.allocated_kv_bytes(seq_len) / max(1, cache.num_layers)

    if use_quest and seq_len > budget_tokens:
        eff_frac = min(1.0, float(budget_tokens) / max(1, seq_len))
        num_pages = (seq_len + cache.page_size - 1) // cache.page_size
        bbox_bytes = cache.bh * num_pages * cache.head_dim * 2 * 2
        est_bytes_read = layer_total_b * eff_frac + bbox_bytes
    else:
        est_bytes_read = layer_total_b

    if use_quest:
        def _run_decode() -> Any:
            return cache.decode_minimal_pin_quest(
                layer_idx, q, budget_tokens=budget_tokens, pin_sink=pin_sink, pin_win=pin_win
            )
    else:
        def _run_decode() -> Any:
            return cache.decode_full(layer_idx, q)

    decode_us = _time_cuda_us(_run_decode, warmup=warmup, iters=iters, flush_l2_mb=fl)

    quest_topk_us: Optional[float] = None
    if use_quest and seq_len > budget_tokens:
        def _run_sel() -> Any:
            return cache.select_minimal_pin_pages(
                layer_idx, q, budget_tokens=budget_tokens, pin_sink=pin_sink, pin_win=pin_win
            )
        quest_topk_us = round(_time_cuda_us(_run_sel, warmup=warmup, iters=iters, flush_l2_mb=fl), 2)

    append_us: Optional[float] = None
    if k_one is not None and v_one is not None and seq_len + 1 < cache.max_seq_len:
        def _run_app() -> None:
            cache.seq_lens[layer_idx] = seq_len
            cache.append_decode_token(layer_idx, k_one, v_one)
        append_us = round(_time_cuda_us(_run_app, warmup=warmup, iters=iters, flush_l2_mb=fl), 2)
        cache.seq_lens[layer_idx] = seq_len

    achieved_gb_s = (est_bytes_read / 1e9) / max(1e-9, decode_us / 1e6)
    peak_pct = 100.0 * achieved_gb_s / max(1e-6, peak_bw_gb_s)

    triton_meta = {
        "stage1_v4": extract_triton_kernel_stats(triton_kernels.dualuse_v4_sink_g64_splitk_stage1),
        "stage1_v8": extract_triton_kernel_stats(triton_kernels.dualuse_v8_sink_splitk_stage1),
        "quest_pin": extract_triton_kernel_stats(triton_kernels.quest_score_and_pin_fused_kernel),
        "reduce": extract_triton_kernel_stats(triton_kernels.gqa_splitk_reduce),
    }

    return {
        "seq_len": seq_len,
        "batch_size": int(cache.batch_size),
        "page_size": int(cache.page_size),
        "cold_l2": bool(cold_l2),
        "use_quest": bool(use_quest),
        "budget_tokens": int(budget_tokens) if use_quest else seq_len,
        "decode_us": round(decode_us, 2),
        "quest_topk_us": quest_topk_us,
        "append_us": append_us,
        "est_layer_bytes_read": int(est_bytes_read),
        "achieved_gb_s": round(achieved_gb_s, 2),
        "peak_bw_gb_s": float(peak_bw_gb_s),
        "pct_of_peak_bw": round(peak_pct, 2),
        "ncu_status": ncu_info,
        "triton_kernels": triton_meta,
    }


def profile_block_table_roofline(
    bt_cache: Any,
    req_ids: Sequence[str],
    layer_idx: int,
    q_step: Any,
    *,
    use_quest: bool = False,
    budget_tokens: int = 2048,
    pin_sink: int = 1,
    pin_win: int = 1,
    peak_bw_gb_s: float = GB10_PEAK_BW_GB_S,
    cold_l2: bool = False,
    flush_l2_mb: int = 64,
    warmup: int = 5,
    iters: int = 25,
) -> Dict[str, Any]:
    """Roofline + `sm_121` SASS microscope for `PagedBlockTableQuantKVCache` ragged/CoW decode."""
    import torch

    from . import triton_kernels

    fl = int(flush_l2_mb) if cold_l2 else 0
    slens = [int(bt_cache._layer_seq_lens[layer_idx][r]) for r in req_ids]
    ps = int(bt_cache.page_size)
    bpp_layer = bt_cache.bytes_per_physical_block() / max(1, bt_cache.num_layers)
    hot_b_per_slot_layer = (2 if bt_cache.sink_bf16 else 1) * bt_cache.h_kv * 2 * ps * bt_cache.head_dim * 2
    bbox_b_per_page = bt_cache.h_kv * bt_cache.head_dim * 2 * 2

    # Estimate unique physical bytes actually read (accounts for CoW shared blocks!).
    seen_full_blocks: set = set()
    est_bytes = 0.0
    for rid, sl in zip(req_ids, slens):
        n_pages = (sl + ps - 1) // ps
        k_pages = max(1, (budget_tokens + ps - 1) // ps)
        eff_pages = min(n_pages, k_pages) if (use_quest and n_pages > k_pages) else n_pages
        if use_quest and n_pages > k_pages:
            # Quest scores all active pages' bbox metadata, reads KV payload for top-k pages.
            est_bytes += n_pages * bbox_b_per_page
            est_bytes += max(0, eff_pages - (2 if bt_cache.sink_bf16 else 1)) * bpp_layer
            est_bytes += hot_b_per_slot_layer
        else:
            bmap = bt_cache.slot_blocks[rid]
            for _lp, bid in bmap.items():
                if bid not in seen_full_blocks:
                    seen_full_blocks.add(bid)
                    est_bytes += bpp_layer
            est_bytes += hot_b_per_slot_layer

    # Stage prepared metadata once outside the timed loop so timing measures steady-state zero-H2D decode!
    if hasattr(bt_cache, "_step_meta_gpu") and hasattr(bt_cache, "_step_meta_cpu"):
        bsz = len(req_ids)
        slots_list = [bt_cache.req_to_slot[r] for r in req_ids]
        active_pages = [(sl + ps - 1) // ps for sl in slens]
        max_ap = max(active_pages)
        k_pages = max(1, (budget_tokens + ps - 1) // ps)
        eff_quest = bool(use_quest and max_ap > k_pages)
        nitems_list = [min(k_pages, ap) for ap in active_pages] if eff_quest else active_pages
        bt_cache._step_meta_cpu[0, :bsz] = torch.tensor(slots_list, dtype=torch.int32)
        bt_cache._step_meta_cpu[1, :bsz] = torch.tensor([max(0, sl - 1) for sl in slens], dtype=torch.int32)
        bt_cache._step_meta_cpu[2, :bsz] = torch.tensor(slens, dtype=torch.int32)
        bt_cache._step_meta_cpu[3, :bsz] = torch.tensor(nitems_list, dtype=torch.int32)
        bt_cache._step_meta_gpu[:, :bsz].copy_(bt_cache._step_meta_cpu[:, :bsz], non_blocking=False)
        bt_cache._prepared = {
            "req_ids": tuple(req_ids),
            "bsz": bsz,
            "slens_pre": tuple(max(0, sl - 1) for sl in slens),
            "slens_post": tuple(slens),
            "use_quest": bool(use_quest),
            "budget_tokens": int(budget_tokens),
            "max_ap": max_ap,
            "k_pages": k_pages,
            "eff_quest": eff_quest,
            "seal_slots_t": None,
            "seal_phys_ids": [],
        }

    def _run_decode() -> Any:
        return bt_cache.decode_batch(
            req_ids, layer_idx, q_step,
            use_quest=use_quest, budget_tokens=budget_tokens, pin_sink=pin_sink, pin_win=pin_win,
        )

    decode_us = _time_cuda_us(_run_decode, warmup=warmup, iters=iters, flush_l2_mb=fl)
    achieved_gb_s = (est_bytes / 1e9) / max(1e-9, decode_us / 1e6)
    peak_pct = 100.0 * achieved_gb_s / max(1e-6, peak_bw_gb_s)

    triton_meta: Dict[str, Any] = {
        "bt_stage1_v4": extract_triton_kernel_stats(triton_kernels.dualuse_v4_block_table_splitk_stage1),
        "bt_quest_pin": extract_triton_kernel_stats(triton_kernels.quest_block_table_score_and_pin_kernel),
        "reduce": extract_triton_kernel_stats(triton_kernels.gqa_splitk_reduce),
    }
    if hasattr(triton_kernels, "ragged_append_bf16_sink_tail_kernel"):
        triton_meta["ragged_append"] = extract_triton_kernel_stats(
            triton_kernels.ragged_append_bf16_sink_tail_kernel
        )
    if hasattr(triton_kernels, "dualuse_v4_block_table_causal_chunk_stage1"):
        triton_meta["bt_causal_chunk"] = extract_triton_kernel_stats(
            triton_kernels.dualuse_v4_block_table_causal_chunk_stage1
        )

    return {
        "batch_size": len(req_ids),
        "seq_lens": slens,
        "sum_logical_tokens": sum(slens),
        "page_size": ps,
        "cold_l2": bool(cold_l2),
        "use_quest": bool(use_quest),
        "budget_tokens": int(budget_tokens) if use_quest else max(slens),
        "decode_us": round(decode_us, 2),
        "est_unique_bytes_read": int(est_bytes),
        "achieved_gb_s": round(achieved_gb_s, 2),
        "peak_bw_gb_s": float(peak_bw_gb_s),
        "pct_of_peak_bw": round(peak_pct, 2),
        "ncu_status": probe_ncu_status(),
        "triton_kernels": triton_meta,
    }
