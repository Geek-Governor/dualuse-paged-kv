"""Automated full-shape & pathological-value boundary GPU fuzzer for gb10_paged_kv.

Tests:
  - page_size in (16, 32)
  - (k_bits, v_bits) in [(4, 4), (8, 4), (8, 8)]
  - sink_bf16 in (False, True)
  - batch_size in (1, 2, 4)
  - edge sequence lengths: 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257
  - incremental cross-page append_decode_token (+1, +17, +33 tokens)
  - pathological distributions: zeros, constant, extreme outliers (+-50), tiny (1e-4), NaN-poisoned tail/sink
"""
from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Tuple

import torch

from .cache import DualUseQuantPagedKVCache, StaticPagedKVCache


def _ref_fp32_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    h_q, h_kv, d = q.shape[1], k.shape[1], q.shape[-1]
    g = h_q // h_kv
    kr = k.repeat_interleave(g, dim=1).float()
    vr = v.repeat_interleave(g, dim=1).float()
    logits = torch.matmul(q.float(), kr.transpose(-2, -1)) / math.sqrt(d)
    return torch.matmul(torch.softmax(logits, dim=-1), vr)


def _make_kv(dist: str, shape: Tuple[int, int, int, int], device: str = "cuda") -> Tuple[torch.Tensor, torch.Tensor]:
    if dist == "normal":
        return (
            torch.randn(shape, device=device, dtype=torch.bfloat16),
            torch.randn(shape, device=device, dtype=torch.bfloat16),
        )
    if dist == "zeros":
        return (
            torch.zeros(shape, device=device, dtype=torch.bfloat16),
            torch.zeros(shape, device=device, dtype=torch.bfloat16),
        )
    if dist == "constant":
        return (
            torch.full(shape, 3.14, device=device, dtype=torch.bfloat16),
            torch.full(shape, -2.71, device=device, dtype=torch.bfloat16),
        )
    if dist == "tiny":
        return (
            (torch.randn(shape, device=device, dtype=torch.bfloat16) * 1e-4).to(torch.bfloat16),
            (torch.randn(shape, device=device, dtype=torch.bfloat16) * 1e-4).to(torch.bfloat16),
        )
    if dist == "outliers":
        k = torch.randn(shape, device=device, dtype=torch.bfloat16)
        v = torch.randn(shape, device=device, dtype=torch.bfloat16)
        # Inject +-50 outliers on a few channels/positions.
        k[:, :, ::7, 0] = 50.0
        k[:, :, 0, -1] = -50.0
        v[:, :, ::5, 3] = 45.0
        v[:, :, -1, 7] = -45.0
        return k, v
    raise ValueError(f"Unknown dist: {dist}")


def run_fuzz_suite(*, quick: bool = False) -> Dict[str, Any]:
    torch.manual_seed(20261225)
    t0 = time.monotonic()
    h_q, h_kv, dim = 28, 4, 128

    page_sizes = (16, 32)
    bit_modes = ((4, 4), (8, 4), (8, 8))
    sink_modes = (False, True)
    batch_sizes = (1, 4) if quick else (1, 2, 4)
    edge_lengths = (1, 15, 16, 17, 31, 32, 33, 65, 257) if quick else (1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257)
    dists = ("normal", "zeros", "constant", "tiny", "outliers")

    passed = 0
    failures: List[Dict[str, Any]] = []
    max_err_seen = 0.0

    # 1) BF16 StaticPagedKVCache edge lengths + NaN tail poisoning
    for ps in page_sizes:
        for bsz in batch_sizes:
            for L in (1, 2, ps - 1, ps, ps + 1, 2 * ps + 1, 257):
                q = torch.randn((bsz, h_q, 1, dim), device="cuda", dtype=torch.bfloat16)
                k, v = _make_kv("normal", (bsz, h_kv, L, dim))
                cb = StaticPagedKVCache(1, h_q, h_kv, dim, page_size=ps, max_seq_len=L + 64, batch_size=bsz, full_num_splits=8)
                cb.k_pages[0].fill_(float("nan"))
                cb.v_pages[0].fill_(float("nan"))
                cb.append_prefill(0, k, v)
                out = cb.decode_full(0, q).float()
                ref = _ref_fp32_attn(q, k, v)
                err = float((out - ref).abs().max().item())
                ok = (not torch.isnan(out).any().item()) and (not torch.isinf(out).any().item()) and err < 2.5e-2
                if ok:
                    passed += 1
                    max_err_seen = max(max_err_seen, err)
                else:
                    failures.append({"kind": "bf16_edge", "ps": ps, "B": bsz, "L": L, "err": err})
                del cb

    # 2) DualUse quant edge lengths (normal distribution) across all combos
    for ps in page_sizes:
        for kb, vb in bit_modes:
            vg64 = (vb == 4)
            for sink in sink_modes:
                for bsz in batch_sizes:
                    for L in edge_lengths:
                        q = torch.randn((bsz, h_q, 1, dim), device="cuda", dtype=torch.bfloat16)
                        k, v = _make_kv("normal", (bsz, h_kv, L, dim))
                        cq = DualUseQuantPagedKVCache(
                            1, h_q, h_kv, dim, page_size=ps, max_seq_len=L + 96, batch_size=bsz,
                            k_bits=kb, v_bits=vb, sink_bf16=sink, v_group64=vg64, full_num_splits=8,
                        )
                        cq.tail_k[0].fill_(float("nan"))
                        cq.tail_v[0].fill_(float("nan"))
                        if sink:
                            cq.sink_k[0].fill_(float("nan"))
                            cq.sink_v[0].fill_(float("nan"))
                        cq.append_prefill(0, k, v)
                        kd, vd = cq.dequantize_full_fp32(0)
                        out_f = cq.decode_full(0, q).float()
                        ref = _ref_fp32_attn(q, kd, vd)
                        err_f = float((out_f - ref).abs().max().item())
                        bad = bool(torch.isnan(out_f).any().item() or torch.isinf(out_f).any().item())
                        if (not bad) and err_f < 2.5e-2:
                            passed += 1
                            max_err_seen = max(max_err_seen, err_f)
                        else:
                            failures.append({"kind": "quant_edge", "ps": ps, "kb": kb, "vb": vb, "sink": sink, "B": bsz, "L": L, "err": err_f, "nan_inf": bad})
                        # Exercise minimal-pin Quest when length > small budget
                        if L >= 65:
                            out_q = cq.decode_minimal_pin_quest(0, q, budget_tokens=64, pin_sink=1, pin_win=1).float()
                            bad_q = bool(torch.isnan(out_q).any().item() or torch.isinf(out_q).any().item())
                            if not bad_q:
                                passed += 1
                            else:
                                failures.append({"kind": "quest_nan", "ps": ps, "kb": kb, "vb": vb, "sink": sink, "B": bsz, "L": L})
                        del cq

    # 3) Pathological value distributions + cross-page incremental append (+1, +17, +33)
    for ps in page_sizes:
        for kb, vb in ((4, 4), (8, 4)):
            for dist in dists:
                L = ps - 1
                q = torch.randn((2, h_q, 1, dim), device="cuda", dtype=torch.bfloat16)
                k, v = _make_kv(dist, (2, h_kv, L, dim))
                cq = DualUseQuantPagedKVCache(
                    1, h_q, h_kv, dim, page_size=ps, max_seq_len=L + 96, batch_size=2,
                    k_bits=kb, v_bits=vb, sink_bf16=True, v_group64=(vb == 4), full_num_splits=8,
                )
                cq.tail_k[0].fill_(float("nan"))
                cq.tail_v[0].fill_(float("nan"))
                cq.append_prefill(0, k, v)
                for step_add in (1, 17, 33):
                    ke, ve = _make_kv(dist, (2, h_kv, step_add, dim))
                    for i in range(step_add):
                        cq.append_decode_token(0, ke[:, :, i : i + 1], ve[:, :, i : i + 1])
                    kd, vd = cq.dequantize_full_fp32(0)
                    out = cq.decode_full(0, q).float()
                    ref = _ref_fp32_attn(q, kd, vd)
                    err = float((out - ref).abs().max().item())
                    bad = bool(torch.isnan(out).any().item() or torch.isinf(out).any().item())
                    err_chk = (err / max(1.0, float(ref.abs().max().item()))) if dist == "outliers" else err
                    tol = 2.5e-2
                    if (not bad) and err_chk < tol:
                        passed += 1
                        max_err_seen = max(max_err_seen, err_chk)
                    else:
                        failures.append({"kind": "pathological_inc", "dist": dist, "ps": ps, "kb": kb, "add": step_add, "err": err, "err_chk": err_chk, "nan_inf": bad})
                del cq

    wall_s = round(time.monotonic() - t0, 2)
    return {
        "ok": len(failures) == 0,
        "total_checks": passed + len(failures),
        "passed": passed,
        "failed": len(failures),
        "max_err_seen": round(max_err_seen, 6),
        "wall_s": wall_s,
        "failures": failures[:20],
    }


def main() -> None:
    rep = run_fuzz_suite(quick=False)
    print(json.dumps(rep, indent=2))
    if not rep["ok"]:
        raise SystemExit(1)
    print("ALL_BOUNDARY_AND_PATHOLOGICAL_FUZZ_CHECKS_PASSED")


if __name__ == "__main__":
    main()
