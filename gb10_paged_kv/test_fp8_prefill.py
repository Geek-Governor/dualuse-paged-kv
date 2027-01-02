#!/usr/bin/env python3
"""Unit & parity verification suite for gb10_paged_kv v0.9.0 fp8_prefill."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

WS = Path(__file__).resolve().parents[1]
if str(WS) not in sys.path:
    sys.path.insert(0, str(WS))

from gb10_paged_kv import (
    O1ChunkedFP8PagedPrefill,
    __version__,
    gather_widen_fp8_to_bf16,
    load_fp8_prefill_lib,
    merge_state_fp32_log2,
)


def _rand_perm(pool_pages: int, n: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randperm(pool_pages, generator=g, device="cuda", dtype=torch.int32)[:n].contiguous()


def _metrics(ref: torch.Tensor, out: torch.Tensor):
    r, o = ref.float(), out.float()
    max_abs = float((o - r).abs().max().item())
    rel_l2 = float(torch.linalg.norm((o - r).reshape(-1)) / torch.linalg.norm(r.reshape(-1)).clamp_min(1e-12))
    cos = float(torch.nn.functional.cosine_similarity(o.reshape(1, -1), r.reshape(1, -1)).item())
    return max_abs, rel_l2, cos, bool(torch.equal(ref, out))


def main() -> int:
    import flashinfer

    assert __version__ == "0.9.1", f"Unexpected version: {__version__}"
    _, spill = load_fp8_prefill_lib(force_rebuild=True)
    assert spill["stores"] == 0 and spill["loads"] == 0, f"Register spill: {spill}"
    print(f"[PASS] version=0.9.1, ptxas_spill={spill}", flush=True)

    # 1. Bitwise exactness of fused gather_widen_fp8_to_bf16
    kp = (torch.randn((256, 4, 16, 256), dtype=torch.bfloat16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    vp = (torch.randn((256, 4, 16, 256), dtype=torch.bfloat16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    idx = _rand_perm(256, 128, 7)
    ko = torch.empty((128, 4, 16, 256), dtype=torch.bfloat16, device="cuda")
    vo = torch.empty_like(ko)
    gather_widen_fp8_to_bf16(kp, vp, idx, ko, vo, 1.125, 0.875)
    assert torch.equal(ko, (kp[idx.long()].float() * 1.125).to(torch.bfloat16))
    assert torch.equal(vo, (vp[idx.long()].float() * 0.875).to(torch.bfloat16))
    print("[PASS] gather_widen_fp8_to_bf16 bitwise exact", flush=True)

    # 2. Fused merge_state_fp32_log2 exactness (with -inf rows)
    o_acc = torch.randn((128, 24, 256), dtype=torch.float32, device="cuda") * 0.2
    la = torch.randn((128, 24), dtype=torch.float32, device="cuda") + 2.0
    o_new = torch.randn((128, 24, 256), dtype=torch.bfloat16, device="cuda") * 0.2
    ln = torch.randn((128, 24), dtype=torch.float32, device="cuda") + 1.5
    la[0, 0] = float("-inf")
    ln[1, 1] = float("-inf")
    m = torch.maximum(la, ln)
    wa = torch.where(torch.isneginf(la), torch.zeros_like(m), torch.exp2(la - m))
    wn = torch.where(torch.isneginf(ln), torch.zeros_like(m), torch.exp2(ln - m))
    den = (wa + wn).clamp_min(1e-30)
    o_ref = (o_acc * wa.unsqueeze(-1) + o_new.float() * wn.unsqueeze(-1)) / den.unsqueeze(-1)
    l_ref = m + torch.log2(den)
    merge_state_fp32_log2(o_acc, la, o_new, ln)
    assert float((o_ref - o_acc).abs().max().item()) < 1e-5
    assert float((l_ref - la).abs().max().item()) < 1e-5
    print("[PASS] merge_state_fp32_log2 exact (<1e-5)", flush=True)

    # 2b. Reject strided merge buffers & non-contiguous inner pages (CodeRabbit v0.9.0 fixes)
    base_acc = torch.randn((128, 24, 512), dtype=torch.float32, device="cuda")
    try:
        merge_state_fp32_log2(base_acc[..., ::2], la, o_new, ln)
        raise AssertionError("Expected ValueError for strided o_acc_f32")
    except ValueError:
        pass
    try:
        gather_widen_fp8_to_bf16(kp[..., ::2], vp[..., ::2], idx, ko[..., ::2], vo[..., ::2], 1.125, 0.875)
        raise AssertionError("Expected ValueError for non-contiguous inner pages")
    except ValueError:
        pass
    print("[PASS] strided merge buffers and inner-page views rejected cleanly", flush=True)

    # 2c. Interleaved [P, 2, H, N, D] KV cache view support (stride(0) == 2 * page_elems, zero full copy!)
    inter = (torch.randn((256, 2, 4, 16, 256), dtype=torch.bfloat16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    k_iv = inter[:, 0]
    v_iv = inter[:, 1]
    assert k_iv.stride(0) == 2 * k_iv[0].numel() and not k_iv.is_contiguous()
    gather_widen_fp8_to_bf16(k_iv, v_iv, idx, ko, vo, 1.125, 0.875)
    assert torch.equal(ko, (k_iv[idx.long()].float() * 1.125).to(torch.bfloat16))
    assert torch.equal(vo, (v_iv[idx.long()].float() * 0.875).to(torch.bfloat16))
    print("[PASS] interleaved [P, 2, H, N, D] gather_widen bitwise exact", flush=True)
    del base_acc, inter, k_iv, v_iv

    # 3. End-to-end edge cases: HND, NHD, non-divisible, q_gt_chunk, ragged B=4
    ws = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    cases = [
        ("HND_non_div_37003", "HND", [(37003, 4096)]),
        ("HND_q_gt_chunk_20480", "HND", [(24576, 20480)]),
        ("HND_ragged_b4", "HND", [(12003, 512), (35011, 1024), (37005, 2048), (19000, 1)]),
        ("NHD_non_div_35011", "NHD", [(35011, 4096)]),
    ]
    for name, layout, specs in cases:
        tot_p = sum((kv + 15) // 16 for kv, _ in specs)
        pool_n = tot_p + 64
        shape = (pool_n, 4, 16, 256) if layout == "HND" else (pool_n, 16, 4, 256)
        kf = (torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        vf = (torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        perm = _rand_perm(pool_n, tot_p, 11 + tot_p)
        qo_l, kv_l, last_l = [0], [0], []
        for kv, ql in specs:
            npr = (kv + 15) // 16
            qo_l.append(qo_l[-1] + ql)
            kv_l.append(kv_l[-1] + npr)
            last_l.append(kv - (npr - 1) * 16)
        qo_i = torch.tensor(qo_l, dtype=torch.int32, device="cuda")
        kv_i = torch.tensor(kv_l, dtype=torch.int32, device="cuda")
        last_i = torch.tensor(last_l, dtype=torch.int32, device="cuda")
        q = torch.randn((qo_l[-1], 24, 256), dtype=torch.bfloat16, device="cuda") * 0.5

        kb = (kf.float() * 1.125).to(torch.bfloat16).contiguous()
        vb = (vf.float() * 0.875).to(torch.bfloat16).contiguous()
        wr = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, layout, backend="fa2")
        wr.plan(qo_i, kv_i, perm, last_i, 24, 4, 256, 16, causal=True, sm_scale=1.0/16.0,
                q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16, o_data_type=torch.bfloat16)
        ref = torch.empty_like(q)
        wr.run(q, (kb, vb), out=ref)
        del kb, vb

        for f32 in (False, True):
            r = O1ChunkedFP8PagedPrefill(
                num_qo_heads=24, num_kv_heads=4, head_dim=256, page_size=16,
                chunk_kv=16384, kv_layout=layout, fp32_accum=f32,
            )
            out = r.run_batch(q, kf, vf, qo_i, kv_i, perm, last_i, k_scale=1.125, v_scale=0.875, sm_scale=1.0/16.0)
            mx, rl2, cos, _ = _metrics(ref, out)
            assert cos >= 0.9999 and mx <= 5e-4, f"{name} f32={f32} failed: max={mx} rel_l2={rl2} cos={cos}"
            print(f"[PASS] {name:22s} f32={str(f32):5s} | max={mx:.2e} rel_l2={rl2:.2e} cos={cos:.6f}", flush=True)
            del r, out
        del kf, vf, q, ref
        torch.cuda.empty_cache()

    print("[PASS] ALL test_fp8_prefill checks passed!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
