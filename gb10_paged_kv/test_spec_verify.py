"""Phase 17 Step 2 Verification Suite for `dualuse_spec_verify` CUDA kernel:
  1) Differential accuracy vs exact FP32 causal reference across
     q_len in {1,4,8,16,32}, G in {4,7,16}, prefix L in {0,17,32,65,256,513}.
  2) +/-200 outlier-channel zero-sync OZAKI_Q auto-switch test.
  3) 5,000-step stateful speculative rollback fuzzer (prefill / verify / accept[0..q] / free).
"""
from __future__ import annotations

import math
import os
import random
import sys
import time
from typing import Dict, List, Optional

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from gb10_paged_kv.block_table_cache import PagedBlockTableQuantKVCache
from gb10_paged_kv.cuda_spec_verify_backend import (
    commit_spec_accepted,
    dualuse_spec_verify_forward,
    load_spec_verify_lib,
)


@torch.no_grad()
def ref_spec_verify_fp32(
    q_spec: torch.Tensor,
    k_prefix: Optional[torch.Tensor],
    v_prefix: Optional[torch.Tensor],
    k_spec: torch.Tensor,
    v_spec: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 causal reference: prefix [B, L, H_kv, D] + draft [B, q_len, H_kv, D]."""
    bsz, q_len, h_q, d = q_spec.shape
    h_kv = k_spec.shape[2]
    g = h_q // h_kv
    scale = 1.0 / math.sqrt(d)

    if k_prefix is not None and k_prefix.shape[1] > 0:
        kf = torch.cat([k_prefix.float(), k_spec.float()], dim=1)
        vf = torch.cat([v_prefix.float(), v_spec.float()], dim=1)
        l_pre = k_prefix.shape[1]
    else:
        kf = k_spec.float()
        vf = v_spec.float()
        l_pre = 0
    l_tot = l_pre + q_len
    qf = q_spec.float()
    if g > 1:
        kf = kf.unsqueeze(3).expand(bsz, l_tot, h_kv, g, d).reshape(bsz, l_tot, h_q, d)
        vf = vf.unsqueeze(3).expand(bsz, l_tot, h_kv, g, d).reshape(bsz, l_tot, h_q, d)
    scores = torch.einsum("bqhd,bkhd->bhqk", qf, kf) * scale
    q_pos = torch.arange(l_pre, l_tot, device=q_spec.device).unsqueeze(1)
    k_pos = torch.arange(l_tot, device=q_spec.device).unsqueeze(0)
    scores = scores.masked_fill((k_pos > q_pos).unsqueeze(0).unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("bhqk,bkhd->bqhd", probs, vf)


def _err(got: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, bool]:
    g = got.float()
    r = ref.float()
    bad = bool(torch.isnan(g).any().item() or torch.isinf(g).any().item())
    if bad:
        return float("nan"), float("nan"), True
    diff = g - r
    return float(diff.abs().max().item()), float((diff.norm() / (r.norm() + 1e-12)).item()), False


@torch.no_grad()
def test_differential_accuracy() -> None:
    print("=== Test 1: Differential Accuracy vs FP32 Causal Reference ===", flush=True)
    torch.manual_seed(123)
    arch_cases = [(32, 2, 16), (28, 4, 7), (32, 8, 4)]  # Muse-Glimmer G=16, Qwen7B G=7, Llama8B G=4
    q_lens = [1, 4, 8, 16, 32]
    prefix_lens = [0, 17, 32, 65, 256, 513]

    worst_sink_tail = 0.0
    worst_quant = 0.0
    count = 0
    for h_q, h_kv, g in arch_cases:
        for L in prefix_lens:
            for q_len in q_lens:
                if g != 16 and not (L in (0, 65, 256) and q_len in (4, 16)):
                    continue
                bsz = 2 if L <= 256 else 1
                ps = 32
                n_pages = (L + 64 + ps - 1) // ps + 2
                bt = PagedBlockTableQuantKVCache(
                    1, h_q, h_kv, 128, num_blocks=bsz * n_pages + 8, max_num_seqs=4,
                    max_blocks_per_seq=n_pages, page_size=ps, k_bits=4,
                    sink_bf16=True, v_group64=True, ozaki_q="auto", device="cuda",
                )
                k_pre_list, v_pre_list, rids = [], [], []
                for b in range(bsz):
                    rid = f"r{b}"
                    rids.append(rid)
                    if L > 0:
                        k_b = torch.randn((1, h_kv, L, 128), device="cuda", dtype=torch.bfloat16)
                        v_b = torch.randn((1, h_kv, L, 128), device="cuda", dtype=torch.bfloat16)
                        bt.prefill_request(rid, 0, k_b, v_b)
                        k_pre_list.append(k_b.transpose(1, 2))
                        v_pre_list.append(v_b.transpose(1, 2))
                    else:
                        bt.allocate_request(rid) if hasattr(bt, "allocate_request") else bt.prefill_request(
                            rid, 0,
                            torch.empty((1, h_kv, 0, 128), device="cuda", dtype=torch.bfloat16),
                            torch.empty((1, h_kv, 0, 128), device="cuda", dtype=torch.bfloat16),
                        )
                        k_pre_list.append(torch.empty((1, 0, h_kv, 128), device="cuda", dtype=torch.bfloat16))
                        v_pre_list.append(torch.empty((1, 0, h_kv, 128), device="cuda", dtype=torch.bfloat16))

                k_pre = torch.cat(k_pre_list, dim=0)
                v_pre = torch.cat(v_pre_list, dim=0)
                q_spec = torch.randn((bsz, q_len, h_q, 128), device="cuda", dtype=torch.bfloat16)
                k_spec = torch.randn((bsz, q_len, h_kv, 128), device="cuda", dtype=torch.bfloat16)
                v_spec = torch.randn((bsz, q_len, h_kv, 128), device="cuda", dtype=torch.bfloat16)

                out = dualuse_spec_verify_forward(bt, rids, 0, q_spec, k_spec, v_spec, ozaki_q="auto")
                ref = ref_spec_verify_fp32(q_spec, k_pre, v_pre, k_spec, v_spec)
                max_abs, rel_l2, bad = _err(out, ref)
                assert not bad, f"NaN/Inf at G={g} L={L} q={q_len}"
                if L <= 64:
                    worst_sink_tail = max(worst_sink_tail, rel_l2)
                    assert rel_l2 < 0.015, f"sink/tail err too high: {rel_l2} at G={g} L={L} q={q_len}"
                else:
                    worst_quant = max(worst_quant, rel_l2)
                    assert rel_l2 < 0.14, f"quant err too high: {rel_l2} at G={g} L={L} q={q_len}"
                    # At q_len=1, assert parity against production `dualuse_wpg` decode_batch!
                    if q_len == 1 and g == 16:
                        out_ex = dualuse_spec_verify_forward(bt, rids, 0, q_spec, k_spec, v_spec, ozaki_q="exact")
                        for b, rid in enumerate(rids):
                            bt.extend_request(
                                rid, 0,
                                k_spec[b:b + 1].transpose(1, 2).contiguous(),
                                v_spec[b:b + 1].transpose(1, 2).contiguous(),
                            )
                        bt.prepare_decode_step(rids, use_quest=False)
                        out_wpg = bt.decode_batch(rids, 0, q_spec.transpose(1, 2).contiguous(), use_quest=False).transpose(1, 2)
                        _, rel_p, bad_p = _err(out, out_wpg)
                        assert not bad_p and rel_p < 0.05, f"auto(FP8 TC) parity vs dualuse_wpg failed: {rel_p} at L={L}"
                        _, rel_ex, bad_ex = _err(out_ex, out_wpg)
                        assert not bad_ex and rel_ex < 5e-3, f"exact(BF16 TC) parity vs dualuse_wpg failed: {rel_ex} at L={L}"
                count += 1
    print(f"  PASS {count} shapes | worst sink/tail rel_l2={worst_sink_tail:.6f} | worst quant INT4 rel_l2={worst_quant:.6f}", flush=True)


@torch.no_grad()
def test_ozaki_outlier_autoswitch() -> None:
    print("=== Test 2: +/-200 Outlier Channels & Zero-Sync OZAKI_Q Auto-Switch ===", flush=True)
    torch.manual_seed(77)
    bsz, L, q_len, h_q, h_kv, d = 2, 256, 16, 32, 2, 128

    # Part A: Realistic LLM DC-shifted outlier channels (+/-200 bias + normal variance)
    bt_dc = PagedBlockTableQuantKVCache(
        1, h_q, h_kv, d, num_blocks=64, max_num_seqs=4, max_blocks_per_seq=24,
        page_size=32, k_bits=4, sink_bf16=True, v_group64=True, ozaki_q="auto", device="cuda",
    )
    k_list, v_list, rids = [], [], []
    for b in range(bsz):
        rid = f"dc{b}"
        rids.append(rid)
        k_b = torch.randn((1, h_kv, L, d), device="cuda", dtype=torch.bfloat16)
        v_b = torch.randn((1, h_kv, L, d), device="cuda", dtype=torch.bfloat16)
        k_b[:, :, :, 3] += 200.0
        k_b[:, :, :, 71] -= 200.0
        bt_dc.prefill_request(rid, 0, k_b, v_b)
        k_list.append(k_b.transpose(1, 2))
        v_list.append(v_b.transpose(1, 2))
    q_spec = torch.randn((bsz, q_len, h_q, d), device="cuda", dtype=torch.bfloat16)
    k_spec = torch.randn((bsz, q_len, h_kv, d), device="cuda", dtype=torch.bfloat16)
    v_spec = torch.randn((bsz, q_len, h_kv, d), device="cuda", dtype=torch.bfloat16)
    ref_dc = ref_spec_verify_fp32(q_spec, torch.cat(k_list, 0), torch.cat(v_list, 0), k_spec, v_spec)
    out_dc = dualuse_spec_verify_forward(bt_dc, rids, 0, q_spec, k_spec, v_spec, ozaki_q="auto")
    max_dc, rel_dc, bad_dc = _err(out_dc, ref_dc)
    print(f"  DC +/-200      | flag={int(bt_dc.ozaki_flags_gpu[0].item())} | max_abs={max_dc:.6f} rel_l2={rel_dc:.6f} (vs Baseline0 FP8 0.037046)", flush=True)
    assert not bad_dc and rel_dc < 0.035, f"DC outlier error too high: {rel_dc}"

    # Part B: Extreme alternating +/-200 spike channels (triggers zero-sync ozaki_flag=1 -> exact FP32 kernel)
    bt = PagedBlockTableQuantKVCache(
        1, h_q, h_kv, d, num_blocks=64, max_num_seqs=4, max_blocks_per_seq=24,
        page_size=32, k_bits=4, sink_bf16=True, v_group64=True, ozaki_q="auto", device="cuda",
    )
    k_list, v_list, rids = [], [], []
    for b in range(bsz):
        rid = f"o{b}"
        rids.append(rid)
        k_b = torch.randn((1, h_kv, L, d), device="cuda", dtype=torch.bfloat16)
        v_b = torch.randn((1, h_kv, L, d), device="cuda", dtype=torch.bfloat16)
        signs = torch.where(torch.randint(0, 2, (1, h_kv, L, 2), device="cuda") == 0, -200.0, 200.0).to(torch.bfloat16)
        k_b[:, :, :, 3] = signs[:, :, :, 0]
        k_b[:, :, :, 71] = signs[:, :, :, 1]
        bt.prefill_request(rid, 0, k_b, v_b)
        k_list.append(k_b.transpose(1, 2))
        v_list.append(v_b.transpose(1, 2))
    flag_val = int(bt.ozaki_flags_gpu[0].item())
    out_auto = dualuse_spec_verify_forward(bt, rids, 0, q_spec, k_spec, v_spec, ozaki_q="auto")
    out_exact = dualuse_spec_verify_forward(bt, rids, 0, q_spec, k_spec, v_spec, ozaki_q="exact")
    _, rel_ae, bad_ae = _err(out_auto, out_exact)
    print(f"  Alt +/-200     | flag={flag_val} | auto-vs-exact rel_l2={rel_ae:.6f}", flush=True)
    assert flag_val == 1, f"Expected ozaki_flag==1 on alternating +/-200 spikes, got {flag_val}"
    assert not bad_ae and rel_ae < 1e-4, f"auto did not dispatch to exact FP32 kernel: {rel_ae}"
    print("  PASS DC outlier beats FP8 & zero-sync OZAKI_Q auto-switch verified!", flush=True)


@torch.no_grad()
def test_stateful_rollback_fuzzer(steps: int = 5000) -> None:
    print(f"=== Test 3: {steps}-Step Stateful Speculative Rollback Fuzzer ===", flush=True)
    rng = random.Random(20261227)
    torch.manual_seed(20261227)
    h_q, h_kv, d, ps = 32, 2, 128, 32
    max_seqs = 8
    max_pages = 24
    bt = PagedBlockTableQuantKVCache(
        1, h_q, h_kv, d, num_blocks=max_seqs * max_pages, max_num_seqs=max_seqs,
        max_blocks_per_seq=max_pages, page_size=ps, k_bits=4,
        sink_bf16=True, v_group64=True, ozaki_q="auto", device="cuda",
    )
    gt_k: Dict[str, torch.Tensor] = {}
    gt_v: Dict[str, torch.Tensor] = {}
    next_id = 0
    verified_checks = 0
    full_rejects = 0
    full_accepts = 0

    for st in range(1, steps + 1):
        op = rng.choices(["prefill", "spec_commit", "free"], weights=[2, 6, 1])[0]
        live = list(gt_k.keys())

        if (op == "prefill" or not live) and len(live) < max_seqs:
            rid = f"f{next_id}"
            next_id += 1
            L = rng.choice([1, 15, 31, 32, 33, 64, 95])
            k_b = torch.randn((1, h_kv, L, d), device="cuda", dtype=torch.bfloat16)
            v_b = torch.randn((1, h_kv, L, d), device="cuda", dtype=torch.bfloat16)
            bt.prefill_request(rid, 0, k_b, v_b)
            gt_k[rid] = k_b.transpose(1, 2).contiguous()  # [1, L, H_kv, D]
            gt_v[rid] = v_b.transpose(1, 2).contiguous()
            assert bt._layer_seq_lens[0][rid] == L
        elif op == "free" and live:
            rid = rng.choice(live)
            bt.free_request(rid)
            del gt_k[rid], gt_v[rid]
        elif live:
            # Pick 1..min(4, len(live)) requests with room for q_len
            q_len = rng.choice([1, 4, 8, 16])
            elig = [r for r in live if gt_k[r].shape[1] + q_len <= (max_pages - 2) * ps]
            if not elig:
                rid = rng.choice(live)
                bt.free_request(rid)
                del gt_k[rid], gt_v[rid]
                continue
            rids = rng.sample(elig, k=min(len(elig), rng.randint(1, 3)))
            bsz = len(rids)
            q_spec = torch.randn((bsz, q_len, h_q, d), device="cuda", dtype=torch.bfloat16)
            k_spec = torch.randn((bsz, q_len, h_kv, d), device="cuda", dtype=torch.bfloat16)
            v_spec = torch.randn((bsz, q_len, h_kv, d), device="cuda", dtype=torch.bfloat16)

            out = dualuse_spec_verify_forward(bt, rids, 0, q_spec, k_spec, v_spec, ozaki_q="auto")

            # Verify output vs FP32 GT periodically (and every time L<=64 checks exact BF16 tail)
            if st % 100 == 0 or st <= 20:
                for bi, rid in enumerate(rids):
                    ref_b = ref_spec_verify_fp32(
                        q_spec[bi:bi + 1], gt_k[rid], gt_v[rid],
                        k_spec[bi:bi + 1], v_spec[bi:bi + 1],
                    )
                    _, rel, bad = _err(out[bi:bi + 1], ref_b)
                    assert not bad, f"step {st} req {rid}: NaN/Inf"
                    tol = 0.015 if gt_k[rid].shape[1] < 64 else 0.14
                    assert rel < tol, f"step {st} req {rid} L={gt_k[rid].shape[1]} q={q_len}: rel_l2={rel} >= {tol}"
                    verified_checks += 1

            # Commit random accepted length a in [0..q_len]
            acc_lens = []
            for bi, rid in enumerate(rids):
                a = rng.choices([0, q_len, rng.randint(0, q_len)], weights=[2, 2, 6])[0]
                if a == 0:
                    full_rejects += 1
                elif a == q_len:
                    full_accepts += 1
                acc_lens.append(a)
                if a > 0:
                    gt_k[rid] = torch.cat([gt_k[rid], k_spec[bi:bi + 1, :a]], dim=1)
                    gt_v[rid] = torch.cat([gt_v[rid], v_spec[bi:bi + 1, :a]], dim=1)
            commit_spec_accepted(bt, rids, 0, k_spec, v_spec, acc_lens)
            for rid in rids:
                assert bt._layer_seq_lens[0][rid] == gt_k[rid].shape[1], (
                    f"seq_len mismatch step {st} req {rid}: {bt._layer_seq_lens[0][rid]} vs {gt_k[rid].shape[1]}"
                )

    print(
        f"  PASS {steps}/{steps} steps | differential_checks={verified_checks} "
        f"| full_rejects={full_rejects} | full_accepts={full_accepts}",
        flush=True,
    )


def main() -> None:
    t0 = time.time()
    print(f"[spec_verify_test] compiling/loading on {torch.cuda.get_device_name(0)}...", flush=True)
    load_spec_verify_lib(force_rebuild=True)
    test_differential_accuracy()
    test_ozaki_outlier_autoswitch()
    test_stateful_rollback_fuzzer(5000)
    print(f"ALL PHASE 17 STEP 2 TESTS PASSED in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
