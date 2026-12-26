"""Automated multi-batch (B=1, 4) x multi-architecture GPU unit tests for gb10_paged_kv."""

from __future__ import annotations

import math
import torch

from gb10_paged_kv import (
    ContinuousBatchSession,
    DualUseQuantPagedKVCache,
    PagedBlockTableQuantKVCache,
    StaticPagedKVCache,
)


def _ref_fp32_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    h_q, h_kv, d = q.shape[1], k.shape[1], q.shape[-1]
    g = h_q // h_kv
    kr = k.repeat_interleave(g, dim=1).float()
    vr = v.repeat_interleave(g, dim=1).float()
    logits = torch.matmul(q.float(), kr.transpose(-2, -1)) / math.sqrt(d)
    return torch.matmul(torch.softmax(logits, dim=-1), vr)


def _check_topk_ref(q: torch.Tensor, kd: torch.Tensor, vd: torch.Tensor, out_t: torch.Tensor, top_ids: torch.Tensor, seq_len: int, page_size: int = 16) -> float:
    bsz, h_q, _, dim = q.shape
    h_kv = kd.shape[1]
    g = h_q // h_kv
    max_err = 0.0
    for b in range(bsz):
        for h in range(h_kv):
            bh = b * h_kv + h
            toks = [p * page_size + o for p in top_ids[bh].tolist() for o in range(page_size) if p * page_size + o < seq_len]
            it = torch.tensor(toks, device="cuda", dtype=torch.long)
            qh = q[b : b + 1, h * g : (h + 1) * g].float()
            kh = kd[b : b + 1, h : h + 1, it].repeat_interleave(g, dim=1)
            vh = vd[b : b + 1, h : h + 1, it].repeat_interleave(g, dim=1)
            rh = torch.matmul(torch.softmax(torch.matmul(qh, kh.transpose(-2, -1)) / math.sqrt(dim), dim=-1), vh)
            max_err = max(max_err, (out_t[b : b + 1, h * g : (h + 1) * g].float() - rh).abs().max().item())
    return max_err


def run_all_tests() -> None:
    torch.manual_seed(2026)
    gqa_shapes = [
        ("Qwen2.5-1.5B", 12, 2),
        ("Qwen2.5-7B", 28, 4),
        ("Llama3.1-8B", 32, 8),
        ("Qwen2.5-14B", 40, 8),
        ("Llama3.1-70B", 64, 8),
    ]
    print("=== Multi-Batch x Multi-Architecture GPU Verification (gb10_paged_kv) ===")
    for bsz in (1, 4):
        print(f"  -- batch_size={bsz} --")
        for name, h_q, h_kv in gqa_shapes:
            g = h_q // h_kv
            lengths = [267, 2048] if bsz == 1 else [267]
            for L in lengths:
                q = torch.randn((bsz, h_q, 1, 128), device="cuda", dtype=torch.bfloat16)
                k = torch.randn((bsz, h_kv, L, 128), device="cuda", dtype=torch.bfloat16)
                v = torch.randn((bsz, h_kv, L, 128), device="cuda", dtype=torch.bfloat16)

                # 1. BF16 StaticPagedKVCache (with explicit NaN poisoning!)
                cb = StaticPagedKVCache(1, h_q, h_kv, 128, max_seq_len=L + 64, batch_size=bsz, full_num_splits=16)
                cb.k_pages[0].fill_(float("nan"))
                cb.v_pages[0].fill_(float("nan"))
                cb.append_prefill(0, k, v)
                err_bf = (cb.decode_full(0, q).float() - _ref_fp32_attn(q, k, v)).abs().max().item()
                assert not math.isnan(err_bf) and err_bf < 2e-2, f"{name} B={bsz} BF16 fail L={L}: {err_bf}"

                # 2. DualUse INT4 SinkBF16 Group-64 (with explicit NaN poisoning on tail!)
                c4 = DualUseQuantPagedKVCache(
                    1, h_q, h_kv, 128, max_seq_len=L + 64, batch_size=bsz,
                    k_bits=4, v_bits=4, sink_bf16=True, v_group64=True, full_num_splits=16,
                )
                c4.tail_k[0].fill_(float("nan"))
                c4.tail_v[0].fill_(float("nan"))
                c4.sink_k[0].fill_(float("nan"))
                c4.sink_v[0].fill_(float("nan"))
                c4.append_prefill(0, k, v)
                kd, vd = c4.dequantize_full_fp32(0)
                err_4f = (c4.decode_full(0, q).float() - _ref_fp32_attn(q, kd, vd)).abs().max().item()
                top = c4.select_minimal_pin_pages(0, q, budget_tokens=256)
                err_4t = _check_topk_ref(q, kd, vd, c4.decode_paged_topk(0, q, top), top, L)
                assert not math.isnan(err_4f) and err_4f < 2e-2, f"{name} B={bsz} INT4 Full fail L={L}: {err_4f}"
                assert not math.isnan(err_4t) and err_4t < 2e-2, f"{name} B={bsz} INT4 TopK fail L={L}: {err_4t}"

                # 3. Cross-page incremental append test on L=267 (+10 tokens crossing page 16 -> 17)
                err_inc = 0.0
                if L == 267:
                    ke = torch.randn((bsz, h_kv, 10, 128), device="cuda", dtype=torch.bfloat16)
                    ve = torch.randn((bsz, h_kv, 10, 128), device="cuda", dtype=torch.bfloat16)
                    for i in range(10):
                        c4.append_decode_token(0, ke[:, :, i : i + 1], ve[:, :, i : i + 1])
                    kd2, vd2 = c4.dequantize_full_fp32(0)
                    err_inc = (c4.decode_full(0, q).float() - _ref_fp32_attn(q, kd2, vd2)).abs().max().item()
                    assert not math.isnan(err_inc) and err_inc < 2e-2, f"{name} B={bsz} INT4 inc fail: {err_inc}"

                # 4. DualUse INT8 SinkBF16
                c8 = DualUseQuantPagedKVCache(
                    1, h_q, h_kv, 128, max_seq_len=L + 64, batch_size=bsz,
                    k_bits=8, v_bits=8, sink_bf16=True, v_group64=False, full_num_splits=16,
                )
                c8.append_prefill(0, k, v)
                kd8, vd8 = c8.dequantize_full_fp32(0)
                err_8f = (c8.decode_full(0, q).float() - _ref_fp32_attn(q, kd8, vd8)).abs().max().item()
                assert not math.isnan(err_8f) and err_8f < 2e-2, f"{name} B={bsz} INT8 Full fail L={L}: {err_8f}"

                print(
                    f"    PASS | B={bsz} {name:13s} ({h_q:2d}Q:{h_kv}KV G={g}) L={L:4d} | "
                    f"BF16={err_bf:.5f} INT8={err_8f:.5f} INT4_G64={err_4f:.5f} TopK={err_4t:.5f} Inc={err_inc:.5f}"
                )
                del cb, c4, c8, q, k, v

    print("  -- page_size=32 DualUse (K4V4 & K8V4, NaN tail poison, cross-page inc) --")
    for bsz in (1, 4):
        for h_q, h_kv, L in [(28, 4, 523), (28, 4, 2048)]:
            q = torch.randn((bsz, h_q, 1, 128), device="cuda", dtype=torch.bfloat16)
            k = torch.randn((bsz, h_kv, L, 128), device="cuda", dtype=torch.bfloat16)
            v = torch.randn((bsz, h_kv, L, 128), device="cuda", dtype=torch.bfloat16)
            for kb in (4, 8):
                cp = DualUseQuantPagedKVCache(
                    1, h_q, h_kv, 128, page_size=32, max_seq_len=L + 96, batch_size=bsz,
                    k_bits=kb, v_bits=4, sink_bf16=True, v_group64=True, full_num_splits=16,
                )
                cp.tail_k[0].fill_(float("nan"))
                cp.tail_v[0].fill_(float("nan"))
                cp.sink_k[0].fill_(float("nan"))
                cp.sink_v[0].fill_(float("nan"))
                cp.append_prefill(0, k, v)
                kd, vd = cp.dequantize_full_fp32(0)
                err_f = (cp.decode_full(0, q).float() - _ref_fp32_attn(q, kd, vd)).abs().max().item()
                top = cp.select_minimal_pin_pages(0, q, budget_tokens=256)
                err_t = _check_topk_ref(q, kd, vd, cp.decode_paged_topk(0, q, top), top, L, page_size=32)
                assert not math.isnan(err_f) and err_f < 2e-2, f"P32 B={bsz} K{kb}V4 Full fail L={L}: {err_f}"
                assert not math.isnan(err_t) and err_t < 2e-2, f"P32 B={bsz} K{kb}V4 TopK fail L={L}: {err_t}"
                err_inc = 0.0
                if L == 523:
                    ke = torch.randn((bsz, h_kv, 24, 128), device="cuda", dtype=torch.bfloat16)
                    ve = torch.randn((bsz, h_kv, 24, 128), device="cuda", dtype=torch.bfloat16)
                    for i in range(24):
                        cp.append_decode_token(0, ke[:, :, i : i + 1], ve[:, :, i : i + 1])
                    kd2, vd2 = cp.dequantize_full_fp32(0)
                    err_inc = (cp.decode_full(0, q).float() - _ref_fp32_attn(q, kd2, vd2)).abs().max().item()
                    assert not math.isnan(err_inc) and err_inc < 2e-2, f"P32 B={bsz} K{kb}V4 Inc fail: {err_inc}"
                print(
                    f"    PASS | P32 B={bsz} K{kb}V4 L={L:4d} | "
                    f"Full={err_f:.5f} TopK={err_t:.5f} Inc={err_inc:.5f}"
                )
                del cp
            del q, k, v
    print("  -- BlockTable Causal Chunk-Prefill (P16/P32 x K4/K8, unaligned & NaN-poisoned) --")
    for ps in (16, 32):
        for kb in (4, 8):
            for pref_L, chunk_M in ((0, 73), (19, 45), (32, 64), (97, 131)):
                h_q, h_kv, dim = 28, 4, 128
                bt = PagedBlockTableQuantKVCache(
                    1, h_q, h_kv, dim, num_blocks=64, max_num_seqs=4, max_blocks_per_seq=64,
                    page_size=ps, k_bits=kb, sink_bf16=True, v_group64=True,
                )
                # Poison freed blocks with NaN/0xFF first
                kp = torch.randn((1, h_kv, ps * 2, dim), device="cuda", dtype=torch.bfloat16)
                bt.prefill_request("poison", 0, kp, kp)
                bt.free_request("poison", poison_freed=True)

                kc = torch.randn((1, h_kv, chunk_M, dim), device="cuda", dtype=torch.bfloat16)
                vc = torch.randn((1, h_kv, chunk_M, dim), device="cuda", dtype=torch.bfloat16)
                qc = torch.randn((1, h_q, chunk_M, dim), device="cuda", dtype=torch.bfloat16)
                if pref_L == 0:
                    bt.prefill_request("r", 0, kc, vc)
                else:
                    k0 = torch.randn((1, h_kv, pref_L, dim), device="cuda", dtype=torch.bfloat16)
                    v0 = torch.randn((1, h_kv, pref_L, dim), device="cuda", dtype=torch.bfloat16)
                    bt.prefill_request("r", 0, k0, v0)
                    bt.extend_request("r", 0, kc, vc)

                out = bt.attend_causal_chunk("r", 0, qc).float()
                assert not torch.isnan(out).any().item() and not torch.isinf(out).any().item(), "NaN/Inf in causal chunk!"
                kd, vd = bt.dequantize_request_fp32("r", 0)
                g = h_q // h_kv
                kr = kd.repeat_interleave(g, dim=1)
                vr = vd.repeat_interleave(g, dim=1)
                logits = torch.matmul(qc.float(), kr.transpose(-2, -1)) / math.sqrt(dim)
                tot_L = pref_L + chunk_M
                q_pos = torch.arange(pref_L, tot_L, device="cuda").unsqueeze(1)
                k_pos = torch.arange(0, tot_L, device="cuda").unsqueeze(0)
                logits = logits.masked_fill(k_pos.unsqueeze(0).unsqueeze(0) > q_pos.unsqueeze(0).unsqueeze(0), float("-inf"))
                ref = torch.matmul(torch.softmax(logits, dim=-1), vr)
                err = float((out - ref).abs().max().item())
                assert err < 1.5e-2, f"Causal chunk fail P{ps} K{kb} ({pref_L}+{chunk_M}): {err}"
                del bt
            print(f"    PASS | CausalChunk P{ps} K{kb}V4 all 4 unaligned (pref,chunk) pairs (<1.5e-2)")

    print("  -- Multi-Arch Instance Patcher (Llama-style & Qwen3-style q_norm/k_norm) --")
    class _MockRMS(torch.nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(d, dtype=torch.bfloat16))
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * (torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype) * self.w)

    class _MockAttn(torch.nn.Module):
        def __init__(self, h_q: int, h_kv: int, d: int, use_qk_norm: bool):
            super().__init__()
            self.layer_idx = 0
            self.head_dim = d
            self.num_key_value_groups = h_q // h_kv
            self.q_proj = torch.nn.Linear(h_q * d, h_q * d, bias=False, dtype=torch.bfloat16)
            self.k_proj = torch.nn.Linear(h_q * d, h_kv * d, bias=False, dtype=torch.bfloat16)
            self.v_proj = torch.nn.Linear(h_q * d, h_kv * d, bias=False, dtype=torch.bfloat16)
            self.o_proj = torch.nn.Linear(h_q * d, h_q * d, bias=False, dtype=torch.bfloat16)
            if use_qk_norm:
                self.q_norm = _MockRMS(d)
                self.k_norm = _MockRMS(d)
        def forward(self, hidden_states, position_embeddings, attention_mask=None, **kwargs):
            return hidden_states, None

    class _MockLayer(torch.nn.Module):
        def __init__(self, use_qk_norm: bool):
            super().__init__()
            self.self_attn = _MockAttn(8, 2, 128, use_qk_norm)

    class _MockModel(torch.nn.Module):
        def __init__(self, use_qk_norm: bool):
            super().__init__()
            self.layers = torch.nn.ModuleList([_MockLayer(use_qk_norm)])
        def forward(self, input_ids, position_ids, use_cache=False, **kwargs):
            B, L = input_ids.shape
            h = torch.randn((B, L, 8 * 128), device="cuda", dtype=torch.bfloat16)
            cos = torch.ones((B, L, 128), device="cuda", dtype=torch.bfloat16)
            sin = torch.zeros((B, L, 128), device="cuda", dtype=torch.bfloat16)
            return self.layers[0].self_attn(h, (cos, sin))[0]

    for arch_name, qkn in (("Llama-style", False), ("Qwen3-style-QKNorm", True)):
        mock_m = _MockModel(qkn).to("cuda")
        attn0 = mock_m.layers[0].self_attn
        assert "forward" not in attn0.__dict__
        bt_m = PagedBlockTableQuantKVCache(1, 8, 2, 128, num_blocks=32, max_num_seqs=2, max_blocks_per_seq=32, page_size=32, k_bits=4)
        with ContinuousBatchSession(mock_m, bt_m) as sess:
            out_p = sess.prefill_chunked("m0", torch.zeros((1, 80), device="cuda", dtype=torch.long), chunk_size=32)
            assert out_p.shape[1] == 16 and bt_m.seq_len("m0", 0) == 80
            out_e = sess.extend_prefill("m0", torch.zeros((1, 17), device="cuda", dtype=torch.long))
            assert out_e.shape[1] == 17 and bt_m.seq_len("m0", 0) == 97
            out_d = sess.decode_step(["m0"], torch.zeros((1, 1), device="cuda", dtype=torch.long), torch.tensor([[97]], device="cuda"))
            assert out_d.shape[1] == 1 and bt_m.seq_len("m0", 0) == 98
        assert "forward" not in attn0.__dict__, f"Dirty forward patch left on {arch_name}"
        print(f"    PASS | InstancePatcher {arch_name} prefill_chunked -> extend_prefill -> decode_step (clean unpatch)")
        del mock_m, bt_m

    print("  -- Qwen3.8-27B head_dim=256 (24Q:4KV G=6, P16/P32 x K4/K8, Full/Quest/CausalChunk/NaN) --")
    for ps in (16, 32):
        for kb in (4, 8):
            h_q, h_kv, dim = 24, 4, 256
            L = 523
            q = torch.randn((2, h_q, 1, dim), device="cuda", dtype=torch.bfloat16)
            k = torch.randn((2, h_kv, L, dim), device="cuda", dtype=torch.bfloat16)
            v = torch.randn((2, h_kv, L, dim), device="cuda", dtype=torch.bfloat16)
            c256 = DualUseQuantPagedKVCache(
                1, h_q, h_kv, dim, page_size=ps, max_seq_len=L + 64, batch_size=2,
                k_bits=kb, v_bits=4, sink_bf16=True, v_group64=True, full_num_splits=16,
            )
            c256.tail_k[0].fill_(float("nan")); c256.tail_v[0].fill_(float("nan"))
            c256.sink_k[0].fill_(float("nan")); c256.sink_v[0].fill_(float("nan"))
            c256.append_prefill(0, k, v)
            kd, vd = c256.dequantize_full_fp32(0)
            err_sf = float((c256.decode_full(0, q).float() - _ref_fp32_attn(q, kd, vd)).abs().max().item())
            top = c256.select_minimal_pin_pages(0, q, budget_tokens=256)
            err_st = _check_topk_ref(q, kd, vd, c256.decode_paged_topk(0, q, top), top, L, page_size=ps)
            assert not math.isnan(err_sf) and err_sf < 2e-2, f"D256 Static P{ps} K{kb} Full fail: {err_sf}"
            assert not math.isnan(err_st) and err_st < 2e-2, f"D256 Static P{ps} K{kb} TopK fail: {err_st}"

            bt256 = PagedBlockTableQuantKVCache(
                1, h_q, h_kv, dim, num_blocks=128, max_num_seqs=4, max_blocks_per_seq=64,
                page_size=ps, k_bits=kb, sink_bf16=True, v_group64=True,
            )
            kp = torch.randn((1, h_kv, ps * 2, dim), device="cuda", dtype=torch.bfloat16)
            bt256.prefill_request("poison", 0, kp, kp)
            bt256.free_request("poison", poison_freed=True)
            bt256.prefill_request("r0", 0, k[:1], v[:1])
            bt256.fork_prefix("r0", "r1")
            kc = torch.randn((1, h_kv, 45, dim), device="cuda", dtype=torch.bfloat16)
            vc = torch.randn((1, h_kv, 45, dim), device="cuda", dtype=torch.bfloat16)
            bt256.extend_request("r1", 0, kc, vc)
            qc = torch.randn((1, h_q, 45, dim), device="cuda", dtype=torch.bfloat16)
            out_cc = bt256.attend_causal_chunk("r1", 0, qc).float()
            assert not torch.isnan(out_cc).any().item() and not torch.isinf(out_cc).any().item()
            kdr, vdr = bt256.dequantize_request_fp32("r1", 0)
            g = h_q // h_kv
            logits = torch.matmul(qc.float(), kdr.repeat_interleave(g, dim=1).transpose(-2, -1)) / math.sqrt(dim)
            q_pos = torch.arange(L, L + 45, device="cuda").unsqueeze(1)
            k_pos = torch.arange(0, L + 45, device="cuda").unsqueeze(0)
            logits = logits.masked_fill(k_pos.unsqueeze(0).unsqueeze(0) > q_pos.unsqueeze(0).unsqueeze(0), float("-inf"))
            err_cc = float((out_cc - torch.matmul(torch.softmax(logits, dim=-1), vdr.repeat_interleave(g, dim=1))).abs().max().item())
            assert err_cc < 2e-2, f"D256 CausalChunk P{ps} K{kb} fail: {err_cc}"
            out_bt = bt256.decode_batch(["r0", "r1"], 0, q, use_quest=False).float()
            assert not torch.isnan(out_bt).any().item() and not torch.isinf(out_bt).any().item()
            print(f"    PASS | D256 P{ps} K{kb}V4 | Full={err_sf:.5f} TopK={err_st:.5f} CausalChunk={err_cc:.5f}")
            del c256, bt256, q, k, v

    print("ALL_MULTIBATCH_MULTIARCH_GPU_TESTS_PASSED")


if __name__ == "__main__":
    run_all_tests()
