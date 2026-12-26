"""Generalized CUDA-Graph capture, ExtendPack, DequantPrefix & mid-graph OZAKI_Q auto-switch tests (v0.6.0)."""
from __future__ import annotations

import torch

from .block_table_cache import PagedBlockTableQuantKVCache
from .cuda_wpg_backend import launch_wpg_dequant_prefix, launch_wpg_quant_pack_extend


def _run_case(h_q: int, h_kv: int, d: int, ps: int, kb: int, steps: int = 8) -> None:
    torch.manual_seed(20261600 + d + h_q * 3 + ps * 10 + kb)
    init_lens = [ps - 2, ps * 2 - 2, ps * 3 - 1, ps * 5 + 1]
    bsz = len(init_lens)
    max_seq = max(init_lens) + steps + ps
    nb = (max_seq // ps) * bsz + 64

    bt_eager = PagedBlockTableQuantKVCache(
        2, h_q, h_kv, d, num_blocks=nb, max_num_seqs=8, max_blocks_per_seq=(max_seq // ps) + 8,
        page_size=ps, k_bits=kb, sink_bf16=True, v_group64=True,
    )
    bt_cg = PagedBlockTableQuantKVCache(
        2, h_q, h_kv, d, num_blocks=nb, max_num_seqs=8, max_blocks_per_seq=(max_seq // ps) + 8,
        page_size=ps, k_bits=kb, sink_bf16=True, v_group64=True,
    )
    rids = [f"r{i}" for i in range(bsz)]
    for rid, L in zip(rids, init_lens):
        for li in range(2):
            k = torch.randn((1, h_kv, L, d), device="cuda", dtype=torch.bfloat16)
            v = torch.randn((1, h_kv, L, d), device="cuda", dtype=torch.bfloat16)
            bt_eager.prefill_request(rid, li, k, v)
            bt_cg.prefill_request(rid, li, k.clone(), v.clone())

    bsz_pad = 6
    bt_cg.init_cuda_graph_state(bsz_pad)
    q_static = [torch.zeros((bsz_pad, h_q, d), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    k_static = [torch.zeros((bsz_pad, h_kv, d), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    v_static = [torch.zeros((bsz_pad, h_kv, d), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    out_static = [torch.zeros((bsz_pad, h_q, d), device="cuda", dtype=torch.bfloat16) for _ in range(2)]

    warmup_rids = rids + [None, None]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        bt_cg.stage_cuda_graph_decode_step([None] * bsz_pad, update_logical_lens=False)
        for li in range(2):
            bt_cg.decode_step_cuda_graph(li, q_static[li], k_static[li], v_static[li], bsz_pad, out=out_static[li])
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for li in range(2):
            bt_cg.decode_step_cuda_graph(li, q_static[li], k_static[li], v_static[li], bsz_pad, out=out_static[li])

    max_out_diff = 0.0
    max_k_diff = 0.0
    max_v_diff = 0.0
    for step in range(steps):
        q_step = [torch.randn((bsz, h_q, 1, d), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
        k_step = [torch.randn((bsz, h_kv, 1, d), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
        v_step = [torch.randn((bsz, h_kv, 1, d), device="cuda", dtype=torch.bfloat16) for _ in range(2)]

        bt_eager.prepare_decode_step(rids, use_quest=False)
        eager_outs = []
        for li in range(2):
            bt_eager.append_decode_batch(rids, li, k_step[li], v_step[li])
            eager_outs.append(bt_eager.decode_batch(rids, li, q_step[li], use_quest=False))

        for li in range(2):
            q_static[li][:bsz].copy_(q_step[li].squeeze(2))
            k_static[li][:bsz].copy_(k_step[li].squeeze(2))
            v_static[li][:bsz].copy_(v_step[li].squeeze(2))
        bt_cg.stage_cuda_graph_decode_step(warmup_rids, use_quest=False, update_logical_lens=True)
        g.replay()
        torch.cuda.synchronize()

        for li in range(2):
            diff = float((out_static[li][:bsz] - eager_outs[li].squeeze(2)).abs().max().item())
            max_out_diff = max(max_out_diff, diff)
            assert not torch.isnan(out_static[li][:bsz]).any().item(), f"NaN in CG output step={step} layer={li}"
            assert not torch.isinf(out_static[li][:bsz]).any().item(), f"Inf in CG output step={step} layer={li}"

    max_k_mism = 0
    for rid in rids:
        for li in range(2):
            ke, ve = bt_eager.dequantize_request_fp32(rid, li)
            kc, vc = bt_cg.dequantize_request_fp32(rid, li)
            assert ke.shape == kc.shape
            max_k_diff = max(max_k_diff, float((ke - kc).abs().max().item()))
            max_v_diff = max(max_v_diff, float((ve - vc).abs().max().item()))
            for lp, be in bt_eager.slot_blocks[rid].items():
                bc = bt_cg.slot_blocks[rid][lp]
                assert torch.equal(bt_eager.page_mid[li][be], bt_cg.page_mid[li][bc]), "page_mid mismatch"
                assert torch.equal(bt_eager.page_half[li][be], bt_cg.page_half[li][bc]), "page_half mismatch"
                assert torch.equal(bt_eager.v_min_lo[li][be], bt_cg.v_min_lo[li][bc]), "v_min_lo mismatch"
                assert torch.equal(bt_eager.v_scale_lo[li][be], bt_cg.v_scale_lo[li][bc]), "v_scale_lo mismatch"
                assert torch.equal(bt_eager.v_q[li][be], bt_cg.v_q[li][bc]), "v_q mismatch"
                ke_q, kc_q = bt_eager.k_q[li][be], bt_cg.k_q[li][bc]
                if kb == 4:
                    lo_d = (ke_q & 0x0F).to(torch.int16) - (kc_q & 0x0F).to(torch.int16)
                    hi_d = ((ke_q >> 4) & 0x0F).to(torch.int16) - ((kc_q >> 4) & 0x0F).to(torch.int16)
                    assert int(lo_d.abs().max().item()) <= 1 and int(hi_d.abs().max().item()) <= 1
                    max_k_mism += int((lo_d != 0).sum().item() + (hi_d != 0).sum().item())
                else:
                    bd = ke_q.to(torch.int16) - kc_q.to(torch.int16)
                    assert int(bd.abs().max().item()) <= 1
                    max_k_mism += int((bd != 0).sum().item())

    assert max_v_diff == 0.0, f"V seal mismatch: v={max_v_diff}"
    assert max_out_diff < 4.5e-2, f"CG output mismatch: {max_out_diff}"
    bt_cg._prepared = None
    max_same_kv = 0.0
    for li in range(2):
        co_eager = bt_cg.decode_batch(rids, li, q_step[li], use_quest=False)
        max_same_kv = max(max_same_kv, float((out_static[li][:bsz] - co_eager.squeeze(2)).abs().max().item()))
    assert max_same_kv == 0.0, f"CG vs eager same-KV mismatch: {max_same_kv}"
    print(f"  PASS | CG D{d} G{h_q // h_kv} P{ps} K{kb}V4 | out_diff={max_out_diff:.6f} same_kv={max_same_kv:.6f} k_ties={max_k_mism} v_diff={max_v_diff:.6f}")


def _test_extend_pack_and_dequant_prefix(h_q: int, h_kv: int, d: int, ps: int, kb: int) -> None:
    torch.manual_seed(20261650 + d + h_q * 3 + ps * 10 + kb)
    chunks = [17, 32, 2048, 2048]
    total_len = sum(chunks)
    nb = (total_len // ps) + 32

    bt_ref = PagedBlockTableQuantKVCache(
        1, h_q, h_kv, d, num_blocks=nb, max_num_seqs=4, max_blocks_per_seq=(total_len // ps) + 16,
        page_size=ps, k_bits=kb, sink_bf16=True, v_group64=True,
    )
    bt_cu = PagedBlockTableQuantKVCache(
        1, h_q, h_kv, d, num_blocks=nb, max_num_seqs=4, max_blocks_per_seq=(total_len // ps) + 16,
        page_size=ps, k_bits=kb, sink_bf16=True, v_group64=True,
    )
    slot = bt_cu.allocate_request("r0")
    oz_flag = torch.zeros(1, dtype=torch.int32, device="cuda")

    k_all = torch.randn((total_len, h_kv, d), device="cuda", dtype=torch.bfloat16)
    v_all = torch.randn((total_len, h_kv, d), device="cuda", dtype=torch.bfloat16)
    k_all[100, 0, 5] = 80.0
    k_all[101, 0, 5] = -80.0

    pos = 0
    for el in chunks:
        kc = k_all[pos : pos + el]
        vc = v_all[pos : pos + el]
        k_4d = kc.permute(1, 0, 2).unsqueeze(0).contiguous()
        v_4d = vc.permute(1, 0, 2).unsqueeze(0).contiguous()
        if pos == 0:
            bt_ref.prefill_request("r0", 0, k_4d, v_4d)
        else:
            bt_ref.extend_request("r0", 0, k_4d, v_4d)

        items = []
        cursor = 0
        cur_pos = pos
        if cur_pos % ps != 0:
            lp = cur_pos // ps
            off = cur_pos % ps
            take = min(el, ps - off)
            if off + take == ps:
                bid = -1
                if lp > 0:
                    bid = bt_cu._alloc_block()
                    bt_cu.slot_blocks["r0"][lp] = bid
                    bt_cu.block_table[slot, lp] = bid
                items.append([slot, lp, cursor, off, ps, bid, 2])
            else:
                items.append([slot, lp, cursor, off, off + take, -1, 0])
            cursor += take
            cur_pos += take

        rem = el - cursor
        n_full = rem // ps
        for fi in range(n_full):
            lp = (cur_pos // ps) + fi
            bid = -1
            if lp > 0:
                bid = bt_cu._alloc_block()
                bt_cu.slot_blocks["r0"][lp] = bid
                bt_cu.block_table[slot, lp] = bid
            items.append([slot, lp, cursor + fi * ps, 0, ps, bid, 1])
        cursor += n_full * ps
        cur_pos += n_full * ps

        tail = el - cursor
        if tail > 0:
            items.append([slot, cur_pos // ps, cursor, 0, tail, -1, 0])

        items_gpu = torch.tensor(items, dtype=torch.int32, device="cuda")
        ok = launch_wpg_quant_pack_extend(
            k_in=kc, v_in=vc,
            kq=bt_cu.k_q[0], vq=bt_cu.v_q[0],
            pm=bt_cu.page_mid[0], ph=bt_cu.page_half[0],
            vml=bt_cu.v_min_lo[0], vsl=bt_cu.v_scale_lo[0],
            vmh=bt_cu.v_min_hi[0], vsh=bt_cu.v_scale_hi[0],
            sk=bt_cu.sink_k[0], sv=bt_cu.sink_v[0],
            tk=bt_cu.tail_k[0], tv=bt_cu.tail_v[0],
            items_gpu=items_gpu, ozaki_flag_gpu=oz_flag,
            num_items=len(items), h_kv=h_kv, head_dim=d,
            page_size=ps, k_bits=kb, ozaki_thresh=32.0,
        )
        assert ok, "launch_wpg_quant_pack_extend failed"
        bt_cu._layer_seq_lens[0]["r0"] = pos + el
        pos += el

    assert int(oz_flag.item()) == 1, "ozaki_flag atomicOr failed!"
    ref_slot = bt_ref.req_to_slot["r0"]
    assert torch.equal(bt_ref.sink_k[0][ref_slot], bt_cu.sink_k[0][slot])
    assert torch.equal(bt_ref.sink_v[0][ref_slot], bt_cu.sink_v[0][slot])
    assert torch.equal(bt_ref.tail_k[0][ref_slot], bt_cu.tail_k[0][slot])
    assert torch.equal(bt_ref.tail_v[0][ref_slot], bt_cu.tail_v[0][slot])
    k_ties = 0
    for lp, br in bt_ref.slot_blocks["r0"].items():
        bc = bt_cu.slot_blocks["r0"][lp]
        assert torch.equal(bt_ref.page_mid[0][br], bt_cu.page_mid[0][bc])
        assert torch.equal(bt_ref.page_half[0][br], bt_cu.page_half[0][bc])
        assert torch.equal(bt_ref.v_min_lo[0][br], bt_cu.v_min_lo[0][bc])
        assert torch.equal(bt_ref.v_scale_lo[0][br], bt_cu.v_scale_lo[0][bc])
        assert torch.equal(bt_ref.v_q[0][br], bt_cu.v_q[0][bc])
        ke_q, kc_q = bt_ref.k_q[0][br], bt_cu.k_q[0][bc]
        if kb == 4:
            lo_d = (ke_q & 0x0F).to(torch.int16) - (kc_q & 0x0F).to(torch.int16)
            hi_d = ((ke_q >> 4) & 0x0F).to(torch.int16) - ((kc_q >> 4) & 0x0F).to(torch.int16)
            assert int(lo_d.abs().max().item()) <= 1 and int(hi_d.abs().max().item()) <= 1
            k_ties += int((lo_d != 0).sum().item() + (hi_d != 0).sum().item())
        else:
            bd = ke_q.to(torch.int16) - kc_q.to(torch.int16)
            assert int(bd.abs().max().item()) <= 1
            k_ties += int((bd != 0).sum().item())

    n_full = total_len // ps
    tail_len = total_len % ps
    dq_items = [[slot, 0, -2, ps if n_full > 0 else tail_len, 0]]
    for lp in range(1, n_full):
        dq_items.append([slot, lp, bt_cu.slot_blocks["r0"][lp], ps, lp * ps])
    if n_full > 0 and tail_len > 0:
        dq_items.append([slot, n_full, -1, tail_len, n_full * ps])
    dq_gpu = torch.tensor(dq_items, dtype=torch.int32, device="cuda")
    k_ws = torch.empty((total_len, h_kv, d), dtype=torch.bfloat16, device="cuda")
    v_ws = torch.empty((total_len, h_kv, d), dtype=torch.bfloat16, device="cuda")
    ok2 = launch_wpg_dequant_prefix(
        kq=bt_cu.k_q[0], vq=bt_cu.v_q[0],
        pm=bt_cu.page_mid[0], ph=bt_cu.page_half[0],
        vml=bt_cu.v_min_lo[0], vsl=bt_cu.v_scale_lo[0],
        vmh=bt_cu.v_min_hi[0], vsh=bt_cu.v_scale_hi[0],
        sk=bt_cu.sink_k[0], sv=bt_cu.sink_v[0],
        tk=bt_cu.tail_k[0], tv=bt_cu.tail_v[0],
        items_gpu=dq_gpu, k_ws=k_ws, v_ws=v_ws,
        num_items=len(dq_items), h_kv=h_kv, head_dim=d, page_size=ps, k_bits=kb,
    )
    assert ok2, "launch_wpg_dequant_prefix failed"
    kd_ref, vd_ref = bt_cu.dequantize_request_fp32("r0", 0)
    kd_diff = float((k_ws.float() - kd_ref[0].permute(1, 0, 2).to(torch.bfloat16).float()).abs().max().item())
    vd_diff = float((v_ws.float() - vd_ref[0].permute(1, 0, 2).to(torch.bfloat16).float()).abs().max().item())
    assert kd_diff <= 1.6e-2 and vd_diff == 0.0, f"dequant mismatch: k={kd_diff} v={vd_diff}"
    print(f"  PASS | ExtendPack+DequantPrefix D{d} G{h_q // h_kv} P{ps} K{kb}V4 | ozaki=1 k_ties={k_ties} dq_k={kd_diff:.6f} dq_v={vd_diff:.6f}")


def _test_mid_graph_ozaki_auto_switch(h_q: int, h_kv: int, d: int, ps: int = 32) -> None:
    """Capture CUDA Graph while ozaki_flags_gpu==0, inject +/-200 outlier mid-replay, verify auto FP32 switch."""
    torch.manual_seed(20261700 + d)
    L0 = ps * 2 - 1  # Next decode token SEALS page 1!
    bt = PagedBlockTableQuantKVCache(
        1, h_q, h_kv, d, num_blocks=32, max_num_seqs=2, max_blocks_per_seq=16,
        page_size=ps, k_bits=4, sink_bf16=True, v_group64=True, ozaki_q="auto", ozaki_half_threshold=32.0,
    )
    k0 = torch.randn((1, h_kv, L0, d), device="cuda", dtype=torch.bfloat16) * 0.5
    v0 = torch.randn((1, h_kv, L0, d), device="cuda", dtype=torch.bfloat16) * 0.5
    bt.prefill_request("r0", 0, k0, v0)
    assert int(bt.ozaki_flags_gpu[0].item()) == 0, "Flag should start 0 for normal data!"

    bt.init_cuda_graph_state(1)
    q_s = torch.randn((1, h_q, d), device="cuda", dtype=torch.bfloat16)
    k_s = torch.zeros((1, h_kv, d), device="cuda", dtype=torch.bfloat16)
    v_s = torch.zeros((1, h_kv, d), device="cuda", dtype=torch.bfloat16)
    out_s = torch.zeros((1, h_q, d), device="cuda", dtype=torch.bfloat16)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        bt.stage_cuda_graph_decode_step([None], update_logical_lens=False)
        bt.decode_step_cuda_graph(0, q_s, k_s, v_s, 1, out=out_s)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        bt.decode_step_cuda_graph(0, q_s, k_s, v_s, 1, out=out_s)

    # Inject massive +/-200 outlier that triggers page seal -> atomicOr(ozaki_flag, 1) -> EXACT FP32 kernel!
    k_s.copy_(torch.randn((1, h_kv, d), device="cuda", dtype=torch.bfloat16) * 0.5)
    k_s[0, :, 0] = 200.0
    v_s.copy_(torch.randn((1, h_kv, d), device="cuda", dtype=torch.bfloat16) * 0.5)
    q_s.copy_(torch.randn((1, h_q, d), device="cuda", dtype=torch.bfloat16))
    bt.stage_cuda_graph_decode_step(["r0"], update_logical_lens=True)
    g.replay()
    torch.cuda.synchronize()

    assert int(bt.ozaki_flags_gpu[0].item()) == 1, "Mid-graph seal failed to set ozaki_flags_gpu!"
    # Exact FP32 reference over the quantized KV pool
    kd, vd = bt.dequantize_request_fp32("r0", 0)
    g_cnt = h_q // h_kv
    q_ref = q_s.view(1, h_kv, g_cnt, d).float()
    kd_r = kd.unsqueeze(2).float()
    vd_r = vd.unsqueeze(2).float()
    scores = (q_ref.unsqueeze(3) * kd_r.transpose(2, 3).transpose(2, 3) if False else torch.einsum("bhgd,bhld->bhgl", q_ref, kd.float())) * (d ** -0.5)
    probs = torch.softmax(scores, dim=-1)
    ref_out = torch.einsum("bhgl,bhld->bhgd", probs, vd.float()).reshape(1, h_q, d)
    rel_err = float(((out_s.float() - ref_out).abs().max() / (ref_out.abs().max() + 1e-6)).item())
    assert rel_err < 1.2e-2, f"Mid-graph OZAKI_Q switch error too high: {rel_err}"
    print(f"  PASS | Mid-Graph OZAKI_Q Auto-Switch D{d} G{g_cnt} P{ps} | flag=1 rel_err={rel_err:.6f}")


def main() -> None:
    print("=== CUDA-Graph Generalized D128/D256 & Arbitrary-G Tests ===")
    for ps in (16, 32):
        for kb in (4, 8):
            _run_case(24, 4, 256, ps, kb, steps=8)   # Qwen3.8-27B (D=256, G=6)
            _run_case(28, 4, 128, ps, kb, steps=8)   # Qwen2.5-7B  (D=128, G=7)
    _run_case(32, 8, 128, 32, 4, steps=8)            # Llama-3-8B  (D=128, G=4)
    print("=== ExtendPack & DequantPrefix Tests ===")
    for ps in (16, 32):
        for kb in (4, 8):
            _test_extend_pack_and_dequant_prefix(24, 4, 256, ps, kb)
            _test_extend_pack_and_dequant_prefix(28, 4, 128, ps, kb)
    print("=== Mid-Graph Zero-Sync OZAKI_Q Auto-Switch Tests ===")
    _test_mid_graph_ozaki_auto_switch(24, 4, 256, 32)
    _test_mid_graph_ozaki_auto_switch(28, 4, 128, 32)
    print("ALL_CUDA_GRAPH_TESTS_PASSED")


if __name__ == "__main__":
    main()
