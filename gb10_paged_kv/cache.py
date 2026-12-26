"""Static zero-copy paged KV caches built on gb10_paged_kv.kernels."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import triton

from .triton_kernels import (
    dualuse_v4_sink_g64_splitk_stage1,
    dualuse_v8_sink_splitk_stage1,
    gqa_bf16_full_splitk_stage1,
    gqa_bf16_paged_topk_splitk_stage1,
    gqa_splitk_reduce,
    quest_score_and_pin_fused_kernel,
)


class StaticPagedKVCache:
    """Zero-copy static BF16 paged KV cache (NaN-tail-safe, arbitrary GQA G)."""

    def __init__(
        self,
        num_layers: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int = 128,
        max_seq_len: int = 32832,
        page_size: int = 16,
        batch_size: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
        full_num_splits: int = 64,
        topk_num_splits: int = 8,
    ):
        assert num_q_heads % num_kv_heads == 0
        assert batch_size >= 1
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.h_q = num_q_heads
        self.h_kv = num_kv_heads
        self.bh = batch_size * num_kv_heads
        self.bq = batch_size * num_q_heads
        self.groups = num_q_heads // num_kv_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.max_pages = (max_seq_len + page_size - 1) // page_size
        self.max_seq_len = self.max_pages * page_size
        self.dtype = dtype
        self.device = device
        self.sm_scale = 1.0 / math.sqrt(head_dim)
        self.full_num_splits = full_num_splits
        self.topk_num_splits = topk_num_splits

        self.k_pages: List[torch.Tensor] = [
            torch.empty((self.bh, self.max_pages, page_size, head_dim), dtype=dtype, device=device)
            for _ in range(num_layers)
        ]
        self.v_pages: List[torch.Tensor] = [
            torch.empty((self.bh, self.max_pages, page_size, head_dim), dtype=dtype, device=device)
            for _ in range(num_layers)
        ]
        self.page_k_min: List[torch.Tensor] = [
            torch.empty((self.bh, self.max_pages, head_dim), dtype=dtype, device=device)
            for _ in range(num_layers)
        ]
        self.page_k_max: List[torch.Tensor] = [
            torch.empty((self.bh, self.max_pages, head_dim), dtype=dtype, device=device)
            for _ in range(num_layers)
        ]
        self.page_mid: List[torch.Tensor] = [
            torch.empty((self.bh, self.max_pages, head_dim), dtype=dtype, device=device)
            for _ in range(num_layers)
        ]
        self.page_half: List[torch.Tensor] = [
            torch.empty((self.bh, self.max_pages, head_dim), dtype=dtype, device=device)
            for _ in range(num_layers)
        ]
        self.seq_lens: List[int] = [0] * num_layers

        max_s = max(full_num_splits, topk_num_splits)
        self.mid_m = torch.empty((self.bh, max_s, self.groups), dtype=torch.float32, device=device)
        self.mid_l = torch.empty((self.bh, max_s, self.groups), dtype=torch.float32, device=device)
        self.mid_o = torch.empty((self.bh, max_s, self.groups, head_dim), dtype=torch.float32, device=device)
        self.scores = torch.empty((self.bh, self.max_pages), dtype=torch.float32, device=device)
        self.out_buf = torch.empty((self.bq, head_dim), dtype=dtype, device=device)
        self._full_page_ids = (
            torch.arange(self.max_pages, dtype=torch.int32, device=device)
            .unsqueeze(0).expand(self.bh, -1).contiguous()
        )
        self._topk_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def reset(self) -> None:
        self.seq_lens = [0] * self.num_layers
        self._layer_needs_ozaki = [False] * self.num_layers

    def allocated_kv_bytes(self, seq_len: int) -> int:
        return self.num_layers * 2 * self.bh * seq_len * self.head_dim * 2

    def allocated_meta_bytes(self, seq_len: int) -> int:
        n_pages = (seq_len + self.page_size - 1) // self.page_size
        return self.num_layers * 2 * self.bh * n_pages * self.head_dim * 2

    def append_prefill(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> int:
        seq_len = int(k.shape[2])
        assert seq_len <= self.max_seq_len
        assert int(k.shape[0]) == self.batch_size
        n_full = seq_len // self.page_size
        tail = seq_len % self.page_size
        k0 = k.reshape(self.bh, seq_len, self.head_dim)
        v0 = v.reshape(self.bh, seq_len, self.head_dim)
        kp, vp = self.k_pages[layer_idx], self.v_pages[layer_idx]

        if n_full > 0:
            kf = k0[:, : n_full * self.page_size, :].view(self.bh, n_full, self.page_size, self.head_dim)
            vf = v0[:, : n_full * self.page_size, :].view(self.bh, n_full, self.page_size, self.head_dim)
            kp[:, :n_full].copy_(kf)
            vp[:, :n_full].copy_(vf)
            pmin, pmax = kf.amin(dim=2), kf.amax(dim=2)
            self.page_k_min[layer_idx][:, :n_full].copy_(pmin)
            self.page_k_max[layer_idx][:, :n_full].copy_(pmax)
            self.page_mid[layer_idx][:, :n_full].copy_((pmin + pmax) * 0.5)
            self.page_half[layer_idx][:, :n_full].copy_((pmax - pmin) * 0.5)

        if tail > 0:
            kt, vt = k0[:, n_full * self.page_size :], v0[:, n_full * self.page_size :]
            kp[:, n_full, :tail].copy_(kt)
            vp[:, n_full, :tail].copy_(vt)
            # Zero unused tail slots so 0.0 * uninitialized_NaN never poisons tl.dot
            kp[:, n_full, tail:].zero_()
            vp[:, n_full, tail:].zero_()
            tmin, tmax = kt.amin(dim=1), kt.amax(dim=1)
            self.page_k_min[layer_idx][:, n_full].copy_(tmin)
            self.page_k_max[layer_idx][:, n_full].copy_(tmax)
            self.page_mid[layer_idx][:, n_full].copy_((tmin + tmax) * 0.5)
            self.page_half[layer_idx][:, n_full].copy_((tmax - tmin) * 0.5)

        self.seq_lens[layer_idx] = seq_len
        return seq_len

    def append_decode_token(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, update_bbox: bool = True) -> int:
        pos = self.seq_lens[layer_idx]
        pid = pos // self.page_size
        off = pos % self.page_size
        k1 = k.reshape(self.bh, self.head_dim)
        v1 = v.reshape(self.bh, self.head_dim)

        self.k_pages[layer_idx][:, pid, off].copy_(k1)
        self.v_pages[layer_idx][:, pid, off].copy_(v1)
        if off == 0 and self.page_size > 1:
            self.k_pages[layer_idx][:, pid, 1:].zero_()
            self.v_pages[layer_idx][:, pid, 1:].zero_()

        if update_bbox:
            if off == 0:
                self.page_k_min[layer_idx][:, pid].copy_(k1)
                self.page_k_max[layer_idx][:, pid].copy_(k1)
                self.page_mid[layer_idx][:, pid].copy_(k1)
                self.page_half[layer_idx][:, pid].zero_()
            else:
                pmin = torch.minimum(self.page_k_min[layer_idx][:, pid], k1)
                pmax = torch.maximum(self.page_k_max[layer_idx][:, pid], k1)
                self.page_k_min[layer_idx][:, pid].copy_(pmin)
                self.page_k_max[layer_idx][:, pid].copy_(pmax)
                self.page_mid[layer_idx][:, pid].copy_((pmin + pmax) * 0.5)
                self.page_half[layer_idx][:, pid].copy_((pmax - pmin) * 0.5)

        self.seq_lens[layer_idx] = pos + 1
        return pos + 1

    def decode_full(self, layer_idx: int, q: torch.Tensor) -> torch.Tensor:
        seq_len = self.seq_lens[layer_idx]
        num_active_pages = (seq_len + self.page_size - 1) // self.page_size
        q2 = q.reshape(self.bq, self.head_dim)
        kp, vp = self.k_pages[layer_idx], self.v_pages[layer_idx]
        ns = self.full_num_splits
        block_g = max(16, triton.next_power_of_2(self.groups))

        gqa_bf16_full_splitk_stage1[(self.bh, ns)](
            q2, kp, vp, self.mid_m, self.mid_l, self.mid_o,
            seq_len, num_active_pages, self.sm_scale,
            q2.stride(0), q2.stride(1),
            kp.stride(0), kp.stride(1), kp.stride(2), kp.stride(3),
            vp.stride(0), vp.stride(1), vp.stride(2), vp.stride(3),
            self.mid_m.stride(0), self.mid_m.stride(1), self.mid_m.stride(2),
            self.mid_l.stride(0), self.mid_l.stride(1), self.mid_l.stride(2),
            self.mid_o.stride(0), self.mid_o.stride(1), self.mid_o.stride(2), self.mid_o.stride(3),
            G=self.groups, BLOCK_G=block_g, PAGE_SIZE=self.page_size, HEAD_DIM=self.head_dim,
            NUM_SPLITS=ns, num_warps=4, num_stages=2,
        )
        gqa_splitk_reduce[(self.bq,)](
            self.mid_m, self.mid_l, self.mid_o, self.out_buf,
            self.mid_m.stride(0), self.mid_m.stride(1), self.mid_m.stride(2),
            self.mid_l.stride(0), self.mid_l.stride(1), self.mid_l.stride(2),
            self.mid_o.stride(0), self.mid_o.stride(1), self.mid_o.stride(2), self.mid_o.stride(3),
            self.out_buf.stride(0), self.out_buf.stride(1),
            G=self.groups, HEAD_DIM=self.head_dim, NUM_SPLITS=ns,
            BLOCK_S=triton.next_power_of_2(ns), num_warps=4,
        )
        return self.out_buf.view(self.batch_size, self.h_q, 1, self.head_dim)

    def select_minimal_pin_pages(
        self, layer_idx: int, q: torch.Tensor, budget_tokens: int, pin_sink: int = 1, pin_win: int = 1
    ) -> torch.Tensor:
        seq_len = self.seq_lens[layer_idx]
        num_active_pages = (seq_len + self.page_size - 1) // self.page_size
        k_pages = max(1, (budget_tokens + self.page_size - 1) // self.page_size)
        if k_pages >= num_active_pages:
            return self._full_page_ids[:, :num_active_pages]
        q2 = q.reshape(self.bq, self.head_dim)
        pm, ph, sc = self.page_mid[layer_idx], self.page_half[layer_idx], self.scores
        block_g = max(16, triton.next_power_of_2(self.groups))
        block_p = 64
        grid = (self.bh, triton.cdiv(num_active_pages, block_p))
        quest_score_and_pin_fused_kernel[grid](
            q2, pm, ph, sc, num_active_pages, pin_sink, pin_win, self.sm_scale,
            q2.stride(0), q2.stride(1),
            pm.stride(0), pm.stride(1), pm.stride(2),
            ph.stride(0), ph.stride(1), ph.stride(2),
            sc.stride(0), sc.stride(1),
            G=self.groups, BLOCK_G=block_g, BLOCK_P=block_p, HEAD_DIM=self.head_dim, num_warps=4,
        )
        buf = self._topk_cache.get(k_pages)
        if buf is None:
            buf = (
                torch.empty((self.bh, k_pages), dtype=sc.dtype, device=self.device),
                torch.empty((self.bh, k_pages), dtype=torch.int64, device=self.device),
                torch.empty((self.bh, k_pages), dtype=torch.int32, device=self.device),
            )
            self._topk_cache[k_pages] = buf
        vals, idx64, idx32 = buf
        torch.topk(sc[:, :num_active_pages], k=k_pages, dim=-1, largest=True, sorted=False, out=(vals, idx64))
        idx32.copy_(idx64)
        return idx32

    def decode_paged_topk(self, layer_idx: int, q: torch.Tensor, top_ids: torch.Tensor) -> torch.Tensor:
        seq_len = self.seq_lens[layer_idx]
        k_cnt = int(top_ids.shape[1])
        ns = min(self.topk_num_splits, max(1, k_cnt // 4))
        q2 = q.reshape(self.bq, self.head_dim)
        kp, vp = self.k_pages[layer_idx], self.v_pages[layer_idx]
        block_g = max(16, triton.next_power_of_2(self.groups))
        gqa_bf16_paged_topk_splitk_stage1[(self.bh, ns)](
            q2, kp, vp, top_ids, self.mid_m, self.mid_l, self.mid_o,
            seq_len, k_cnt, self.sm_scale,
            q2.stride(0), q2.stride(1),
            kp.stride(0), kp.stride(1), kp.stride(2), kp.stride(3),
            vp.stride(0), vp.stride(1), vp.stride(2), vp.stride(3),
            top_ids.stride(0), top_ids.stride(1),
            self.mid_m.stride(0), self.mid_m.stride(1), self.mid_m.stride(2),
            self.mid_l.stride(0), self.mid_l.stride(1), self.mid_l.stride(2),
            self.mid_o.stride(0), self.mid_o.stride(1), self.mid_o.stride(2), self.mid_o.stride(3),
            G=self.groups, BLOCK_G=block_g, PAGE_SIZE=self.page_size, HEAD_DIM=self.head_dim,
            NUM_SPLITS=ns, num_warps=4, num_stages=2,
        )
        gqa_splitk_reduce[(self.bq,)](
            self.mid_m, self.mid_l, self.mid_o, self.out_buf,
            self.mid_m.stride(0), self.mid_m.stride(1), self.mid_m.stride(2),
            self.mid_l.stride(0), self.mid_l.stride(1), self.mid_l.stride(2),
            self.mid_o.stride(0), self.mid_o.stride(1), self.mid_o.stride(2), self.mid_o.stride(3),
            self.out_buf.stride(0), self.out_buf.stride(1),
            G=self.groups, HEAD_DIM=self.head_dim, NUM_SPLITS=ns,
            BLOCK_S=triton.next_power_of_2(ns), num_warps=4,
        )
        return self.out_buf.view(self.batch_size, self.h_q, 1, self.head_dim)

    def decode_minimal_pin_quest(
        self, layer_idx: int, q: torch.Tensor, budget_tokens: int = 512, pin_sink: int = 1, pin_win: int = 1
    ) -> torch.Tensor:
        if self.seq_lens[layer_idx] <= budget_tokens:
            return self.decode_full(layer_idx, q)
        top_ids = self.select_minimal_pin_pages(layer_idx, q, budget_tokens, pin_sink=pin_sink, pin_win=pin_win)
        return self.decode_paged_topk(layer_idx, q, top_ids)


class DualUseQuantPagedKVCache:
    """DualUse-BBox quantized paged KV cache with optional lossless BF16 sink page 0 & group-64 V4."""

    def __init__(
        self,
        num_layers: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int = 128,
        max_seq_len: int = 65600,
        page_size: int = 16,
        batch_size: int = 1,
        k_bits: int = 4,
        v_bits: int = 4,
        sink_bf16: bool = True,
        v_group64: bool = True,
        device: str = "cuda",
        full_num_splits: int = 64,
        topk_num_splits: int = 8,
        ozaki_q: Union[str, bool] = "auto",
        ozaki_half_threshold: float = 32.0,
    ):
        assert num_q_heads % num_kv_heads == 0
        assert batch_size >= 1
        assert k_bits in (4, 8) and v_bits in (4, 8)
        assert head_dim in (128, 256) and page_size in (16, 32)
        assert ozaki_q in ("auto", True, False)
        self.ozaki_q = ozaki_q
        self.ozaki_half_threshold = float(ozaki_half_threshold)
        self._layer_needs_ozaki: List[bool] = [False] * num_layers
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.h_q = num_q_heads
        self.h_kv = num_kv_heads
        self.bh = batch_size * num_kv_heads
        self.bq = batch_size * num_q_heads
        self.groups = num_q_heads // num_kv_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.k_bits = k_bits
        self.v_bits = v_bits
        self.sink_bf16 = sink_bf16
        self.v_group64 = bool(v_group64 and v_bits == 4)
        self.k_qmax = 15.0 if k_bits == 4 else 255.0
        self.v_qmax = 15.0 if v_bits == 4 else 255.0
        self.k_pack_dim = head_dim // 2 if k_bits == 4 else head_dim
        self.v_pack_dim = head_dim // 2 if v_bits == 4 else head_dim
        self.max_pages = (max_seq_len + page_size - 1) // page_size
        self.max_seq_len = self.max_pages * page_size
        self.device = device
        self.sm_scale = 1.0 / math.sqrt(head_dim)
        self.full_num_splits = full_num_splits
        self.topk_num_splits = topk_num_splits

        self.k_q = [
            torch.empty((self.bh, self.max_pages, page_size, self.k_pack_dim), dtype=torch.uint8, device=device)
            for _ in range(num_layers)
        ]
        self.v_q = [
            torch.empty((self.bh, self.max_pages, page_size, self.v_pack_dim), dtype=torch.uint8, device=device)
            for _ in range(num_layers)
        ]
        self.page_mid = [
            torch.empty((self.bh, self.max_pages, head_dim), dtype=torch.bfloat16, device=device)
            for _ in range(num_layers)
        ]
        self.page_half = [
            torch.empty((self.bh, self.max_pages, head_dim), dtype=torch.bfloat16, device=device)
            for _ in range(num_layers)
        ]
        self.v_min_lo = [
            torch.empty((self.bh, self.max_pages, page_size), dtype=torch.bfloat16, device=device)
            for _ in range(num_layers)
        ]
        self.v_scale_lo = [
            torch.empty((self.bh, self.max_pages, page_size), dtype=torch.bfloat16, device=device)
            for _ in range(num_layers)
        ]
        self.v_min_hi = (
            [torch.empty((self.bh, self.max_pages, page_size), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
            if self.v_group64
            else self.v_min_lo
        )
        self.v_scale_hi = (
            [torch.empty((self.bh, self.max_pages, page_size), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
            if self.v_group64
            else self.v_scale_lo
        )
        self.sink_k = [
            torch.zeros((self.bh, page_size, head_dim), dtype=torch.bfloat16, device=device)
            for _ in range(num_layers)
        ]
        self.sink_v = [
            torch.zeros((self.bh, page_size, head_dim), dtype=torch.bfloat16, device=device)
            for _ in range(num_layers)
        ]
        self.tail_k = [
            torch.zeros((self.bh, page_size, head_dim), dtype=torch.bfloat16, device=device)
            for _ in range(num_layers)
        ]
        self.tail_v = [
            torch.zeros((self.bh, page_size, head_dim), dtype=torch.bfloat16, device=device)
            for _ in range(num_layers)
        ]
        self.seq_lens: List[int] = [0] * num_layers

        max_s = max(full_num_splits, topk_num_splits)
        self.mid_m = torch.empty((self.bh, max_s, self.groups), dtype=torch.float32, device=device)
        self.mid_l = torch.empty((self.bh, max_s, self.groups), dtype=torch.float32, device=device)
        self.mid_o = torch.empty((self.bh, max_s, self.groups, head_dim), dtype=torch.float32, device=device)
        self.scores = torch.empty((self.bh, self.max_pages), dtype=torch.float32, device=device)
        self.out_buf = torch.empty((self.bq, head_dim), dtype=torch.bfloat16, device=device)
        self._dummy_top = torch.zeros((self.bh, 1), dtype=torch.int32, device=device)
        self._full_page_ids = (
            torch.arange(self.max_pages, dtype=torch.int32, device=device)
            .unsqueeze(0).expand(self.bh, -1).contiguous()
        )
        self._topk_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def reset(self) -> None:
        self.seq_lens = [0] * self.num_layers
        self._layer_needs_ozaki = [False] * self.num_layers

    def bytes_per_page(self) -> int:
        kq_b = self.page_size * self.k_pack_dim
        vq_b = self.page_size * self.v_pack_dim
        bbox_b = 2 * self.head_dim * 2
        vmeta_b = (4 if self.v_group64 else 2) * self.page_size * 2
        return self.bh * (kq_b + vq_b + bbox_b + vmeta_b)

    def total_kv_and_meta_bytes(self, seq_len: int) -> int:
        n_full = seq_len // self.page_size
        hot_pages = 2 if self.sink_bf16 else 1
        hot_b = hot_pages * self.bh * 2 * self.page_size * self.head_dim * 2
        return self.num_layers * (n_full * self.bytes_per_page() + hot_b)

    def _quant_pack_k(self, layer_idx: int, p_start: int, k_block: torch.Tensor) -> None:
        n_p = k_block.shape[1]
        p_end = p_start + n_p
        kmin, kmax = k_block.amin(dim=2), k_block.amax(dim=2)
        self.page_mid[layer_idx][:, p_start:p_end].copy_((kmin + kmax) * 0.5)
        self.page_half[layer_idx][:, p_start:p_end].copy_((kmax - kmin) * 0.5)
        if self.ozaki_q == "auto" and not self._layer_needs_ozaki[layer_idx]:
            if bool((self.page_half[layer_idx][:, p_start:p_end] > self.ozaki_half_threshold).any().item()):
                self._layer_needs_ozaki[layer_idx] = True

        m_st = self.page_mid[layer_idx][:, p_start:p_end].float()
        h_st = self.page_half[layer_idx][:, p_start:p_end].float()
        kmin_st = m_st - h_st
        ksc_st = (2.0 * h_st) / self.k_qmax
        inv_sc = torch.where(ksc_st > 1e-8, 1.0 / ksc_st, torch.zeros_like(ksc_st))
        q = torch.round((k_block.float() - kmin_st.unsqueeze(2)) * inv_sc.unsqueeze(2)).clamp(0, self.k_qmax).to(torch.uint8)
        if self.k_bits == 4:
            hd = self.head_dim // 2
            self.k_q[layer_idx][:, p_start:p_end].copy_(q[..., :hd] | (q[..., hd:] << 4))
        else:
            self.k_q[layer_idx][:, p_start:p_end].copy_(q)

    def _quant_pack_v(self, layer_idx: int, p_start: int, v_block: torch.Tensor) -> None:
        n_p = v_block.shape[1]
        p_end = p_start + n_p
        hd = self.head_dim // 2
        if self.v_group64:
            v_lo, v_hi = v_block[..., :hd], v_block[..., hd:]
            for src, vm_buf, vs_buf, sl in [
                (v_lo, self.v_min_lo[layer_idx], self.v_scale_lo[layer_idx], slice(0, hd)),
                (v_hi, self.v_min_hi[layer_idx], self.v_scale_hi[layer_idx], slice(hd, self.head_dim)),
            ]:
                vmin, vmax = src.amin(dim=-1), src.amax(dim=-1)
                vsc = (vmax.float() - vmin.float()) / self.v_qmax
                vm_buf[:, p_start:p_end].copy_(vmin)
                vs_buf[:, p_start:p_end].copy_(vsc.to(torch.bfloat16))
            vml = self.v_min_lo[layer_idx][:, p_start:p_end].float().unsqueeze(-1)
            vsl = self.v_scale_lo[layer_idx][:, p_start:p_end].float().unsqueeze(-1)
            vmh = self.v_min_hi[layer_idx][:, p_start:p_end].float().unsqueeze(-1)
            vsh = self.v_scale_hi[layer_idx][:, p_start:p_end].float().unsqueeze(-1)
            inv_l = torch.where(vsl > 1e-8, 1.0 / vsl, torch.zeros_like(vsl))
            inv_h = torch.where(vsh > 1e-8, 1.0 / vsh, torch.zeros_like(vsh))
            ql = torch.round((v_lo.float() - vml) * inv_l).clamp(0, self.v_qmax).to(torch.uint8)
            qh = torch.round((v_hi.float() - vmh) * inv_h).clamp(0, self.v_qmax).to(torch.uint8)
            self.v_q[layer_idx][:, p_start:p_end].copy_(ql | (qh << 4))
        else:
            vmin, vmax = v_block.amin(dim=-1), v_block.amax(dim=-1)
            vsc = (vmax.float() - vmin.float()) / self.v_qmax
            self.v_min_lo[layer_idx][:, p_start:p_end].copy_(vmin)
            self.v_scale_lo[layer_idx][:, p_start:p_end].copy_(vsc.to(torch.bfloat16))
            vm_st = self.v_min_lo[layer_idx][:, p_start:p_end].float().unsqueeze(-1)
            vs_st = self.v_scale_lo[layer_idx][:, p_start:p_end].float().unsqueeze(-1)
            inv_sc = torch.where(vs_st > 1e-8, 1.0 / vs_st, torch.zeros_like(vs_st))
            q = torch.round((v_block.float() - vm_st) * inv_sc).clamp(0, self.v_qmax).to(torch.uint8)
            if self.v_bits == 4:
                self.v_q[layer_idx][:, p_start:p_end].copy_(q[..., :hd] | (q[..., hd:] << 4))
            else:
                self.v_q[layer_idx][:, p_start:p_end].copy_(q)

    def append_prefill(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> int:
        seq_len = int(k.shape[2])
        assert seq_len <= self.max_seq_len
        assert int(k.shape[0]) == self.batch_size
        n_full = seq_len // self.page_size
        tail = seq_len % self.page_size
        k0 = k.reshape(self.bh, seq_len, self.head_dim)
        v0 = v.reshape(self.bh, seq_len, self.head_dim)

        if n_full > 0:
            kf = k0[:, : n_full * self.page_size].view(self.bh, n_full, self.page_size, self.head_dim)
            vf = v0[:, : n_full * self.page_size].view(self.bh, n_full, self.page_size, self.head_dim)
            self._quant_pack_k(layer_idx, 0, kf)
            self._quant_pack_v(layer_idx, 0, vf)
            if self.sink_bf16:
                self.sink_k[layer_idx].copy_(kf[:, 0])
                self.sink_v[layer_idx].copy_(vf[:, 0])

        if tail > 0:
            kt, vt = k0[:, n_full * self.page_size :], v0[:, n_full * self.page_size :]
            self.tail_k[layer_idx][:, :tail].copy_(kt)
            self.tail_v[layer_idx][:, :tail].copy_(vt)
            self.tail_k[layer_idx][:, tail:].zero_()
            self.tail_v[layer_idx][:, tail:].zero_()
            if self.sink_bf16 and n_full == 0:
                self.sink_k[layer_idx][:, :tail].copy_(kt)
                self.sink_v[layer_idx][:, :tail].copy_(vt)
                self.sink_k[layer_idx][:, tail:].zero_()
                self.sink_v[layer_idx][:, tail:].zero_()
            tmin, tmax = kt.amin(dim=1), kt.amax(dim=1)
            self.page_mid[layer_idx][:, n_full].copy_((tmin + tmax) * 0.5)
            self.page_half[layer_idx][:, n_full].copy_((tmax - tmin) * 0.5)

        self.seq_lens[layer_idx] = seq_len
        return seq_len

    def append_decode_token(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> int:
        pos = self.seq_lens[layer_idx]
        pid = pos // self.page_size
        off = pos % self.page_size
        k1 = k.reshape(self.bh, self.head_dim)
        v1 = v.reshape(self.bh, self.head_dim)

        self.tail_k[layer_idx][:, off].copy_(k1)
        self.tail_v[layer_idx][:, off].copy_(v1)
        if off == 0 and self.page_size > 1:
            self.tail_k[layer_idx][:, 1:].zero_()
            self.tail_v[layer_idx][:, 1:].zero_()
        if self.sink_bf16 and pid == 0:
            self.sink_k[layer_idx][:, off].copy_(k1)
            self.sink_v[layer_idx][:, off].copy_(v1)
            if off == 0 and self.page_size > 1:
                self.sink_k[layer_idx][:, 1:].zero_()
                self.sink_v[layer_idx][:, 1:].zero_()

        if off == self.page_size - 1:
            kb = self.tail_k[layer_idx].unsqueeze(1)
            vb = self.tail_v[layer_idx].unsqueeze(1)
            self._quant_pack_k(layer_idx, pid, kb)
            self._quant_pack_v(layer_idx, pid, vb)

        self.seq_lens[layer_idx] = pos + 1
        return pos + 1

    def _run(self, layer_idx: int, q: torch.Tensor, top_ids: Optional[torch.Tensor]) -> torch.Tensor:
        seq_len = self.seq_lens[layer_idx]
        num_full_pages = seq_len // self.page_size
        num_active_pages = (seq_len + self.page_size - 1) // self.page_size
        use_topk = top_ids is not None
        num_items = int(top_ids.shape[1]) if use_topk else num_active_pages
        ns = min(self.topk_num_splits, max(1, num_items // 4)) if use_topk else self.full_num_splits
        t_ptr = top_ids if use_topk else self._dummy_top

        q2 = q.reshape(self.bq, self.head_dim)
        kq, vq = self.k_q[layer_idx], self.v_q[layer_idx]
        pm, ph = self.page_mid[layer_idx], self.page_half[layer_idx]
        vml, vsl = self.v_min_lo[layer_idx], self.v_scale_lo[layer_idx]
        vmh, vsh = self.v_min_hi[layer_idx], self.v_scale_hi[layer_idx]
        sk, sv = self.sink_k[layer_idx], self.sink_v[layer_idx]
        tk, tv = self.tail_k[layer_idx], self.tail_v[layer_idx]
        block_g = max(16, triton.next_power_of_2(self.groups))
        use_ozaki = True if self.ozaki_q is True else (False if self.ozaki_q is False else self._layer_needs_ozaki[layer_idx])

        if self.v_bits == 4:
            dualuse_v4_sink_g64_splitk_stage1[(self.bh, ns)](
                q2, kq, vq, pm, ph, vml, vsl, vmh, vsh, sk, sv, tk, tv, t_ptr,
                self.mid_m, self.mid_l, self.mid_o,
                seq_len, num_full_pages, num_items, self.sm_scale,
                q2.stride(0), q2.stride(1),
                kq.stride(0), kq.stride(1), kq.stride(2), kq.stride(3),
                vq.stride(0), vq.stride(1), vq.stride(2), vq.stride(3),
                pm.stride(0), pm.stride(1), pm.stride(2),
                ph.stride(0), ph.stride(1), ph.stride(2),
                vml.stride(0), vml.stride(1), vml.stride(2),
                vsl.stride(0), vsl.stride(1), vsl.stride(2),
                sk.stride(0), sk.stride(1), sk.stride(2),
                sv.stride(0), sv.stride(1), sv.stride(2),
                tk.stride(0), tk.stride(1), tk.stride(2),
                tv.stride(0), tv.stride(1), tv.stride(2),
                t_ptr.stride(0), t_ptr.stride(1),
                self.mid_m.stride(0), self.mid_m.stride(1), self.mid_m.stride(2),
                self.mid_l.stride(0), self.mid_l.stride(1), self.mid_l.stride(2),
                self.mid_o.stride(0), self.mid_o.stride(1), self.mid_o.stride(2), self.mid_o.stride(3),
                G=self.groups, BLOCK_G=block_g, PAGE_SIZE=self.page_size, HEAD_DIM=self.head_dim,
                NUM_SPLITS=ns, K_BITS=self.k_bits, USE_TOPK=use_topk,
                SINK_BF16=self.sink_bf16, V_GROUP64=self.v_group64, OZAKI_Q=use_ozaki,
                num_warps=4, num_stages=2,
            )
        else:
            dualuse_v8_sink_splitk_stage1[(self.bh, ns)](
                q2, kq, vq, pm, ph, vml, vsl, sk, sv, tk, tv, t_ptr,
                self.mid_m, self.mid_l, self.mid_o,
                seq_len, num_full_pages, num_items, self.sm_scale,
                q2.stride(0), q2.stride(1),
                kq.stride(0), kq.stride(1), kq.stride(2), kq.stride(3),
                vq.stride(0), vq.stride(1), vq.stride(2), vq.stride(3),
                pm.stride(0), pm.stride(1), pm.stride(2),
                ph.stride(0), ph.stride(1), ph.stride(2),
                vml.stride(0), vml.stride(1), vml.stride(2),
                vsl.stride(0), vsl.stride(1), vsl.stride(2),
                sk.stride(0), sk.stride(1), sk.stride(2),
                sv.stride(0), sv.stride(1), sv.stride(2),
                tk.stride(0), tk.stride(1), tk.stride(2),
                tv.stride(0), tv.stride(1), tv.stride(2),
                t_ptr.stride(0), t_ptr.stride(1),
                self.mid_m.stride(0), self.mid_m.stride(1), self.mid_m.stride(2),
                self.mid_l.stride(0), self.mid_l.stride(1), self.mid_l.stride(2),
                self.mid_o.stride(0), self.mid_o.stride(1), self.mid_o.stride(2), self.mid_o.stride(3),
                G=self.groups, BLOCK_G=block_g, PAGE_SIZE=self.page_size, HEAD_DIM=self.head_dim,
                NUM_SPLITS=ns, K_BITS=self.k_bits, USE_TOPK=use_topk, SINK_BF16=self.sink_bf16,
                OZAKI_Q=use_ozaki,
                num_warps=4, num_stages=2,
            )

        gqa_splitk_reduce[(self.bq,)](
            self.mid_m, self.mid_l, self.mid_o, self.out_buf,
            self.mid_m.stride(0), self.mid_m.stride(1), self.mid_m.stride(2),
            self.mid_l.stride(0), self.mid_l.stride(1), self.mid_l.stride(2),
            self.mid_o.stride(0), self.mid_o.stride(1), self.mid_o.stride(2), self.mid_o.stride(3),
            self.out_buf.stride(0), self.out_buf.stride(1),
            G=self.groups, HEAD_DIM=self.head_dim, NUM_SPLITS=ns,
            BLOCK_S=triton.next_power_of_2(ns), num_warps=4,
        )
        return self.out_buf.view(self.batch_size, self.h_q, 1, self.head_dim)

    def decode_full(self, layer_idx: int, q: torch.Tensor) -> torch.Tensor:
        return self._run(layer_idx, q, top_ids=None)

    def select_minimal_pin_pages(
        self, layer_idx: int, q: torch.Tensor, budget_tokens: int, pin_sink: int = 1, pin_win: int = 1
    ) -> torch.Tensor:
        seq_len = self.seq_lens[layer_idx]
        num_active_pages = (seq_len + self.page_size - 1) // self.page_size
        k_pages = max(1, (budget_tokens + self.page_size - 1) // self.page_size)
        if k_pages >= num_active_pages:
            return self._full_page_ids[:, :num_active_pages]
        q2 = q.reshape(self.bq, self.head_dim)
        pm, ph, sc = self.page_mid[layer_idx], self.page_half[layer_idx], self.scores
        block_g = max(16, triton.next_power_of_2(self.groups))
        block_p = 64
        grid = (self.bh, triton.cdiv(num_active_pages, block_p))
        quest_score_and_pin_fused_kernel[grid](
            q2, pm, ph, sc, num_active_pages, pin_sink, pin_win, self.sm_scale,
            q2.stride(0), q2.stride(1),
            pm.stride(0), pm.stride(1), pm.stride(2),
            ph.stride(0), ph.stride(1), ph.stride(2),
            sc.stride(0), sc.stride(1),
            G=self.groups, BLOCK_G=block_g, BLOCK_P=block_p, HEAD_DIM=self.head_dim, num_warps=4,
        )
        buf = self._topk_cache.get(k_pages)
        if buf is None:
            buf = (
                torch.empty((self.bh, k_pages), dtype=sc.dtype, device=self.device),
                torch.empty((self.bh, k_pages), dtype=torch.int64, device=self.device),
                torch.empty((self.bh, k_pages), dtype=torch.int32, device=self.device),
            )
            self._topk_cache[k_pages] = buf
        vals, idx64, idx32 = buf
        torch.topk(sc[:, :num_active_pages], k=k_pages, dim=-1, largest=True, sorted=False, out=(vals, idx64))
        idx32.copy_(idx64)
        return idx32

    def decode_paged_topk(self, layer_idx: int, q: torch.Tensor, top_ids: torch.Tensor) -> torch.Tensor:
        return self._run(layer_idx, q, top_ids=top_ids)

    def decode_minimal_pin_quest(
        self, layer_idx: int, q: torch.Tensor, budget_tokens: int = 512, pin_sink: int = 1, pin_win: int = 1
    ) -> torch.Tensor:
        if self.seq_lens[layer_idx] <= budget_tokens:
            return self.decode_full(layer_idx, q)
        top_ids = self.select_minimal_pin_pages(layer_idx, q, budget_tokens, pin_sink=pin_sink, pin_win=pin_win)
        return self._run(layer_idx, q, top_ids=top_ids)

    def dequantize_full_fp32(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = self.seq_lens[layer_idx]
        n_full = seq_len // self.page_size
        tail = seq_len % self.page_size
        hd = self.head_dim // 2
        ks, vs = [], []
        if n_full > 0:
            kp = self.k_q[layer_idx][:, :n_full]
            kq = torch.cat([(kp & 0x0F), ((kp >> 4) & 0x0F)], dim=-1).float() if self.k_bits == 4 else kp.float()
            mid, half = self.page_mid[layer_idx][:, :n_full].float(), self.page_half[layer_idx][:, :n_full].float()
            k_dec = (mid - half).unsqueeze(2) + kq * ((2.0 * half) / self.k_qmax).unsqueeze(2)

            vp = self.v_q[layer_idx][:, :n_full]
            if self.v_group64:
                vl = (vp & 0x0F).float() * self.v_scale_lo[layer_idx][:, :n_full].float().unsqueeze(-1) + self.v_min_lo[layer_idx][:, :n_full].float().unsqueeze(-1)
                vh = ((vp >> 4) & 0x0F).float() * self.v_scale_hi[layer_idx][:, :n_full].float().unsqueeze(-1) + self.v_min_hi[layer_idx][:, :n_full].float().unsqueeze(-1)
                v_dec = torch.cat([vl, vh], dim=-1)
            else:
                vq = torch.cat([(vp & 0x0F), ((vp >> 4) & 0x0F)], dim=-1).float() if self.v_bits == 4 else vp.float()
                vmin = self.v_min_lo[layer_idx][:, :n_full].float().unsqueeze(-1)
                vsc = self.v_scale_lo[layer_idx][:, :n_full].float().unsqueeze(-1)
                v_dec = vmin + vq * vsc

            if self.sink_bf16:
                k_dec[:, 0] = self.sink_k[layer_idx].float()
                v_dec[:, 0] = self.sink_v[layer_idx].float()

            ks.append(k_dec.reshape(self.bh, n_full * self.page_size, self.head_dim))
            vs.append(v_dec.reshape(self.bh, n_full * self.page_size, self.head_dim))
        if tail > 0:
            ks.append(self.tail_k[layer_idx][:, :tail].float())
            vs.append(self.tail_v[layer_idx][:, :tail].float())
        return (
            torch.cat(ks, dim=1).view(self.batch_size, self.h_kv, seq_len, self.head_dim),
            torch.cat(vs, dim=1).view(self.batch_size, self.h_kv, seq_len, self.head_dim),
        )
