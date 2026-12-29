"""Variable-length continuous-batching physical block-table KV cache (v0.3.0).

Supports:
  - Dynamic physical block pool with O(1) free-list alloc/free
  - Arbitrary ragged sequence lengths inside a single fused Triton decode launch
  - Copy-on-Write (`fork_prefix`) prefix sharing with exact per-block refcounts
  - Zero-extra-K-metadata DualUse-BBox quantization (`page_size in (16, 32)`, `k_bits in (4, 8)`, `v_bits=4`)
  - Lossless BF16 per-slot Sink page 0 + Hot Tail page (immune to NaN poisoning)
  - Optional poisoning of freed physical blocks for security/crosstalk fuzzing
"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import triton

from .cuda_wpg_backend import (
    launch_wpg_cg_step,
    launch_wpg_decode,
    recommended_wpg_num_splits,
    wpg_is_available,
)
from .triton_kernels import (
    dualuse_v4_block_table_causal_chunk_stage1,
    dualuse_v4_block_table_splitk_stage1,
    gqa_splitk_reduce,
    quest_block_table_score_and_pin_kernel,
    ragged_append_bf16_sink_tail_kernel,
)


class PagedBlockTableQuantKVCache:
    """Unified physical block-table quantized paged KV cache for continuous batching on GB10."""

    def __init__(
        self,
        num_layers: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int = 128,
        *,
        num_blocks: int = 2048,
        max_num_seqs: int = 16,
        max_blocks_per_seq: int = 1024,
        page_size: int = 32,
        k_bits: int = 4,
        sink_bf16: bool = True,
        v_group64: bool = True,
        full_num_splits: int = 16,
        topk_num_splits: int = 8,
        ozaki_q: Union[str, bool] = "auto",
        ozaki_half_threshold: float = 32.0,
        device: str = "cuda",
    ):
        assert head_dim in (128, 256) and page_size in (16, 32)
        assert k_bits in (4, 8)
        assert num_q_heads % num_kv_heads == 0
        assert ozaki_q in ("auto", True, False)
        self.ozaki_q = ozaki_q
        self.ozaki_half_threshold = float(ozaki_half_threshold)
        self._layer_needs_ozaki: List[bool] = [False] * int(num_layers)
        self._layer_needs_spec_bf16: List[bool] = [False] * int(num_layers)

        self.num_layers = int(num_layers)
        self.h_q = int(num_q_heads)
        self.h_kv = int(num_kv_heads)
        self.groups = self.h_q // self.h_kv
        self.head_dim = int(head_dim)
        self.num_blocks = int(num_blocks)
        self.max_num_seqs = int(max_num_seqs)
        self.max_blocks_per_seq = int(max_blocks_per_seq)
        self.page_size = int(page_size)
        self.k_bits = int(k_bits)
        self.v_bits = 4
        self.sink_bf16 = bool(sink_bf16)
        self.v_group64 = bool(v_group64)
        self.k_qmax = 15.0 if self.k_bits == 4 else 255.0
        self.v_qmax = 15.0
        self.k_pack_dim = self.head_dim // 2 if self.k_bits == 4 else self.head_dim
        self.v_pack_dim = self.head_dim // 2
        self.full_num_splits = int(full_num_splits)
        self.topk_num_splits = int(topk_num_splits)
        self.sm_scale = 1.0 / math.sqrt(self.head_dim)
        self.device = device

        # Physical pools: [num_blocks, h_kv, ...]
        self.k_q: List[torch.Tensor] = [
            torch.empty((self.num_blocks, self.h_kv, self.page_size, self.k_pack_dim), dtype=torch.uint8, device=device)
            for _ in range(self.num_layers)
        ]
        self.v_q: List[torch.Tensor] = [
            torch.empty((self.num_blocks, self.h_kv, self.page_size, self.v_pack_dim), dtype=torch.uint8, device=device)
            for _ in range(self.num_layers)
        ]
        self.page_mid: List[torch.Tensor] = [
            torch.empty((self.num_blocks, self.h_kv, self.head_dim), dtype=torch.bfloat16, device=device)
            for _ in range(self.num_layers)
        ]
        self.page_half: List[torch.Tensor] = [
            torch.empty((self.num_blocks, self.h_kv, self.head_dim), dtype=torch.bfloat16, device=device)
            for _ in range(self.num_layers)
        ]
        self.v_min_lo: List[torch.Tensor] = [
            torch.empty((self.num_blocks, self.h_kv, self.page_size), dtype=torch.bfloat16, device=device)
            for _ in range(self.num_layers)
        ]
        self.v_scale_lo: List[torch.Tensor] = [
            torch.empty((self.num_blocks, self.h_kv, self.page_size), dtype=torch.bfloat16, device=device)
            for _ in range(self.num_layers)
        ]
        self.v_min_hi: List[torch.Tensor] = [
            torch.empty((self.num_blocks, self.h_kv, self.page_size), dtype=torch.bfloat16, device=device)
            if self.v_group64
            else self.v_min_lo[li]
            for li in range(self.num_layers)
        ]
        self.v_scale_hi: List[torch.Tensor] = [
            torch.empty((self.num_blocks, self.h_kv, self.page_size), dtype=torch.bfloat16, device=device)
            if self.v_group64
            else self.v_scale_lo[li]
            for li in range(self.num_layers)
        ]

        # Lightweight per-slot lossless BF16 Sink page 0 & Hot Tail page (never shared across forks!)
        self.sink_k: List[torch.Tensor] = [
            torch.zeros((self.max_num_seqs, self.h_kv, self.page_size, self.head_dim), dtype=torch.bfloat16, device=device)
            for _ in range(self.num_layers)
        ]
        self.sink_v: List[torch.Tensor] = [
            torch.zeros((self.max_num_seqs, self.h_kv, self.page_size, self.head_dim), dtype=torch.bfloat16, device=device)
            for _ in range(self.num_layers)
        ]
        self.tail_k: List[torch.Tensor] = [
            torch.zeros((self.max_num_seqs, self.h_kv, self.page_size, self.head_dim), dtype=torch.bfloat16, device=device)
            for _ in range(self.num_layers)
        ]
        self.tail_v: List[torch.Tensor] = [
            torch.zeros((self.max_num_seqs, self.h_kv, self.page_size, self.head_dim), dtype=torch.bfloat16, device=device)
            for _ in range(self.num_layers)
        ]

        # Unified block table & allocator state
        self.block_table = torch.full((self.max_num_seqs, self.max_blocks_per_seq), -1, dtype=torch.int32, device=device)
        self._free_blocks: List[int] = list(range(self.num_blocks - 1, -1, -1))
        self.ref_counts: List[int] = [0] * self.num_blocks
        self._free_slots: List[int] = list(range(self.max_num_seqs - 1, -1, -1))
        self.req_to_slot: Dict[str, int] = {}
        self.slot_blocks: Dict[str, Dict[int, int]] = {}  # req_id -> {logical_page: phys_block}
        self._layer_seq_lens: List[Dict[str, int]] = [{} for _ in range(self.num_layers)]
        self._pending_prefill_blocks: Dict[str, List[Tuple[int, int]]] = {}
        self._pending_append_block: Dict[str, Tuple[int, int]] = {}

        # Scratch buffers sized for max_num_seqs
        max_bh = self.max_num_seqs * self.h_kv
        max_bq = self.max_num_seqs * self.h_q
        max_s = max(
            self.full_num_splits,
            self.topk_num_splits,
            49 if (self.head_dim in (128, 256) and 1 <= self.groups <= 16) else 0,
        )
        # Per-layer atomic GPU OZAKI_Q flags (zero sync!) + pinned host shadow for async polling
        self.ozaki_flags_gpu = torch.zeros((self.num_layers,), dtype=torch.int32, device=device)
        # Separate flag for spec-verify direct FP8: trips on |mid| + half > threshold without slowing dualuse_wpg
        self.spec_fp8_unsafe_flags_gpu = torch.zeros((self.num_layers,), dtype=torch.int32, device=device)
        self._ozaki_flags_cpu = torch.zeros((self.num_layers,), dtype=torch.int32, pin_memory=torch.cuda.is_available())
        self._ozaki_poll_ev: Optional[torch.cuda.Event] = None
        self._max_splits = max_s
        self.mid_m = torch.empty((max_bh, max_s, self.groups), dtype=torch.float32, device=device)
        self.mid_l = torch.empty((max_bh, max_s, self.groups), dtype=torch.float32, device=device)
        self.mid_o = torch.empty((max_bh, max_s, self.groups, self.head_dim), dtype=torch.float32, device=device)
        self.scores = torch.empty((max_bh, self.max_blocks_per_seq), dtype=torch.float32, device=device)
        self.out_buf = torch.empty((max_bq, self.head_dim), dtype=torch.bfloat16, device=device)
        self._dummy_top = torch.zeros((max_bh, 1), dtype=torch.int32, device=device)
        self._topk_cache: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        # Persistent metadata staging buffers: 4 rows [slots, slens_pre, slens_post, nitems] -> 1 H2D copy per decode step!
        self._step_meta_gpu = torch.empty((4, self.max_num_seqs), dtype=torch.int32, device=device)
        self._step_meta_cpu = torch.empty((4, self.max_num_seqs), dtype=torch.int32)
        self._prepared: Optional[Dict[str, Any]] = None
        # Optional CUDA-Graph static buffers (allocated via `init_cuda_graph_state`)
        self._cg_max_bs: int = 0
        self._cg_meta_gpu: Optional[torch.Tensor] = None
        self._cg_meta_cpu: Optional[torch.Tensor] = None
        self._cg_out: Optional[torch.Tensor] = None
        self._cg_topk_cache: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    # ------------------------------------------------------------------
    # CUDA-Graph Static State & Zero-Sync Decode Step (v0.6.0 / Phase 14)
    # ------------------------------------------------------------------
    def init_cuda_graph_state(self, max_bs: int) -> None:
        """Pre-allocate static GPU buffers for CUDA-Graph capture & replay."""
        max_bs = int(max_bs)
        assert max_bs > 0 and max_bs <= self.max_num_seqs
        if self._cg_meta_gpu is not None and self._cg_max_bs >= max_bs:
            return
        self._cg_max_bs = max_bs
        # Rows: 0=slots, 1=slens_pre, 2=slens_post, 3=nitems, 4=seal_phys (-1 = no seal)
        self._cg_meta_gpu = torch.full((5, max_bs), -1, dtype=torch.int32, device=self.device)
        self._cg_meta_cpu = torch.full((5, max_bs), -1, dtype=torch.int32)
        self._cg_out = torch.empty((max_bs * self.h_q, self.head_dim), dtype=torch.bfloat16, device=self.device)

    def stage_cuda_graph_decode_step(
        self,
        req_ids: Sequence[Optional[str]],
        seq_lens_pre: Optional[Sequence[int]] = None,
        *,
        use_quest: bool = False,
        budget_tokens: int = 2048,
        update_logical_lens: bool = True,
    ) -> Dict[str, Any]:
        """Run OUTSIDE `graph.capture()` (per-step metadata staging + sealing block alloc).

        `req_ids` may contain `None` entries for padded CUDA-Graph rows (masked with `slot=-1`).
        Copies all 5 int32 metadata vectors in ONE H2D transfer.
        """
        bsz = len(req_ids)
        if self._cg_meta_gpu is None or bsz > self._cg_max_bs:
            self.init_cuda_graph_state(max(bsz, self.max_num_seqs))
        assert self._cg_meta_cpu is not None and self._cg_meta_gpu is not None

        cpu = self._cg_meta_cpu
        max_ap = 1
        k_pages = max(1, (budget_tokens + self.page_size - 1) // self.page_size)
        for bi, rid in enumerate(req_ids):
            if rid is None:
                cpu[0, bi] = -1
                cpu[1, bi] = 0
                cpu[2, bi] = 0
                cpu[3, bi] = 0
                cpu[4, bi] = -1
                continue
            slot = self.req_to_slot[rid]
            s_pre = int(self._layer_seq_lens[0][rid] if seq_lens_pre is None else seq_lens_pre[bi])
            lp = s_pre // self.page_size
            off = s_pre % self.page_size
            assert lp < self.max_blocks_per_seq, f"req {rid} exceeded max_blocks_per_seq"
            s_post = s_pre + 1
            ap = (s_post + self.page_size - 1) // self.page_size
            if ap > max_ap:
                max_ap = ap
            seal_bid = -1
            if off == self.page_size - 1 and not (self.sink_bf16 and lp == 0):
                # Allocate physical block for the sealing page once per step.
                existing = self.slot_blocks[rid].get(lp)
                if existing is None:
                    existing = self._alloc_block()
                    self.slot_blocks[rid][lp] = existing
                    self.block_table[slot, lp] = existing
                seal_bid = existing
            cpu[0, bi] = slot
            cpu[1, bi] = s_pre
            cpu[2, bi] = s_post
            cpu[3, bi] = min(k_pages, ap) if use_quest else ap
            cpu[4, bi] = seal_bid
            if update_logical_lens:
                for li in range(self.num_layers):
                    self._layer_seq_lens[li][rid] = s_post

        self._cg_meta_gpu[:, :bsz].copy_(cpu[:, :bsz], non_blocking=False)
        return {
            "bsz": bsz,
            "max_ap": max_ap,
            "k_pages": k_pages,
            "eff_quest": bool(use_quest and max_ap > k_pages),
        }

    def poll_ozaki_flags_async(self) -> List[bool]:
        """Non-blocking async telemetry sync of GPU `ozaki_flags_gpu` -> host `_layer_needs_ozaki`."""
        if not torch.cuda.is_available():
            return list(self._layer_needs_ozaki)
        if self._ozaki_poll_ev is not None:
            if self._ozaki_poll_ev.query():
                vals = self._ozaki_flags_cpu.tolist()
                for li, v in enumerate(vals):
                    if v:
                        self._layer_needs_ozaki[li] = True
                self._ozaki_poll_ev = None
        if self._ozaki_poll_ev is None:
            self._ozaki_flags_cpu.copy_(self.ozaki_flags_gpu, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
            self._ozaki_poll_ev = ev
        return list(self._layer_needs_ozaki)

    def decode_step_cuda_graph(
        self,
        layer_idx: int,
        q_step: torch.Tensor,
        k_step: torch.Tensor,
        v_step: torch.Tensor,
        bsz: int,
        *,
        use_quest: bool = False,
        budget_tokens: int = 2048,
        pin_sink: int = 1,
        pin_win: int = 1,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """100% CUDA-Graph capture-safe append + conditional quant-seal + decode + reduce.

        ZERO `.item()`, ZERO `.cpu()`, ZERO `torch.empty()`, ZERO `.clone()` inside graph capture!
        Accelerated on the generalized `head_dim in {128, 256}, 1 <= G <= 16` CUDA warp-per-g backend.
        """
        assert self._cg_meta_gpu is not None and self._cg_out is not None, "Call init_cuda_graph_state(max_bs) first"
        assert self.head_dim in (128, 256) and 1 <= self.groups <= 16 and self.sink_bf16 and self.v_group64
        assert bsz <= self._cg_max_bs

        bh = bsz * self.h_kv
        bq = bsz * self.h_q
        q2 = q_step.reshape(bq, self.head_dim)
        k3 = k_step.view(bsz, self.h_kv, self.head_dim) if k_step.ndim == 4 else (k_step if (k_step.ndim == 3 and k_step.stride(2) == 1) else k_step.reshape(bsz, self.h_kv, self.head_dim))
        v3 = v_step.view(bsz, self.h_kv, self.head_dim) if v_step.ndim == 4 else (v_step if (v_step.ndim == 3 and v_step.stride(2) == 1) else v_step.reshape(bsz, self.h_kv, self.head_dim))
        slots_t = self._cg_meta_gpu[0, :bsz]
        slens_pre_t = self._cg_meta_gpu[1, :bsz]
        slens_post_t = self._cg_meta_gpu[2, :bsz]
        nitems_t = self._cg_meta_gpu[3, :bsz]
        seal_phys_t = self._cg_meta_gpu[4, :bsz]
        out_b = self._cg_out[:bq] if out is None else out.view(bq, self.head_dim)

        oz_spec: Union[str, bool] = (
            "auto" if (self.ozaki_q == "auto" and self.k_bits == 4)
            else (True if self.ozaki_q is True else False)
        )
        k_pages = max(1, (budget_tokens + self.page_size - 1) // self.page_size)
        if use_quest:
            # Static max_blocks_per_seq score buffer for graph-address stability.
            pm, ph = self.page_mid[layer_idx], self.page_half[layer_idx]
            sc = self.scores[:bh]
            max_ap = self.max_blocks_per_seq
            block_p = 64
            block_g = max(16, triton.next_power_of_2(self.groups))
            quest_block_table_score_and_pin_kernel[(bh, triton.cdiv(max_ap, block_p))](
                q2, pm, ph, sc, slots_t, slens_post_t, self.block_table,
                max_ap, pin_sink, pin_win, self.sm_scale,
                q2.stride(0), q2.stride(1),
                pm.stride(0), pm.stride(1), pm.stride(2),
                ph.stride(0), ph.stride(1), ph.stride(2),
                sc.stride(0), sc.stride(1),
                self.block_table.stride(0), self.block_table.stride(1),
                H_KV=self.h_kv, G=self.groups, BLOCK_G=block_g, BLOCK_P=block_p,
                PAGE_SIZE=self.page_size, HEAD_DIM=self.head_dim, SINK_BF16=self.sink_bf16,
                num_warps=4,
            )
            key = (bh, k_pages)
            buf = self._cg_topk_cache.get(key)
            if buf is None:
                raise RuntimeError(f"Pre-warm _cg_topk_cache for (bh={bh}, k_pages={k_pages}) before CUDA-Graph capture")
            vals, idx64, idx32 = buf
            torch.topk(sc[:, :max_ap], k=k_pages, dim=-1, largest=True, sorted=False, out=(vals, idx64))
            idx32.copy_(idx64)
            t_ptr = idx32
            cuda_ns = min(self._max_splits - 1, recommended_wpg_num_splits(bsz, use_topk=True, k_pages=k_pages))
        else:
            t_ptr = self._dummy_top[:bh]
            cuda_ns = min(self._max_splits - 1, recommended_wpg_num_splits(bsz, use_topk=False))

        ok = launch_wpg_cg_step(
            q2=q2, k_step=k3, v_step=v3,
            kq=self.k_q[layer_idx], vq=self.v_q[layer_idx],
            pm=self.page_mid[layer_idx], ph=self.page_half[layer_idx],
            vml=self.v_min_lo[layer_idx], vsl=self.v_scale_lo[layer_idx],
            vmh=self.v_min_hi[layer_idx], vsh=self.v_scale_hi[layer_idx],
            sk=self.sink_k[layer_idx], sv=self.sink_v[layer_idx],
            tk=self.tail_k[layer_idx], tv=self.tail_v[layer_idx],
            slots_t=slots_t, slens_pre_t=slens_pre_t, slens_post_t=slens_post_t,
            nitems_t=nitems_t, seal_phys_t=seal_phys_t,
            block_table=self.block_table, topk_idx=t_ptr,
            mid_m=self.mid_m[:bh], mid_l=self.mid_l[:bh], mid_o=self.mid_o[:bh],
            out_b=out_b,
            bh=bh, h_kv=self.h_kv, groups=self.groups, head_dim=self.head_dim,
            num_splits=cuda_ns,
            page_size=self.page_size, k_bits=self.k_bits,
            use_topk=use_quest, ozaki_q=oz_spec, sm_scale=self.sm_scale,
            ozaki_flag_gpu=self.ozaki_flags_gpu[layer_idx : layer_idx + 1],
            ozaki_thresh=self.ozaki_half_threshold,
        )
        assert ok, "CUDA warp-per-g backend failed to launch in CUDA Graph"
        return out_b.view(bsz, self.h_q, 1, self.head_dim)

    # ------------------------------------------------------------------
    # Physical Block Allocator & Request Lifecycle
    # ------------------------------------------------------------------
    def _alloc_block(self) -> int:
        if not self._free_blocks:
            raise RuntimeError("PagedBlockTableQuantKVCache OOM: physical block pool exhausted")
        bid = self._free_blocks.pop()
        assert self.ref_counts[bid] == 0
        self.ref_counts[bid] = 1
        return bid

    def _free_block_ref(self, bid: int, *, poison_freed: bool = False) -> None:
        assert self.ref_counts[bid] > 0, f"double-free detected on block {bid}"
        self.ref_counts[bid] -= 1
        if self.ref_counts[bid] == 0:
            if poison_freed:
                for li in range(self.num_layers):
                    self.k_q[li][bid].fill_(0xFF)
                    self.v_q[li][bid].fill_(0xFF)
                    self.page_mid[li][bid].fill_(float("nan"))
                    self.page_half[li][bid].fill_(float("nan"))
                    self.v_min_lo[li][bid].fill_(float("nan"))
                    self.v_scale_lo[li][bid].fill_(float("nan"))
                    if self.v_group64:
                        self.v_min_hi[li][bid].fill_(float("nan"))
                        self.v_scale_hi[li][bid].fill_(float("nan"))
            self._free_blocks.append(bid)

    def allocate_request(self, req_id: str) -> int:
        if req_id in self.req_to_slot:
            return self.req_to_slot[req_id]
        if not self._free_slots:
            raise RuntimeError("PagedBlockTableQuantKVCache: max_num_seqs reached")
        slot = self._free_slots.pop()
        self.req_to_slot[req_id] = slot
        self.slot_blocks[req_id] = {}
        self.block_table[slot].fill_(-1)
        for li in range(self.num_layers):
            self._layer_seq_lens[li][req_id] = 0
        return slot

    def free_request(self, req_id: str, *, poison_freed: bool = False) -> None:
        if req_id not in self.req_to_slot:
            return
        slot = self.req_to_slot.pop(req_id)
        blocks = self.slot_blocks.pop(req_id, {})
        for _lp, bid in blocks.items():
            self._free_block_ref(bid, poison_freed=poison_freed)
        self.block_table[slot].fill_(-1)
        if poison_freed:
            for li in range(self.num_layers):
                self.sink_k[li][slot].fill_(float("nan"))
                self.sink_v[li][slot].fill_(float("nan"))
                self.tail_k[li][slot].fill_(float("nan"))
                self.tail_v[li][slot].fill_(float("nan"))
        for li in range(self.num_layers):
            self._layer_seq_lens[li].pop(req_id, None)
        self._pending_prefill_blocks.pop(req_id, None)
        self._pending_append_block.pop(req_id, None)
        self._prepared = None
        self._free_slots.append(slot)
        if not self.req_to_slot:
            self._layer_needs_ozaki = [False] * self.num_layers
            self._layer_needs_spec_bf16 = [False] * self.num_layers
            self.ozaki_flags_gpu.zero_()
            self.spec_fp8_unsafe_flags_gpu.zero_()
            self._ozaki_poll_ev = None

    def fork_prefix(self, src_req_id: str, dst_req_id: str) -> int:
        """Copy-on-Write prefix share: zero physical KV block copies, clones only lightweight sink/tail slots."""
        if src_req_id not in self.req_to_slot:
            raise KeyError(f"Unknown source req_id: {src_req_id!r}")
        if dst_req_id in self.req_to_slot:
            raise ValueError(f"Destination req_id already exists: {dst_req_id!r}")
        dst_slot = self.allocate_request(dst_req_id)
        src_slot = self.req_to_slot[src_req_id]

        # Share all immutable full quantized pages via refcount increment.
        src_blocks = dict(self.slot_blocks[src_req_id])
        self.slot_blocks[dst_req_id] = src_blocks
        self.block_table[dst_slot].copy_(self.block_table[src_slot])
        for _lp, bid in src_blocks.items():
            self.ref_counts[bid] += 1

        # Clone lightweight per-slot BF16 sink & hot tail across all layers.
        for li in range(self.num_layers):
            self._layer_seq_lens[li][dst_req_id] = self._layer_seq_lens[li][src_req_id]
            self.sink_k[li][dst_slot].copy_(self.sink_k[li][src_slot])
            self.sink_v[li][dst_slot].copy_(self.sink_v[li][src_slot])
            self.tail_k[li][dst_slot].copy_(self.tail_k[li][src_slot])
            self.tail_v[li][dst_slot].copy_(self.tail_v[li][src_slot])
        self._prepared = None
        return dst_slot

    def seq_len(self, req_id: str, layer_idx: int = 0) -> int:
        return int(self._layer_seq_lens[layer_idx][req_id])

    # ------------------------------------------------------------------
    # Quantize & Pack Helpers (bit-identical math to DualUseQuantPagedKVCache)
    # ------------------------------------------------------------------
    def _quant_pack_k_pages(self, layer_idx: int, phys_ids: List[int], kf: torch.Tensor) -> None:
        # kf: (N, h_kv, page_size, head_dim)
        if not phys_ids:
            return
        kmin, kmax = kf.amin(dim=2), kf.amax(dim=2)
        mid_bf16 = ((kmin + kmax) * 0.5).to(torch.bfloat16)
        half_bf16 = ((kmax - kmin) * 0.5).to(torch.bfloat16)

        m_st = mid_bf16.float()
        h_st = half_bf16.float()
        kmin_st = m_st - h_st
        ksc_st = (2.0 * h_st) / self.k_qmax
        inv_sc = torch.where(ksc_st > 1e-8, 1.0 / ksc_st, torch.zeros_like(ksc_st))
        kq = torch.round((kf.float() - kmin_st.unsqueeze(2)) * inv_sc.unsqueeze(2)).clamp(0, self.k_qmax).to(torch.uint8)
        if self.k_bits == 4:
            hd = self.head_dim // 2
            packed = kq[..., :hd] | (kq[..., hd:] << 4)
        else:
            packed = kq
        idx_t = torch.tensor(phys_ids, device=self.device, dtype=torch.long)
        self.page_mid[layer_idx].index_copy_(0, idx_t, mid_bf16)
        self.page_half[layer_idx].index_copy_(0, idx_t, half_bf16)
        self.k_q[layer_idx].index_copy_(0, idx_t, packed)
        if self.ozaki_q == "auto" and not self._layer_needs_ozaki[layer_idx]:
            if bool((half_bf16 > self.ozaki_half_threshold).any().item()):
                self._layer_needs_ozaki[layer_idx] = True
                self.ozaki_flags_gpu[layer_idx].fill_(1)
                self._layer_needs_spec_bf16[layer_idx] = True
                self.spec_fp8_unsafe_flags_gpu[layer_idx].fill_(1)
        if self.ozaki_q == "auto" and not self._layer_needs_spec_bf16[layer_idx]:
            if bool(((mid_bf16.abs() + half_bf16) > self.ozaki_half_threshold).any().item()):
                self._layer_needs_spec_bf16[layer_idx] = True
                self.spec_fp8_unsafe_flags_gpu[layer_idx].fill_(1)

    def _quant_pack_v_pages(self, layer_idx: int, phys_ids: List[int], vf: torch.Tensor) -> None:
        # vf: (N, h_kv, page_size, head_dim)
        if not phys_ids:
            return
        idx_t = torch.tensor(phys_ids, device=self.device, dtype=torch.long)
        hd = self.head_dim // 2
        if self.v_group64:
            v_lo, v_hi = vf[..., :hd], vf[..., hd:]
            vmin_l, vmax_l = v_lo.amin(dim=-1), v_lo.amax(dim=-1)
            vmin_h, vmax_h = v_hi.amin(dim=-1), v_hi.amax(dim=-1)
            vml_bf16 = vmin_l.to(torch.bfloat16)
            vsl_bf16 = ((vmax_l.float() - vmin_l.float()) / self.v_qmax).to(torch.bfloat16)
            vmh_bf16 = vmin_h.to(torch.bfloat16)
            vsh_bf16 = ((vmax_h.float() - vmin_h.float()) / self.v_qmax).to(torch.bfloat16)

            vml = vml_bf16.float().unsqueeze(-1)
            vsl = vsl_bf16.float().unsqueeze(-1)
            vmh = vmh_bf16.float().unsqueeze(-1)
            vsh = vsh_bf16.float().unsqueeze(-1)
            inv_l = torch.where(vsl > 1e-8, 1.0 / vsl, torch.zeros_like(vsl))
            inv_h = torch.where(vsh > 1e-8, 1.0 / vsh, torch.zeros_like(vsh))
            ql = torch.round((v_lo.float() - vml) * inv_l).clamp(0, self.v_qmax).to(torch.uint8)
            qh = torch.round((v_hi.float() - vmh) * inv_h).clamp(0, self.v_qmax).to(torch.uint8)
            self.v_min_lo[layer_idx].index_copy_(0, idx_t, vml_bf16)
            self.v_scale_lo[layer_idx].index_copy_(0, idx_t, vsl_bf16)
            self.v_min_hi[layer_idx].index_copy_(0, idx_t, vmh_bf16)
            self.v_scale_hi[layer_idx].index_copy_(0, idx_t, vsh_bf16)
            self.v_q[layer_idx].index_copy_(0, idx_t, ql | (qh << 4))
        else:
            vmin, vmax = vf.amin(dim=-1), vf.amax(dim=-1)
            vm_bf16 = vmin.to(torch.bfloat16)
            vs_bf16 = ((vmax.float() - vmin.float()) / self.v_qmax).to(torch.bfloat16)
            vm_st = vm_bf16.float().unsqueeze(-1)
            vs_st = vs_bf16.float().unsqueeze(-1)
            inv_sc = torch.where(vs_st > 1e-8, 1.0 / vs_st, torch.zeros_like(vs_st))
            q = torch.round((vf.float() - vm_st) * inv_sc).clamp(0, self.v_qmax).to(torch.uint8)
            self.v_min_lo[layer_idx].index_copy_(0, idx_t, vm_bf16)
            self.v_scale_lo[layer_idx].index_copy_(0, idx_t, vs_bf16)
            self.v_q[layer_idx].index_copy_(0, idx_t, q[..., :hd] | (q[..., hd:] << 4))

    # ------------------------------------------------------------------
    # Prefill & Ragged Decode Append
    # ------------------------------------------------------------------
    def prefill_request(self, req_id: str, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> int:
        """Prefill one request `(1, h_kv, L, D)` of arbitrary length `L >= 1`."""
        slot = self.allocate_request(req_id)
        seq_len = int(k.shape[2])
        assert seq_len >= 1
        n_full = seq_len // self.page_size
        tail = seq_len % self.page_size
        max_needed_lp = (seq_len + self.page_size - 1) // self.page_size
        assert max_needed_lp <= self.max_blocks_per_seq, f"seq_len {seq_len} exceeds max_blocks_per_seq={self.max_blocks_per_seq}"

        k0 = k[0].permute(1, 0, 2).contiguous()  # (L, h_kv, D)
        v0 = v[0].permute(1, 0, 2).contiguous()

        # Logical pages requiring physical quantized storage.
        start_lp = 1 if self.sink_bf16 else 0
        quant_lps = list(range(start_lp, n_full))

        if layer_idx == 0:
            # Allocate blocks once per request on layer 0 (or fail cleanly without leaking on OOM!).
            new_allocs: List[Tuple[int, int]] = []
            try:
                for lp in quant_lps:
                    bid = self._alloc_block()
                    new_allocs.append((lp, bid))
            except Exception:
                for _lp, bid in new_allocs:
                    self._free_block_ref(bid)
                raise
            for lp, bid in new_allocs:
                self.slot_blocks[req_id][lp] = bid
                self.block_table[slot, lp] = bid
            self._pending_prefill_blocks[req_id] = new_allocs

        phys_ids = [self.slot_blocks[req_id][lp] for lp in quant_lps]
        if phys_ids:
            kf_all = k0[: n_full * self.page_size].view(n_full, self.page_size, self.h_kv, self.head_dim).permute(0, 2, 1, 3)
            vf_all = v0[: n_full * self.page_size].view(n_full, self.page_size, self.h_kv, self.head_dim).permute(0, 2, 1, 3)
            kf = kf_all[start_lp:]
            vf = vf_all[start_lp:]
            self._quant_pack_k_pages(layer_idx, phys_ids, kf)
            self._quant_pack_v_pages(layer_idx, phys_ids, vf)

        if self.sink_bf16:
            if n_full > 0:
                self.sink_k[layer_idx][slot].copy_(k0[: self.page_size].permute(1, 0, 2))
                self.sink_v[layer_idx][slot].copy_(v0[: self.page_size].permute(1, 0, 2))
            elif tail > 0:
                self.sink_k[layer_idx][slot, :, :tail].copy_(k0[:tail].permute(1, 0, 2))
                self.sink_v[layer_idx][slot, :, :tail].copy_(v0[:tail].permute(1, 0, 2))
                self.sink_k[layer_idx][slot, :, tail:].zero_()
                self.sink_v[layer_idx][slot, :, tail:].zero_()

        if tail > 0:
            self.tail_k[layer_idx][slot, :, :tail].copy_(k0[n_full * self.page_size :].permute(1, 0, 2))
            self.tail_v[layer_idx][slot, :, :tail].copy_(v0[n_full * self.page_size :].permute(1, 0, 2))
            self.tail_k[layer_idx][slot, :, tail:].zero_()
            self.tail_v[layer_idx][slot, :, tail:].zero_()
        else:
            self.tail_k[layer_idx][slot].zero_()
            self.tail_v[layer_idx][slot].zero_()

        self._layer_seq_lens[layer_idx][req_id] = seq_len
        self._prepared = None
        return seq_len

    def extend_request(self, req_id: str, layer_idx: int, k_chunk: torch.Tensor, v_chunk: torch.Tensor) -> int:
        """Vectorized multi-token append `(1, h_kv, M, D)` at arbitrary starting alignment; matches M single-token steps bit-for-bit."""
        if req_id not in self.req_to_slot:
            raise KeyError(f"Unknown req_id: {req_id!r}")
        slot = self.req_to_slot[req_id]
        pos = self._layer_seq_lens[layer_idx][req_id]
        m = int(k_chunk.shape[2])
        assert m >= 1
        final_len = pos + m
        final_lp = (final_len - 1) // self.page_size
        assert final_lp < self.max_blocks_per_seq, f"req {req_id} exceeded max_blocks_per_seq={self.max_blocks_per_seq}"

        # (h_kv, M, D)
        kc = k_chunk[0]
        vc = v_chunk[0]
        ps = self.page_size
        cursor = 0
        cur_pos = pos

        # 1) Complete partial tail page if currently mid-page
        if cur_pos % ps != 0:
            lp = cur_pos // ps
            off = cur_pos % ps
            take = min(m, ps - off)
            self.tail_k[layer_idx][slot, :, off : off + take].copy_(kc[:, :take])
            self.tail_v[layer_idx][slot, :, off : off + take].copy_(vc[:, :take])
            if self.sink_bf16 and lp == 0:
                self.sink_k[layer_idx][slot, :, off : off + take].copy_(kc[:, :take])
                self.sink_v[layer_idx][slot, :, off : off + take].copy_(vc[:, :take])
            if off + take == ps:
                need_quant = not (self.sink_bf16 and lp == 0)
                if need_quant:
                    if layer_idx == 0:
                        bid = self._alloc_block()
                        self.slot_blocks[req_id][lp] = bid
                        self.block_table[slot, lp] = bid
                    else:
                        bid = self.slot_blocks[req_id][lp]
                    self._quant_pack_k_pages(layer_idx, [bid], self.tail_k[layer_idx][slot].unsqueeze(0))
                    self._quant_pack_v_pages(layer_idx, [bid], self.tail_v[layer_idx][slot].unsqueeze(0))
            else:
                self.tail_k[layer_idx][slot, :, off + take :].zero_()
                self.tail_v[layer_idx][slot, :, off + take :].zero_()
                if self.sink_bf16 and lp == 0:
                    self.sink_k[layer_idx][slot, :, off + take :].zero_()
                    self.sink_v[layer_idx][slot, :, off + take :].zero_()
            cursor += take
            cur_pos += take

        # 2) Bulk-quantize any complete aligned pages remaining in k_chunk/v_chunk
        rem_total = m - cursor
        n_full_rem = rem_total // ps
        if n_full_rem > 0:
            start_lp = cur_pos // ps
            k_pages = kc[:, cursor : cursor + n_full_rem * ps].view(self.h_kv, n_full_rem, ps, self.head_dim).permute(1, 0, 2, 3).contiguous()
            v_pages = vc[:, cursor : cursor + n_full_rem * ps].view(self.h_kv, n_full_rem, ps, self.head_dim).permute(1, 0, 2, 3).contiguous()
            q_offset = 0
            if self.sink_bf16 and start_lp == 0:
                self.sink_k[layer_idx][slot].copy_(k_pages[0])
                self.sink_v[layer_idx][slot].copy_(v_pages[0])
                q_offset = 1
            if q_offset < n_full_rem:
                lps = list(range(start_lp + q_offset, start_lp + n_full_rem))
                if layer_idx == 0:
                    new_allocs: List[Tuple[int, int]] = []
                    try:
                        for lp in lps:
                            new_allocs.append((lp, self._alloc_block()))
                    except Exception:
                        for _lp, bid in new_allocs:
                            self._free_block_ref(bid)
                        raise
                    for lp, bid in new_allocs:
                        self.slot_blocks[req_id][lp] = bid
                        self.block_table[slot, lp] = bid
                phys_ids = [self.slot_blocks[req_id][lp] for lp in lps]
                self._quant_pack_k_pages(layer_idx, phys_ids, k_pages[q_offset:])
                self._quant_pack_v_pages(layer_idx, phys_ids, v_pages[q_offset:])
            cursor += n_full_rem * ps
            cur_pos += n_full_rem * ps

        # 3) Write final < page_size remainder into tail (and sink if still page 0), zeroing unused slots for NaN immunity
        rem = m - cursor
        if rem > 0:
            self.tail_k[layer_idx][slot, :, :rem].copy_(kc[:, cursor:])
            self.tail_v[layer_idx][slot, :, :rem].copy_(vc[:, cursor:])
            self.tail_k[layer_idx][slot, :, rem:].zero_()
            self.tail_v[layer_idx][slot, :, rem:].zero_()
            if self.sink_bf16 and (cur_pos // ps) == 0:
                self.sink_k[layer_idx][slot, :, :rem].copy_(kc[:, cursor:])
                self.sink_v[layer_idx][slot, :, :rem].copy_(vc[:, cursor:])
                self.sink_k[layer_idx][slot, :, rem:].zero_()
                self.sink_v[layer_idx][slot, :, rem:].zero_()
        elif final_len % ps == 0:
            self.tail_k[layer_idx][slot].zero_()
            self.tail_v[layer_idx][slot].zero_()

        self._layer_seq_lens[layer_idx][req_id] = final_len
        self._prepared = None
        return final_len

    def prepare_decode_step(
        self,
        req_ids: Sequence[str],
        *,
        use_quest: bool = False,
        budget_tokens: int = 2048,
    ) -> Dict[str, Any]:
        """Stage metadata + pre-allocate sealing blocks once per decode step (1 single H2D copy across all layers)."""
        bsz = len(req_ids)
        assert 0 < bsz <= self.max_num_seqs
        slots: List[int] = []
        slens_pre: List[int] = []
        slens_post: List[int] = []
        active_pages_post: List[int] = []
        seal_slots: List[int] = []
        seal_phys_ids: List[int] = []

        for rid in req_ids:
            slot = self.req_to_slot[rid]
            s = int(self._layer_seq_lens[0][rid])
            lp = s // self.page_size
            off = s % self.page_size
            assert lp < self.max_blocks_per_seq, f"req {rid} exceeded max_blocks_per_seq"
            slots.append(slot)
            slens_pre.append(s)
            s_post = s + 1
            slens_post.append(s_post)
            active_pages_post.append((s_post + self.page_size - 1) // self.page_size)
            if off == self.page_size - 1 and not (self.sink_bf16 and lp == 0):
                bid = self._alloc_block()
                self.slot_blocks[rid][lp] = bid
                self.block_table[slot, lp] = bid
                seal_slots.append(slot)
                seal_phys_ids.append(bid)

        max_ap = max(active_pages_post)
        k_pages = max(1, (budget_tokens + self.page_size - 1) // self.page_size)
        eff_quest = bool(use_quest and max_ap > k_pages)
        nitems = [min(k_pages, ap) for ap in active_pages_post] if eff_quest else active_pages_post

        # Single batched H2D metadata copy for all layers in this step!
        self._step_meta_cpu[0, :bsz] = torch.tensor(slots, dtype=torch.int32)
        self._step_meta_cpu[1, :bsz] = torch.tensor(slens_pre, dtype=torch.int32)
        self._step_meta_cpu[2, :bsz] = torch.tensor(slens_post, dtype=torch.int32)
        self._step_meta_cpu[3, :bsz] = torch.tensor(nitems, dtype=torch.int32)
        self._step_meta_gpu[:, :bsz].copy_(self._step_meta_cpu[:, :bsz], non_blocking=False)

        seal_slots_t = torch.tensor(seal_slots, dtype=torch.long, device=self.device) if seal_slots else None
        prep = {
            "req_ids": tuple(req_ids),
            "bsz": bsz,
            "slens_pre": tuple(slens_pre),
            "slens_post": tuple(slens_post),
            "use_quest": bool(use_quest),
            "budget_tokens": int(budget_tokens),
            "max_ap": max_ap,
            "k_pages": k_pages,
            "eff_quest": eff_quest,
            "seal_slots_t": seal_slots_t,
            "seal_phys_ids": seal_phys_ids,
        }
        self._prepared = prep
        return prep

    def append_decode_batch(self, req_ids: Sequence[str], layer_idx: int, k_step: torch.Tensor, v_step: torch.Tensor) -> None:
        """Fused Triton ragged append `(B_active, h_kv, 1, D)` + single batched quant pack for any sealing pages."""
        bsz = len(req_ids)
        rkey = tuple(req_ids)
        cur_lens = tuple(int(self._layer_seq_lens[layer_idx][r]) for r in req_ids)
        prep = self._prepared
        if prep is None or prep["req_ids"] != rkey or prep["slens_pre"] != cur_lens:
            prep = self.prepare_decode_step(req_ids)

        slots_t = self._step_meta_gpu[0, :bsz]
        slens_pre_t = self._step_meta_gpu[1, :bsz]
        ks = k_step[:, :, 0, :]
        vs = v_step[:, :, 0, :]
        sk, sv = self.sink_k[layer_idx], self.sink_v[layer_idx]
        tk, tv = self.tail_k[layer_idx], self.tail_v[layer_idx]

        ragged_append_bf16_sink_tail_kernel[(bsz, self.h_kv)](
            ks, vs, sk, sv, tk, tv, slots_t, slens_pre_t,
            ks.stride(0), ks.stride(1), ks.stride(2),
            vs.stride(0), vs.stride(1), vs.stride(2),
            sk.stride(0), sk.stride(1), sk.stride(2), sk.stride(3),
            sv.stride(0), sv.stride(1), sv.stride(2), sv.stride(3),
            tk.stride(0), tk.stride(1), tk.stride(2), tk.stride(3),
            tv.stride(0), tv.stride(1), tv.stride(2), tv.stride(3),
            PAGE_SIZE=self.page_size, HEAD_DIM=self.head_dim, SINK_BF16=self.sink_bf16,
            num_warps=4,
        )

        seal_phys_ids = prep["seal_phys_ids"]
        if seal_phys_ids:
            seal_slots_t = prep["seal_slots_t"]
            kb = tk.index_select(0, seal_slots_t)
            vb = tv.index_select(0, seal_slots_t)
            self._quant_pack_k_pages(layer_idx, seal_phys_ids, kb)
            self._quant_pack_v_pages(layer_idx, seal_phys_ids, vb)

        for rid, s in zip(req_ids, cur_lens):
            self._layer_seq_lens[layer_idx][rid] = s + 1

    # ------------------------------------------------------------------
    # Ragged Fused Triton Decode (Zero per-layer H2D when prepared!)
    # ------------------------------------------------------------------
    def decode_batch(
        self,
        req_ids: Sequence[str],
        layer_idx: int,
        q_step: torch.Tensor,
        *,
        use_quest: bool = False,
        budget_tokens: int = 2048,
        pin_sink: int = 1,
        pin_win: int = 1,
    ) -> torch.Tensor:
        """Run fused Triton ragged decode for `req_ids` (`q_step` shape `(B_active, h_q, 1, D)`)."""
        bsz = len(req_ids)
        assert bsz > 0 and bsz <= self.max_num_seqs
        rkey = tuple(req_ids)
        slens_list = tuple(int(self._layer_seq_lens[layer_idx][r]) for r in req_ids)
        prep = self._prepared
        reuse_prep = (
            prep is not None
            and prep["req_ids"] == rkey
            and prep["slens_post"] == slens_list
            and prep["use_quest"] == bool(use_quest)
            and prep["budget_tokens"] == int(budget_tokens)
        )
        if reuse_prep:
            slots_t = self._step_meta_gpu[0, :bsz]
            slens_t = self._step_meta_gpu[2, :bsz]
            nitems_t = self._step_meta_gpu[3, :bsz]
            max_ap = int(prep["max_ap"])
            k_pages = int(prep["k_pages"])
            eff_quest = bool(prep["eff_quest"])
        else:
            slots_list = [self.req_to_slot[r] for r in req_ids]
            active_pages = [(sl + self.page_size - 1) // self.page_size for sl in slens_list]
            max_ap = max(active_pages)
            k_pages = max(1, (budget_tokens + self.page_size - 1) // self.page_size)
            eff_quest = bool(use_quest and max_ap > k_pages)
            nitems_list = [min(k_pages, ap) for ap in active_pages] if eff_quest else active_pages
            self._step_meta_cpu[0, :bsz] = torch.tensor(slots_list, dtype=torch.int32)
            self._step_meta_cpu[2, :bsz] = torch.tensor(slens_list, dtype=torch.int32)
            self._step_meta_cpu[3, :bsz] = torch.tensor(nitems_list, dtype=torch.int32)
            self._step_meta_gpu[:, :bsz].copy_(self._step_meta_cpu[:, :bsz], non_blocking=False)
            slots_t = self._step_meta_gpu[0, :bsz]
            slens_t = self._step_meta_gpu[2, :bsz]
            nitems_t = self._step_meta_gpu[3, :bsz]

        q2 = q_step.reshape(bsz * self.h_q, self.head_dim)
        bh = bsz * self.h_kv
        bq = bsz * self.h_q
        block_g = max(16, triton.next_power_of_2(self.groups))
        use_ozaki = True if self.ozaki_q is True else (False if self.ozaki_q is False else self._layer_needs_ozaki[layer_idx])

        if eff_quest:
            pm, ph = self.page_mid[layer_idx], self.page_half[layer_idx]
            sc = self.scores[:bh]
            block_p = 64
            grid_sc = (bh, triton.cdiv(max_ap, block_p))
            quest_block_table_score_and_pin_kernel[grid_sc](
                q2, pm, ph, sc, slots_t, slens_t, self.block_table,
                max_ap, pin_sink, pin_win, self.sm_scale,
                q2.stride(0), q2.stride(1),
                pm.stride(0), pm.stride(1), pm.stride(2),
                ph.stride(0), ph.stride(1), ph.stride(2),
                sc.stride(0), sc.stride(1),
                self.block_table.stride(0), self.block_table.stride(1),
                H_KV=self.h_kv, G=self.groups, BLOCK_G=block_g, BLOCK_P=block_p,
                PAGE_SIZE=self.page_size, HEAD_DIM=self.head_dim, SINK_BF16=self.sink_bf16,
                num_warps=4,
            )
            key = (bh, k_pages)
            buf = self._topk_cache.get(key)
            if buf is None:
                buf = (
                    torch.empty((bh, k_pages), dtype=sc.dtype, device=self.device),
                    torch.empty((bh, k_pages), dtype=torch.int64, device=self.device),
                    torch.empty((bh, k_pages), dtype=torch.int32, device=self.device),
                )
                self._topk_cache[key] = buf
            vals, idx64, idx32 = buf
            torch.topk(sc[:, :max_ap], k=k_pages, dim=-1, largest=True, sorted=False, out=(vals, idx64))
            idx32.copy_(idx64)
            t_ptr = idx32
            ns = min(self.topk_num_splits, max(1, k_pages // 4))
        else:
            t_ptr = self._dummy_top[:bh]
            ns = max(4, min(self.full_num_splits, max(4, 64 // max(1, bsz))))

        kq, vq = self.k_q[layer_idx], self.v_q[layer_idx]
        pm, ph = self.page_mid[layer_idx], self.page_half[layer_idx]
        vml, vsl = self.v_min_lo[layer_idx], self.v_scale_lo[layer_idx]
        vmh, vsh = self.v_min_hi[layer_idx], self.v_scale_hi[layer_idx]
        sk, sv = self.sink_k[layer_idx], self.sink_v[layer_idx]
        tk, tv = self.tail_k[layer_idx], self.tail_v[layer_idx]
        mid_m = self.mid_m[:bh]
        mid_l = self.mid_l[:bh]
        mid_o = self.mid_o[:bh]
        out_b = self.out_buf[:bq]

        backend_pref = os.environ.get("GB10_WPG_BACKEND", os.environ.get("GB10_D256_BACKEND", "auto")).lower()
        use_cuda_wpg = (
            backend_pref != "triton"
            and self.head_dim in (128, 256)
            and 1 <= self.groups <= 16
            and self.sink_bf16
            and self.v_group64
            and self.page_size in (16, 32)
            and self.k_bits in (4, 8)
            and wpg_is_available()
        )
        if use_cuda_wpg:
            oz_spec_dec: Union[str, bool] = (
                "auto" if (self.ozaki_q == "auto" and self.k_bits == 4)
                else (True if self.ozaki_q is True else False)
            )
            cuda_ns = min(self._max_splits - 1, recommended_wpg_num_splits(bsz, use_topk=eff_quest, k_pages=k_pages))
            ok = launch_wpg_decode(
                q2=q2, kq=kq, vq=vq, pm=pm, ph=ph, vml=vml, vsl=vsl, vmh=vmh, vsh=vsh,
                sk=sk, sv=sv, tk=tk, tv=tv,
                slots_t=slots_t, slens_t=slens_t, nitems_t=nitems_t,
                block_table=self.block_table, topk_idx=t_ptr,
                mid_m=mid_m, mid_l=mid_l, mid_o=mid_o, out_b=out_b,
                bh=bh, h_kv=self.h_kv, groups=self.groups, head_dim=self.head_dim,
                num_splits=cuda_ns,
                page_size=self.page_size, k_bits=self.k_bits,
                use_topk=eff_quest, ozaki_q=oz_spec_dec, sm_scale=self.sm_scale,
                ozaki_flag_gpu=self.ozaki_flags_gpu[layer_idx : layer_idx + 1],
            )
            if ok:
                return out_b.view(bsz, self.h_q, 1, self.head_dim).clone()

        dualuse_v4_block_table_splitk_stage1[(bh, ns)](
            q2, kq, vq, pm, ph, vml, vsl, vmh, vsh, sk, sv, tk, tv,
            slots_t, slens_t, nitems_t, self.block_table, t_ptr,
            mid_m, mid_l, mid_o, self.sm_scale,
            q2.stride(0), q2.stride(1),
            kq.stride(0), kq.stride(1), kq.stride(2), kq.stride(3),
            vq.stride(0), vq.stride(1), vq.stride(2), vq.stride(3),
            pm.stride(0), pm.stride(1), pm.stride(2),
            ph.stride(0), ph.stride(1), ph.stride(2),
            vml.stride(0), vml.stride(1), vml.stride(2),
            vsl.stride(0), vsl.stride(1), vsl.stride(2),
            sk.stride(0), sk.stride(1), sk.stride(2), sk.stride(3),
            sv.stride(0), sv.stride(1), sv.stride(2), sv.stride(3),
            tk.stride(0), tk.stride(1), tk.stride(2), tk.stride(3),
            tv.stride(0), tv.stride(1), tv.stride(2), tv.stride(3),
            self.block_table.stride(0), self.block_table.stride(1),
            t_ptr.stride(0), t_ptr.stride(1),
            mid_m.stride(0), mid_m.stride(1), mid_m.stride(2),
            mid_l.stride(0), mid_l.stride(1), mid_l.stride(2),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
            H_KV=self.h_kv, G=self.groups, BLOCK_G=block_g, PAGE_SIZE=self.page_size, HEAD_DIM=self.head_dim,
            NUM_SPLITS=ns, K_BITS=self.k_bits, USE_TOPK=eff_quest,
            SINK_BF16=self.sink_bf16, V_GROUP64=self.v_group64, OZAKI_Q=use_ozaki,
            num_warps=4, num_stages=2,
        )
        gqa_splitk_reduce[(bq,)](
            mid_m, mid_l, mid_o, out_b,
            mid_m.stride(0), mid_m.stride(1), mid_m.stride(2),
            mid_l.stride(0), mid_l.stride(1), mid_l.stride(2),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
            out_b.stride(0), out_b.stride(1),
            G=self.groups, HEAD_DIM=self.head_dim, NUM_SPLITS=ns,
            BLOCK_S=triton.next_power_of_2(ns), num_warps=4,
        )
        return out_b.view(bsz, self.h_q, 1, self.head_dim).clone()

    def _ensure_chunk_scratch(self, cap_m: int) -> None:
        need_bh = int(cap_m) * self.h_kv
        need_bq = int(cap_m) * self.h_q
        ns = self.full_num_splits
        if getattr(self, "_chunk_cap_m", 0) >= int(cap_m):
            return
        self._chunk_cap_m = int(cap_m)
        self._chunk_mid_m = torch.empty((need_bh, ns, self.groups), dtype=torch.float32, device=self.device)
        self._chunk_mid_l = torch.empty((need_bh, ns, self.groups), dtype=torch.float32, device=self.device)
        self._chunk_mid_o = torch.empty((need_bh, ns, self.groups, self.head_dim), dtype=torch.float32, device=self.device)
        self._chunk_out = torch.empty((need_bq, self.head_dim), dtype=torch.bfloat16, device=self.device)

    def attend_causal_chunk(
        self,
        req_id: str,
        layer_idx: int,
        q_chunk: torch.Tensor,
        *,
        pos_start: Optional[int] = None,
        tile_m: int = 64,
    ) -> torch.Tensor:
        """Causal attention for multi-token suffix `(1, h_q, M, D)` directly over quantized BlockTable KV.

        Zero `repeat_kv` BF16 expansion, zero prefix recomputation, reusable scratch buffers.
        """
        slot = self.req_to_slot[req_id]
        total_len = int(self._layer_seq_lens[layer_idx][req_id])
        m = int(q_chunk.shape[2])
        assert m >= 1
        p0 = (total_len - m) if pos_start is None else int(pos_start)
        assert 0 <= p0 and p0 + m <= total_len, f"invalid pos_start={p0}, m={m}, total_len={total_len}"

        eff_tile = max(1, min(int(tile_m), m, 64))
        self._ensure_chunk_scratch(eff_tile)
        ns = self.full_num_splits
        block_g = max(16, triton.next_power_of_2(self.groups))
        use_ozaki = True if self.ozaki_q is True else (False if self.ozaki_q is False else self._layer_needs_ozaki[layer_idx])

        kq, vq = self.k_q[layer_idx], self.v_q[layer_idx]
        pm, ph = self.page_mid[layer_idx], self.page_half[layer_idx]
        vml, vsl = self.v_min_lo[layer_idx], self.v_scale_lo[layer_idx]
        vmh, vsh = self.v_min_hi[layer_idx], self.v_scale_hi[layer_idx]
        sk, sv = self.sink_k[layer_idx], self.sink_v[layer_idx]
        tk, tv = self.tail_k[layer_idx], self.tail_v[layer_idx]

        out_all = torch.empty((1, self.h_q, m, self.head_dim), dtype=torch.bfloat16, device=self.device)
        for m0 in range(0, m, eff_tile):
            cur_m = min(eff_tile, m - m0)
            bh = cur_m * self.h_kv
            bq = cur_m * self.h_q
            q2 = q_chunk[0, :, m0 : m0 + cur_m, :].permute(1, 0, 2).contiguous().view(bq, self.head_dim)
            mid_m = self._chunk_mid_m[:bh]
            mid_l = self._chunk_mid_l[:bh]
            mid_o = self._chunk_mid_o[:bh]
            out_b = self._chunk_out[:bq]

            dualuse_v4_block_table_causal_chunk_stage1[(bh, ns)](
                q2, kq, vq, pm, ph, vml, vsl, vmh, vsh, sk, sv, tk, tv,
                self.block_table, mid_m, mid_l, mid_o,
                slot, total_len, p0 + m0, self.sm_scale,
                q2.stride(0), q2.stride(1),
                kq.stride(0), kq.stride(1), kq.stride(2), kq.stride(3),
                vq.stride(0), vq.stride(1), vq.stride(2), vq.stride(3),
                pm.stride(0), pm.stride(1), pm.stride(2),
                ph.stride(0), ph.stride(1), ph.stride(2),
                vml.stride(0), vml.stride(1), vml.stride(2),
                vsl.stride(0), vsl.stride(1), vsl.stride(2),
                sk.stride(0), sk.stride(1), sk.stride(2), sk.stride(3),
                sv.stride(0), sv.stride(1), sv.stride(2), sv.stride(3),
                tk.stride(0), tk.stride(1), tk.stride(2), tk.stride(3),
                tv.stride(0), tv.stride(1), tv.stride(2), tv.stride(3),
                self.block_table.stride(0), self.block_table.stride(1),
                mid_m.stride(0), mid_m.stride(1), mid_m.stride(2),
                mid_l.stride(0), mid_l.stride(1), mid_l.stride(2),
                mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
                H_KV=self.h_kv, G=self.groups, BLOCK_G=block_g, PAGE_SIZE=self.page_size, HEAD_DIM=self.head_dim,
                NUM_SPLITS=ns, K_BITS=self.k_bits,
                SINK_BF16=self.sink_bf16, V_GROUP64=self.v_group64, OZAKI_Q=use_ozaki,
                num_warps=4, num_stages=2,
            )
            gqa_splitk_reduce[(bq,)](
                mid_m, mid_l, mid_o, out_b,
                mid_m.stride(0), mid_m.stride(1), mid_m.stride(2),
                mid_l.stride(0), mid_l.stride(1), mid_l.stride(2),
                mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
                out_b.stride(0), out_b.stride(1),
                G=self.groups, HEAD_DIM=self.head_dim, NUM_SPLITS=ns,
                BLOCK_S=triton.next_power_of_2(ns), num_warps=4,
            )
            out_all[0, :, m0 : m0 + cur_m, :].copy_(out_b.view(cur_m, self.h_q, self.head_dim).permute(1, 0, 2))
        return out_all

    # ------------------------------------------------------------------
    # Exact FP32 Dequant Reference & Memory Stats
    # ------------------------------------------------------------------
    def dequantize_request_fp32(self, req_id: str, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        slot = self.req_to_slot[req_id]
        seq_len = self._layer_seq_lens[layer_idx][req_id]
        n_full = seq_len // self.page_size
        tail = seq_len % self.page_size
        k_chunks: List[torch.Tensor] = []
        v_chunks: List[torch.Tensor] = []

        for lp in range(n_full):
            if self.sink_bf16 and lp == 0:
                k_chunks.append(self.sink_k[layer_idx][slot].unsqueeze(0).float())
                v_chunks.append(self.sink_v[layer_idx][slot].unsqueeze(0).float())
            else:
                bid = self.slot_blocks[req_id][lp]
                mid = self.page_mid[layer_idx][bid].float()
                half = self.page_half[layer_idx][bid].float()
                kmin = (mid - half).unsqueeze(1)
                ksc = ((2.0 * half) / self.k_qmax).unsqueeze(1)
                pk = self.k_q[layer_idx][bid]
                kq = torch.cat([(pk & 0x0F), ((pk >> 4) & 0x0F)], dim=-1).float() if self.k_bits == 4 else pk.float()
                k_chunks.append((kq * ksc + kmin).unsqueeze(0))

                pv = self.v_q[layer_idx][bid]
                ql = (pv & 0x0F).float()
                qh = ((pv >> 4) & 0x0F).float()
                vml = self.v_min_lo[layer_idx][bid].float().unsqueeze(-1)
                vsl = self.v_scale_lo[layer_idx][bid].float().unsqueeze(-1)
                if self.v_group64:
                    vmh = self.v_min_hi[layer_idx][bid].float().unsqueeze(-1)
                    vsh = self.v_scale_hi[layer_idx][bid].float().unsqueeze(-1)
                else:
                    vmh, vsh = vml, vsl
                v_chunks.append(torch.cat([ql * vsl + vml, qh * vsh + vmh], dim=-1).unsqueeze(0))

        if tail > 0:
            k_chunks.append(self.tail_k[layer_idx][slot, :, :tail].unsqueeze(0).float())
            v_chunks.append(self.tail_v[layer_idx][slot, :, :tail].unsqueeze(0).float())

        return torch.cat(k_chunks, dim=2), torch.cat(v_chunks, dim=2)

    def bytes_per_physical_block(self) -> int:
        kq_b = self.page_size * self.k_pack_dim
        vq_b = self.page_size * self.v_pack_dim
        bbox_b = 2 * self.head_dim * 2
        vmeta_b = (4 if self.v_group64 else 2) * self.page_size * 2
        return self.num_layers * self.h_kv * (kq_b + vq_b + bbox_b + vmeta_b)

    def memory_stats(self) -> Dict[str, Any]:
        used = sum(1 for r in self.ref_counts if r > 0)
        free = len(self._free_blocks)
        active = len(self.req_to_slot)
        logical_tokens = sum(self._layer_seq_lens[0].get(rid, 0) for rid in self.req_to_slot)
        phys_block_bytes = used * self.bytes_per_physical_block()
        hot_pages_per_slot = 2 if self.sink_bf16 else 1
        slot_bytes = active * hot_pages_per_slot * self.num_layers * self.h_kv * 2 * self.page_size * self.head_dim * 2
        total_phys = phys_block_bytes + slot_bytes
        return {
            "total_blocks": self.num_blocks,
            "used_blocks": used,
            "free_blocks": free,
            "active_seqs": active,
            "logical_tokens": logical_tokens,
            "physical_block_bytes": phys_block_bytes,
            "slot_hot_bytes": slot_bytes,
            "total_physical_bytes": total_phys,
            "total_physical_mb": round(total_phys / (1024.0 ** 2), 2),
            "effective_bytes_per_logical_tok": round(total_phys / max(1, logical_tokens), 1),
        }
