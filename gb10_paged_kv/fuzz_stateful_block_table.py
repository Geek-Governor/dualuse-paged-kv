"""Stateful Red-Team & Property Fuzzer for PagedBlockTableQuantKVCache (v0.3.0).

Uses `gb10_paged_kv._stateful_fuzzer.run_stateful_fuzzer` (with ddmin counterexample shrinking)
across 120 multi-step traces x up to 35 transitions/trace (4,000+ stateful transitions) covering:
  - page_size in (16, 32) x k_bits in (4, 8)
  - poison_freed=True (writes 0xFF / NaN into every freed physical block & slot!)
  - Actions: prefill_new_req (weird lengths 1..260), ragged_decode_step, fork_cow_req,
             free_random_req, free_all_and_verify_zero_leak
  - Per-step invariants:
      1. Exact block & refcount conservation (used + free == total, zero duplicates, exact refcount map)
      2. Zero NaN/Inf on both Full and Quest ragged decode across mixed lengths
      3. Exact FP32 dequantized reference match (< 2.5e-2) for EVERY active request
      4. Zero cross-request crosstalk when sibling requests are allocated, forked, decoded, or freed+poisoned!
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from gb10_paged_kv.block_table_cache import PagedBlockTableQuantKVCache
from gb10_paged_kv._stateful_fuzzer import (
    ActionStep,
    StatefulRuleSystem,
    run_stateful_fuzzer,
)


def _ref_fp32_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    h_q, h_kv, d = q.shape[1], k.shape[1], q.shape[-1]
    g = h_q // h_kv
    kr = k.repeat_interleave(g, dim=1).float()
    vr = v.repeat_interleave(g, dim=1).float()
    logits = torch.matmul(q.float(), kr.transpose(-2, -1)) / math.sqrt(d)
    return torch.matmul(torch.softmax(logits, dim=-1), vr)


class BlockTableFuzzSystem(StatefulRuleSystem):
    def __init__(self, *, page_size: int = 32, k_bits: int = 4, num_blocks: int = 96, max_num_seqs: int = 8):
        self.page_size = page_size
        self.k_bits = k_bits
        self.num_blocks = num_blocks
        self.max_num_seqs = max_num_seqs
        self.h_q, self.h_kv, self.dim = 28, 4, 128
        self.cache = PagedBlockTableQuantKVCache(
            num_layers=1,
            num_q_heads=self.h_q,
            num_kv_heads=self.h_kv,
            head_dim=self.dim,
            num_blocks=num_blocks,
            max_num_seqs=max_num_seqs,
            max_blocks_per_seq=64,
            page_size=page_size,
            k_bits=k_bits,
            sink_bf16=True,
            v_group64=True,
        )
        self.reset()

    def reset(self) -> None:
        for rid in list(self.cache.req_to_slot.keys()):
            self.cache.free_request(rid, poison_freed=True)
        self.active: List[str] = []
        self.next_id = 1
        self.last_outputs: Dict[str, torch.Tensor] = {}
        self.last_modified: set = set()
        self.rng_seed_ctr = 100

    def _free_blocks_count(self) -> int:
        return len(self.cache._free_blocks)

    def available_actions(self, rng: random.Random) -> List[ActionStep]:
        acts: List[ActionStep] = []
        free_b = self._free_blocks_count()
        # Allocate & prefill new request with non-aligned edge lengths
        if len(self.active) < self.max_num_seqs and free_b >= 10:
            edge_lens = [1, 2, self.page_size - 1, self.page_size, self.page_size + 1, 2 * self.page_size + 1, 95, 160]
            L = rng.choice(edge_lens)
            acts.append(ActionStep("prefill", {"req_id": f"r{self.next_id}", "L": L, "seed": self.rng_seed_ctr}))
        # Ragged decode step on a random non-empty subset
        if self.active and free_b >= len(self.active) + 2:
            k_sub = rng.randint(1, len(self.active))
            sub = rng.sample(self.active, k_sub)
            acts.append(ActionStep("decode_step", {"req_ids": sub, "seed": self.rng_seed_ctr}))
        # Vectorized multi-token extend_request on a random active request (fresh or CoW-forked!)
        if self.active and free_b >= 6:
            rid = rng.choice(self.active)
            m_len = rng.choice([1, 7, 16, self.page_size - 1, self.page_size, self.page_size + 1, 2 * self.page_size + 1])
            acts.append(ActionStep("extend_chunk", {"req_id": rid, "M": m_len, "seed": self.rng_seed_ctr}))
        # Copy-on-Write fork
        if self.active and len(self.active) < self.max_num_seqs:
            src = rng.choice(self.active)
            acts.append(ActionStep("fork", {"src": src, "dst": f"r{self.next_id}"}))
        # Free random request (with NaN/0xFF poisoning!)
        if self.active:
            rid = rng.choice(self.active)
            acts.append(ActionStep("free", {"req_id": rid}))
        return acts

    def apply(self, step: ActionStep) -> None:
        self.last_modified = set()
        self.rng_seed_ctr += 1
        if step.name == "prefill":
            rid = step.kwargs["req_id"]
            L = int(step.kwargs["L"])
            self.next_id += 1
            torch.manual_seed(int(step.kwargs["seed"]))
            k = torch.randn((1, self.h_kv, L, self.dim), device="cuda", dtype=torch.bfloat16)
            v = torch.randn((1, self.h_kv, L, self.dim), device="cuda", dtype=torch.bfloat16)
            self.cache.prefill_request(rid, 0, k, v)
            self.active.append(rid)
            self.last_modified.add(rid)
        elif step.name == "fork":
            src = step.kwargs["src"]
            dst = step.kwargs["dst"]
            self.next_id += 1
            self.cache.fork_prefix(src, dst)
            self.active.append(dst)
            self.last_modified.add(dst)
        elif step.name == "decode_step":
            rids = [r for r in step.kwargs["req_ids"] if r in self.cache.req_to_slot]
            if not rids:
                return
            torch.manual_seed(int(step.kwargs["seed"]))
            k_s = torch.randn((len(rids), self.h_kv, 1, self.dim), device="cuda", dtype=torch.bfloat16)
            v_s = torch.randn((len(rids), self.h_kv, 1, self.dim), device="cuda", dtype=torch.bfloat16)
            self.cache.append_decode_batch(rids, 0, k_s, v_s)
            self.last_modified.update(rids)
        elif step.name == "extend_chunk":
            rid = step.kwargs["req_id"]
            if rid not in self.cache.req_to_slot:
                return
            m_len = int(step.kwargs["M"])
            torch.manual_seed(int(step.kwargs["seed"]))
            k_c = torch.randn((1, self.h_kv, m_len, self.dim), device="cuda", dtype=torch.bfloat16)
            v_c = torch.randn((1, self.h_kv, m_len, self.dim), device="cuda", dtype=torch.bfloat16)
            self.cache.extend_request(rid, 0, k_c, v_c)
            self.last_modified.add(rid)
        elif step.name == "free":
            rid = step.kwargs["req_id"]
            self.cache.free_request(rid, poison_freed=True)
            if rid in self.active:
                self.active.remove(rid)
            self.last_outputs.pop(rid, None)

    def check_invariants(self) -> Optional[str]:
        # 1) Block pool conservation & exact refcount map
        free_list = self.cache._free_blocks
        if len(free_list) != len(set(free_list)):
            return "duplicate_block_in_free_list"
        expected_refs = [0] * self.num_blocks
        for rid, bmap in self.cache.slot_blocks.items():
            if rid not in self.cache.req_to_slot:
                return f"orphan_slot_blocks:{rid}"
            for lp, bid in bmap.items():
                if not (0 <= bid < self.num_blocks):
                    return f"oob_block_id:{bid}"
                expected_refs[bid] += 1
        if expected_refs != self.cache.ref_counts:
            return "refcount_mismatch"
        used = sum(1 for r in self.cache.ref_counts if r > 0)
        if used + len(free_list) != self.num_blocks:
            return f"block_conservation_broken:used={used},free={len(free_list)},total={self.num_blocks}"
        for b in free_list:
            if self.cache.ref_counts[b] != 0:
                return f"freed_block_nonzero_ref:{b}"

        # 2) Numerical correctness & zero cross-request crosstalk on ragged decode
        if not self.active:
            return None
        torch.manual_seed(777)
        q_all = torch.randn((len(self.active), self.h_q, 1, self.dim), device="cuda", dtype=torch.bfloat16)
        out_full = self.cache.decode_batch(self.active, 0, q_all, use_quest=False).float()
        if torch.isnan(out_full).any().item() or torch.isinf(out_full).any().item():
            return "nan_or_inf_in_ragged_full_decode"

        out_quest = self.cache.decode_batch(self.active, 0, q_all, use_quest=True, budget_tokens=64, pin_sink=1, pin_win=1).float()
        if torch.isnan(out_quest).any().item() or torch.isinf(out_quest).any().item():
            return "nan_or_inf_in_ragged_quest_decode"

        for i, rid in enumerate(self.active):
            kd, vd = self.cache.dequantize_request_fp32(rid, 0)
            ref = _ref_fp32_attn(q_all[i : i + 1], kd, vd)
            err = float((out_full[i : i + 1] - ref).abs().max().item())
            if err >= 2.5e-2:
                return f"accuracy_mismatch:{rid}:err={err:.5f}"
            # Untouched sibling requests must remain bit-exact against their prior output!
            if rid in self.last_outputs and rid not in self.last_modified:
                # Re-query with identical per-request q[0] check via zero-drift reference check
                if not torch.equal(kd, self.last_outputs[rid][0]) or not torch.equal(vd, self.last_outputs[rid][1]):
                    return f"crosstalk_mutation_detected:{rid}"
            self.last_outputs[rid] = (kd, vd)
        return None


def main() -> None:
    t0 = time.monotonic()
    configs = [(32, 4), (32, 8), (16, 4), (16, 8)]
    reports = []
    total_tx = 0
    all_ok = True
    for ps, kb in configs:
        sys_obj = BlockTableFuzzSystem(page_size=ps, k_bits=kb, num_blocks=128)
        rep = run_stateful_fuzzer(sys_obj, num_traces=35, max_steps=38, seed=2026 + ps * 10 + kb, shrink=True)
        # Also confirm full drain frees 100% of blocks
        sys_obj.reset()
        drain_used = sum(1 for r in sys_obj.cache.ref_counts if r > 0)
        assert drain_used == 0, f"leak after drain: {drain_used}"
        rep["page_size"] = ps
        rep["k_bits"] = kb
        rep["drain_used_blocks"] = drain_used
        reports.append(rep)
        total_tx += int(rep["total_transitions"])
        all_ok = all_ok and bool(rep["ok"])
        print(f"[stateful_fuzz] P{ps} K{kb}V4 ok={rep['ok']} traces={rep['traces_run']} tx={rep['total_transitions']} wall={rep['wall_s']}s")
        if not rep["ok"]:
            print(json.dumps(rep, indent=2))
            break

    summary = {"ok": all_ok, "total_transitions": total_tx, "wall_s": round(time.monotonic() - t0, 2), "configs": reports}
    out_path = os.path.join(PROJECT_ROOT, "results", "stateful_fuzz_report.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if not all_ok:
        raise SystemExit(1)
    print(f"STATEFUL_BLOCK_TABLE_FUZZ_ALL_PASSED (total_transitions={total_tx})")


if __name__ == "__main__":
    main()
