"""CLI entry point for `gb10_paged_kv` (`python -m gb10_paged_kv info|verify|profile`)."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .profiler import probe_ncu_status


def _cmd_info() -> int:
    import torch

    info = {
        "package": "gb10_paged_kv",
        "version": __version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "mem_free_total_gb": (
            [round(x / (1024 ** 3), 2) for x in torch.cuda.mem_get_info()]
            if torch.cuda.is_available()
            else None
        ),
        "profiling": probe_ncu_status(),
        "asymptotic_bytes_per_tok_qwen7b_28l_4kv": {
            "BF16_dense": 57344,
            "KIVI_G32_R128_est": 18074,
            "DualUse_K4V4_P32": 17136,
            "DualUse_K8V4_P32": 24304,
            "CoW_8x_24K_shared_effective": 2864.5,
        },
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


def _cmd_verify() -> int:
    from .test_kernels import run_all_tests

    run_all_tests()
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    import torch

    from .block_table_cache import PagedBlockTableQuantKVCache
    from .profiler import profile_block_table_roofline

    bsz, L, ps = int(args.batch_size), int(args.seq_len), int(args.page_size)
    h_q, h_kv, d = 28, 4, 128
    bt = PagedBlockTableQuantKVCache(
        1, h_q, h_kv, d,
        num_blocks=bsz * ((L + ps - 1) // ps) + 16,
        max_num_seqs=max(8, bsz),
        max_blocks_per_seq=max(256, (L // ps) + 16),
        page_size=ps,
        k_bits=int(args.k_bits),
    )
    rids = [f"p{i}" for i in range(bsz)]
    for rid in rids:
        bt.prefill_request(
            rid, 0,
            torch.randn((1, h_kv, L, d), device="cuda", dtype=torch.bfloat16),
            torch.randn((1, h_kv, L, d), device="cuda", dtype=torch.bfloat16),
        )
    q = torch.randn((bsz, h_q, 1, d), device="cuda", dtype=torch.bfloat16)
    rep = profile_block_table_roofline(
        bt, rids, 0, q, use_quest=bool(args.quest), budget_tokens=int(args.budget), cold_l2=bool(args.cold_l2)
    )
    # Trim full variant lists to compact summary
    compact_kernels = {}
    for kn, kv in rep["triton_kernels"].items():
        if kv.get("variants"):
            v = kv["variants"][-1]
            sm = v.get("sass_microscope", {})
            compact_kernels[kn] = {
                "n_regs": v.get("n_regs"),
                "n_spills": v.get("n_spills"),
                "hw_res": sm.get("res_usage"),
                "sass": sm.get("sass"),
                "occupancy": sm.get("occupancy"),
            }
    rep["triton_kernels"] = compact_kernels
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gb10-paged-kv", description="GB10 DualUse-BBox Paged KV Engine CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="Print hardware, profiling, and asymptotic byte summary")
    sub.add_parser("verify", help="Run multi-arch GPU unit tests (incl. causal chunk & multi-arch patcher)")
    pp = sub.add_parser("profile", help="Run single-layer sm_121 SASS + GB10 Roofline profile")
    pp.add_argument("--batch-size", type=int, default=4)
    pp.add_argument("--seq-len", type=int, default=32768)
    pp.add_argument("--page-size", type=int, default=32, choices=[16, 32])
    pp.add_argument("--k-bits", type=int, default=4, choices=[4, 8])
    pp.add_argument("--quest", action="store_true")
    pp.add_argument("--budget", type=int, default=2048)
    pp.add_argument("--cold-l2", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "info":
        return _cmd_info()
    if args.cmd == "verify":
        return _cmd_verify()
    return _cmd_profile(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
