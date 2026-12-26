"""Reproducible isolated launcher for SGLang 0.5.19 with `gb10_paged_kv` v0.6.0.

Defaults to `RadixArk/Qwen3.8-27B-NVFP4` (hybrid GDN + 16 full-attn layers), and also supports
local pure full-attention models (e.g. `/path/to/models/Qwen2.5-7B-Instruct`) via `--model-path`,
`--model-mount`, and `--no-hybrid`.

Runs an isolated `--rm` container on port 30099 without touching any existing production server.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

IMAGE = os.environ.get(
    "SGLANG_IMAGE",
    "lmsysorg/sglang@sha256:d6e7288627be8b02be88e4bba38e73f6d50e2826869f753c13a4c4385ab3eda9",
)
DEFAULT_MODEL = "RadixArk/Qwen3.8-27B-NVFP4"
DEFAULT_REV = "52d1adc5f38aa5ebf099c29ed7025ba34cfbb854"
WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HF_CACHE = os.path.expanduser(os.environ.get("HF_CACHE_DIR", "~/.cache/huggingface"))


def build_docker_cmd(args: argparse.Namespace) -> list[str]:
    env_flags = [
        "-e", "HF_HUB_OFFLINE=1",
        "-e", "TRANSFORMERS_OFFLINE=1",
        "-e", "PYTHONPATH=/ws:/ws/sglang_integration/sglang_hook",
    ]
    vol_flags = [
        "-v", f"{WS}:/ws",
        "-v", f"{HF_CACHE}:/root/.cache/huggingface:ro",
    ]
    model_path = args.model_path
    if args.model_mount:
        host_dir, ctr_dir = args.model_mount.split(":", 1)
        vol_flags.extend(["-v", f"{host_dir}:{ctr_dir}:ro"])

    sgl_args = [
        "python3", "-m", "sglang.launch_server",
        "--trust-remote-code",
        "--model-path", model_path,
        "--tp-size", "1",
        "--served-model-name", args.served_model_name or f"qwen38-{args.mode}",
        "--mem-fraction-static", str(args.mem_fraction_static),
        "--max-running-requests", str(args.max_running_requests),
        "--disable-radix-cache",
        "--disable-prefill-cuda-graph",
        "--disable-flashinfer-autotune",
        "--chunked-prefill-size", str(args.chunked_prefill_size),
        "--host", "127.0.0.1",
        "--port", str(args.port),
    ]
    if args.revision:
        sgl_args.extend(["--revision", args.revision])
    if args.context_length:
        sgl_args.extend(["--context-length", str(args.context_length)])
    if not args.no_hybrid:
        sgl_args.extend([
            "--max-mamba-cache-size", str(args.max_mamba_cache_size),
            "--mamba-ssm-dtype", "bfloat16",
        ])
    if args.enforce_eager:
        sgl_args.append("--disable-cuda-graph")
    else:
        sgl_args.extend(["--cuda-graph-max-bs", str(args.cuda_graph_max_bs)])

    if args.mode in ("gb10_full", "gb10_quest", "gb10_k8v4"):
        k_bits = 8 if args.mode == "gb10_k8v4" else args.k_bits
        env_flags += [
            "-e", "GB10_SGLANG_ENABLED=1",
            "-e", "GB10_SGLANG_ZERO_DUP_POOL=1",
            "-e", f"GB10_SGLANG_PAGE_SIZE={args.page_size}",
            "-e", f"GB10_SGLANG_K_BITS={k_bits}",
            "-e", f"GB10_SGLANG_USE_QUEST={'1' if args.mode == 'gb10_quest' else '0'}",
            "-e", f"GB10_SGLANG_BUDGET={args.budget}",
            "-e", f"GB10_SGLANG_MAX_BLOCKS={args.max_blocks}",
            "-e", f"GB10_SGLANG_MAX_SEQS={max(8, args.max_running_requests)}",
        ]
        if args.num_q_heads:
            env_flags.extend(["-e", f"GB10_SGLANG_NUM_Q_HEADS={args.num_q_heads}"])
        sgl_args.extend(["--attention-backend", "flashinfer", "--kv-cache-dtype", "bfloat16", "--page-size", "1"])
    elif args.mode == "sgl_bf16":
        sgl_args.extend(["--attention-backend", "flashinfer", "--kv-cache-dtype", "bfloat16"])
    elif args.mode == "sgl_fp8":
        sgl_args.extend(["--attention-backend", "flashinfer", "--kv-cache-dtype", "fp8_e4m3"])
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    cmd = [
        "docker", "run", "--rm", "--gpus", "all",
        "--name", args.name,
        "--network", "host",
        *vol_flags,
        "-w", "/ws",
        *env_flags,
        IMAGE,
        *sgl_args,
    ]
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gb10_full", "gb10_k8v4", "gb10_quest", "sgl_bf16", "sgl_fp8"], default="gb10_full")
    ap.add_argument("--name", default="gb10-qwen38-test")
    ap.add_argument("--port", type=int, default=30099)
    ap.add_argument("--model-path", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=DEFAULT_REV)
    ap.add_argument("--model-mount", default="", help="Optional host_dir:container_dir read-only bind mount")
    ap.add_argument("--served-model-name", default="")
    ap.add_argument("--context-length", type=int, default=0)
    ap.add_argument("--no-hybrid", action="store_true", help="Disable hybrid mamba flags for pure full-attention models")
    ap.add_argument("--num-q-heads", type=int, default=0)
    ap.add_argument("--mem-fraction-static", type=float, default=0.19)
    ap.add_argument("--max-running-requests", type=int, default=4)
    ap.add_argument("--max-mamba-cache-size", type=int, default=8)
    ap.add_argument("--cuda-graph-max-bs", type=int, default=4)
    ap.add_argument("--chunked-prefill-size", type=int, default=2048)
    ap.add_argument("--page-size", type=int, default=32)
    ap.add_argument("--k-bits", type=int, default=4)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--max-blocks", type=int, default=1024)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--print-only", action="store_true")
    args = ap.parse_args()
    cmd = build_docker_cmd(args)
    print("CMD:", " ".join(cmd), flush=True)
    if args.print_only:
        return
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
