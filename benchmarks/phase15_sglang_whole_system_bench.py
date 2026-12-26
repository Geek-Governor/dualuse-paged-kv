"""Phase 15C: Fair, Warmed Whole-System SGLang Benchmark (`TTFT` vs Steady-State `Decode tok/s`).

Compares `sgl_bf16`, `sgl_fp8`, and `gb10_full` (Phase 15 FlashInfer + Zero-Dup-Pool + fused
CUDA ExtendPack) under IDENTICAL `--mem-fraction-static 0.65`, IDENTICAL **2-request warmup**
(eliminating cold-JIT bias!), and SSE streaming (`"stream": true`) separating:
  1) Exact `max_total_num_tokens` & `available_gpu_mem_gb` (whole-system VRAM capacity)
  2) **TTFT / Prefill (`s`)** (request start -> first non-empty token)
  3) **Steady-State Decode (`tok/s`)** (token #2 -> last token, pure decode bandwidth!)

Runs an isolated container on port 30099 without touching any existing production server.
Saves: `results/phase15_sglang_whole_system_bench.json`
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(PROJECT_ROOT, "results", "phase15_sglang_whole_system_bench.json")
LAUNCHER = os.path.join(PROJECT_ROOT, "sglang_integration", "launch_sglang_gb10.py")


def _wait_ready(port: int, timeout_s: int = 300) -> bool:
    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2.0)
    return False


def _make_prompt(target_tokens: int, tag: int) -> str:
    unit = f"Record {tag}: alpha beta gamma delta epsilon zeta eta theta iota kappa.\n"
    n = max(1, target_tokens // 16)
    return (unit * n) + "Write a detailed paragraph explaining this record number and its structure."


def _stream_one(port: int, model_name: str, prompt: str, max_tokens: int) -> Dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = json.dumps({
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": 7,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    t_first = None
    chunks = 0
    prompt_tokens = 0
    completion_tokens = 0
    with urllib.request.urlopen(req, timeout=480) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except Exception:
                continue
            if obj.get("usage"):
                prompt_tokens = int(obj["usage"].get("prompt_tokens", prompt_tokens))
                completion_tokens = int(obj["usage"].get("completion_tokens", completion_tokens))
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if t_first is None:
                        t_first = time.monotonic()
                    chunks += 1
    t_end = time.monotonic()
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    dec_s = max(1e-6, (t_end - t_first)) if t_first is not None else 1e-6
    tok_count = completion_tokens if completion_tokens > 0 else chunks
    return {
        "ok": True,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": tok_count,
        "ttft_s": ttft,
        "dec_s": dec_s,
        "wall_s": t_end - t0,
        "dec_tok_s": max(0, tok_count - 1) / dec_s,
        "t_first": t_first or t_end,
        "t_end": t_end,
    }


def _parse_startup_stats(log_path: str) -> Dict[str, Any]:
    stats: Dict[str, Any] = {}
    if not os.path.isfile(log_path):
        return stats
    with open(log_path, encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    m = re.search(r"max_total_num_tokens=(\d+).*?available_gpu_mem=([\d.]+)\s*GB", txt)
    if m:
        stats["max_total_num_tokens"] = int(m.group(1))
        stats["available_gpu_mem_gb"] = float(m.group(2))
    m2 = re.search(r"Load weight end.*?avail mem=([\d.]+)\s*GB, mem usage=([\d.]+)\s*GB", txt)
    if m2:
        stats["avail_after_load_gb"] = float(m2.group(1))
        stats["weight_mem_gb"] = float(m2.group(2))
    m3 = re.search(r"Capture target decode CUDA graph end.*?mem usage=([\d.]+)\s*GB", txt)
    if m3:
        stats["cuda_graph_mem_gb"] = float(m3.group(1))
    m4 = re.search(r"\[GB10ZeroDupFullKVPool\] ALLOC:.*?num_blocks=(\d+)\s+\(([\d.]+)\s*MB", txt)
    if m4:
        stats["gb10_num_blocks"] = int(m4.group(1))
        stats["gb10_pool_mb"] = float(m4.group(2))
    return stats


def _bench_case(port: int, mode: str, bsz: int, L: int, gen_tokens: int) -> Dict[str, Any]:
    model_name = f"qwen38-{mode}"
    prompts = [_make_prompt(L, i) for i in range(bsz)]
    t0 = time.monotonic()
    res_list: List[Dict[str, Any]] = []
    errors: List[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=bsz) as ex:
        futs = [ex.submit(_stream_one, port, model_name, p, gen_tokens) for p in prompts]
        for f in concurrent.futures.as_completed(futs):
            try:
                res_list.append(f.result())
            except Exception as exc:
                errors.append(str(exc))
    wall = time.monotonic() - t0
    if not res_list:
        return {"B": bsz, "L_target": L, "ok_count": 0, "err_count": len(errors), "errors": errors[:3]}
    max_ttft = max(r["ttft_s"] for r in res_list)
    first_dec_start = min(r["t_first"] for r in res_list)
    last_dec_end = max(r["t_end"] for r in res_list)
    # Use shared decode window (from when all requests started decoding, else max(t_first))
    all_dec_start = max(r["t_first"] for r in res_list)
    tot_comp = sum(r["completion_tokens"] for r in res_list)
    avg_single_dec_tok_s = sum(r["dec_tok_s"] for r in res_list) / len(res_list)
    agg_dec_tok_s = (tot_comp - len(res_list)) / max(1e-6, last_dec_end - first_dec_start)
    return {
        "B": bsz,
        "L_target": L,
        "ok_count": len(res_list),
        "err_count": len(errors),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in res_list),
        "total_completion_tokens": tot_comp,
        "ttft_max_s": round(max_ttft, 2),
        "ttft_mean_s": round(sum(r["ttft_s"] for r in res_list) / len(res_list), 2),
        "steady_dec_tok_s_per_req": round(avg_single_dec_tok_s, 2),
        "steady_dec_tok_s_agg": round(agg_dec_tok_s, 2),
        "wall_s": round(wall, 2),
        "errors": errors[:3],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["gb10_full", "sgl_bf16", "sgl_fp8"])
    ap.add_argument("--port", type=int, default=30099)
    ap.add_argument("--mem-fraction-static", type=float, default=0.65)
    ap.add_argument("--max-running-requests", type=int, default=8)
    ap.add_argument("--max-mamba-cache-size", type=int, default=16)
    ap.add_argument("--cuda-graph-max-bs", type=int, default=8)
    ap.add_argument("--gen-tokens", type=int, default=128)
    args = ap.parse_args()

    out: Dict[str, Any] = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "modes": {}}
    if os.path.isfile(OUT_PATH):
        with open(OUT_PATH, encoding="utf-8") as f:
            out = json.load(f)

    # Fair cases covering both prefill TTFT and long-context concurrent Decode bandwidth!
    cases = [
        (1, 32768),
        (1, 65536),
        (1, 131072),
        (4, 32768),
        (8, 16384),
        (8, 40960),
    ]
    for mode in args.modes:
        name = "gb10-qwen38-test"
        subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        log_path = os.path.join(PROJECT_ROOT, "results", f"phase15_{mode}.log")
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        cmd = [
            sys.executable, LAUNCHER, "--mode", mode, "--name", name, "--port", str(args.port),
            "--mem-fraction-static", str(args.mem_fraction_static),
            "--max-running-requests", str(args.max_running_requests),
            "--max-mamba-cache-size", str(args.max_mamba_cache_size),
            "--cuda-graph-max-bs", str(args.cuda_graph_max_bs),
            "--max-blocks", "0",  # 0 = auto-size from SGLang's budgeted token capacity!
        ]
        print(f"[phase15] Launching {mode} ...", flush=True)
        with open(log_path, "w") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            try:
                if not _wait_ready(args.port, timeout_s=300):
                    print(f"[phase15] {mode} FAILED to start — check {log_path}", flush=True)
                    out["modes"][mode] = {"startup_error": True, "stats": _parse_startup_stats(log_path)}
                    continue
                stats = _parse_startup_stats(log_path)
                max_tok = int(stats.get("max_total_num_tokens", 0))
                print(f"[phase15] {mode} READY: {stats}", flush=True)
                # Mandatory 2-request warmup to eliminate cold-JIT bias!
                _stream_one(args.port, f"qwen38-{mode}", "Say hello briefly.", 16)
                _stream_one(args.port, f"qwen38-{mode}", _make_prompt(256, 99), 32)
                rows = []
                for bsz, L in cases:
                    if max_tok and bsz * int(L * 1.1) > max_tok:
                        rows.append({"B": bsz, "L_target": L, "skipped": True, "reason": f"exceeds max_total_num_tokens={max_tok}"})
                        print(f"  [{mode}] B={bsz} L={L}: SKIP (max_tok={max_tok})", flush=True)
                        continue
                    r = _bench_case(args.port, mode, bsz, L, args.gen_tokens)
                    rows.append(r)
                    print(
                        f"  [{mode}] B={bsz} L={L:6d}: ok={r['ok_count']}/{bsz} | "
                        f"TTFT={r.get('ttft_max_s', -1):6.2f}s | "
                        f"dec_agg={r.get('steady_dec_tok_s_agg', -1):5.2f} tok/s | "
                        f"dec_per={r.get('steady_dec_tok_s_per_req', -1):5.2f} tok/s | wall={r.get('wall_s', -1):6.2f}s",
                        flush=True,
                    )
                out["modes"][mode] = {"stats": stats, "rows": rows}
            finally:
                subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                try:
                    proc.wait(timeout=15)
                except Exception:
                    proc.kill()
        out["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"[phase15] saved {mode} -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
