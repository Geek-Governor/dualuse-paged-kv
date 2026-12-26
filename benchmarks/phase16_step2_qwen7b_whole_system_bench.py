"""Phase 16 Step 2: Fair Warmed Whole-System SGLang 0.5.19 Benchmark on `Qwen2.5-7B-Instruct`.

Pure full-attention model: 28/28 layers are `full_attention` (`D=128, 28Q:4KV, G=7`, BF16 weights).
Measures:
  1) Exact `max_total_num_tokens` & pool bytes under IDENTICAL `--mem-fraction-static`
  2) `TTFT / Prefill (s)` & `wall_s`
  3) **Clean post-prefill steady-state Decode (`tok/s`)**: counts ONLY tokens arriving AFTER
     `max(t_first)` across the batch, preventing chunked-prefill stagger from polluting `B=4/8/16`!

Runs an isolated container on port 30099 without touching any existing production server.
Saves: `results/phase16_step2_qwen7b_whole_system_bench.json`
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
OUT_PATH = os.path.join(PROJECT_ROOT, "results", "phase16_step2_qwen7b_whole_system_bench.json")
LAUNCHER = os.path.join(PROJECT_ROOT, "sglang_integration", "launch_sglang_gb10.py")
HOST_MODEL_DIR = os.environ.get("QWEN7B_MODEL_DIR", "Qwen/Qwen2.5-7B-Instruct")
CTR_MODEL_DIR = "/models/Qwen2.5-7B-Instruct"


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
    tok_times: List[float] = []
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
                    now = time.monotonic()
                    if t_first is None:
                        t_first = now
                    tok_times.append(now)
    t_end = time.monotonic()
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    dec_s = max(1e-6, (t_end - t_first)) if t_first is not None else 1e-6
    tok_count = completion_tokens if completion_tokens > 0 else len(tok_times)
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
        "tok_times": tok_times,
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
    model_name = f"qwen7b-{mode}"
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
    mean_ttft = sum(r["ttft_s"] for r in res_list) / len(res_list)
    first_dec_start = min(r["t_first"] for r in res_list)
    all_dec_start = max(r["t_first"] for r in res_list)
    last_dec_end = max(r["t_end"] for r in res_list)
    tot_comp = sum(r["completion_tokens"] for r in res_list)

    # Clean post-prefill steady-state decode window: tokens strictly in [all_dec_start, min_end]
    min_dec_end = min(r["t_end"] for r in res_list)
    if min_dec_end - all_dec_start > 1.0:
        win_toks = sum(
            sum(1 for ts in r["tok_times"] if all_dec_start <= ts <= min_dec_end)
            for r in res_list
        )
        steady_win_s = min_dec_end - all_dec_start
        clean_agg_dec = max(0, win_toks - len(res_list)) / steady_win_s
    else:
        clean_agg_dec = (tot_comp - len(res_list)) / max(1e-6, last_dec_end - first_dec_start)
        steady_win_s = last_dec_end - first_dec_start

    avg_single = sum(r["dec_tok_s"] for r in res_list) / len(res_list)
    return {
        "B": bsz,
        "L_target": L,
        "ok_count": len(res_list),
        "err_count": len(errors),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in res_list),
        "total_completion_tokens": tot_comp,
        "ttft_max_s": round(max_ttft, 2),
        "ttft_mean_s": round(mean_ttft, 2),
        "clean_steady_dec_agg_tok_s": round(clean_agg_dec, 2),
        "clean_steady_win_s": round(steady_win_s, 2),
        "dec_tok_s_per_req_mean": round(avg_single, 2),
        "wall_s": round(wall, 2),
        "errors": errors[:3],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["gb10_full", "sgl_bf16", "sgl_fp8"])
    ap.add_argument("--port", type=int, default=30099)
    ap.add_argument("--mem-fraction-static", type=float, default=0.65)
    ap.add_argument("--max-running-requests", type=int, default=16)
    ap.add_argument("--cuda-graph-max-bs", type=int, default=16)
    ap.add_argument("--chunked-prefill-size", type=int, default=4096)
    ap.add_argument("--gen-tokens", type=int, default=192)
    args = ap.parse_args()

    out: Dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": "Qwen2.5-7B-Instruct (28/28 full_attention, D=128, G=7)",
        "mem_fraction_static": args.mem_fraction_static,
        "modes": {},
    }
    if os.path.isfile(OUT_PATH):
        with open(OUT_PATH, encoding="utf-8") as f:
            out = json.load(f)

    cases = [
        (1, 16384),
        (1, 28672),
        (4, 16384),
        (8, 16384),
        (16, 16384),
        (16, 28672),
    ]
    for mode in args.modes:
        name = "gb10-qwen7b-test"
        subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        log_path = os.path.join(PROJECT_ROOT, "results", f"phase16_qwen7b_{mode}.log")
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        cmd = [
            sys.executable, LAUNCHER,
            "--mode", mode, "--name", name, "--port", str(args.port),
            "--model-path", CTR_MODEL_DIR, "--revision", "",
            "--model-mount", f"{HOST_MODEL_DIR}:{CTR_MODEL_DIR}",
            "--served-model-name", f"qwen7b-{mode}",
            "--context-length", "32768", "--no-hybrid", "--num-q-heads", "28",
            "--mem-fraction-static", str(args.mem_fraction_static),
            "--max-running-requests", str(args.max_running_requests),
            "--cuda-graph-max-bs", str(args.cuda_graph_max_bs),
            "--chunked-prefill-size", str(args.chunked_prefill_size),
            "--max-blocks", "0",
        ]
        print(f"[phase16-7b] Launching {mode} ...", flush=True)
        with open(log_path, "w") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            try:
                if not _wait_ready(args.port, timeout_s=240):
                    print(f"[phase16-7b] {mode} FAILED to start — check {log_path}", flush=True)
                    out["modes"][mode] = {"startup_error": True, "stats": _parse_startup_stats(log_path)}
                    continue
                stats = _parse_startup_stats(log_path)
                max_tok = int(stats.get("max_total_num_tokens", 0))
                print(f"[phase16-7b] {mode} READY: {stats}", flush=True)
                # Mandatory 2-request warmup (zero cold-JIT bias)
                _stream_one(args.port, f"qwen7b-{mode}", "Say hello briefly.", 16)
                _stream_one(args.port, f"qwen7b-{mode}", _make_prompt(256, 99), 32)
                rows = []
                for bsz, L in cases:
                    if max_tok and bsz * int(L * 1.08) > max_tok:
                        rows.append({"B": bsz, "L_target": L, "skipped": True, "reason": f"exceeds max_total_num_tokens={max_tok}"})
                        print(f"  [{mode}] B={bsz:2d} L={L:5d}: SKIP (max_tok={max_tok})", flush=True)
                        continue
                    r = _bench_case(args.port, mode, bsz, L, args.gen_tokens)
                    rows.append(r)
                    print(
                        f"  [{mode}] B={bsz:2d} L={L:5d}: ok={r['ok_count']}/{bsz} | "
                        f"TTFT={r.get('ttft_max_s', -1):6.2f}s | "
                        f"clean_dec_agg={r.get('clean_steady_dec_agg_tok_s', -1):6.2f} tok/s (win={r.get('clean_steady_win_s', -1):.1f}s) | "
                        f"wall={r.get('wall_s', -1):6.2f}s",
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
        print(f"[phase16-7b] saved {mode} -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
