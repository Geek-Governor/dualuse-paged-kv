"""Phase 16 Step 3: Statistical Long-Context Blind Accuracy Benchmark (N=64 RULER-Style Tasks).

Runs 64 deterministic tasks (`temp=0.0, seed=42, max_tokens=256`, batched B=4) on
`Qwen2.5-7B-Instruct` across 4 length tiers (`4K, 10K, 18K, 26K` = 16 tasks/tier) × 4 types:
  1) single_needle: exact 6-digit passkey retrieval at varied depth (10/35/65/90%)
  2) multi_needle_sum: sum of 2 widely separated 4-digit codes
  3) multi_hop_var: 3-step scattered variable arithmetic (`X = a; Y = X + b; Z = Y * c`)
  4) distractor_kv: target key buried among 8 visually similar distractor keys

Reports exact accuracy, 95% Wilson CI, and exact two-sided McNemar p-value vs `sgl_bf16` & `sgl_fp8`.
Saves: `results/phase16_step3_qwen7b_ruler64_blind.json`
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(PROJECT_ROOT, "results", "phase16_step3_qwen7b_ruler64_blind.json")
LAUNCHER = os.path.join(PROJECT_ROOT, "sglang_integration", "launch_sglang_gb10.py")
HOST_MODEL_DIR = os.environ.get("QWEN7B_MODEL_DIR", "Qwen/Qwen2.5-7B-Instruct")
CTR_MODEL_DIR = "/models/Qwen2.5-7B-Instruct"

FILLER_SENTENCES = [
    "The morning fog drifted steadily over the coastal pine ridge before dissipating near noon.",
    "Quarterly inventory audits confirmed stable supplies across the regional distribution centers.",
    "Archival manuscripts from the maritime guild cataloged dozens of timber grading conventions.",
    "Automated weather buoys reported mild westerly swells and consistent barometric pressure.",
    "Structural engineers reviewed expansion joint tolerances along the northern overpass span.",
    "Botanical surveys documented three previously unmapped fern species along the basalt ravine.",
]


def _make_filler(rng: random.Random, approx_tokens: int) -> List[str]:
    n_sent = max(8, approx_tokens // 15)
    return [FILLER_SENTENCES[rng.randrange(len(FILLER_SENTENCES))] for _ in range(n_sent)]


def _insert_at(lines: List[str], frac: float, text: str) -> None:
    idx = max(0, min(len(lines), int(len(lines) * frac)))
    lines.insert(idx, text)


def build_ruler64() -> List[Dict[str, Any]]:
    rng = random.Random(20261664)
    tiers = [4000, 10000, 18000, 26000]
    depths = [0.10, 0.35, 0.65, 0.90]
    items: List[Dict[str, Any]] = []

    for L in tiers:
        # 4 single_needle
        for di, dep in enumerate(depths):
            code = rng.randint(100000, 999999)
            lines = _make_filler(rng, L)
            _insert_at(lines, dep, f"IMPORTANT MEMO: The secret vault passkey for Station-Omega is {code}.")
            prompt = (
                " ".join(lines)
                + "\n\nQuestion: What is the exact 6-digit secret vault passkey for Station-Omega? "
                "Output ONLY the 6-digit number at the very end after 'ANSWER: '."
            )
            items.append({"id": f"sn_{L}_{di}", "type": "single_needle", "tier": L, "depth": dep, "prompt": prompt, "answer": str(code)})

        # 4 multi_needle_sum
        for di, (d1, d2) in enumerate([(0.12, 0.82), (0.20, 0.68), (0.30, 0.88), (0.15, 0.55)]):
            a = rng.randint(1000, 4999)
            b = rng.randint(1000, 4999)
            lines = _make_filler(rng, L)
            _insert_at(lines, d1, f"LEDGER ENTRY ALPHA: Batch value ALPHA = {a}.")
            _insert_at(lines, d2, f"LEDGER ENTRY BETA: Batch value BETA = {b}.")
            prompt = (
                " ".join(lines)
                + "\n\nQuestion: Compute ALPHA + BETA exactly. "
                "Show brief arithmetic and end with 'ANSWER: <integer>'."
            )
            items.append({"id": f"mn_{L}_{di}", "type": "multi_needle_sum", "tier": L, "depth": d2, "prompt": prompt, "answer": str(a + b)})

        # 4 multi_hop_var
        for di, (d1, d2, d3) in enumerate([(0.10, 0.45, 0.82), (0.18, 0.52, 0.88), (0.14, 0.60, 0.90), (0.22, 0.48, 0.78)]):
            x = rng.randint(12, 45)
            add_b = rng.randint(7, 29)
            mul_c = rng.randint(3, 9)
            z = (x + add_b) * mul_c
            lines = _make_filler(rng, L)
            _insert_at(lines, d1, f"SPEC NOTE 1: Parameter VAR_X = {x}.")
            _insert_at(lines, d2, f"SPEC NOTE 2: Parameter VAR_Y = VAR_X + {add_b}.")
            _insert_at(lines, d3, f"SPEC NOTE 3: Parameter VAR_Z = VAR_Y * {mul_c}.")
            prompt = (
                " ".join(lines)
                + "\n\nQuestion: What is the exact integer value of VAR_Z? "
                "Show the 3 steps briefly and end with 'ANSWER: <integer>'."
            )
            items.append({"id": f"mh_{L}_{di}", "type": "multi_hop_var", "tier": L, "depth": d3, "prompt": prompt, "answer": str(z)})

        # 4 distractor_kv
        for di, dep in enumerate(depths):
            tag = rng.randint(10, 99)
            target_val = rng.randint(10000, 99999)
            lines = _make_filler(rng, L)
            for k in range(8):
                df = (k + 0.5) / 8.0
                fake_tag = tag + k + 1
                fake_val = rng.randint(10000, 99999)
                _insert_at(lines, df, f"REGISTRY RECORD: Key K-{fake_tag}B maps to value {fake_val}.")
            _insert_at(lines, dep, f"REGISTRY RECORD: Key K-{tag}A maps to value {target_val}.")
            prompt = (
                " ".join(lines)
                + f"\n\nQuestion: What is the exact numeric value for Key K-{tag}A (note the letter A)? "
                "End your response with 'ANSWER: <integer>'."
            )
            items.append({"id": f"dk_{L}_{di}", "type": "distractor_kv", "tier": L, "depth": dep, "prompt": prompt, "answer": str(target_val)})

    assert len(items) == 64
    return items


def _extract_answer(text: str) -> str:
    m = re.findall(r"ANSWER:\s*(-?\d+)", text, flags=re.IGNORECASE)
    if m:
        return m[-1]
    nums = re.findall(r"-?\d+", text)
    return nums[-1] if nums else ""


def _wilson_ci(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _mcnemar_exact_p(a_ok: List[bool], b_ok: List[bool]) -> Dict[str, Any]:
    b = sum(1 for x, y in zip(a_ok, b_ok) if x and not y)
    c = sum(1 for x, y in zip(a_ok, b_ok) if not x and y)
    n = b + c
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p_two_sided": 1.0}
    m = min(b, c)
    p_one = sum(math.comb(n, i) for i in range(m + 1)) * (0.5 ** n)
    return {"a_only": b, "b_only": c, "p_two_sided": round(min(1.0, 2.0 * p_one), 5)}


def _wait_ready(port: int, timeout_s: int = 240) -> bool:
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


def _call_one(port: int, model_name: str, item: Dict[str, Any], max_tokens: int) -> Dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = json.dumps({
        "model": model_name,
        "messages": [{"role": "user", "content": item["prompt"]}],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.monotonic() - t0
    msg = data["choices"][0]["message"].get("content") or ""
    pred = _extract_answer(msg)
    ok = pred == item["answer"]
    u = data.get("usage") or {}
    return {
        "id": item["id"],
        "type": item["type"],
        "tier": item["tier"],
        "expected": item["answer"],
        "pred": pred,
        "ok": ok,
        "prompt_tokens": int(u.get("prompt_tokens", 0)),
        "completion_tokens": int(u.get("completion_tokens", 0)),
        "wall_s": round(dt, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["sgl_bf16", "sgl_fp8", "gb10_full"])
    ap.add_argument("--port", type=int, default=30099)
    ap.add_argument("--mem-fraction-static", type=float, default=0.65)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    items = build_ruler64()
    out: Dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": "Qwen2.5-7B-Instruct",
        "num_tasks": len(items),
        "modes": {},
    }
    if os.path.isfile(OUT_PATH):
        with open(OUT_PATH, encoding="utf-8") as f:
            out = json.load(f)

    for mode in args.modes:
        name = "gb10-qwen7b-test"
        subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        log_path = os.path.join(PROJECT_ROOT, "results", f"phase16_ruler_{mode}.log")
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        cmd = [
            sys.executable, LAUNCHER,
            "--mode", mode, "--name", name, "--port", str(args.port),
            "--model-path", CTR_MODEL_DIR, "--revision", "",
            "--model-mount", f"{HOST_MODEL_DIR}:{CTR_MODEL_DIR}",
            "--served-model-name", f"qwen7b-{mode}",
            "--context-length", "32768", "--no-hybrid", "--num-q-heads", "28",
            "--mem-fraction-static", str(args.mem_fraction_static),
            "--max-running-requests", str(max(8, args.concurrency)),
            "--cuda-graph-max-bs", str(max(8, args.concurrency)),
            "--chunked-prefill-size", "4096",
            "--max-blocks", "0",
        ]
        print(f"[ruler64] Launching {mode} ...", flush=True)
        t_start = time.monotonic()
        with open(log_path, "w") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            try:
                if not _wait_ready(args.port, timeout_s=240):
                    print(f"[ruler64] {mode} FAILED to start — check {log_path}", flush=True)
                    out["modes"][mode] = {"startup_error": True}
                    continue
                # Warmup
                _call_one(args.port, f"qwen7b-{mode}", {"id": "w", "type": "w", "tier": 0, "prompt": "Say 42.", "answer": "42"}, 16)
                res_map: Dict[str, Dict[str, Any]] = {}
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                    futs = {ex.submit(_call_one, args.port, f"qwen7b-{mode}", it, args.max_tokens): it["id"] for it in items}
                    for f in concurrent.futures.as_completed(futs):
                        iid = futs[f]
                        try:
                            res_map[iid] = f.result()
                        except Exception as exc:
                            it = next(x for x in items if x["id"] == iid)
                            res_map[iid] = {"id": iid, "type": it["type"], "tier": it["tier"], "expected": it["answer"], "ok": False, "error": str(exc)}
                ordered = [res_map[it["id"]] for it in items]
                passed = sum(1 for r in ordered if r.get("ok"))
                by_tier = {}
                for L in (4000, 10000, 18000, 26000):
                    sub = [r for r in ordered if r["tier"] == L]
                    by_tier[str(L)] = f"{sum(1 for r in sub if r.get('ok'))}/{len(sub)}"
                by_type = {}
                for tp in ("single_needle", "multi_needle_sum", "multi_hop_var", "distractor_kv"):
                    sub = [r for r in ordered if r["type"] == tp]
                    by_type[tp] = f"{sum(1 for r in sub if r.get('ok'))}/{len(sub)}"
                ci = _wilson_ci(passed, len(ordered))
                wall_all = round(time.monotonic() - t_start, 1)
                print(
                    f"[ruler64] {mode}: {passed}/{len(ordered)} ({100*passed/len(ordered):.1f}%, 95% CI {ci}) | "
                    f"tier={by_tier} | type={by_type} | {wall_all}s",
                    flush=True,
                )
                out["modes"][mode] = {
                    "passed": passed,
                    "total": len(ordered),
                    "accuracy": round(passed / len(ordered), 4),
                    "wilson_95_ci": list(ci),
                    "by_tier": by_tier,
                    "by_type": by_type,
                    "wall_s": wall_all,
                    "items": ordered,
                }
            finally:
                subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                try:
                    proc.wait(timeout=15)
                except Exception:
                    proc.kill()

        # Recompute paired McNemar stats against available baselines
        m_dict = out["modes"]
        comparisons: Dict[str, Any] = {}
        for a in ("gb10_full", "gb10_k8v4"):
            if a in m_dict and "items" in m_dict[a]:
                a_ok = [bool(r.get("ok")) for r in m_dict[a]["items"]]
                for b in ("sgl_bf16", "sgl_fp8"):
                    if b in m_dict and "items" in m_dict[b]:
                        b_ok = [bool(r.get("ok")) for r in m_dict[b]["items"]]
                        comparisons[f"{a}_vs_{b}"] = _mcnemar_exact_p(a_ok, b_ok)
        out["mcnemar_comparisons"] = comparisons
        out["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"[ruler64] saved {mode} -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
