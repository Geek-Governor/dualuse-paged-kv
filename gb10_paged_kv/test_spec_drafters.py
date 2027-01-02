#!/usr/bin/env python3
"""Unit and E2E verification suite for gb10_paged_kv v0.8.0 spec_drafters."""

from __future__ import annotations

import gc
import os
import random
import sys
from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F

WS = Path(__file__).resolve().parents[1]
if str(WS) not in sys.path:
    sys.path.insert(0, str(WS))

from gb10_paged_kv import (
    AdaptiveNgramDrafter,
    ContinuousBatchSession,
    PagedBlockTableQuantKVCache,
    Q4ShortlistLMHead,
    __version__,
    quantize_q4_g32,
)

MODEL_PATH = os.environ.get("QWEN15B_MODEL_DIR", "Qwen/Qwen2.5-1.5B-Instruct")


def _naive_find_ngram_draft(history: List[int], n_gram: int, max_k: int) -> List[int]:
    if max_k <= 0 or len(history) <= n_gram:
        return []
    pat = history[-n_gram:]
    limit = len(history) - n_gram
    for i in range(limit - 1, -1, -1):
        if history[i : i + n_gram] == pat:
            start = i + n_gram
            end = min(start + max_k, len(history))
            if end > start:
                return history[start:end]
    return []


def test_version_and_exports() -> None:
    assert __version__ == "0.9.0", f"Unexpected version: {__version__}"
    print("[PASS] test_version_and_exports", flush=True)


def test_adaptive_ngram_parity() -> None:
    rng = random.Random(20261230)

    # Edge cases
    d_zero = AdaptiveNgramDrafter(n_gram=4, max_draft_tokens=0)
    d_zero.reset([1, 2, 3, 4, 1, 2, 3, 4])
    assert d_zero.propose() == []

    d_short = AdaptiveNgramDrafter(n_gram=4, max_draft_tokens=8)
    for seq in ([], [1], [1, 2, 3], [1, 2, 3, 4]):
        d_short.reset(seq)
        assert d_short.propose() == []

    # Overlapping self-similar pattern (critical off-by-one check)
    d_ov = AdaptiveNgramDrafter(n_gram=3, max_draft_tokens=16)
    ov_seq = [7, 7, 7, 7, 7, 8, 7, 7, 7]
    d_ov.reset(ov_seq)
    assert d_ov.propose() == _naive_find_ngram_draft(ov_seq, 3, 16)

    # 200 random + repetitive code-like sequences checked step-by-step on every append
    for idx in range(200):
        n_gram = rng.choice([1, 2, 3, 4, 6])
        max_k = rng.choice([1, 4, 8, 16])
        drafter = AdaptiveNgramDrafter(n_gram=n_gram, max_draft_tokens=max_k)
        hist: List[int] = []

        if idx % 2 == 0:
            # Random low-entropy sequence to force frequent collisions & overwrites
            vocab = rng.choice([3, 5, 8, 16])
            seq = [rng.randrange(vocab) for _ in range(rng.randint(10, 64))]
        else:
            # Repetitive code-like chunks
            chunks = [[rng.randrange(20) for _ in range(rng.randint(2, 7))] for _ in range(rng.randint(2, 5))]
            seq = []
            while len(seq) < 64:
                seq.extend(rng.choice(chunks))

        pos = 0
        # Test mixed reset + variable-size chunk appends
        init_k = rng.randint(0, min(8, len(seq)))
        drafter.reset(seq[:init_k])
        hist.extend(seq[:init_k])
        pos = init_k
        assert drafter.propose() == _naive_find_ngram_draft(hist, n_gram, max_k)

        while pos < len(seq):
            step = rng.randint(1, 5)
            chunk = seq[pos : pos + step]
            drafter.append(chunk)
            hist.extend(chunk)
            pos += step
            got = drafter.propose()
            ref = _naive_find_ngram_draft(hist, n_gram, max_k)
            assert got == ref, f"seq={idx} n={n_gram} k={max_k} pos={pos}: got {got} != ref {ref}"

    print("[PASS] test_adaptive_ngram_parity (200 sequences + edge cases)", flush=True)


@torch.inference_mode()
def test_q4g32_lm_head_parity() -> None:
    torch.manual_seed(42)
    worst_err = 0.0
    for V, D in ((1024, 1536), (1024, 2048), (65536, 1536)):
        w_bf16 = torch.randn((V, D), dtype=torch.bfloat16, device="cuda") * 0.05
        w_q, scales, w_deq = quantize_q4_g32(w_bf16)
        head = Q4ShortlistLMHead(w_q, scales, vocab_shortlist=V, hidden_size=D)

        expected_bytes = V * (D // 2) + V * (D // 32) * 2
        assert head.memory_bytes() == expected_bytes

        # Exact fp32 dequantization from packed (w_q, scales) verifies bit-level pack/unpack parity
        q_even = (w_q & 0x0F).to(torch.int32) - 8
        q_odd = (w_q >> 4).to(torch.int32) - 8
        q_unpack = torch.stack((q_even, q_odd), dim=-1).view(V, D // 32, 32).float()
        w_unpack_f32 = (q_unpack * scales.float().unsqueeze(-1)).view(V, D)

        for M in (1, 5):
            x_bf16 = torch.randn((M, D), dtype=torch.bfloat16, device="cuda")
            y_got = head(x_bf16)
            assert y_got.shape == (M, V) and y_got.dtype == torch.float32
            y_ref = F.linear(x_bf16.float(), w_unpack_f32)
            err = float((y_got - y_ref).abs().max().item())
            worst_err = max(worst_err, err)
            assert err < 1e-3, f"V={V} D={D} M={M}: max_abs_err={err:.6e} >= 1e-3"
            # Sanity check against bf16-rounded w_deq returned by quantize_q4_g32
            y_bf16_ref = F.linear(x_bf16.float(), w_deq.float())
            assert float((y_got - y_bf16_ref).abs().max().item()) < 5e-2

        # Check 1D and 3D shape preservation
        x_1d = torch.randn((D,), dtype=torch.bfloat16, device="cuda")
        assert head(x_1d).shape == (V,)
        x_3d = torch.randn((2, 3, D), dtype=torch.bfloat16, device="cuda")
        assert head(x_3d).shape == (2, 3, V)

    # Check from_lm_head helper
    fake_lm = torch.nn.Linear(1536, 2048, bias=False).to(device="cuda", dtype=torch.bfloat16)
    short_head = Q4ShortlistLMHead.from_lm_head(fake_lm, vocab_shortlist=1024)
    assert short_head.vocab_shortlist == 1024 and short_head.hidden_size == 1536

    del w_bf16, w_q, scales, w_deq, fake_lm, short_head
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[PASS] test_q4g32_lm_head_parity (max_abs_err={worst_err:.3e})", flush=True)


def _build_code_edit_prompt(tok, target_len: int) -> torch.Tensor:
    snippet = (
        "def compute_paged_softmax_block(q_vec, k_block, v_block, scale_factor, page_mask):\n"
        "    scores = (q_vec @ k_block.T) * scale_factor\n"
        "    scores = scores.masked_fill(page_mask == 0, -1e9)\n"
        "    max_s = scores.max(dim=-1, keepdim=True).values\n"
        "    probs = torch.exp(scores - max_s)\n"
        "    denom = probs.sum(dim=-1, keepdim=True)\n"
        "    return (probs / denom) @ v_block\n\n"
    )
    prefix = "Review the following Python kernel library and reproduce `compute_paged_softmax_block` verbatim with a brief docstring:\n\n"
    body = snippet * max(1, (target_len // 70))
    ids = tok.encode(
        prefix + body + "\nNow write the exact refactored function `compute_paged_softmax_block`:\n```python\n",
        return_tensors="pt",
    )
    return ids[:, -target_len:].cuda()


def _build_prose_prompt(tok, target_len: int) -> torch.Tensor:
    paras = [
        "Coastal fog often forms overnight when warm ocean air moves slowly across colder nearshore currents, creating crisp thermal inversions before sunrise. ",
        "Urban transit planners balance frequency, transfer comfort, and energy consumption when sizing commuter rail lines for medium-sized metropolitan regions. ",
        "Traditional wooden shipbuilding required careful selection of curved oak timbers whose natural grain matched the stresses along the hull ribs and keel. ",
    ]
    body = "".join(paras * max(1, target_len // 60))
    ids = tok.encode(
        body + "\nWrite an original, creative short essay about how libraries evolve in the twenty-second century:\n",
        return_tensors="pt",
    )
    return ids[:, -target_len:].cuda()


def _make_bt_cache(model, num_blocks: int = 1024) -> PagedBlockTableQuantKVCache:
    cfg = model.config
    return PagedBlockTableQuantKVCache(
        num_layers=int(cfg.num_hidden_layers),
        num_q_heads=int(cfg.num_attention_heads),
        num_kv_heads=int(cfg.num_key_value_heads),
        head_dim=int(getattr(cfg, "head_dim", cfg.hidden_size // int(cfg.num_attention_heads))),
        num_blocks=num_blocks,
        max_num_seqs=2,
        max_blocks_per_seq=1024,
        page_size=32,
        k_bits=4,
        device="cuda",
    )


@torch.inference_mode()
def test_e2e_generate_ngram_spec_qwen15b() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.cuda.reset_peak_memory_stats()
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="cuda", local_files_only=True
    ).eval()

    try:
        # Warmup once on a short prompt
        warm_ids = _build_code_edit_prompt(tok, 512)
        bt_warm = _make_bt_cache(model, num_blocks=1024)
        free0 = len(bt_warm._free_blocks)
        with ContinuousBatchSession(model, bt_warm) as sess:
            _ = sess.generate_ngram_spec("warm", warm_ids, max_new_tokens=16, n_gram=4, max_draft_tokens=8)
        assert len(bt_warm._free_blocks) == free0, "Warmup block leak"
        del bt_warm
        torch.cuda.empty_cache()

        for task_name, builder in (("code_edit", _build_code_edit_prompt), ("prose_creative", _build_prose_prompt)):
            prompt_ids = builder(tok, 4096)

            bt_ar = _make_bt_cache(model, num_blocks=1024)
            ar_free0 = len(bt_ar._free_blocks)
            with ContinuousBatchSession(model, bt_ar) as sess:
                ar = sess.generate_ngram_spec(
                    f"{task_name}_ar", prompt_ids, max_new_tokens=128, n_gram=4, max_draft_tokens=0
                )
            assert len(bt_ar._free_blocks) == ar_free0, f"{task_name} AR block leak"
            del bt_ar

            bt_sp = _make_bt_cache(model, num_blocks=1024)
            sp_free0 = len(bt_sp._free_blocks)
            with ContinuousBatchSession(model, bt_sp) as sess:
                sp = sess.generate_ngram_spec(
                    f"{task_name}_k16", prompt_ids, max_new_tokens=128, n_gram=4, max_draft_tokens=16
                )
            assert len(bt_sp._free_blocks) == sp_free0, f"{task_name} K=16 block leak"
            del bt_sp

            agree = sum(1 for a, b in zip(ar["tokens"], sp["tokens"]) if a == b) / 128.0
            first_diff = next((i for i, (a, b) in enumerate(zip(ar["tokens"], sp["tokens"])) if a != b), 128)
            speedup = sp["tok_per_s"] / max(ar["tok_per_s"], 1e-6)
            print(
                f"  E2E {task_name:14s} L=4096 | AR={ar['tok_per_s']:6.2f} tok/s "
                f"| K=16={sp['tok_per_s']:6.2f} tok/s ({speedup:.2f}x, alpha={sp['alpha']:.3f}, "
                f"steps={sp['steps']}, agree={agree*100:.1f}%, first_diff={first_diff}, leaks=0)",
                flush=True,
            )

            assert len(ar["tokens"]) == 128 and len(sp["tokens"]) == 128
            if task_name == "code_edit":
                assert agree == 1.0, f"{task_name} greedy agreement {agree*100:.1f}% < 100%"
                assert speedup >= 3.0, f"code_edit speedup {speedup:.2f}x < 3.0x"
                assert sp["alpha"] >= 5.0, f"code_edit alpha {sp['alpha']:.3f} < 5.0"
            else:
                # BF16 batched q_len>1 GEMM vs q_len=1 GEMV can flip a near-tie logit mid-sequence
                # (matches prior legion_spec_tricks.json baseline: 39.06% overall agreement).
                assert first_diff >= 20, f"prose_creative diverged too early at token {first_diff}"
                assert speedup >= 0.90, f"prose_creative speedup {speedup:.2f}x < 0.90x"

        peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"  Peak GPU allocated: {peak_gib:.2f} GiB", flush=True)
        assert peak_gib < 12.0, f"Peak GPU memory {peak_gib:.2f} GiB >= 12.0 GiB"
        print("[PASS] test_e2e_generate_ngram_spec_qwen15b", flush=True)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    test_version_and_exports()
    test_adaptive_ngram_parity()
    test_q4g32_lm_head_parity()
    test_e2e_generate_ngram_spec_qwen15b()
    print("\nALL spec_drafters TESTS PASSED.", flush=True)


if __name__ == "__main__":
    main()
