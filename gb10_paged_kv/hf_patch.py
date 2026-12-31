"""Drop-in multi-architecture Hugging Face transformers 5.x attention patchers (v0.5.0).

Supports instance-level hooking across Qwen2/2.5, Qwen3 (with q_norm/k_norm), Llama-3.x,
and Mistral without mutating global module classes.
"""

from __future__ import annotations

from contextlib import contextmanager
import sys
import time
import types
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from .block_table_cache import PagedBlockTableQuantKVCache
from .cache import DualUseQuantPagedKVCache, StaticPagedKVCache
from .cuda_spec_verify_backend import (
    commit_spec_accepted as _commit_spec_accepted,
    dualuse_spec_verify_forward,
)
from .spec_drafters import AdaptiveNgramDrafter


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _fallback_apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    bsz, n_kv, slen, head_dim = hidden_states.shape
    return hidden_states[:, :, None, :, :].expand(bsz, n_kv, n_rep, slen, head_dim).reshape(bsz, n_kv * n_rep, slen, head_dim)


def _resolve_model_attention_layers(model: Any) -> List[Tuple[int, Any]]:
    """Locate decoder `self_attn` module instances across Qwen2/2.5/3, Llama, and Mistral."""
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        raise ValueError(f"Unsupported model structure for attention patching: {type(model).__name__}")
    out: List[Tuple[int, Any]] = []
    for idx, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            raise ValueError(f"Layer {idx} missing self_attn attribute on {type(layer).__name__}")
        out.append((idx, attn))
    return out


def _resolve_rope_fn(attn: Any):
    mod = sys.modules.get(attn.__class__.__module__)
    fn = getattr(mod, "apply_rotary_pos_emb", None) if mod is not None else None
    return fn if callable(fn) else _fallback_apply_rotary_pos_emb


def _project_qkv_rope(attn: Any, hidden_states: torch.Tensor, position_embeddings: Tuple[torch.Tensor, torch.Tensor]):
    input_shape = hidden_states.shape[:-1]
    head_dim = int(attn.head_dim)
    hidden_shape = (*input_shape, -1, head_dim)
    q_raw = attn.q_proj(hidden_states).view(hidden_shape)
    k_raw = attn.k_proj(hidden_states).view(hidden_shape)
    v_raw = attn.v_proj(hidden_states).view(hidden_shape)
    # Qwen3-style per-head QK RMSNorm support (no-op on Qwen2/2.5/Llama/Mistral)
    q_norm = getattr(attn, "q_norm", None)
    k_norm = getattr(attn, "k_norm", None)
    if q_norm is not None:
        q_raw = q_norm(q_raw)
    if k_norm is not None:
        k_raw = k_norm(k_raw)
    query_states = q_raw.transpose(1, 2)
    key_states = k_raw.transpose(1, 2)
    value_states = v_raw.transpose(1, 2)
    cos, sin = position_embeddings
    rope_fn = _resolve_rope_fn(attn)
    query_states, key_states = rope_fn(query_states, key_states, cos, sin)
    n_groups = getattr(attn, "num_key_value_groups", None)
    if n_groups is None:
        n_groups = int(query_states.shape[1]) // int(key_states.shape[1])
    return input_shape, query_states, key_states, value_states, int(n_groups)


def _bind_instance_forwards(
    attn_layers: List[Tuple[int, Any]],
    make_forward_fn,
) -> List[Tuple[Any, bool, Any]]:
    saved: List[Tuple[Any, bool, Any]] = []
    for layer_idx, attn in attn_layers:
        had_own = "forward" in attn.__dict__
        prev = attn.__dict__.get("forward")
        saved.append((attn, had_own, prev))
        attn.forward = types.MethodType(make_forward_fn(layer_idx), attn)
    return saved


def _restore_instance_forwards(saved: List[Tuple[Any, bool, Any]]) -> None:
    for attn, had_own, prev in saved:
        if had_own:
            attn.__dict__["forward"] = prev
        else:
            attn.__dict__.pop("forward", None)


@contextmanager
def patch_hf_attention(
    model: Any,
    cache: Union[StaticPagedKVCache, DualUseQuantPagedKVCache],
    use_quest: bool = True,
    budget_tokens: int = 512,
    pin_sink: int = 1,
    pin_win: int = 1,
) -> Iterator[None]:
    """Instance-level context manager routing decoder attention through StaticPagedKVCache / DualUseQuantPagedKVCache."""
    is_quant = isinstance(cache, DualUseQuantPagedKVCache)
    attn_layers = _resolve_model_attention_layers(model)

    def _make_fwd(default_idx: int):
        def patched_forward(
            self: Any,
            hidden_states: torch.Tensor,
            position_embeddings: Tuple[torch.Tensor, torch.Tensor],
            attention_mask: Optional[torch.Tensor] = None,
            cache_arg: Optional[Any] = None,
            **kwargs: Any,
        ):
            layer_idx = int(getattr(self, "layer_idx", default_idx))
            input_shape, query_states, key_states, value_states, n_groups = _project_qkv_rope(
                self, hidden_states, position_embeddings
            )
            if int(query_states.shape[2]) > 1:
                cache.append_prefill(layer_idx, key_states, value_states)
                k_rep = _repeat_kv(key_states, n_groups)
                v_rep = _repeat_kv(value_states, n_groups)
                attn_output = F.scaled_dot_product_attention(
                    query_states, k_rep, v_rep, attn_mask=attention_mask, is_causal=(attention_mask is None)
                )
                attn_output = attn_output.transpose(1, 2).contiguous()
            else:
                if is_quant:
                    cache.append_decode_token(layer_idx, key_states, value_states)
                else:
                    cache.append_decode_token(layer_idx, key_states, value_states, update_bbox=use_quest)
                if use_quest:
                    attn_output = cache.decode_minimal_pin_quest(
                        layer_idx, query_states, budget_tokens=budget_tokens, pin_sink=pin_sink, pin_win=pin_win
                    )
                else:
                    attn_output = cache.decode_full(layer_idx, query_states)
                attn_output = attn_output.transpose(1, 2).contiguous()
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            return self.o_proj(attn_output), None

        return patched_forward

    saved = _bind_instance_forwards(attn_layers, _make_fwd)
    try:
        yield
    finally:
        _restore_instance_forwards(saved)


@contextmanager
def patch_hf_continuous_batch(
    model: Any,
    bt_cache: PagedBlockTableQuantKVCache,
    req_ids: list,
    *,
    mode: str = "decode",
    use_quest: bool = False,
    budget_tokens: int = 2048,
    pin_sink: int = 1,
    pin_win: int = 1,
) -> Iterator[None]:
    """Instance-level patch for single-request `prefill`, `extend_prefill`, or ragged `decode`."""
    attn_layers = _resolve_model_attention_layers(model)
    if mode == "decode":
        bt_cache.prepare_decode_step(req_ids, use_quest=use_quest, budget_tokens=budget_tokens)

    def _make_fwd(default_idx: int):
        def patched_forward(
            self: Any,
            hidden_states: torch.Tensor,
            position_embeddings: Tuple[torch.Tensor, torch.Tensor],
            attention_mask: Optional[torch.Tensor] = None,
            cache: Optional[Any] = None,
            **kwargs: Any,
        ):
            layer_idx = int(getattr(self, "layer_idx", default_idx))
            input_shape, query_states, key_states, value_states, n_groups = _project_qkv_rope(
                self, hidden_states, position_embeddings
            )
            if mode == "prefill":
                assert len(req_ids) == 1
                bt_cache.prefill_request(req_ids[0], layer_idx, key_states, value_states)
                k_rep = _repeat_kv(key_states, n_groups)
                v_rep = _repeat_kv(value_states, n_groups)
                attn_output = F.scaled_dot_product_attention(
                    query_states, k_rep, v_rep, attn_mask=attention_mask, is_causal=(attention_mask is None)
                )
                attn_output = attn_output.transpose(1, 2).contiguous()
            elif mode == "extend_prefill":
                assert len(req_ids) == 1
                bt_cache.extend_request(req_ids[0], layer_idx, key_states, value_states)
                attn_output = bt_cache.attend_causal_chunk(req_ids[0], layer_idx, query_states)
                attn_output = attn_output.transpose(1, 2).contiguous()
            else:
                bt_cache.append_decode_batch(req_ids, layer_idx, key_states, value_states)
                attn_output = bt_cache.decode_batch(
                    req_ids,
                    layer_idx,
                    query_states,
                    use_quest=use_quest,
                    budget_tokens=budget_tokens,
                    pin_sink=pin_sink,
                    pin_win=pin_win,
                )
                attn_output = attn_output.transpose(1, 2).contiguous()
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            return self.o_proj(attn_output), None

        return patched_forward

    saved = _bind_instance_forwards(attn_layers, _make_fwd)
    try:
        yield
    finally:
        _restore_instance_forwards(saved)


class ContinuousBatchSession:
    """Persistent multi-architecture context manager supporting:
      - `prefill(req_id, input_ids, position_ids)`
      - `extend_prefill(req_id, suffix_ids, position_ids=None)` (causal attention directly over quantized BlockTable!)
      - `prefill_chunked(req_id, input_ids, chunk_size=2048)` (bounded activation VRAM for 32K+ prompts!)
      - `decode_step(req_ids, input_ids, position_ids)` (1 H2D copy + fused ragged Triton append & decode)
    """

    def __init__(
        self,
        model: Any,
        bt_cache: PagedBlockTableQuantKVCache,
        *,
        use_quest: bool = False,
        budget_tokens: int = 2048,
        pin_sink: int = 1,
        pin_win: int = 1,
    ):
        self.model = model
        self.bt_cache = bt_cache
        self.use_quest = bool(use_quest)
        self.budget_tokens = int(budget_tokens)
        self.pin_sink = int(pin_sink)
        self.pin_win = int(pin_win)
        self._saved: List[Tuple[Any, bool, Any]] = []
        self._mode: str = "decode"
        self._req_ids: list = []
        self._spec_ozaki_q: str = "auto"
        self._pending_spec_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    def __enter__(self) -> "ContinuousBatchSession":
        sess = self
        attn_layers = _resolve_model_attention_layers(self.model)

        def _make_fwd(default_idx: int):
            def patched_forward(
                attn_self: Any,
                hidden_states: torch.Tensor,
                position_embeddings: Tuple[torch.Tensor, torch.Tensor],
                attention_mask: Optional[torch.Tensor] = None,
                cache: Optional[Any] = None,
                **kwargs: Any,
            ):
                layer_idx = int(getattr(attn_self, "layer_idx", default_idx))
                input_shape, query_states, key_states, value_states, n_groups = _project_qkv_rope(
                    attn_self, hidden_states, position_embeddings
                )
                if sess._mode == "prefill":
                    sess.bt_cache.prefill_request(sess._req_ids[0], layer_idx, key_states, value_states)
                    k_rep = _repeat_kv(key_states, n_groups)
                    v_rep = _repeat_kv(value_states, n_groups)
                    attn_output = F.scaled_dot_product_attention(
                        query_states, k_rep, v_rep, attn_mask=attention_mask, is_causal=(attention_mask is None)
                    )
                    attn_output = attn_output.transpose(1, 2).contiguous()
                elif sess._mode == "extend_prefill":
                    rid = sess._req_ids[0]
                    sess.bt_cache.extend_request(rid, layer_idx, key_states, value_states)
                    attn_output = sess.bt_cache.attend_causal_chunk(rid, layer_idx, query_states)
                    attn_output = attn_output.transpose(1, 2).contiguous()
                elif sess._mode == "spec_verify":
                    q_spec = query_states.transpose(1, 2).contiguous()
                    k_spec = key_states.transpose(1, 2).contiguous()
                    v_spec = value_states.transpose(1, 2).contiguous()
                    sess._pending_spec_kv[layer_idx] = (k_spec, v_spec)
                    attn_output = dualuse_spec_verify_forward(
                        sess.bt_cache,
                        sess._req_ids,
                        layer_idx,
                        q_spec,
                        k_spec,
                        v_spec,
                        ozaki_q=sess._spec_ozaki_q,
                    )
                else:
                    sess.bt_cache.append_decode_batch(sess._req_ids, layer_idx, key_states, value_states)
                    attn_output = sess.bt_cache.decode_batch(
                        sess._req_ids,
                        layer_idx,
                        query_states,
                        use_quest=sess.use_quest,
                        budget_tokens=sess.budget_tokens,
                        pin_sink=sess.pin_sink,
                        pin_win=sess.pin_win,
                    )
                    attn_output = attn_output.transpose(1, 2).contiguous()
                attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                return attn_self.o_proj(attn_output), None

            return patched_forward

        self._saved = _bind_instance_forwards(attn_layers, _make_fwd)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._saved:
            _restore_instance_forwards(self._saved)
            self._saved = []

    def prefill(self, req_id: str, input_ids: torch.Tensor, position_ids: torch.Tensor, **kwargs: Any) -> Any:
        self._mode = "prefill"
        self._req_ids = [req_id]
        return self.model(input_ids=input_ids, position_ids=position_ids, use_cache=False, **kwargs)

    def extend_prefill(
        self,
        req_id: str,
        suffix_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Any:
        """Append & run causal attention for a multi-token suffix directly over quantized BlockTable prefix."""
        pos0 = self.bt_cache.seq_len(req_id, 0)
        m = int(suffix_ids.shape[1])
        if position_ids is None:
            position_ids = torch.arange(pos0, pos0 + m, device=suffix_ids.device, dtype=torch.long).unsqueeze(0)
        self._mode = "extend_prefill"
        self._req_ids = [req_id]
        return self.model(input_ids=suffix_ids, position_ids=position_ids, use_cache=False, **kwargs)

    def prefill_chunked(
        self,
        req_id: str,
        input_ids: torch.Tensor,
        *,
        chunk_size: int = 2048,
        **kwargs: Any,
    ) -> Any:
        """Prefill long prompt in bounded-memory chunks (`chunk_0` dense, remaining chunks via `extend_prefill`)."""
        total = int(input_ids.shape[1])
        cs = max(1, int(chunk_size))
        c0 = min(total, cs)
        pos0 = torch.arange(0, c0, device=input_ids.device, dtype=torch.long).unsqueeze(0)
        out = self.prefill(req_id, input_ids[:, :c0], pos0, **kwargs)
        for off in range(c0, total, cs):
            end = min(total, off + cs)
            pos_i = torch.arange(off, end, device=input_ids.device, dtype=torch.long).unsqueeze(0)
            out = self.extend_prefill(req_id, input_ids[:, off:end], pos_i, **kwargs)
        return out

    def decode_step(self, req_ids: list, input_ids: torch.Tensor, position_ids: torch.Tensor, **kwargs: Any) -> Any:
        self._mode = "decode"
        self._req_ids = req_ids
        self.bt_cache.prepare_decode_step(req_ids, use_quest=self.use_quest, budget_tokens=self.budget_tokens)
        return self.model(input_ids=input_ids, position_ids=position_ids, use_cache=False, **kwargs)

    def spec_verify_step(
        self,
        req_ids: list,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        ozaki_q: str = "auto",
        **kwargs: Any,
    ) -> Any:
        """Run fused multi-draft speculative verification WITHOUT mutating sealed pages."""
        self._mode = "spec_verify"
        self._req_ids = list(req_ids)
        self._spec_ozaki_q = ozaki_q
        self._pending_spec_kv.clear()
        return self.model(input_ids=input_ids, position_ids=position_ids, use_cache=False, **kwargs)

    def commit_spec_accepted(self, req_ids: list, accepted_lens: Sequence[int]) -> None:
        """Commit only accepted prefix [0..accepted_len) per request using stashed K/V."""
        for layer_idx, (k_spec, v_spec) in self._pending_spec_kv.items():
            _commit_spec_accepted(self.bt_cache, req_ids, layer_idx, k_spec, v_spec, accepted_lens)
        self._pending_spec_kv.clear()

    @torch.inference_mode()
    def generate_ngram_spec(
        self,
        req_id: str,
        prompt_ids: torch.Tensor,
        *,
        max_new_tokens: int = 128,
        n_gram: int = 4,
        max_draft_tokens: int = 16,
        eos_token_id: Optional[int] = None,
        chunk_size: int = 2048,
        ozaki_q: str = "auto",
        free_on_exit: bool = True,
    ) -> Dict[str, Any]:
        """Greedy generation via zero-draft adaptive N-gram speculative verification."""
        if prompt_ids.ndim != 2 or int(prompt_ids.shape[0]) != 1:
            raise ValueError(f"Expected prompt_ids shape [1, L], got {tuple(prompt_ids.shape)}")
        if max_new_tokens <= 0:
            if free_on_exit:
                self.bt_cache.free_request(req_id)
            return {
                "tokens": [],
                "steps": 0,
                "accepted_tokens": 0,
                "alpha": 0.0,
                "elapsed_s": 0.0,
                "tok_per_s": 0.0,
            }

        device = prompt_ids.device
        is_cuda = device.type == "cuda"
        drafter = AdaptiveNgramDrafter(n_gram=n_gram, max_draft_tokens=max_draft_tokens)
        steps = 0
        accepted_total = 0
        gen: List[int] = []
        elapsed_s = 0.0

        try:
            drafter.reset(prompt_ids[0].tolist())
            cur_len = int(prompt_ids.shape[1])
            out = self.prefill_chunked(req_id, prompt_ids, chunk_size=chunk_size)
            next_tok = int(out.logits[0, -1].argmax().item())
            gen.append(next_tok)
            drafter.append([next_tok])

            if eos_token_id is not None and next_tok == int(eos_token_id):
                return {
                    "tokens": gen,
                    "steps": 0,
                    "accepted_tokens": 0,
                    "alpha": 0.0,
                    "elapsed_s": 0.0,
                    "tok_per_s": 0.0,
                }

            if is_cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            while len(gen) < max_new_tokens:
                draft = drafter.propose()
                verify_seq = [gen[-1]] + draft
                q_len = len(verify_seq)
                inp = torch.tensor([verify_seq], dtype=torch.long, device=device)
                pos = torch.arange(cur_len, cur_len + q_len, dtype=torch.long, device=device).unsqueeze(0)
                out = self.spec_verify_step([req_id], inp, pos, ozaki_q=ozaki_q)
                preds = out.logits[0].argmax(dim=-1).tolist()

                n_acc = 0
                while n_acc < len(draft) and preds[n_acc] == draft[n_acc]:
                    n_acc += 1
                bonus = int(preds[n_acc])
                commit_n = 1 + n_acc
                self.commit_spec_accepted([req_id], [commit_n])
                cur_len += commit_n
                steps += 1
                accepted_total += commit_n

                emitted = draft[:n_acc] + [bonus]
                stopped = False
                if eos_token_id is not None:
                    eos_id = int(eos_token_id)
                    if eos_id in emitted:
                        emitted = emitted[: emitted.index(eos_id) + 1]
                        stopped = True

                remaining = max_new_tokens - len(gen)
                if len(emitted) > remaining:
                    emitted = emitted[:remaining]
                gen.extend(emitted)
                drafter.append(emitted)
                if stopped:
                    break

            if is_cuda:
                torch.cuda.synchronize(device)
            elapsed_s = time.perf_counter() - t0
        finally:
            if free_on_exit:
                self.bt_cache.free_request(req_id)

        n_decode = max(0, len(gen) - 1)
        return {
            "tokens": gen,
            "steps": steps,
            "accepted_tokens": accepted_total,
            "alpha": round(accepted_total / steps, 3) if steps > 0 else 0.0,
            "elapsed_s": round(elapsed_s, 4),
            "tok_per_s": round(n_decode / max(elapsed_s, 1e-6), 2) if n_decode > 0 else 0.0,
        }
