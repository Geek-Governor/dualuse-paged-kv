"""Runtime hook (loaded in server + spawned scheduler subprocesses) for `gb10_paged_kv` v0.6.0.

Pinned to SGLang 0.5.19 (`sha256:4183465428fbda06090c0b50fc909a3b3ba24beed8365b366679722508e3981e`).
Activated ONLY when `GB10_SGLANG_ENABLED=1` is set in the environment:
  1) Replaces `ATTENTION_BACKENDS["flashinfer"]` -> `GB10DualUseAttnBackend`.
  2) When `GB10_SGLANG_ZERO_DUP_POOL=1` (default):
     - Overrides `DefaultPoolConfigurator._compute_cell_size` to report exact `gb10_paged_kv`
       bytes/token (for both `D=128` and `D=256`, any `G`).
     - Hooks `HybridLinearKVPool.__init__` (hybrid GDN/SSM models like `Qwen3.8-27B`) AND
       `KVCacheConfigurator._build_mha_kv_pool` (pure full-attention models like `Qwen2.5-7B`,
       `Llama-3-8B`, etc.) to allocate `GB10ZeroDupFullKVPool` with zero duplicate BF16/FP8 buffers.
"""
import os

if os.environ.get("GB10_SGLANG_ENABLED") == "1":
    def _install_gb10_hooks() -> None:
        from sglang.srt.layers.attention import attention_registry as ar

        orig_fi = ar.ATTENTION_BACKENDS.get("flashinfer")
        if orig_fi is not None and not getattr(orig_fi, "_gb10_patched", False):
            def _gb10_fi_factory(runner):
                from gb10_paged_kv.sglang_backend import GB10DualUseAttnBackend

                return GB10DualUseAttnBackend(runner, init_new_workspace=runner.init_new_workspace)

            _gb10_fi_factory._gb10_patched = True  # type: ignore[attr-defined]
            ar.ATTENTION_BACKENDS["flashinfer"] = _gb10_fi_factory

        zero_dup = os.environ.get("GB10_SGLANG_ZERO_DUP_POOL", "1") in ("1", "true", "True")
        if zero_dup:
            from sglang.srt.mem_cache import memory_pool as mp
            from sglang.srt.mem_cache import kv_cache_configurator as kcc
            from sglang.srt.model_executor import pool_configurator as pc
            from sglang.srt.distributed.parallel_state import get_parallel

            orig_init = mp.HybridLinearKVPool.__init__
            if not getattr(orig_init, "_gb10_patched", False):
                def _gb10_hybrid_init(self, *args, **kwargs):
                    from gb10_paged_kv.sglang_backend import GB10ZeroDupFullKVPool

                    kwargs["full_kv_pool_class"] = GB10ZeroDupFullKVPool
                    return orig_init(self, *args, **kwargs)

                _gb10_hybrid_init._gb10_patched = True  # type: ignore[attr-defined]
                mp.HybridLinearKVPool.__init__ = _gb10_hybrid_init

            orig_mha_build = kcc.KVCacheConfigurator._build_mha_kv_pool
            if not getattr(orig_mha_build, "_gb10_patched", False):
                def _gb10_build_mha_kv_pool(self, *, max_total_num_tokens: int, mha_pool_class: type, quant_method=None):
                    from gb10_paged_kv.sglang_backend import GB10ZeroDupFullKVPool

                    h_q = self.model_config.num_attention_heads // get_parallel().attn_tp_size

                    def _factory(*a, **kw):
                        kw["num_q_heads"] = h_q
                        return GB10ZeroDupFullKVPool(*a, **kw)

                    return orig_mha_build(
                        self,
                        max_total_num_tokens=max_total_num_tokens,
                        mha_pool_class=_factory,  # type: ignore[arg-type]
                        quant_method=quant_method,
                    )

                _gb10_build_mha_kv_pool._gb10_patched = True  # type: ignore[attr-defined]
                kcc.KVCacheConfigurator._build_mha_kv_pool = _gb10_build_mha_kv_pool

            orig_cell = pc.DefaultPoolConfigurator._compute_cell_size
            if not getattr(orig_cell, "_gb10_patched", False):
                def _gb10_cell_size(self, kvc, num_layers: int) -> int:
                    if not kvc.use_mla_backend and num_layers > 0:
                        from gb10_paged_kv.sglang_backend import gb10_bytes_per_token

                        h_kv = kvc.model_config.get_num_kv_heads(
                            get_parallel().attn_tp_size, get_parallel().attn_dcp_size
                        )
                        hd = int(kvc.model_config.head_dim)
                        ps = int(os.environ.get("GB10_SGLANG_PAGE_SIZE", "32"))
                        kb = int(os.environ.get("GB10_SGLANG_K_BITS", "4"))
                        # Report exact GB10 bytes/tok (+6% headroom for sink/tail/metadata rounding)
                        return int(gb10_bytes_per_token(num_layers, h_kv, hd, ps, kb) * 1.06)
                    return orig_cell(self, kvc, num_layers)

                _gb10_cell_size._gb10_patched = True  # type: ignore[attr-defined]
                pc.DefaultPoolConfigurator._compute_cell_size = _gb10_cell_size

    _install_gb10_hooks()
