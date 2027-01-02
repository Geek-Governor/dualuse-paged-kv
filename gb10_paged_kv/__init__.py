"""gb10_paged_kv: Zero-Copy Paged KV-Cache, Generalized D128/D256 CUDA warp-per-g & Multi-Draft Speculative Verification Kernels for NVIDIA GB10."""

__version__ = "0.9.0"

from .block_table_cache import PagedBlockTableQuantKVCache
from .cache import DualUseQuantPagedKVCache, StaticPagedKVCache
from .cuda_spec_verify_backend import (
    commit_spec_accepted,
    dualuse_spec_verify_forward,
    load_spec_verify_lib,
    recommended_spec_num_splits,
)
from .cuda_wpg_backend import (
    launch_wpg_cg_step,
    launch_wpg_decode,
    launch_wpg_dequant_prefix,
    launch_wpg_quant_pack_extend,
    load_wpg_lib,
    recommended_wpg_num_splits,
    wpg_is_available,
)
from .spec_drafters import (
    AdaptiveNgramDrafter,
    Q4ShortlistLMHead,
    load_q4_lm_head_lib,
    quantize_q4_g32,
)
from .fp8_prefill import (
    O1ChunkedFP8PagedPrefill,
    gather_widen_fp8_to_bf16,
    load_fp8_prefill_lib,
    merge_state_fp32_log2,
)
from .hf_patch import ContinuousBatchSession, patch_hf_attention, patch_hf_continuous_batch
from .profiler import (
    analyze_cubin_sass,
    extract_triton_kernel_stats,
    probe_ncu_status,
    profile_block_table_roofline,
    profile_kernel_roofline,
    profile_ncu_command,
)

__all__ = [
    "__version__",
    "StaticPagedKVCache",
    "DualUseQuantPagedKVCache",
    "PagedBlockTableQuantKVCache",
    "ContinuousBatchSession",
    "patch_hf_attention",
    "patch_hf_continuous_batch",
    "load_wpg_lib",
    "wpg_is_available",
    "recommended_wpg_num_splits",
    "launch_wpg_decode",
    "launch_wpg_cg_step",
    "launch_wpg_quant_pack_extend",
    "launch_wpg_dequant_prefix",
    "load_spec_verify_lib",
    "recommended_spec_num_splits",
    "dualuse_spec_verify_forward",
    "commit_spec_accepted",
    "AdaptiveNgramDrafter",
    "Q4ShortlistLMHead",
    "load_q4_lm_head_lib",
    "quantize_q4_g32",
    "load_fp8_prefill_lib",
    "gather_widen_fp8_to_bf16",
    "merge_state_fp32_log2",
    "O1ChunkedFP8PagedPrefill",
    "analyze_cubin_sass",
    "extract_triton_kernel_stats",
    "probe_ncu_status",
    "profile_block_table_roofline",
    "profile_kernel_roofline",
    "profile_ncu_command",
]
