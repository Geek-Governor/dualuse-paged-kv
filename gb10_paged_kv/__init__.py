"""gb10_paged_kv: Zero-Copy Paged KV-Cache, Generalized D128/D256 CUDA warp-per-g Kernels & CoW Continuous Batching for NVIDIA GB10."""

__version__ = "0.6.0"

from .block_table_cache import PagedBlockTableQuantKVCache
from .cache import DualUseQuantPagedKVCache, StaticPagedKVCache
from .cuda_wpg_backend import (
    launch_wpg_cg_step,
    launch_wpg_decode,
    launch_wpg_dequant_prefix,
    launch_wpg_quant_pack_extend,
    load_wpg_lib,
    recommended_wpg_num_splits,
    wpg_is_available,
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
    "analyze_cubin_sass",
    "extract_triton_kernel_stats",
    "probe_ncu_status",
    "profile_block_table_roofline",
    "profile_kernel_roofline",
    "profile_ncu_command",
]
