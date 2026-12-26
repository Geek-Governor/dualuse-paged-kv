"""Backwards-compatible D=256, G=6 wrapper delegating to `cuda_wpg_backend.py` (v0.6.0)."""
from __future__ import annotations

import ctypes
from typing import Optional

import torch

from .cuda_wpg_backend import (
    launch_wpg_cg_step,
    launch_wpg_decode,
    launch_wpg_dequant_prefix,
    launch_wpg_quant_pack_extend,
    load_wpg_lib,
    recommended_wpg_num_splits,
    wpg_is_available,
)


def load_d256_wpg_lib(*, force_rebuild: bool = False) -> Optional[ctypes.CDLL]:
    return load_wpg_lib(force_rebuild=force_rebuild)


def recommended_d256_num_splits(bsz: int, *, use_topk: bool, k_pages: int = 0) -> int:
    return recommended_wpg_num_splits(bsz, use_topk=use_topk, k_pages=k_pages)


def d256_wpg_is_available() -> bool:
    return wpg_is_available()


def launch_d256_wpg_decode(*, ozaki_flag_gpu: Optional[torch.Tensor] = None, **kwargs) -> bool:
    kwargs.setdefault("groups", 6)
    kwargs.setdefault("head_dim", 256)
    return launch_wpg_decode(ozaki_flag_gpu=ozaki_flag_gpu, **kwargs)


def launch_d256_wpg_cg_step(
    *,
    ozaki_flag_gpu: Optional[torch.Tensor] = None,
    ozaki_thresh: float = 32.0,
    **kwargs,
) -> bool:
    kwargs.setdefault("groups", 6)
    kwargs.setdefault("head_dim", 256)
    return launch_wpg_cg_step(
        ozaki_flag_gpu=ozaki_flag_gpu, ozaki_thresh=ozaki_thresh, **kwargs
    )


def launch_d256_quant_pack_extend(**kwargs) -> bool:
    kwargs.setdefault("head_dim", 256)
    return launch_wpg_quant_pack_extend(**kwargs)


def launch_d256_dequant_prefix(**kwargs) -> bool:
    kwargs.setdefault("head_dim", 256)
    return launch_wpg_dequant_prefix(**kwargs)
