"""Zero-dependency `nvcc -shared` + `ctypes` loader for generalized `D in {128, 256}` warp-per-g CUDA kernels.

Supports arbitrary GQA group sizes `G in [1..16]`, `page_size in {16, 32}`, `k_bits in {4, 8}`,
CUDA-Graph capture-safe append + conditional quant seal + decode + reduce, fused zero-sync
extend quant-pack, prefix BF16 workspace dequant, and zero-sync atomic `OZAKI_Q` auto-switching.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
from typing import Optional

import torch

_CSRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc")
_SRC_PATH = os.path.join(_CSRC_DIR, "dualuse_wpg.cu")
_BUILD_DIR = os.path.join(_CSRC_DIR, "_build")

_LIB_CACHE: Optional[ctypes.CDLL] = None
_LIB_ARCH: Optional[str] = None
_LOAD_FAILED = False


def _find_nvcc() -> Optional[str]:
    for cand in ("/usr/local/cuda/bin/nvcc", shutil.which("nvcc")):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _detect_sm_arch() -> str:
    if not torch.cuda.is_available():
        return "sm_121"
    major, minor = torch.cuda.get_device_capability(0)
    return f"sm_{major}{minor}"


def load_wpg_lib(*, force_rebuild: bool = False) -> Optional[ctypes.CDLL]:
    """Compile (if needed) and load the generalized D128/D256 warp-per-g CUDA shared library."""
    global _LIB_CACHE, _LIB_ARCH, _LOAD_FAILED
    if _LOAD_FAILED and not force_rebuild:
        return None
    arch = _detect_sm_arch()
    if _LIB_CACHE is not None and _LIB_ARCH == arch and not force_rebuild:
        return _LIB_CACHE

    nvcc = _find_nvcc()
    if nvcc is None or not os.path.isfile(_SRC_PATH):
        _LOAD_FAILED = True
        return None

    with open(_SRC_PATH, "rb") as f:
        src_sha = hashlib.sha256(f.read()).hexdigest()[:12]
    os.makedirs(_BUILD_DIR, exist_ok=True)
    so_path = os.path.join(_BUILD_DIR, f"dualuse_wpg_{arch}_{src_sha}.so")

    if force_rebuild or not os.path.isfile(so_path):
        tmp_so = so_path + f".tmp.{os.getpid()}"
        cmd = [
            nvcc,
            "-O3",
            "--use_fast_math",
            f"-arch={arch}",
            "-shared",
            "-Xcompiler",
            "-fPIC",
            _SRC_PATH,
            "-o",
            tmp_so,
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            os.replace(tmp_so, so_path)
        except Exception:
            if os.path.exists(tmp_so):
                try:
                    os.remove(tmp_so)
                except OSError:
                    pass
            _LOAD_FAILED = True
            return None

    lib = ctypes.CDLL(so_path)
    fn = lib.launch_dualuse_wpg_decode
    fn.argtypes = (
        [ctypes.c_void_p] * 23  # Q..Out (includes ozaki_flag)
        + [ctypes.c_int] * 12   # bh..ozaki_q (includes G, head_dim)
        + [ctypes.c_float, ctypes.c_size_t]  # sm_scale, stream_ptr
    )
    fn.restype = ctypes.c_int

    fn_cg = lib.launch_dualuse_wpg_cg_step
    fn_cg.argtypes = (
        [ctypes.c_void_p] * 27  # Q..Out (includes ozaki_flag)
        + [ctypes.c_int] * 16   # k_stride_b..ozaki_q (includes G, head_dim)
        + [ctypes.c_float, ctypes.c_float, ctypes.c_size_t]  # ozaki_thresh, sm_scale, stream_ptr
    )
    fn_cg.restype = ctypes.c_int

    fn_qpe = lib.launch_dualuse_wpg_quant_pack_extend
    fn_qpe.argtypes = (
        [ctypes.c_void_p] * 16  # K_in..ozaki_flag
        + [ctypes.c_int64] * 4  # k_stride_t..v_stride_h
        + [ctypes.c_int] * 5    # num_items, H_kv, head_dim, page_size, k_bits
        + [ctypes.c_float, ctypes.c_size_t]  # ozaki_thresh, stream_ptr
    )
    fn_qpe.restype = ctypes.c_int

    fn_dqp = lib.launch_dualuse_wpg_dequant_prefix
    fn_dqp.argtypes = (
        [ctypes.c_void_p] * 15  # K_q..V_ws
        + [ctypes.c_int] * 5    # num_items, H_kv, head_dim, page_size, k_bits
        + [ctypes.c_size_t]     # stream_ptr
    )
    fn_dqp.restype = ctypes.c_int

    _LIB_CACHE = lib
    _LIB_ARCH = arch
    _LOAD_FAILED = False
    return lib


def recommended_wpg_num_splits(bsz: int, *, use_topk: bool, k_pages: int = 0) -> int:
    """SM-saturated split count for GB10 (48 SMs)."""
    if use_topk:
        return max(1, min(16, max(1, k_pages // 4)))
    if bsz <= 1:
        return 48
    if bsz <= 2:
        return 32
    return 32


def _encode_ozaki_mode(ozaki_q: int | bool | str) -> int:
    if ozaki_q == "auto" or ozaki_q == 2:
        return 2
    return 1 if bool(ozaki_q) else 0


def launch_wpg_decode(
    *,
    q2: torch.Tensor,
    kq: torch.Tensor,
    vq: torch.Tensor,
    pm: torch.Tensor,
    ph: torch.Tensor,
    vml: torch.Tensor,
    vsl: torch.Tensor,
    vmh: torch.Tensor,
    vsh: torch.Tensor,
    sk: torch.Tensor,
    sv: torch.Tensor,
    tk: torch.Tensor,
    tv: torch.Tensor,
    slots_t: torch.Tensor,
    slens_t: torch.Tensor,
    nitems_t: torch.Tensor,
    block_table: torch.Tensor,
    topk_idx: torch.Tensor,
    mid_m: torch.Tensor,
    mid_l: torch.Tensor,
    mid_o: torch.Tensor,
    out_b: torch.Tensor,
    bh: int,
    h_kv: int,
    groups: int,
    head_dim: int,
    num_splits: int,
    page_size: int,
    k_bits: int,
    use_topk: bool,
    ozaki_q: int | bool | str,
    sm_scale: float,
    ozaki_flag_gpu: Optional[torch.Tensor] = None,
    stream_ptr: Optional[int] = None,
) -> bool:
    lib = load_wpg_lib()
    if lib is None:
        return False
    if stream_ptr is None:
        stream_ptr = int(torch.cuda.current_stream(q2.device).cuda_stream)
    oz_code = _encode_ozaki_mode(ozaki_q)
    if oz_code == 2 and ozaki_flag_gpu is None:
        oz_code = 0
    rc = lib.launch_dualuse_wpg_decode(
        q2.data_ptr(), kq.data_ptr(), vq.data_ptr(),
        pm.data_ptr(), ph.data_ptr(),
        vml.data_ptr(), vsl.data_ptr(), vmh.data_ptr(), vsh.data_ptr(),
        sk.data_ptr(), sv.data_ptr(), tk.data_ptr(), tv.data_ptr(),
        slots_t.data_ptr(), slens_t.data_ptr(), nitems_t.data_ptr(),
        block_table.data_ptr(), topk_idx.data_ptr(),
        0 if ozaki_flag_gpu is None else ozaki_flag_gpu.data_ptr(),
        mid_m.data_ptr(), mid_l.data_ptr(), mid_o.data_ptr(), out_b.data_ptr(),
        int(bh), int(block_table.stride(0)), int(topk_idx.stride(0)),
        int(h_kv), int(groups), int(head_dim),
        int(num_splits), int(mid_m.shape[1]),
        int(page_size), int(k_bits),
        1 if use_topk else 0, oz_code,
        float(sm_scale), int(stream_ptr),
    )
    return rc == 0


def launch_wpg_cg_step(
    *,
    q2: torch.Tensor,
    k_step: torch.Tensor,
    v_step: torch.Tensor,
    kq: torch.Tensor,
    vq: torch.Tensor,
    pm: torch.Tensor,
    ph: torch.Tensor,
    vml: torch.Tensor,
    vsl: torch.Tensor,
    vmh: torch.Tensor,
    vsh: torch.Tensor,
    sk: torch.Tensor,
    sv: torch.Tensor,
    tk: torch.Tensor,
    tv: torch.Tensor,
    slots_t: torch.Tensor,
    slens_pre_t: torch.Tensor,
    slens_post_t: torch.Tensor,
    nitems_t: torch.Tensor,
    seal_phys_t: torch.Tensor,
    block_table: torch.Tensor,
    topk_idx: torch.Tensor,
    mid_m: torch.Tensor,
    mid_l: torch.Tensor,
    mid_o: torch.Tensor,
    out_b: torch.Tensor,
    bh: int,
    h_kv: int,
    groups: int,
    head_dim: int,
    num_splits: int,
    page_size: int,
    k_bits: int,
    use_topk: bool,
    ozaki_q: int | bool | str,
    sm_scale: float,
    ozaki_flag_gpu: Optional[torch.Tensor] = None,
    ozaki_thresh: float = 32.0,
    stream_ptr: Optional[int] = None,
) -> bool:
    lib = load_wpg_lib()
    if lib is None:
        return False
    if stream_ptr is None:
        stream_ptr = int(torch.cuda.current_stream(q2.device).cuda_stream)
    oz_code = _encode_ozaki_mode(ozaki_q)
    if oz_code == 2 and ozaki_flag_gpu is None:
        oz_code = 0
    rc = lib.launch_dualuse_wpg_cg_step(
        q2.data_ptr(), k_step.data_ptr(), v_step.data_ptr(),
        kq.data_ptr(), vq.data_ptr(),
        pm.data_ptr(), ph.data_ptr(),
        vml.data_ptr(), vsl.data_ptr(), vmh.data_ptr(), vsh.data_ptr(),
        sk.data_ptr(), sv.data_ptr(), tk.data_ptr(), tv.data_ptr(),
        slots_t.data_ptr(), slens_pre_t.data_ptr(), slens_post_t.data_ptr(),
        nitems_t.data_ptr(), seal_phys_t.data_ptr(),
        block_table.data_ptr(), topk_idx.data_ptr(),
        0 if ozaki_flag_gpu is None else ozaki_flag_gpu.data_ptr(),
        mid_m.data_ptr(), mid_l.data_ptr(), mid_o.data_ptr(), out_b.data_ptr(),
        int(k_step.stride(0)), int(k_step.stride(1)),
        int(v_step.stride(0)), int(v_step.stride(1)),
        int(bh), int(block_table.stride(0)), int(topk_idx.stride(0)),
        int(h_kv), int(groups), int(head_dim),
        int(num_splits), int(mid_m.shape[1]),
        int(page_size), int(k_bits),
        1 if use_topk else 0, oz_code,
        float(ozaki_thresh), float(sm_scale), int(stream_ptr),
    )
    return rc == 0


def launch_wpg_quant_pack_extend(
    *,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    kq: torch.Tensor,
    vq: torch.Tensor,
    pm: torch.Tensor,
    ph: torch.Tensor,
    vml: torch.Tensor,
    vsl: torch.Tensor,
    vmh: torch.Tensor,
    vsh: torch.Tensor,
    sk: torch.Tensor,
    sv: torch.Tensor,
    tk: torch.Tensor,
    tv: torch.Tensor,
    items_gpu: torch.Tensor,
    ozaki_flag_gpu: Optional[torch.Tensor],
    num_items: int,
    h_kv: int,
    head_dim: int,
    page_size: int,
    k_bits: int,
    ozaki_thresh: float = 32.0,
    stream_ptr: Optional[int] = None,
) -> bool:
    if num_items <= 0:
        return True
    lib = load_wpg_lib()
    if lib is None:
        return False
    if stream_ptr is None:
        stream_ptr = int(torch.cuda.current_stream(k_in.device).cuda_stream)
    rc = lib.launch_dualuse_wpg_quant_pack_extend(
        k_in.data_ptr(), v_in.data_ptr(),
        kq.data_ptr(), vq.data_ptr(),
        pm.data_ptr(), ph.data_ptr(),
        vml.data_ptr(), vsl.data_ptr(), vmh.data_ptr(), vsh.data_ptr(),
        sk.data_ptr(), sv.data_ptr(), tk.data_ptr(), tv.data_ptr(),
        items_gpu.data_ptr(),
        0 if ozaki_flag_gpu is None else ozaki_flag_gpu.data_ptr(),
        int(k_in.stride(0)), int(k_in.stride(1)),
        int(v_in.stride(0)), int(v_in.stride(1)),
        int(num_items), int(h_kv), int(head_dim), int(page_size), int(k_bits),
        float(ozaki_thresh), int(stream_ptr),
    )
    return rc == 0


def launch_wpg_dequant_prefix(
    *,
    kq: torch.Tensor,
    vq: torch.Tensor,
    pm: torch.Tensor,
    ph: torch.Tensor,
    vml: torch.Tensor,
    vsl: torch.Tensor,
    vmh: torch.Tensor,
    vsh: torch.Tensor,
    sk: torch.Tensor,
    sv: torch.Tensor,
    tk: torch.Tensor,
    tv: torch.Tensor,
    items_gpu: torch.Tensor,
    k_ws: torch.Tensor,
    v_ws: torch.Tensor,
    num_items: int,
    h_kv: int,
    head_dim: int,
    page_size: int,
    k_bits: int,
    stream_ptr: Optional[int] = None,
) -> bool:
    if num_items <= 0:
        return True
    lib = load_wpg_lib()
    if lib is None:
        return False
    if stream_ptr is None:
        stream_ptr = int(torch.cuda.current_stream(k_ws.device).cuda_stream)
    rc = lib.launch_dualuse_wpg_dequant_prefix(
        kq.data_ptr(), vq.data_ptr(),
        pm.data_ptr(), ph.data_ptr(),
        vml.data_ptr(), vsl.data_ptr(), vmh.data_ptr(), vsh.data_ptr(),
        sk.data_ptr(), sv.data_ptr(), tk.data_ptr(), tv.data_ptr(),
        items_gpu.data_ptr(), k_ws.data_ptr(), v_ws.data_ptr(),
        int(num_items), int(h_kv), int(head_dim), int(page_size), int(k_bits),
        int(stream_ptr),
    )
    return rc == 0


def wpg_is_available() -> bool:
    return load_wpg_lib() is not None
