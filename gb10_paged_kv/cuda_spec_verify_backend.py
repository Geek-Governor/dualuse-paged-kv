"""Zero-dependency `nvcc -shared` + `ctypes` backend for `DualUse-BBox` Multi-Draft Speculative Verification."""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
from typing import Dict, Optional, Sequence, Tuple

import torch

_CSRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc")
_SRC_PATH = os.path.join(_CSRC_DIR, "dualuse_spec_verify.cu")
_BUILD_DIR = os.path.join(_CSRC_DIR, "_build")

_LIB_CACHE: Optional[ctypes.CDLL] = None
_LIB_ARCH: Optional[str] = None
_SM_COUNT_CACHE: Dict[int, int] = {}
_WORK_CACHE: Dict[Tuple[str, int, int, int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def recommended_spec_num_splits(
    bsz: int,
    h_kv: int,
    gq: int,
    n_sealed: int,
    device: Optional[torch.device] = None,
) -> int:
    """SM-wave-aligned Split-K split count for `dualuse_spec_verify` (avoids partial waves & excess Mid_o)."""
    if n_sealed <= 1:
        return 1
    if device is None:
        dev_idx = 0
    else:
        dev_idx = device.index if device.index is not None else (torch.cuda.current_device() if torch.cuda.is_available() else 0)
    num_sms = _SM_COUNT_CACHE.get(dev_idx)
    if num_sms is None:
        num_sms = torch.cuda.get_device_properties(dev_idx).multi_processor_count if torch.cuda.is_available() else 48
        _SM_COUNT_CACHE[dev_idx] = int(num_sms)

    ctas_per_sm = 2 if gq <= 128 else 1
    gq_chunks = (gq + 127) // 128 if gq <= 128 else (gq + 255) // 256
    base_ctas = max(1, int(bsz) * int(h_kv) * int(gq_chunks))
    wave = int(num_sms) * ctas_per_sm

    if gq > 128:
        if base_ctas <= wave and wave % base_ctas == 0:
            ns = max(1, wave // base_ctas)
        else:
            best_ns = 1
            best_eff = -1.0
            for cand in (1, 2, 3, 4, 6):
                total_ctas = base_ctas * cand
                waves = (total_ctas + wave - 1) // wave
                eff = total_ctas / float(waves * wave)
                if eff > best_eff + 1e-6:
                    best_eff = eff
                    best_ns = cand
            ns = best_ns
    else:
        target_ctas = wave * 2 if n_sealed >= 64 else wave
        if base_ctas <= target_ctas and target_ctas % base_ctas == 0:
            ns = min(24, max(1, target_ctas // base_ctas))
        else:
            best_ns = 1
            best_eff = -1.0
            for cand in (1, 2, 3, 4, 6, 8, 12):
                total_ctas = base_ctas * cand
                waves = (total_ctas + wave - 1) // wave
                eff = total_ctas / float(waves * wave)
                if eff > best_eff + 1e-6:
                    best_eff = eff
                    best_ns = cand
            ns = best_ns
    return max(1, min(int(ns), int(n_sealed)))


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


def load_spec_verify_lib(*, force_rebuild: bool = False) -> ctypes.CDLL:
    """Compile (if needed) and load `dualuse_spec_verify` CUDA shared library."""
    global _LIB_CACHE, _LIB_ARCH
    arch = _detect_sm_arch()
    if _LIB_CACHE is not None and _LIB_ARCH == arch and not force_rebuild:
        return _LIB_CACHE

    nvcc = _find_nvcc()
    if nvcc is None:
        raise RuntimeError("nvcc not found; cannot compile dualuse_spec_verify.cu")
    if not os.path.isfile(_SRC_PATH):
        raise FileNotFoundError(_SRC_PATH)

    with open(_SRC_PATH, "rb") as f:
        src_sha = hashlib.sha256(f.read()).hexdigest()[:12]
    os.makedirs(_BUILD_DIR, exist_ok=True)
    so_path = os.path.join(_BUILD_DIR, f"dualuse_spec_verify_{arch}_{src_sha}.so")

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
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"nvcc failed ({res.returncode}):\n{res.stderr}\n{res.stdout}")
            os.replace(tmp_so, so_path)
        finally:
            if os.path.exists(tmp_so):
                try:
                    os.remove(tmp_so)
                except OSError:
                    pass

    lib = ctypes.CDLL(so_path)
    fn = lib.launch_dualuse_spec_verify
    fn.argtypes = (
        [ctypes.c_void_p] * 24  # Q_spec..Out (incl. ozaki_flag + spec_ozaki_flag)
        + [ctypes.c_int] * 8    # B, H_kv, G, q_len, bt_stride_s, NS, ns_stride, ozaki_q
        + [ctypes.c_float, ctypes.c_size_t]  # sm_scale, stream_ptr
    )
    fn.restype = ctypes.c_int
    _LIB_CACHE = lib
    _LIB_ARCH = arch
    return lib


def _get_mid_buffers(
    device: torch.device,
    bh_total: int,
    ns_stride: int,
    gq: int,
    d: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (str(device), bh_total, ns_stride, gq, d)
    cached = _WORK_CACHE.get(key)
    if cached is not None:
        return cached
    mid_m = torch.empty((bh_total, ns_stride, gq), dtype=torch.float32, device=device)
    mid_l = torch.empty((bh_total, ns_stride, gq), dtype=torch.float32, device=device)
    mid_o = torch.empty((bh_total, ns_stride, gq, d), dtype=torch.float32, device=device)
    _WORK_CACHE[key] = (mid_m, mid_l, mid_o)
    return mid_m, mid_l, mid_o


def dualuse_spec_verify_forward(
    cache,
    req_ids: Sequence[str],
    layer_idx: int,
    q_spec: torch.Tensor,
    k_spec: torch.Tensor,
    v_spec: torch.Tensor,
    *,
    num_splits: Optional[int] = None,
    ozaki_q: str = "auto",
    out: Optional[torch.Tensor] = None,
    active_slots: Optional[torch.Tensor] = None,
    seq_lens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run fused `DualUse-BBox` multi-draft speculative verification WITHOUT mutating sealed pages.

    Shapes:
      q_spec: [B, q_len, H_q, D] BF16 (D=128)
      k_spec: [B, q_len, H_kv, D] BF16
      v_spec: [B, q_len, H_kv, D] BF16
    Returns:
      out:    [B, q_len, H_q, D] BF16
    """
    assert cache.head_dim == 128, f"dualuse_spec_verify supports D=128, got {cache.head_dim}"
    assert cache.page_size == 32, f"dualuse_spec_verify supports page_size=32, got {cache.page_size}"
    assert cache.k_bits == 4, f"dualuse_spec_verify supports k_bits=4, got {cache.k_bits}"

    bsz, q_len, h_q, d = q_spec.shape
    assert h_q == cache.h_q and d == cache.head_dim
    assert k_spec.shape == (bsz, q_len, cache.h_kv, d)
    assert v_spec.shape == (bsz, q_len, cache.h_kv, d)
    assert len(req_ids) == bsz

    q_c = q_spec.contiguous()
    k_c = k_spec.contiguous()
    v_c = v_spec.contiguous()
    if out is None:
        out = torch.empty((bsz, q_len, h_q, d), dtype=torch.bfloat16, device=q_c.device)

    if active_slots is None or seq_lens is None:
        slots_cpu = [cache.req_to_slot[rid] for rid in req_ids]
        slens_cpu = [cache._layer_seq_lens[layer_idx][rid] for rid in req_ids]
        active_slots = torch.tensor(slots_cpu, dtype=torch.int32, device=q_c.device)
        seq_lens = torch.tensor(slens_cpu, dtype=torch.int32, device=q_c.device)
        max_len = max(slens_cpu) if slens_cpu else 0
    else:
        max_len = cache.max_blocks_per_seq * cache.page_size

    n_sealed = max(0, (max_len // cache.page_size) - 1)
    if num_splits is None:
        num_splits = recommended_spec_num_splits(bsz, cache.h_kv, cache.groups * q_len, n_sealed, q_c.device)
    ns = int(num_splits)
    ns_stride = ns
    bh_total = bsz * cache.h_kv
    gq = cache.groups * q_len
    mid_m, mid_l, mid_o = _get_mid_buffers(q_c.device, bh_total, ns_stride, gq, d)

    ozaki_mode = {"fast": 0, False: 0, "exact": 1, True: 1, "auto": 2}.get(ozaki_q, 2)
    oz_ptr = cache.ozaki_flags_gpu[layer_idx:layer_idx + 1].data_ptr()
    spec_oz_t = getattr(cache, "spec_fp8_unsafe_flags_gpu", None)
    spec_oz_ptr = spec_oz_t[layer_idx:layer_idx + 1].data_ptr() if spec_oz_t is not None else 0
    stream_ptr = torch.cuda.current_stream(q_c.device).cuda_stream
    lib = load_spec_verify_lib()
    rc = lib.launch_dualuse_spec_verify(
        q_c.data_ptr(),
        k_c.data_ptr(),
        v_c.data_ptr(),
        cache.k_q[layer_idx].data_ptr(),
        cache.v_q[layer_idx].data_ptr(),
        cache.page_mid[layer_idx].data_ptr(),
        cache.page_half[layer_idx].data_ptr(),
        cache.v_min_lo[layer_idx].data_ptr(),
        cache.v_scale_lo[layer_idx].data_ptr(),
        cache.v_min_hi[layer_idx].data_ptr(),
        cache.v_scale_hi[layer_idx].data_ptr(),
        cache.sink_k[layer_idx].data_ptr(),
        cache.sink_v[layer_idx].data_ptr(),
        cache.tail_k[layer_idx].data_ptr(),
        cache.tail_v[layer_idx].data_ptr(),
        active_slots.data_ptr(),
        seq_lens.data_ptr(),
        cache.block_table.data_ptr(),
        oz_ptr,
        spec_oz_ptr,
        mid_m.data_ptr(),
        mid_l.data_ptr(),
        mid_o.data_ptr(),
        out.data_ptr(),
        bsz,
        cache.h_kv,
        cache.groups,
        q_len,
        cache.block_table.stride(0),
        ns,
        ns_stride,
        ozaki_mode,
        float(cache.sm_scale),
        int(stream_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"launch_dualuse_spec_verify failed with rc={rc}")
    return out


def commit_spec_accepted(
    cache,
    req_ids: Sequence[str],
    layer_idx: int,
    k_spec: torch.Tensor,
    v_spec: torch.Tensor,
    accepted_lens: Sequence[int],
) -> None:
    """Commit only the accepted prefix [0..accepted_len) per request; rejected tail is O(1) discarded."""
    bsz, q_len = k_spec.shape[0], k_spec.shape[1]
    assert len(req_ids) == bsz and len(accepted_lens) == bsz
    for bi, rid in enumerate(req_ids):
        a = int(accepted_lens[bi])
        if a < 0 or a > q_len:
            raise ValueError(f"accepted_len {a} out of [0, {q_len}] for req {rid}")
        if a == 0:
            continue
        k_acc = k_spec[bi:bi + 1, :a].transpose(1, 2).contiguous()  # [1, H_kv, a, D]
        v_acc = v_spec[bi:bi + 1, :a].transpose(1, 2).contiguous()
        cache.extend_request(rid, layer_idx, k_acc, v_acc)
