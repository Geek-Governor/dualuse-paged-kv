"""O(1)-memory Chunked FP8->BF16 Gather-Widen Paged Prefill for Blackwell (sm_121 / sm_120).

Provides:
  - `load_fp8_prefill_lib`: compiles/caches `csrc/fp8_chunked_prefill.cu` with `ptxas -v` spill check.
  - `gather_widen_fp8_to_bf16`: single-launch K+V vectorized indirect page gather + FP32 scale + BF16 store.
  - `merge_state_fp32_log2`: zero-shared-memory vectorized FP32 online log2-LSE attention merge kernel.
  - `O1ChunkedFP8PagedPrefill`: exact causal chunked FA2 paged prefill runner using ONE fixed O(1)
    reusable BF16 scratch buffer (`64 MiB` for `chunk_kv=16K, 4 KV, D=256`; `32 MiB` for `2 KV`).

`flashinfer` is imported lazily inside `O1ChunkedFP8PagedPrefill` so the core `gb10_paged_kv`
package and CUDA gather/merge kernels remain importable in environments without `flashinfer`.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

_DIR = Path(__file__).resolve().parent
_CSRC = _DIR / "csrc" / "fp8_chunked_prefill.cu"
_BUILD_DIR = _DIR / "csrc" / "_build"

_LIB_CACHE: Optional[ctypes.CDLL] = None
_LIB_ARCH: Optional[str] = None
_SPILL_INFO: Dict[str, int] = {"stores": -1, "loads": -1}


def _find_nvcc() -> str:
    for cand in ("/usr/local/cuda/bin/nvcc", shutil.which("nvcc")):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise RuntimeError("nvcc not found; cannot compile fp8_chunked_prefill.cu")


def _detect_sm_arch() -> str:
    major, minor = torch.cuda.get_device_capability(0)
    return f"sm_{major}{minor}"


def load_fp8_prefill_lib(*, force_rebuild: bool = False) -> Tuple[ctypes.CDLL, Dict[str, int]]:
    """Compile (if needed) with `--ptxas-options=-v`, record register spills, and load the `.so`."""
    global _LIB_CACHE, _LIB_ARCH, _SPILL_INFO
    arch = _detect_sm_arch()
    if _LIB_CACHE is not None and _LIB_ARCH == arch and not force_rebuild:
        return _LIB_CACHE, dict(_SPILL_INFO)

    nvcc = _find_nvcc()
    src_bytes = _CSRC.read_bytes()
    sha = hashlib.sha256(src_bytes).hexdigest()[:12]
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    so_path = _BUILD_DIR / f"fp8_chunked_prefill_{arch}_{sha}.so"
    ptx_path = _BUILD_DIR / f"fp8_chunked_prefill_{arch}_{sha}.ptxas.log"

    if force_rebuild or not so_path.is_file() or not ptx_path.is_file():
        tmp_so = so_path.with_suffix(f".tmp.{os.getpid()}.so")
        cmd = [
            nvcc,
            "-O3",
            f"-arch={arch}",
            "--ptxas-options=-v",
            "-shared",
            "-Xcompiler",
            "-fPIC",
            str(_CSRC),
            "-o",
            str(tmp_so),
        ]
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            log_txt = (proc.stderr or "") + "\n" + (proc.stdout or "")
            if proc.returncode != 0:
                raise RuntimeError(f"nvcc failed ({proc.returncode}):\n{log_txt}")
            ptx_path.write_text(log_txt, encoding="utf-8")
            os.replace(tmp_so, so_path)
        finally:
            if tmp_so.exists():
                tmp_so.unlink(missing_ok=True)

    ptx_log = ptx_path.read_text(encoding="utf-8")
    stores = [int(m) for m in re.findall(r"(\d+)\s+bytes\s+spill\s+stores", ptx_log)]
    loads = [int(m) for m in re.findall(r"(\d+)\s+bytes\s+spill\s+loads", ptx_log)]
    _SPILL_INFO = {
        "stores": max(stores) if stores else 0,
        "loads": max(loads) if loads else 0,
    }

    lib = ctypes.CDLL(str(so_path))
    fn = lib.launch_gather_widen_fp8_to_bf16
    fn.argtypes = [
        ctypes.c_void_p,   # k_fp8
        ctypes.c_void_p,   # v_fp8
        ctypes.c_void_p,   # page_indices (int32*)
        ctypes.c_void_p,   # k_out (bf16*)
        ctypes.c_void_p,   # v_out (bf16*)
        ctypes.c_int,      # chunk_pages
        ctypes.c_int,      # page_elems
        ctypes.c_int64,    # k_page_stride
        ctypes.c_int64,    # v_page_stride
        ctypes.c_float,    # k_scale
        ctypes.c_float,    # v_scale
        ctypes.c_size_t,   # stream_ptr
    ]
    fn.restype = ctypes.c_int
    mfn = lib.launch_merge_state_fp32_log2
    mfn.argtypes = [
        ctypes.c_void_p,   # o_acc_f32
        ctypes.c_void_p,   # lse_acc_f32
        ctypes.c_void_p,   # o_new_bf16
        ctypes.c_void_p,   # lse_new_f32
        ctypes.c_int,      # num_rows
        ctypes.c_int,      # head_dim
        ctypes.c_size_t,   # stream_ptr
    ]
    mfn.restype = ctypes.c_int
    _LIB_CACHE = lib
    _LIB_ARCH = arch
    return lib, dict(_SPILL_INFO)


def gather_widen_fp8_to_bf16(
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    page_indices: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    k_scale: float,
    v_scale: float,
) -> None:
    """Gather `len(page_indices)` FP8 E4M3 pages into BF16 `(k_out, v_out)` in one launch.

    Supports both contiguous split caches `[P, H, N, D]` / `[P, N, H, D]` and interleaved
    views such as `k_fp8 = cache[:, 0], v_fp8 = cache[:, 1]` from `[P, 2, H, N, D]` by
    passing explicit physical page strides `stride(0)` (requires inner pages to be contiguous).
    """
    lib, _ = load_fp8_prefill_lib()
    chunk_pages = int(page_indices.numel())
    if chunk_pages == 0:
        return
    if k_fp8.ndim < 2 or v_fp8.shape != k_fp8.shape:
        raise ValueError(f"Expected matching >=2D K/V FP8 tensors, got {tuple(k_fp8.shape)} and {tuple(v_fp8.shape)}")
    if k_fp8.dtype != torch.float8_e4m3fn or v_fp8.dtype != torch.float8_e4m3fn:
        raise ValueError(f"Expected float8_e4m3fn K/V inputs, got {k_fp8.dtype} and {v_fp8.dtype}")
    if k_out.dtype != torch.bfloat16 or v_out.dtype != torch.bfloat16:
        raise ValueError(f"Expected bfloat16 K/V outputs, got {k_out.dtype} and {v_out.dtype}")
    if not k_out.is_contiguous() or not v_out.is_contiguous():
        raise ValueError("k_out and v_out must be contiguous")
    if k_out.shape[0] < chunk_pages or v_out.shape[0] < chunk_pages or k_out.shape[1:] != k_fp8.shape[1:] or v_out.shape[1:] != v_fp8.shape[1:]:
        raise ValueError(f"Output scratch shape mismatch: k_out={tuple(k_out.shape)}, v_out={tuple(v_out.shape)}, chunk_pages={chunk_pages}, page_shape={tuple(k_fp8.shape[1:])}")
    if not k_fp8[0].is_contiguous() or not v_fp8[0].is_contiguous():
        raise ValueError("Inner pages of k_fp8 and v_fp8 must be contiguous")
    page_elems = int(k_fp8[0].numel())
    k_page_stride = int(k_fp8.stride(0))
    v_page_stride = int(v_fp8.stride(0))
    if k_page_stride < page_elems or v_page_stride < page_elems:
        raise ValueError(f"Invalid physical page strides: k_stride={k_page_stride}, v_stride={v_page_stride}, page_elems={page_elems}")
    if page_indices.dtype != torch.int32 or not page_indices.is_contiguous():
        page_indices = page_indices.to(torch.int32).contiguous()
    stream_ptr = int(torch.cuda.current_stream(k_fp8.device).cuda_stream)
    rc = lib.launch_gather_widen_fp8_to_bf16(
        k_fp8.data_ptr(),
        v_fp8.data_ptr(),
        page_indices.data_ptr(),
        k_out.data_ptr(),
        v_out.data_ptr(),
        chunk_pages,
        page_elems,
        k_page_stride,
        v_page_stride,
        float(k_scale),
        float(v_scale),
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(f"launch_gather_widen_fp8_to_bf16 CUDA error: {rc}")


def merge_state_fp32_log2(
    o_acc_f32: torch.Tensor,
    lse_acc_f32: torch.Tensor,
    o_new_bf16: torch.Tensor,
    lse_new_f32: torch.Tensor,
) -> None:
    """Fused CUDA in-place online log2-LSE merge in FP32 (`[Q, H, D]`, `[Q, H]`)."""
    if o_acc_f32.dtype != torch.float32 or lse_acc_f32.dtype != torch.float32 or lse_new_f32.dtype != torch.float32:
        raise ValueError(
            f"Expected float32 accumulators/LSE, got o_acc={o_acc_f32.dtype}, lse_acc={lse_acc_f32.dtype}, lse_new={lse_new_f32.dtype}"
        )
    if o_new_bf16.dtype != torch.bfloat16:
        raise ValueError(f"Expected bfloat16 o_new_bf16, got {o_new_bf16.dtype}")
    if o_acc_f32.shape != o_new_bf16.shape or lse_acc_f32.shape != lse_new_f32.shape:
        raise ValueError(
            f"Shape mismatch: o_acc={tuple(o_acc_f32.shape)} vs o_new={tuple(o_new_bf16.shape)}, "
            f"lse_acc={tuple(lse_acc_f32.shape)} vs lse_new={tuple(lse_new_f32.shape)}"
        )
    if (
        not o_acc_f32.is_contiguous()
        or not lse_acc_f32.is_contiguous()
        or not o_new_bf16.is_contiguous()
        or not lse_new_f32.is_contiguous()
    ):
        raise ValueError("All four merge_state_fp32_log2 buffers must be contiguous")
    lib, _ = load_fp8_prefill_lib()
    num_rows = int(lse_acc_f32.numel())
    head_dim = int(o_acc_f32.shape[-1])
    stream_ptr = int(torch.cuda.current_stream(o_acc_f32.device).cuda_stream)
    rc = lib.launch_merge_state_fp32_log2(
        o_acc_f32.data_ptr(),
        lse_acc_f32.data_ptr(),
        o_new_bf16.data_ptr(),
        lse_new_f32.data_ptr(),
        num_rows,
        head_dim,
        stream_ptr,
    )
    if rc != 0:
        raise RuntimeError(f"launch_merge_state_fp32_log2 CUDA error: {rc}")


class O1ChunkedFP8PagedPrefill:
    """O(1) fixed-scratch chunked FP8->BF16 gather-widen FA2 paged prefill runner.

    Requires `flashinfer>=0.7.2` (imported lazily on instantiation).
    """

    def __init__(
        self,
        *,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        chunk_kv: int = 16384,
        workspace_bytes: int = 64 * 1024 * 1024,
        kv_layout: str = "HND",
        device: str = "cuda",
        fp32_accum: bool = False,
    ) -> None:
        try:
            import flashinfer
        except ImportError as exc:
            raise ImportError(
                "O1ChunkedFP8PagedPrefill requires flashinfer>=0.7.2"
            ) from exc

        if chunk_kv <= 0 or (chunk_kv % page_size) != 0:
            raise ValueError(f"chunk_kv={chunk_kv} must be a positive multiple of page_size={page_size}")
        self._fi = flashinfer
        self.num_qo_heads = int(num_qo_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.page_size = int(page_size)
        self.chunk_kv = int(chunk_kv)
        self.chunk_pages = self.chunk_kv // self.page_size
        self.kv_layout = kv_layout
        self.device = torch.device(device)
        self.fp32_accum = bool(fp32_accum)

        load_fp8_prefill_lib()
        self.workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device=self.device)
        if kv_layout == "HND":
            scratch_shape = (self.chunk_pages, self.num_kv_heads, self.page_size, self.head_dim)
        elif kv_layout == "NHD":
            scratch_shape = (self.chunk_pages, self.page_size, self.num_kv_heads, self.head_dim)
        else:
            raise ValueError(f"Unsupported kv_layout: {kv_layout}")

        self.k_scratch = torch.empty(scratch_shape, dtype=torch.bfloat16, device=self.device)
        self.v_scratch = torch.empty(scratch_shape, dtype=torch.bfloat16, device=self.device)
        self._id_indices = torch.arange(0, self.chunk_pages, dtype=torch.int32, device=self.device)
        self._full_kv_indptr = torch.tensor([0, self.chunk_pages], dtype=torch.int32, device=self.device)
        self._full_kv_last = torch.tensor([self.page_size], dtype=torch.int32, device=self.device)

        self._w_pre = flashinfer.BatchPrefillWithPagedKVCacheWrapper(self.workspace, kv_layout, backend="fa2")
        self._w_tail = flashinfer.BatchPrefillWithPagedKVCacheWrapper(self.workspace, kv_layout, backend="fa2")
        self._w_dyn = flashinfer.BatchPrefillWithPagedKVCacheWrapper(self.workspace, kv_layout, backend="fa2")
        self._cached_plan_key: Optional[Tuple[int, float]] = None

    @property
    def shadow_bytes(self) -> int:
        return int((self.k_scratch.numel() + self.v_scratch.numel()) * self.k_scratch.element_size())

    def _ensure_static_plans(self, q_len: int, sm_scale: float) -> None:
        key = (int(q_len), float(sm_scale))
        if self._cached_plan_key == key:
            return
        qo_indptr = torch.tensor([0, q_len], dtype=torch.int32, device=self.device)
        self._w_pre.plan(
            qo_indptr, self._full_kv_indptr, self._id_indices, self._full_kv_last,
            self.num_qo_heads, self.num_kv_heads, self.head_dim, self.page_size,
            causal=False, sm_scale=sm_scale,
            q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16, o_data_type=torch.bfloat16,
            fixed_split_size=-1, disable_split_kv=False,
        )
        self._w_tail.plan(
            qo_indptr, self._full_kv_indptr, self._id_indices, self._full_kv_last,
            self.num_qo_heads, self.num_kv_heads, self.head_dim, self.page_size,
            causal=True, sm_scale=sm_scale,
            q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16, o_data_type=torch.bfloat16,
            fixed_split_size=-1, disable_split_kv=False,
        )
        self._cached_plan_key = key

    def _run_single_q_subchunk(
        self,
        q_sub: torch.Tensor,
        q_abs_start: int,
        k_fp8: torch.Tensor,
        v_fp8: torch.Tensor,
        req_indices: torch.Tensor,
        last_page_len: int,
        *,
        k_scale: float,
        v_scale: float,
        sm_scale: float,
        out_sub: torch.Tensor,
        force_replan: bool = False,
    ) -> None:
        q_len = int(q_sub.shape[0])
        q_abs_end = q_abs_start + q_len
        n_pages = int(req_indices.numel())
        if n_pages == 0:
            out_sub.zero_()
            return
        total_kv = (n_pages - 1) * self.page_size + int(last_page_len)
        if q_abs_end > total_kv:
            raise ValueError(f"q_abs_end={q_abs_end} exceeds total_kv={total_kv}")

        needed_pages = (q_abs_end + self.page_size - 1) // self.page_size
        needed_last_len = q_abs_end - (needed_pages - 1) * self.page_size
        if needed_pages == n_pages:
            needed_last_len = min(needed_last_len, int(last_page_len))

        if force_replan:
            self._cached_plan_key = None
        self._ensure_static_plans(q_len, sm_scale)

        chunks: List[Tuple[int, int]] = []
        p = 0
        while p < needed_pages:
            p_end = min(p + self.chunk_pages, needed_pages)
            chunks.append((p, p_end))
            p = p_end

        if len(chunks) == 1:
            p0, p1 = chunks[0]
            cp = p1 - p0
            gather_widen_fp8_to_bf16(
                k_fp8, v_fp8, req_indices[p0:p1],
                self.k_scratch[:cp], self.v_scratch[:cp],
                k_scale, v_scale,
            )
            if cp == self.chunk_pages and needed_last_len == self.page_size and q_abs_end == cp * self.page_size:
                self._w_tail.run(q_sub, (self.k_scratch, self.v_scratch), out=out_sub)
            else:
                qo_indptr = torch.tensor([0, q_len], dtype=torch.int32, device=self.device)
                kv_indptr = torch.tensor([0, cp], dtype=torch.int32, device=self.device)
                kv_last = torch.tensor([needed_last_len], dtype=torch.int32, device=self.device)
                self._w_dyn.plan(
                    qo_indptr, kv_indptr, self._id_indices[:cp], kv_last,
                    self.num_qo_heads, self.num_kv_heads, self.head_dim, self.page_size,
                    causal=True, sm_scale=sm_scale,
                    q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16, o_data_type=torch.bfloat16,
                    fixed_split_size=-1, disable_split_kv=False,
                )
                self._w_dyn.run(q_sub, (self.k_scratch[:cp], self.v_scratch[:cp]), out=out_sub)
            return

        o_acc_f32: Optional[torch.Tensor] = (
            torch.empty((q_len, self.num_qo_heads, self.head_dim), dtype=torch.float32, device=self.device)
            if self.fp32_accum else None
        )
        o_acc_bf16: Optional[torch.Tensor] = None if self.fp32_accum else out_sub
        lse_acc = torch.empty((q_len, self.num_qo_heads), dtype=torch.float32, device=self.device)
        o_tmp = torch.empty((q_len, self.num_qo_heads, self.head_dim), dtype=torch.bfloat16, device=self.device)
        lse_tmp = torch.empty((q_len, self.num_qo_heads), dtype=torch.float32, device=self.device)

        qo_indptr_dyn: Optional[torch.Tensor] = None
        for ci, (p0, p1) in enumerate(chunks):
            cp = p1 - p0
            is_last = (ci == len(chunks) - 1)
            chunk_kv_start = p0 * self.page_size
            chunk_kv_end = (p1 - 1) * self.page_size + (needed_last_len if is_last else self.page_size)
            if chunk_kv_end <= q_abs_start:
                is_causal = False
            elif chunk_kv_start <= q_abs_start and chunk_kv_end == q_abs_end:
                is_causal = True
            else:
                raise RuntimeError(
                    f"Misaligned chunk [{chunk_kv_start},{chunk_kv_end}) vs query [{q_abs_start},{q_abs_end})"
                )

            gather_widen_fp8_to_bf16(
                k_fp8, v_fp8, req_indices[p0:p1],
                self.k_scratch[:cp], self.v_scratch[:cp],
                k_scale, v_scale,
            )

            is_full_shape = (cp == self.chunk_pages and (not is_last or needed_last_len == self.page_size))
            if is_full_shape:
                wrapper = self._w_tail if is_causal else self._w_pre
            else:
                if qo_indptr_dyn is None:
                    qo_indptr_dyn = torch.tensor([0, q_len], dtype=torch.int32, device=self.device)
                kv_indptr = torch.tensor([0, cp], dtype=torch.int32, device=self.device)
                kv_last = torch.tensor([needed_last_len if is_last else self.page_size], dtype=torch.int32, device=self.device)
                self._w_dyn.plan(
                    qo_indptr_dyn, kv_indptr, self._id_indices[:cp], kv_last,
                    self.num_qo_heads, self.num_kv_heads, self.head_dim, self.page_size,
                    causal=is_causal, sm_scale=sm_scale,
                    q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16, o_data_type=torch.bfloat16,
                    fixed_split_size=-1, disable_split_kv=False,
                )
                wrapper = self._w_dyn

            if self.fp32_accum:
                wrapper.run(
                    q_sub, (self.k_scratch[:cp], self.v_scratch[:cp]),
                    out=o_tmp, lse=lse_tmp, return_lse=True, lse_base="log2",
                )
                if ci == 0:
                    o_acc_f32.copy_(o_tmp)
                    lse_acc.copy_(lse_tmp)
                else:
                    merge_state_fp32_log2(o_acc_f32, lse_acc, o_tmp, lse_tmp)
            else:
                if ci == 0:
                    wrapper.run(
                        q_sub, (self.k_scratch[:cp], self.v_scratch[:cp]),
                        out=o_acc_bf16, lse=lse_acc, return_lse=True, lse_base="log2",
                    )
                else:
                    wrapper.run(
                        q_sub, (self.k_scratch[:cp], self.v_scratch[:cp]),
                        out=o_tmp, lse=lse_tmp, return_lse=True, lse_base="log2",
                    )
                    self._fi.merge_state_in_place(o_acc_bf16, lse_acc, o_tmp, lse_tmp)

        if self.fp32_accum:
            out_sub.copy_(o_acc_f32)

    def run_batch(
        self,
        q: torch.Tensor,
        k_fp8: torch.Tensor,
        v_fp8: torch.Tensor,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        kv_last_page_len: torch.Tensor,
        *,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
        sm_scale: Optional[float] = None,
        out: Optional[torch.Tensor] = None,
        force_replan: bool = False,
    ) -> torch.Tensor:
        """Run exact causal FP8 paged prefill with O(1) BF16 scratch for arbitrary batch >= 1."""
        if sm_scale is None:
            sm_scale = 1.0 / math.sqrt(self.head_dim)
        if out is None:
            out = torch.empty_like(q)

        qo_h = qo_indptr.cpu().tolist()
        kv_h = kv_indptr.cpu().tolist()
        last_h = kv_last_page_len.cpu().tolist()
        batch_size = len(qo_h) - 1

        for b in range(batch_size):
            qs, qe = int(qo_h[b]), int(qo_h[b + 1])
            q_len = qe - qs
            if q_len <= 0:
                continue
            ps, pe = int(kv_h[b]), int(kv_h[b + 1])
            n_pages = pe - ps
            last_len = int(last_h[b])
            total_kv = (n_pages - 1) * self.page_size + last_len
            req_idx = kv_indices[ps:pe]

            q_base_abs = total_kv - q_len
            q_end_abs = total_kv
            off = 0
            while off < q_len:
                cur_abs = q_base_abs + off
                next_boundary = ((cur_abs // self.chunk_kv) + 1) * self.chunk_kv
                sub_len = min(q_end_abs, next_boundary) - cur_abs
                self._run_single_q_subchunk(
                    q[qs + off : qs + off + sub_len],
                    cur_abs,
                    k_fp8,
                    v_fp8,
                    req_idx,
                    last_len,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    sm_scale=sm_scale,
                    out_sub=out[qs + off : qs + off + sub_len],
                    force_replan=(force_replan and b == 0 and off == 0),
                )
                off += sub_len
        return out
