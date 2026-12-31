"""Zero-draft adaptive N-gram proposer & Q4_G32 shortlist draft lm_head for NVIDIA GB10."""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

_CSRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc")
_SRC_PATH = os.path.join(_CSRC_DIR, "q4g32_lm_head.cu")
_BUILD_DIR = os.path.join(_CSRC_DIR, "_build")

_LIB_CACHE: Optional[ctypes.CDLL] = None
_LIB_ARCH: Optional[str] = None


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


def load_q4_lm_head_lib(*, force_rebuild: bool = False) -> ctypes.CDLL:
    """Compile (if needed) and load the `q4g32_lm_head` CUDA shared library."""
    global _LIB_CACHE, _LIB_ARCH
    arch = _detect_sm_arch()
    if _LIB_CACHE is not None and _LIB_ARCH == arch and not force_rebuild:
        return _LIB_CACHE

    nvcc = _find_nvcc()
    if nvcc is None:
        raise RuntimeError("nvcc not found; cannot compile q4g32_lm_head.cu")
    if not os.path.isfile(_SRC_PATH):
        raise FileNotFoundError(_SRC_PATH)

    with open(_SRC_PATH, "rb") as f:
        src_sha = hashlib.sha256(f.read()).hexdigest()[:12]
    os.makedirs(_BUILD_DIR, exist_ok=True)
    so_path = os.path.join(_BUILD_DIR, f"q4g32_lm_head_{arch}_{src_sha}.so")

    if force_rebuild or not os.path.isfile(so_path):
        tmp_so = so_path + f".tmp.{os.getpid()}"
        cmd = [
            nvcc,
            "-O3",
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
    fn = lib.launch_q4g32_gemv
    fn.argtypes = [
        ctypes.c_void_p,  # W_q
        ctypes.c_void_p,  # scales
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # y
        ctypes.c_int,     # M
        ctypes.c_int,     # V
        ctypes.c_int,     # D
        ctypes.c_size_t,  # stream_ptr
    ]
    fn.restype = ctypes.c_int
    _LIB_CACHE = lib
    _LIB_ARCH = arch
    return lib


def quantize_q4_g32(w_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric group-32 INT4 quantization for `[V, D]` weights (`D % 32 == 0`).

    Returns `(W_q, scales, W_deq)`:
      - `W_q`:    `uint8[V, D // 2]` packed offset-`+8` nibbles (low = even `k`, high = odd `k`)
      - `scales`: `float16[V, D // 32]`
      - `W_deq`:  `bfloat16[V, D]`
    """
    if w_bf16.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor [V, D], got shape {tuple(w_bf16.shape)}")
    v_size, d_size = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    if d_size <= 0 or (d_size % 32) != 0:
        raise ValueError(f"Hidden dimension D must be a positive multiple of 32, got {d_size}")

    wf = w_bf16.detach().float().view(v_size, d_size // 32, 32)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    sc = (amax / 7.0).to(torch.float16)
    sc_f = sc.float()
    q = torch.round(wf / sc_f).clamp(-8, 7).to(torch.int32)
    w_deq = (q.float() * sc_f).view(v_size, d_size).to(torch.bfloat16).contiguous()
    qu = (q + 8).to(torch.uint8)
    packed = (qu[..., 0::2] | (qu[..., 1::2] << 4)).contiguous().view(v_size, d_size // 2)
    return packed, sc.contiguous().view(v_size, d_size // 32), w_deq


class Q4ShortlistLMHead:
    """Q4_G32 packed shortlist draft `lm_head` backed by `q4g32_lm_head.cu`."""

    def __init__(
        self,
        w_q: torch.Tensor,
        scales: torch.Tensor,
        vocab_shortlist: int,
        hidden_size: int,
    ) -> None:
        if w_q.ndim != 2 or scales.ndim != 2:
            raise ValueError("w_q and scales must be 2D tensors")
        if hidden_size <= 0 or (hidden_size % 32) != 0:
            raise ValueError(f"hidden_size must be a positive multiple of 32, got {hidden_size}")
        if w_q.shape != (vocab_shortlist, hidden_size // 2):
            raise ValueError(f"w_q shape {tuple(w_q.shape)} does not match ({vocab_shortlist}, {hidden_size // 2})")
        if scales.shape != (vocab_shortlist, hidden_size // 32):
            raise ValueError(f"scales shape {tuple(scales.shape)} does not match ({vocab_shortlist}, {hidden_size // 32})")
        self.w_q = w_q.contiguous()
        self.scales = scales.contiguous()
        self.vocab_shortlist = int(vocab_shortlist)
        self.hidden_size = int(hidden_size)
        self._lib: Optional[ctypes.CDLL] = None

    @classmethod
    def from_lm_head(cls, lm_head: Any, vocab_shortlist: Optional[int] = 65536) -> "Q4ShortlistLMHead":
        weight = lm_head.weight if hasattr(lm_head, "weight") else lm_head
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            raise ValueError("lm_head must be a 2D weight tensor or module exposing .weight")
        v_full, d_size = int(weight.shape[0]), int(weight.shape[1])
        v_short = v_full if vocab_shortlist is None else min(int(vocab_shortlist), v_full)
        if v_short <= 0:
            raise ValueError(f"vocab_shortlist must be positive, got {vocab_shortlist}")
        w_sub = weight.detach()[:v_short].to(torch.bfloat16).contiguous()
        w_q, scales, _ = quantize_q4_g32(w_sub)
        return cls(w_q=w_q, scales=scales, vocab_shortlist=v_short, hidden_size=d_size)

    def memory_bytes(self) -> int:
        return int(self.w_q.numel() * self.w_q.element_size() + self.scales.numel() * self.scales.element_size())

    def forward(self, x_bf16: torch.Tensor) -> torch.Tensor:
        if x_bf16.shape[-1] != self.hidden_size:
            raise ValueError(f"Expected last dim {self.hidden_size}, got {x_bf16.shape[-1]}")
        if x_bf16.ndim not in (1, 2, 3):
            raise ValueError(f"Expected 1D/2D/3D input tensor, got shape {tuple(x_bf16.shape)}")
        if not x_bf16.is_cuda or not self.w_q.is_cuda:
            raise RuntimeError("Q4ShortlistLMHead.forward requires CUDA tensors")

        lead_shape = x_bf16.shape[:-1]
        x_2d = x_bf16.reshape(-1, self.hidden_size)
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        x_2d = x_2d.contiguous()
        m_rows = int(x_2d.shape[0])
        if m_rows == 0:
            return torch.empty((*lead_shape, self.vocab_shortlist), dtype=torch.float32, device=x_2d.device)

        if self._lib is None:
            self._lib = load_q4_lm_head_lib()

        y_2d = torch.empty((m_rows, self.vocab_shortlist), dtype=torch.float32, device=x_2d.device)
        stream_ptr = int(torch.cuda.current_stream(x_2d.device).cuda_stream)
        rc = self._lib.launch_q4g32_gemv(
            self.w_q.data_ptr(),
            self.scales.data_ptr(),
            x_2d.data_ptr(),
            y_2d.data_ptr(),
            m_rows,
            self.vocab_shortlist,
            self.hidden_size,
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_q4g32_gemv failed with cudaError {rc}")
        return y_2d.view(*lead_shape, self.vocab_shortlist)

    def __call__(self, x_bf16: torch.Tensor) -> torch.Tensor:
        return self.forward(x_bf16)


class AdaptiveNgramDrafter:
    """Zero-draft-model O(1) adaptive N-gram prompt-lookup proposer.

    Always matches the most recent prior occurrence strictly before the current
    trailing `n_gram` tokens (`i < len(history) - n_gram`).
    """

    def __init__(self, n_gram: int = 4, max_draft_tokens: int = 16) -> None:
        if n_gram < 1:
            raise ValueError(f"n_gram must be >= 1, got {n_gram}")
        if max_draft_tokens < 0:
            raise ValueError(f"max_draft_tokens must be >= 0, got {max_draft_tokens}")
        self.n_gram = int(n_gram)
        self.max_draft_tokens = int(max_draft_tokens)
        self.history: List[int] = []
        self._last_pos: Dict[Tuple[int, ...], int] = {}

    def reset(self, tokens: Sequence[int]) -> None:
        self.history = []
        self._last_pos = {}
        self.append(tokens)

    def append(self, tokens: Sequence[int]) -> None:
        if not tokens:
            return
        n = self.n_gram
        old_len = len(self.history)
        self.history.extend(int(t) for t in tokens)
        new_len = len(self.history)
        # Only index start positions i strictly less than (new_len - n)
        # so the current tail at (new_len - n) never self-matches.
        new_limit = new_len - n
        if new_limit <= 0:
            return
        start_i = max(0, old_len - n)
        hist = self.history
        last_pos = self._last_pos
        for i in range(start_i, new_limit):
            last_pos[tuple(hist[i : i + n])] = i

    def propose(self) -> List[int]:
        if self.max_draft_tokens <= 0:
            return []
        n = self.n_gram
        hist_len = len(self.history)
        if hist_len <= n:
            return []
        pat = tuple(self.history[-n:])
        prev_i = self._last_pos.get(pat)
        if prev_i is None:
            return []
        start = prev_i + n
        end = min(start + self.max_draft_tokens, hist_len)
        if end <= start:
            return []
        return self.history[start:end]
