"""Triton kernels for Zero-Copy Static Paged KV-Cache & DualUse-BBox Quantization on NVIDIA GB10.

All kernels support arbitrary GQA group sizes `G = H_q // H_kv` (e.g., G=4, 5, 6, 7, 8)
with `HEAD_DIM=128` and `PAGE_SIZE=16`.
"""

from __future__ import annotations

import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. BF16 Full-Cache Split-K GQA Flash-Decoding
# ---------------------------------------------------------------------------
@triton.jit
def gqa_bf16_full_splitk_stage1(
    Q, K_pages, V_pages,
    Mid_m, Mid_l, Mid_o,
    seq_len, num_active_pages, sm_scale,
    stride_qh, stride_qd,
    stride_kh, stride_kp, stride_kt, stride_kd,
    stride_vh, stride_vp, stride_vt, stride_vd,
    stride_mmh, stride_mms, stride_mmg,
    stride_mlh, stride_mls, stride_mlg,
    stride_moh, stride_mos, stride_mog, stride_mod,
    G: tl.constexpr,
    BLOCK_G: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    h_kv = tl.program_id(0)
    split_id = tl.program_id(1)

    offs_g = tl.arange(0, BLOCK_G)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_t = tl.arange(0, PAGE_SIZE)
    mask_g = offs_g < G

    q_ptrs = Q + (h_kv * G + offs_g[:, None]) * stride_qh + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=mask_g[:, None], other=0.0)

    pages_per_split = tl.cdiv(num_active_pages, NUM_SPLITS)
    p_start = split_id * pages_per_split
    p_end = tl.minimum(p_start + pages_per_split, num_active_pages)

    m_i = tl.full([BLOCK_G], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, HEAD_DIM], dtype=tl.float32)

    k_base = K_pages + h_kv * stride_kh
    v_base = V_pages + h_kv * stride_vh
    qk_scale = sm_scale * 1.4426950408889634

    for p in range(p_start, p_end):
        k = tl.load(k_base + p * stride_kp + offs_t[:, None] * stride_kt + offs_d[None, :] * stride_kd)
        v = tl.load(v_base + p * stride_vp + offs_t[:, None] * stride_vt + offs_d[None, :] * stride_vd)
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * qk_scale
        tok_pos = p * PAGE_SIZE + offs_t
        qk = tl.where(tok_pos[None, :] < seq_len, qk, float("-inf"))

        m_curr = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_curr)
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - m_safe)
        p_exp = tl.math.exp2(qk - m_safe[:, None])

        l_i = l_i * alpha + tl.sum(p_exp, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p_exp.to(v.dtype), v).to(tl.float32)
        m_i = m_new

    tl.store(Mid_m + h_kv * stride_mmh + split_id * stride_mms + offs_g * stride_mmg, m_i, mask=mask_g)
    tl.store(Mid_l + h_kv * stride_mlh + split_id * stride_mls + offs_g * stride_mlg, l_i, mask=mask_g)
    mo_ptrs = (
        Mid_o + h_kv * stride_moh + split_id * stride_mos
        + offs_g[:, None] * stride_mog + offs_d[None, :] * stride_mod
    )
    tl.store(mo_ptrs, acc, mask=mask_g[:, None])



# ---------------------------------------------------------------------------
# 2. BF16 Zero-Gather Paged Top-K Split-K GQA Flash-Decoding
# ---------------------------------------------------------------------------
@triton.jit
def gqa_bf16_paged_topk_splitk_stage1(
    Q, K_pages, V_pages, Top_ids,
    Mid_m, Mid_l, Mid_o,
    seq_len, k_pages_count, sm_scale,
    stride_qh, stride_qd,
    stride_kh, stride_kp, stride_kt, stride_kd,
    stride_vh, stride_vp, stride_vt, stride_vd,
    stride_th, stride_tk,
    stride_mmh, stride_mms, stride_mmg,
    stride_mlh, stride_mls, stride_mlg,
    stride_moh, stride_mos, stride_mog, stride_mod,
    G: tl.constexpr,
    BLOCK_G: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    h_kv = tl.program_id(0)
    split_id = tl.program_id(1)

    offs_g = tl.arange(0, BLOCK_G)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_t = tl.arange(0, PAGE_SIZE)
    mask_g = offs_g < G

    q = tl.load(Q + (h_kv * G + offs_g[:, None]) * stride_qh + offs_d[None, :] * stride_qd, mask=mask_g[:, None], other=0.0)

    items_per_split = tl.cdiv(k_pages_count, NUM_SPLITS)
    i_start = split_id * items_per_split
    i_end = tl.minimum(i_start + items_per_split, k_pages_count)

    m_i = tl.full([BLOCK_G], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, HEAD_DIM], dtype=tl.float32)

    k_base = K_pages + h_kv * stride_kh
    v_base = V_pages + h_kv * stride_vh
    t_base = Top_ids + h_kv * stride_th
    qk_scale = sm_scale * 1.4426950408889634

    for idx in range(i_start, i_end):
        p = tl.load(t_base + idx * stride_tk)
        k = tl.load(k_base + p * stride_kp + offs_t[:, None] * stride_kt + offs_d[None, :] * stride_kd)
        v = tl.load(v_base + p * stride_vp + offs_t[:, None] * stride_vt + offs_d[None, :] * stride_vd)
        qk = tl.dot(q, tl.trans(k)).to(tl.float32) * qk_scale
        tok_pos = p * PAGE_SIZE + offs_t
        qk = tl.where(tok_pos[None, :] < seq_len, qk, float("-inf"))

        m_curr = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_curr)
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - m_safe)
        p_exp = tl.math.exp2(qk - m_safe[:, None])

        l_i = l_i * alpha + tl.sum(p_exp, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p_exp.to(v.dtype), v).to(tl.float32)
        m_i = m_new

    tl.store(Mid_m + h_kv * stride_mmh + split_id * stride_mms + offs_g * stride_mmg, m_i, mask=mask_g)
    tl.store(Mid_l + h_kv * stride_mlh + split_id * stride_mls + offs_g * stride_mlg, l_i, mask=mask_g)
    mo_ptrs = (
        Mid_o + h_kv * stride_moh + split_id * stride_mos
        + offs_g[:, None] * stride_mog + offs_d[None, :] * stride_mod
    )
    tl.store(mo_ptrs, acc, mask=mask_g[:, None])



# ---------------------------------------------------------------------------
# 3. Shared Split-K Log-Sum-Exp Reduce
# ---------------------------------------------------------------------------
@triton.jit
def gqa_splitk_reduce(
    Mid_m, Mid_l, Mid_o, Out,
    stride_mmh, stride_mms, stride_mmg,
    stride_mlh, stride_mls, stride_mlg,
    stride_moh, stride_mos, stride_mog, stride_mod,
    stride_oh, stride_od,
    G: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    qh = tl.program_id(0)
    h_kv = qh // G
    g = qh % G

    offs_s = tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_s = offs_s < NUM_SPLITS

    m_s = tl.load(Mid_m + h_kv * stride_mmh + offs_s * stride_mms + g * stride_mmg, mask=mask_s, other=float("-inf"))
    l_s = tl.load(Mid_l + h_kv * stride_mlh + offs_s * stride_mls + g * stride_mlg, mask=mask_s, other=0.0)

    m_global = tl.max(m_s, axis=0)
    m_safe = tl.where(m_global == float("-inf"), 0.0, m_global)
    w_s = tl.where(mask_s & (m_s > float("-inf")), tl.math.exp2(m_s - m_safe), 0.0)
    l_total = tl.sum(l_s * w_s, axis=0)
    inv_l = tl.where(l_total > 0.0, 1.0 / l_total, 0.0)

    mo_ptrs = (
        Mid_o + h_kv * stride_moh + offs_s[:, None] * stride_mos
        + g * stride_mog + offs_d[None, :] * stride_mod
    )
    o_s = tl.load(mo_ptrs, mask=mask_s[:, None], other=0.0)
    out = tl.sum(o_s * w_s[:, None], axis=0) * inv_l
    tl.store(Out + qh * stride_oh + offs_d * stride_od, out.to(Out.dtype.element_ty))


# ---------------------------------------------------------------------------
# 4. Fused MinimalPin Quest Page Scorer + Sink/Window Structural Pin
# ---------------------------------------------------------------------------
@triton.jit
def quest_score_and_pin_fused_kernel(
    Q, Page_mid, Page_half, Scores,
    num_active_pages, pin_sink_pages, pin_window_pages, sm_scale,
    stride_qh, stride_qd,
    stride_pmh, stride_pmp, stride_pmd,
    stride_phh, stride_php, stride_phd,
    stride_sh, stride_sp,
    G: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_P: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    h_kv = tl.program_id(0)
    pid_block = tl.program_id(1)
    offs_p = pid_block * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_g = tl.arange(0, BLOCK_G)
    offs_d = tl.arange(0, HEAD_DIM)

    mask_p = offs_p < num_active_pages
    mask_g = offs_g < G

    q = tl.load(Q + (h_kv * G + offs_g[:, None]) * stride_qh + offs_d[None, :] * stride_qd, mask=mask_g[:, None], other=0.0)
    q_abs = tl.abs(q)

    p_mid = tl.load(
        Page_mid + h_kv * stride_pmh + offs_p[:, None] * stride_pmp + offs_d[None, :] * stride_pmd,
        mask=mask_p[:, None], other=0.0,
    )
    p_half = tl.load(
        Page_half + h_kv * stride_phh + offs_p[:, None] * stride_php + offs_d[None, :] * stride_phd,
        mask=mask_p[:, None], other=0.0,
    )

    s_mat = (tl.dot(q, tl.trans(p_mid)) + tl.dot(q_abs, tl.trans(p_half))).to(tl.float32)
    s_mat = tl.where(mask_g[:, None], s_mat, float("-inf"))
    s_page = tl.max(s_mat, axis=0) * sm_scale

    is_pinned = (offs_p < pin_sink_pages) | (offs_p >= (num_active_pages - pin_window_pages))
    final_sc = tl.where(is_pinned, float("inf"), s_page)
    final_sc = tl.where(mask_p, final_sc, float("-inf"))
    tl.store(Scores + h_kv * stride_sh + offs_p * stride_sp, final_sc, mask=mask_p)


# ---------------------------------------------------------------------------
# 5. DualUse-BBox V4 Split-Half Group-64 + Optional Lossless BF16 Sink Page 0
# ---------------------------------------------------------------------------
@triton.jit
def dualuse_v4_sink_g64_splitk_stage1(
    Q, K_q, V_q,
    Page_mid, Page_half,
    V_min_lo, V_scale_lo,
    V_min_hi, V_scale_hi,
    Sink_k, Sink_v,
    Tail_k, Tail_v,
    Top_ids,
    Mid_m, Mid_l, Mid_o,
    seq_len, num_full_pages, num_items, sm_scale,
    stride_qh, stride_qd,
    stride_kh, stride_kp, stride_kt, stride_kd,
    stride_vh, stride_vp, stride_vt, stride_vd,
    stride_pmh, stride_pmp, stride_pmd,
    stride_phh, stride_php, stride_phd,
    stride_vmh, stride_vmp, stride_vmt,
    stride_vsh, stride_vsp, stride_vst,
    stride_skh, stride_skt, stride_skd,
    stride_svh, stride_svt, stride_svd,
    stride_tkh, stride_tkt, stride_tkd,
    stride_tvh, stride_tvt, stride_tvd,
    stride_th, stride_tk,
    stride_mmh, stride_mms, stride_mmg,
    stride_mlh, stride_mls, stride_mlg,
    stride_moh, stride_mos, stride_mog, stride_mod,
    G: tl.constexpr,
    BLOCK_G: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    K_BITS: tl.constexpr,
    USE_TOPK: tl.constexpr,
    SINK_BF16: tl.constexpr,
    V_GROUP64: tl.constexpr,
    OZAKI_Q: tl.constexpr = False,
):
    h_kv = tl.program_id(0)
    split_id = tl.program_id(1)

    offs_g = tl.arange(0, BLOCK_G)
    offs_h = tl.arange(0, HEAD_DIM // 2)
    offs_t = tl.arange(0, PAGE_SIZE)
    mask_g = offs_g < G

    q_base = Q + (h_kv * G + offs_g[:, None]) * stride_qh
    q_lo = tl.load(q_base + offs_h[None, :] * stride_qd, mask=mask_g[:, None], other=0.0)
    q_hi = tl.load(q_base + (offs_h[None, :] + (HEAD_DIM // 2)) * stride_qd, mask=mask_g[:, None], other=0.0)

    items_per_split = tl.cdiv(num_items, NUM_SPLITS)
    i_start = split_id * items_per_split
    i_end = tl.minimum(i_start + items_per_split, num_items)

    m_i = tl.full([BLOCK_G], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc_lo = tl.zeros([BLOCK_G, HEAD_DIM // 2], dtype=tl.float32)
    acc_hi = tl.zeros([BLOCK_G, HEAD_DIM // 2], dtype=tl.float32)

    qk_scale = sm_scale * 1.4426950408889634
    k_qmax: tl.constexpr = 15.0 if K_BITS == 4 else 255.0
    k_qcenter: tl.constexpr = 8.0 if K_BITS == 4 else 128.0
    k_qcenter_i: tl.constexpr = 8 if K_BITS == 4 else 128

    kq_base = K_q + h_kv * stride_kh
    vq_base = V_q + h_kv * stride_vh
    pm_base = Page_mid + h_kv * stride_pmh
    ph_base = Page_half + h_kv * stride_phh
    vml_base = V_min_lo + h_kv * stride_vmh
    vsl_base = V_scale_lo + h_kv * stride_vsh
    vmh_base = V_min_hi + h_kv * stride_vmh
    vsh_base = V_scale_hi + h_kv * stride_vsh
    sk_ptr = Sink_k + h_kv * stride_skh
    sv_ptr = Sink_v + h_kv * stride_svh
    tk_ptr = Tail_k + h_kv * stride_tkh
    tv_ptr = Tail_v + h_kv * stride_tvh
    t_base = Top_ids + h_kv * stride_th

    for idx in range(i_start, i_end):
        p = tl.load(t_base + idx * stride_tk) if USE_TOPK else idx
        is_tail = p >= num_full_pages
        is_sink = (p == 0) if SINK_BF16 else False

        if is_tail | is_sink:
            k_src = tk_ptr if is_tail else sk_ptr
            v_src = tv_ptr if is_tail else sv_ptr
            st_kt = stride_tkt if is_tail else stride_skt
            st_kd = stride_tkd if is_tail else stride_skd
            st_vt = stride_tvt if is_tail else stride_svt
            st_vd = stride_tvd if is_tail else stride_svd

            if HEAD_DIM == 256:
                k_h = tl.load(k_src + offs_t[:, None] * st_kt + offs_h[None, :] * st_kd)
                qk = tl.dot(q_lo, tl.trans(k_h)).to(tl.float32)
                k_h = tl.load(k_src + offs_t[:, None] * st_kt + (offs_h[None, :] + (HEAD_DIM // 2)) * st_kd)
                qk = (qk + tl.dot(q_hi, tl.trans(k_h)).to(tl.float32)) * qk_scale
                tok_pos = p * PAGE_SIZE + offs_t
                qk = tl.where(tok_pos[None, :] < seq_len, qk, float("-inf"))

                m_curr = tl.max(qk, axis=1)
                m_new = tl.maximum(m_i, m_curr)
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.math.exp2(m_i - m_safe)
                p_exp = tl.math.exp2(qk - m_safe[:, None])

                l_i = l_i * alpha + tl.sum(p_exp, axis=1)
                p_bf = p_exp.to(tl.bfloat16)
                v_h = tl.load(v_src + offs_t[:, None] * st_vt + offs_h[None, :] * st_vd)
                acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf, v_h).to(tl.float32)
                v_h = tl.load(v_src + offs_t[:, None] * st_vt + (offs_h[None, :] + (HEAD_DIM // 2)) * st_vd)
                acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf, v_h).to(tl.float32)
                m_i = m_new
            else:
                k_lo = tl.load(k_src + offs_t[:, None] * st_kt + offs_h[None, :] * st_kd)
                k_hi = tl.load(k_src + offs_t[:, None] * st_kt + (offs_h[None, :] + (HEAD_DIM // 2)) * st_kd)
                v_lo = tl.load(v_src + offs_t[:, None] * st_vt + offs_h[None, :] * st_vd)
                v_hi = tl.load(v_src + offs_t[:, None] * st_vt + (offs_h[None, :] + (HEAD_DIM // 2)) * st_vd)
                qk = (
                    tl.dot(q_lo, tl.trans(k_lo)).to(tl.float32)
                    + tl.dot(q_hi, tl.trans(k_hi)).to(tl.float32)
                ) * qk_scale
                tok_pos = p * PAGE_SIZE + offs_t
                qk = tl.where(tok_pos[None, :] < seq_len, qk, float("-inf"))

                m_curr = tl.max(qk, axis=1)
                m_new = tl.maximum(m_i, m_curr)
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.math.exp2(m_i - m_safe)
                p_exp = tl.math.exp2(qk - m_safe[:, None])

                l_i = l_i * alpha + tl.sum(p_exp, axis=1)
                p_bf = p_exp.to(tl.bfloat16)
                acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf, v_lo).to(tl.float32)
                acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf, v_hi).to(tl.float32)
                m_i = m_new
        else:
            if HEAD_DIM == 256:
                m_h = tl.load(pm_base + p * stride_pmp + offs_h * stride_pmd).to(tl.float32)
                h_h = tl.load(ph_base + p * stride_php + offs_h * stride_phd).to(tl.float32)
                ksc = (2.0 * h_h) * (1.0 / k_qmax)
                q_f = q_lo.to(tl.float32)
                offset = tl.sum(q_f * (m_h - h_h + k_qcenter * ksc)[None, :], axis=1)
                qs = q_f * ksc[None, :]
                qs_b = qs.to(tl.bfloat16)
                if K_BITS == 4:
                    pk = tl.load(kq_base + p * stride_kp + offs_t[:, None] * stride_kt + offs_h[None, :] * stride_kd)
                    kq_h = ((pk & 0x0F).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                else:
                    kq_h = (tl.load(kq_base + p * stride_kp + offs_t[:, None] * stride_kt + offs_h[None, :] * stride_kd).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                dots = tl.dot(qs_b, tl.trans(kq_h)).to(tl.float32)
                if OZAKI_Q:
                    dots += tl.dot((qs - qs_b.to(tl.float32)).to(tl.bfloat16), tl.trans(kq_h)).to(tl.float32)

                m_h = tl.load(pm_base + p * stride_pmp + (offs_h + (HEAD_DIM // 2)) * stride_pmd).to(tl.float32)
                h_h = tl.load(ph_base + p * stride_php + (offs_h + (HEAD_DIM // 2)) * stride_phd).to(tl.float32)
                ksc = (2.0 * h_h) * (1.0 / k_qmax)
                q_f = q_hi.to(tl.float32)
                offset += tl.sum(q_f * (m_h - h_h + k_qcenter * ksc)[None, :], axis=1)
                qs = q_f * ksc[None, :]
                qs_b = qs.to(tl.bfloat16)
                if K_BITS == 4:
                    kq_h = (((pk >> 4) & 0x0F).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                else:
                    kq_h = (tl.load(kq_base + p * stride_kp + offs_t[:, None] * stride_kt + (offs_h[None, :] + (HEAD_DIM // 2)) * stride_kd).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                dots += tl.dot(qs_b, tl.trans(kq_h)).to(tl.float32)
                if OZAKI_Q:
                    dots += tl.dot((qs - qs_b.to(tl.float32)).to(tl.bfloat16), tl.trans(kq_h)).to(tl.float32)
                qk = (dots + offset[:, None]) * qk_scale
            else:
                m_lo = tl.load(pm_base + p * stride_pmp + offs_h * stride_pmd).to(tl.float32)
                h_lo = tl.load(ph_base + p * stride_php + offs_h * stride_phd).to(tl.float32)
                m_hi = tl.load(pm_base + p * stride_pmp + (offs_h + (HEAD_DIM // 2)) * stride_pmd).to(tl.float32)
                h_hi = tl.load(ph_base + p * stride_php + (offs_h + (HEAD_DIM // 2)) * stride_phd).to(tl.float32)

                ksc_lo = (2.0 * h_lo) * (1.0 / k_qmax)
                ksc_hi = (2.0 * h_hi) * (1.0 / k_qmax)
                q_lo_f = q_lo.to(tl.float32)
                q_hi_f = q_hi.to(tl.float32)
                offset = (
                    tl.sum(q_lo_f * (m_lo - h_lo + k_qcenter * ksc_lo)[None, :], axis=1)
                    + tl.sum(q_hi_f * (m_hi - h_hi + k_qcenter * ksc_hi)[None, :], axis=1)
                )
                qs_lo = q_lo_f * ksc_lo[None, :]
                qs_hi = q_hi_f * ksc_hi[None, :]
                q_lo_s = qs_lo.to(tl.bfloat16)
                q_hi_s = qs_hi.to(tl.bfloat16)
                if K_BITS == 4:
                    pk = tl.load(kq_base + p * stride_kp + offs_t[:, None] * stride_kt + offs_h[None, :] * stride_kd)
                    kq_lo = ((pk & 0x0F).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                    kq_hi = (((pk >> 4) & 0x0F).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                else:
                    kq_lo = (tl.load(kq_base + p * stride_kp + offs_t[:, None] * stride_kt + offs_h[None, :] * stride_kd).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                    kq_hi = (tl.load(kq_base + p * stride_kp + offs_t[:, None] * stride_kt + (offs_h[None, :] + (HEAD_DIM // 2)) * stride_kd).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                dots = tl.dot(q_lo_s, tl.trans(kq_lo)).to(tl.float32) + tl.dot(q_hi_s, tl.trans(kq_hi)).to(tl.float32)
                if OZAKI_Q:
                    q_lo_r = (qs_lo - q_lo_s.to(tl.float32)).to(tl.bfloat16)
                    q_hi_r = (qs_hi - q_hi_s.to(tl.float32)).to(tl.bfloat16)
                    dots += tl.dot(q_lo_r, tl.trans(kq_lo)).to(tl.float32) + tl.dot(q_hi_r, tl.trans(kq_hi)).to(tl.float32)
                qk = (dots + offset[:, None]) * qk_scale

            m_curr = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_curr)
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.math.exp2(m_i - m_safe)
            p_exp = tl.math.exp2(qk - m_safe[:, None])

            l_i = l_i * alpha + tl.sum(p_exp, axis=1)

            if HEAD_DIM == 256:
                pv = tl.load(vq_base + p * stride_vp + offs_t[:, None] * stride_vt + offs_h[None, :] * stride_vd)
                vmin_h = tl.load(vml_base + p * stride_vmp + offs_t * stride_vmt).to(tl.float32)
                vsc_h = tl.load(vsl_base + p * stride_vsp + offs_t * stride_vst).to(tl.float32)
                pb_h = tl.sum(p_exp * vmin_h[None, :], axis=1)
                ps_h = (p_exp * vsc_h[None, :]).to(tl.bfloat16)
                acc_lo = acc_lo * alpha[:, None] + tl.dot(ps_h, (pv & 0x0F).to(tl.bfloat16)).to(tl.float32) + pb_h[:, None]
                if V_GROUP64:
                    vmin_h = tl.load(vmh_base + p * stride_vmp + offs_t * stride_vmt).to(tl.float32)
                    vsc_h = tl.load(vsh_base + p * stride_vsp + offs_t * stride_vst).to(tl.float32)
                    pb_h = tl.sum(p_exp * vmin_h[None, :], axis=1)
                    ps_h = (p_exp * vsc_h[None, :]).to(tl.bfloat16)
                acc_hi = acc_hi * alpha[:, None] + tl.dot(ps_h, ((pv >> 4) & 0x0F).to(tl.bfloat16)).to(tl.float32) + pb_h[:, None]
            else:
                vmin_l = tl.load(vml_base + p * stride_vmp + offs_t * stride_vmt).to(tl.float32)
                vsc_l = tl.load(vsl_base + p * stride_vsp + offs_t * stride_vst).to(tl.float32)
                pb_lo = tl.sum(p_exp * vmin_l[None, :], axis=1)
                ps_lo = (p_exp * vsc_l[None, :]).to(tl.bfloat16)

                if V_GROUP64:
                    vmin_h = tl.load(vmh_base + p * stride_vmp + offs_t * stride_vmt).to(tl.float32)
                    vsc_h = tl.load(vsh_base + p * stride_vsp + offs_t * stride_vst).to(tl.float32)
                    pb_hi = tl.sum(p_exp * vmin_h[None, :], axis=1)
                    ps_hi = (p_exp * vsc_h[None, :]).to(tl.bfloat16)
                else:
                    pb_hi = pb_lo
                    ps_hi = ps_lo

                pv = tl.load(vq_base + p * stride_vp + offs_t[:, None] * stride_vt + offs_h[None, :] * stride_vd)
                vq_lo = (pv & 0x0F).to(tl.bfloat16)
                vq_hi = ((pv >> 4) & 0x0F).to(tl.bfloat16)

                acc_lo = acc_lo * alpha[:, None] + tl.dot(ps_lo, vq_lo).to(tl.float32) + pb_lo[:, None]
                acc_hi = acc_hi * alpha[:, None] + tl.dot(ps_hi, vq_hi).to(tl.float32) + pb_hi[:, None]
            m_i = m_new

    tl.store(Mid_m + h_kv * stride_mmh + split_id * stride_mms + offs_g * stride_mmg, m_i, mask=mask_g)
    tl.store(Mid_l + h_kv * stride_mlh + split_id * stride_mls + offs_g * stride_mlg, l_i, mask=mask_g)
    mo_base = Mid_o + h_kv * stride_moh + split_id * stride_mos + offs_g[:, None] * stride_mog
    tl.store(mo_base + offs_h[None, :] * stride_mod, acc_lo, mask=mask_g[:, None])
    tl.store(mo_base + (offs_h[None, :] + (HEAD_DIM // 2)) * stride_mod, acc_hi, mask=mask_g[:, None])


# ---------------------------------------------------------------------------
# 6. DualUse-BBox V8 + Optional Lossless BF16 Sink Page 0
# ---------------------------------------------------------------------------
@triton.jit
def dualuse_v8_sink_splitk_stage1(
    Q, K_q, V_q,
    Page_mid, Page_half,
    V_min, V_scale,
    Sink_k, Sink_v,
    Tail_k, Tail_v,
    Top_ids,
    Mid_m, Mid_l, Mid_o,
    seq_len, num_full_pages, num_items, sm_scale,
    stride_qh, stride_qd,
    stride_kh, stride_kp, stride_kt, stride_kd,
    stride_vh, stride_vp, stride_vt, stride_vd,
    stride_pmh, stride_pmp, stride_pmd,
    stride_phh, stride_php, stride_phd,
    stride_vmh, stride_vmp, stride_vmt,
    stride_vsh, stride_vsp, stride_vst,
    stride_skh, stride_skt, stride_skd,
    stride_svh, stride_svt, stride_svd,
    stride_tkh, stride_tkt, stride_tkd,
    stride_tvh, stride_tvt, stride_tvd,
    stride_th, stride_tk,
    stride_mmh, stride_mms, stride_mmg,
    stride_mlh, stride_mls, stride_mlg,
    stride_moh, stride_mos, stride_mog, stride_mod,
    G: tl.constexpr,
    BLOCK_G: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    K_BITS: tl.constexpr,
    USE_TOPK: tl.constexpr,
    SINK_BF16: tl.constexpr,
    OZAKI_Q: tl.constexpr = False,
):
    h_kv = tl.program_id(0)
    split_id = tl.program_id(1)

    offs_g = tl.arange(0, BLOCK_G)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_h = tl.arange(0, HEAD_DIM // 2)
    offs_t = tl.arange(0, PAGE_SIZE)
    mask_g = offs_g < G

    q_base = Q + (h_kv * G + offs_g[:, None]) * stride_qh
    q_lo = tl.load(q_base + offs_h[None, :] * stride_qd, mask=mask_g[:, None], other=0.0)
    q_hi = tl.load(q_base + (offs_h[None, :] + (HEAD_DIM // 2)) * stride_qd, mask=mask_g[:, None], other=0.0)
    q_full = tl.load(q_base + offs_d[None, :] * stride_qd, mask=mask_g[:, None], other=0.0)

    items_per_split = tl.cdiv(num_items, NUM_SPLITS)
    i_start = split_id * items_per_split
    i_end = tl.minimum(i_start + items_per_split, num_items)

    m_i = tl.full([BLOCK_G], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, HEAD_DIM], dtype=tl.float32)

    qk_scale = sm_scale * 1.4426950408889634
    k_qmax: tl.constexpr = 15.0 if K_BITS == 4 else 255.0
    k_qcenter: tl.constexpr = 8.0 if K_BITS == 4 else 128.0
    k_qcenter_i: tl.constexpr = 8 if K_BITS == 4 else 128

    kq_base = K_q + h_kv * stride_kh
    vq_base = V_q + h_kv * stride_vh
    pm_base = Page_mid + h_kv * stride_pmh
    ph_base = Page_half + h_kv * stride_phh
    vm_base = V_min + h_kv * stride_vmh
    vs_base = V_scale + h_kv * stride_vsh
    sk_ptr = Sink_k + h_kv * stride_skh
    sv_ptr = Sink_v + h_kv * stride_svh
    tk_ptr = Tail_k + h_kv * stride_tkh
    tv_ptr = Tail_v + h_kv * stride_tvh
    t_base = Top_ids + h_kv * stride_th

    for idx in range(i_start, i_end):
        p = tl.load(t_base + idx * stride_tk) if USE_TOPK else idx
        is_tail = p >= num_full_pages
        is_sink = (p == 0) if SINK_BF16 else False

        if is_tail | is_sink:
            k_src = tk_ptr if is_tail else sk_ptr
            v_src = tv_ptr if is_tail else sv_ptr
            st_kt = stride_tkt if is_tail else stride_skt
            st_kd = stride_tkd if is_tail else stride_skd
            st_vt = stride_tvt if is_tail else stride_svt
            st_vd = stride_tvd if is_tail else stride_svd
            k_t = tl.load(k_src + offs_t[:, None] * st_kt + offs_d[None, :] * st_kd)
            v_t = tl.load(v_src + offs_t[:, None] * st_vt + offs_d[None, :] * st_vd)
            qk = tl.dot(q_full, tl.trans(k_t)).to(tl.float32) * qk_scale
            tok_pos = p * PAGE_SIZE + offs_t
            qk = tl.where(tok_pos[None, :] < seq_len, qk, float("-inf"))

            m_curr = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_curr)
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.math.exp2(m_i - m_safe)
            p_exp = tl.math.exp2(qk - m_safe[:, None])

            l_i = l_i * alpha + tl.sum(p_exp, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p_exp.to(tl.bfloat16), v_t).to(tl.float32)
            m_i = m_new
        else:
            if K_BITS == 4:
                m_lo = tl.load(pm_base + p * stride_pmp + offs_h * stride_pmd).to(tl.float32)
                h_lo = tl.load(ph_base + p * stride_php + offs_h * stride_phd).to(tl.float32)
                m_hi = tl.load(pm_base + p * stride_pmp + (offs_h + (HEAD_DIM // 2)) * stride_pmd).to(tl.float32)
                h_hi = tl.load(ph_base + p * stride_php + (offs_h + (HEAD_DIM // 2)) * stride_phd).to(tl.float32)
                kmin_lo, ksc_lo = m_lo - h_lo, (2.0 * h_lo) * (1.0 / k_qmax)
                kmin_hi, ksc_hi = m_hi - h_hi, (2.0 * h_hi) * (1.0 / k_qmax)
                kc_lo, kc_hi = kmin_lo + k_qcenter * ksc_lo, kmin_hi + k_qcenter * ksc_hi
                q_lo_f, q_hi_f = q_lo.to(tl.float32), q_hi.to(tl.float32)
                offset = (
                    tl.sum(q_lo_f * kc_lo[None, :], axis=1)
                    + tl.sum(q_hi_f * kc_hi[None, :], axis=1)
                )
                qs_lo, qs_hi = q_lo_f * ksc_lo[None, :], q_hi_f * ksc_hi[None, :]
                q_lo_s, q_hi_s = qs_lo.to(tl.bfloat16), qs_hi.to(tl.bfloat16)
                pk = tl.load(kq_base + p * stride_kp + offs_t[:, None] * stride_kt + offs_h[None, :] * stride_kd)
                kq_lo = ((pk & 0x0F).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                kq_hi = (((pk >> 4) & 0x0F).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                dots = tl.dot(q_lo_s, tl.trans(kq_lo)).to(tl.float32) + tl.dot(q_hi_s, tl.trans(kq_hi)).to(tl.float32)
                if OZAKI_Q:
                    q_lo_r = (qs_lo - q_lo_s.to(tl.float32)).to(tl.bfloat16)
                    q_hi_r = (qs_hi - q_hi_s.to(tl.float32)).to(tl.bfloat16)
                    dots += tl.dot(q_lo_r, tl.trans(kq_lo)).to(tl.float32) + tl.dot(q_hi_r, tl.trans(kq_hi)).to(tl.float32)
                qk = (dots + offset[:, None]) * qk_scale
            else:
                m_all = tl.load(pm_base + p * stride_pmp + offs_d * stride_pmd).to(tl.float32)
                h_all = tl.load(ph_base + p * stride_php + offs_d * stride_phd).to(tl.float32)
                kmin, ksc = m_all - h_all, (2.0 * h_all) * (1.0 / k_qmax)
                kc = kmin + k_qcenter * ksc
                q_full_f = q_full.to(tl.float32)
                offset = tl.sum(q_full_f * kc[None, :], axis=1)
                qs = q_full_f * ksc[None, :]
                q_s = qs.to(tl.bfloat16)
                kq = (tl.load(kq_base + p * stride_kp + offs_t[:, None] * stride_kt + offs_d[None, :] * stride_kd).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                dots = tl.dot(q_s, tl.trans(kq)).to(tl.float32)
                if OZAKI_Q:
                    q_r = (qs - q_s.to(tl.float32)).to(tl.bfloat16)
                    dots += tl.dot(q_r, tl.trans(kq)).to(tl.float32)
                qk = (dots + offset[:, None]) * qk_scale

            m_curr = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_curr)
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.math.exp2(m_i - m_safe)
            p_exp = tl.math.exp2(qk - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p_exp, axis=1)

            vmin = tl.load(vm_base + p * stride_vmp + offs_t * stride_vmt).to(tl.float32)
            vsc = tl.load(vs_base + p * stride_vsp + offs_t * stride_vst).to(tl.float32)
            p_bias = tl.sum(p_exp * vmin[None, :], axis=1)
            p_s = (p_exp * vsc[None, :]).to(tl.bfloat16)
            vq = tl.load(vq_base + p * stride_vp + offs_t[:, None] * stride_vt + offs_d[None, :] * stride_vd).to(tl.bfloat16)
            acc = acc * alpha[:, None] + tl.dot(p_s, vq).to(tl.float32) + p_bias[:, None]
            m_i = m_new

    tl.store(Mid_m + h_kv * stride_mmh + split_id * stride_mms + offs_g * stride_mmg, m_i, mask=mask_g)
    tl.store(Mid_l + h_kv * stride_mlh + split_id * stride_mls + offs_g * stride_mlg, l_i, mask=mask_g)
    mo_ptrs = (
        Mid_o + h_kv * stride_moh + split_id * stride_mos
        + offs_g[:, None] * stride_mog + offs_d[None, :] * stride_mod
    )
    tl.store(mo_ptrs, acc, mask=mask_g[:, None])


# ---------------------------------------------------------------------------
# 7. Variable-Length Block-Table Quest Page Scorer (Continuous Batching)
# ---------------------------------------------------------------------------
@triton.jit
def quest_block_table_score_and_pin_kernel(
    Q, Page_mid, Page_half, Scores,
    Active_slots, Seq_lens, Block_table,
    max_ap, pin_sink_pages, pin_window_pages, sm_scale,
    stride_qh, stride_qd,
    stride_pmp, stride_pmh, stride_pmd,
    stride_php, stride_phh, stride_phd,
    stride_sh, stride_sp,
    stride_bts, stride_btp,
    H_KV: tl.constexpr,
    G: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_P: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SINK_BF16: tl.constexpr,
):
    bh = tl.program_id(0)
    b = bh // H_KV
    h_kv = bh % H_KV
    pid_block = tl.program_id(1)
    offs_p = pid_block * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_g = tl.arange(0, BLOCK_G)
    offs_d = tl.arange(0, HEAD_DIM)

    slot = tl.load(Active_slots + b)
    seq_len = tl.load(Seq_lens + b)
    num_full_pages = seq_len // PAGE_SIZE
    num_active_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE

    mask_p = offs_p < num_active_pages
    mask_g = offs_g < G
    valid_phys = mask_p & (offs_p < num_full_pages) & ((offs_p > 0) if SINK_BF16 else True)

    bt_base = Block_table + slot * stride_bts
    phys_p = tl.load(bt_base + offs_p * stride_btp, mask=valid_phys, other=0)

    q = tl.load(
        Q + (bh * G + offs_g[:, None]) * stride_qh + offs_d[None, :] * stride_qd,
        mask=mask_g[:, None], other=0.0,
    )
    q_abs = tl.abs(q)

    p_mid = tl.load(
        Page_mid + phys_p[:, None] * stride_pmp + h_kv * stride_pmh + offs_d[None, :] * stride_pmd,
        mask=valid_phys[:, None], other=0.0,
    )
    p_half = tl.load(
        Page_half + phys_p[:, None] * stride_php + h_kv * stride_phh + offs_d[None, :] * stride_phd,
        mask=valid_phys[:, None], other=0.0,
    )

    s_mat = (tl.dot(q, tl.trans(p_mid)) + tl.dot(q_abs, tl.trans(p_half))).to(tl.float32)
    s_mat = tl.where(mask_g[:, None], s_mat, float("-inf"))
    s_page = tl.max(s_mat, axis=0) * sm_scale

    is_pinned = (offs_p < pin_sink_pages) | (offs_p >= (num_active_pages - pin_window_pages))
    final_sc = tl.where(is_pinned, float("inf"), s_page)
    final_sc = tl.where(mask_p, final_sc, float("-inf"))
    tl.store(Scores + bh * stride_sh + offs_p * stride_sp, final_sc, mask=(offs_p < max_ap))


# ---------------------------------------------------------------------------
# 8. Variable-Length Block-Table DualUse-BBox V4 Split-K Stage 1
# ---------------------------------------------------------------------------
@triton.jit
def dualuse_v4_block_table_splitk_stage1(
    Q, K_q, V_q,
    Page_mid, Page_half,
    V_min_lo, V_scale_lo,
    V_min_hi, V_scale_hi,
    Sink_k, Sink_v,
    Tail_k, Tail_v,
    Active_slots, Seq_lens, Num_items, Block_table,
    Top_ids,
    Mid_m, Mid_l, Mid_o,
    sm_scale,
    stride_qh, stride_qd,
    stride_kp, stride_kh, stride_kt, stride_kd,
    stride_vp, stride_vh, stride_vt, stride_vd,
    stride_pmp, stride_pmh, stride_pmd,
    stride_php, stride_phh, stride_phd,
    stride_vmp, stride_vmh, stride_vmt,
    stride_vsp, stride_vsh, stride_vst,
    stride_sks, stride_skh, stride_skt, stride_skd,
    stride_svs, stride_svh, stride_svt, stride_svd,
    stride_tks, stride_tkh, stride_tkt, stride_tkd,
    stride_tvs, stride_tvh, stride_tvt, stride_tvd,
    stride_bts, stride_btp,
    stride_th, stride_tk,
    stride_mmh, stride_mms, stride_mmg,
    stride_mlh, stride_mls, stride_mlg,
    stride_moh, stride_mos, stride_mog, stride_mod,
    H_KV: tl.constexpr,
    G: tl.constexpr,
    BLOCK_G: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    K_BITS: tl.constexpr,
    USE_TOPK: tl.constexpr,
    SINK_BF16: tl.constexpr,
    V_GROUP64: tl.constexpr,
    OZAKI_Q: tl.constexpr = False,
):
    bh = tl.program_id(0)
    split_id = tl.program_id(1)
    b = bh // H_KV
    h_kv = bh % H_KV

    slot = tl.load(Active_slots + b)
    seq_len = tl.load(Seq_lens + b)
    num_full_pages = seq_len // PAGE_SIZE
    num_items = tl.load(Num_items + b)

    offs_g = tl.arange(0, BLOCK_G)
    offs_h = tl.arange(0, HEAD_DIM // 2)
    offs_t = tl.arange(0, PAGE_SIZE)
    mask_g = offs_g < G

    q_base = Q + (bh * G + offs_g[:, None]) * stride_qh
    q_lo = tl.load(q_base + offs_h[None, :] * stride_qd, mask=mask_g[:, None], other=0.0)
    q_hi = tl.load(q_base + (offs_h[None, :] + (HEAD_DIM // 2)) * stride_qd, mask=mask_g[:, None], other=0.0)

    items_per_split = tl.cdiv(num_items, NUM_SPLITS)
    i_start = split_id * items_per_split
    i_end = tl.minimum(i_start + items_per_split, num_items)

    m_i = tl.full([BLOCK_G], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc_lo = tl.zeros([BLOCK_G, HEAD_DIM // 2], dtype=tl.float32)
    acc_hi = tl.zeros([BLOCK_G, HEAD_DIM // 2], dtype=tl.float32)

    qk_scale = sm_scale * 1.4426950408889634
    k_qmax: tl.constexpr = 15.0 if K_BITS == 4 else 255.0
    k_qcenter: tl.constexpr = 8.0 if K_BITS == 4 else 128.0
    k_qcenter_i: tl.constexpr = 8 if K_BITS == 4 else 128

    kq_base = K_q + h_kv * stride_kh
    vq_base = V_q + h_kv * stride_vh
    pm_base = Page_mid + h_kv * stride_pmh
    ph_base = Page_half + h_kv * stride_phh
    vml_base = V_min_lo + h_kv * stride_vmh
    vsl_base = V_scale_lo + h_kv * stride_vsh
    vmh_base = V_min_hi + h_kv * stride_vmh
    vsh_base = V_scale_hi + h_kv * stride_vsh
    sk_ptr = Sink_k + slot * stride_sks + h_kv * stride_skh
    sv_ptr = Sink_v + slot * stride_svs + h_kv * stride_svh
    tk_ptr = Tail_k + slot * stride_tks + h_kv * stride_tkh
    tv_ptr = Tail_v + slot * stride_tvs + h_kv * stride_tvh
    bt_base = Block_table + slot * stride_bts
    t_base = Top_ids + bh * stride_th

    for idx in range(i_start, i_end):
        lp = tl.load(t_base + idx * stride_tk) if USE_TOPK else idx
        is_tail = lp >= num_full_pages
        is_sink = (lp == 0) if SINK_BF16 else False

        if is_tail | is_sink:
            k_src = tk_ptr if is_tail else sk_ptr
            v_src = tv_ptr if is_tail else sv_ptr
            st_kt = stride_tkt if is_tail else stride_skt
            st_kd = stride_tkd if is_tail else stride_skd
            st_vt = stride_tvt if is_tail else stride_svt
            st_vd = stride_tvd if is_tail else stride_svd

            if HEAD_DIM == 256:
                k_h = tl.load(k_src + offs_t[:, None] * st_kt + offs_h[None, :] * st_kd)
                qk = tl.dot(q_lo, tl.trans(k_h)).to(tl.float32)
                k_h = tl.load(k_src + offs_t[:, None] * st_kt + (offs_h[None, :] + (HEAD_DIM // 2)) * st_kd)
                qk = (qk + tl.dot(q_hi, tl.trans(k_h)).to(tl.float32)) * qk_scale
                tok_pos = lp * PAGE_SIZE + offs_t
                qk = tl.where(tok_pos[None, :] < seq_len, qk, float("-inf"))

                m_curr = tl.max(qk, axis=1)
                m_new = tl.maximum(m_i, m_curr)
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.math.exp2(m_i - m_safe)
                p_exp = tl.math.exp2(qk - m_safe[:, None])

                l_i = l_i * alpha + tl.sum(p_exp, axis=1)
                p_bf = p_exp.to(tl.bfloat16)
                v_h = tl.load(v_src + offs_t[:, None] * st_vt + offs_h[None, :] * st_vd)
                acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf, v_h).to(tl.float32)
                v_h = tl.load(v_src + offs_t[:, None] * st_vt + (offs_h[None, :] + (HEAD_DIM // 2)) * st_vd)
                acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf, v_h).to(tl.float32)
                m_i = m_new
            else:
                k_lo = tl.load(k_src + offs_t[:, None] * st_kt + offs_h[None, :] * st_kd)
                k_hi = tl.load(k_src + offs_t[:, None] * st_kt + (offs_h[None, :] + (HEAD_DIM // 2)) * st_kd)
                v_lo = tl.load(v_src + offs_t[:, None] * st_vt + offs_h[None, :] * st_vd)
                v_hi = tl.load(v_src + offs_t[:, None] * st_vt + (offs_h[None, :] + (HEAD_DIM // 2)) * st_vd)
                qk = (
                    tl.dot(q_lo, tl.trans(k_lo)).to(tl.float32)
                    + tl.dot(q_hi, tl.trans(k_hi)).to(tl.float32)
                ) * qk_scale
                tok_pos = lp * PAGE_SIZE + offs_t
                qk = tl.where(tok_pos[None, :] < seq_len, qk, float("-inf"))

                m_curr = tl.max(qk, axis=1)
                m_new = tl.maximum(m_i, m_curr)
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.math.exp2(m_i - m_safe)
                p_exp = tl.math.exp2(qk - m_safe[:, None])

                l_i = l_i * alpha + tl.sum(p_exp, axis=1)
                p_bf = p_exp.to(tl.bfloat16)
                acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf, v_lo).to(tl.float32)
                acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf, v_hi).to(tl.float32)
                m_i = m_new
        else:
            phys_p = tl.load(bt_base + lp * stride_btp)
            if HEAD_DIM == 256:
                m_h = tl.load(pm_base + phys_p * stride_pmp + offs_h * stride_pmd).to(tl.float32)
                h_h = tl.load(ph_base + phys_p * stride_php + offs_h * stride_phd).to(tl.float32)
                ksc = (2.0 * h_h) * (1.0 / k_qmax)
                q_f = q_lo.to(tl.float32)
                offset = tl.sum(q_f * (m_h - h_h + k_qcenter * ksc)[None, :], axis=1)
                qs = q_f * ksc[None, :]
                qs_b = qs.to(tl.bfloat16)
                if K_BITS == 4:
                    pk = tl.load(kq_base + phys_p * stride_kp + offs_t[:, None] * stride_kt + offs_h[None, :] * stride_kd)
                    kq_h = ((pk & 0x0F).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                else:
                    kq_h = (tl.load(kq_base + phys_p * stride_kp + offs_t[:, None] * stride_kt + offs_h[None, :] * stride_kd).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                dots = tl.dot(qs_b, tl.trans(kq_h)).to(tl.float32)
                if OZAKI_Q:
                    dots += tl.dot((qs - qs_b.to(tl.float32)).to(tl.bfloat16), tl.trans(kq_h)).to(tl.float32)

                m_h = tl.load(pm_base + phys_p * stride_pmp + (offs_h + (HEAD_DIM // 2)) * stride_pmd).to(tl.float32)
                h_h = tl.load(ph_base + phys_p * stride_php + (offs_h + (HEAD_DIM // 2)) * stride_phd).to(tl.float32)
                ksc = (2.0 * h_h) * (1.0 / k_qmax)
                q_f = q_hi.to(tl.float32)
                offset += tl.sum(q_f * (m_h - h_h + k_qcenter * ksc)[None, :], axis=1)
                qs = q_f * ksc[None, :]
                qs_b = qs.to(tl.bfloat16)
                if K_BITS == 4:
                    kq_h = (((pk >> 4) & 0x0F).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                else:
                    kq_h = (tl.load(kq_base + phys_p * stride_kp + offs_t[:, None] * stride_kt + (offs_h[None, :] + (HEAD_DIM // 2)) * stride_kd).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                dots += tl.dot(qs_b, tl.trans(kq_h)).to(tl.float32)
                if OZAKI_Q:
                    dots += tl.dot((qs - qs_b.to(tl.float32)).to(tl.bfloat16), tl.trans(kq_h)).to(tl.float32)
                qk = (dots + offset[:, None]) * qk_scale
            else:
                m_lo = tl.load(pm_base + phys_p * stride_pmp + offs_h * stride_pmd).to(tl.float32)
                h_lo = tl.load(ph_base + phys_p * stride_php + offs_h * stride_phd).to(tl.float32)
                m_hi = tl.load(pm_base + phys_p * stride_pmp + (offs_h + (HEAD_DIM // 2)) * stride_pmd).to(tl.float32)
                h_hi = tl.load(ph_base + phys_p * stride_php + (offs_h + (HEAD_DIM // 2)) * stride_phd).to(tl.float32)

                ksc_lo = (2.0 * h_lo) * (1.0 / k_qmax)
                ksc_hi = (2.0 * h_hi) * (1.0 / k_qmax)
                q_lo_f = q_lo.to(tl.float32)
                q_hi_f = q_hi.to(tl.float32)
                offset = (
                    tl.sum(q_lo_f * (m_lo - h_lo + k_qcenter * ksc_lo)[None, :], axis=1)
                    + tl.sum(q_hi_f * (m_hi - h_hi + k_qcenter * ksc_hi)[None, :], axis=1)
                )
                qs_lo = q_lo_f * ksc_lo[None, :]
                qs_hi = q_hi_f * ksc_hi[None, :]
                q_lo_s = qs_lo.to(tl.bfloat16)
                q_hi_s = qs_hi.to(tl.bfloat16)
                if K_BITS == 4:
                    pk = tl.load(kq_base + phys_p * stride_kp + offs_t[:, None] * stride_kt + offs_h[None, :] * stride_kd)
                    kq_lo = ((pk & 0x0F).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                    kq_hi = (((pk >> 4) & 0x0F).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                else:
                    kq_lo = (tl.load(kq_base + phys_p * stride_kp + offs_t[:, None] * stride_kt + offs_h[None, :] * stride_kd).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                    kq_hi = (tl.load(kq_base + phys_p * stride_kp + offs_t[:, None] * stride_kt + (offs_h[None, :] + (HEAD_DIM // 2)) * stride_kd).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                dots = tl.dot(q_lo_s, tl.trans(kq_lo)).to(tl.float32) + tl.dot(q_hi_s, tl.trans(kq_hi)).to(tl.float32)
                if OZAKI_Q:
                    q_lo_r = (qs_lo - q_lo_s.to(tl.float32)).to(tl.bfloat16)
                    q_hi_r = (qs_hi - q_hi_s.to(tl.float32)).to(tl.bfloat16)
                    dots += tl.dot(q_lo_r, tl.trans(kq_lo)).to(tl.float32) + tl.dot(q_hi_r, tl.trans(kq_hi)).to(tl.float32)
                qk = (dots + offset[:, None]) * qk_scale

            m_curr = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_curr)
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.math.exp2(m_i - m_safe)
            p_exp = tl.math.exp2(qk - m_safe[:, None])

            l_i = l_i * alpha + tl.sum(p_exp, axis=1)

            if HEAD_DIM == 256:
                pv = tl.load(vq_base + phys_p * stride_vp + offs_t[:, None] * stride_vt + offs_h[None, :] * stride_vd)
                vmin_h = tl.load(vml_base + phys_p * stride_vmp + offs_t * stride_vmt).to(tl.float32)
                vsc_h = tl.load(vsl_base + phys_p * stride_vsp + offs_t * stride_vst).to(tl.float32)
                pb_h = tl.sum(p_exp * vmin_h[None, :], axis=1)
                ps_h = (p_exp * vsc_h[None, :]).to(tl.bfloat16)
                acc_lo = acc_lo * alpha[:, None] + tl.dot(ps_h, (pv & 0x0F).to(tl.bfloat16)).to(tl.float32) + pb_h[:, None]
                if V_GROUP64:
                    vmin_h = tl.load(vmh_base + phys_p * stride_vmp + offs_t * stride_vmt).to(tl.float32)
                    vsc_h = tl.load(vsh_base + phys_p * stride_vsp + offs_t * stride_vst).to(tl.float32)
                    pb_h = tl.sum(p_exp * vmin_h[None, :], axis=1)
                    ps_h = (p_exp * vsc_h[None, :]).to(tl.bfloat16)
                acc_hi = acc_hi * alpha[:, None] + tl.dot(ps_h, ((pv >> 4) & 0x0F).to(tl.bfloat16)).to(tl.float32) + pb_h[:, None]
            else:
                vmin_l = tl.load(vml_base + phys_p * stride_vmp + offs_t * stride_vmt).to(tl.float32)
                vsc_l = tl.load(vsl_base + phys_p * stride_vsp + offs_t * stride_vst).to(tl.float32)
                pb_lo = tl.sum(p_exp * vmin_l[None, :], axis=1)
                ps_lo = (p_exp * vsc_l[None, :]).to(tl.bfloat16)

                if V_GROUP64:
                    vmin_h = tl.load(vmh_base + phys_p * stride_vmp + offs_t * stride_vmt).to(tl.float32)
                    vsc_h = tl.load(vsh_base + phys_p * stride_vsp + offs_t * stride_vst).to(tl.float32)
                    pb_hi = tl.sum(p_exp * vmin_h[None, :], axis=1)
                    ps_hi = (p_exp * vsc_h[None, :]).to(tl.bfloat16)
                else:
                    pb_hi = pb_lo
                    ps_hi = ps_lo

                pv = tl.load(vq_base + phys_p * stride_vp + offs_t[:, None] * stride_vt + offs_h[None, :] * stride_vd)
                vq_lo = (pv & 0x0F).to(tl.bfloat16)
                vq_hi = ((pv >> 4) & 0x0F).to(tl.bfloat16)

                acc_lo = acc_lo * alpha[:, None] + tl.dot(ps_lo, vq_lo).to(tl.float32) + pb_lo[:, None]
                acc_hi = acc_hi * alpha[:, None] + tl.dot(ps_hi, vq_hi).to(tl.float32) + pb_hi[:, None]
            m_i = m_new

    tl.store(Mid_m + bh * stride_mmh + split_id * stride_mms + offs_g * stride_mmg, m_i, mask=mask_g)
    tl.store(Mid_l + bh * stride_mlh + split_id * stride_mls + offs_g * stride_mlg, l_i, mask=mask_g)
    mo_base = Mid_o + bh * stride_moh + split_id * stride_mos + offs_g[:, None] * stride_mog
    tl.store(mo_base + offs_h[None, :] * stride_mod, acc_lo, mask=mask_g[:, None])
    tl.store(mo_base + (offs_h[None, :] + (HEAD_DIM // 2)) * stride_mod, acc_hi, mask=mask_g[:, None])


# ---------------------------------------------------------------------------
# 9. Fused Ragged Append to BF16 Tail (+ Lossless Sink Page 0) with NaN Guard
# ---------------------------------------------------------------------------
@triton.jit
def ragged_append_bf16_sink_tail_kernel(
    K_step, V_step,
    Sink_k, Sink_v,
    Tail_k, Tail_v,
    Active_slots, Seq_lens_pre,
    stride_ksb, stride_ksh, stride_ksd,
    stride_vsb, stride_vsh, stride_vsd,
    stride_sks, stride_skh, stride_skt, stride_skd,
    stride_svs, stride_svh, stride_svt, stride_svd,
    stride_tks, stride_tkh, stride_tkt, stride_tkd,
    stride_tvs, stride_tvh, stride_tvt, stride_tvd,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SINK_BF16: tl.constexpr,
):
    b = tl.program_id(0)
    h_kv = tl.program_id(1)
    slot = tl.load(Active_slots + b)
    pos = tl.load(Seq_lens_pre + b)
    lp = pos // PAGE_SIZE
    off = pos % PAGE_SIZE

    offs_d = tl.arange(0, HEAD_DIM)
    k1 = tl.load(K_step + b * stride_ksb + h_kv * stride_ksh + offs_d * stride_ksd)
    v1 = tl.load(V_step + b * stride_vsb + h_kv * stride_vsh + offs_d * stride_vsd)

    tk_base = Tail_k + slot * stride_tks + h_kv * stride_tkh
    tv_base = Tail_v + slot * stride_tvs + h_kv * stride_tvh
    if off == 0:
        offs_t = tl.arange(0, PAGE_SIZE)
        z = tl.zeros([PAGE_SIZE, HEAD_DIM], dtype=tl.bfloat16)
        tl.store(tk_base + offs_t[:, None] * stride_tkt + offs_d[None, :] * stride_tkd, z)
        tl.store(tv_base + offs_t[:, None] * stride_tvt + offs_d[None, :] * stride_tvd, z)
        if SINK_BF16:
            if lp == 0:
                sk_base = Sink_k + slot * stride_sks + h_kv * stride_skh
                sv_base = Sink_v + slot * stride_svs + h_kv * stride_svh
                tl.store(sk_base + offs_t[:, None] * stride_skt + offs_d[None, :] * stride_skd, z)
                tl.store(sv_base + offs_t[:, None] * stride_svt + offs_d[None, :] * stride_svd, z)

    tl.store(tk_base + off * stride_tkt + offs_d * stride_tkd, k1)
    tl.store(tv_base + off * stride_tvt + offs_d * stride_tvd, v1)
    if SINK_BF16:
        if lp == 0:
            sk_base = Sink_k + slot * stride_sks + h_kv * stride_skh
            sv_base = Sink_v + slot * stride_svs + h_kv * stride_svh
            tl.store(sk_base + off * stride_skt + offs_d * stride_skd, k1)
            tl.store(sv_base + off * stride_svt + offs_d * stride_svd, v1)


# ---------------------------------------------------------------------------
# 10. Quantized Block-Table Causal Chunk-Prefill Stage 1 (CoW Suffix / Chunked Prefill)
# ---------------------------------------------------------------------------
@triton.jit
def dualuse_v4_block_table_causal_chunk_stage1(
    Q, K_q, V_q,
    Page_mid, Page_half,
    V_min_lo, V_scale_lo,
    V_min_hi, V_scale_hi,
    Sink_k, Sink_v,
    Tail_k, Tail_v,
    Block_table,
    Mid_m, Mid_l, Mid_o,
    slot, total_len, tile_pos_start, sm_scale,
    stride_qh, stride_qd,
    stride_kp, stride_kh, stride_kt, stride_kd,
    stride_vp, stride_vh, stride_vt, stride_vd,
    stride_pmp, stride_pmh, stride_pmd,
    stride_php, stride_phh, stride_phd,
    stride_vmp, stride_vmh, stride_vmt,
    stride_vsp, stride_vsh, stride_vst,
    stride_sks, stride_skh, stride_skt, stride_skd,
    stride_svs, stride_svh, stride_svt, stride_svd,
    stride_tks, stride_tkh, stride_tkt, stride_tkd,
    stride_tvs, stride_tvh, stride_tvt, stride_tvd,
    stride_bts, stride_btp,
    stride_mmh, stride_mms, stride_mmg,
    stride_mlh, stride_mls, stride_mlg,
    stride_moh, stride_mos, stride_mog, stride_mod,
    H_KV: tl.constexpr,
    G: tl.constexpr,
    BLOCK_G: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    K_BITS: tl.constexpr,
    SINK_BF16: tl.constexpr,
    V_GROUP64: tl.constexpr,
    OZAKI_Q: tl.constexpr = False,
):
    bh = tl.program_id(0)
    split_id = tl.program_id(1)
    m_local = bh // H_KV
    h_kv = bh % H_KV

    q_valid_len = tile_pos_start + m_local + 1
    q_num_pages = (q_valid_len + PAGE_SIZE - 1) // PAGE_SIZE
    num_full_pages = total_len // PAGE_SIZE

    offs_g = tl.arange(0, BLOCK_G)
    offs_h = tl.arange(0, HEAD_DIM // 2)
    offs_t = tl.arange(0, PAGE_SIZE)
    mask_g = offs_g < G

    q_base = Q + (bh * G + offs_g[:, None]) * stride_qh
    q_lo = tl.load(q_base + offs_h[None, :] * stride_qd, mask=mask_g[:, None], other=0.0)
    q_hi = tl.load(q_base + (offs_h[None, :] + (HEAD_DIM // 2)) * stride_qd, mask=mask_g[:, None], other=0.0)

    items_per_split = tl.cdiv(q_num_pages, NUM_SPLITS)
    i_start = split_id * items_per_split
    i_end = tl.minimum(i_start + items_per_split, q_num_pages)

    m_i = tl.full([BLOCK_G], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc_lo = tl.zeros([BLOCK_G, HEAD_DIM // 2], dtype=tl.float32)
    acc_hi = tl.zeros([BLOCK_G, HEAD_DIM // 2], dtype=tl.float32)

    qk_scale = sm_scale * 1.4426950408889634
    k_qmax: tl.constexpr = 15.0 if K_BITS == 4 else 255.0
    k_qcenter: tl.constexpr = 8.0 if K_BITS == 4 else 128.0
    k_qcenter_i: tl.constexpr = 8 if K_BITS == 4 else 128

    kq_base = K_q + h_kv * stride_kh
    vq_base = V_q + h_kv * stride_vh
    pm_base = Page_mid + h_kv * stride_pmh
    ph_base = Page_half + h_kv * stride_phh
    vml_base = V_min_lo + h_kv * stride_vmh
    vsl_base = V_scale_lo + h_kv * stride_vsh
    vmh_base = V_min_hi + h_kv * stride_vmh
    vsh_base = V_scale_hi + h_kv * stride_vsh
    sk_ptr = Sink_k + slot * stride_sks + h_kv * stride_skh
    sv_ptr = Sink_v + slot * stride_svs + h_kv * stride_svh
    tk_ptr = Tail_k + slot * stride_tks + h_kv * stride_tkh
    tv_ptr = Tail_v + slot * stride_tvs + h_kv * stride_tvh
    bt_base = Block_table + slot * stride_bts

    for lp in range(i_start, i_end):
        is_tail = lp >= num_full_pages
        is_sink = (lp == 0) if SINK_BF16 else False
        tok_pos = lp * PAGE_SIZE + offs_t

        if is_tail | is_sink:
            k_src = tk_ptr if is_tail else sk_ptr
            v_src = tv_ptr if is_tail else sv_ptr
            st_kt = stride_tkt if is_tail else stride_skt
            st_kd = stride_tkd if is_tail else stride_skd
            st_vt = stride_tvt if is_tail else stride_svt
            st_vd = stride_tvd if is_tail else stride_svd

            if HEAD_DIM == 256:
                k_h = tl.load(k_src + offs_t[:, None] * st_kt + offs_h[None, :] * st_kd)
                qk = tl.dot(q_lo, tl.trans(k_h)).to(tl.float32)
                k_h = tl.load(k_src + offs_t[:, None] * st_kt + (offs_h[None, :] + (HEAD_DIM // 2)) * st_kd)
                qk = (qk + tl.dot(q_hi, tl.trans(k_h)).to(tl.float32)) * qk_scale
                qk = tl.where(tok_pos[None, :] < q_valid_len, qk, float("-inf"))

                m_curr = tl.max(qk, axis=1)
                m_new = tl.maximum(m_i, m_curr)
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.math.exp2(m_i - m_safe)
                p_exp = tl.math.exp2(qk - m_safe[:, None])

                l_i = l_i * alpha + tl.sum(p_exp, axis=1)
                p_bf = p_exp.to(tl.bfloat16)
                v_h = tl.load(v_src + offs_t[:, None] * st_vt + offs_h[None, :] * st_vd)
                acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf, v_h).to(tl.float32)
                v_h = tl.load(v_src + offs_t[:, None] * st_vt + (offs_h[None, :] + (HEAD_DIM // 2)) * st_vd)
                acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf, v_h).to(tl.float32)
                m_i = m_new
            else:
                k_lo = tl.load(k_src + offs_t[:, None] * st_kt + offs_h[None, :] * st_kd)
                k_hi = tl.load(k_src + offs_t[:, None] * st_kt + (offs_h[None, :] + (HEAD_DIM // 2)) * st_kd)
                v_lo = tl.load(v_src + offs_t[:, None] * st_vt + offs_h[None, :] * st_vd)
                v_hi = tl.load(v_src + offs_t[:, None] * st_vt + (offs_h[None, :] + (HEAD_DIM // 2)) * st_vd)
                qk = (
                    tl.dot(q_lo, tl.trans(k_lo)).to(tl.float32)
                    + tl.dot(q_hi, tl.trans(k_hi)).to(tl.float32)
                ) * qk_scale
                qk = tl.where(tok_pos[None, :] < q_valid_len, qk, float("-inf"))

                m_curr = tl.max(qk, axis=1)
                m_new = tl.maximum(m_i, m_curr)
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.math.exp2(m_i - m_safe)
                p_exp = tl.math.exp2(qk - m_safe[:, None])

                l_i = l_i * alpha + tl.sum(p_exp, axis=1)
                p_bf = p_exp.to(tl.bfloat16)
                acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf, v_lo).to(tl.float32)
                acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf, v_hi).to(tl.float32)
                m_i = m_new
        else:
            phys_p = tl.load(bt_base + lp * stride_btp)
            if HEAD_DIM == 256:
                m_h = tl.load(pm_base + phys_p * stride_pmp + offs_h * stride_pmd).to(tl.float32)
                h_h = tl.load(ph_base + phys_p * stride_php + offs_h * stride_phd).to(tl.float32)
                ksc = (2.0 * h_h) * (1.0 / k_qmax)
                q_f = q_lo.to(tl.float32)
                offset = tl.sum(q_f * (m_h - h_h + k_qcenter * ksc)[None, :], axis=1)
                qs = q_f * ksc[None, :]
                qs_b = qs.to(tl.bfloat16)
                if K_BITS == 4:
                    pk = tl.load(kq_base + phys_p * stride_kp + offs_t[:, None] * stride_kt + offs_h[None, :] * stride_kd)
                    kq_h = ((pk & 0x0F).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                else:
                    kq_h = (tl.load(kq_base + phys_p * stride_kp + offs_t[:, None] * stride_kt + offs_h[None, :] * stride_kd).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                dots = tl.dot(qs_b, tl.trans(kq_h)).to(tl.float32)
                if OZAKI_Q:
                    dots += tl.dot((qs - qs_b.to(tl.float32)).to(tl.bfloat16), tl.trans(kq_h)).to(tl.float32)

                m_h = tl.load(pm_base + phys_p * stride_pmp + (offs_h + (HEAD_DIM // 2)) * stride_pmd).to(tl.float32)
                h_h = tl.load(ph_base + phys_p * stride_php + (offs_h + (HEAD_DIM // 2)) * stride_phd).to(tl.float32)
                ksc = (2.0 * h_h) * (1.0 / k_qmax)
                q_f = q_hi.to(tl.float32)
                offset += tl.sum(q_f * (m_h - h_h + k_qcenter * ksc)[None, :], axis=1)
                qs = q_f * ksc[None, :]
                qs_b = qs.to(tl.bfloat16)
                if K_BITS == 4:
                    kq_h = (((pk >> 4) & 0x0F).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                else:
                    kq_h = (tl.load(kq_base + phys_p * stride_kp + offs_t[:, None] * stride_kt + (offs_h[None, :] + (HEAD_DIM // 2)) * stride_kd).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                dots += tl.dot(qs_b, tl.trans(kq_h)).to(tl.float32)
                if OZAKI_Q:
                    dots += tl.dot((qs - qs_b.to(tl.float32)).to(tl.bfloat16), tl.trans(kq_h)).to(tl.float32)
                qk = (dots + offset[:, None]) * qk_scale
            else:
                m_lo = tl.load(pm_base + phys_p * stride_pmp + offs_h * stride_pmd).to(tl.float32)
                h_lo = tl.load(ph_base + phys_p * stride_php + offs_h * stride_phd).to(tl.float32)
                m_hi = tl.load(pm_base + phys_p * stride_pmp + (offs_h + (HEAD_DIM // 2)) * stride_pmd).to(tl.float32)
                h_hi = tl.load(ph_base + phys_p * stride_php + (offs_h + (HEAD_DIM // 2)) * stride_phd).to(tl.float32)

                ksc_lo = (2.0 * h_lo) * (1.0 / k_qmax)
                ksc_hi = (2.0 * h_hi) * (1.0 / k_qmax)
                q_lo_f = q_lo.to(tl.float32)
                q_hi_f = q_hi.to(tl.float32)
                offset = (
                    tl.sum(q_lo_f * (m_lo - h_lo + k_qcenter * ksc_lo)[None, :], axis=1)
                    + tl.sum(q_hi_f * (m_hi - h_hi + k_qcenter * ksc_hi)[None, :], axis=1)
                )
                qs_lo = q_lo_f * ksc_lo[None, :]
                qs_hi = q_hi_f * ksc_hi[None, :]
                q_lo_s = qs_lo.to(tl.bfloat16)
                q_hi_s = qs_hi.to(tl.bfloat16)
                if K_BITS == 4:
                    pk = tl.load(kq_base + phys_p * stride_kp + offs_t[:, None] * stride_kt + offs_h[None, :] * stride_kd)
                    kq_lo = ((pk & 0x0F).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                    kq_hi = (((pk >> 4) & 0x0F).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                else:
                    kq_lo = (tl.load(kq_base + phys_p * stride_kp + offs_t[:, None] * stride_kt + offs_h[None, :] * stride_kd).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                    kq_hi = (tl.load(kq_base + phys_p * stride_kp + offs_t[:, None] * stride_kt + (offs_h[None, :] + (HEAD_DIM // 2)) * stride_kd).to(tl.int32) - k_qcenter_i).to(tl.bfloat16)
                dots = tl.dot(q_lo_s, tl.trans(kq_lo)).to(tl.float32) + tl.dot(q_hi_s, tl.trans(kq_hi)).to(tl.float32)
                if OZAKI_Q:
                    q_lo_r = (qs_lo - q_lo_s.to(tl.float32)).to(tl.bfloat16)
                    q_hi_r = (qs_hi - q_hi_s.to(tl.float32)).to(tl.bfloat16)
                    dots += tl.dot(q_lo_r, tl.trans(kq_lo)).to(tl.float32) + tl.dot(q_hi_r, tl.trans(kq_hi)).to(tl.float32)
                qk = (dots + offset[:, None]) * qk_scale
            qk = tl.where(tok_pos[None, :] < q_valid_len, qk, float("-inf"))

            m_curr = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_curr)
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.math.exp2(m_i - m_safe)
            p_exp = tl.math.exp2(qk - m_safe[:, None])

            l_i = l_i * alpha + tl.sum(p_exp, axis=1)

            if HEAD_DIM == 256:
                pv = tl.load(vq_base + phys_p * stride_vp + offs_t[:, None] * stride_vt + offs_h[None, :] * stride_vd)
                vmin_h = tl.load(vml_base + phys_p * stride_vmp + offs_t * stride_vmt).to(tl.float32)
                vsc_h = tl.load(vsl_base + phys_p * stride_vsp + offs_t * stride_vst).to(tl.float32)
                pb_h = tl.sum(p_exp * vmin_h[None, :], axis=1)
                ps_h = (p_exp * vsc_h[None, :]).to(tl.bfloat16)
                acc_lo = acc_lo * alpha[:, None] + tl.dot(ps_h, (pv & 0x0F).to(tl.bfloat16)).to(tl.float32) + pb_h[:, None]
                if V_GROUP64:
                    vmin_h = tl.load(vmh_base + phys_p * stride_vmp + offs_t * stride_vmt).to(tl.float32)
                    vsc_h = tl.load(vsh_base + phys_p * stride_vsp + offs_t * stride_vst).to(tl.float32)
                    pb_h = tl.sum(p_exp * vmin_h[None, :], axis=1)
                    ps_h = (p_exp * vsc_h[None, :]).to(tl.bfloat16)
                acc_hi = acc_hi * alpha[:, None] + tl.dot(ps_h, ((pv >> 4) & 0x0F).to(tl.bfloat16)).to(tl.float32) + pb_h[:, None]
            else:
                vmin_l = tl.load(vml_base + phys_p * stride_vmp + offs_t * stride_vmt).to(tl.float32)
                vsc_l = tl.load(vsl_base + phys_p * stride_vsp + offs_t * stride_vst).to(tl.float32)
                pb_lo = tl.sum(p_exp * vmin_l[None, :], axis=1)
                ps_lo = (p_exp * vsc_l[None, :]).to(tl.bfloat16)

                if V_GROUP64:
                    vmin_h = tl.load(vmh_base + phys_p * stride_vmp + offs_t * stride_vmt).to(tl.float32)
                    vsc_h = tl.load(vsh_base + phys_p * stride_vsp + offs_t * stride_vst).to(tl.float32)
                    pb_hi = tl.sum(p_exp * vmin_h[None, :], axis=1)
                    ps_hi = (p_exp * vsc_h[None, :]).to(tl.bfloat16)
                else:
                    pb_hi = pb_lo
                    ps_hi = ps_lo

                pv = tl.load(vq_base + phys_p * stride_vp + offs_t[:, None] * stride_vt + offs_h[None, :] * stride_vd)
                vq_lo = (pv & 0x0F).to(tl.bfloat16)
                vq_hi = ((pv >> 4) & 0x0F).to(tl.bfloat16)

                acc_lo = acc_lo * alpha[:, None] + tl.dot(ps_lo, vq_lo).to(tl.float32) + pb_lo[:, None]
                acc_hi = acc_hi * alpha[:, None] + tl.dot(ps_hi, vq_hi).to(tl.float32) + pb_hi[:, None]
            m_i = m_new

    tl.store(Mid_m + bh * stride_mmh + split_id * stride_mms + offs_g * stride_mmg, m_i, mask=mask_g)
    tl.store(Mid_l + bh * stride_mlh + split_id * stride_mls + offs_g * stride_mlg, l_i, mask=mask_g)
    mo_base = Mid_o + bh * stride_moh + split_id * stride_mos + offs_g[:, None] * stride_mog
    tl.store(mo_base + offs_h[None, :] * stride_mod, acc_lo, mask=mask_g[:, None])
    tl.store(mo_base + (offs_h[None, :] + (HEAD_DIM // 2)) * stride_mod, acc_hi, mask=mask_g[:, None])
