/*
 * GB10 DualUse-BBox generalized warp-per-g CUDA kernels for head_dim in {128, 256}
 * and arbitrary GQA group size G >= 1 (runtime G, chunked by 8 warps/CTA when G > 8).
 *
 * Micro-architectural design (NVIDIA GB10, sm_121, 227.3 GB/s measured DRAM ceiling):
 *   1) Separate lightweight `sink_tail` kernel writes slot `NS` -> minimal I-cache footprint.
 *   2) 1 warp per query head g (ZERO __syncthreads(), ZERO shared mem in decode stage-1).
 *   3) Fast path (OZAKI_Q=false, K_BITS=4): 16 lanes/token (2 tokens/wave),
 *      FP16 `half2` (10-bit mantissa) with exact 0x6400 (1024.0h) PRMT+HSUB2+HFMA2 unpack;
 *      pure FP32 V accumulation with zero V shuffles inside the token loop.
 *   4) Exact path (OZAKI_Q=true or K_BITS=8): 32 lanes/token pure FP32 fmaf.
 *   5) Zero-sync CUDA-Graph-safe OZAKI_Q auto-switch (`ozaki_q == 2`):
 *      seal/extend atomically sets `*ozaki_flag |= 1` when `half > ozaki_thresh`;
 *      decode launches fast_k4 (skip if flag!=0) + exact (only if flag!=0) back-to-back.
 */
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

// Exact nibble [0..15] pair -> __half2 via 1024.0h (0x6400, ULP=1.0) trick. Zero I2FP!
__device__ __forceinline__ __half2 u16_lo_to_half2(uint32_t x_masked_0f) {
    uint32_t p = __byte_perm(x_masked_0f, 0x00006464u, 0x5140u);
    __half2 h = *reinterpret_cast<const __half2*>(&p);
    return __hsub2(h, __float2half2_rn(1024.0f));
}

// =====================================================================
// Kernel 0: Lossless BF16 Sink page 0 + Hot Tail page -> Mid[:, NS, :]
// =====================================================================
template <int D_FULL, int PS>
__device__ __forceinline__ void accum_bf16_page(
    const __nv_bfloat16* __restrict__ K_page,
    const __nv_bfloat16* __restrict__ V_page,
    int valid_toks,
    const float* q_lo,
    const float* q_hi,
    int d0, int lane,
    float& m_i, float& l_i,
    float* acc_lo,
    float* acc_hi
) {
    constexpr int D_HALF = D_FULL / 2;
    constexpr int ELEMS = D_FULL / 64; // 2 for D=128, 4 for D=256
    if (valid_toks <= 0) return;

    float my_qk = -INFINITY;
    for (int tok = 0; tok < valid_toks; ++tok) {
        const __nv_bfloat16* kp = K_page + tok * D_FULL;
        float dot = 0.0f;
        if constexpr (D_FULL == 256) {
            uint2 kl2 = *reinterpret_cast<const uint2*>(kp + d0);
            uint2 kh2 = *reinterpret_cast<const uint2*>(kp + D_HALF + d0);
            const __nv_bfloat162* klb = reinterpret_cast<const __nv_bfloat162*>(&kl2);
            const __nv_bfloat162* khb = reinterpret_cast<const __nv_bfloat162*>(&kh2);
            float2 fl0 = __bfloat1622float2(klb[0]), fl1 = __bfloat1622float2(klb[1]);
            float2 fh0 = __bfloat1622float2(khb[0]), fh1 = __bfloat1622float2(khb[1]);
            dot = fmaf(q_lo[0], fl0.x, dot); dot = fmaf(q_lo[1], fl0.y, dot);
            dot = fmaf(q_lo[2], fl1.x, dot); dot = fmaf(q_lo[3], fl1.y, dot);
            dot = fmaf(q_hi[0], fh0.x, dot); dot = fmaf(q_hi[1], fh0.y, dot);
            dot = fmaf(q_hi[2], fh1.x, dot); dot = fmaf(q_hi[3], fh1.y, dot);
        } else {
            float2 fl0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kp + d0));
            float2 fh0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kp + D_HALF + d0));
            dot = fmaf(q_lo[0], fl0.x, dot); dot = fmaf(q_lo[1], fl0.y, dot);
            dot = fmaf(q_hi[0], fh0.x, dot); dot = fmaf(q_hi[1], fh0.y, dot);
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, mask);
        if (lane == tok) my_qk = dot;
    }

    float m_cur = my_qk;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) m_cur = fmaxf(m_cur, __shfl_xor_sync(0xffffffff, m_cur, mask));
    if (m_cur == -INFINITY) return;

    float m_new = fmaxf(m_i, m_cur);
    float al = (m_i == -INFINITY) ? 0.0f : exp2f(m_i - m_new);
    float e = (my_qk == -INFINITY) ? 0.0f : exp2f(my_qk - m_new);
    float ls = e;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) ls += __shfl_xor_sync(0xffffffff, ls, mask);
    m_i = m_new;
    l_i = l_i * al + ls;
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) { acc_lo[i] *= al; acc_hi[i] *= al; }

    for (int tok = 0; tok < valid_toks; ++tok) {
        float p_w = __shfl_sync(0xffffffff, e, tok);
        if (p_w > 0.0f) {
            const __nv_bfloat16* vp = V_page + tok * D_FULL;
            if constexpr (D_FULL == 256) {
                uint2 vl2 = *reinterpret_cast<const uint2*>(vp + d0);
                uint2 vh2 = *reinterpret_cast<const uint2*>(vp + D_HALF + d0);
                const __nv_bfloat162* vlb = reinterpret_cast<const __nv_bfloat162*>(&vl2);
                const __nv_bfloat162* vhb = reinterpret_cast<const __nv_bfloat162*>(&vh2);
                float2 fl0 = __bfloat1622float2(vlb[0]), fl1 = __bfloat1622float2(vlb[1]);
                float2 fh0 = __bfloat1622float2(vhb[0]), fh1 = __bfloat1622float2(vhb[1]);
                acc_lo[0] = fmaf(p_w, fl0.x, acc_lo[0]); acc_lo[1] = fmaf(p_w, fl0.y, acc_lo[1]);
                acc_lo[2] = fmaf(p_w, fl1.x, acc_lo[2]); acc_lo[3] = fmaf(p_w, fl1.y, acc_lo[3]);
                acc_hi[0] = fmaf(p_w, fh0.x, acc_hi[0]); acc_hi[1] = fmaf(p_w, fh0.y, acc_hi[1]);
                acc_hi[2] = fmaf(p_w, fh1.x, acc_hi[2]); acc_hi[3] = fmaf(p_w, fh1.y, acc_hi[3]);
            } else {
                float2 fl0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp + d0));
                float2 fh0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp + D_HALF + d0));
                acc_lo[0] = fmaf(p_w, fl0.x, acc_lo[0]); acc_lo[1] = fmaf(p_w, fl0.y, acc_lo[1]);
                acc_hi[0] = fmaf(p_w, fh0.x, acc_hi[0]); acc_hi[1] = fmaf(p_w, fh0.y, acc_hi[1]);
            }
        }
    }
}

template <int D_FULL, int PS>
__global__ void dualuse_wpg_sink_tail_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ Sink_k,
    const __nv_bfloat16* __restrict__ Sink_v,
    const __nv_bfloat16* __restrict__ Tail_k,
    const __nv_bfloat16* __restrict__ Tail_v,
    const int32_t* __restrict__ Active_slots,
    const int32_t* __restrict__ Seq_lens,
    float* __restrict__ Mid_m,
    float* __restrict__ Mid_l,
    float* __restrict__ Mid_o,
    int H_kv, int G, int g_off, int NS, int ns_stride, float sm_scale_log2
) {
    constexpr int D_HALF = D_FULL / 2;
    constexpr int ELEMS = D_FULL / 64; // 2 or 4

    int bh = blockIdx.x;
    int b = bh / H_kv;
    int h_kv = bh % H_kv;
    int lane = threadIdx.x & 31;
    int g = g_off + (threadIdx.x >> 5);
    int slot = Active_slots[b];
    if (slot < 0) {
        if (lane == 0) {
            Mid_m[(bh * ns_stride + NS) * G + g] = -INFINITY;
            Mid_l[(bh * ns_stride + NS) * G + g] = 0.0f;
        }
        return;
    }
    int seq_len = Seq_lens[b];
    int num_full = seq_len / PS;
    int tail = seq_len - num_full * PS;

    int d0 = lane * ELEMS;
    const __nv_bfloat16* qp = Q + (bh * G + g) * D_FULL;
    float q_lo[ELEMS], q_hi[ELEMS];
    if constexpr (D_FULL == 256) {
        uint2 ql2 = *reinterpret_cast<const uint2*>(qp + d0);
        uint2 qh2 = *reinterpret_cast<const uint2*>(qp + D_HALF + d0);
        const __nv_bfloat162* ql_b = reinterpret_cast<const __nv_bfloat162*>(&ql2);
        const __nv_bfloat162* qh_b = reinterpret_cast<const __nv_bfloat162*>(&qh2);
        float2 fl0 = __bfloat1622float2(ql_b[0]), fl1 = __bfloat1622float2(ql_b[1]);
        float2 fh0 = __bfloat1622float2(qh_b[0]), fh1 = __bfloat1622float2(qh_b[1]);
        q_lo[0] = fl0.x * sm_scale_log2; q_lo[1] = fl0.y * sm_scale_log2;
        q_lo[2] = fl1.x * sm_scale_log2; q_lo[3] = fl1.y * sm_scale_log2;
        q_hi[0] = fh0.x * sm_scale_log2; q_hi[1] = fh0.y * sm_scale_log2;
        q_hi[2] = fh1.x * sm_scale_log2; q_hi[3] = fh1.y * sm_scale_log2;
    } else {
        float2 fl0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp + d0));
        float2 fh0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp + D_HALF + d0));
        q_lo[0] = fl0.x * sm_scale_log2; q_lo[1] = fl0.y * sm_scale_log2;
        q_hi[0] = fh0.x * sm_scale_log2; q_hi[1] = fh0.y * sm_scale_log2;
    }

    float m_i = -INFINITY, l_i = 0.0f;
    float acc_lo[ELEMS] = {0}, acc_hi[ELEMS] = {0};

    const size_t st_slot_stride = (size_t)H_kv * PS * D_FULL;
    int sink_valid = (num_full > 0) ? PS : tail;
    accum_bf16_page<D_FULL, PS>(
        Sink_k + (size_t)slot * st_slot_stride + (size_t)h_kv * PS * D_FULL,
        Sink_v + (size_t)slot * st_slot_stride + (size_t)h_kv * PS * D_FULL,
        sink_valid, q_lo, q_hi, d0, lane, m_i, l_i, acc_lo, acc_hi);
    if (num_full > 0 && tail > 0) {
        accum_bf16_page<D_FULL, PS>(
            Tail_k + (size_t)slot * st_slot_stride + (size_t)h_kv * PS * D_FULL,
            Tail_v + (size_t)slot * st_slot_stride + (size_t)h_kv * PS * D_FULL,
            tail, q_lo, q_hi, d0, lane, m_i, l_i, acc_lo, acc_hi);
    }

    if (lane == 0) {
        Mid_m[(bh * ns_stride + NS) * G + g] = m_i;
        Mid_l[(bh * ns_stride + NS) * G + g] = l_i;
    }
    float* op = Mid_o + ((bh * ns_stride + NS) * G + g) * D_FULL + d0;
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        op[i] = acc_lo[i];
        op[D_HALF + i] = acc_hi[i];
    }
}

// =====================================================================
// Kernel 1A: Fast Path K4V4 (16 lanes/token, FP16 half2 zero-I2FP QK, FP32 V)
// D=256: 8 dims/lane (uint2, 4 half2). D=128: 4 dims/lane (uint32_t, 2 half2).
// =====================================================================
template <int D_FULL, int PS, bool USE_TOPK>
__global__ void __launch_bounds__(256, 3)
dualuse_wpg_fast_k4_stage1(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ K_q,
    const uint8_t* __restrict__ V_q,
    const __nv_bfloat16* __restrict__ Page_mid,
    const __nv_bfloat16* __restrict__ Page_half,
    const __nv_bfloat16* __restrict__ V_min_lo,
    const __nv_bfloat16* __restrict__ V_scale_lo,
    const __nv_bfloat16* __restrict__ V_min_hi,
    const __nv_bfloat16* __restrict__ V_scale_hi,
    const int32_t* __restrict__ Active_slots,
    const int32_t* __restrict__ Seq_lens,
    const int32_t* __restrict__ Num_items,
    const int32_t* __restrict__ Block_table,
    const int32_t* __restrict__ Topk_idx,
    const int32_t* __restrict__ ozaki_flag,
    float* __restrict__ Mid_m,
    float* __restrict__ Mid_l,
    float* __restrict__ Mid_o,
    int bt_stride_s, int topk_stride_b, int H_kv, int G, int g_off,
    int NS, int ns_stride, float sm_scale_log2, int ozaki_mode
) {
    if (ozaki_mode == 1 && ozaki_flag != nullptr && *ozaki_flag != 0) return;

    constexpr int D_HALF = D_FULL / 2;
    constexpr int ELEMS = D_FULL / 32;      // 4 for D=128, 8 for D=256
    constexpr int PAIRS = ELEMS / 2;        // 2 for D=128, 4 for D=256
    constexpr float INV_15 = 1.0f / 15.0f;
    constexpr int WAVES = PS / 2;

    int bh = blockIdx.x;
    int split_id = blockIdx.y;
    int b = bh / H_kv;
    int h_kv = bh % H_kv;
    int lane = threadIdx.x & 31;
    int sub = lane & 15;
    int grp = lane >> 4;
    int g = g_off + (threadIdx.x >> 5);

    int slot = Active_slots[b];
    if (slot < 0) {
        if (lane == 0) {
            Mid_m[(bh * ns_stride + split_id) * G + g] = -INFINITY;
            Mid_l[(bh * ns_stride + split_id) * G + g] = 0.0f;
        }
        return;
    }
    int seq_len = Seq_lens[b];
    int num_full = seq_len / PS;

    int total_items = USE_TOPK ? Num_items[b] : ((num_full > 1) ? (num_full - 1) : 0);
    int per_s = (total_items + NS - 1) / NS;
    int i_start = split_id * per_s;
    int i_end = min(total_items, i_start + per_s);

    if (i_start >= i_end) {
        if (lane == 0) {
            Mid_m[(bh * ns_stride + split_id) * G + g] = -INFINITY;
            Mid_l[(bh * ns_stride + split_id) * G + g] = 0.0f;
        }
        return;
    }

    int d0 = sub * ELEMS;
    const __nv_bfloat16* qp = Q + (bh * G + g) * D_FULL;
    float q_lo[ELEMS], q_hi[ELEMS];
    #pragma unroll
    for (int i = 0; i < PAIRS; ++i) {
        float2 fl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp + d0 + i * 2));
        float2 fh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp + D_HALF + d0 + i * 2));
        q_lo[i * 2] = fl.x * sm_scale_log2; q_lo[i * 2 + 1] = fl.y * sm_scale_log2;
        q_hi[i * 2] = fh.x * sm_scale_log2; q_hi[i * 2 + 1] = fh.y * sm_scale_log2;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc_lo[ELEMS] = {0}, acc_hi[ELEMS] = {0};

    const int32_t* bt_row = Block_table + (size_t)slot * bt_stride_s;
    const int32_t* tk_row = USE_TOPK ? (Topk_idx + (size_t)bh * topk_stride_b) : nullptr;
    const size_t kq_page_stride = (size_t)H_kv * PS * D_HALF;
    const size_t pm_page_stride = (size_t)H_kv * D_FULL;
    const size_t vm_page_stride = (size_t)H_kv * PS;

    for (int idx = i_start; idx < i_end; ++idx) {
        int lp = USE_TOPK ? tk_row[idx] : (1 + idx);
        if constexpr (USE_TOPK) {
            if (lp <= 0 || lp >= num_full) continue;
        }
        int phys = bt_row[lp];
        const uint8_t* kqp = K_q + (size_t)phys * kq_page_stride + (size_t)h_kv * PS * D_HALF;
        const uint8_t* vqp = V_q + (size_t)phys * kq_page_stride + (size_t)h_kv * PS * D_HALF;
        const __nv_bfloat16* pmp = Page_mid + (size_t)phys * pm_page_stride + h_kv * D_FULL;
        const __nv_bfloat16* php = Page_half + (size_t)phys * pm_page_stride + h_kv * D_FULL;

        float q_off = 0.0f;
        __half2 ql_h2[PAIRS], qh_h2[PAIRS];
        #pragma unroll
        for (int i = 0; i < PAIRS; ++i) {
            float2 ml = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(pmp + d0 + i * 2));
            float2 hl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(php + d0 + i * 2));
            float2 mh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(pmp + D_HALF + d0 + i * 2));
            float2 hh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(php + D_HALF + d0 + i * 2));
            q_off = fmaf(q_lo[i * 2], ml.x - hl.x, q_off);
            q_off = fmaf(q_lo[i * 2 + 1], ml.y - hl.y, q_off);
            q_off = fmaf(q_hi[i * 2], mh.x - hh.x, q_off);
            q_off = fmaf(q_hi[i * 2 + 1], mh.y - hh.y, q_off);
            ql_h2[i] = __floats2half2_rn(q_lo[i * 2] * (2.f * hl.x * INV_15), q_lo[i * 2 + 1] * (2.f * hl.y * INV_15));
            qh_h2[i] = __floats2half2_rn(q_hi[i * 2] * (2.f * hh.x * INV_15), q_hi[i * 2 + 1] * (2.f * hh.y * INV_15));
        }

        float my_qk = -INFINITY;
        #pragma unroll
        for (int w = 0; w < WAVES; ++w) {
            int tok = w * 2 + grp;
            __half2 d2 = __float2half2_rn(0.0f);
            if constexpr (D_FULL == 256) {
                uint2 pk = *reinterpret_cast<const uint2*>(kqp + tok * D_HALF + d0);
                uint32_t plo0 = pk.x & 0x0F0F0F0Fu, phi0 = (pk.x >> 4) & 0x0F0F0F0Fu;
                uint32_t plo1 = pk.y & 0x0F0F0F0Fu, phi1 = (pk.y >> 4) & 0x0F0F0F0Fu;
                d2 = __hfma2(ql_h2[0], u16_lo_to_half2(plo0), d2);
                d2 = __hfma2(ql_h2[1], u16_lo_to_half2(plo0 >> 16), d2);
                d2 = __hfma2(ql_h2[2], u16_lo_to_half2(plo1), d2);
                d2 = __hfma2(ql_h2[3], u16_lo_to_half2(plo1 >> 16), d2);
                d2 = __hfma2(qh_h2[0], u16_lo_to_half2(phi0), d2);
                d2 = __hfma2(qh_h2[1], u16_lo_to_half2(phi0 >> 16), d2);
                d2 = __hfma2(qh_h2[2], u16_lo_to_half2(phi1), d2);
                d2 = __hfma2(qh_h2[3], u16_lo_to_half2(phi1 >> 16), d2);
            } else {
                uint32_t pk = *reinterpret_cast<const uint32_t*>(kqp + tok * D_HALF + d0);
                uint32_t plo0 = pk & 0x0F0F0F0Fu, phi0 = (pk >> 4) & 0x0F0F0F0Fu;
                d2 = __hfma2(ql_h2[0], u16_lo_to_half2(plo0), d2);
                d2 = __hfma2(ql_h2[1], u16_lo_to_half2(plo0 >> 16), d2);
                d2 = __hfma2(qh_h2[0], u16_lo_to_half2(phi0), d2);
                d2 = __hfma2(qh_h2[1], u16_lo_to_half2(phi0 >> 16), d2);
            }
            float2 df = __half22float2(d2);
            float dot = q_off + df.x + df.y;
            #pragma unroll
            for (int mask = 8; mask > 0; mask >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, mask);
            if (sub == w) my_qk = dot;
        }

        float m_cur = my_qk;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) m_cur = fmaxf(m_cur, __shfl_xor_sync(0xffffffff, m_cur, mask));
        float m_new = fmaxf(m_i, m_cur);
        float al = exp2f(m_i - m_new);
        float e = exp2f(my_qk - m_new);
        float ls = e;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) ls += __shfl_xor_sync(0xffffffff, ls, mask);
        m_i = m_new;
        l_i = l_i * al + ls;
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) { acc_lo[i] *= al; acc_hi[i] *= al; }

        int tok_meta = sub * 2 + grp;
        bool valid_meta = (PS == 32) || (tok_meta < PS);
        float psl_t = 0.0f, pbl_t = 0.0f, psh_t = 0.0f, pbh_t = 0.0f;
        if (valid_meta) {
            float vml_t = __bfloat162float(V_min_lo[(size_t)phys * vm_page_stride + h_kv * PS + tok_meta]);
            float vsl_t = __bfloat162float(V_scale_lo[(size_t)phys * vm_page_stride + h_kv * PS + tok_meta]);
            float vmh_t = __bfloat162float(V_min_hi[(size_t)phys * vm_page_stride + h_kv * PS + tok_meta]);
            float vsh_t = __bfloat162float(V_scale_hi[(size_t)phys * vm_page_stride + h_kv * PS + tok_meta]);
            psl_t = e * vsl_t; pbl_t = e * vml_t;
            psh_t = e * vsh_t; pbh_t = e * vmh_t;
        }
        float sum_pbl = pbl_t, sum_pbh = pbh_t;
        #pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            sum_pbl += __shfl_xor_sync(0xffffffff, sum_pbl, mask);
            sum_pbh += __shfl_xor_sync(0xffffffff, sum_pbh, mask);
        }
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) { acc_lo[i] += sum_pbl; acc_hi[i] += sum_pbh; }

        #pragma unroll
        for (int w = 0; w < WAVES; ++w) {
            int tok = w * 2 + grp;
            float pl = __shfl_sync(0xffffffff, psl_t, w + grp * 16);
            float ph = __shfl_sync(0xffffffff, psh_t, w + grp * 16);
            if constexpr (D_FULL == 256) {
                uint2 pv = *reinterpret_cast<const uint2*>(vqp + tok * D_HALF + d0);
                uint32_t p0 = pv.x, p1 = pv.y;
                acc_lo[0] = fmaf(pl, (float)(p0 & 0x0F), acc_lo[0]);
                acc_lo[1] = fmaf(pl, (float)((p0 >> 8) & 0x0F), acc_lo[1]);
                acc_lo[2] = fmaf(pl, (float)((p0 >> 16) & 0x0F), acc_lo[2]);
                acc_lo[3] = fmaf(pl, (float)((p0 >> 24) & 0x0F), acc_lo[3]);
                acc_lo[4] = fmaf(pl, (float)(p1 & 0x0F), acc_lo[4]);
                acc_lo[5] = fmaf(pl, (float)((p1 >> 8) & 0x0F), acc_lo[5]);
                acc_lo[6] = fmaf(pl, (float)((p1 >> 16) & 0x0F), acc_lo[6]);
                acc_lo[7] = fmaf(pl, (float)((p1 >> 24) & 0x0F), acc_lo[7]);
                acc_hi[0] = fmaf(ph, (float)((p0 >> 4) & 0x0F), acc_hi[0]);
                acc_hi[1] = fmaf(ph, (float)((p0 >> 12) & 0x0F), acc_hi[1]);
                acc_hi[2] = fmaf(ph, (float)((p0 >> 20) & 0x0F), acc_hi[2]);
                acc_hi[3] = fmaf(ph, (float)((p0 >> 28) & 0x0F), acc_hi[3]);
                acc_hi[4] = fmaf(ph, (float)((p1 >> 4) & 0x0F), acc_hi[4]);
                acc_hi[5] = fmaf(ph, (float)((p1 >> 12) & 0x0F), acc_hi[5]);
                acc_hi[6] = fmaf(ph, (float)((p1 >> 20) & 0x0F), acc_hi[6]);
                acc_hi[7] = fmaf(ph, (float)((p1 >> 28) & 0x0F), acc_hi[7]);
            } else {
                uint32_t p0 = *reinterpret_cast<const uint32_t*>(vqp + tok * D_HALF + d0);
                acc_lo[0] = fmaf(pl, (float)(p0 & 0x0F), acc_lo[0]);
                acc_lo[1] = fmaf(pl, (float)((p0 >> 8) & 0x0F), acc_lo[1]);
                acc_lo[2] = fmaf(pl, (float)((p0 >> 16) & 0x0F), acc_lo[2]);
                acc_lo[3] = fmaf(pl, (float)((p0 >> 24) & 0x0F), acc_lo[3]);
                acc_hi[0] = fmaf(ph, (float)((p0 >> 4) & 0x0F), acc_hi[0]);
                acc_hi[1] = fmaf(ph, (float)((p0 >> 12) & 0x0F), acc_hi[1]);
                acc_hi[2] = fmaf(ph, (float)((p0 >> 20) & 0x0F), acc_hi[2]);
                acc_hi[3] = fmaf(ph, (float)((p0 >> 28) & 0x0F), acc_hi[3]);
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        acc_lo[i] += __shfl_xor_sync(0xffffffff, acc_lo[i], 16);
        acc_hi[i] += __shfl_xor_sync(0xffffffff, acc_hi[i], 16);
    }

    if (lane == 0) {
        Mid_m[(bh * ns_stride + split_id) * G + g] = m_i;
        Mid_l[(bh * ns_stride + split_id) * G + g] = l_i;
    }
    if (grp == 0) {
        float* op = Mid_o + ((bh * ns_stride + split_id) * G + g) * D_FULL + d0;
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) {
            op[i] = acc_lo[i];
            op[D_HALF + i] = acc_hi[i];
        }
    }
}

// =====================================================================
// Kernel 1B: Exact FP32 Path (OZAKI_Q=true OR K_BITS=8), 32 lanes/token
// =====================================================================
template <int D_FULL, int PS, int K_BITS, bool USE_TOPK>
__global__ void __launch_bounds__(256, 3)
dualuse_wpg_exact_stage1(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ K_q,
    const uint8_t* __restrict__ V_q,
    const __nv_bfloat16* __restrict__ Page_mid,
    const __nv_bfloat16* __restrict__ Page_half,
    const __nv_bfloat16* __restrict__ V_min_lo,
    const __nv_bfloat16* __restrict__ V_scale_lo,
    const __nv_bfloat16* __restrict__ V_min_hi,
    const __nv_bfloat16* __restrict__ V_scale_hi,
    const int32_t* __restrict__ Active_slots,
    const int32_t* __restrict__ Seq_lens,
    const int32_t* __restrict__ Num_items,
    const int32_t* __restrict__ Block_table,
    const int32_t* __restrict__ Topk_idx,
    const int32_t* __restrict__ ozaki_flag,
    float* __restrict__ Mid_m,
    float* __restrict__ Mid_l,
    float* __restrict__ Mid_o,
    int bt_stride_s, int topk_stride_b, int H_kv, int G, int g_off,
    int NS, int ns_stride, float sm_scale_log2, int ozaki_mode
) {
    if (ozaki_mode == 2 && (ozaki_flag == nullptr || *ozaki_flag == 0)) return;

    constexpr int D_HALF = D_FULL / 2;
    constexpr int ELEMS = D_FULL / 64; // 2 for D=128, 4 for D=256
    constexpr int K_PACK = (K_BITS == 4) ? D_HALF : D_FULL;
    constexpr float INV_KMAX = (K_BITS == 4) ? (1.0f / 15.0f) : (1.0f / 255.0f);

    int bh = blockIdx.x;
    int split_id = blockIdx.y;
    int b = bh / H_kv;
    int h_kv = bh % H_kv;
    int lane = threadIdx.x & 31;
    int g = g_off + (threadIdx.x >> 5);

    int slot = Active_slots[b];
    if (slot < 0) {
        if (lane == 0) {
            Mid_m[(bh * ns_stride + split_id) * G + g] = -INFINITY;
            Mid_l[(bh * ns_stride + split_id) * G + g] = 0.0f;
        }
        return;
    }
    int seq_len = Seq_lens[b];
    int num_full = seq_len / PS;

    int total_items = USE_TOPK ? Num_items[b] : ((num_full > 1) ? (num_full - 1) : 0);
    int per_s = (total_items + NS - 1) / NS;
    int i_start = split_id * per_s;
    int i_end = min(total_items, i_start + per_s);

    if (i_start >= i_end) {
        if (lane == 0) {
            Mid_m[(bh * ns_stride + split_id) * G + g] = -INFINITY;
            Mid_l[(bh * ns_stride + split_id) * G + g] = 0.0f;
        }
        return;
    }

    int d0 = lane * ELEMS;
    const __nv_bfloat16* qp = Q + (bh * G + g) * D_FULL;
    float q_lo[ELEMS], q_hi[ELEMS];
    if constexpr (D_FULL == 256) {
        uint2 ql2 = *reinterpret_cast<const uint2*>(qp + d0);
        uint2 qh2 = *reinterpret_cast<const uint2*>(qp + D_HALF + d0);
        const __nv_bfloat162* ql_b = reinterpret_cast<const __nv_bfloat162*>(&ql2);
        const __nv_bfloat162* qh_b = reinterpret_cast<const __nv_bfloat162*>(&qh2);
        float2 fl0 = __bfloat1622float2(ql_b[0]), fl1 = __bfloat1622float2(ql_b[1]);
        float2 fh0 = __bfloat1622float2(qh_b[0]), fh1 = __bfloat1622float2(qh_b[1]);
        q_lo[0] = fl0.x * sm_scale_log2; q_lo[1] = fl0.y * sm_scale_log2;
        q_lo[2] = fl1.x * sm_scale_log2; q_lo[3] = fl1.y * sm_scale_log2;
        q_hi[0] = fh0.x * sm_scale_log2; q_hi[1] = fh0.y * sm_scale_log2;
        q_hi[2] = fh1.x * sm_scale_log2; q_hi[3] = fh1.y * sm_scale_log2;
    } else {
        float2 fl0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp + d0));
        float2 fh0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp + D_HALF + d0));
        q_lo[0] = fl0.x * sm_scale_log2; q_lo[1] = fl0.y * sm_scale_log2;
        q_hi[0] = fh0.x * sm_scale_log2; q_hi[1] = fh0.y * sm_scale_log2;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc_lo[ELEMS] = {0}, acc_hi[ELEMS] = {0};

    const int32_t* bt_row = Block_table + (size_t)slot * bt_stride_s;
    const int32_t* tk_row = USE_TOPK ? (Topk_idx + (size_t)bh * topk_stride_b) : nullptr;
    const size_t kq_page_stride = (size_t)H_kv * PS * K_PACK;
    const size_t vq_page_stride = (size_t)H_kv * PS * D_HALF;
    const size_t pm_page_stride = (size_t)H_kv * D_FULL;
    const size_t vm_page_stride = (size_t)H_kv * PS;

    for (int idx = i_start; idx < i_end; ++idx) {
        int lp = USE_TOPK ? tk_row[idx] : (1 + idx);
        if constexpr (USE_TOPK) {
            if (lp <= 0 || lp >= num_full) continue;
        }
        int phys = bt_row[lp];
        const uint8_t* kqp = K_q + (size_t)phys * kq_page_stride + (size_t)h_kv * PS * K_PACK;
        const uint8_t* vqp = V_q + (size_t)phys * vq_page_stride + (size_t)h_kv * PS * D_HALF;
        const __nv_bfloat16* pmp = Page_mid + (size_t)phys * pm_page_stride + h_kv * D_FULL;
        const __nv_bfloat16* php = Page_half + (size_t)phys * pm_page_stride + h_kv * D_FULL;

        float q_off = 0.0f;
        float ql[ELEMS], qh[ELEMS];
        if constexpr (D_FULL == 256) {
            uint2 ml2 = *reinterpret_cast<const uint2*>(pmp + d0);
            uint2 hl2 = *reinterpret_cast<const uint2*>(php + d0);
            uint2 mh2 = *reinterpret_cast<const uint2*>(pmp + D_HALF + d0);
            uint2 hh2 = *reinterpret_cast<const uint2*>(php + D_HALF + d0);
            const __nv_bfloat162* mlb = reinterpret_cast<const __nv_bfloat162*>(&ml2);
            const __nv_bfloat162* hlb = reinterpret_cast<const __nv_bfloat162*>(&hl2);
            const __nv_bfloat162* mhb = reinterpret_cast<const __nv_bfloat162*>(&mh2);
            const __nv_bfloat162* hhb = reinterpret_cast<const __nv_bfloat162*>(&hh2);
            float2 ml0 = __bfloat1622float2(mlb[0]), ml1 = __bfloat1622float2(mlb[1]);
            float2 hl0 = __bfloat1622float2(hlb[0]), hl1 = __bfloat1622float2(hlb[1]);
            float2 mh0 = __bfloat1622float2(mhb[0]), mh1 = __bfloat1622float2(mhb[1]);
            float2 hh0 = __bfloat1622float2(hhb[0]), hh1 = __bfloat1622float2(hhb[1]);
            q_off = fmaf(q_lo[0], ml0.x - hl0.x, q_off); q_off = fmaf(q_lo[1], ml0.y - hl0.y, q_off);
            q_off = fmaf(q_lo[2], ml1.x - hl1.x, q_off); q_off = fmaf(q_lo[3], ml1.y - hl1.y, q_off);
            q_off = fmaf(q_hi[0], mh0.x - hh0.x, q_off); q_off = fmaf(q_hi[1], mh0.y - hh0.y, q_off);
            q_off = fmaf(q_hi[2], mh1.x - hh1.x, q_off); q_off = fmaf(q_hi[3], mh1.y - hh1.y, q_off);
            ql[0] = q_lo[0] * (2.f * hl0.x * INV_KMAX); ql[1] = q_lo[1] * (2.f * hl0.y * INV_KMAX);
            ql[2] = q_lo[2] * (2.f * hl1.x * INV_KMAX); ql[3] = q_lo[3] * (2.f * hl1.y * INV_KMAX);
            qh[0] = q_hi[0] * (2.f * hh0.x * INV_KMAX); qh[1] = q_hi[1] * (2.f * hh0.y * INV_KMAX);
            qh[2] = q_hi[2] * (2.f * hh1.x * INV_KMAX); qh[3] = q_hi[3] * (2.f * hh1.y * INV_KMAX);
        } else {
            float2 ml0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(pmp + d0));
            float2 hl0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(php + d0));
            float2 mh0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(pmp + D_HALF + d0));
            float2 hh0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(php + D_HALF + d0));
            q_off = fmaf(q_lo[0], ml0.x - hl0.x, q_off); q_off = fmaf(q_lo[1], ml0.y - hl0.y, q_off);
            q_off = fmaf(q_hi[0], mh0.x - hh0.x, q_off); q_off = fmaf(q_hi[1], mh0.y - hh0.y, q_off);
            ql[0] = q_lo[0] * (2.f * hl0.x * INV_KMAX); ql[1] = q_lo[1] * (2.f * hl0.y * INV_KMAX);
            qh[0] = q_hi[0] * (2.f * hh0.x * INV_KMAX); qh[1] = q_hi[1] * (2.f * hh0.y * INV_KMAX);
        }

        float my_qk = -INFINITY;
        #pragma unroll
        for (int tok = 0; tok < PS; ++tok) {
            float dot = q_off;
            if constexpr (D_FULL == 256) {
                if constexpr (K_BITS == 4) {
                    uint32_t pk = *reinterpret_cast<const uint32_t*>(kqp + tok * D_HALF + d0);
                    dot = fmaf(ql[0], (float)(pk & 0x0F), dot);
                    dot = fmaf(ql[1], (float)((pk >> 8) & 0x0F), dot);
                    dot = fmaf(ql[2], (float)((pk >> 16) & 0x0F), dot);
                    dot = fmaf(ql[3], (float)((pk >> 24) & 0x0F), dot);
                    dot = fmaf(qh[0], (float)((pk >> 4) & 0x0F), dot);
                    dot = fmaf(qh[1], (float)((pk >> 12) & 0x0F), dot);
                    dot = fmaf(qh[2], (float)((pk >> 20) & 0x0F), dot);
                    dot = fmaf(qh[3], (float)((pk >> 28) & 0x0F), dot);
                } else {
                    uint32_t pkl = *reinterpret_cast<const uint32_t*>(kqp + tok * D_FULL + d0);
                    uint32_t pkh = *reinterpret_cast<const uint32_t*>(kqp + tok * D_FULL + D_HALF + d0);
                    dot = fmaf(ql[0], (float)(pkl & 0xFF), dot);
                    dot = fmaf(ql[1], (float)((pkl >> 8) & 0xFF), dot);
                    dot = fmaf(ql[2], (float)((pkl >> 16) & 0xFF), dot);
                    dot = fmaf(ql[3], (float)((pkl >> 24) & 0xFF), dot);
                    dot = fmaf(qh[0], (float)(pkh & 0xFF), dot);
                    dot = fmaf(qh[1], (float)((pkh >> 8) & 0xFF), dot);
                    dot = fmaf(qh[2], (float)((pkh >> 16) & 0xFF), dot);
                    dot = fmaf(qh[3], (float)((pkh >> 24) & 0xFF), dot);
                }
            } else {
                if constexpr (K_BITS == 4) {
                    uint16_t pk = *reinterpret_cast<const uint16_t*>(kqp + tok * D_HALF + d0);
                    dot = fmaf(ql[0], (float)(pk & 0x0F), dot);
                    dot = fmaf(ql[1], (float)((pk >> 8) & 0x0F), dot);
                    dot = fmaf(qh[0], (float)((pk >> 4) & 0x0F), dot);
                    dot = fmaf(qh[1], (float)((pk >> 12) & 0x0F), dot);
                } else {
                    uint16_t pkl = *reinterpret_cast<const uint16_t*>(kqp + tok * D_FULL + d0);
                    uint16_t pkh = *reinterpret_cast<const uint16_t*>(kqp + tok * D_FULL + D_HALF + d0);
                    dot = fmaf(ql[0], (float)(pkl & 0xFF), dot);
                    dot = fmaf(ql[1], (float)((pkl >> 8) & 0xFF), dot);
                    dot = fmaf(qh[0], (float)(pkh & 0xFF), dot);
                    dot = fmaf(qh[1], (float)((pkh >> 8) & 0xFF), dot);
                }
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, mask);
            if (lane == tok) my_qk = dot;
        }

        float m_cur = my_qk;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) m_cur = fmaxf(m_cur, __shfl_xor_sync(0xffffffff, m_cur, mask));
        float m_new = fmaxf(m_i, m_cur);
        float al = exp2f(m_i - m_new);
        float e = exp2f(my_qk - m_new);
        float ls = e;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) ls += __shfl_xor_sync(0xffffffff, ls, mask);
        m_i = m_new;
        l_i = l_i * al + ls;
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) { acc_lo[i] *= al; acc_hi[i] *= al; }

        float psl_t = 0.0f, pbl_t = 0.0f, psh_t = 0.0f, pbh_t = 0.0f;
        if (lane < PS) {
            float vml_t = __bfloat162float(V_min_lo[(size_t)phys * vm_page_stride + h_kv * PS + lane]);
            float vsl_t = __bfloat162float(V_scale_lo[(size_t)phys * vm_page_stride + h_kv * PS + lane]);
            float vmh_t = __bfloat162float(V_min_hi[(size_t)phys * vm_page_stride + h_kv * PS + lane]);
            float vsh_t = __bfloat162float(V_scale_hi[(size_t)phys * vm_page_stride + h_kv * PS + lane]);
            psl_t = e * vsl_t; pbl_t = e * vml_t;
            psh_t = e * vsh_t; pbh_t = e * vmh_t;
        }
        float sum_pbl = pbl_t, sum_pbh = pbh_t;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            sum_pbl += __shfl_xor_sync(0xffffffff, sum_pbl, mask);
            sum_pbh += __shfl_xor_sync(0xffffffff, sum_pbh, mask);
        }
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) { acc_lo[i] += sum_pbl; acc_hi[i] += sum_pbh; }

        #pragma unroll
        for (int tok = 0; tok < PS; ++tok) {
            float pl = __shfl_sync(0xffffffff, psl_t, tok);
            float ph = __shfl_sync(0xffffffff, psh_t, tok);
            if constexpr (D_FULL == 256) {
                uint32_t pv = *reinterpret_cast<const uint32_t*>(vqp + tok * D_HALF + d0);
                acc_lo[0] = fmaf(pl, (float)(pv & 0x0F), acc_lo[0]);
                acc_lo[1] = fmaf(pl, (float)((pv >> 8) & 0x0F), acc_lo[1]);
                acc_lo[2] = fmaf(pl, (float)((pv >> 16) & 0x0F), acc_lo[2]);
                acc_lo[3] = fmaf(pl, (float)((pv >> 24) & 0x0F), acc_lo[3]);
                acc_hi[0] = fmaf(ph, (float)((pv >> 4) & 0x0F), acc_hi[0]);
                acc_hi[1] = fmaf(ph, (float)((pv >> 12) & 0x0F), acc_hi[1]);
                acc_hi[2] = fmaf(ph, (float)((pv >> 20) & 0x0F), acc_hi[2]);
                acc_hi[3] = fmaf(ph, (float)((pv >> 28) & 0x0F), acc_hi[3]);
            } else {
                uint16_t pv = *reinterpret_cast<const uint16_t*>(vqp + tok * D_HALF + d0);
                acc_lo[0] = fmaf(pl, (float)(pv & 0x0F), acc_lo[0]);
                acc_lo[1] = fmaf(pl, (float)((pv >> 8) & 0x0F), acc_lo[1]);
                acc_hi[0] = fmaf(ph, (float)((pv >> 4) & 0x0F), acc_hi[0]);
                acc_hi[1] = fmaf(ph, (float)((pv >> 12) & 0x0F), acc_hi[1]);
            }
        }
    }

    if (lane == 0) {
        Mid_m[(bh * ns_stride + split_id) * G + g] = m_i;
        Mid_l[(bh * ns_stride + split_id) * G + g] = l_i;
    }
    float* op = Mid_o + ((bh * ns_stride + split_id) * G + g) * D_FULL + d0;
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        op[i] = acc_lo[i];
        op[D_HALF + i] = acc_hi[i];
    }
}

// =====================================================================
// Kernel 2: Split-K Reduce over [0..NS] (NS quant splits + slot NS sink/tail)
// =====================================================================
template <int D_FULL>
__global__ void gqa_splitk_reduce_wpg_kernel(
    const float* __restrict__ Mid_m,
    const float* __restrict__ Mid_l,
    const float* __restrict__ Mid_o,
    __nv_bfloat16* __restrict__ Out,
    int G, int total_slots, int ns_stride
) {
    int bq = blockIdx.x;
    int bh = bq / G;
    int g = bq % G;
    int d = threadIdx.x;

    const float* mm = Mid_m + bh * ns_stride * G + g;
    const float* ml = Mid_l + bh * ns_stride * G + g;
    const float* mo = Mid_o + (bh * ns_stride * G + g) * D_FULL + d;

    float m_max = -INFINITY;
    for (int s = 0; s < total_slots; ++s) {
        m_max = fmaxf(m_max, mm[s * G]);
    }
    if (m_max == -INFINITY) {
        Out[bq * D_FULL + d] = __float2bfloat16_rn(0.0f);
        return;
    }
    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (int s = 0; s < total_slots; ++s) {
        float ms = mm[s * G];
        if (ms > -INFINITY) {
            float w = exp2f(ms - m_max);
            l_sum += ml[s * G] * w;
            o_sum += mo[s * G * D_FULL] * w;
        }
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    Out[bq * D_FULL + d] = __float2bfloat16_rn(o_sum * inv_l);
}

// =====================================================================
// Shared Quantize/Pack Helper (D=128 or D=256, sets atomic ozaki_flag!)
// =====================================================================
template <int D_FULL, int PS, int K_BITS>
__device__ __forceinline__ void quant_pack_page_from_smem_wpg(
    const __nv_bfloat16 (*smem_k)[D_FULL],
    const __nv_bfloat16 (*smem_v)[D_FULL],
    uint8_t* __restrict__ K_q,
    uint8_t* __restrict__ V_q,
    __nv_bfloat16* __restrict__ Page_mid,
    __nv_bfloat16* __restrict__ Page_half,
    __nv_bfloat16* __restrict__ V_min_lo,
    __nv_bfloat16* __restrict__ V_scale_lo,
    __nv_bfloat16* __restrict__ V_min_hi,
    __nv_bfloat16* __restrict__ V_scale_hi,
    int32_t* __restrict__ ozaki_flag,
    int bid, int h_kv, int H_kv, int tid, float ozaki_thresh
) {
    constexpr int D_HALF = D_FULL / 2;
    constexpr int K_PACK = (K_BITS == 4) ? D_HALF : D_FULL;
    constexpr float K_QMAX = (K_BITS == 4) ? 15.0f : 255.0f;
    constexpr int NUM_WARPS = D_FULL / 32; // 4 for D=128, 8 for D=256
    constexpr int V_ELEMS = D_FULL / 64;   // 2 for D=128, 4 for D=256

    float kmin = INFINITY, kmax = -INFINITY;
    #pragma unroll
    for (int t = 0; t < PS; ++t) {
        float val = __bfloat162float(smem_k[t][tid]);
        kmin = fminf(kmin, val);
        kmax = fmaxf(kmax, val);
    }
    __nv_bfloat16 kmin_b = __float2bfloat16_rn(kmin);
    __nv_bfloat16 kmax_b = __float2bfloat16_rn(kmax);
    __nv_bfloat16 mid_bf16 = __hmul(__hadd(kmin_b, kmax_b), __float2bfloat16_rn(0.5f));
    __nv_bfloat16 half_bf16 = __hmul(__hsub(kmax_b, kmin_b), __float2bfloat16_rn(0.5f));
    size_t pm_idx = ((size_t)bid * H_kv + h_kv) * D_FULL + tid;
    Page_mid[pm_idx] = mid_bf16;
    Page_half[pm_idx] = half_bf16;

    float h_st = __bfloat162float(half_bf16);
    if (ozaki_flag != nullptr && h_st > ozaki_thresh) {
        atomicOr(ozaki_flag, 1);
    }
    float m_st = __bfloat162float(mid_bf16);
    float kmin_st = __fsub_rn(m_st, h_st);
    float ksc_st = __fdiv_rn(2.0f * h_st, K_QMAX);
    float inv_sc = (ksc_st > 1e-8f) ? __frcp_rn(ksc_st) : 0.0f;

    __shared__ uint8_t kq_tmp[PS][D_FULL];
    #pragma unroll
    for (int t = 0; t < PS; ++t) {
        float val = __bfloat162float(smem_k[t][tid]);
        float qf = fminf(fmaxf(rintf(__fmul_rn(__fsub_rn(val, kmin_st), inv_sc)), 0.0f), K_QMAX);
        kq_tmp[t][tid] = (uint8_t)qf;
    }
    __syncthreads();

    uint8_t* kq_dst = K_q + ((size_t)bid * H_kv + h_kv) * PS * K_PACK;
    if constexpr (K_BITS == 4) {
        if (tid < D_HALF) {
            #pragma unroll
            for (int t = 0; t < PS; ++t) {
                kq_dst[t * D_HALF + tid] = (uint8_t)(kq_tmp[t][tid] | (kq_tmp[t][tid + D_HALF] << 4));
            }
        }
    } else {
        #pragma unroll
        for (int t = 0; t < PS; ++t) {
            kq_dst[t * D_FULL + tid] = kq_tmp[t][tid];
        }
    }

    int lane = tid & 31;
    int warp = tid >> 5;
    int d0 = lane * V_ELEMS;
    size_t vm_base = ((size_t)bid * H_kv + h_kv) * PS;
    uint8_t* vq_dst = V_q + ((size_t)bid * H_kv + h_kv) * PS * D_HALF;

    for (int t = warp; t < PS; t += NUM_WARPS) {
        const __nv_bfloat16* vp = smem_v[t];
        float vmin_l, vmax_l, vmin_h, vmax_h;
        float vl[V_ELEMS], vh[V_ELEMS];
        if constexpr (D_FULL == 256) {
            uint2 vl2 = *reinterpret_cast<const uint2*>(vp + d0);
            uint2 vh2 = *reinterpret_cast<const uint2*>(vp + D_HALF + d0);
            const __nv_bfloat162* vlb = reinterpret_cast<const __nv_bfloat162*>(&vl2);
            const __nv_bfloat162* vhb = reinterpret_cast<const __nv_bfloat162*>(&vh2);
            float2 fl0 = __bfloat1622float2(vlb[0]), fl1 = __bfloat1622float2(vlb[1]);
            float2 fh0 = __bfloat1622float2(vhb[0]), fh1 = __bfloat1622float2(vhb[1]);
            vl[0] = fl0.x; vl[1] = fl0.y; vl[2] = fl1.x; vl[3] = fl1.y;
            vh[0] = fh0.x; vh[1] = fh0.y; vh[2] = fh1.x; vh[3] = fh1.y;
            vmin_l = fminf(fminf(fl0.x, fl0.y), fminf(fl1.x, fl1.y));
            vmax_l = fmaxf(fmaxf(fl0.x, fl0.y), fmaxf(fl1.x, fl1.y));
            vmin_h = fminf(fminf(fh0.x, fh0.y), fminf(fh1.x, fh1.y));
            vmax_h = fmaxf(fmaxf(fh0.x, fh0.y), fmaxf(fh1.x, fh1.y));
        } else {
            float2 fl0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp + d0));
            float2 fh0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vp + D_HALF + d0));
            vl[0] = fl0.x; vl[1] = fl0.y;
            vh[0] = fh0.x; vh[1] = fh0.y;
            vmin_l = fminf(fl0.x, fl0.y); vmax_l = fmaxf(fl0.x, fl0.y);
            vmin_h = fminf(fh0.x, fh0.y); vmax_h = fmaxf(fh0.x, fh0.y);
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            vmin_l = fminf(vmin_l, __shfl_xor_sync(0xffffffff, vmin_l, mask));
            vmax_l = fmaxf(vmax_l, __shfl_xor_sync(0xffffffff, vmax_l, mask));
            vmin_h = fminf(vmin_h, __shfl_xor_sync(0xffffffff, vmin_h, mask));
            vmax_h = fmaxf(vmax_h, __shfl_xor_sync(0xffffffff, vmax_h, mask));
        }
        __nv_bfloat16 vml_b = __float2bfloat16_rn(vmin_l);
        __nv_bfloat16 vsl_b = __float2bfloat16_rn(__fdiv_rn(vmax_l - vmin_l, 15.0f));
        __nv_bfloat16 vmh_b = __float2bfloat16_rn(vmin_h);
        __nv_bfloat16 vsh_b = __float2bfloat16_rn(__fdiv_rn(vmax_h - vmin_h, 15.0f));
        if (lane == 0) {
            V_min_lo[vm_base + t] = vml_b;
            V_scale_lo[vm_base + t] = vsl_b;
            V_min_hi[vm_base + t] = vmh_b;
            V_scale_hi[vm_base + t] = vsh_b;
        }
        float vml = __bfloat162float(vml_b), vsl = __bfloat162float(vsl_b);
        float vmh = __bfloat162float(vmh_b), vsh = __bfloat162float(vsh_b);
        float inv_l = (vsl > 1e-8f) ? __frcp_rn(vsl) : 0.0f;
        float inv_h = (vsh > 1e-8f) ? __frcp_rn(vsh) : 0.0f;

        if constexpr (D_FULL == 256) {
            uint32_t ql0 = (uint32_t)fminf(fmaxf(rintf(__fmul_rn(__fsub_rn(vl[0], vml), inv_l)), 0.0f), 15.0f);
            uint32_t ql1 = (uint32_t)fminf(fmaxf(rintf(__fmul_rn(__fsub_rn(vl[1], vml), inv_l)), 0.0f), 15.0f);
            uint32_t ql2 = (uint32_t)fminf(fmaxf(rintf(__fmul_rn(__fsub_rn(vl[2], vml), inv_l)), 0.0f), 15.0f);
            uint32_t ql3 = (uint32_t)fminf(fmaxf(rintf(__fmul_rn(__fsub_rn(vl[3], vml), inv_l)), 0.0f), 15.0f);
            uint32_t qh0 = (uint32_t)fminf(fmaxf(rintf(__fmul_rn(__fsub_rn(vh[0], vmh), inv_h)), 0.0f), 15.0f);
            uint32_t qh1 = (uint32_t)fminf(fmaxf(rintf(__fmul_rn(__fsub_rn(vh[1], vmh), inv_h)), 0.0f), 15.0f);
            uint32_t qh2 = (uint32_t)fminf(fmaxf(rintf(__fmul_rn(__fsub_rn(vh[2], vmh), inv_h)), 0.0f), 15.0f);
            uint32_t qh3 = (uint32_t)fminf(fmaxf(rintf(__fmul_rn(__fsub_rn(vh[3], vmh), inv_h)), 0.0f), 15.0f);
            uint32_t packed = (ql0 | (qh0 << 4))
                | ((ql1 | (qh1 << 4)) << 8)
                | ((ql2 | (qh2 << 4)) << 16)
                | ((ql3 | (qh3 << 4)) << 24);
            *reinterpret_cast<uint32_t*>(vq_dst + t * D_HALF + d0) = packed;
        } else {
            uint16_t ql0 = (uint16_t)fminf(fmaxf(rintf(__fmul_rn(__fsub_rn(vl[0], vml), inv_l)), 0.0f), 15.0f);
            uint16_t ql1 = (uint16_t)fminf(fmaxf(rintf(__fmul_rn(__fsub_rn(vl[1], vml), inv_l)), 0.0f), 15.0f);
            uint16_t qh0 = (uint16_t)fminf(fmaxf(rintf(__fmul_rn(__fsub_rn(vh[0], vmh), inv_h)), 0.0f), 15.0f);
            uint16_t qh1 = (uint16_t)fminf(fmaxf(rintf(__fmul_rn(__fsub_rn(vh[1], vmh), inv_h)), 0.0f), 15.0f);
            uint16_t packed = (uint16_t)((ql0 | (qh0 << 4)) | ((ql1 | (qh1 << 4)) << 8));
            *reinterpret_cast<uint16_t*>(vq_dst + t * D_HALF + d0) = packed;
        }
    }
}

// =====================================================================
// CUDA-Graph Safe Append + Conditional Quant Seal (with atomic ozaki_flag!)
// =====================================================================
template <int D_FULL, int PS>
__global__ void ragged_append_bf16_sink_tail_wpg_kernel(
    const __nv_bfloat16* __restrict__ K_step,
    const __nv_bfloat16* __restrict__ V_step,
    __nv_bfloat16* __restrict__ Sink_k,
    __nv_bfloat16* __restrict__ Sink_v,
    __nv_bfloat16* __restrict__ Tail_k,
    __nv_bfloat16* __restrict__ Tail_v,
    const int32_t* __restrict__ Active_slots,
    const int32_t* __restrict__ Seq_lens_pre,
    int k_stride_b, int k_stride_h,
    int v_stride_b, int v_stride_h,
    int H_kv
) {
    int bh = blockIdx.x;
    int b = bh / H_kv;
    int h_kv = bh % H_kv;
    int d = threadIdx.x;
    int slot = Active_slots[b];
    if (slot < 0) return;

    int s_pre = Seq_lens_pre[b];
    int lp = s_pre / PS;
    int off = s_pre - lp * PS;

    __nv_bfloat16 kv = K_step[(size_t)b * k_stride_b + (size_t)h_kv * k_stride_h + d];
    __nv_bfloat16 vv = V_step[(size_t)b * v_stride_b + (size_t)h_kv * v_stride_h + d];

    size_t st_idx = (((size_t)slot * H_kv + h_kv) * PS + off) * D_FULL + d;
    Tail_k[st_idx] = kv;
    Tail_v[st_idx] = vv;
    if (lp == 0) {
        Sink_k[st_idx] = kv;
        Sink_v[st_idx] = vv;
    }
}

template <int D_FULL, int PS, int K_BITS>
__global__ void conditional_quant_seal_page_wpg_kernel(
    const __nv_bfloat16* __restrict__ Tail_k,
    const __nv_bfloat16* __restrict__ Tail_v,
    uint8_t* __restrict__ K_q,
    uint8_t* __restrict__ V_q,
    __nv_bfloat16* __restrict__ Page_mid,
    __nv_bfloat16* __restrict__ Page_half,
    __nv_bfloat16* __restrict__ V_min_lo,
    __nv_bfloat16* __restrict__ V_scale_lo,
    __nv_bfloat16* __restrict__ V_min_hi,
    __nv_bfloat16* __restrict__ V_scale_hi,
    const int32_t* __restrict__ Active_slots,
    const int32_t* __restrict__ Seal_phys,
    int32_t* __restrict__ ozaki_flag,
    int H_kv, float ozaki_thresh
) {
    int bh = blockIdx.x;
    int b = bh / H_kv;
    int h_kv = bh % H_kv;
    int tid = threadIdx.x;
    int slot = Active_slots[b];
    int bid = Seal_phys[b];
    if (slot < 0 || bid < 0) return;

    const size_t st_base = ((size_t)slot * H_kv + h_kv) * PS * D_FULL;
    __shared__ __nv_bfloat16 smem_k[PS][D_FULL];
    __shared__ __nv_bfloat16 smem_v[PS][D_FULL];
    #pragma unroll
    for (int t = 0; t < PS; ++t) {
        smem_k[t][tid] = Tail_k[st_base + t * D_FULL + tid];
        smem_v[t][tid] = Tail_v[st_base + t * D_FULL + tid];
    }
    __syncthreads();
    quant_pack_page_from_smem_wpg<D_FULL, PS, K_BITS>(
        smem_k, smem_v, K_q, V_q, Page_mid, Page_half,
        V_min_lo, V_scale_lo, V_min_hi, V_scale_hi, ozaki_flag,
        bid, h_kv, H_kv, tid, ozaki_thresh);
}

// =====================================================================
// Fused Zero-Sync Extend Pack & Dequant-Prefix Workspace Kernels
// =====================================================================
template <int D_FULL, int PS, int K_BITS>
__global__ void quant_pack_extend_wpg_kernel(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    uint8_t* __restrict__ K_q,
    uint8_t* __restrict__ V_q,
    __nv_bfloat16* __restrict__ Page_mid,
    __nv_bfloat16* __restrict__ Page_half,
    __nv_bfloat16* __restrict__ V_min_lo,
    __nv_bfloat16* __restrict__ V_scale_lo,
    __nv_bfloat16* __restrict__ V_min_hi,
    __nv_bfloat16* __restrict__ V_scale_hi,
    __nv_bfloat16* __restrict__ Sink_k,
    __nv_bfloat16* __restrict__ Sink_v,
    __nv_bfloat16* __restrict__ Tail_k,
    __nv_bfloat16* __restrict__ Tail_v,
    const int32_t* __restrict__ Items,
    int32_t* __restrict__ ozaki_flag,
    int64_t k_stride_t, int64_t k_stride_h,
    int64_t v_stride_t, int64_t v_stride_h,
    int H_kv, float ozaki_thresh, int write_tail_pass
) {
    int item_idx = blockIdx.x;
    int h_kv = blockIdx.y;
    int tid = threadIdx.x;
    const int32_t* it = Items + (size_t)item_idx * 7;
    int slot = it[0], lp = it[1], src_base = it[2];
    int off_start = it[3], off_end = it[4], phys_bid = it[5], mode = it[6];
    if (write_tail_pass ? (mode != 0) : (mode == 0)) return;

    const size_t st_base = ((size_t)slot * H_kv + h_kv) * PS * D_FULL;
    __nv_bfloat16* tk_base = Tail_k + st_base;
    __nv_bfloat16* tv_base = Tail_v + st_base;
    __nv_bfloat16* sk_base = Sink_k + st_base;
    __nv_bfloat16* sv_base = Sink_v + st_base;

    __shared__ __nv_bfloat16 smem_k[PS][D_FULL];
    __shared__ __nv_bfloat16 smem_v[PS][D_FULL];

    if (mode == 0) {
        for (int t = off_start; t < off_end; ++t) {
            int src_t = src_base + (t - off_start);
            __nv_bfloat16 kv = K_in[(int64_t)src_t * k_stride_t + (int64_t)h_kv * k_stride_h + tid];
            __nv_bfloat16 vv = V_in[(int64_t)src_t * v_stride_t + (int64_t)h_kv * v_stride_h + tid];
            tk_base[t * D_FULL + tid] = kv;
            tv_base[t * D_FULL + tid] = vv;
            if (lp == 0) { sk_base[t * D_FULL + tid] = kv; sv_base[t * D_FULL + tid] = vv; }
        }
        __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
        for (int t = off_end; t < PS; ++t) {
            tk_base[t * D_FULL + tid] = z;
            tv_base[t * D_FULL + tid] = z;
            if (lp == 0) { sk_base[t * D_FULL + tid] = z; sv_base[t * D_FULL + tid] = z; }
        }
        return;
    }

    if (mode == 1) {
        for (int t = 0; t < PS; ++t) {
            int src_t = src_base + t;
            __nv_bfloat16 kv = K_in[(int64_t)src_t * k_stride_t + (int64_t)h_kv * k_stride_h + tid];
            __nv_bfloat16 vv = V_in[(int64_t)src_t * v_stride_t + (int64_t)h_kv * v_stride_h + tid];
            if (lp == 0) { sk_base[t * D_FULL + tid] = kv; sv_base[t * D_FULL + tid] = vv; }
            else { smem_k[t][tid] = kv; smem_v[t][tid] = vv; }
        }
        if (lp == 0) return;
        __syncthreads();
        quant_pack_page_from_smem_wpg<D_FULL, PS, K_BITS>(
            smem_k, smem_v, K_q, V_q, Page_mid, Page_half,
            V_min_lo, V_scale_lo, V_min_hi, V_scale_hi, ozaki_flag,
            phys_bid, h_kv, H_kv, tid, ozaki_thresh);
        return;
    }

    // mode == 2: SEAL_FROM_TAIL
    for (int t = 0; t < off_start; ++t) {
        smem_k[t][tid] = tk_base[t * D_FULL + tid];
        smem_v[t][tid] = tv_base[t * D_FULL + tid];
    }
    for (int t = off_start; t < PS; ++t) {
        int src_t = src_base + (t - off_start);
        __nv_bfloat16 kv = K_in[(int64_t)src_t * k_stride_t + (int64_t)h_kv * k_stride_h + tid];
        __nv_bfloat16 vv = V_in[(int64_t)src_t * v_stride_t + (int64_t)h_kv * v_stride_h + tid];
        tk_base[t * D_FULL + tid] = kv;
        tv_base[t * D_FULL + tid] = vv;
        smem_k[t][tid] = kv;
        smem_v[t][tid] = vv;
        if (lp == 0) { sk_base[t * D_FULL + tid] = kv; sv_base[t * D_FULL + tid] = vv; }
    }
    if (lp == 0) return;
    __syncthreads();
    quant_pack_page_from_smem_wpg<D_FULL, PS, K_BITS>(
        smem_k, smem_v, K_q, V_q, Page_mid, Page_half,
        V_min_lo, V_scale_lo, V_min_hi, V_scale_hi, ozaki_flag,
        phys_bid, h_kv, H_kv, tid, ozaki_thresh);
}

template <int D_FULL, int PS, int K_BITS>
__global__ void dequant_prefix_to_bf16_workspace_wpg_kernel(
    const uint8_t* __restrict__ K_q,
    const uint8_t* __restrict__ V_q,
    const __nv_bfloat16* __restrict__ Page_mid,
    const __nv_bfloat16* __restrict__ Page_half,
    const __nv_bfloat16* __restrict__ V_min_lo,
    const __nv_bfloat16* __restrict__ V_scale_lo,
    const __nv_bfloat16* __restrict__ V_min_hi,
    const __nv_bfloat16* __restrict__ V_scale_hi,
    const __nv_bfloat16* __restrict__ Sink_k,
    const __nv_bfloat16* __restrict__ Sink_v,
    const __nv_bfloat16* __restrict__ Tail_k,
    const __nv_bfloat16* __restrict__ Tail_v,
    const int32_t* __restrict__ Items,
    __nv_bfloat16* __restrict__ K_ws,
    __nv_bfloat16* __restrict__ V_ws,
    int H_kv
) {
    constexpr int D_HALF = D_FULL / 2;
    constexpr int K_PACK = (K_BITS == 4) ? D_HALF : D_FULL;

    int item_idx = blockIdx.x;
    int h_kv = blockIdx.y;
    int tid = threadIdx.x;
    const int32_t* it = Items + (size_t)item_idx * 5;
    int slot = it[0], phys_bid = it[2], valid_toks = it[3], dst_base = it[4];

    if (phys_bid < 0) {
        const size_t st_base = ((size_t)slot * H_kv + h_kv) * PS * D_FULL;
        const __nv_bfloat16* sk = (phys_bid == -2) ? (Sink_k + st_base) : (Tail_k + st_base);
        const __nv_bfloat16* sv = (phys_bid == -2) ? (Sink_v + st_base) : (Tail_v + st_base);
        for (int t = 0; t < valid_toks; ++t) {
            size_t dst_idx = ((size_t)(dst_base + t) * H_kv + h_kv) * D_FULL + tid;
            K_ws[dst_idx] = sk[t * D_FULL + tid];
            V_ws[dst_idx] = sv[t * D_FULL + tid];
        }
        return;
    }

    size_t pm_idx = ((size_t)phys_bid * H_kv + h_kv) * D_FULL + tid;
    float mid = __bfloat162float(Page_mid[pm_idx]);
    float half = __bfloat162float(Page_half[pm_idx]);
    float kmin = __fsub_rn(mid, half);
    float ksc = __fdiv_rn(2.0f * half, (K_BITS == 4) ? 15.0f : 255.0f);

    const uint8_t* kq_base = K_q + ((size_t)phys_bid * H_kv + h_kv) * PS * K_PACK;
    const uint8_t* vq_base = V_q + ((size_t)phys_bid * H_kv + h_kv) * PS * D_HALF;
    size_t vm_base = ((size_t)phys_bid * H_kv + h_kv) * PS;
    bool is_hi = (tid >= D_HALF);
    int d_pack = is_hi ? (tid - D_HALF) : tid;

    for (int t = 0; t < valid_toks; ++t) {
        float k_nib;
        if constexpr (K_BITS == 4) {
            uint8_t pk = kq_base[t * D_HALF + d_pack];
            k_nib = (float)(is_hi ? ((pk >> 4) & 0x0F) : (pk & 0x0F));
        } else {
            k_nib = (float)kq_base[t * D_FULL + tid];
        }
        uint8_t pv = vq_base[t * D_HALF + d_pack];
        float v_nib = (float)(is_hi ? ((pv >> 4) & 0x0F) : (pv & 0x0F));
        float vmin = __bfloat162float((is_hi ? V_min_hi : V_min_lo)[vm_base + t]);
        float vsc = __bfloat162float((is_hi ? V_scale_hi : V_scale_lo)[vm_base + t]);

        size_t dst_idx = ((size_t)(dst_base + t) * H_kv + h_kv) * D_FULL + tid;
        K_ws[dst_idx] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(k_nib, ksc), kmin));
        V_ws[dst_idx] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(v_nib, vsc), vmin));
    }
}

template <int D_FULL, int PS>
void launch_decode_typed(
    const void* Q, const void* K_q, const void* V_q,
    const void* Page_mid, const void* Page_half,
    const void* V_min_lo, const void* V_scale_lo,
    const void* V_min_hi, const void* V_scale_hi,
    const void* Sink_k, const void* Sink_v,
    const void* Tail_k, const void* Tail_v,
    const void* Active_slots, const void* Seq_lens,
    const void* Num_items, const void* Block_table, const void* Topk_idx,
    const void* ozaki_flag,
    void* Mid_m, void* Mid_l, void* Mid_o, void* Out,
    int bh, int bt_stride_s, int topk_stride_b, int H_kv, int G,
    int NS, int ns_stride, int k_bits, int use_topk, int ozaki_q,
    float sm_scale_log2, cudaStream_t stream
) {
    dim3 grid(bh, NS);
    for (int g_off = 0; g_off < G; g_off += 8) {
        int g_cnt = (G - g_off) < 8 ? (G - g_off) : 8;
        int threads = g_cnt * 32;

        // 1) Lossless BF16 Sink + Tail into slot NS
        dualuse_wpg_sink_tail_kernel<D_FULL, PS><<<bh, threads, 0, stream>>>(
            (const __nv_bfloat16*)Q,
            (const __nv_bfloat16*)Sink_k, (const __nv_bfloat16*)Sink_v,
            (const __nv_bfloat16*)Tail_k, (const __nv_bfloat16*)Tail_v,
            (const int32_t*)Active_slots, (const int32_t*)Seq_lens,
            (float*)Mid_m, (float*)Mid_l, (float*)Mid_o,
            H_kv, G, g_off, NS, ns_stride, sm_scale_log2);

        // 2) Quantized stage-1: ozaki_q: 0=fast, 1=exact, 2=auto zero-sync dual-dispatch
        auto launch_fast = [&](int oz_mode) {
            if (use_topk) {
                dualuse_wpg_fast_k4_stage1<D_FULL, PS, true><<<grid, threads, 0, stream>>>(
                    (const __nv_bfloat16*)Q, (const uint8_t*)K_q, (const uint8_t*)V_q,
                    (const __nv_bfloat16*)Page_mid, (const __nv_bfloat16*)Page_half,
                    (const __nv_bfloat16*)V_min_lo, (const __nv_bfloat16*)V_scale_lo,
                    (const __nv_bfloat16*)V_min_hi, (const __nv_bfloat16*)V_scale_hi,
                    (const int32_t*)Active_slots, (const int32_t*)Seq_lens,
                    (const int32_t*)Num_items, (const int32_t*)Block_table,
                    (const int32_t*)Topk_idx, (const int32_t*)ozaki_flag,
                    (float*)Mid_m, (float*)Mid_l, (float*)Mid_o,
                    bt_stride_s, topk_stride_b, H_kv, G, g_off, NS, ns_stride, sm_scale_log2, oz_mode);
            } else {
                dualuse_wpg_fast_k4_stage1<D_FULL, PS, false><<<grid, threads, 0, stream>>>(
                    (const __nv_bfloat16*)Q, (const uint8_t*)K_q, (const uint8_t*)V_q,
                    (const __nv_bfloat16*)Page_mid, (const __nv_bfloat16*)Page_half,
                    (const __nv_bfloat16*)V_min_lo, (const __nv_bfloat16*)V_scale_lo,
                    (const __nv_bfloat16*)V_min_hi, (const __nv_bfloat16*)V_scale_hi,
                    (const int32_t*)Active_slots, (const int32_t*)Seq_lens,
                    (const int32_t*)Num_items, (const int32_t*)Block_table,
                    (const int32_t*)Topk_idx, (const int32_t*)ozaki_flag,
                    (float*)Mid_m, (float*)Mid_l, (float*)Mid_o,
                    bt_stride_s, topk_stride_b, H_kv, G, g_off, NS, ns_stride, sm_scale_log2, oz_mode);
            }
        };

        auto launch_exact = [&](int kb_val, int oz_mode) {
            if (kb_val == 4) {
                if (use_topk) {
                    dualuse_wpg_exact_stage1<D_FULL, PS, 4, true><<<grid, threads, 0, stream>>>(
                        (const __nv_bfloat16*)Q, (const uint8_t*)K_q, (const uint8_t*)V_q,
                        (const __nv_bfloat16*)Page_mid, (const __nv_bfloat16*)Page_half,
                        (const __nv_bfloat16*)V_min_lo, (const __nv_bfloat16*)V_scale_lo,
                        (const __nv_bfloat16*)V_min_hi, (const __nv_bfloat16*)V_scale_hi,
                        (const int32_t*)Active_slots, (const int32_t*)Seq_lens,
                        (const int32_t*)Num_items, (const int32_t*)Block_table,
                        (const int32_t*)Topk_idx, (const int32_t*)ozaki_flag,
                        (float*)Mid_m, (float*)Mid_l, (float*)Mid_o,
                        bt_stride_s, topk_stride_b, H_kv, G, g_off, NS, ns_stride, sm_scale_log2, oz_mode);
                } else {
                    dualuse_wpg_exact_stage1<D_FULL, PS, 4, false><<<grid, threads, 0, stream>>>(
                        (const __nv_bfloat16*)Q, (const uint8_t*)K_q, (const uint8_t*)V_q,
                        (const __nv_bfloat16*)Page_mid, (const __nv_bfloat16*)Page_half,
                        (const __nv_bfloat16*)V_min_lo, (const __nv_bfloat16*)V_scale_lo,
                        (const __nv_bfloat16*)V_min_hi, (const __nv_bfloat16*)V_scale_hi,
                        (const int32_t*)Active_slots, (const int32_t*)Seq_lens,
                        (const int32_t*)Num_items, (const int32_t*)Block_table,
                        (const int32_t*)Topk_idx, (const int32_t*)ozaki_flag,
                        (float*)Mid_m, (float*)Mid_l, (float*)Mid_o,
                        bt_stride_s, topk_stride_b, H_kv, G, g_off, NS, ns_stride, sm_scale_log2, oz_mode);
                }
            } else {
                if (use_topk) {
                    dualuse_wpg_exact_stage1<D_FULL, PS, 8, true><<<grid, threads, 0, stream>>>(
                        (const __nv_bfloat16*)Q, (const uint8_t*)K_q, (const uint8_t*)V_q,
                        (const __nv_bfloat16*)Page_mid, (const __nv_bfloat16*)Page_half,
                        (const __nv_bfloat16*)V_min_lo, (const __nv_bfloat16*)V_scale_lo,
                        (const __nv_bfloat16*)V_min_hi, (const __nv_bfloat16*)V_scale_hi,
                        (const int32_t*)Active_slots, (const int32_t*)Seq_lens,
                        (const int32_t*)Num_items, (const int32_t*)Block_table,
                        (const int32_t*)Topk_idx, (const int32_t*)ozaki_flag,
                        (float*)Mid_m, (float*)Mid_l, (float*)Mid_o,
                        bt_stride_s, topk_stride_b, H_kv, G, g_off, NS, ns_stride, sm_scale_log2, oz_mode);
                } else {
                    dualuse_wpg_exact_stage1<D_FULL, PS, 8, false><<<grid, threads, 0, stream>>>(
                        (const __nv_bfloat16*)Q, (const uint8_t*)K_q, (const uint8_t*)V_q,
                        (const __nv_bfloat16*)Page_mid, (const __nv_bfloat16*)Page_half,
                        (const __nv_bfloat16*)V_min_lo, (const __nv_bfloat16*)V_scale_lo,
                        (const __nv_bfloat16*)V_min_hi, (const __nv_bfloat16*)V_scale_hi,
                        (const int32_t*)Active_slots, (const int32_t*)Seq_lens,
                        (const int32_t*)Num_items, (const int32_t*)Block_table,
                        (const int32_t*)Topk_idx, (const int32_t*)ozaki_flag,
                        (float*)Mid_m, (float*)Mid_l, (float*)Mid_o,
                        bt_stride_s, topk_stride_b, H_kv, G, g_off, NS, ns_stride, sm_scale_log2, oz_mode);
                }
            }
        };

        if (k_bits == 8) {
            launch_exact(8, 0);
        } else if (ozaki_q == 0) {
            launch_fast(0);
        } else if (ozaki_q == 1) {
            launch_exact(4, 0);
        } else if (ozaki_q == 2 && ozaki_flag != nullptr) {
            // Zero-sync CUDA-Graph-safe automatic switch!
            launch_fast(1);
            launch_exact(4, 2);
        } else {
            launch_fast(0);
        }
    }

    // 3) Reduce slots [0..NS] inclusive
    gqa_splitk_reduce_wpg_kernel<D_FULL><<<bh * G, D_FULL, 0, stream>>>(
        (const float*)Mid_m, (const float*)Mid_l, (const float*)Mid_o,
        (__nv_bfloat16*)Out, G, NS + 1, ns_stride);
}

} // namespace

extern "C" int launch_dualuse_wpg_decode(
    const void* Q, const void* K_q, const void* V_q,
    const void* Page_mid, const void* Page_half,
    const void* V_min_lo, const void* V_scale_lo,
    const void* V_min_hi, const void* V_scale_hi,
    const void* Sink_k, const void* Sink_v,
    const void* Tail_k, const void* Tail_v,
    const void* Active_slots, const void* Seq_lens,
    const void* Num_items, const void* Block_table, const void* Topk_idx,
    const void* ozaki_flag,
    void* Mid_m, void* Mid_l, void* Mid_o, void* Out,
    int bh, int bt_stride_s, int topk_stride_b, int H_kv, int G, int head_dim,
    int NS, int ns_stride, int page_size, int k_bits, int use_topk, int ozaki_q,
    float sm_scale, uintptr_t stream_ptr
) {
    if (NS + 1 > ns_stride) return -2;
    if (G < 1 || G > 16) return -3;
    if (k_bits != 4 && k_bits != 8) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    float sm_scale_log2 = sm_scale * 1.4426950408889634f;
    #define DISP(D_V, PS_V) \
        launch_decode_typed<D_V, PS_V>( \
            Q, K_q, V_q, Page_mid, Page_half, V_min_lo, V_scale_lo, V_min_hi, V_scale_hi, \
            Sink_k, Sink_v, Tail_k, Tail_v, Active_slots, Seq_lens, Num_items, Block_table, \
            Topk_idx, ozaki_flag, Mid_m, Mid_l, Mid_o, Out, \
            bh, bt_stride_s, topk_stride_b, H_kv, G, NS, ns_stride, k_bits, use_topk, ozaki_q, \
            sm_scale_log2, stream)
    if (head_dim == 256 && page_size == 32) DISP(256, 32);
    else if (head_dim == 256 && page_size == 16) DISP(256, 16);
    else if (head_dim == 128 && page_size == 32) DISP(128, 32);
    else if (head_dim == 128 && page_size == 16) DISP(128, 16);
    else return -1;
    #undef DISP
    return 0;
}

extern "C" int launch_dualuse_wpg_cg_step(
    const void* Q, const void* K_step, const void* V_step,
    void* K_q, void* V_q,
    void* Page_mid, void* Page_half,
    void* V_min_lo, void* V_scale_lo,
    void* V_min_hi, void* V_scale_hi,
    void* Sink_k, void* Sink_v,
    void* Tail_k, void* Tail_v,
    const void* Active_slots, const void* Seq_lens_pre, const void* Seq_lens_post,
    const void* Num_items, const void* Seal_phys,
    const void* Block_table, const void* Topk_idx,
    void* ozaki_flag,
    void* Mid_m, void* Mid_l, void* Mid_o, void* Out,
    int k_stride_b, int k_stride_h, int v_stride_b, int v_stride_h,
    int bh, int bt_stride_s, int topk_stride_b, int H_kv, int G, int head_dim,
    int NS, int ns_stride, int page_size, int k_bits, int use_topk, int ozaki_q,
    float ozaki_thresh, float sm_scale, uintptr_t stream_ptr
) {
    if (NS + 1 > ns_stride) return -2;
    if (G < 1 || G > 16) return -3;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    #define DISP_CG(D_V, PS_V, KB_V) \
        do { \
            ragged_append_bf16_sink_tail_wpg_kernel<D_V, PS_V><<<bh, D_V, 0, stream>>>( \
                (const __nv_bfloat16*)K_step, (const __nv_bfloat16*)V_step, \
                (__nv_bfloat16*)Sink_k, (__nv_bfloat16*)Sink_v, \
                (__nv_bfloat16*)Tail_k, (__nv_bfloat16*)Tail_v, \
                (const int32_t*)Active_slots, (const int32_t*)Seq_lens_pre, \
                k_stride_b, k_stride_h, v_stride_b, v_stride_h, H_kv); \
            conditional_quant_seal_page_wpg_kernel<D_V, PS_V, KB_V><<<bh, D_V, 0, stream>>>( \
                (const __nv_bfloat16*)Tail_k, (const __nv_bfloat16*)Tail_v, \
                (uint8_t*)K_q, (uint8_t*)V_q, \
                (__nv_bfloat16*)Page_mid, (__nv_bfloat16*)Page_half, \
                (__nv_bfloat16*)V_min_lo, (__nv_bfloat16*)V_scale_lo, \
                (__nv_bfloat16*)V_min_hi, (__nv_bfloat16*)V_scale_hi, \
                (const int32_t*)Active_slots, (const int32_t*)Seal_phys, \
                (int32_t*)ozaki_flag, H_kv, ozaki_thresh); \
        } while (0)
    if (head_dim == 256 && page_size == 32 && k_bits == 4) DISP_CG(256, 32, 4);
    else if (head_dim == 256 && page_size == 32 && k_bits == 8) DISP_CG(256, 32, 8);
    else if (head_dim == 256 && page_size == 16 && k_bits == 4) DISP_CG(256, 16, 4);
    else if (head_dim == 256 && page_size == 16 && k_bits == 8) DISP_CG(256, 16, 8);
    else if (head_dim == 128 && page_size == 32 && k_bits == 4) DISP_CG(128, 32, 4);
    else if (head_dim == 128 && page_size == 32 && k_bits == 8) DISP_CG(128, 32, 8);
    else if (head_dim == 128 && page_size == 16 && k_bits == 4) DISP_CG(128, 16, 4);
    else if (head_dim == 128 && page_size == 16 && k_bits == 8) DISP_CG(128, 16, 8);
    else return -1;
    #undef DISP_CG

    return launch_dualuse_wpg_decode(
        Q, K_q, V_q, Page_mid, Page_half,
        V_min_lo, V_scale_lo, V_min_hi, V_scale_hi,
        Sink_k, Sink_v, Tail_k, Tail_v,
        Active_slots, Seq_lens_post, Num_items, Block_table, Topk_idx,
        ozaki_flag, Mid_m, Mid_l, Mid_o, Out,
        bh, bt_stride_s, topk_stride_b, H_kv, G, head_dim, NS, ns_stride,
        page_size, k_bits, use_topk, ozaki_q, sm_scale, stream_ptr);
}

extern "C" int launch_dualuse_wpg_quant_pack_extend(
    const void* K_in, const void* V_in,
    void* K_q, void* V_q,
    void* Page_mid, void* Page_half,
    void* V_min_lo, void* V_scale_lo,
    void* V_min_hi, void* V_scale_hi,
    void* Sink_k, void* Sink_v,
    void* Tail_k, void* Tail_v,
    const void* Items, void* ozaki_flag,
    int64_t k_stride_t, int64_t k_stride_h,
    int64_t v_stride_t, int64_t v_stride_h,
    int num_items, int H_kv, int head_dim, int page_size, int k_bits,
    float ozaki_thresh, uintptr_t stream_ptr
) {
    if (num_items <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(num_items, H_kv);
    #define LAUNCH_QPE(D_V, PS_V, KB_V) \
        do { \
            quant_pack_extend_wpg_kernel<D_V, PS_V, KB_V><<<grid, D_V, 0, stream>>>( \
                (const __nv_bfloat16*)K_in, (const __nv_bfloat16*)V_in, \
                (uint8_t*)K_q, (uint8_t*)V_q, \
                (__nv_bfloat16*)Page_mid, (__nv_bfloat16*)Page_half, \
                (__nv_bfloat16*)V_min_lo, (__nv_bfloat16*)V_scale_lo, \
                (__nv_bfloat16*)V_min_hi, (__nv_bfloat16*)V_scale_hi, \
                (__nv_bfloat16*)Sink_k, (__nv_bfloat16*)Sink_v, \
                (__nv_bfloat16*)Tail_k, (__nv_bfloat16*)Tail_v, \
                (const int32_t*)Items, (int32_t*)ozaki_flag, \
                k_stride_t, k_stride_h, v_stride_t, v_stride_h, H_kv, ozaki_thresh, 0); \
            quant_pack_extend_wpg_kernel<D_V, PS_V, KB_V><<<grid, D_V, 0, stream>>>( \
                (const __nv_bfloat16*)K_in, (const __nv_bfloat16*)V_in, \
                (uint8_t*)K_q, (uint8_t*)V_q, \
                (__nv_bfloat16*)Page_mid, (__nv_bfloat16*)Page_half, \
                (__nv_bfloat16*)V_min_lo, (__nv_bfloat16*)V_scale_lo, \
                (__nv_bfloat16*)V_min_hi, (__nv_bfloat16*)V_scale_hi, \
                (__nv_bfloat16*)Sink_k, (__nv_bfloat16*)Sink_v, \
                (__nv_bfloat16*)Tail_k, (__nv_bfloat16*)Tail_v, \
                (const int32_t*)Items, (int32_t*)ozaki_flag, \
                k_stride_t, k_stride_h, v_stride_t, v_stride_h, H_kv, ozaki_thresh, 1); \
        } while (0)
    if (head_dim == 256 && page_size == 32 && k_bits == 4) LAUNCH_QPE(256, 32, 4);
    else if (head_dim == 256 && page_size == 32 && k_bits == 8) LAUNCH_QPE(256, 32, 8);
    else if (head_dim == 256 && page_size == 16 && k_bits == 4) LAUNCH_QPE(256, 16, 4);
    else if (head_dim == 256 && page_size == 16 && k_bits == 8) LAUNCH_QPE(256, 16, 8);
    else if (head_dim == 128 && page_size == 32 && k_bits == 4) LAUNCH_QPE(128, 32, 4);
    else if (head_dim == 128 && page_size == 32 && k_bits == 8) LAUNCH_QPE(128, 32, 8);
    else if (head_dim == 128 && page_size == 16 && k_bits == 4) LAUNCH_QPE(128, 16, 4);
    else if (head_dim == 128 && page_size == 16 && k_bits == 8) LAUNCH_QPE(128, 16, 8);
    else return -1;
    #undef LAUNCH_QPE
    return 0;
}

extern "C" int launch_dualuse_wpg_dequant_prefix(
    const void* K_q, const void* V_q,
    const void* Page_mid, const void* Page_half,
    const void* V_min_lo, const void* V_scale_lo,
    const void* V_min_hi, const void* V_scale_hi,
    const void* Sink_k, const void* Sink_v,
    const void* Tail_k, const void* Tail_v,
    const void* Items, void* K_ws, void* V_ws,
    int num_items, int H_kv, int head_dim, int page_size, int k_bits,
    uintptr_t stream_ptr
) {
    if (num_items <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(num_items, H_kv);
    #define LAUNCH_DQP(D_V, PS_V, KB_V) \
        dequant_prefix_to_bf16_workspace_wpg_kernel<D_V, PS_V, KB_V><<<grid, D_V, 0, stream>>>( \
            (const uint8_t*)K_q, (const uint8_t*)V_q, \
            (const __nv_bfloat16*)Page_mid, (const __nv_bfloat16*)Page_half, \
            (const __nv_bfloat16*)V_min_lo, (const __nv_bfloat16*)V_scale_lo, \
            (const __nv_bfloat16*)V_min_hi, (const __nv_bfloat16*)V_scale_hi, \
            (const __nv_bfloat16*)Sink_k, (const __nv_bfloat16*)Sink_v, \
            (const __nv_bfloat16*)Tail_k, (const __nv_bfloat16*)Tail_v, \
            (const int32_t*)Items, (__nv_bfloat16*)K_ws, (__nv_bfloat16*)V_ws, H_kv)
    if (head_dim == 256 && page_size == 32 && k_bits == 4) LAUNCH_DQP(256, 32, 4);
    else if (head_dim == 256 && page_size == 32 && k_bits == 8) LAUNCH_DQP(256, 32, 8);
    else if (head_dim == 256 && page_size == 16 && k_bits == 4) LAUNCH_DQP(256, 16, 4);
    else if (head_dim == 256 && page_size == 16 && k_bits == 8) LAUNCH_DQP(256, 16, 8);
    else if (head_dim == 128 && page_size == 32 && k_bits == 4) LAUNCH_DQP(128, 32, 4);
    else if (head_dim == 128 && page_size == 32 && k_bits == 8) LAUNCH_DQP(128, 32, 8);
    else if (head_dim == 128 && page_size == 16 && k_bits == 4) LAUNCH_DQP(128, 16, 4);
    else if (head_dim == 128 && page_size == 16 && k_bits == 8) LAUNCH_DQP(128, 16, 8);
    else return -1;
    #undef LAUNCH_DQP
    return 0;
}
