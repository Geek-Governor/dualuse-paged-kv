/*
 * GB10 DualUse-BBox Multi-Draft Speculative Verification CUDA Kernels (Phase 17 — v6_fp8_direct_ldm)
 *
 * Driven by hardware peak & v4 SASS ablation on sm_121 (GB10):
 *   - BF16 m16n8k16 peak = 121.3 TFLOPS | FP8 e4m3 m16n8k32 peak = 243.0 TFLOPS (2.0x!)
 *   - v4_fp8_tc proved per-page Q@K_mid + warp-0 reduction doubled FFMA/LDG/F2FP/BAR.
 *   - v5_mma_sq_ldm reached 790.0 us (43.5 TFLOPS BF16) with s_Q + ldmatrix.x4.
 *
 * v6_fp8_direct_ldm combines:
 *   1) Direct scale=1.0 INT4 -> e4m3 FP8 m16n8k32 Tensor Core (243.0 TFLOPS peak):
 *      NO Q@K_mid, NO warp-0 kmax/vmax reduction, SINGLE __syncthreads() per page.
 *   2) Register-resident Q (16 regs q_a[4][4], per-query q_scale = max(|Q|)/448):
 *      ZERO Q LDG and ZERO Q LDSM inside the page loop!
 *   3) ldmatrix.x4 on 10.5 KB SMEM (s_K[32][144] + s_VT[128][48]):
 *      16 LDSM + 32 FP8 MMA per page (vs v5's 80 LDSM + 96 BF16 MMA!).
 *   4) Bijective perm_tok32(t) for ZERO-shuffle P@V (P scaled by 256.0f, undone once in epilogue).
 *   5) Zero-sync CUDA-Graph-safe OZAKI_Q fallback to v5 BF16 TC when
 *      `*ozaki_flag != 0 || *spec_ozaki_flag != 0` (catches both Alt ±200 and DC ±200!).
 */
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int D_FULL = 128;
constexpr int D_HALF = 64;
constexpr int PS = 32;
constexpr float INV_15 = 1.0f / 15.0f;
constexpr float LOG2E = 1.4426950408889634f;
constexpr int Q_STRIDE = 136;      // 136 BF16 = 272 B (16B aligned, bank-conflict shift)
constexpr int K_STRIDE = 136;
constexpr int VT_STRIDE = 40;      // 40 BF16 = 80 B (16B aligned for ldmatrix.x4!)
constexpr int K_FP8_STRIDE = 144;  // 144 B (16B aligned, bank-conflict free for ldmatrix.x4!)
constexpr int VT_FP8_STRIDE = 48;  // 48 B  (16B aligned, 12 banks/row -> distinct mod 32!)

__device__ __forceinline__ int perm_tok32(int t) {
    return (t & 16) | ((t & 6) << 1) | ((t & 8) >> 2) | (t & 1);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float x, float y) {
    __nv_bfloat162 p = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ uint32_t pack_e4m3x4(float x0, float x1, float x2, float x3) {
    __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(x0, x1), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(x2, x3), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint8_t to_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ bool need_bf16_fallback(const int32_t* ozaki_flag, const int32_t* spec_ozaki_flag) {
    return (ozaki_flag != nullptr && *ozaki_flag != 0) ||
           (spec_ozaki_flag != nullptr && *spec_ozaki_flag != 0);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float d[4],
    const uint32_t a[4],
    const uint32_t b[2],
    const float c[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_f32(
    float d[4],
    const uint32_t a[4],
    const uint32_t b[2],
    const float c[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

// =====================================================================
// Helper: Cooperative load up to 32 BF16 tokens into s_K / s_VT + TC m16n8k16 online softmax
// =====================================================================
template <int WARPS>
__device__ __forceinline__ void process_bf16_tc_chunk(
    const __nv_bfloat16* __restrict__ K_base,
    const __nv_bfloat16* __restrict__ V_base,
    int tok_stride,
    int valid_toks,
    int causal_base,
    int qi0,
    int qi1,
    int tid,
    int w_gq_base,
    int lane,
    int tid_g,
    int lm_r8,
    int lm_r16,
    int lm_h,
    int lm_b_tile,
    int lm_b_col,
    bool active_warp,
    float sm_scale_log2,
    __nv_bfloat16* s_K,
    __nv_bfloat16* s_VT,
    __nv_bfloat16* s_Q,
    float& m0,
    float& m1,
    float& l0,
    float& l1,
    float o_acc[16][4]
) {
    int d_tok = (WARPS == 16) ? (tid >> 4) : (tid >> 3);
    int d_c0  = (WARPS == 16) ? ((tid & 15) * 8) : ((tid & 7) * 16);
    constexpr int ITERS = (WARPS == 16) ? 1 : 2;
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int c = d_c0 + it * 8;
        uint4 kv = make_uint4(0u, 0u, 0u, 0u);
        uint4 vv = make_uint4(0u, 0u, 0u, 0u);
        if (d_tok < valid_toks) {
            kv = *reinterpret_cast<const uint4*>(K_base + (size_t)d_tok * tok_stride + c);
            vv = *reinterpret_cast<const uint4*>(V_base + (size_t)d_tok * tok_stride + c);
        }
        *reinterpret_cast<uint4*>(s_K + d_tok * K_STRIDE + c) = kv;
        const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&vv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_VT[(c + j) * VT_STRIDE + d_tok] = vp[j];
        }
    }
    __syncthreads();

    if (active_warp) {
        float s[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = 0.0f; s[nt][1] = 0.0f;
            s[nt][2] = 0.0f; s[nt][3] = 0.0f;
        }
        const __nv_bfloat16* sq_w = s_Q + (w_gq_base + lm_r16) * Q_STRIDE + lm_h;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t q_frag[4];
            ldmatrix_x4(q_frag, sq_w + ks * 16);
            #pragma unroll
            for (int nt2 = 0; nt2 < 4; nt2 += 2) {
                uint32_t b_all[4];
                int k_tok = (nt2 + lm_b_tile) * 8 + lm_r8;
                ldmatrix_x4(b_all, s_K + k_tok * K_STRIDE + ks * 16 + lm_b_col);
                mma_m16n8k16_bf16_f32(s[nt2 + 0], q_frag, &b_all[0], s[nt2 + 0]);
                mma_m16n8k16_bf16_f32(s[nt2 + 1], q_frag, &b_all[2], s[nt2 + 1]);
            }
        }

        float mc0 = -INFINITY, mc1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int t0 = nt * 8 + tid_g * 2;
            int t1 = t0 + 1;
            bool v00 = (t0 < valid_toks) && (causal_base < 0 || causal_base + t0 <= qi0);
            bool v01 = (t1 < valid_toks) && (causal_base < 0 || causal_base + t1 <= qi0);
            bool v10 = (t0 < valid_toks) && (causal_base < 0 || causal_base + t0 <= qi1);
            bool v11 = (t1 < valid_toks) && (causal_base < 0 || causal_base + t1 <= qi1);
            s[nt][0] = v00 ? s[nt][0] * sm_scale_log2 : -INFINITY;
            s[nt][1] = v01 ? s[nt][1] * sm_scale_log2 : -INFINITY;
            s[nt][2] = v10 ? s[nt][2] * sm_scale_log2 : -INFINITY;
            s[nt][3] = v11 ? s[nt][3] * sm_scale_log2 : -INFINITY;
            mc0 = fmaxf(mc0, fmaxf(s[nt][0], s[nt][1]));
            mc1 = fmaxf(mc1, fmaxf(s[nt][2], s[nt][3]));
        }
        mc0 = fmaxf(mc0, __shfl_xor_sync(0xffffffff, mc0, 2));
        mc0 = fmaxf(mc0, __shfl_xor_sync(0xffffffff, mc0, 1));
        mc1 = fmaxf(mc1, __shfl_xor_sync(0xffffffff, mc1, 2));
        mc1 = fmaxf(mc1, __shfl_xor_sync(0xffffffff, mc1, 1));

        float m_new0 = fmaxf(m0, mc0);
        float m_new1 = fmaxf(m1, mc1);
        float al0 = (m0 == -INFINITY || m_new0 == -INFINITY) ? 0.0f : exp2f(m0 - m_new0);
        float al1 = (m1 == -INFINITY || m_new1 == -INFINITY) ? 0.0f : exp2f(m1 - m_new1);

        float ls0 = 0.0f, ls1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = (s[nt][0] == -INFINITY || m_new0 == -INFINITY) ? 0.0f : exp2f(s[nt][0] - m_new0);
            s[nt][1] = (s[nt][1] == -INFINITY || m_new0 == -INFINITY) ? 0.0f : exp2f(s[nt][1] - m_new0);
            s[nt][2] = (s[nt][2] == -INFINITY || m_new1 == -INFINITY) ? 0.0f : exp2f(s[nt][2] - m_new1);
            s[nt][3] = (s[nt][3] == -INFINITY || m_new1 == -INFINITY) ? 0.0f : exp2f(s[nt][3] - m_new1);
            ls0 += s[nt][0] + s[nt][1];
            ls1 += s[nt][2] + s[nt][3];
        }
        ls0 += __shfl_xor_sync(0xffffffff, ls0, 2);
        ls0 += __shfl_xor_sync(0xffffffff, ls0, 1);
        ls1 += __shfl_xor_sync(0xffffffff, ls1, 2);
        ls1 += __shfl_xor_sync(0xffffffff, ls1, 1);

        m0 = m_new0; m1 = m_new1;
        l0 = l0 * al0 + ls0;
        l1 = l1 * al1 + ls1;

        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] *= al0; o_acc[nt][1] *= al0;
            o_acc[nt][2] *= al1; o_acc[nt][3] *= al1;
        }

        uint32_t p_a[2][4];
        p_a[0][0] = pack_bf16x2(s[0][0], s[0][1]);
        p_a[0][1] = pack_bf16x2(s[0][2], s[0][3]);
        p_a[0][2] = pack_bf16x2(s[1][0], s[1][1]);
        p_a[0][3] = pack_bf16x2(s[1][2], s[1][3]);
        p_a[1][0] = pack_bf16x2(s[2][0], s[2][1]);
        p_a[1][1] = pack_bf16x2(s[2][2], s[2][3]);
        p_a[1][2] = pack_bf16x2(s[3][0], s[3][1]);
        p_a[1][3] = pack_bf16x2(s[3][2], s[3][3]);

        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int t_col = kt * 16 + lm_b_col;
            #pragma unroll
            for (int nt2 = 0; nt2 < 16; nt2 += 2) {
                uint32_t b_all[4];
                int v_dim = (nt2 + lm_b_tile) * 8 + lm_r8;
                ldmatrix_x4(b_all, s_VT + v_dim * VT_STRIDE + t_col);
                mma_m16n8k16_bf16_f32(o_acc[nt2 + 0], p_a[kt], &b_all[0], o_acc[nt2 + 0]);
                mma_m16n8k16_bf16_f32(o_acc[nt2 + 1], p_a[kt], &b_all[2], o_acc[nt2 + 1]);
            }
        }
    }
    __syncthreads();
}

// =====================================================================
// Helper: Load-balanced Split-K page partition (split 0 handles 2 fewer sealed pages
//         because it also executes fused BF16 TC sink + tail + causal draft!)
// =====================================================================
__device__ __forceinline__ void compute_balanced_split(
    int total_items, int NS, int split_id, int& i_start, int& i_end
) {
    if (NS <= 1 || total_items < 4 * NS) {
        int per_s = (total_items + NS - 1) / NS;
        i_start = split_id * per_s;
        i_end = min(total_items, i_start + per_s);
    } else {
        int s0 = max(0, (total_items / NS) - 2);
        int rem = total_items - s0;
        int per_r = (rem + NS - 2) / (NS - 1);
        if (split_id == 0) {
            i_start = 0;
            i_end = s0;
        } else {
            i_start = s0 + (split_id - 1) * per_r;
            i_end = min(total_items, i_start + per_r);
        }
    }
}

// =====================================================================
// Helper: Fused BF16 TC chunk reading Q directly from L1 (zero s_Q needed!)
//   Used in split_id == 0 epilogue of dualuse_spec_fp8_direct_stage1.
// =====================================================================
template <int WARPS>
__device__ __forceinline__ void process_bf16_tc_chunk_direct_q(
    const __nv_bfloat16* __restrict__ K_base,
    const __nv_bfloat16* __restrict__ V_base,
    const __nv_bfloat16* __restrict__ qp0,
    const __nv_bfloat16* __restrict__ qp1,
    int tok_stride,
    int valid_toks,
    int causal_base,
    int qi0,
    int qi1,
    int tid,
    int lane,
    int tid_g,
    uint32_t flags,
    float sm_scale_log2,
    __nv_bfloat16* s_K,
    __nv_bfloat16* s_VT,
    float& m0,
    float& m1,
    float& l0,
    float& l1,
    float o_acc[16][4]
) {
    int d_tok = (WARPS == 16) ? (tid >> 4) : (tid >> 3);
    int d_c0  = (WARPS == 16) ? ((tid & 15) * 8) : ((tid & 7) * 16);
    constexpr int ITERS = (WARPS == 16) ? 1 : 2;
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int c = d_c0 + it * 8;
        uint4 kv = make_uint4(0u, 0u, 0u, 0u);
        uint4 vv = make_uint4(0u, 0u, 0u, 0u);
        if (d_tok < valid_toks) {
            kv = *reinterpret_cast<const uint4*>(K_base + (size_t)d_tok * tok_stride + c);
            vv = *reinterpret_cast<const uint4*>(V_base + (size_t)d_tok * tok_stride + c);
        }
        *reinterpret_cast<uint4*>(s_K + d_tok * K_STRIDE + c) = kv;
        const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&vv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_VT[(c + j) * VT_STRIDE + d_tok] = vp[j];
        }
    }
    __syncthreads();

    if (flags & 4u) {
        int lm_r8     = lane & 7;
        int lm_b_tile = lane >> 4;
        int lm_b_col  = ((lane >> 3) & 1) * 8;

        float s[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = 0.0f; s[nt][1] = 0.0f;
            s[nt][2] = 0.0f; s[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t q_frag[4];
            int k_lo = ks * 16 + tid_g * 2;
            int k_hi = k_lo + 8;
            q_frag[0] = (flags & 1u) ? *reinterpret_cast<const uint32_t*>(qp0 + k_lo) : 0u;
            q_frag[1] = (flags & 2u) ? *reinterpret_cast<const uint32_t*>(qp1 + k_lo) : 0u;
            q_frag[2] = (flags & 1u) ? *reinterpret_cast<const uint32_t*>(qp0 + k_hi) : 0u;
            q_frag[3] = (flags & 2u) ? *reinterpret_cast<const uint32_t*>(qp1 + k_hi) : 0u;
            #pragma unroll
            for (int nt2 = 0; nt2 < 4; nt2 += 2) {
                uint32_t b_all[4];
                int k_tok = (nt2 + lm_b_tile) * 8 + lm_r8;
                ldmatrix_x4(b_all, s_K + k_tok * K_STRIDE + ks * 16 + lm_b_col);
                mma_m16n8k16_bf16_f32(s[nt2 + 0], q_frag, &b_all[0], s[nt2 + 0]);
                mma_m16n8k16_bf16_f32(s[nt2 + 1], q_frag, &b_all[2], s[nt2 + 1]);
            }
        }

        float mc0 = -INFINITY, mc1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int t0 = nt * 8 + tid_g * 2;
            int t1 = t0 + 1;
            bool v00 = (t0 < valid_toks) && (causal_base < 0 || causal_base + t0 <= qi0);
            bool v01 = (t1 < valid_toks) && (causal_base < 0 || causal_base + t1 <= qi0);
            bool v10 = (t0 < valid_toks) && (causal_base < 0 || causal_base + t0 <= qi1);
            bool v11 = (t1 < valid_toks) && (causal_base < 0 || causal_base + t1 <= qi1);
            s[nt][0] = v00 ? s[nt][0] * sm_scale_log2 : -INFINITY;
            s[nt][1] = v01 ? s[nt][1] * sm_scale_log2 : -INFINITY;
            s[nt][2] = v10 ? s[nt][2] * sm_scale_log2 : -INFINITY;
            s[nt][3] = v11 ? s[nt][3] * sm_scale_log2 : -INFINITY;
            mc0 = fmaxf(mc0, fmaxf(s[nt][0], s[nt][1]));
            mc1 = fmaxf(mc1, fmaxf(s[nt][2], s[nt][3]));
        }
        mc0 = fmaxf(mc0, __shfl_xor_sync(0xffffffff, mc0, 2));
        mc0 = fmaxf(mc0, __shfl_xor_sync(0xffffffff, mc0, 1));
        mc1 = fmaxf(mc1, __shfl_xor_sync(0xffffffff, mc1, 2));
        mc1 = fmaxf(mc1, __shfl_xor_sync(0xffffffff, mc1, 1));

        float m_new0 = fmaxf(m0, mc0);
        float m_new1 = fmaxf(m1, mc1);
        float al0 = (m0 == -INFINITY || m_new0 == -INFINITY) ? 0.0f : exp2f(m0 - m_new0);
        float al1 = (m1 == -INFINITY || m_new1 == -INFINITY) ? 0.0f : exp2f(m1 - m_new1);

        float ls0 = 0.0f, ls1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = (s[nt][0] == -INFINITY || m_new0 == -INFINITY) ? 0.0f : exp2f(s[nt][0] - m_new0);
            s[nt][1] = (s[nt][1] == -INFINITY || m_new0 == -INFINITY) ? 0.0f : exp2f(s[nt][1] - m_new0);
            s[nt][2] = (s[nt][2] == -INFINITY || m_new1 == -INFINITY) ? 0.0f : exp2f(s[nt][2] - m_new1);
            s[nt][3] = (s[nt][3] == -INFINITY || m_new1 == -INFINITY) ? 0.0f : exp2f(s[nt][3] - m_new1);
            ls0 += s[nt][0] + s[nt][1];
            ls1 += s[nt][2] + s[nt][3];
        }
        ls0 += __shfl_xor_sync(0xffffffff, ls0, 2);
        ls0 += __shfl_xor_sync(0xffffffff, ls0, 1);
        ls1 += __shfl_xor_sync(0xffffffff, ls1, 2);
        ls1 += __shfl_xor_sync(0xffffffff, ls1, 1);

        m0 = m_new0; m1 = m_new1;
        l0 = l0 * al0 + ls0;
        l1 = l1 * al1 + ls1;

        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] *= al0; o_acc[nt][1] *= al0;
            o_acc[nt][2] *= al1; o_acc[nt][3] *= al1;
        }

        uint32_t p_a[2][4];
        p_a[0][0] = pack_bf16x2(s[0][0], s[0][1]);
        p_a[0][1] = pack_bf16x2(s[0][2], s[0][3]);
        p_a[0][2] = pack_bf16x2(s[1][0], s[1][1]);
        p_a[0][3] = pack_bf16x2(s[1][2], s[1][3]);
        p_a[1][0] = pack_bf16x2(s[2][0], s[2][1]);
        p_a[1][1] = pack_bf16x2(s[2][2], s[2][3]);
        p_a[1][2] = pack_bf16x2(s[3][0], s[3][1]);
        p_a[1][3] = pack_bf16x2(s[3][2], s[3][3]);

        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int t_col = kt * 16 + lm_b_col;
            #pragma unroll
            for (int nt2 = 0; nt2 < 16; nt2 += 2) {
                uint32_t b_all[4];
                int v_dim = (nt2 + lm_b_tile) * 8 + lm_r8;
                ldmatrix_x4(b_all, s_VT + v_dim * VT_STRIDE + t_col);
                mma_m16n8k16_bf16_f32(o_acc[nt2 + 0], p_a[kt], &b_all[0], o_acc[nt2 + 0]);
                mma_m16n8k16_bf16_f32(o_acc[nt2 + 1], p_a[kt], &b_all[2], o_acc[nt2 + 1]);
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void dequant_4bytes_to_smem(
    const uint8_t* __restrict__ kqp,
    const uint8_t* __restrict__ vqp,
    const __nv_bfloat16* __restrict__ pmp,
    const __nv_bfloat16* __restrict__ php,
    float vml, float vsl, float vmh, float vsh,
    int tok, int c0,
    __nv_bfloat16* s_K,
    __nv_bfloat16* s_VT
) {
    uint32_t pk = *reinterpret_cast<const uint32_t*>(kqp + tok * D_HALF + c0);
    uint32_t pv = *reinterpret_cast<const uint32_t*>(vqp + tok * D_HALF + c0);

    uint2 ml_u2 = __ldg(reinterpret_cast<const uint2*>(pmp + c0));
    uint2 hl_u2 = __ldg(reinterpret_cast<const uint2*>(php + c0));
    uint2 mh_u2 = __ldg(reinterpret_cast<const uint2*>(pmp + D_HALF + c0));
    uint2 hh_u2 = __ldg(reinterpret_cast<const uint2*>(php + D_HALF + c0));

    const __nv_bfloat162* mlb = reinterpret_cast<const __nv_bfloat162*>(&ml_u2);
    const __nv_bfloat162* hlb = reinterpret_cast<const __nv_bfloat162*>(&hl_u2);
    const __nv_bfloat162* mhb = reinterpret_cast<const __nv_bfloat162*>(&mh_u2);
    const __nv_bfloat162* hhb = reinterpret_cast<const __nv_bfloat162*>(&hh_u2);

    float2 ml0 = __bfloat1622float2(mlb[0]), ml1 = __bfloat1622float2(mlb[1]);
    float2 hl0 = __bfloat1622float2(hlb[0]), hl1 = __bfloat1622float2(hlb[1]);
    float2 mh0 = __bfloat1622float2(mhb[0]), mh1 = __bfloat1622float2(mhb[1]);
    float2 hh0 = __bfloat1622float2(hhb[0]), hh1 = __bfloat1622float2(hhb[1]);

    uint2 klo_out, khi_out;
    klo_out.x = pack_bf16x2(
        (ml0.x - hl0.x) + (2.0f * hl0.x * INV_15) * (float)(pk & 0x0F),
        (ml0.y - hl0.y) + (2.0f * hl0.y * INV_15) * (float)((pk >> 8) & 0x0F));
    klo_out.y = pack_bf16x2(
        (ml1.x - hl1.x) + (2.0f * hl1.x * INV_15) * (float)((pk >> 16) & 0x0F),
        (ml1.y - hl1.y) + (2.0f * hl1.y * INV_15) * (float)((pk >> 24) & 0x0F));
    khi_out.x = pack_bf16x2(
        (mh0.x - hh0.x) + (2.0f * hh0.x * INV_15) * (float)((pk >> 4) & 0x0F),
        (mh0.y - hh0.y) + (2.0f * hh0.y * INV_15) * (float)((pk >> 12) & 0x0F));
    khi_out.y = pack_bf16x2(
        (mh1.x - hh1.x) + (2.0f * hh1.x * INV_15) * (float)((pk >> 20) & 0x0F),
        (mh1.y - hh1.y) + (2.0f * hh1.y * INV_15) * (float)((pk >> 28) & 0x0F));

    *reinterpret_cast<uint2*>(s_K + tok * K_STRIDE + c0) = klo_out;
    *reinterpret_cast<uint2*>(s_K + tok * K_STRIDE + D_HALF + c0) = khi_out;

    s_VT[(c0 + 0) * VT_STRIDE + tok] = __float2bfloat16_rn(fmaf(vsl, (float)(pv & 0x0F), vml));
    s_VT[(c0 + 1) * VT_STRIDE + tok] = __float2bfloat16_rn(fmaf(vsl, (float)((pv >> 8) & 0x0F), vml));
    s_VT[(c0 + 2) * VT_STRIDE + tok] = __float2bfloat16_rn(fmaf(vsl, (float)((pv >> 16) & 0x0F), vml));
    s_VT[(c0 + 3) * VT_STRIDE + tok] = __float2bfloat16_rn(fmaf(vsl, (float)((pv >> 24) & 0x0F), vml));
    s_VT[(D_HALF + c0 + 0) * VT_STRIDE + tok] = __float2bfloat16_rn(fmaf(vsh, (float)((pv >> 4) & 0x0F), vmh));
    s_VT[(D_HALF + c0 + 1) * VT_STRIDE + tok] = __float2bfloat16_rn(fmaf(vsh, (float)((pv >> 12) & 0x0F), vmh));
    s_VT[(D_HALF + c0 + 2) * VT_STRIDE + tok] = __float2bfloat16_rn(fmaf(vsh, (float)((pv >> 20) & 0x0F), vmh));
    s_VT[(D_HALF + c0 + 3) * VT_STRIDE + tok] = __float2bfloat16_rn(fmaf(vsh, (float)((pv >> 28) & 0x0F), vmh));
}

__device__ __forceinline__ void dequant_4bytes_to_fp8_smem(
    const uint8_t* __restrict__ kqp,
    const uint8_t* __restrict__ vqp,
    const __nv_bfloat16* __restrict__ pmp,
    const __nv_bfloat16* __restrict__ php,
    float vml, float vsl, float vmh, float vsh,
    int tok, int ptok, int c0,
    uint8_t* s_K,
    uint8_t* s_VT
) {
    uint32_t pk = *reinterpret_cast<const uint32_t*>(kqp + tok * D_HALF + c0);
    uint32_t pv = *reinterpret_cast<const uint32_t*>(vqp + tok * D_HALF + c0);

    uint2 ml_u2 = __ldg(reinterpret_cast<const uint2*>(pmp + c0));
    uint2 hl_u2 = __ldg(reinterpret_cast<const uint2*>(php + c0));
    uint2 mh_u2 = __ldg(reinterpret_cast<const uint2*>(pmp + D_HALF + c0));
    uint2 hh_u2 = __ldg(reinterpret_cast<const uint2*>(php + D_HALF + c0));

    const __nv_bfloat162* mlb = reinterpret_cast<const __nv_bfloat162*>(&ml_u2);
    const __nv_bfloat162* hlb = reinterpret_cast<const __nv_bfloat162*>(&hl_u2);
    const __nv_bfloat162* mhb = reinterpret_cast<const __nv_bfloat162*>(&mh_u2);
    const __nv_bfloat162* hhb = reinterpret_cast<const __nv_bfloat162*>(&hh_u2);

    float2 ml0 = __bfloat1622float2(mlb[0]), ml1 = __bfloat1622float2(mlb[1]);
    float2 hl0 = __bfloat1622float2(hlb[0]), hl1 = __bfloat1622float2(hlb[1]);
    float2 mh0 = __bfloat1622float2(mhb[0]), mh1 = __bfloat1622float2(mhb[1]);
    float2 hh0 = __bfloat1622float2(hhb[0]), hh1 = __bfloat1622float2(hhb[1]);

    uint32_t klo = pack_e4m3x4(
        (ml0.x - hl0.x) + (2.0f * hl0.x * INV_15) * (float)(pk & 0x0F),
        (ml0.y - hl0.y) + (2.0f * hl0.y * INV_15) * (float)((pk >> 8) & 0x0F),
        (ml1.x - hl1.x) + (2.0f * hl1.x * INV_15) * (float)((pk >> 16) & 0x0F),
        (ml1.y - hl1.y) + (2.0f * hl1.y * INV_15) * (float)((pk >> 24) & 0x0F));
    uint32_t khi = pack_e4m3x4(
        (mh0.x - hh0.x) + (2.0f * hh0.x * INV_15) * (float)((pk >> 4) & 0x0F),
        (mh0.y - hh0.y) + (2.0f * hh0.y * INV_15) * (float)((pk >> 12) & 0x0F),
        (mh1.x - hh1.x) + (2.0f * hh1.x * INV_15) * (float)((pk >> 20) & 0x0F),
        (mh1.y - hh1.y) + (2.0f * hh1.y * INV_15) * (float)((pk >> 28) & 0x0F));

    *reinterpret_cast<uint32_t*>(s_K + tok * K_FP8_STRIDE + c0) = klo;
    *reinterpret_cast<uint32_t*>(s_K + tok * K_FP8_STRIDE + D_HALF + c0) = khi;

    s_VT[(c0 + 0) * VT_FP8_STRIDE + ptok] = to_e4m3(fmaf(vsl, (float)(pv & 0x0F), vml));
    s_VT[(c0 + 1) * VT_FP8_STRIDE + ptok] = to_e4m3(fmaf(vsl, (float)((pv >> 8) & 0x0F), vml));
    s_VT[(c0 + 2) * VT_FP8_STRIDE + ptok] = to_e4m3(fmaf(vsl, (float)((pv >> 16) & 0x0F), vml));
    s_VT[(c0 + 3) * VT_FP8_STRIDE + ptok] = to_e4m3(fmaf(vsl, (float)((pv >> 24) & 0x0F), vml));
    s_VT[(D_HALF + c0 + 0) * VT_FP8_STRIDE + ptok] = to_e4m3(fmaf(vsh, (float)((pv >> 4) & 0x0F), vmh));
    s_VT[(D_HALF + c0 + 1) * VT_FP8_STRIDE + ptok] = to_e4m3(fmaf(vsh, (float)((pv >> 12) & 0x0F), vmh));
    s_VT[(D_HALF + c0 + 2) * VT_FP8_STRIDE + ptok] = to_e4m3(fmaf(vsh, (float)((pv >> 20) & 0x0F), vmh));
    s_VT[(D_HALF + c0 + 3) * VT_FP8_STRIDE + ptok] = to_e4m3(fmaf(vsh, (float)((pv >> 28) & 0x0F), vmh));
}

// =====================================================================
// Kernel 1A (v9_fused_sink): Double-buffered FP8 m16n8k32 + fused BF16 TC sink/tail/draft in split 0
//   Union SMEM: max(FP8 DB 21,504 B, BF16 18,944 B) = 21,504 B (21.0 KB, 2 CTAs/SM on <8,2>!)
//   ZERO standalone Kernel 0 launch, NS reduce slots!
// =====================================================================
template <int WARPS, int MIN_BLOCKS>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLOCKS)
dualuse_spec_fp8_direct_stage1(
    const __nv_bfloat16* __restrict__ Q_spec,
    const __nv_bfloat16* __restrict__ K_spec,
    const __nv_bfloat16* __restrict__ V_spec,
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
    const int32_t* __restrict__ Active_slots,
    const int32_t* __restrict__ Seq_lens,
    const int32_t* __restrict__ Block_table,
    const int32_t* __restrict__ ozaki_flag,
    const int32_t* __restrict__ spec_ozaki_flag,
    float* __restrict__ Mid_m,
    float* __restrict__ Mid_l,
    float* __restrict__ Mid_o,
    int bt_stride_s, int H_kv, int G, int q_len,
    int NS, int ns_stride, float sm_scale_log2, int ozaki_mode
) {
    if (ozaki_mode == 2 && need_bf16_fallback(ozaki_flag, spec_ozaki_flag)) return;

    constexpr int Q_PER_CTA = WARPS * 16;
    __shared__ __align__(16) union {
        struct {
            uint8_t s_K[2][PS * K_FP8_STRIDE];
            uint8_t s_VT[2][D_FULL * VT_FP8_STRIDE];
        } fp8;
        struct {
            __nv_bfloat16 s_K[PS * K_STRIDE];
            __nv_bfloat16 s_VT[D_FULL * VT_STRIDE];
        } bf16;
    } smem;

    int bh = blockIdx.x;
    int split_id = blockIdx.y;
    int i_start, i_end;
    uint32_t flags;
    {
        int GQ = G * q_len;
        int b = bh / H_kv;
        int tid = threadIdx.x;
        int warp_id = tid >> 5;
        int lane = tid & 31;
        int groupID = lane >> 2;
        int tid_g = lane & 3;
        int gq_base = blockIdx.z * Q_PER_CTA + warp_id * 16;
        int r0 = gq_base + groupID;
        int r1 = r0 + 8;
        flags = (r0 < GQ ? 1u : 0u) | (r1 < GQ ? 2u : 0u) | (gq_base < GQ ? 4u : 0u);

        int slot = Active_slots[b];
        if (slot < 0) {
            if (tid_g == 0) {
                size_t mb = ((size_t)bh * ns_stride + split_id) * GQ;
                if (flags & 1u) { Mid_m[mb + r0] = -INFINITY; Mid_l[mb + r0] = 0.0f; }
                if (flags & 2u) { Mid_m[mb + r1] = -INFINITY; Mid_l[mb + r1] = 0.0f; }
            }
            return;
        }

        int seq_len = Seq_lens[b];
        int num_full = seq_len / PS;
        int total_items = (num_full > 1) ? (num_full - 1) : 0;
        compute_balanced_split(total_items, NS, split_id, i_start, i_end);

        if (i_start >= i_end && split_id != 0) {
            if (tid_g == 0) {
                size_t mb = ((size_t)bh * ns_stride + split_id) * GQ;
                if (flags & 1u) { Mid_m[mb + r0] = -INFINITY; Mid_l[mb + r0] = 0.0f; }
                if (flags & 2u) { Mid_m[mb + r1] = -INFINITY; Mid_l[mb + r1] = 0.0f; }
            }
            return;
        }
    }

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    if (i_start < i_end) {
        int h_kv = bh % H_kv;
        int tid = threadIdx.x;
        int warp_id = tid >> 5;
        int lane = tid & 31;
        int groupID = lane >> 2;
        int tid_g = lane & 3;
        int b_fp8 = bh / H_kv;
        int slot_fp8 = Active_slots[b_fp8];
        // Preload Q ONCE into 16 registers q_a[4][4] (scoped inside loop block so regs free before sink/tail/draft!)
        uint32_t q_a[4][4];
        float qs_log2_0 = 0.0f, qs_log2_1 = 0.0f;
        if (flags & 4u) {
            int gq_base = blockIdx.z * Q_PER_CTA + warp_id * 16;
            int r0 = gq_base + groupID;
            int r1 = r0 + 8;
            int H_q = H_kv * G;
            const __nv_bfloat16* qp0 = nullptr;
            const __nv_bfloat16* qp1 = nullptr;
            if (flags & 1u) {
                int g0 = r0 / q_len;
                int qi0 = r0 - g0 * q_len;
                qp0 = Q_spec + (((size_t)b_fp8 * q_len + qi0) * H_q + (h_kv * G + g0)) * D_FULL;
            }
            if (flags & 2u) {
                int g1 = r1 / q_len;
                int qi1 = r1 - g1 * q_len;
                qp1 = Q_spec + (((size_t)b_fp8 * q_len + qi1) * H_q + (h_kv * G + g1)) * D_FULL;
            }

            float qm0 = 0.0f, qm1 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c_lo = ks * 32 + tid_g * 4;
                int c_hi = c_lo + 16;
                if (flags & 1u) {
                    uint2 u0 = *reinterpret_cast<const uint2*>(qp0 + c_lo);
                    uint2 u2 = *reinterpret_cast<const uint2*>(qp0 + c_hi);
                    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
                    float2 f0a = __bfloat1622float2(b0[0]), f0b = __bfloat1622float2(b0[1]);
                    float2 f2a = __bfloat1622float2(b2[0]), f2b = __bfloat1622float2(b2[1]);
                    qm0 = fmaxf(qm0, fmaxf(fmaxf(fabsf(f0a.x), fabsf(f0a.y)), fmaxf(fabsf(f0b.x), fabsf(f0b.y))));
                    qm0 = fmaxf(qm0, fmaxf(fmaxf(fabsf(f2a.x), fabsf(f2a.y)), fmaxf(fabsf(f2b.x), fabsf(f2b.y))));
                }
                if (flags & 2u) {
                    uint2 u1 = *reinterpret_cast<const uint2*>(qp1 + c_lo);
                    uint2 u3 = *reinterpret_cast<const uint2*>(qp1 + c_hi);
                    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
                    const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
                    float2 f1a = __bfloat1622float2(b1[0]), f1b = __bfloat1622float2(b1[1]);
                    float2 f3a = __bfloat1622float2(b3[0]), f3b = __bfloat1622float2(b3[1]);
                    qm1 = fmaxf(qm1, fmaxf(fmaxf(fabsf(f1a.x), fabsf(f1a.y)), fmaxf(fabsf(f1b.x), fabsf(f1b.y))));
                    qm1 = fmaxf(qm1, fmaxf(fmaxf(fabsf(f3a.x), fabsf(f3a.y)), fmaxf(fabsf(f3b.x), fabsf(f3b.y))));
                }
            }
            qm0 = fmaxf(qm0, __shfl_xor_sync(0xffffffff, qm0, 2));
            qm0 = fmaxf(qm0, __shfl_xor_sync(0xffffffff, qm0, 1));
            qm1 = fmaxf(qm1, __shfl_xor_sync(0xffffffff, qm1, 2));
            qm1 = fmaxf(qm1, __shfl_xor_sync(0xffffffff, qm1, 1));

            float inv_q0 = (qm0 > 0.0f) ? (448.0f / qm0) : 0.0f;
            float inv_q1 = (qm1 > 0.0f) ? (448.0f / qm1) : 0.0f;
            qs_log2_0 = (qm0 * (1.0f / 448.0f)) * sm_scale_log2;
            qs_log2_1 = (qm1 * (1.0f / 448.0f)) * sm_scale_log2;

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c_lo = ks * 32 + tid_g * 4;
                int c_hi = c_lo + 16;
                if (flags & 1u) {
                    uint2 u0 = *reinterpret_cast<const uint2*>(qp0 + c_lo);
                    uint2 u2 = *reinterpret_cast<const uint2*>(qp0 + c_hi);
                    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
                    float2 f0a = __bfloat1622float2(b0[0]), f0b = __bfloat1622float2(b0[1]);
                    float2 f2a = __bfloat1622float2(b2[0]), f2b = __bfloat1622float2(b2[1]);
                    q_a[ks][0] = pack_e4m3x4(f0a.x * inv_q0, f0a.y * inv_q0, f0b.x * inv_q0, f0b.y * inv_q0);
                    q_a[ks][2] = pack_e4m3x4(f2a.x * inv_q0, f2a.y * inv_q0, f2b.x * inv_q0, f2b.y * inv_q0);
                } else {
                    q_a[ks][0] = 0u; q_a[ks][2] = 0u;
                }
                if (flags & 2u) {
                    uint2 u1 = *reinterpret_cast<const uint2*>(qp1 + c_lo);
                    uint2 u3 = *reinterpret_cast<const uint2*>(qp1 + c_hi);
                    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
                    const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
                    float2 f1a = __bfloat1622float2(b1[0]), f1b = __bfloat1622float2(b1[1]);
                    float2 f3a = __bfloat1622float2(b3[0]), f3b = __bfloat1622float2(b3[1]);
                    q_a[ks][1] = pack_e4m3x4(f1a.x * inv_q1, f1a.y * inv_q1, f1b.x * inv_q1, f1b.y * inv_q1);
                    q_a[ks][3] = pack_e4m3x4(f3a.x * inv_q1, f3a.y * inv_q1, f3b.x * inv_q1, f3b.y * inv_q1);
                } else {
                    q_a[ks][1] = 0u; q_a[ks][3] = 0u;
                }
            }
        }

        const int32_t* bt_row = Block_table + (size_t)slot_fp8 * bt_stride_s + 1 + i_start;
        const size_t kq_page_stride = (size_t)H_kv * PS * D_HALF;
        const size_t pm_page_stride = (size_t)H_kv * D_FULL;
        const size_t vm_page_stride = (size_t)H_kv * PS;
        int n_pages = i_end - i_start;

        {
            int d_tok  = (WARPS == 16) ? (tid >> 4) : (tid >> 3);
            int d_ptok = perm_tok32(d_tok);
            int d_c0   = (WARPS == 16) ? ((tid & 15) * 4) : ((tid & 7) * 8);
            int phys = bt_row[0];
            const uint8_t* kqp = K_q + (size_t)phys * kq_page_stride + (size_t)h_kv * PS * D_HALF;
            const uint8_t* vqp = V_q + (size_t)phys * kq_page_stride + (size_t)h_kv * PS * D_HALF;
            const __nv_bfloat16* pmp = Page_mid + (size_t)phys * pm_page_stride + (size_t)h_kv * D_FULL;
            const __nv_bfloat16* php = Page_half + (size_t)phys * pm_page_stride + (size_t)h_kv * D_FULL;
            size_t vm_off = (size_t)phys * vm_page_stride + (size_t)h_kv * PS + d_tok;
            float vml = __bfloat162float(__ldg(&V_min_lo[vm_off]));
            float vsl = __bfloat162float(__ldg(&V_scale_lo[vm_off]));
            float vmh = __bfloat162float(__ldg(&V_min_hi[vm_off]));
            float vsh = __bfloat162float(__ldg(&V_scale_hi[vm_off]));
            dequant_4bytes_to_fp8_smem(kqp, vqp, pmp, php, vml, vsl, vmh, vsh, d_tok, d_ptok, d_c0, smem.fp8.s_K[0], smem.fp8.s_VT[0]);
            if constexpr (WARPS == 8) {
                dequant_4bytes_to_fp8_smem(kqp, vqp, pmp, php, vml, vsl, vmh, vsh, d_tok, d_ptok, d_c0 + 4, smem.fp8.s_K[0], smem.fp8.s_VT[0]);
            }
        }
        __syncthreads();

        for (int p = 0; p < n_pages; ++p) {
            int cur = p & 1;
            int nxt = cur ^ 1;

            if (p + 1 < n_pages) {
                int d_tok  = (WARPS == 16) ? (tid >> 4) : (tid >> 3);
                int d_ptok = perm_tok32(d_tok);
                int d_c0   = (WARPS == 16) ? ((tid & 15) * 4) : ((tid & 7) * 8);
                int phys_nxt = bt_row[p + 1];
                const uint8_t* kqp = K_q + (size_t)phys_nxt * kq_page_stride + (size_t)h_kv * PS * D_HALF;
                const uint8_t* vqp = V_q + (size_t)phys_nxt * kq_page_stride + (size_t)h_kv * PS * D_HALF;
                const __nv_bfloat16* pmp = Page_mid + (size_t)phys_nxt * pm_page_stride + (size_t)h_kv * D_FULL;
                const __nv_bfloat16* php = Page_half + (size_t)phys_nxt * pm_page_stride + (size_t)h_kv * D_FULL;
                size_t vm_off = (size_t)phys_nxt * vm_page_stride + (size_t)h_kv * PS + d_tok;
                float vml = __bfloat162float(__ldg(&V_min_lo[vm_off]));
                float vsl = __bfloat162float(__ldg(&V_scale_lo[vm_off]));
                float vmh = __bfloat162float(__ldg(&V_min_hi[vm_off]));
                float vsh = __bfloat162float(__ldg(&V_scale_hi[vm_off]));
                dequant_4bytes_to_fp8_smem(kqp, vqp, pmp, php, vml, vsl, vmh, vsh, d_tok, d_ptok, d_c0, smem.fp8.s_K[nxt], smem.fp8.s_VT[nxt]);
                if constexpr (WARPS == 8) {
                    dequant_4bytes_to_fp8_smem(kqp, vqp, pmp, php, vml, vsl, vmh, vsh, d_tok, d_ptok, d_c0 + 4, smem.fp8.s_K[nxt], smem.fp8.s_VT[nxt]);
                }
            }

            if (flags & 4u) {
                int lm_r8     = lane & 7;
                int lm_b_tile = lane >> 4;
                int lm_b_col  = ((lane >> 3) & 1) * 16;

                float s[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    s[nt][0] = 0.0f; s[nt][1] = 0.0f;
                    s[nt][2] = 0.0f; s[nt][3] = 0.0f;
                }
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int k_off = ks * 32 + lm_b_col;
                    #pragma unroll
                    for (int nt2 = 0; nt2 < 4; nt2 += 2) {
                        uint32_t b_all[4];
                        int k_tok = (nt2 + lm_b_tile) * 8 + lm_r8;
                        ldmatrix_x4(b_all, smem.fp8.s_K[cur] + k_tok * K_FP8_STRIDE + k_off);
                        mma_m16n8k32_e4m3_f32(s[nt2 + 0], q_a[ks], &b_all[0], s[nt2 + 0]);
                        mma_m16n8k32_e4m3_f32(s[nt2 + 1], q_a[ks], &b_all[2], s[nt2 + 1]);
                    }
                }

                float mc0 = -INFINITY, mc1 = -INFINITY;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    s[nt][0] *= qs_log2_0; s[nt][1] *= qs_log2_0;
                    s[nt][2] *= qs_log2_1; s[nt][3] *= qs_log2_1;
                    mc0 = fmaxf(mc0, fmaxf(s[nt][0], s[nt][1]));
                    mc1 = fmaxf(mc1, fmaxf(s[nt][2], s[nt][3]));
                }
                mc0 = fmaxf(mc0, __shfl_xor_sync(0xffffffff, mc0, 2));
                mc0 = fmaxf(mc0, __shfl_xor_sync(0xffffffff, mc0, 1));
                mc1 = fmaxf(mc1, __shfl_xor_sync(0xffffffff, mc1, 2));
                mc1 = fmaxf(mc1, __shfl_xor_sync(0xffffffff, mc1, 1));

                float m_new0 = fmaxf(m0, mc0);
                float m_new1 = fmaxf(m1, mc1);
                float al0 = (m0 == -INFINITY) ? 0.0f : exp2f(m0 - m_new0);
                float al1 = (m1 == -INFINITY) ? 0.0f : exp2f(m1 - m_new1);

                float ls0 = 0.0f, ls1 = 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    s[nt][0] = exp2f(s[nt][0] - m_new0);
                    s[nt][1] = exp2f(s[nt][1] - m_new0);
                    s[nt][2] = exp2f(s[nt][2] - m_new1);
                    s[nt][3] = exp2f(s[nt][3] - m_new1);
                    ls0 += s[nt][0] + s[nt][1];
                    ls1 += s[nt][2] + s[nt][3];
                }
                ls0 += __shfl_xor_sync(0xffffffff, ls0, 2);
                ls0 += __shfl_xor_sync(0xffffffff, ls0, 1);
                ls1 += __shfl_xor_sync(0xffffffff, ls1, 2);
                ls1 += __shfl_xor_sync(0xffffffff, ls1, 1);

                m0 = m_new0; m1 = m_new1;
                l0 = l0 * al0 + ls0;
                l1 = l1 * al1 + ls1;

                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    o_acc[nt][0] *= al0; o_acc[nt][1] *= al0;
                    o_acc[nt][2] *= al1; o_acc[nt][3] *= al1;
                }

                uint32_t p_a[4];
                p_a[0] = pack_e4m3x4(s[0][0] * 256.0f, s[0][1] * 256.0f, s[1][0] * 256.0f, s[1][1] * 256.0f);
                p_a[1] = pack_e4m3x4(s[0][2] * 256.0f, s[0][3] * 256.0f, s[1][2] * 256.0f, s[1][3] * 256.0f);
                p_a[2] = pack_e4m3x4(s[2][0] * 256.0f, s[2][1] * 256.0f, s[3][0] * 256.0f, s[3][1] * 256.0f);
                p_a[3] = pack_e4m3x4(s[2][2] * 256.0f, s[2][3] * 256.0f, s[3][2] * 256.0f, s[3][3] * 256.0f);

                #pragma unroll
                for (int nt2 = 0; nt2 < 16; nt2 += 2) {
                    uint32_t b_all[4];
                    int v_dim = (nt2 + lm_b_tile) * 8 + lm_r8;
                    ldmatrix_x4(b_all, smem.fp8.s_VT[cur] + v_dim * VT_FP8_STRIDE + lm_b_col);
                    mma_m16n8k32_e4m3_f32(o_acc[nt2 + 0], p_a, &b_all[0], o_acc[nt2 + 0]);
                    mma_m16n8k32_e4m3_f32(o_acc[nt2 + 1], p_a, &b_all[2], o_acc[nt2 + 1]);
                }
            }
            __syncthreads();
        }

        // Undo P * 256.0f scaling BEFORE fusing exact BF16 sink/tail/draft
        constexpr float INV_256 = 1.0f / 256.0f;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] *= INV_256; o_acc[nt][1] *= INV_256;
            o_acc[nt][2] *= INV_256; o_acc[nt][3] *= INV_256;
        }
    }

    // Fused exact BF16 TC Sink + Tail + Causal Draft in split_id == 0 (zero Kernel 0 launch!)
    if (split_id == 0) {
        int h_kv = bh % H_kv;
        int tid = threadIdx.x;
        int warp_id = tid >> 5;
        int lane = tid & 31;
        int groupID = lane >> 2;
        int tid_g = lane & 3;
        int b_ep = bh / H_kv;
        int sl_ep = Active_slots[b_ep];
        int s_len_ep = Seq_lens[b_ep];
        int nf_ep = s_len_ep / PS;
        int ep_r0 = blockIdx.z * Q_PER_CTA + warp_id * 16 + groupID;
        int ep_r1 = ep_r0 + 8;
        int H_q = H_kv * G;
        const __nv_bfloat16* qp0 = nullptr;
        const __nv_bfloat16* qp1 = nullptr;
        int qi0 = -1, qi1 = -1;
        if (flags & 1u) {
            int g0 = ep_r0 / q_len;
            qi0 = ep_r0 - g0 * q_len;
            qp0 = Q_spec + (((size_t)b_ep * q_len + qi0) * H_q + (h_kv * G + g0)) * D_FULL;
        }
        if (flags & 2u) {
            int g1 = ep_r1 / q_len;
            qi1 = ep_r1 - g1 * q_len;
            qp1 = Q_spec + (((size_t)b_ep * q_len + qi1) * H_q + (h_kv * G + g1)) * D_FULL;
        }
        int tail = s_len_ep - nf_ep * PS;
        const size_t st_slot_stride = (size_t)H_kv * PS * D_FULL;
        int sink_valid = (nf_ep > 0) ? PS : tail;

        if (sink_valid > 0) {
            process_bf16_tc_chunk_direct_q<WARPS>(
                Sink_k + (size_t)sl_ep * st_slot_stride + (size_t)h_kv * PS * D_FULL,
                Sink_v + (size_t)sl_ep * st_slot_stride + (size_t)h_kv * PS * D_FULL,
                qp0, qp1, D_FULL, sink_valid, -1, qi0, qi1,
                tid, lane, tid_g, flags, sm_scale_log2, smem.bf16.s_K, smem.bf16.s_VT,
                m0, m1, l0, l1, o_acc);
        }
        if (nf_ep > 0 && tail > 0) {
            process_bf16_tc_chunk_direct_q<WARPS>(
                Tail_k + (size_t)sl_ep * st_slot_stride + (size_t)h_kv * PS * D_FULL,
                Tail_v + (size_t)sl_ep * st_slot_stride + (size_t)h_kv * PS * D_FULL,
                qp0, qp1, D_FULL, tail, -1, qi0, qi1,
                tid, lane, tid_g, flags, sm_scale_log2, smem.bf16.s_K, smem.bf16.s_VT,
                m0, m1, l0, l1, o_acc);
        }
        int spec_tok_stride = H_kv * D_FULL;
        const __nv_bfloat16* kd_base = K_spec + ((size_t)b_ep * q_len * H_kv + h_kv) * D_FULL;
        const __nv_bfloat16* vd_base = V_spec + ((size_t)b_ep * q_len * H_kv + h_kv) * D_FULL;
        for (int base = 0; base < q_len; base += 32) {
            int chunk = min(32, q_len - base);
            process_bf16_tc_chunk_direct_q<WARPS>(
                kd_base + (size_t)base * spec_tok_stride,
                vd_base + (size_t)base * spec_tok_stride,
                qp0, qp1, spec_tok_stride, chunk, base, qi0, qi1,
                tid, lane, tid_g, flags, sm_scale_log2, smem.bf16.s_K, smem.bf16.s_VT,
                m0, m1, l0, l1, o_acc);
        }
    }

    int GQ = G * q_len;
    int tid_ep = threadIdx.x;
    int warp_id_ep = tid_ep >> 5;
    int lane_ep = tid_ep & 31;
    int groupID_ep = lane_ep >> 2;
    int tid_g_ep = lane_ep & 3;
    size_t mid_base = ((size_t)bh * ns_stride + split_id) * GQ;
    int ep_r0 = blockIdx.z * Q_PER_CTA + warp_id_ep * 16 + groupID_ep;
    int ep_r1 = ep_r0 + 8;
    if (tid_g_ep == 0) {
        if (flags & 1u) { Mid_m[mid_base + ep_r0] = m0; Mid_l[mid_base + ep_r0] = l0; }
        if (flags & 2u) { Mid_m[mid_base + ep_r1] = m1; Mid_l[mid_base + ep_r1] = l1; }
    }
    if (flags & 1u) {
        float* op0 = Mid_o + (mid_base + ep_r0) * D_FULL;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int c = nt * 8 + tid_g_ep * 2;
            op0[c]     = o_acc[nt][0];
            op0[c + 1] = o_acc[nt][1];
        }
    }
    if (flags & 2u) {
        float* op1 = Mid_o + (mid_base + ep_r1) * D_FULL;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int c = nt * 8 + tid_g_ep * 2;
            op1[c]     = o_acc[nt][2];
            op1[c + 1] = o_acc[nt][3];
        }
    }
}

// =====================================================================
// Kernel 1B (v5_mma_sq_ldm): s_Q + ldmatrix.x4 + BF16->FP32 m16n8k16
//   Serves as exact zero-sync OZAKI_Q fallback (±200 DC & Alt outlier safe!).
//   Dynamic opt-in SMEM:
//     s_K  [32 * 136]        =  8,704 B
//     s_VT [128 * 40]        = 10,240 B
//     s_Q  [Q_PER_CTA * 136] = 34,816 B (W=8) / 69,632 B (W=16)
//   Total: 53.8 KB (W=8) / 88.6 KB (W=16) -> fits GB10 99 KB opt-in!
// =====================================================================
template <int WARPS, int MIN_BLOCKS>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLOCKS)
dualuse_spec_mma_sq_ldm_stage1(
    const __nv_bfloat16* __restrict__ Q_spec,
    const __nv_bfloat16* __restrict__ K_spec,
    const __nv_bfloat16* __restrict__ V_spec,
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
    const int32_t* __restrict__ Active_slots,
    const int32_t* __restrict__ Seq_lens,
    const int32_t* __restrict__ Block_table,
    const int32_t* __restrict__ ozaki_flag,
    const int32_t* __restrict__ spec_ozaki_flag,
    float* __restrict__ Mid_m,
    float* __restrict__ Mid_l,
    float* __restrict__ Mid_o,
    int bt_stride_s, int H_kv, int G, int q_len,
    int NS, int ns_stride, float sm_scale_log2, int ozaki_mode
) {
    if (ozaki_mode == 2 && !need_bf16_fallback(ozaki_flag, spec_ozaki_flag)) return;

    constexpr int Q_PER_CTA = WARPS * 16;
    extern __shared__ __nv_bfloat16 smem_raw[];
    __nv_bfloat16* s_K  = smem_raw;                               // [32, 136]
    __nv_bfloat16* s_VT = s_K + PS * K_STRIDE;                    // [128, 40]
    __nv_bfloat16* s_Q  = s_VT + D_FULL * VT_STRIDE;              // [Q_PER_CTA, 136]

    int bh = blockIdx.x;
    int split_id = blockIdx.y;
    int gq_chunk = blockIdx.z;
    int b = bh / H_kv;
    int h_kv = bh % H_kv;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;  // 0..7
    int tid_g = lane & 3;     // 0..3

    int GQ = G * q_len;
    int w_gq_base = warp_id * 16;
    int gq_base = gq_chunk * Q_PER_CTA + w_gq_base;
    int r0 = gq_base + groupID;
    int r1 = r0 + 8;
    bool valid0 = (r0 < GQ);
    bool valid1 = (r1 < GQ);
    bool active_warp = (gq_base < GQ);

    size_t mid_base = ((size_t)bh * ns_stride + split_id) * GQ;
    int slot = Active_slots[b];
    if (slot < 0) {
        if (tid_g == 0) {
            if (valid0) { Mid_m[mid_base + r0] = -INFINITY; Mid_l[mid_base + r0] = 0.0f; }
            if (valid1) { Mid_m[mid_base + r1] = -INFINITY; Mid_l[mid_base + r1] = 0.0f; }
        }
        return;
    }

    int seq_len = Seq_lens[b];
    int num_full = seq_len / PS;
    int total_items = (num_full > 1) ? (num_full - 1) : 0;
    int i_start, i_end;
    compute_balanced_split(total_items, NS, split_id, i_start, i_end);

    if (i_start >= i_end && split_id != 0) {
        if (tid_g == 0) {
            if (valid0) { Mid_m[mid_base + r0] = -INFINITY; Mid_l[mid_base + r0] = 0.0f; }
            if (valid1) { Mid_m[mid_base + r1] = -INFINITY; Mid_l[mid_base + r1] = 0.0f; }
        }
        return;
    }

    // Cooperative ONE-TIME Q load -> s_Q (ZERO Q LDG inside page loop!)
    int H_q = H_kv * G;
    constexpr int NUM_THREADS = WARPS * 32;
    for (int row = warp_id; row < Q_PER_CTA; row += WARPS) {
        int gq = gq_chunk * Q_PER_CTA + row;
        uint4 qv = make_uint4(0, 0, 0, 0);
        if (gq < GQ) {
            int g = gq / q_len;
            int qi = gq - g * q_len;
            const __nv_bfloat16* qp = Q_spec + (((size_t)b * q_len + qi) * H_q + (h_kv * G + g)) * D_FULL;
            // 32 lanes -> 16 lanes cover 128 BF16 (8 BF16 = 16 B = uint4 per lane)
            if (lane < 16) {
                qv = *reinterpret_cast<const uint4*>(qp + lane * 8);
            }
        }
        if (lane < 16) {
            *reinterpret_cast<uint4*>(s_Q + row * Q_STRIDE + lane * 8) = qv;
        }
    }
    (void)NUM_THREADS;

    // Precompute ldmatrix.x4 lane indices
    int lm_r8  = lane & 7;         // 0..7
    int lm_r16 = lane & 15;        // 0..15
    int lm_h   = (lane >> 4) * 8;  // 0 or 8
    int lm_b_tile = lane >> 4;     // 0 or 1 (loads 2 consecutive m16n8 B tiles at once!)
    int lm_b_col  = ((lane >> 3) & 1) * 8;  // 0 or 8

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    const int32_t* bt_row = Block_table + (size_t)slot * bt_stride_s;
    const size_t kq_page_stride = (size_t)H_kv * PS * D_HALF;
    const size_t pm_page_stride = (size_t)H_kv * D_FULL;
    const size_t vm_page_stride = (size_t)H_kv * PS;

    int d_tok = (WARPS == 16) ? (tid >> 4) : (tid >> 3);
    int d_c0  = (WARPS == 16) ? ((tid & 15) * 4) : ((tid & 7) * 8);

    for (int idx = i_start; idx < i_end; ++idx) {
        int lp = 1 + idx;
        int phys = bt_row[lp];

        const uint8_t* kqp = K_q + (size_t)phys * kq_page_stride + (size_t)h_kv * PS * D_HALF;
        const uint8_t* vqp = V_q + (size_t)phys * kq_page_stride + (size_t)h_kv * PS * D_HALF;
        const __nv_bfloat16* pmp = Page_mid + (size_t)phys * pm_page_stride + (size_t)h_kv * D_FULL;
        const __nv_bfloat16* php = Page_half + (size_t)phys * pm_page_stride + (size_t)h_kv * D_FULL;
        size_t vm_off = (size_t)phys * vm_page_stride + (size_t)h_kv * PS + d_tok;

        float vml = __bfloat162float(__ldg(&V_min_lo[vm_off]));
        float vsl = __bfloat162float(__ldg(&V_scale_lo[vm_off]));
        float vmh = __bfloat162float(__ldg(&V_min_hi[vm_off]));
        float vsh = __bfloat162float(__ldg(&V_scale_hi[vm_off]));

        dequant_4bytes_to_smem(kqp, vqp, pmp, php, vml, vsl, vmh, vsh, d_tok, d_c0, s_K, s_VT);
        if constexpr (WARPS == 8) {
            dequant_4bytes_to_smem(kqp, vqp, pmp, php, vml, vsl, vmh, vsh, d_tok, d_c0 + 4, s_K, s_VT);
        }
        __syncthreads();

        if (active_warp) {
            // 1) Tensor Core Q @ K^T via ldmatrix.x4 (ZERO LDG, 2 B-tiles per LDSM!)
            float s[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] = 0.0f; s[nt][1] = 0.0f;
                s[nt][2] = 0.0f; s[nt][3] = 0.0f;
            }
            const __nv_bfloat16* sq_w = s_Q + (w_gq_base + lm_r16) * Q_STRIDE + lm_h;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t q_frag[4];
                ldmatrix_x4(q_frag, sq_w + ks * 16);
                #pragma unroll
                for (int nt2 = 0; nt2 < 4; nt2 += 2) {
                    uint32_t b_all[4];
                    int k_tok = (nt2 + lm_b_tile) * 8 + lm_r8;
                    ldmatrix_x4(b_all, s_K + k_tok * K_STRIDE + ks * 16 + lm_b_col);
                    mma_m16n8k16_bf16_f32(s[nt2 + 0], q_frag, &b_all[0], s[nt2 + 0]);
                    mma_m16n8k16_bf16_f32(s[nt2 + 1], q_frag, &b_all[2], s[nt2 + 1]);
                }
            }

            // 2) Scale & 4-lane online softmax
            float mc0 = -INFINITY, mc1 = -INFINITY;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] *= sm_scale_log2; s[nt][1] *= sm_scale_log2;
                s[nt][2] *= sm_scale_log2; s[nt][3] *= sm_scale_log2;
                mc0 = fmaxf(mc0, fmaxf(s[nt][0], s[nt][1]));
                mc1 = fmaxf(mc1, fmaxf(s[nt][2], s[nt][3]));
            }
            mc0 = fmaxf(mc0, __shfl_xor_sync(0xffffffff, mc0, 2));
            mc0 = fmaxf(mc0, __shfl_xor_sync(0xffffffff, mc0, 1));
            mc1 = fmaxf(mc1, __shfl_xor_sync(0xffffffff, mc1, 2));
            mc1 = fmaxf(mc1, __shfl_xor_sync(0xffffffff, mc1, 1));

            float m_new0 = fmaxf(m0, mc0);
            float m_new1 = fmaxf(m1, mc1);
            float al0 = (m0 == -INFINITY) ? 0.0f : exp2f(m0 - m_new0);
            float al1 = (m1 == -INFINITY) ? 0.0f : exp2f(m1 - m_new1);

            float ls0 = 0.0f, ls1 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] = exp2f(s[nt][0] - m_new0);
                s[nt][1] = exp2f(s[nt][1] - m_new0);
                s[nt][2] = exp2f(s[nt][2] - m_new1);
                s[nt][3] = exp2f(s[nt][3] - m_new1);
                ls0 += s[nt][0] + s[nt][1];
                ls1 += s[nt][2] + s[nt][3];
            }
            ls0 += __shfl_xor_sync(0xffffffff, ls0, 2);
            ls0 += __shfl_xor_sync(0xffffffff, ls0, 1);
            ls1 += __shfl_xor_sync(0xffffffff, ls1, 2);
            ls1 += __shfl_xor_sync(0xffffffff, ls1, 1);

            m0 = m_new0; m1 = m_new1;
            l0 = l0 * al0 + ls0;
            l1 = l1 * al1 + ls1;

            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o_acc[nt][0] *= al0; o_acc[nt][1] *= al0;
                o_acc[nt][2] *= al1; o_acc[nt][3] *= al1;
            }

            // 3) ZERO-shuffle P packing into m16n8k16 A-operand registers
            uint32_t p_a[2][4];
            p_a[0][0] = pack_bf16x2(s[0][0], s[0][1]);
            p_a[0][1] = pack_bf16x2(s[0][2], s[0][3]);
            p_a[0][2] = pack_bf16x2(s[1][0], s[1][1]);
            p_a[0][3] = pack_bf16x2(s[1][2], s[1][3]);
            p_a[1][0] = pack_bf16x2(s[2][0], s[2][1]);
            p_a[1][1] = pack_bf16x2(s[2][2], s[2][3]);
            p_a[1][2] = pack_bf16x2(s[3][0], s[3][1]);
            p_a[1][3] = pack_bf16x2(s[3][2], s[3][3]);

            // 4) Tensor Core P @ V via ldmatrix.x4 (2 B-tiles per LDSM!)
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                int t_col = kt * 16 + lm_b_col;
                #pragma unroll
                for (int nt2 = 0; nt2 < 16; nt2 += 2) {
                    uint32_t b_all[4];
                    int v_dim = (nt2 + lm_b_tile) * 8 + lm_r8;
                    ldmatrix_x4(b_all, s_VT + v_dim * VT_STRIDE + t_col);
                    mma_m16n8k16_bf16_f32(o_acc[nt2 + 0], p_a[kt], &b_all[0], o_acc[nt2 + 0]);
                    mma_m16n8k16_bf16_f32(o_acc[nt2 + 1], p_a[kt], &b_all[2], o_acc[nt2 + 1]);
                }
            }
        }
        __syncthreads();
    }

    if (split_id == 0) {
        int s_len_ep = Seq_lens[b];
        int nf_ep = s_len_ep / PS;
        int qi0 = valid0 ? (r0 % q_len) : -1;
        int qi1 = valid1 ? (r1 % q_len) : -1;
        int tail = s_len_ep - nf_ep * PS;
        const size_t st_slot_stride = (size_t)H_kv * PS * D_FULL;
        int sink_valid = (nf_ep > 0) ? PS : tail;
        if (sink_valid > 0) {
            process_bf16_tc_chunk<WARPS>(
                Sink_k + (size_t)slot * st_slot_stride + (size_t)h_kv * PS * D_FULL,
                Sink_v + (size_t)slot * st_slot_stride + (size_t)h_kv * PS * D_FULL,
                D_FULL, sink_valid, -1, qi0, qi1,
                tid, w_gq_base, lane, tid_g, lm_r8, lm_r16, lm_h, lm_b_tile, lm_b_col,
                active_warp, sm_scale_log2, s_K, s_VT, s_Q, m0, m1, l0, l1, o_acc);
        }
        if (nf_ep > 0 && tail > 0) {
            process_bf16_tc_chunk<WARPS>(
                Tail_k + (size_t)slot * st_slot_stride + (size_t)h_kv * PS * D_FULL,
                Tail_v + (size_t)slot * st_slot_stride + (size_t)h_kv * PS * D_FULL,
                D_FULL, tail, -1, qi0, qi1,
                tid, w_gq_base, lane, tid_g, lm_r8, lm_r16, lm_h, lm_b_tile, lm_b_col,
                active_warp, sm_scale_log2, s_K, s_VT, s_Q, m0, m1, l0, l1, o_acc);
        }
        int spec_tok_stride = H_kv * D_FULL;
        const __nv_bfloat16* kd_base = K_spec + ((size_t)b * q_len * H_kv + h_kv) * D_FULL;
        const __nv_bfloat16* vd_base = V_spec + ((size_t)b * q_len * H_kv + h_kv) * D_FULL;
        for (int base = 0; base < q_len; base += 32) {
            int chunk = min(32, q_len - base);
            process_bf16_tc_chunk<WARPS>(
                kd_base + (size_t)base * spec_tok_stride,
                vd_base + (size_t)base * spec_tok_stride,
                spec_tok_stride, chunk, base, qi0, qi1,
                tid, w_gq_base, lane, tid_g, lm_r8, lm_r16, lm_h, lm_b_tile, lm_b_col,
                active_warp, sm_scale_log2, s_K, s_VT, s_Q, m0, m1, l0, l1, o_acc);
        }
    }

    if (tid_g == 0) {
        if (valid0) { Mid_m[mid_base + r0] = m0; Mid_l[mid_base + r0] = l0; }
        if (valid1) { Mid_m[mid_base + r1] = m1; Mid_l[mid_base + r1] = l1; }
    }
    if (valid0) {
        float* op0 = Mid_o + (mid_base + r0) * D_FULL;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int c = nt * 8 + tid_g * 2;
            op0[c] = o_acc[nt][0];
            op0[c + 1] = o_acc[nt][1];
        }
    }
    if (valid1) {
        float* op1 = Mid_o + (mid_base + r1) * D_FULL;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int c = nt * 8 + tid_g * 2;
            op1[c] = o_acc[nt][2];
            op1[c + 1] = o_acc[nt][3];
        }
    }
}

// =====================================================================
// Kernel 2: Vectorized float4 Split-K Reduce (8 warps/CTA, 1 warp per gq row)
// =====================================================================
__global__ void dualuse_spec_reduce_kernel(
    const float* __restrict__ Mid_m,
    const float* __restrict__ Mid_l,
    const float* __restrict__ Mid_o,
    __nv_bfloat16* __restrict__ Out,
    int H_kv, int G, int q_len, int total_slots, int ns_stride
) {
    int bh = blockIdx.x;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gq = blockIdx.y * 8 + warp_id;
    int GQ = G * q_len;
    if (gq >= GQ) return;

    int b = bh / H_kv;
    int h_kv = bh % H_kv;
    int g = gq / q_len;
    int qi = gq - g * q_len;
    int H_q = H_kv * G;
    int q_head = h_kv * G + g;
    int d0 = lane * 4;

    const float* mm = Mid_m + (size_t)bh * ns_stride * GQ + gq;
    const float* ml = Mid_l + (size_t)bh * ns_stride * GQ + gq;
    const float4* mo = reinterpret_cast<const float4*>(
        Mid_o + ((size_t)bh * ns_stride * GQ + gq) * D_FULL + d0
    );
    size_t slot_stride_f4 = (size_t)GQ * (D_FULL / 4);

    float m_max = -INFINITY;
    for (int s = 0; s < total_slots; ++s) {
        m_max = fmaxf(m_max, mm[(size_t)s * GQ]);
    }
    size_t out_off = (((size_t)b * q_len + qi) * H_q + q_head) * D_FULL + d0;
    uint2* out_u2 = reinterpret_cast<uint2*>(Out + out_off);
    if (m_max == -INFINITY) {
        *out_u2 = make_uint2(0u, 0u);
        return;
    }
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int s = 0; s < total_slots; ++s) {
        float ms = mm[(size_t)s * GQ];
        if (ms > -INFINITY) {
            float w = exp2f(ms - m_max);
            l_sum += ml[(size_t)s * GQ] * w;
            float4 v = __ldg(&mo[(size_t)s * slot_stride_f4]);
            o0 = fmaf(v.x, w, o0);
            o1 = fmaf(v.y, w, o1);
            o2 = fmaf(v.z, w, o2);
            o3 = fmaf(v.w, w, o3);
        }
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint2 res;
    res.x = pack_bf16x2(o0 * inv_l, o1 * inv_l);
    res.y = pack_bf16x2(o2 * inv_l, o3 * inv_l);
    *out_u2 = res;
}

static void ensure_optin_smem() {
    static bool done = false;
    if (done) return;
    size_t smem8  = (PS * K_STRIDE + D_FULL * VT_STRIDE + 8 * 16 * Q_STRIDE) * sizeof(__nv_bfloat16);
    size_t smem16 = (PS * K_STRIDE + D_FULL * VT_STRIDE + 16 * 16 * Q_STRIDE) * sizeof(__nv_bfloat16);
    cudaFuncSetAttribute(dualuse_spec_mma_sq_ldm_stage1<8, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem8);
    cudaFuncSetAttribute(dualuse_spec_mma_sq_ldm_stage1<16, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem16);
    done = true;
}

}  // namespace

extern "C" int launch_dualuse_spec_verify(
    const void* Q_spec,
    const void* K_spec,
    const void* V_spec,
    const void* K_q,
    const void* V_q,
    const void* Page_mid,
    const void* Page_half,
    const void* V_min_lo,
    const void* V_scale_lo,
    const void* V_min_hi,
    const void* V_scale_hi,
    const void* Sink_k,
    const void* Sink_v,
    const void* Tail_k,
    const void* Tail_v,
    const void* Active_slots,
    const void* Seq_lens,
    const void* Block_table,
    const void* ozaki_flag,
    const void* spec_ozaki_flag,
    void* Mid_m,
    void* Mid_l,
    void* Mid_o,
    void* Out,
    int B, int H_kv, int G, int q_len, int bt_stride_s,
    int NS, int ns_stride, int ozaki_q, float sm_scale, size_t stream_ptr
) {
    if (B <= 0 || H_kv <= 0 || G <= 0 || q_len <= 0 || NS <= 0) return -1;
    ensure_optin_smem();

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    float sm_scale_log2 = sm_scale * LOG2E;
    int bh_total = B * H_kv;
    int GQ = G * q_len;
    const int32_t* oz_p = reinterpret_cast<const int32_t*>(ozaki_flag);
    const int32_t* soz_p = reinterpret_cast<const int32_t*>(spec_ozaki_flag);
    bool run_fp8 = (ozaki_q == 0 || ozaki_q == 2);
    bool run_bf16 = (ozaki_q == 1 || ozaki_q == 2);

    if (GQ <= 128) {
        int gq_chunks1 = (GQ + 127) / 128;
        dim3 grid1(bh_total, NS, gq_chunks1);
        if (run_fp8) {
            dualuse_spec_fp8_direct_stage1<8, 2><<<grid1, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(Q_spec),
                reinterpret_cast<const __nv_bfloat16*>(K_spec),
                reinterpret_cast<const __nv_bfloat16*>(V_spec),
                reinterpret_cast<const uint8_t*>(K_q),
                reinterpret_cast<const uint8_t*>(V_q),
                reinterpret_cast<const __nv_bfloat16*>(Page_mid),
                reinterpret_cast<const __nv_bfloat16*>(Page_half),
                reinterpret_cast<const __nv_bfloat16*>(V_min_lo),
                reinterpret_cast<const __nv_bfloat16*>(V_scale_lo),
                reinterpret_cast<const __nv_bfloat16*>(V_min_hi),
                reinterpret_cast<const __nv_bfloat16*>(V_scale_hi),
                reinterpret_cast<const __nv_bfloat16*>(Sink_k),
                reinterpret_cast<const __nv_bfloat16*>(Sink_v),
                reinterpret_cast<const __nv_bfloat16*>(Tail_k),
                reinterpret_cast<const __nv_bfloat16*>(Tail_v),
                reinterpret_cast<const int32_t*>(Active_slots),
                reinterpret_cast<const int32_t*>(Seq_lens),
                reinterpret_cast<const int32_t*>(Block_table),
                oz_p, soz_p,
                reinterpret_cast<float*>(Mid_m),
                reinterpret_cast<float*>(Mid_l),
                reinterpret_cast<float*>(Mid_o),
                bt_stride_s, H_kv, G, q_len, NS, ns_stride, sm_scale_log2, ozaki_q
            );
        }
        if (run_bf16) {
            size_t smem8 = (PS * K_STRIDE + D_FULL * VT_STRIDE + 8 * 16 * Q_STRIDE) * sizeof(__nv_bfloat16);
            dualuse_spec_mma_sq_ldm_stage1<8, 1><<<grid1, 256, smem8, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(Q_spec),
                reinterpret_cast<const __nv_bfloat16*>(K_spec),
                reinterpret_cast<const __nv_bfloat16*>(V_spec),
                reinterpret_cast<const uint8_t*>(K_q),
                reinterpret_cast<const uint8_t*>(V_q),
                reinterpret_cast<const __nv_bfloat16*>(Page_mid),
                reinterpret_cast<const __nv_bfloat16*>(Page_half),
                reinterpret_cast<const __nv_bfloat16*>(V_min_lo),
                reinterpret_cast<const __nv_bfloat16*>(V_scale_lo),
                reinterpret_cast<const __nv_bfloat16*>(V_min_hi),
                reinterpret_cast<const __nv_bfloat16*>(V_scale_hi),
                reinterpret_cast<const __nv_bfloat16*>(Sink_k),
                reinterpret_cast<const __nv_bfloat16*>(Sink_v),
                reinterpret_cast<const __nv_bfloat16*>(Tail_k),
                reinterpret_cast<const __nv_bfloat16*>(Tail_v),
                reinterpret_cast<const int32_t*>(Active_slots),
                reinterpret_cast<const int32_t*>(Seq_lens),
                reinterpret_cast<const int32_t*>(Block_table),
                oz_p, soz_p,
                reinterpret_cast<float*>(Mid_m),
                reinterpret_cast<float*>(Mid_l),
                reinterpret_cast<float*>(Mid_o),
                bt_stride_s, H_kv, G, q_len, NS, ns_stride, sm_scale_log2, ozaki_q
            );
        }
    } else {
        int gq_chunks1 = (GQ + 255) / 256;
        dim3 grid1(bh_total, NS, gq_chunks1);
        if (run_fp8) {
            dualuse_spec_fp8_direct_stage1<16, 1><<<grid1, 512, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(Q_spec),
                reinterpret_cast<const __nv_bfloat16*>(K_spec),
                reinterpret_cast<const __nv_bfloat16*>(V_spec),
                reinterpret_cast<const uint8_t*>(K_q),
                reinterpret_cast<const uint8_t*>(V_q),
                reinterpret_cast<const __nv_bfloat16*>(Page_mid),
                reinterpret_cast<const __nv_bfloat16*>(Page_half),
                reinterpret_cast<const __nv_bfloat16*>(V_min_lo),
                reinterpret_cast<const __nv_bfloat16*>(V_scale_lo),
                reinterpret_cast<const __nv_bfloat16*>(V_min_hi),
                reinterpret_cast<const __nv_bfloat16*>(V_scale_hi),
                reinterpret_cast<const __nv_bfloat16*>(Sink_k),
                reinterpret_cast<const __nv_bfloat16*>(Sink_v),
                reinterpret_cast<const __nv_bfloat16*>(Tail_k),
                reinterpret_cast<const __nv_bfloat16*>(Tail_v),
                reinterpret_cast<const int32_t*>(Active_slots),
                reinterpret_cast<const int32_t*>(Seq_lens),
                reinterpret_cast<const int32_t*>(Block_table),
                oz_p, soz_p,
                reinterpret_cast<float*>(Mid_m),
                reinterpret_cast<float*>(Mid_l),
                reinterpret_cast<float*>(Mid_o),
                bt_stride_s, H_kv, G, q_len, NS, ns_stride, sm_scale_log2, ozaki_q
            );
        }
        if (run_bf16) {
            size_t smem16 = (PS * K_STRIDE + D_FULL * VT_STRIDE + 16 * 16 * Q_STRIDE) * sizeof(__nv_bfloat16);
            dualuse_spec_mma_sq_ldm_stage1<16, 1><<<grid1, 512, smem16, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(Q_spec),
                reinterpret_cast<const __nv_bfloat16*>(K_spec),
                reinterpret_cast<const __nv_bfloat16*>(V_spec),
                reinterpret_cast<const uint8_t*>(K_q),
                reinterpret_cast<const uint8_t*>(V_q),
                reinterpret_cast<const __nv_bfloat16*>(Page_mid),
                reinterpret_cast<const __nv_bfloat16*>(Page_half),
                reinterpret_cast<const __nv_bfloat16*>(V_min_lo),
                reinterpret_cast<const __nv_bfloat16*>(V_scale_lo),
                reinterpret_cast<const __nv_bfloat16*>(V_min_hi),
                reinterpret_cast<const __nv_bfloat16*>(V_scale_hi),
                reinterpret_cast<const __nv_bfloat16*>(Sink_k),
                reinterpret_cast<const __nv_bfloat16*>(Sink_v),
                reinterpret_cast<const __nv_bfloat16*>(Tail_k),
                reinterpret_cast<const __nv_bfloat16*>(Tail_v),
                reinterpret_cast<const int32_t*>(Active_slots),
                reinterpret_cast<const int32_t*>(Seq_lens),
                reinterpret_cast<const int32_t*>(Block_table),
                oz_p, soz_p,
                reinterpret_cast<float*>(Mid_m),
                reinterpret_cast<float*>(Mid_l),
                reinterpret_cast<float*>(Mid_o),
                bt_stride_s, H_kv, G, q_len, NS, ns_stride, sm_scale_log2, ozaki_q
            );
        }
    }

    dim3 grid2(bh_total, (GQ + 7) / 8);
    dualuse_spec_reduce_kernel<<<grid2, 256, 0, stream>>>(
        reinterpret_cast<const float*>(Mid_m),
        reinterpret_cast<const float*>(Mid_l),
        reinterpret_cast<const float*>(Mid_o),
        reinterpret_cast<__nv_bfloat16*>(Out),
        H_kv, G, q_len, NS, ns_stride
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}
