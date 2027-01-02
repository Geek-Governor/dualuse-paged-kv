// Fused indirect paged gather + FP8 E4M3 -> BF16 widen kernel for Blackwell (sm_121 / sm_120).
// Single launch processes both K (blockIdx.y == 0) and V (blockIdx.y == 1) using vectorized 128-bit
// uint4 loads (16 FP8 elements) and two 128-bit uint4 stores (16 BF16 elements).
// Scale conversion is performed in FP32 with round-to-nearest-even to match PyTorch bitwise:
//   (k_fp8.float() * k_scale).to(torch.bfloat16)

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t out;
    memcpy(&out, &v, sizeof(out));
    return out;
}

__device__ __forceinline__ void widen_16_fp8_to_bf16(
    const uint4 in_v,
    const float scale,
    uint4& out_lo,
    uint4& out_hi
) {
    const __nv_fp8_e4m3* p = reinterpret_cast<const __nv_fp8_e4m3*>(&in_v);
    out_lo.x = pack_bf16x2_rn(static_cast<float>(p[0]) * scale,  static_cast<float>(p[1]) * scale);
    out_lo.y = pack_bf16x2_rn(static_cast<float>(p[2]) * scale,  static_cast<float>(p[3]) * scale);
    out_lo.z = pack_bf16x2_rn(static_cast<float>(p[4]) * scale,  static_cast<float>(p[5]) * scale);
    out_lo.w = pack_bf16x2_rn(static_cast<float>(p[6]) * scale,  static_cast<float>(p[7]) * scale);

    out_hi.x = pack_bf16x2_rn(static_cast<float>(p[8]) * scale,  static_cast<float>(p[9]) * scale);
    out_hi.y = pack_bf16x2_rn(static_cast<float>(p[10]) * scale, static_cast<float>(p[11]) * scale);
    out_hi.z = pack_bf16x2_rn(static_cast<float>(p[12]) * scale, static_cast<float>(p[13]) * scale);
    out_hi.w = pack_bf16x2_rn(static_cast<float>(p[14]) * scale, static_cast<float>(p[15]) * scale);
}

__global__ void gather_widen_fp8_e4m3_to_bf16_vec16_kernel(
    const uint8_t* __restrict__ k_fp8,
    const uint8_t* __restrict__ v_fp8,
    const int32_t* __restrict__ page_indices,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    const int chunk_pages,
    const int vec_per_page,
    const int64_t k_stride_vec16,
    const int64_t v_stride_vec16,
    const float k_scale,
    const float v_scale
) {
    const int dst_page = blockIdx.x;
    if (dst_page >= chunk_pages) return;

    const int is_v = blockIdx.y;
    const int32_t src_page = page_indices[dst_page];
    const float scale = is_v ? v_scale : k_scale;

    const int64_t src_stride = is_v ? v_stride_vec16 : k_stride_vec16;
    const size_t src_page_off = static_cast<size_t>(src_page) * static_cast<size_t>(src_stride);
    const size_t dst_page_off = static_cast<size_t>(dst_page) * static_cast<size_t>(vec_per_page);

    const uint4* __restrict__ src_u4 = reinterpret_cast<const uint4*>(is_v ? v_fp8 : k_fp8) + src_page_off;
    uint4* __restrict__ dst_u4 = reinterpret_cast<uint4*>(is_v ? v_out : k_out) + (dst_page_off << 1);

    for (int i = threadIdx.x; i < vec_per_page; i += blockDim.x) {
        const uint4 in_v = __ldg(src_u4 + i);
        uint4 out_lo, out_hi;
        widen_16_fp8_to_bf16(in_v, scale, out_lo, out_hi);
        dst_u4[i * 2]     = out_lo;
        dst_u4[i * 2 + 1] = out_hi;
    }
}

__global__ void gather_widen_fp8_e4m3_to_bf16_scalar_kernel(
    const uint8_t* __restrict__ k_fp8,
    const uint8_t* __restrict__ v_fp8,
    const int32_t* __restrict__ page_indices,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    const int chunk_pages,
    const int page_elems,
    const int64_t k_page_stride,
    const int64_t v_page_stride,
    const float k_scale,
    const float v_scale
) {
    const int dst_page = blockIdx.x;
    if (dst_page >= chunk_pages) return;

    const int is_v = blockIdx.y;
    const int32_t src_page = page_indices[dst_page];
    const float scale = is_v ? v_scale : k_scale;

    const int64_t src_stride = is_v ? v_page_stride : k_page_stride;
    const __nv_fp8_e4m3* __restrict__ src =
        reinterpret_cast<const __nv_fp8_e4m3*>(is_v ? v_fp8 : k_fp8) +
        static_cast<size_t>(src_page) * static_cast<size_t>(src_stride);
    __nv_bfloat16* __restrict__ dst =
        (is_v ? v_out : k_out) +
        static_cast<size_t>(dst_page) * static_cast<size_t>(page_elems);

    for (int i = threadIdx.x; i < page_elems; i += blockDim.x) {
        dst[i] = __float2bfloat16_rn(static_cast<float>(src[i]) * scale);
    }
}

extern "C" int launch_gather_widen_fp8_to_bf16(
    const void* k_fp8,
    const void* v_fp8,
    const int32_t* page_indices,
    void* k_out,
    void* v_out,
    int chunk_pages,
    int page_elems,
    int64_t k_page_stride,
    int64_t v_page_stride,
    float k_scale,
    float v_scale,
    uintptr_t stream_ptr
) {
    if (chunk_pages <= 0 || page_elems <= 0) {
        return 0;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(chunk_pages), 2u, 1u);
    dim3 block(256u, 1u, 1u);

    const bool aligned16 =
        ((page_elems & 15) == 0) &&
        ((k_page_stride & 15) == 0) &&
        ((v_page_stride & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(k_fp8) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(v_fp8) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(k_out) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(v_out) & 15u) == 0u);

    if (aligned16) {
        gather_widen_fp8_e4m3_to_bf16_vec16_kernel<<<grid, block, 0, stream>>>(
            static_cast<const uint8_t*>(k_fp8),
            static_cast<const uint8_t*>(v_fp8),
            page_indices,
            static_cast<__nv_bfloat16*>(k_out),
            static_cast<__nv_bfloat16*>(v_out),
            chunk_pages,
            page_elems >> 4,
            k_page_stride >> 4,
            v_page_stride >> 4,
            k_scale,
            v_scale
        );
    } else {
        gather_widen_fp8_e4m3_to_bf16_scalar_kernel<<<grid, block, 0, stream>>>(
            static_cast<const uint8_t*>(k_fp8),
            static_cast<const uint8_t*>(v_fp8),
            page_indices,
            static_cast<__nv_bfloat16*>(k_out),
            static_cast<__nv_bfloat16*>(v_out),
            chunk_pages,
            page_elems,
            k_page_stride,
            v_page_stride,
            k_scale,
            v_scale
        );
    }
    return static_cast<int>(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Fused in-place online log2-LSE merge in FP32:
//   o_acc_f32 [num_rows, head_dim] (read/write, float32)
//   lse_acc   [num_rows]           (read/write, float32, log2 base)
//   o_new_bf16[num_rows, head_dim] (read-only,  bfloat16)
//   lse_new   [num_rows]           (read-only,  float32, log2 base)
// Zero shared memory, 1 __syncthreads() to prevent WAR race on lse_acc, vectorized float4 + uint2.
// ---------------------------------------------------------------------------

__global__ void merge_state_fp32_log2_vec4_kernel(
    float* __restrict__ o_acc,
    float* __restrict__ lse_acc,
    const __nv_bfloat16* __restrict__ o_new,
    const float* __restrict__ lse_new,
    const int num_rows,
    const int vec4_per_row
) {
    const int row = blockIdx.x;
    if (row >= num_rows) return;

    const float la = lse_acc[row];
    const float ln = lse_new[row];
    __syncthreads();  // ensure all threads read original lse_acc before thread 0 updates it
    if (isinf(ln) && ln < 0.0f) {
        return;
    }

    float4* __restrict__ acc_u4 = reinterpret_cast<float4*>(o_acc) + static_cast<size_t>(row) * vec4_per_row;
    const uint2* __restrict__ new_u2 = reinterpret_cast<const uint2*>(o_new) + static_cast<size_t>(row) * vec4_per_row;

    if (isinf(la) && la < 0.0f) {
        for (int i = threadIdx.x; i < vec4_per_row; i += blockDim.x) {
            const uint2 raw = __ldg(new_u2 + i);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float2 f0 = __bfloat1622float2(b2[0]);
            float2 f1 = __bfloat1622float2(b2[1]);
            float4 out_v = make_float4(f0.x, f0.y, f1.x, f1.y);
            acc_u4[i] = out_v;
        }
        if (threadIdx.x == 0) {
            lse_acc[row] = ln;
        }
        return;
    }

    const float m = fmaxf(la, ln);
    const float w_acc = exp2f(la - m);
    const float w_new = exp2f(ln - m);
    const float denom = w_acc + w_new;
    const float inv_d = 1.0f / denom;
    const float c_acc = w_acc * inv_d;
    const float c_new = w_new * inv_d;

    for (int i = threadIdx.x; i < vec4_per_row; i += blockDim.x) {
        float4 a = acc_u4[i];
        const uint2 raw = __ldg(new_u2 + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 f0 = __bfloat1622float2(b2[0]);
        float2 f1 = __bfloat1622float2(b2[1]);
        a.x = a.x * c_acc + f0.x * c_new;
        a.y = a.y * c_acc + f0.y * c_new;
        a.z = a.z * c_acc + f1.x * c_new;
        a.w = a.w * c_acc + f1.y * c_new;
        acc_u4[i] = a;
    }
    if (threadIdx.x == 0) {
        lse_acc[row] = m + log2f(denom);
    }
}

__global__ void merge_state_fp32_log2_scalar_kernel(
    float* __restrict__ o_acc,
    float* __restrict__ lse_acc,
    const __nv_bfloat16* __restrict__ o_new,
    const float* __restrict__ lse_new,
    const int num_rows,
    const int head_dim
) {
    const int row = blockIdx.x;
    if (row >= num_rows) return;

    const float la = lse_acc[row];
    const float ln = lse_new[row];
    __syncthreads();  // ensure all threads read original lse_acc before thread 0 updates it
    if (isinf(ln) && ln < 0.0f) {
        return;
    }

    float* __restrict__ acc_r = o_acc + static_cast<size_t>(row) * head_dim;
    const __nv_bfloat16* __restrict__ new_r = o_new + static_cast<size_t>(row) * head_dim;

    if (isinf(la) && la < 0.0f) {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            acc_r[i] = __bfloat162float(new_r[i]);
        }
        if (threadIdx.x == 0) {
            lse_acc[row] = ln;
        }
        return;
    }

    const float m = fmaxf(la, ln);
    const float w_acc = exp2f(la - m);
    const float w_new = exp2f(ln - m);
    const float denom = w_acc + w_new;
    const float inv_d = 1.0f / denom;
    const float c_acc = w_acc * inv_d;
    const float c_new = w_new * inv_d;

    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        acc_r[i] = acc_r[i] * c_acc + __bfloat162float(new_r[i]) * c_new;
    }
    if (threadIdx.x == 0) {
        lse_acc[row] = m + log2f(denom);
    }
}

extern "C" int launch_merge_state_fp32_log2(
    void* o_acc_f32,
    void* lse_acc_f32,
    const void* o_new_bf16,
    const void* lse_new_f32,
    int num_rows,
    int head_dim,
    uintptr_t stream_ptr
) {
    if (num_rows <= 0 || head_dim <= 0) {
        return 0;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(num_rows), 1u, 1u);
    dim3 block(64u, 1u, 1u);

    const bool aligned =
        ((head_dim & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(o_acc_f32) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(o_new_bf16) & 7u) == 0u);

    if (aligned) {
        merge_state_fp32_log2_vec4_kernel<<<grid, block, 0, stream>>>(
            static_cast<float*>(o_acc_f32),
            static_cast<float*>(lse_acc_f32),
            static_cast<const __nv_bfloat16*>(o_new_bf16),
            static_cast<const float*>(lse_new_f32),
            num_rows,
            head_dim >> 2
        );
    } else {
        merge_state_fp32_log2_scalar_kernel<<<grid, block, 0, stream>>>(
            static_cast<float*>(o_acc_f32),
            static_cast<float*>(lse_acc_f32),
            static_cast<const __nv_bfloat16*>(o_new_bf16),
            static_cast<const float*>(lse_new_f32),
            num_rows,
            head_dim
        );
    }
    return static_cast<int>(cudaGetLastError());
}
