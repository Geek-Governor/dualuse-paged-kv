#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

// Symmetric group-32 INT4 packed GEMV / thin-GEMM kernel for draft lm_head shortlist scoring.
//
// Layout:
//   W_q:    uint8[V, D/2]   — offset +8 signed int4 in [-8, 7], low nibble = even k, high nibble = odd k
//   scales: half[V, D/32]   — fp16 scale per 32-element group
//   x:      bf16[M, D]      — input hidden states (requires D % 32 == 0)
//   y:      float[M, V]     — output logits
//
// Grid:
//   blockIdx.x * warps_per_block + warp_in_block -> vocab row v in [0, V)
//   blockIdx.y                                   -> batch row m in [0, M)
__global__ void q4g32_gemv_kernel(
    const uint8_t* __restrict__ W_q,
    const __half* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ y,
    int M,
    int V,
    int D
) {
    int v = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int m = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (v >= V || m >= M) return;

    const int n_groups = D >> 5;
    const int d_half = D >> 1;
    const uint8_t* w_row = W_q + (size_t)v * (size_t)d_half;
    const __half* s_row = scales + (size_t)v * (size_t)n_groups;
    const __nv_bfloat16* x_row = x + (size_t)m * (size_t)D;

    float acc = 0.0f;
    // Each 32-element group spans 16 bytes in W_q; half-warp (16 lanes) reads 1 byte (2 weights) per group.
    const int half_lane = lane & 15;
    const int grp_off = lane >> 4; // 0 or 1
    for (int g = grp_off; g < n_groups; g += 2) {
        float sc = __half2float(s_row[g]);
        uint8_t packed = w_row[(g << 4) + half_lane];
        int q0 = (int)(packed & 0x0F) - 8;
        int q1 = (int)(packed >> 4) - 8;
        int k0 = (g << 5) + (half_lane << 1);
        float x0 = __bfloat162float(x_row[k0]);
        float x1 = __bfloat162float(x_row[k0 + 1]);
        acc += sc * (x0 * (float)q0 + x1 * (float)q1);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[(size_t)m * (size_t)V + (size_t)v] = acc;
    }
}

extern "C" int launch_q4g32_gemv(
    const void* W_q,
    const void* scales,
    const void* x,
    void* y,
    int M,
    int V,
    int D,
    cudaStream_t stream
) {
    if (M <= 0 || V <= 0 || D <= 0 || (D & 31) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    const int warps_per_blk = 8; // 256 threads/block
    const int blk = warps_per_blk * 32;
    dim3 grd((unsigned int)((V + warps_per_blk - 1) / warps_per_blk), (unsigned int)M, 1u);
    q4g32_gemv_kernel<<<grd, blk, 0, stream>>>(
        (const uint8_t*)W_q,
        (const __half*)scales,
        (const __nv_bfloat16*)x,
        (float*)y,
        M,
        V,
        D
    );
    return (int)cudaGetLastError();
}
