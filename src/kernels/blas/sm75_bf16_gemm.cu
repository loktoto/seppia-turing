#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace seppia::kernels::blas::sm75 {
namespace {

__device__ __forceinline__ uint16_t float_to_bf16_rn_u16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t rounding = 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding) >> 16);
}

__global__ void bf16_to_f16_strided_kernel(const uint16_t* __restrict__ src, int64_t ld_src,
                                           __half* __restrict__ dst, int rows, int cols) {
    const int64_t total = static_cast<int64_t>(rows) * cols;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < total; i += stride) {
        const int r = static_cast<int>(i / cols);
        const int c = static_cast<int>(i - static_cast<int64_t>(r) * cols);
        const uint16_t bits = src[static_cast<int64_t>(r) * ld_src + c];
        const float f = __uint_as_float(static_cast<uint32_t>(bits) << 16);
        const float clamped = isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f);
        dst[i] = __float2half_rn(clamped);
    }
}

__global__ void f32_to_bf16_strided_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst,
                                           int64_t ld_dst, int rows, int cols) {
    const int64_t total = static_cast<int64_t>(rows) * cols;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < total; i += stride) {
        const int r = static_cast<int>(i / cols);
        const int c = static_cast<int>(i - static_cast<int64_t>(r) * cols);
        dst[static_cast<int64_t>(r) * ld_dst + c] = float_to_bf16_rn_u16(src[i]);
    }
}

}  // namespace

void bf16_to_f16_strided(const void* src, int64_t ld_src, void* dst, int rows, int cols,
                         cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(rows) * cols;
    if (total <= 0) return;
    const int threads = 256;
    const int blocks =
        static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, int64_t{65535}));
    bf16_to_f16_strided_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint16_t*>(src), ld_src, static_cast<__half*>(dst), rows, cols);
}

void f32_to_bf16_strided(const float* src, void* dst, int64_t ld_dst, int rows, int cols,
                         cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(rows) * cols;
    if (total <= 0) return;
    const int threads = 256;
    const int blocks =
        static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, int64_t{65535}));
    f32_to_bf16_strided_kernel<<<blocks, threads, 0, stream>>>(
        src, static_cast<uint16_t*>(dst), ld_dst, rows, cols);
}

}  // namespace seppia::kernels::blas::sm75
