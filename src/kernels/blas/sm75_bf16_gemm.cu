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

__device__ __forceinline__ uint32_t bf16x2_to_f16x2_safe(uint32_t u) {
    float f0 = __uint_as_float(u << 16);
    float f1 = __uint_as_float(u & 0xFFFF0000u);
    f0 = isnan(f0) ? f0 : fminf(fmaxf(f0, -65504.0f), 65504.0f);
    f1 = isnan(f1) ? f1 : fminf(fmaxf(f1, -65504.0f), 65504.0f);
    const __half2 h = __floats2half2_rn(f0, f1);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__global__ void bf16_to_f16_strided_vec8_kernel(const uint4* __restrict__ src, int64_t vec_ld_src,
                                                uint4* __restrict__ dst, int rows, int vec_cols) {
    const int vc = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vc >= vec_cols) return;
    for (int r = static_cast<int>(blockIdx.y); r < rows; r += static_cast<int>(gridDim.y)) {
        const uint4 in = __ldg(src + static_cast<int64_t>(r) * vec_ld_src + vc);
        dst[static_cast<int64_t>(r) * vec_cols + vc] = make_uint4(
            bf16x2_to_f16x2_safe(in.x), bf16x2_to_f16x2_safe(in.y),
            bf16x2_to_f16x2_safe(in.z), bf16x2_to_f16x2_safe(in.w));
    }
}

__global__ void bf16_to_f16_strided_kernel(const uint16_t* __restrict__ src, int64_t ld_src,
                                           __half* __restrict__ dst, int rows, int cols) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    for (int r = static_cast<int>(blockIdx.y); r < rows; r += static_cast<int>(gridDim.y)) {
        const uint16_t bits = __ldg(src + static_cast<int64_t>(r) * ld_src + c);
        const float f = __uint_as_float(static_cast<uint32_t>(bits) << 16);
        const float clamped = isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f);
        dst[static_cast<int64_t>(r) * cols + c] = __float2half_rn(clamped);
    }
}

__global__ void f32_to_bf16_strided_vec4_kernel(const float4* __restrict__ src,
                                                uint2* __restrict__ dst, int64_t vec_ld_dst,
                                                int rows, int vec_cols) {
    const int vc = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vc >= vec_cols) return;
    for (int r = static_cast<int>(blockIdx.y); r < rows; r += static_cast<int>(gridDim.y)) {
        const float4 in = __ldg(src + static_cast<int64_t>(r) * vec_cols + vc);
        const uint32_t lo = static_cast<uint32_t>(float_to_bf16_rn_u16(in.x)) |
                            (static_cast<uint32_t>(float_to_bf16_rn_u16(in.y)) << 16);
        const uint32_t hi = static_cast<uint32_t>(float_to_bf16_rn_u16(in.z)) |
                            (static_cast<uint32_t>(float_to_bf16_rn_u16(in.w)) << 16);
        dst[static_cast<int64_t>(r) * vec_ld_dst + vc] = make_uint2(lo, hi);
    }
}

__global__ void f32_to_bf16_strided_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst,
                                           int64_t ld_dst, int rows, int cols) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    for (int r = static_cast<int>(blockIdx.y); r < rows; r += static_cast<int>(gridDim.y)) {
        dst[static_cast<int64_t>(r) * ld_dst + c] =
            float_to_bf16_rn_u16(__ldg(src + static_cast<int64_t>(r) * cols + c));
    }
}

}  // namespace

void bf16_to_f16_strided(const void* src, int64_t ld_src, void* dst, int rows, int cols,
                         cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    constexpr int threads = 256;
    const unsigned gy = static_cast<unsigned>(std::min(rows, 65535));
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0u) &&
                           ((reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0u) &&
                           ((cols & 7) == 0) && ((ld_src & 7) == 0);
    if (aligned16) {
        const int vec_cols = cols >> 3;
        const dim3 grid(static_cast<unsigned>((vec_cols + threads - 1) / threads), gy);
        bf16_to_f16_strided_vec8_kernel<<<grid, threads, 0, stream>>>(
            static_cast<const uint4*>(src), ld_src >> 3, static_cast<uint4*>(dst), rows, vec_cols);
        return;
    }
    const dim3 grid(static_cast<unsigned>((cols + threads - 1) / threads), gy);
    bf16_to_f16_strided_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const uint16_t*>(src), ld_src, static_cast<__half*>(dst), rows, cols);
}

void f32_to_bf16_strided(const float* src, void* dst, int64_t ld_dst, int rows, int cols,
                         cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    constexpr int threads = 256;
    const unsigned gy = static_cast<unsigned>(std::min(rows, 65535));
    const bool aligned = ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0u) &&
                         ((reinterpret_cast<std::uintptr_t>(dst) & 7u) == 0u) &&
                         ((cols & 3) == 0) && ((ld_dst & 3) == 0);
    if (aligned) {
        const int vec_cols = cols >> 2;
        const dim3 grid(static_cast<unsigned>((vec_cols + threads - 1) / threads), gy);
        f32_to_bf16_strided_vec4_kernel<<<grid, threads, 0, stream>>>(
            reinterpret_cast<const float4*>(src), static_cast<uint2*>(dst), ld_dst >> 2, rows,
            vec_cols);
        return;
    }
    const dim3 grid(static_cast<unsigned>((cols + threads - 1) / threads), gy);
    f32_to_bf16_strided_kernel<<<grid, threads, 0, stream>>>(
        src, static_cast<uint16_t*>(dst), ld_dst, rows, cols);
}

}  // namespace seppia::kernels::blas::sm75
