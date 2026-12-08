#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace seppia::kernels {

__device__ __forceinline__ uint32_t smem_addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
namespace sm75_detail {

// Both BF16 halves have |x| < 65536 (finite and <= 65280 < 65504, so FP16 never overflows).
// Subnormal-for-FP16 values (< 2^-14) still retain full FP16 subnormal precision down to 2^-24 (~6e-8)
// and flush cleanly to 0 below 2^-24 without tripping slow warp-shuffle fallback on softmax/activations.
__device__ __forceinline__ bool bf16x2_fits_fp16(uint32_t x) {
    return ((x & 0x7f80u) < 0x4780u) && ((x & 0x7f800000u) < 0x47800000u);
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t x) {
    const float lo = __uint_as_float(x << 16);
    const float hi = __uint_as_float(x & 0xffff0000u);
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mma_f16_k8(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __noinline__ float4 mma_bf16_k16_fp32(float4 acc, uint32_t a0, uint32_t a1,
                                                 uint32_t a2, uint32_t a3, uint32_t b0,
                                                 uint32_t b1) {
    constexpr uint32_t k_all = 0xffffffffu;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t c0 = 2u * t;
    const uint32_t c1 = c0 + 1u;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const uint32_t src_a = (g << 2) | static_cast<uint32_t>(ks);
        const uint32_t src_b0 = (c0 << 2) | static_cast<uint32_t>(ks);
        const uint32_t src_b1 = (c1 << 2) | static_cast<uint32_t>(ks);
        const uint32_t ra0 = __shfl_sync(k_all, a0, src_a);
        const uint32_t ra1 = __shfl_sync(k_all, a1, src_a);
        const uint32_t ra2 = __shfl_sync(k_all, a2, src_a);
        const uint32_t ra3 = __shfl_sync(k_all, a3, src_a);
        const uint32_t rb0_0 = __shfl_sync(k_all, b0, src_b0);
        const uint32_t rb1_0 = __shfl_sync(k_all, b1, src_b0);
        const uint32_t rb0_1 = __shfl_sync(k_all, b0, src_b1);
        const uint32_t rb1_1 = __shfl_sync(k_all, b1, src_b1);
        const float a0_l = __uint_as_float(ra0 << 16), a0_h = __uint_as_float(ra0 & 0xffff0000u);
        const float a1_l = __uint_as_float(ra1 << 16), a1_h = __uint_as_float(ra1 & 0xffff0000u);
        const float a2_l = __uint_as_float(ra2 << 16), a2_h = __uint_as_float(ra2 & 0xffff0000u);
        const float a3_l = __uint_as_float(ra3 << 16), a3_h = __uint_as_float(ra3 & 0xffff0000u);
        const float b00_l = __uint_as_float(rb0_0 << 16), b00_h = __uint_as_float(rb0_0 & 0xffff0000u);
        const float b10_l = __uint_as_float(rb1_0 << 16), b10_h = __uint_as_float(rb1_0 & 0xffff0000u);
        const float b01_l = __uint_as_float(rb0_1 << 16), b01_h = __uint_as_float(rb0_1 & 0xffff0000u);
        const float b11_l = __uint_as_float(rb1_1 << 16), b11_h = __uint_as_float(rb1_1 & 0xffff0000u);
        acc.x = fmaf(a0_l, b00_l, fmaf(a0_h, b00_h, fmaf(a2_l, b10_l, fmaf(a2_h, b10_h, acc.x))));
        acc.y = fmaf(a0_l, b01_l, fmaf(a0_h, b01_h, fmaf(a2_l, b11_l, fmaf(a2_h, b11_h, acc.y))));
        acc.z = fmaf(a1_l, b00_l, fmaf(a1_h, b00_h, fmaf(a3_l, b10_l, fmaf(a3_h, b10_h, acc.z))));
        acc.w = fmaf(a1_l, b01_l, fmaf(a1_h, b01_h, fmaf(a3_l, b11_l, fmaf(a3_h, b11_h, acc.w))));
    }
    return acc;
}

}  // namespace sm75_detail
#endif

// d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}).
__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], const uint32_t (&a)[4],
                                                  uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    constexpr uint32_t k_all = 0xffffffffu;
    const bool ok = sm75_detail::bf16x2_fits_fp16(a[0]) && sm75_detail::bf16x2_fits_fp16(a[1]) &&
                    sm75_detail::bf16x2_fits_fp16(a[2]) && sm75_detail::bf16x2_fits_fp16(a[3]) &&
                    sm75_detail::bf16x2_fits_fp16(b0) && sm75_detail::bf16x2_fits_fp16(b1);
    if (__all_sync(k_all, ok)) {
        sm75_detail::mma_f16_k8(d, sm75_detail::bf16x2_to_f16x2(a[0]),
                                sm75_detail::bf16x2_to_f16x2(a[1]),
                                sm75_detail::bf16x2_to_f16x2(b0));
        sm75_detail::mma_f16_k8(d, sm75_detail::bf16x2_to_f16x2(a[2]),
                                sm75_detail::bf16x2_to_f16x2(a[3]),
                                sm75_detail::bf16x2_to_f16x2(b1));
    } else {
        const float4 exact = sm75_detail::mma_bf16_k16_fp32(
            make_float4(d[0], d[1], d[2], d[3]), a[0], a[1], a[2], a[3], b0, b1);
        d[0] = exact.x;
        d[1] = exact.y;
        d[2] = exact.z;
        d[3] = exact.w;
    }
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], const uint32_t (&a)[4],
                                                  const uint32_t (&b)[2]) {
    mma_m16n8k16_bf16(d, a, b[0], b[1]);
}

// d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}).
__device__ __forceinline__ void mma_m16n8k16_f16(float (&d)[4], const uint32_t (&a)[4],
                                                 uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    sm75_detail::mma_f16_k8(d, a[0], a[1], b0);
    sm75_detail::mma_f16_k8(d, a[2], a[3], b1);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16(float (&d)[4], const uint32_t (&a)[4],
                                                 const uint32_t (&b)[2]) {
    mma_m16n8k16_f16(d, a, b[0], b[1]);
}

__device__ __forceinline__ void mma_u4_f16(float (&d)[4], const uint4& a, uint32_t b0,
                                           uint32_t b1) {
    const uint32_t r[4] = {a.x, a.y, a.z, a.w};
    mma_m16n8k16_f16(d, r, b0, b1);
}

// d[0..3] = 2x2 s32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); a=4x4 s8, b=2x4 s8.
__device__ __forceinline__ void mma_m16n8k32_s8(int32_t (&d)[4], const uint32_t (&a)[4],
                                                uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[2]), "r"(b1));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d[2]), "+r"(d[3])
                 : "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d[2]), "+r"(d[3])
                 : "r"(a[3]), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_m16n8k16_s8(int32_t (&d)[4], uint32_t a0, uint32_t a1,
                                                uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a0), "r"(b));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d[2]), "+r"(d[3])
                 : "r"(a1), "r"(b));
#else
    const uint32_t a[4] = {a0, a1, 0u, 0u};
    mma_m16n8k32_s8(d, a, b, 0u);
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s8(int32_t (&d)[4], const uint32_t (&a)[4],
                                                const uint32_t (&b)[2]) {
    mma_m16n8k32_s8(d, a, b[0], b[1]);
}

// Lanes 0..15 supply row addresses for two 8x8 b16 matrices; every lane receives its MMA fragment pair.
__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(addr)
                 : "memory");
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const void* smem_ptr) {
    ldmatrix_x2(r, smem_addr(smem_ptr));
}

// Lanes 0..31 supply row addresses for four 8x8 b16 matrices (matrix = lane/8, row = lane%8).
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr)
                 : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
    ldmatrix_x4(r, smem_addr(smem_ptr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr)
                 : "memory");
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem_ptr) {
    ldmatrix_x4_trans(r, smem_addr(smem_ptr));
}

// Transposes an 8x8 b16 register tile across warp lanes (MMA accumulator layout -> B operand layout).
__device__ __forceinline__ uint32_t movmatrix_x1(uint32_t x) {
    uint32_t y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}

__device__ __forceinline__ void cp_async16(uint32_t smem_dst, const void* gmem_src, int src_bytes = 16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (src_bytes >= 16) {
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(gmem_src));
    } else if (src_bytes > 0) {
        const auto* s = static_cast<const uint8_t*>(gmem_src);
        uint32_t w[4] = {0u, 0u, 0u, 0u};
        for (int i = 0; i < src_bytes; ++i) {
            w[i >> 2] |= static_cast<uint32_t>(s[i]) << ((i & 3) * 8);
        }
        v = make_uint4(w[0], w[1], w[2], w[3]);
    }
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "r"(smem_dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
#endif
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src, int src_bytes = 16) {
    cp_async16(smem_addr(smem_dst), gmem_src, src_bytes);
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("" ::: "memory");
#else
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_ca16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    *static_cast<uint4*>(smem_dst) = *static_cast<const uint4*>(gmem_src);
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src)
                 : "memory");
#endif
}

__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    *static_cast<uint32_t*>(smem_dst) = *static_cast<const uint32_t*>(gmem_src);
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src)
                 : "memory");
#endif
}

__device__ __forceinline__ void cp_async4_z(void* smem_dst, const void* gmem_src, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    *static_cast<uint32_t*>(smem_dst) = pred ? *static_cast<const uint32_t*>(gmem_src) : 0u;
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(pred ? 4 : 0)
                 : "memory");
#endif
}

__device__ __forceinline__ void cp_async8(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    *static_cast<uint2*>(smem_dst) = *static_cast<const uint2*>(gmem_src);
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src)
                 : "memory");
#endif
}

template <int k_groups>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("" ::: "memory");
#else
    asm volatile("cp.async.wait_group %0;" :: "n"(k_groups) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("" ::: "memory");
#else
    asm volatile("cp.async.wait_all;" ::: "memory");
#endif
}

// XOR with (row & 7) spreads 8 consecutive rows across distinct 16-byte SMEM banks for conflict-free ldmatrix.
template <int k_chunks>
__device__ __forceinline__ int swizzle_chunk(int row, int chunk) {
    return row * (k_chunks * 8) + ((chunk ^ (row & 7)) << 3);
}

}  // namespace seppia::kernels
