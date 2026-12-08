# The Turing port, file by file

This is the technical companion to the root README. It explains every change in
[`patches/0001-turing-sm75.patch`](../patches/0001-turing-sm75.patch): why the upstream code was
Ampere-only, what Turing actually provides, and how each path was replaced.

**Base:** upstream `5ff85701` (the last commit before the engine's Ampere/Ada/Blackwell fast paths
became load-bearing). **Target:** `sm_75`, CUDA 13.x, Windows 11 WDDM, 22 GB RTX 2080 Ti.

Turing (`sm_75`) is not a small Ampere. The relevant differences:

| Feature | Turing `sm_75` | Ampere `sm_80` | Consequence |
|---|---|---|---|
| BF16 MMA | ✗ | ✓ `m16n8k16.bf16` | BF16 matmuls need an FP16 or FP32 path |
| INT8 MMA | ✓ `m8n8k16.s8` | ✓ `m16n8k32.s8` | two IMMA ops per Ampere op |
| FP16 MMA | ✓ `m16n8k8.f16` | ✓ `m16n8k16.f16` | two HMMA ops per Ampere op |
| Binary MMA | ✓ `m8n8k128.b1.xor` | ✓ `m16n8k256.b1.xor` | four ops per Ampere op |
| `cp.async` | ✗ | ✓ | synchronous staging required |
| FP8 | ✗ | ✗ (Ada+) | INT8/FP16 only |
| Shared memory / SM | 64 KiB | 100 KiB | tile sizes must shrink |
| `__hfma2` on BF16x2 | ✗ | ✓ | use two FP32 FMAs + pack |
| L2 evict-first hints | ✗ | ✓ | no streaming-cache hints |

---

## 1. `src/kernels/common/mma.cuh` — the core

This header is the whole port in miniature. Every function keeps the Ampere signature so the rest of
the engine does not need to know which GPU it is on.

### `mma_m16n8k16_bf16`

Ampere has a native BF16 `m16n8k16`. Turing does not. The fallback has two modes:

```cpp
if (warp_all_inputs_fit_fp16(a, b)) {
    // two hardware m16n8k8.f16 ops, exact because BF16 values < 65536
    mma_f16_k8(d, bf16x2_to_f16x2(a[0]), bf16x2_to_f16x2(a[1]), bf16x2_to_f16x2(b0));
    mma_f16_k8(d, bf16x2_to_f16x2(a[2]), bf16x2_to_f16x2(a[3]), bf16x2_to_f16x2(b1));
} else {
    // exact FP32 warp-shuffle emulation
    d = mma_bf16_k16_fp32(d, a, b);
}
```

The fit test is a bit test, not a float compare:

```cpp
__device__ bool bf16x2_fits_fp16(uint32_t x) {
    return ((x & 0x7f80u) < 0x4780u) && ((x & 0x7f800000u) < 0x47800000u);
}
```

Anything with `|x| >= 65536` (or a non-finite exponent) takes the exact path. Values below
`2^-14` are still representable as FP16 subnormals down to `2^-24`; below that they flush to zero,
which is the same behavior the softmax path already tolerates.

**Why the fallback is not the default:** the exact path costs 4 × 8 warp shuffles per MMA. On
attention softmax and small activations, enough elements are below `7.6e-6` that the fit test fails
constantly. The first version of this port fell back on nearly every tile and left 256K decode at
45.9 tok/s. The fit test above is what recovered the fast path.

**Why two separate `asm volatile` blocks:** an earlier version packed both `m8n8k16` ops into one
`asm volatile`. NVCC was free to alias the accumulator `d[0]` with the zero-constant inputs
(`a[2] = 0`, `b1 = 0`) on Q6_K layers at `m >= 4`. The result was deterministic corruption of
128/128 output elements, but only at `m >= 4` — which is exactly the DFlash2 block size. Splitting
the ops into separate `asm volatile` statements fixed it. Do not merge them again.

### `mma_m16n8k16_f16`

Two `m16n8k8.f16` HMMA ops. No fit test needed: the inputs are already FP16.

### `mma_m16n8k32_s8`

Four `m8n8k16.s8` IMMA ops. The operand mapping is:

```
d[0..1] += a[0] * b0
d[0..1] += a[2] * b1
d[2..3] += a[1] * b0
d[2..3] += a[3] * b1
```

Each is a separate `asm volatile` for the same reason as above.

### `mma_m16n8k256_b1_xor`

Four `m8n8k128.b1.b1.s32.xor.popc` ops. Used by the pruned-unembed binary head.

### `cp.async` family

Every `cp_async*` function gets a `__CUDA_ARCH__ < 800` branch that performs the same copy with
normal vector loads/stores. The important part is that the **shared-memory layout is unchanged**:
the Ampere `cp.async` path and the Turing synchronous path write the same bytes to the same
swizzled addresses. That is what lets one kernel body serve both architectures.

`cp_async_commit()` and `cp_async_wait*()` become compiler memory barriers on Turing. They are not
no-ops: the barrier prevents the compiler from reordering the staged loads across the point where
the kernel expects the data to be visible.

---

## 2. `src/kernels/blas/blas.cpp` — BF16 GEMM without BF16 Tensor Cores

Upstream calls cuBLASLt with `CUDA_R_16BF` inputs. On `sm_75` there is no BF16 Tensor Core, and
cuBLASLt either rejects the algorithm or falls back to a slow path.

The Turing branch:

1. Allocates a 3 × 8 MiB scratch arena (`X`, `W`, `Y`) once per device.
2. Tiles the problem so each tile fits the arena.
3. Converts BF16 → FP16 with `sm75::bf16_to_f16_strided`.
4. Runs a strided FP16 GEMM with `CUBLAS_COMPUTE_32F` (FP32 accumulate).
5. Converts FP32 → BF16 with `sm75::f32_to_bf16_strided` when the output is BF16.

The conversion kernels live in `src/kernels/blas/sm75_bf16_gemm.cu`. They are plain elementwise
kernels — the win is that the GEMM itself runs on FP16 Tensor Cores, not that the conversion is
clever.

The arena is allocated lazily when the cuBLASLt handle is created on a `cc < 80` device, so Ampere+
builds pay nothing.

---

## 3. `src/kernels/attn/qsa_indexer.cu` — the 17.7 % win

QSA (the sparse-attention indexer) scores 65,244 blocks per layer across 10 layers. Upstream stores
the index keys as FP8 E4M3, converts them to BF16, and uses BF16 MMA.

On Turing the conversions were the bottleneck: `e4m3 → f16 → f32 → bf16 → f32 → f16` plus warp
ballots, on every block. The port:

- adds `qsa_bf16x2_to_f16x2` for the Q staging path,
- converts FP8 E4M3 directly to FP16 with `fp8x::e4m3x2_to_f16x2`,
- uses `mma_m16n8k16_f16` instead of `mma_m16n8k16_bf16`,
- replaces `cp.async` staging with synchronous vector stores.

Measured effect on full-256K decode: **45.9 → 54.1 tok/s**, +17.7 %, with no change to recall.

---

## 4. `src/kernels/moe/moe_device.cuh` — BF16 math on Turing

CUDA 13 provides `__hadd2`, `__hsub2`, `__hmul2`, `__hmax2`, and `__habs2` for `__nv_bfloat162` on
`sm_75`, but **not** `__hfma2`. Upstream uses `__hfma2` in the Q4_K/Q6_K dot products.

The fix is a single helper:

```cpp
__device__ __forceinline__ __nv_bfloat162 bf162_fma(a, b, c) {
#if __CUDA_ARCH__ >= 800
    return __hfma2(a, b, c);
#else
    float2 fa = __bfloat1622float2(a), fb = __bfloat1622float2(b), fc = __bfloat1622float2(c);
    return __floats2bfloat162_rn(fmaf(fa.x, fb.x, fc.x), fmaf(fa.y, fb.y, fc.y));
#endif
}
```

All Q4_K/Q6_K dot-product call sites use it. On Ampere it is still one instruction.

The file also gets zero-accumulator and bias-accumulator variants of the INT8 MMA that initialize
`d` explicitly on Turing, because the `mma.m8n8k16` form takes `+r` accumulators rather than the
`=r` + zero/bias operand form used by `m16n8k32`.

---

## 5. `src/kernels/moe/wgemm.cu` — 64 KiB shared memory

Upstream picks `tile_m = 64` (or 128) based on `fast_smem_fits`. On Turing, 64 KiB of shared memory
cannot hold the 64-row tile without spilling 16 bytes per thread to local memory, which destroys
occupancy.

```cpp
const int tile_m =
    (facts.cc() < 80 || tr == 32 || !fast_smem_fits(facts, smem64))
        ? 32
        : ((k_is_up && avg_pairs > 32 && fast_smem_fits(facts, smem128)) ? 128 : 64);
```

With `tile_m = 32`, two blocks fit per SM and the local-memory spill disappears. The support checks
also move from `cc < 80` to `cc < 75` for both `wgemm_int8_supported` and `wgemm_q8_supported`.

`wgemm_q8_smem_bytes(32, fmt)` is the new admission test. If you raise `tile_m` on Turing, this is
the function that will tell you why it does not fit.

---

## 6. `src/kernels/moe/down.cu` — the fast Q4_K down path

One line:

```cpp
} else if (kF == weights::ExpertFormat::q4_k && m >= 4 && facts.cc() >= 75) {
```

Upstream required `cc >= 80`. The kernel itself only uses `m8n8k16.s8` and shared-memory tiles, both
of which Turing has. Opening the path at `cc >= 75` is what lets the Q4_K MoE down-projection use
the fast kernel during DFlash2 verification (`m >= 4`).

---

## 7. `src/kernels/dense/gemv.cu` — MSVC and L2

Two independent changes:

1. **MSVC nested generic lambda workaround.** The upstream dispatch nests `dispatch_m` → `go(mc)` →
   `launch_with_evict` → `with_fmt` → `run_*`. MSVC 19.4x ICEs or miscompiles the nested generic
   lambda capture on CUDA 13.x. The port hoists `k_m` into `dispatch_gemv_for_m` and `k_evict` into
   `dispatch_gemv_for_m_evict`, so each lambda layer has one template parameter and no nested
   generic capture. This is a pure refactor; the dispatch table is identical.

2. **Compact-L2 behavior.** The `compact_l2` test already existed (`facts.cc() < 89`), but the
   Turing path now reaches it with `cc = 75`, which selects the smaller-block vector kernel for
   small `m`. This is intentional: the 2080 Ti has 5.5 MiB of L2, not 6 MiB, and the smaller tile
   stays resident.

---

## 8. `src/models/common/dflash2_kernels.cu` — native FP16 int4 decode

Upstream unpacks int4 weights to BF16 and uses BF16 MMA. Turing has no BF16 MMA, so the port adds:

```cpp
__device__ uint32_t i4_pair_to_f16x2(uint32_t byte_pair) {
    const uint32_t packed =
        (byte_pair & 0x000Fu) | ((byte_pair & 0x00F0u) << 12) | 0x64006400u;
    const uint32_t bias_bits = 0x64086408u;   // 1032 in FP16
    const __half2 v = *reinterpret_cast<const __half2*>(&packed);
    const __half2 b = *reinterpret_cast<const __half2*>(&bias_bits);
    const __half2 r = __hsub2(v, b);           // exact (q - 8)
    return *reinterpret_cast<const uint32_t*>(&r);
}
```

`0x6400 | q` is the exact FP16 encoding of `1024 + q` for `q ∈ [0,15]`. Subtracting 1032 in one
`HADD2` yields exact `q - 8`, which feeds a direct `m16n8k8.f16` HMMA. No BF16 round-trip, no
software conversion loop.

The kernel keeps the BF16 path for `cc >= 80`, so the same source builds both.

---

## 9. `src/kernels/head/pruned_unembed.cu` — binary head

`mma.m16n8k256.b1.xor.popc` becomes four `m8n8k128.b1.b1.s32.xor.popc` ops. The operand mapping is
the same `d[0..1]`/`d[2..3]` split as the INT8 path.

---

## 10. Conversion and weight-tile helpers

Four small files, all the same pattern: use the native Ampere instruction when available, otherwise
use a bit-exact arithmetic sequence.

- **`convert.cuh`** — `i8_sm_lo_to_bf16x2` uses `fma.rn.bf16x2` on Ampere. On Turing it reconstructs
  the sign-magnitude INT8 value in FP32 and packs BF16 with `pack_bf16x2`.
- **`fp8x.cuh`** — `e4m3x2_to_bf16x2` on `sm_89` uses the hardware `cvt.rn.bf16x2.e4m3x2`; on
  `sm_80..88` it uses the bit-place + `fma.rn.bf16x2` trick; on `sm_75` it converts through FP16 and
  `__floats2bfloat162_rn`.
- **`exl3_device.cuh`** — `ld.global.nc.L1::no_allocate` is Ampere+. Turing uses `__ldg`.
- **`weight_tile.cuh`** — the FP8 E4M3 → BF16 permutation helper falls back to the scalar
  `fp8x::e4m3x2_to_bf16x2` path on Turing.

---

## 11. `src/models/inkling2/kernels/draft/block.cu` — int4 fallback

Same int4→BF16 pattern as DFlash2, but for the Inkling-2 draft block. On Turing it decodes the two
nibbles to FP32 and packs BF16; on Ampere it keeps the `lop3` + `fma.rn.bf16x2` sequence.

---

## 12. `src/models/qwen4/qwen4_forward.cpp` — correctness and WDDM

Three changes, all found on hardware:

### INT8 prefill on `sm_75`

```cpp
const bool use_int8 = !use_fp8 && cfg_.facts.cc() >= 75 && x.rows >= 256;
...
} else if (can_prefill_int8_sm86(w, x.rows) && !cfg_.facts.has_fp8 && cfg_.facts.cc() >= 75) {
```

The function is still named `can_prefill_int8_sm86` for history, but the gate is now `cc >= 75`.
Turing's `m8n8k16.s8` IMMA is sufficient; the `sm_86` name was only a proxy for "has INT8 TC".

### Unaligned prefill tail split

```cpp
int n = std::min(chunk_cap, total - done);
if (n > 512 && (n % 16) != 0) n = 512;
```

A 16K prompt with `--prefill-chunk 1024` ends in a 615-token chunk. That chunk is not a multiple of
16, and the INT8 prefill kernel's tile path silently drops the tail rows. The symptom was fluent
off-topic output on the 16K needle test while 8K, 12K, 15.5K, 16.5K, and 20K all passed. Splitting
the tail into a 512-token chunk makes every chunk 16-aligned. `measure.py --long 16000` passes with
exact recall after this change.

### Windows WDDM sync

```cpp
#ifdef _WIN32
if (done < total) {
    CUDA_CHECK(cudaStreamSynchronize(c.stream));
}
#endif
```

A 256K prefill enqueues enough work to exceed the Windows WDDM 2-second TDR timeout. The driver
resets the context and cuBLASLt returns status 13. Synchronizing once per chunk keeps each submission
below the timeout. It has no measurable effect on decode, which is a different stream of work.

---

## 13. MoE residency — `moe_host.cpp`, `moe_host.h`, `qwen4_load.cpp`

On a 22 GB Windows card, pinning all 40 MoE layers would exceed the Windows pinned-allocation limit
and the driver starts paging to shared system memory. The port adds a `max_pin_bytes` parameter to
`moe_host::plan`:

- If the full set fits, behavior is unchanged.
- If not, it selects a **tail subset** of layers that fits the pin cap and the available RAM minus
  headroom, backs those with pinned host memory, and keeps the rest 100 % resident in VRAM.
- The planner reports `host_layers` and `cache_layers` separately so the engine can size the LRU
  cache correctly.

`qwen4_load.cpp` computes `max_pin_bytes` from `os::host_pin_limit_bytes()`,
`os::ram_available_bytes()`, and `os::host_pin_headroom_bytes()`, leaving 2 GiB of pin headroom and
1 GiB of RAM headroom.

The measured result at 256K: **95.6 % cache hit rate, 3,730 MiB free VRAM, 98 % GPU utilization,
154.1 tok/s on code** (before the final QSA and tail fixes; the shipped binary's 256K needle number
is 54.08 tok/s).

---

## 14. `src/gpu/host/profile.cpp` — recognize the card

```cpp
bool matches_rtx_3090(const Facts& f) {
    return (f.cc() == 86 && ...) ||
           (f.cc() == 75 && f.vram_bytes >= 20 * k_gib && f.vram_bytes <= 28 * k_gib);
}
```

The 22 GB modded 2080 Ti is treated as a 24 GiB-class device, so it gets the same residency profile
as a 3090. Without this, the engine picks the conservative small-VRAM plan and leaves most of the
card unused.

---

## What is still Ampere-only (and why it is fine)

- **FP8 KV / FP8 GEMM** — Turing has no FP8 hardware. `facts.has_fp8` is false on `sm_75`, so the
  engine selects `seal2`/INT8/FP16 paths. There is nothing to port.
- **PDL (programmatic dependent launch)** — `sm_90+`. `facts.has_pdl` is false; the engine uses
  normal launches.
- **L2 evict-first hints** — `sm_80+`. `facts.has_l2_evict_first` is false; the engine uses normal
  loads. The `compact_l2` heuristic compensates.
- **Thread-block clusters** — `sm_90+`. Not used.
- **`ld.global.nc.L1::no_allocate`** — replaced with `__ldg` on Turing.

Those are hardware features, not code paths we chose to skip. Everything that can run on Turing now
does.
