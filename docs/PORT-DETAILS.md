# Detailed port notes

Historical engineering notes retained from the fork README. For current benchmark interpretation and evidence limits, see [Benchmarks](BENCHMARKS.md). These notes are not a new hardware test.

## What we changed

**19 files, 705 insertions, 192 deletions** against upstream `5ff85701`. The complete, reviewable
patch is [`patches/0001-turing-sm75.patch`](../patches/0001-turing-sm75.patch). The short version:

### 1. A real Turing MMA layer — `src/kernels/common/mma.cuh`
- `mma_m16n8k16_bf16` becomes two hardware `mma.sync.aligned.m16n8k8.f16` ops. BF16→FP16 conversion uses the native path for representable values; if any lane is outside FP16 range, the whole warp takes an
  exact FP32 warp-shuffle path instead of silently saturating.
- `mma_m16n8k16_f16` becomes two `m16n8k8.f16` HMMA ops.
- `mma_m16n8k32_s8` becomes four `m8n8k16.s8` IMMA ops, each in its **own** `asm volatile`.
- `mma_m16n8k256_b1_xor` becomes four `m8n8k128.b1.xor` ops.
- Every `cp.async` variant gets a synchronous vector-copy fallback with identical semantics.

> The separate `asm volatile` blocks are not style. Combining two `m8n8k16` ops in one block let
> NVCC alias the accumulator with zero-constant inputs on Q6_K layers at `m >= 4`, corrupting
> 128/128 output elements. Splitting them dropped hardware MMA errors from 128/128 to 0/128.

### 2. BF16 GEMM on FP16 Tensor Cores — `src/kernels/blas/blas.cpp`
On `cc < 80`, `bf16_gemm` stages BF16 tiles through an 8 MiB × 3 scratch arena, converts to FP16,
runs a strided cuBLASLt FP16 GEMM with FP32 accumulation, and converts back. No BF16 Tensor Core
requirement, no silent scalar fallback.

### 3. Native FP16 QSA indexer — `src/kernels/attn/qsa_indexer.cu`
The QSA indexer previously round-tripped `e4m3 → f16 → f32 → bf16 → f32 → f16` with warp ballots.
On `sm_75` it now converts FP8 directly to FP16 and issues `mma_m16n8k16_f16` across all 65,244
blocks × 10 QSA layers. The recorded QSA checkpoint is 50.90 tok/s versus 45.93 tok/s earlier; the final combined configuration reached 54.08 tok/s. These are not controlled single-variable measurements.

### 4. MoE on Turing — `moe_device.cuh`, `wgemm.cu`, `down.cu`
- `__hfma2` on `__nv_bfloat162` is guarded: CUDA 13 exposes `__hadd2/__hsub2/__hmul2/__hmax2/__habs2`
  on `sm_75`, but not `__hfma2`. A `bf162_fma` helper falls back to two FP32 FMAs and one pack.
- `wgemm_q8` forces `tile_m = 32` on `cc < 80`, eliminating 16-byte local-memory spills and restoring
  **2 blocks/SM** in Turing's 64 KiB shared memory.
- `wgemm_int8_supported` / `wgemm_q8_supported` now accept `cc >= 75`.
- The fast `q4_k` down-projection path opens at `m >= 4` on `cc >= 75` (was `>= 80`).

### 5. DFlash2 int4 decode — `src/models/common/dflash2_kernels.cu`
Native Turing FP16 int4 unpack: `0x6400|q` encodes exact FP16 `(1024+q)`; one `HADD2` subtracts
1032 and yields exact `(q-8)`, feeding a direct `m16n8k8.f16` HMMA. No software BF16 round-trip.

### 6. Prefill correctness and Windows WDDM — `qwen4_forward.cpp`
- INT8 prefill is enabled on `cc >= 75`, not just `cc_major >= 8`.
- Unaligned prefill tails are split: `if (n > 512 && (n % 16) != 0) n = 512;`. This fixed the
  16K/256K drift where a 615-token final chunk attended incorrectly.
- A per-chunk `cudaStreamSynchronize` on Windows prevents the WDDM 2-second TDR reset and the
  `cuBLASLt status 13` crash during 256K prefill.

### 7. MoE residency that fits a 22 GB Windows card — `moe_host.cpp/.h`, `qwen4_load.cpp`
A pin-budget-aware planner backs only a tail subset of MoE layers with pinned host RAM when the
full set would exceed the Windows pinned-allocation limit. The result is a 95.6 % partial-layer
cache hit rate, 3.7 GiB free VRAM, and 98 % GPU utilization at 256K — instead of a WDDM spill.

### 8. Device profile — `src/gpu/host/profile.cpp`
The 22 GB modded 2080 Ti is recognized as a first-class 24 GiB-class device, so the engine selects
the same residency profile it uses on a 3090.

The full engineering narrative — including the bugs, dead ends, and the exact order we found them —
is in [`docs/CONVERSATION_LOG.md`](CONVERSATION_LOG.md). The per-file technical rationale is in
[`docs/TURING_PORT.md`](TURING_PORT.md).

---

## Build

### Windows (what we ship)

Requirements: Windows 10/11, Visual Studio 2022 Build Tools (MSVC 19.4x), CMake 3.28+, Ninja,
CUDA Toolkit 13.x (12.8+ may work), and a Turing/Ampere/Ada/Blackwell GPU.

```bat
git clone https://github.com/loktoto/seppia-turing.git
cd seppia-turing
scripts\build-seppia-turing.cmd
```

Or with CMake directly:

```bat
cmake -S . -B build\sm75 -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DSEPPIA_ENABLE_CUDA=ON ^
  -DSEPPIA_BUILD_TESTS=OFF ^
  -DSEPPIA_BUILD_CLI=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build\sm75 -j -- -k 0
```

The binary lands at `build\sm75\seppia.exe`.

### Verified from this tree

We rebuilt `main` from a clean checkout on the target card:

- `scripts\build-seppia-turing.cmd` configured and built the `sm75` preset; `seppia.exe` linked.
- `seppia doctor` reports `seppia v0.5.0`, `RTX 2080 Ti / sm_75 / 68 SMs / 22.00 GiB`,
  runtime `13040`, driver `13040`.
- A live 4096-context smoke completion returned correct, coherent Python code
  (40 prompt tokens, 64 completion tokens).

The benchmark numbers in this README are from the same tree and the same card; the raw reports are
in [`results/`](../results/).

### Linux

```bash
cmake --preset sm75
cmake --build --preset sm75 -j
```

`sm75` is a first-class preset in [`CMakePresets.json`](../CMakePresets.json). The upstream presets
(`sm86`, `sm89`, `sm120`, `sm121`) are still there; the Turing fallbacks compile out cleanly on
newer architectures, so one tree builds all of them.

### If the build stops

- `__hfma2` on `__nv_bfloat162` → we guard it; if you add a new call site, use `bf162_fma`.
- Nested generic lambdas under MSVC → `gemv.cu` was refactored to hoist the `k_m` dispatch out of the
  lambda. Keep that shape.
- `sm_75` shared memory is 64 KiB, not 100 KB. Any new tile must fit `tile_m = 32`; check
  `wgemm_q8_smem_bytes(32, fmt)` before raising it.
- 256K prefill on Windows can trip TDR without the per-chunk sync in `qwen4_forward.cpp`.

More detail: [`docs/BUILDING.md`](BUILDING.md).

---

## Run

The exact command that produced the shipped benchmark:

```bat
seppia.exe serve ^
  D:\models\qwen\Qwen4-IQ4\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf ^
  --ple-path D:\models\qwen\Qwen4-IQ4\Qwen4-35B-A3B-engram-Q8_0.gguf ^
  --drafter hybrid --drafter-path .\draft ^
  --quant kv=seal2,draft=int4 ^
  --no-vision ^
  --embed-host on ^
  --kv-host-budget off ^
  --prefill-chunk 1024 ^
  --ctx 262144 ^
  --vram-budget 20gb ^
  --moe-host-mb 1500 ^
  --min-confidence 0 ^
  --host 127.0.0.1 --port 8090 ^
  --model-id qwen4-35b-a3b-ud-iq4_xs
```

Then open `http://127.0.0.1:8090` for the built-in chat UI, or use the OpenAI-compatible API at
`http://127.0.0.1:8090/v1`.

The [`harness/`](../harness/) directory contains the one-click launchers, profiles, `local.py` process
manager, `measure.py` benchmark, and the VRAM tracing helper used during tuning. See
[`harness/README.md`](../harness/README.md).

### Tuning notes that actually matter

- **`--moe-host-mb`** is the difference between 98 % GPU utilization and a 42 % WDDM spill.
  On a 22 GB card at 256K, 1,500 MB is the sweet spot; 1,800 MB also works.
- **`--no-cuda-graphs`** is a diagnostic, not a default. With graphs off we saw 186.7 tok/s in one
  short-context run, but graphs + a clean VRAM budget are faster overall at 256K.
- **`--prefill-chunk 1024`** is the selected setting for this measured configuration. Lower values
  (512, 256) are slower but useful for isolating prefill bugs.
- **`kv=seal2`** gives an 850 MiB 256K KV cache. `kv=int8` is faster to prefill in some runs but
  costs VRAM and did not beat seal2 at the final profile.
- Watch **`\GPU Process Memory(*)\Shared Usage`** in Performance Monitor. Growing shared usage alongside decode degradation can indicate WDDM paging; inspect the full trace.

Full tuning log and numbers: [`docs/TUNING.md`](TUNING.md).

---

## Repository map

```
src/                     upstream engine + the Turing patch
patches/                 0001-turing-sm75.patch (Seppia) + strata-sm75-gdn.patch (comparison)
docs/
  TURING_PORT.md         per-file technical rationale
  BUILDING.md            Windows/Linux build, compiler traps
  BENCHMARKS.md          full tables, methodology, measurement limits
  TUNING.md              VRAM cliff, MoE cache, prefill, drafter settings
  CONVERSATION_LOG.md    chronological engineering log (what we tried, what broke)
  TURING-VALIDATION.md   reproducibility checklist and preview-vs-main verification
  STRATA_SM75.md         the separate Strata comparison build and its 64 KiB GDN fix
harness/                 launchers, profiles, measure.py, local.py, VRAM tracing
results/                 raw benchmark JSON from the runs in this README
scripts/                 build-seppia-turing.cmd / .sh
```

---

## Credits and license

This is a fork of [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia), pinned at upstream
commit `5ff85701`. The engine, SealKV, DFlash2, and the original Ampere kernels are the work of the
Seppia authors. The Turing port, the benchmarks on the 22 GB 2080 Ti, and the harness in this
repository are ours.

`seppia` is licensed under the **Business Source License 1.1** (`BUSL-1.1`), converting to
Apache-2.0 four years after each version's release. See [`LICENSE`](../LICENSE) and
[`THIRD_PARTY_NOTICES.txt`](../THIRD_PARTY_NOTICES.txt). Model weights are **not** covered by this
license and remain subject to their upstream terms.

If you build on this port, keep the `sm_75` preset and the separate-`asm` rule in `mma.cuh`. Those
two things are important safeguards documented in the port.
