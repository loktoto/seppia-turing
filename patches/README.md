# Patches

`0001-turing-sm75.patch` is the complete Turing port: **19 files, 705 insertions, 192 deletions**
against upstream `5ff85701`.

`strata-sm75-gdn.patch` is the separate Strata GDN prefill fix used for the comparison build. It is
not part of the Seppia CMake build. See [`../docs/STRATA_SM75.md`](../docs/STRATA_SM75.md).

The repository's `main` already contains the patch applied. This file is for review and for porting
the work to a different upstream revision.

## Inspect

```bash
git apply --stat patches/0001-turing-sm75.patch
git apply --check patches/0001-turing-sm75.patch
```

## Apply to a pristine upstream checkout

```bash
git clone https://github.com/sfumato-ai/seppia.git
cd seppia
git checkout 5ff85701
git apply /path/to/0001-turing-sm75.patch
```

## Apply to a newer upstream

The patch is against `5ff85701`. Later upstream commits changed several of the same files. Try a
three-way merge:

```bash
git apply -3 /path/to/0001-turing-sm75.patch
```

Resolve conflicts in this order, because later fixes depend on earlier ones:

1. `mma.cuh` — the Turing MMA layer
2. `blas.cpp` / `sm75_bf16_gemm.cu` — FP16-TC BF16 GEMM
3. `qsa_indexer.cu` — native FP16 QSA
4. `moe_device.cuh` / `wgemm.cu` / `down.cu` — MoE
5. `dflash2_kernels.cu` — int4 FP16 decode
6. `qwen4_forward.cpp` — tail split and WDDM sync
7. `moe_host.cpp/.h` / `qwen4_load.cpp` — pin-budget planner
8. `profile.cpp` — device profile

Then rebuild with `CMAKE_CUDA_ARCHITECTURES=75` and run the short + 16K + 256K checks in
[`../docs/BENCHMARKS.md`](../docs/BENCHMARKS.md). Do not assume it is correct because it compiles.

## Why the patch is not smaller

The Turing path has to preserve the Ampere function signatures so the rest of the engine does not
need `#ifdef`s. Most of the diff is the `#else` branches inside `mma.cuh` and the conversion helpers.
The only large non-MMA change is `gemv.cu`, which is an MSVC nested-generic-lambda workaround; it is
a pure refactor of the dispatch, not a behavior change.
