# Building seppia-turing

The tree builds one binary that runs on `sm_75` and newer. The Turing fallbacks are compiled out on
Ampere/Ada/Blackwell, so `sm_86`, `sm_89`, `sm_120`, and `sm_121` are still valid targets.

## What we used

| Component | Version |
|---|---|
| GPU | modded RTX 2080 Ti 22 GB, `sm_75`, 68 SMs |
| OS | Windows 11 (WDDM 2.x) |
| CUDA Toolkit | 13.0 build toolkit; 13.4 runtime/driver |
| Driver | 580-series or newer |
| Compiler | MSVC 19.4x (VS 2022 Build Tools) |
| CMake | 3.28+ |
| Ninja | 1.11+ |
| Host RAM | enough for the PLE stream + pinned MoE cache (we pinned 1,500 MB) |

CUDA 12.8+ should work. The shipped binary was built with the CUDA 13.0 toolkit and runs on the 13.4 runtime/driver. On Windows, install
the **Desktop Development with C++** workload and the **Windows 10/11 SDK**.

## Windows: one command

From the repository root:

```bat
scripts\build-seppia-turing.cmd
```

The script:

1. Calls `vcvars64.bat` if it can find it (or uses the current environment).
2. Honors `CUDA_PATH`; falls back to the standard CUDA 13.x install path.
3. Configures `build\sm75` with `CMAKE_CUDA_ARCHITECTURES=75`.
4. Builds with `-k 0` so one pass reports every remaining error instead of stopping at the first.

Output: `build\sm75\seppia.exe`.

If your CUDA is somewhere else:

```bat
set CUDA_PATH=D:\CUDA\v13.4
scripts\build-seppia-turing.cmd
```

## Windows: manual CMake

```bat
cmake -S . -B build\sm75 -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DSEPPIA_ENABLE_CUDA=ON ^
  -DSEPPIA_BUILD_TESTS=OFF ^
  -DSEPPIA_BUILD_CLI=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build\sm75 -j -- -k 0
```

`-DSEPPIA_BUILD_TESTS=ON` works on the CPU side but the CUDA test targets add a lot of build time.
The Turing port was validated with the CLI plus live inference, not the full CUDA test suite.

## Linux

```bash
cmake --preset sm75
cmake --build --preset sm75 -j
```

Or without presets:

```bash
cmake -S . -B build/sm75 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSEPPIA_ENABLE_CUDA=ON \
  -DSEPPIA_BUILD_TESTS=OFF \
  -DSEPPIA_BUILD_CLI=ON \
  -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/sm75 -j
```

## Multi-architecture builds

```bash
cmake -S . -B build/all -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSEPPIA_ENABLE_CUDA=ON \
  -DSEPPIA_BUILD_CLI=ON \
  -DCMAKE_CUDA_ARCHITECTURES="75;86;89;120"
```

The `sm_75` branches are selected by `__CUDA_ARCH__`, not by a build flag, so a fat binary keeps the
right path per target.

## Compiler traps we hit

### `__hfma2` on `__nv_bfloat162`

CUDA 13 defines `__hadd2`, `__hsub2`, `__hmul2`, `__hmax2`, and `__habs2` for BF16 on `sm_75`, but
not `__hfma2`. The port adds `bf162_fma` in `moe_device.cuh`. If you add a new BF16 FMA call site,
use the helper; a direct `__hfma2` will fail to compile for `sm_75`.

### Nested generic lambdas under MSVC

`gemv.cu` originally nested `dispatch_m` → `go(mc)` → `launch_with_evict` → `with_fmt` → `run_*`.
MSVC 19.4x miscompiles or ICEs on the nested generic capture when the CUDA target is `sm_75`. The
port hoists `k_m` and `k_evict` into separate function templates. Keep that shape if you touch the
dispatch.

### `ptxas` parser error during a parallel build

On a high-core Windows box, compiling many heavy CUDA translation units at once can make `ptxas`
fail with a transient `Parsing error near '.p'`. It is a resource/compiler issue, not a source
error: the same file compiles cleanly on its own. The build script caps parallelism at 8 by default.
If you still hit it, force a lower value:

```bat
set SEPPIA_JOBS=4
scripts\build-seppia-turing.cmd
```

### 64 KiB shared memory

Turing has 64 KiB of opt-in shared memory per SM, not 100 KiB. `wgemm_q8` uses `tile_m = 32` on
`cc < 80`; the 64-row tile spills 16 bytes per thread to local memory and halves occupancy. If you
raise the tile, check `wgemm_q8_smem_bytes(32, fmt)` first.

### `mma.m16n8k32` does not exist on `sm_75`

Use the `m8n8k16` path in `mma.cuh`. The operand layout is different (`+r` accumulators instead of
the `=r` + zero/bias form), which is why the port has `mma_m16n8k32_s8_z` and
`mma_m16n8k32_s8_bias` variants.

### 256K prefill and WDDM TDR

On Windows, a single 256K prefill submission can exceed the 2-second TDR timeout. The engine
synchronizes once per prefill chunk under `_WIN32`. If you remove that sync, expect
`cuBLASLt status 13` or a driver reset near the end of a 256K prefill.

## Sanity check

```bat
build\sm75\seppia.exe doctor
```

You should see the GPU, compute capability `7.5`, and the CUDA version. Then run a short smoke test:

```bat
build\sm75\seppia.exe serve <model.gguf> --ple-path <ple.gguf> --no-vision --ctx 4096 ^
  --drafter none --quant kv=bf16 --no-cuda-graphs
```

A coherent 192-token answer at 50+ tok/s means the base path is healthy. Add SealKV, DFlash2, and
CUDA graphs one at a time after that. The debugging order matters; see
[`CONVERSATION_LOG.md`](CONVERSATION_LOG.md).
