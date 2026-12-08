<p align="center"><img src="docs/assets/turing-series.svg" alt="Seppia Turing — independent Turing compatibility fork" width="100%"></p>

<p align="center">
  <a href="https://github.com/sfumato-ai/seppia"><img alt="Upstream fork" src="https://img.shields.io/badge/upstream-sfumato--ai%2Fseppia-64748b?style=flat-square"></a>
  <img alt="Target SM 75" src="https://img.shields.io/badge/target-sm__75-76B900?style=flat-square">
  <img alt="C++20 and CUDA" src="https://img.shields.io/badge/C%2B%2B20-CUDA-2563eb?style=flat-square">
  <a href="LICENSE"><img alt="Business Source License 1.1" src="https://img.shields.io/badge/license-BUSL--1.1-orange?style=flat-square"></a>
</p>

# Seppia Turing

Bring native local LLM inference to NVIDIA Turing, with a measured long-context configuration on a modified 22 GB RTX 2080 Ti. This is an **independently maintained, source-available fork** of [Sfumato AI's Seppia](https://github.com/sfumato-ai/seppia), not an official Sfumato AI release.

[Quick start](#quick-start) · [Measured performance](#measured-performance) · [Benchmark method](docs/BENCHMARKS.md) · [Port internals](docs/TURING_PORT.md) · [Companion: Tela Turing](https://github.com/loktoto/tela-turing)

**Round 2 preview:** [Windows RTX 2080 Ti measurements and opt-in profiles](docs/TURING-ROUND-2.md). The baseline below still describes the original profile.

## Why this fork exists

The original engine's fast paths target Ampere and newer. Our Turing port brings native Tensor Core operations, memory-aware tiling and local serving to sm_75, while retaining the upstream engine and attribution.

| Engineering area | Turing-specific change |
| --- | --- |
| MMA | FP16 HMMA and INT8 IMMA decomposition; FP32 fallback for BF16 values outside the exact FP16 path |
| Async staging | Synchronous vector staging instead of cp.async |
| GEMM and attention | FP16 Tensor Core BF16 staging; native FP16 QSA indexer |
| MoE | 64 KiB-aware tiling, host residency and Windows WDDM safeguards |
| Long context | Aligned prefill tails, hybrid DFlash2/Suffix, SealKV configuration |
| Developer experience | sm75 preset, launch profiles, streaming benchmark harness |

See [the port](docs/TURING_PORT.md), [patch](patches/0001-turing-sm75.patch), and [tuning notes](docs/TUNING.md). These changes are not a claim that every kernel is native or every card achieves the same speed.

## Measured performance

**Test configuration:** modified RTX 2080 Ti 22 GB, sm_75, 68 SMs; Windows 11; reported CUDA runtime 13.4. Qwen4-35B-A3B-UD-IQ4_XS with Q8_0 PLE, hybrid drafter, seal2 KV and INT4 draft.

| Workload | Streamed decode | Time to first text | Trials |
| --- | ---: | ---: | ---: |
| Short (3 tasks × 2) | **135.02 tok/s median** | 0.16–0.40 s | 6 |
| Approx. 16K (15,975 input tokens) | **91.96 tok/s** | 9.58 s | 1 |
| Approx. 256K (260,976 input tokens) | **54.08 tok/s** | 177.95 s | 1 |

![Measured decode: short 135.02, 16K 91.96, approximately 256K 54.08 tok/s](docs/assets/turing-measurements.svg)

The short peak was 146.02 tok/s. At approximately 256K, the recorded total request time was 180.30 s for 128 output tokens (0.71 output tok/s including the wait). Both long runs recalled the synthetic needle. The reported VRAM use was 19.68 GiB at the 256K configuration; client JSON does not independently measure this VRAM figure.

### Comparison of recorded configurations

| Engine | Short median | 16K decode | Approx. 256K decode |
| --- | ---: | ---: | ---: |
| llama.cpp | 44.22 | — | — |
| nInfer | 133.24 | 91.47 | 60.56 |
| Strata MTP-3 | 111.28 | — | 87.54 |
| Strata Hybrid | 112.29 | — | 76.54 |
| **Seppia Turing** | **135.02** | **91.96** | **54.08** |

Rates in tok/s. These are configurations with different quantization, drafters and sometimes timing methods, **not a controlled engine ranking**. Seppia led the listed short medians; Strata MTP-3 led the listed 256K rates. No measured hardware ceiling or speculation-causality claim is made.

**Inspect the data:** [short JSON](results/20261208-065709-seppia-sm75-shipped-short.json) · [16K JSON](results/20261208-065721-seppia-sm75-shipped-16k.json) · [256K JSON](results/20261208-065734-seppia-sm75-shipped-256k.json) · [full method](docs/BENCHMARKS.md) · [all results](results/SUMMARY.md).

## Quick start

### Build

Requirements: Git, CMake 3.28+, Ninja, compatible C++20 compiler and CUDA toolkit with sm_75 support; a compatible NVIDIA driver. Windows users should use the Visual Studio x64 C++ build environment.

~~~sh
git clone https://github.com/loktoto/seppia-turing.git
cd seppia-turing
cmake --preset sm75
cmake --build --preset sm75 --parallel 2
~~~

Alternatively use [Windows build wrapper](scripts/build-seppia-turing.cmd) or [Linux build wrapper](scripts/build-seppia-turing.sh). The historical Windows build linked seppia.exe, passed doctor and produced a coherent smoke completion. Linux runtime is not independently certified here. The inherited upstream release workflow builds 86/89/120 rather than sm_75; build this fork from source.

### Run locally

Acquire compatible model, PLE and draft files from authorized providers. Use the actual executable and checkpoint locations. The optional Python [harness](harness/README.md) supplies environment variables and the measured launch profile.

~~~sh
python harness/local.py start --profile harness/profile.json --open
python harness/local.py status
~~~

The local UI is at http://127.0.0.1:8090 and the OpenAI-compatible API at http://127.0.0.1:8090/v1. Keep the server bound to loopback. The 22 GB profile is **not** suitable as-is for a stock 11 GB RTX 2080 Ti.

### Reproduce the benchmark

With the server running and tokenizer configured per the harness guide:

~~~sh
python harness/measure.py short --repeat 2
python harness/measure.py 16k --long 16000
python harness/measure.py 256k --long 261000
~~~

Start with short context. The configured 262,144-token capacity is distinct from the actual 260,976-token prompt in the long run. Long tests require substantial VRAM, RAM and time. See [build guide](docs/BUILDING.md) and [validation](docs/TURING-VALIDATION.md).

## Repository guide

| Location | Purpose |
| --- | --- |
| [src/](src/) · [include/](include/) | Original engine and Turing kernel/runtime changes |
| [patches/](patches/) | Reviewable Turing patch and separate Strata comparison |
| [harness/](harness/) · [scripts/](scripts/) | Launch profiles, benchmark, build and tracing |
| [results/](results/) | Raw historical benchmark records |
| [docs/TURING_PORT.md](docs/TURING_PORT.md) | Technical engineering rationale |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Method, limitations and comparisons |
| [docs/TUNING.md](docs/TUNING.md) | VRAM, prefill and drafter tuning |
| [docs/CONVERSATION_LOG.md](docs/CONVERSATION_LOG.md) | Historical engineering narrative, not current verification |
| [docs/TURING-VALIDATION.md](docs/TURING-VALIDATION.md) | Reproduction and fork workflow |
| [docs/PORT-DETAILS.md](docs/PORT-DETAILS.md) | Detailed historical port notes and exact launch flags |

## Credits and license

Original Seppia engine, SealKV, DFlash2 and upstream kernels: ScrapeGraphAI Inc. (d/b/a Sfumato AI) and contributors. Independent Turing work: loktoto and fork contributors; documented against upstream base 5ff85701. See [attribution](ATTRIBUTION.md), [license](LICENSE), [third-party notices](THIRD_PARTY_NOTICES.txt) and [upstream](https://github.com/sfumato-ai/seppia). The Business Source License 1.1 is source-available, including its Additional Use Grant and production-use conditions; model weights have separate terms. No affiliation or endorsement is implied.

Report reproducible Turing-specific bugs through [Issues](https://github.com/loktoto/seppia-turing/issues). Include GPU/VRAM, driver/toolkit, Git SHA, flags and sanitized logs. Do not upload model weights, private prompts or secrets.
