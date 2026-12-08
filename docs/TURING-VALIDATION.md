# Seppia Turing: fork, build, and benchmark

[Seppia Turing](../README.md) is an independent **source-available** fork of [Sfumato AI's Seppia](https://github.com/sfumato-ai/seppia).

> **Status (`main`).** The `main` branch is the build that was compiled and benchmarked on the target card. `seppia.exe` (v0.5.0, `sm_75`) was built cleanly with the `sm75` preset, `seppia doctor` reports `RTX 2080 Ti / sm_75 / 68 SMs / 22.00 GiB / CUDA 13.4`, a live 4096-context smoke completion returned coherent Python code, and the harness measured **135.02 tok/s short, 91.96 tok/s at 16K, 54.08 tok/s at 256K** with exact `VIOLET-783154` recall. Raw reports are in [`results/`](../results/). The `preview/sm75-turing` branch is an earlier, separate snapshot; the table below distinguishes the two.

| Branch / artifact | What is verified |
| --- | --- |
| `main` (this branch) | Clean `sm75` configure/build, `doctor` on the 22 GB 2080 Ti, short/16K/256K inference with exact recall, VRAM figures, and the raw JSON in `results/`. See [`BENCHMARKS.md`](BENCHMARKS.md). |
| `preview/sm75-turing` | Preview commit `0097ba7` descends from upstream `5ff85701`. `cmake --list-presets` lists `sm75`. This earlier preview was not benchmarked; the numbers in this repository are from `main`. |

The preview base does not include later upstream fixes. **Run any branch on your own machine, for local development only.** If you intentionally run its server after building, bind explicitly to `127.0.0.1`; do not forward the port or expose it to your LAN or the internet. The commands below are a reproducibility checklist; the measured results above are the evidence for `main`.

## Fork it on GitHub

1. Open [`loktoto/seppia-turing`](https://github.com/loktoto/seppia-turing), select **Fork**, choose your account, and create the fork. If GitHub offers **Copy the main branch only**, leave it unchecked to include the preview branch.
2. Replace `YOUR-GITHUB-USER` with your account name and clone your fork. Create your own work branch from the published preview:

```sh
git clone https://github.com/YOUR-GITHUB-USER/seppia-turing.git
cd seppia-turing
git remote add turing-source https://github.com/loktoto/seppia-turing.git
git fetch turing-source refs/heads/preview/sm75-turing
git switch -c sm75-work 0097ba7b35ee005866b5600ac0491f69d286fcfa
git rev-parse HEAD
```

Fetching the preview explicitly works even when your fork only copied `main`. The printed SHA should match the full pinned SHA above. `origin` is your fork; `turing-source` is the public preview you fetched. Keep changes on your own working branch.

Seppia is copyright **ScrapeGraphAI Inc. (d/b/a Sfumato AI)** and upstream contributors. Keep the [Business Source License 1.1](../LICENSE) and [third-party notices](../THIRD_PARTY_NOTICES.txt); the license has version-specific change dates and an Additional Use Grant. Follow the license in the exact revision you use, including any production-use restrictions. Copyright and third-party terms do not become yours by forking. This repository does **not** distribute full model checkpoint weights. Obtain the supported model and any optional drafter from their authorized providers under their separate terms; never commit weights or private prompts to your fork, issue or result.

## Reproduce in a clean checkout

Requirements to check first: Git, CMake 3.28+, Ninja, a C++20 host compiler compatible with the chosen NVIDIA CUDA Toolkit, a compatible NVIDIA driver, and a Turing GPU for runtime inference. Record actual versions; toolchain and platform combinations are not yet certified. See the [configure preset](https://github.com/loktoto/seppia-turing/blob/0097ba7b35ee005866b5600ac0491f69d286fcfa/CMakePresets.json) and the tracked source-build wrappers for [Windows](https://github.com/loktoto/seppia-turing/blob/0097ba7b35ee005866b5600ac0491f69d286fcfa/scripts/build-seppia-turing.cmd) and [Linux](https://github.com/loktoto/seppia-turing/blob/0097ba7b35ee005866b5600ac0491f69d286fcfa/scripts/build-seppia-turing.sh). The bounded manual build below uses at most two concurrent build jobs.

**Windows** (PowerShell with the x64 Visual Studio C++ build environment loaded; set `CUDA_PATH` to your installed toolkit):

```powershell
cmake --version
ninja --version
nvidia-smi
cmake --list-presets
cmake --preset sm75 "-DCUDAToolkit_ROOT=$env:CUDA_PATH"
cmake --build build/sm75 --parallel 2
.\build\sm75\seppia.exe --version
.\build\sm75\seppia.exe bench --help
```

**Linux** (set `CUDA_PATH` to your toolkit, for example `/usr/local/cuda`):

```sh
cmake --version
ninja --version
nvidia-smi
cmake --list-presets
cmake --preset sm75 -DCUDAToolkit_ROOT="$CUDA_PATH"
cmake --build build/sm75 --parallel 2
./build/sm75/seppia --version
./build/sm75/seppia bench --help
```

Stop at the first failed step and capture its exit code and first meaningful error. Record **configure**, **compile/link**, **launch**, **model load**, **correct output**, and **benchmark** independently. A successful version print is not inference. The `sm75` preset enables the CLI and disables build-time test targets; it is not a substitute for GPU runtime validation.

### Small local smoke check

Once the binary exists, select a compatible, locally available checkpoint with enough verified free memory. Replace `/path/to/model.gguf`; on Windows use the executable and model paths from your scratch checkout. This is a bounded, single-process test of this revision's two built-in synthetic prompts, not a full benchmark:

```sh
./build/sm75/seppia bench "/path/to/model.gguf" --suite smoke --ctx 2048 \
  --tokens 16 --runs 1 --temperature 0 --drafter none --kv-disk off \
  --json smoke.json
```

The [pinned smoke implementation](https://github.com/loktoto/seppia-turing/blob/0097ba7b35ee005866b5600ac0491f69d286fcfa/src/cli/bench.cpp) uses local synthetic prompts, avoids the suite-data fetch path, sets the seed to the repeat index, subtracts the first generated token from the decode-rate numerator and emits run-level decode rates. It also prints model load/capture time. It does **not** establish end-to-end TTFT, prefill throughput, peak VRAM or the maximum usable context. Do not use the default suite as a replacement for this short test. Do not use private OpenCode/chat history as a benchmark fixture or suffix corpus.

## Measure what users actually feel

Trace timings with a monotonic clock. Distinguish engine counters from client wall-clock measurements; report the method and units alongside each number.

| Metric | Definition and reporting |
| --- | --- |
| Prefill (input tokens/s) | Number of rendered input tokens actually processed by prefill divided by engine prefill seconds. Include template tokens, report any cache hits separately, and publish the exact input length. |
| Decode (output tokens/s) | For one sequence, tokens after the first divided by the time from first to last token. For engine-reported post-first decode seconds, use its documented boundary. Record actual generated tokens, including early stops; never divide by the requested cap. |
| TTFT (ms) | Client send to the first actual emitted content token, not a response header or empty stream chunk. Separate **cold** trials (fresh process; clearly state whether model load is timed and whether OS file cache is warm) and **warm** trials (model already loaded, same explicit warm-up and cache policy). Report model load/setup time separately. |
| Tail latency and throughput | Report sample count, failures, median (p50), and p95 when the sample is adequate. For multi-request throughput report completed output tokens per wall-clock second at the stated batch/concurrency, not as single-user decode rate. |
| Peak memory | Capture idle, post-load and peak VRAM in MiB; report whether the peak is process-level or total GPU, sampler and interval. Include host RAM/offload and disk spill when used. A sampled peak is a lower bound on short spikes. |
| Correctness | For synthetic cases verify expected responses and long-context recall; for fixed deterministic fixtures check output/token parity where supported. Log resolved device/backend, architecture, precision and any CPU/host fallback. Treat OOM, crashes, wrong outputs and unexpected fallback as separate outcomes, not omitted outliers. |

### Reproduce a comparison

- **Freeze the workload:** same model revision and SHA-256 for every weight shard, tokenizer/chat template, weight and KV quantization, exact rendered input and generated-token budget, format/stops, context cap, seeds, sampling, batch size and concurrency. Start at batch 1/concurrency 1. Fix the prompt set and seed list before testing, record actual generated counts, and keep greeting/code/long-context results separate. Use only redistributable synthetic inputs.
- **Freeze the engine:** record Git SHA, binary hash, exact arguments, backend/device, GPU graphs, CPU/host offload and KV-cache settings, and speculative drafter status. Use `--drafter none`, no suffix corpus and a declared cache policy for the reference lane; record unexpected automatic discovery/fallback. For a separate speculative lane record the drafter revision, accepted tokens, acceptance rate and effective tokens per verify. Do not mix it with no-spec results.
- **Freeze the hardware:** record exact GPU model, reported VRAM (stock or modified), OS/build and driver mode where relevant, driver, CUDA Toolkit/`nvcc`, compiler, CMake, Ninja, CPU/RAM, power limit, observed clocks and temperature, ambient/load conditions, and any thermal or power throttling. Keep power and safety settings unchanged; close unrelated GPU jobs instead of altering safeguards.
- **Repeat and report failures:** for a measurement row, start with five separately recorded fresh-process trials plus three excluded warm-ups and ten measured warm trials per workload. Report p50 and sample size; collect at least 30 measured trials in the same cohort before reporting p95, with estimator stated. Alternate A/B order on the same machine and conditions. Report interruptions, out-of-memory, fallback, early-stop counts and actual success denominator.
- **Keep claims comparable:** compare like-for-like settings and correctness on the same machine. If models, context depths, precision, features, concurrency, driver mode, or hardware differ, report rows separately. Do not use upstream Ampere/Ada/Blackwell numbers, logs from an older local revision, or theoretical limits as evidence for the exact Turing preview.

### Result template (not measured)

Environment: `—` · Exact commit/binary hash: `—` · Model/tokenizer/quant: `—` · Input/output tokens and concurrency: `—` · Backend/offload/cache/draft: `—`

| Workload | Successful / attempted | Prompt tokens/s | Output tokens/s | Cold TTFT p50/p95 (ms) | Warm TTFT p50/p95 (ms) | Peak VRAM (MiB) | Correctness / failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Short synthetic, no speculation | — | — | — | — | — | — | — |
| Longer synthetic, no speculation | — | — | — | — | — | — | — |
| Separate speculative run, if supported | — | — | — | — | — | — | — |

**Reporting a failure:** include the exact revision, OS/GPU/toolchain versions, stage, exit code, first relevant sanitized error, expected/actual result and whether it reproduced in a fresh checkout. Omit local usernames/paths, credentials, weights and private prompts. Re-run only a shorter single-worker case after an out-of-memory result, and label it as a different workload rather than a pass at the original context.

Official references: [GitHub: fork a repository](https://docs.github.com/en/pull-requests/how-tos/work-with-forks/fork-a-repo) · [NVIDIA: nvidia-smi telemetry](https://docs.nvidia.com/deploy/nvidia-smi/index.html).
