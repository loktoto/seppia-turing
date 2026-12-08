# Turing Round 2: engineering preview

This preview is for the independently maintained Seppia Turing fork. It keeps the historical benchmark and the default launch profiles intact. The new profiles are opt-in for a **modified RTX 2080 Ti with 22 GiB VRAM** (Windows, 32 GiB system RAM); they are not a stock 11 GiB preset.

## Recorded results

The measurements below were checked against the archived streaming client records. They describe a local test of Qwen4-35B-A3B UD-IQ4_XS with Q8_0 PLE, hybrid drafting, SealKV `seal2` and an INT4 draft. The tuned profile used `20.8gb` as the configured VRAM budget, a 1,024-token prefill chunk and a 262,144-token context capacity. The longest actual prompt was 260,976 tokens. The code in this branch is an isolated transplant of the local tuned files; the original benchmark executable is not the branch's compiled artifact.

| Workload | Historical Seppia profile | Round 2 profile |
| --- | ---: | ---: |
| Short, six requests: median streamed decode | 135.02 tok/s | **211.05 tok/s** (+56.3%) |
| Short, six requests: first visible text | 0.163–0.395 s | 0.083–0.373 s |
| 15,975 input tokens: decode, first / immediate repeat | 91.96 tok/s (one request) | **102.43 / 113.00 tok/s** |
| 15,975 input tokens: time to first visible text, first / repeat | 9.58 s | **6.77 s / 2.46 ms** |
| 260,976 input tokens: decode, first / immediate repeat | 54.08 tok/s (one request) | **74.28 / 112.86 tok/s** |
| 260,976 input tokens: time to first visible text, first / repeat | 177.95 s | **132.56 s / 13.55 ms** |
| 260,976 input tokens: total request time, first / repeat | 180.30 s | **134.27 s / 1.14 s** |

At 260,976 input tokens, first-request decode improved by 37.3% and the first visible text arrived 45.38 s sooner (25.5% lower latency). The repeat is a warm-cache result; the historical run did not include a matched repeat. The first request generated 128 output tokens at **0.95 tok/s end to end**, including the wait. The client's time to first visible text is not isolated GPU prefill. Both recorded long prompts passed the synthetic needle and output-length checks on both tuned attempts. One earlier Bellman A/B run peaked at **239.23 tok/s**; that is not the final six-request median. These figures are per configuration, not an isolated CUDA-only A/B or a controlled engine ranking.

The opt-in strict profile (`min_confidence: 0`) recorded **196.15 tok/s** median on the six short requests. All six returned strings matched both archived baseline sets, with 1,152 reported completion tokens. The archived files do not contain token IDs or logit traces, so this verifies exact text for the tested requests, **not** bitwise parity for all inputs or parity of the default adaptive profile.

## Source changes

- CUDA BF16/FP16 and FP32/BF16 casts use vectorized paths when row and pointer alignment permit; scalar paths handle nonconforming inputs.
- The SM 7.5 code adds direct global IQ4_XS expert loads, revised Q5_K/Q6_K staging, and register prefetch for the gated-mix path. Compatibility paths remain explicit.
- The Qwen4 loader and MoE planner support narrower elastic residency rather than pinning all expert layers. The recorded startup log shows 256/256 slots across five backed layers and 2.48 GiB pinned host RAM. That is local evidence, not a guaranteed zero-miss policy under memory pressure.
- The existing `sm75` CMake preset and both default harness profiles stay intact.

### CUPTI trace: intermediate runs, not final end-to-end timing

| Metric | Elastic trace (pre-Round 2) | Round 2 trace |
| --- | ---: | ---: |
| BF16-to-FP16 cast, kernel time summed over 3,642 launches | 130.70 ms | 44.13 ms |
| Q6_K gated-mix kernel, mean per launch | 11.43 μs (16,160) | 9.32 μs (15,120) |
| Q6_K GEMV kernel, mean per launch | 1,186.56 μs (202) | 1,293.98 μs (189) |
| Q6_K top-k kernel, mean per launch | 503.63 μs (207) | 533.26 μs (193) |

These are sums or means of matched kernel activity records, not wall time, achieved memory bandwidth, measured occupancy, or evidence of a hardware speed limit. This intermediate trace predates the final rebuild: some means increased, and the archived traces do not establish zero cache traffic or zero spills in the final artifact. The cast timing does not by itself explain the total long-prompt latency improvement.

## Reproduce

1. Build the `sm75` preset using the [build guide](BUILDING.md); obtain authorized model, PLE, draft and tokenizer assets. Do not use this profile unchanged on a stock 11 GiB card.
2. With port 8090 free, run `python harness/local.py start --profile profile-turing-r2.json` on Windows; the profile path is relative to the harness. For the strict comparison, choose `profile-turing-r2-strict.json`. The launcher binds only to loopback.
3. Use the [measurement protocol](TURING-VALIDATION.md). Record fresh-server and immediate-repeat passes separately, device and filesystem cache state, exact prompt and generated counts, and the executable/weights hashes. Stop only the instance launched for testing with `python harness/local.py stop`.
4. The [sanitized per-request table](../results/turing-round-2.csv) omits prompt text, response text, model paths and local identifiers. See [benchmark definitions](BENCHMARKS.md) for what streamed decode measures.

No general language-quality, maximum hardware throughput, or universal output-equivalence claim is made. Broader device/architecture coverage and independent GPU regression runs are required before making these profiles the default.
