# Benchmarks

The Seppia streaming results and most comparison results were recorded on the same machine with [`harness/measure.py`](../harness/measure.py):
OpenAI-compatible streaming completions, `temperature=0`, `enable_thinking=false`, real generated
text, exact token counts from the server's `usage` block. Long-context runs additionally verify
needle recall (`VIOLET-783154`) and `abs(prompt_tokens - target) < 128`.

The llama.cpp baseline uses its native completion timing, not the same streaming method. See [raw result index](../results/SUMMARY.md).

## Machine

| | |
|---|---|
| GPU | modded RTX 2080 Ti, 22 GB GDDR6, `sm_75`, 68 SMs; reference-card bandwidth 616 GB/s |
| OS | Windows 11, WDDM 2.x |
| CUDA | 13.4 runtime (13.0 toolkit on the build box) |
| Model | `Qwen4-35B-A3B-UD-IQ4_XS` + `Qwen4-35B-A3B-engram-Q8_0` PLE |
| Context | 262,144 tokens |

## Head-to-head

The checked-in Seppia short result is the median of six trials: three prompts, each repeated twice,
192 output tokens per trial. Its roughly 256K row is one request with 260,976 input tokens and
128 output tokens. The other rows retain the reported engine configurations. Different weight or
KV quantization and speculative decoding settings mean this is not an isolated engine comparison.

| Engine | Short median | 16K decode | 256K time to first text | 256K decode | 256K VRAM |
|---|---:|---:|---:|---:|---:|
| llama.cpp (Q4, no spec) | 44.22 tok/s | — | — | — | > 22 GB (spills) |
| nInfer (Q8_0 + DFlash2 + rk4v4) | 133.24 tok/s | 91.47 tok/s | 719.2 s | 60.56 tok/s | ~20.5 GiB |
| Strata MTP-3 (`sm_75`) | 111.28 tok/s | — | 190.4 s | 87.54 tok/s | ~20.8 GiB |
| Strata Hybrid (`sm_75`) | 112.29 tok/s | ~72–82 tok/s | 162.8 s | 76.54 tok/s | ~20.5 GiB |
| **Seppia `sm_75` (shipped)** | **135.02 tok/s** | **91.96 tok/s** | **177.9 s** | **54.08 tok/s** | **19.68 GiB** |

Notes:

- The Strata 16K range covers the hybrid and MTP variants we measured (`71.53`, `72.95`, `82.00`).
  The exact drafter changes the result; the short and 256K columns are the final configs.
- The table reports 87.54 tok/s for Strata MTP-3 versus Seppia's 54.08 tok/s on this particular long-context workload.
- The Seppia JSON verifies the observed decode rate and recall but does not record draft acceptance,
  GPU DRAM traffic, or a controlled test of why throughput changes with context.

## Shipped binary — full detail

From `results/20261208-065709-seppia-sm75-shipped-short.json`,
`results/20261208-065721-seppia-sm75-shipped-16k.json`, and
`results/20261208-065734-seppia-sm75-shipped-256k.json`.

### Short context

| Task | Repeat | Decode | TTFT | Total |
|---|---:|---:|---:|---:|
| Hash table | 1 | 130.34 tok/s | 0.395 s | 1.86 s |
| Hash table | 2 | 146.02 tok/s | 0.167 s | 1.48 s |
| LRU cache | 1 | 140.61 tok/s | 0.170 s | 1.53 s |
| LRU cache | 2 | 139.69 tok/s | 0.170 s | 1.54 s |
| Travel story | 1 | 85.60 tok/s | 0.164 s | 2.40 s |
| Travel story | 2 | 87.15 tok/s | 0.163 s | 2.36 s |

**Median 135.02 tok/s (six trials).** The travel-story trials were slower than the coding/explanation
trials; the client measurement does not establish the cause.

### 16K needle

| Metric | Value |
|---|---:|
| Prompt tokens | 15,975 |
| Time to first text | 9.582 s |
| Decode | 91.96 tok/s |
| Total | 10.96 s |
| Recall | ✅ `VIOLET-783154` |
| Length check | ✅ |

### 256K needle

| Metric | Value |
|---|---:|
| Prompt tokens | 260,976 |
| Time to first text | 177.948 s |
| Streamed decode | 54.08 tok/s |
| Total request time | 180.30 s |
| End-to-end output rate (includes wait for first text) | 0.71 tok/s |
| Recall | ✅ `VIOLET-783154` |
| Length check | ✅ |
| VRAM | 19.68 GiB used, 2.55 GiB free |
| KV cache | 850 MiB |

## Optimization trail

The final number is the end of a sequence. These are the runs that changed the design (all from
`results/`):

| Change | Short | 16K | 256K decode | Note |
|---|---:|---:|---:|---|
| First `sm_75` build, scalar BF16 emulation | — | — | 45.93 | Before native QSA |
| Native FP16 QSA indexer | — | — | 50.90 | +10.8% vs the 45.93 checkpoint; not an isolated A/B |
| `tile_m = 32` + aligned tail split | — | 57.67 | — | 16K recall fixed |
| Host budget 1,800 MB, prefill 512 | — | — | 51.65 | intermediate configuration |
| Final shipped binary | **135.02** | **91.96** | **54.08** | all fixes |

A few runs are deliberately not in the table because they were diagnostics, not candidates:
`--no-cuda-graphs` hit 186.7 tok/s short-context once but lost at 256K; `draft=int8` hit the WDDM
cliff and dropped to 76.6 tok/s; `moe-cache off` produced 40.10 tok/s at 256K with no headroom.

## Interpreting throughput

[Reference NVIDIA RTX 2080 Ti specifications](https://www.nvidia.com/content/nvidiaGDC/zz/en_ZZ/geforce/graphics-cards/rtx-2080-ti.html)
list 616 GB/s theoretical peak memory bandwidth. The benchmark did not measure sustained memory
bandwidth or actual DRAM bytes per verification round. Active parameters multiplied by nominal
quantization size is not a DRAM-traffic measurement: cache hits, quantization metadata, routing,
attention/KV, host offload and draft work affect both traffic and latency.

As a dimensional check only, assuming **1.8 GB per round** and the full **616 GB/s** gives
about **342 rounds/s** for that traffic alone. If a round emits 3–4 tokens on average and takes
the same time under speculation, those assumptions imply **about 1,027–1,369 tok/s** with zero other
cost. Speculative verification does not in general have the same cost as a non-speculative step:
use the number of committed output tokens divided by the complete round time, including draft
and verification. See [Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html).
This illustration is not an estimated operating speed or a measured roofline. The current logs
do not establish a hardware ceiling, required bandwidth for a target speed, or how much software
headroom remains.

The checked-in client traces report streamed decode and time to first nonempty text.
For the two long Seppia runs, `server_timings` is null: time to first text includes prefill
and other latency and cannot be used as an isolated prefill-kernel throughput measurement.
The logs do not expose draft acceptance counts, per-round verifier time or KV traffic. A wider
context or draft-window limitation is plausible, but proving its effect requires a controlled
sweep at fixed model, quantization, prompt, settings and hardware, with those metrics logged.

## Reproducing

```bash
python harness/measure.py short --repeat 2
python harness/measure.py 16k --long 16000
python harness/measure.py 256k --long 261000
```

The harness writes a timestamped JSON into `results/`. The files referenced above are checked in.
