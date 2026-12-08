# Benchmarks

All results were produced on the same machine with [`harness/measure.py`](../harness/measure.py):
OpenAI-compatible streaming completions, `temperature=0`, `enable_thinking=false`, real generated
text, exact token counts from the server's `usage` block. Long-context runs additionally verify
exact needle recall (`VIOLET-783154`) and `abs(prompt_tokens - target) < 128`.

## Machine

| | |
|---|---|
| GPU | modded RTX 2080 Ti, 22 GB GDDR6, `sm_75`, 68 SMs, 616 GB/s |
| OS | Windows 11, WDDM 2.x |
| CUDA | 13.4 runtime (13.0 toolkit on the build box) |
| Model | `Qwen4-35B-A3B-UD-IQ4_XS` + `Qwen4-35B-A3B-engram-Q8_0` PLE |
| Context | 262,144 tokens |

## Head-to-head

Same prompts, same harness, same model family. "Short" is the median of three tasks (hash table
explanation, LRU cache implementation, travel story), each 192 output tokens, repeated twice for
Seppia. 256K is a needle-in-haystack prompt with 260,976 input tokens and 128 output tokens.

| Engine | Short median | 16K decode | 256K prefill | 256K decode | 256K VRAM |
|---|---:|---:|---:|---:|---:|
| llama.cpp (Q4, no spec) | 44.22 tok/s | — | — | — | > 22 GB (spills) |
| nInfer (Q8_0 + DFlash2 + rk4v4) | 133.24 tok/s | 91.47 tok/s | 719.2 s | 60.56 tok/s | ~20.5 GiB |
| Strata MTP-3 (`sm_75`) | 111.28 tok/s | — | 190.4 s | 87.54 tok/s | ~20.8 GiB |
| Strata Hybrid (`sm_75`) | 112.29 tok/s | ~72–82 tok/s | 162.8 s | 76.54 tok/s | ~20.5 GiB |
| **Seppia `sm_75` (shipped)** | **135.02 tok/s** | **91.96 tok/s** | **177.9 s** | **54.08 tok/s** | **19.68 GiB** |

Notes:

- The Strata 16K range covers the hybrid and MTP variants we measured (`71.53`, `72.95`, `82.00`).
  The exact drafter changes the result; the short and 256K columns are the final configs.
- nInfer's 256K prefill is the outlier: 719 s versus 162–190 s for the Strata variants and 178 s for
  Seppia. Its 256K decode is still strong at 60.56 tok/s.
- Seppia's 256K decode is lower because DFlash2's draft ring is 2,048 tokens. The drafter cannot see
  a needle 260K tokens back, so acceptance drops to ~1.15 tokens/round. Strata MTP-3 attends across
  the full KV cache and wins this specific workload at 87.54 tok/s.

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

**Median 135.02 tok/s.** The travel story is slower because it generates more tokens outside the
speculative drafter's easy path; it is still 1.9× llama.cpp.

### 16K needle

| Metric | Value |
|---|---:|
| Prompt tokens | 15,975 |
| Prefill | 9.582 s (1,667 tok/s) |
| Decode | 91.96 tok/s |
| Total | 10.96 s |
| Recall | ✅ `VIOLET-783154` |
| Length check | ✅ |

### 256K needle

| Metric | Value |
|---|---:|
| Prompt tokens | 260,976 |
| Prefill | 177.948 s (1,467 tok/s) |
| Decode | 54.08 tok/s |
| Total | 180.30 s |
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
| Native FP16 QSA indexer | 133.07 | — | 50.90 | +17.7 % at 256K |
| `tile_m = 32` + aligned tail split | — | 57.67 | — | 16K recall fixed |
| Partial-layer MoE cache, 1,500 MB host | 137.73 | — | 51.65 | 95.6 % hit rate |
| Final shipped binary | **135.02** | **91.96** | **54.08** | all fixes |

A few runs are deliberately not in the table because they were diagnostics, not candidates:
`--no-cuda-graphs` hit 186.7 tok/s short-context once but lost at 256K; `draft=int8` hit the WDDM
cliff and dropped to 76.6 tok/s; `moe-cache off` produced 40.10 tok/s at 256K with no headroom.

## Roofline math

Qwen4-35B-A3B activates ~3B parameters per token. At IQ4_XS (~4.25 bits/weight plus scales), that is
roughly **1.8 GB read per forward pass**.

```
616 GB/s / 1.8 GB = 342 forward passes/s
```

With speculative decoding accepting 3–4 tokens per forward pass, the single-stream ceiling is:

```
342 × (3..4) ≈ 1,000..1,400 tokens/s  (ideal, zero overhead)
```

Real kernels do not hit 100 % memory efficiency. Attention, routing, normalization, and the drafter
all add reads and latency. A realistic ceiling is **250–350 tok/s**. The shipped binary's
135–146 tok/s short-context result is **~40–58 % of that ceiling**, and 3× llama.cpp. Reaching
10,000 tok/s single-stream would require >15 TB/s of memory bandwidth — beyond a single B200, let
alone a 2080 Ti.

The 256K number is lower for two reasons: the KV cache read is larger, and DFlash2's 2,048-token
ring cannot draft across the full context. The 54.08 tok/s figure is the price of exact 256K recall
with that drafter; Strata MTP-3 is faster on this one workload because it attends across the full KV
cache.

## Reproducing

```bash
python harness/measure.py short --repeat 2
python harness/measure.py 16k --long 16000
python harness/measure.py 256k --long 261000
```

The harness writes a timestamped JSON into `results/`. The files referenced above are checked in.
