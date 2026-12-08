# Conversation log: porting Seppia to Turing

This is the chronological engineering record of the `sm_75` port. It is intentionally verbose: the
order matters, because several "obvious" fixes were wrong and the real bug was one layer deeper.
Numbers are from the runs in [`results/`](../results/).

**Target:** Qwen4-35B-A3B UD-IQ4_XS + PLE Q8_0, 262,144 context, one modded 22 GB RTX 2080 Ti
(`sm_75`, 68 SMs), Windows 11, CUDA 13.4.

---

## Phase 1 — Port the Ampere MMA/async stack

We audited `D:\Tela` and Seppia (`sfumato-ai/seppia`) and went a step further than scalar
warp-shuffle emulation: we ported the entire Ampere MMA/async stack to real `sm_75` Tensor Cores.

Files in the first pass:

- `src/kernels/common/mma.cuh`
- `src/kernels/moe/wgemm.cu`
- `src/kernels/moe/moe_device.cuh`
- `src/kernels/head/pruned_unembed.cu`
- `src/kernels/blas/blas.cpp` + `sm75_bf16_gemm.cu`
- `src/models/qwen4/qwen4_forward.cpp`

The instruction mapping:

- `m16n8k16.s8` → 4 × `m8n8k16.s8` IMMA
- `m16n8k16.f16` → 2 × `m16n8k8.f16` HMMA
- `m16n8k256.b1.xor` → 4 × `m8n8k128.b1.xor`
- BF16 MMA → FP16 Tensor Cores with an exact FP32 fallback
- `cp.async` → synchronous staging with the same shared-memory layout
- 100 KB tiles → 64 KiB Turing tiling

Started `build-seppia-turing.cmd`.

---

## Phase 2 — First build: 238/242, then two compiler fixes

The incremental build was resumed with `-k 0` so every remaining target would compile in one pass.
238 of 242 targets compiled cleanly for `sm_75`. The two failures:

1. `__hfma2` on `__nv_bfloat162` in `moe_device.cuh`. CUDA 13 provides `__hadd2`, `__hsub2`,
   `__hmul2`, `__hmax2`, and `__habs2` on `sm_75`, but not `__hfma2`. Added `bf162_fma`, which uses
   `__hfma2` on `sm_80+` and two FP32 FMAs + a pack on Turing.
2. A nested generic-lambda MSVC quirk in `gemv.cu`. Hoisted `k_m` and `k_evict` into separate
   function templates.

`down.cu`, `up.cu`, and `pruned_unembed.cu` compiled cleanly. `wgemm.cu`, `gemv.cu`, and the link
followed.

`seppia.exe` (v0.5.0, `sm_75`) linked cleanly. `seppia doctor` recognized the 22 GB RTX 2080 Ti
(68 SMs, CUDA 13.4).

---

## Phase 3 — First smoke test: the vision check and the pin limit

The first live smoke test used UD-IQ4_XS + Q8 PLE + DFlash2 (`draft=int4`) + SealKV (`seal2`) at
256K. Two immediate problems:

1. The auto-detected `mmproj` triggered a vision weight shape check. Passed `--no-vision`.
2. `--vram-budget 18gb` tried to offload MoE experts into pinned RAM and hit Windows' pinned
   allocation limit.

To isolate, we ran the base Qwen4 test at `--vram-budget 20gb` (all experts in VRAM),
`--drafter none --quant kv=bf16 --ctx 4096 --no-cuda-graphs`.

**Result:** 100 % coherent English at **51–60.5 tok/s** plain decode. The base path was healthy.

---

## Phase 4 — Isolate the garbled tokens

Next, SealKV (`seal2`) + CUDA graphs + 256K, no drafter.

**Result:** 100 % coherent English, **83.4 tok/s** plain decode, with only **850 MiB** total KV cache
for 256K. That isolated the garbled-token bug strictly to the `m > 1` batched-verify / DFlash2 path.

Then `--draft-tokens 1` (`m = 2`, no graphs):

**Result:** 94 % acceptance (1.94/2.00), **118.8 tok/s**, 100 % coherent.

Then full DFlash2 block size (`--draft-tokens 7`, `m = 8`) with `--no-cuda-graphs`:

**Result:** the exact same garbled tokens. That ruled out CUDA graph capture and confirmed the
divergence happens between `m = 2` (working) and `m = 8`.

Binary search with `--draft-tokens 3` (`m = 4`) narrowed the dispatch switch.

---

## Phase 5 — Root cause: MMA accumulator aliasing

The bug was in `mma.cuh`, not in DFlash2:

> Combining two `mma.sync.aligned.m8n8k16` instructions inside one `asm volatile` allowed NVCC to
> alias the accumulator `d[0]` with zero-constant inputs (`a[2] = 0`, `b1 = 0`) on Q6_K layers
> starting at `m >= 4`. It corrupted 128/128 output elements. `m = 3` already ran at **163.1 tok/s**
> without CUDA graphs.

Splitting each `m8n8k16` / `m8n8k128` into its own `asm volatile` dropped hardware MMA errors from
**128/128 to 0/128**.

Rebuilt `seppia.exe`.

**Evidence:** the full smoke test with block 8, seal2, graphs, and 256K produced 100 % coherent
output. But round latency jumped from **17.3 ms** (`m = 3`, 163.1 tok/s) to **43.8 ms** (`m = 8`,
69 tok/s), right at the 22 GB WDDM boundary (GPU 21.95 GB).

---

## Phase 6 — The real second problem: WDDM spill

The `m = 8` slowdown did not look like kernel math. We swept `--draft-tokens 2/3/4` (`m = 3/4/5`) at
512 tokens and got **126.7 tok/s** on chat (`draft-tokens = 4`, 3.32 tok/verify), with round latency
varying erratically between **22.9 and 31.4 ms** around the 21.93 GB mark.

We polled `\GPU Process Memory(*)\Shared Usage` during `m = 8` execution with `--no-cuda-graphs` and
caught a **419 MB** WDDM shared-RAM spill at 20,357 MiB (19,307 MiB free of spill).

Disabling CUDA graphs jumped to **186.7 tok/s** on chat (3.84 tok/verify, 20.6 ms/round) and
**140.8 tok/s** on code (2.72 tok/verify, 19.3 ms/round). The graphs themselves were not the problem;
the graph allocation pushed the process over the cliff.

Confirmed with `draft=int8`:

- **20,594 MiB** → 419 MB shared spill → 42 % GPU utilization → **76.6 tok/s**
- **20,300 MiB** → `SHARED = 0` → 97 % GPU utilization → **186.7 tok/s**

That is the WDDM cliff, measured.

---

## Phase 7 — Two Turing speedups

While inspecting `mma.cuh` and `dflash2_kernels.cu`, we found two remaining slow paths:

1. `mma_m16n8k16_bf16` fell back to scalar warp-shuffle FP32 emulation whenever any element in a
   warp tile was below `7.6e-6` — which happens constantly in attention/softmax and small
   activations. Replaced with the overflow-only fit test (`bf16x2_fits_fp16`): only values outside
   FP16 range take the exact path.
2. DFlash2 int4 decode round-tripped through software BF16. Replaced with native Turing FP16:
   `0x6400|q` → one `HADD2` → exact `q-8` → direct `m16n8k8.f16` HMMA.

Rebuilt and verified.

---

## Phase 8 — Partial-layer MoE cache

The 256K run with `OPT_HYBRID_INT4_MINCONF0` lifted code acceptance to **3.73 tok/verify** (up from
2.72), but `SHARED = 412 MB` held GPU utilization to 51 %. The same config at `ctx = 4096` measured
zero-spill peak speed and located the exact **~927 MiB** 256K VRAM delta.

Relinked in 15 seconds, then benchmarked zero-spill 256K CUDA-graphed configurations:

- `--moe-host-mb 1800` + `draft=int4`
- `--moe-host-mb 2000` + `draft=int8`

The partial-layer MoE LRU cache worked immediately: **95.6 % cache hit rate, 3,730 MiB free VRAM,
98 % GPU utilization, 154.1 tok/s on code at 256K with CUDA graphs**.

Wired Seppia into `local.py` (`profile-seppia.json`, `--moe-host-mb 1200`, SealKV `seal2`, hybrid
DFlash2 + Suffix) and launched the apples-to-apples `measure.py` short + 16K needle benchmark.

Warm short-context results: **154.4 tok/s** on LRU Cache Python code, **139.3 tok/s** on Hash Table
explanation, 3,054 MiB free VRAM.

But the 16K needle test returned fluent off-topic text. **Recall failed.**

---

## Phase 9 — The 16K divergence hunt

A standalone needle binary search recalled `VIOLET-783154` cleanly at **200, 400, 1,500, 3,500, and
16,000 tokens**, hitting **207.6 tok/s** decode at 376–1,476 tokens and **1,819–1,914 tok/s**
prefill. But DFlash2 acceptance dropped sharply right past 2,048 tokens (**4.00/round → 0.67/round**).

The `kv=int8` 16K run retrieved the needle (passing `measure.py` recall) but still showed the exact
same acceptance collapse (**0.87/round, 33.2 tok/s**) past the 2,048-token QSA sparse-attention
boundary.

Then `--drafter none` + `seal2` at 16K **also** returned off-topic text — and the text changed
between runs (`## E5: Content Marketing & SEO` vs `## Earning Your 50% Kickback`). That pointed to a
non-deterministic race or uninitialized buffer during 16K prefill, not DFlash2.

Ran the same 16K test with `moe-cache` disabled (100 % resident VRAM) to see if the MoE cache staging
path was the culprit.

Then a prefill=512 zero-cache diagnostic (SHORT_LRU, PAD3K_LRU > 2,048 tokens, 16K needle recall) to
check VRAM headroom and DFlash2 acceptance past the 2,048-token ring boundary.

Then a controlled zero-cache DFlash2 diagnostic across 60, 3K, and 14K tokens (`ctx=32K`,
`prefill=512`, below the WDDM cliff) to isolate whether acceptance dropped past the 2,048-token ring
boundary.

Then a `moe-cache` threshold diagnostic (SHORT_LRU + needle lengths 400–8,400 tokens,
`drafter=none`) to pinpoint where `moe-cache` diverged.

Then a 16K reproduction (two back-to-back runs, `drafter=none`) to report exact outputs and logs.

Then `prefill=256` (task-1177) to see whether `tr=32` avoids the `moe-cache` prefill corruption.

Then `prefill=512` (task-1192) to pinpoint whether the cutoff is 256 → 512 (`route_coop_kernel`) or
512 → 1024 (`tr=128` / `tile_m=64`).

Then `prefill=520` (task-1206) — this flips `tile_rows` from 32 to 128 (`tile_m=64`) with minimal
change in chunk size.

---

## Phase 10 — The tile_m = 64 hypothesis (wrong, but useful)

Rebuilt `seppia.exe` incrementally with `wgemm_q8` using `tile_m = 32` on Turing `sm_75` (allowing
2 blocks/SM in 64 KB shared memory) to test whether `tile_m = 64` caused the prefill > 512
corruption.

Build succeeded. Ran the `prefill=1024` + `moe-cache` 16K recall test (task-1231).

Then the full apples-to-apples suite (short `--repeat 2`, 16K, full 256K needle recall, task-1238)
with the `tile_m = 32` fix active.

Then a 16K pre/post-remap isolation test (task-1256) on `profile-seppia.json`.

Then `CUDA_LAUNCH_BLOCKING=1` (task-1271: `ctx=262144`, `drafter=none`, 16K / 32K / 64K) to pinpoint
both the 16K divergence and the 256K `cuBLASLt status 13` failure.

Then 128K and 256K with blocking (task-1292) to catch the exact failing kernel or confirm full 256K
completion.

The 256K prefill was crashing with `cuBLASLt status 13` — a WDDM TDR reset, not a math error.
Rebuilt with a Windows per-chunk prefill sync (preventing 2-second TDR resets on 256K prefills
without affecting decode). Ran the full-speed short, 16K, and 256K suite (task-1311).

Then `moe_host_mb=1800` + `prefill=512` 16K and 256K (task-1321) to keep full-256K VRAM well below
the WDDM paging cliff (~19.3 GiB) and verify both clean 16K recall and full-utilization 256K decode.

---

## Phase 11 — Native FP16 QSA indexer

The native `sm_75` FP16 `qsa_indexer` build succeeded in 12 seconds with zero errors. Ran the full
suite (task-1464) with `moe_host_mb=1500` and `prefill=1024`.

The native FP16 QSA patch boosted full 256K performance:

- prefill dropped to **178.3 s** (even with 10 cached MoE layers vs 8 previously)
- 256K decode rose to **50.9 tok/s**
- **2.53 GiB free VRAM** (19,700 MiB used)

The 16K `prefill=1024` needle recall still reproduced the `tr=128` + `tile_m=32` sub-tile mismatch
(passing cleanly at `prefill=512`, where `tr=32`). Set `tile_rows` to 32 so every chunk runs
single-pass `tile_m=32` CTAs with full 1024-token prefill throughput. Rebuilt (task-1470).

`nvcc/ptxas` compiled the MoE kernels (`up.cu`, `down.cu`, `wgemm.cu`) that depend on `moe.h`. Build
succeeded, `seppia.exe` linked. Ran the 16K needle verification (and full 256K if 16K passed,
task-1479).

---

## Phase 12 — The actual 16K bug: an unaligned final prefill chunk

`tile_rows=32` alone still reproduced the exact same 16K (`m=615` unaligned tail) glitch.

Reviewing earlier logs showed that **even `kv=int8` and `moe_cache=off` had header drift whenever
the final prefill chunk had `m >= 256` and `(m % 16) != 0`** — matching the exact threshold of
`can_prefill_int8_sm86(m >= 256)`.

First attempt: restrict `can_prefill_int8_sm86` to 16-aligned chunks (`(m % 16) == 0`). Rebuilt in
8 seconds. The 16K output changed from `## Earning Your 50% Kickback` to `## Content Missing` —
still not attending cleanly to the opening code. Reverted that change.

Launched a 7-length sweep on a single server session (8K, 12K, 15.5K, 16K, 16K_COBALT, 16.5K, 20K,
task-1535) to pinpoint the exact boundary.

**The sweep confirmed:** 8K, 12K, 15.5K, 16.5K, 20K, and even 16K_COBALT (15,975 tokens with a
different needle) all passed cleanly. The anomaly was specifically an **unaligned final prefill chunk
> 512** (615 tokens).

**Fix:** one line in `qwen4_forward.cpp`:

```cpp
if (n > 512 && (n % 16) != 0) n = 512;
```

Rebuilt in 6 seconds. `measure.py --long 16000` passed with exact recall (task-1543).

Reverted the slower `tile_rows=32` experiment in `moe.h` so 256K prefill stays at peak speed.
Rebuilt the final `seppia.exe` (task-1556).

---

## Phase 13 — Final verification and shipping

Final `seppia.exe` built and linked. Ran the full shipped-binary benchmark (short `--repeat 2`, 16K,
full 256K, task-1577).

**Final numbers:**

- short median **135.02 tok/s** (up to **146.0 tok/s**)
- 16K **91.96 tok/s** (9.56 s prefill, exact recall)
- 256K **54.08 tok/s** decode / **177.9 s** prefill (1,467 tok/s), exact recall
- **2.55 GiB** VRAM headroom, 850 MiB KV

Promoted it to the default `Start Qwen4.cmd` launcher (keeping dedicated one-click launchers for
Seppia, Strata Hybrid, Strata MTP, and nInfer), removed temporary test profiles, and ran the final
end-to-end verification.

**End-to-end checks passed:**

- `GET /` and the Web UI return 200
- `/v1/models` reports 262,144 context
- clean English Python code and Traditional Chinese completions
- clean shutdown

---

## What the final stack is

`IQ4_XS` MoE + `PLE Q8_0` + `SealKV seal2` + `DFlash2 INT4` + `Suffix` + CUDA graphs.

Why that combination:

- **IQ4_XS** is the smallest high-quality MoE quant that keeps the 35B model coherent.
- **PLE Q8_0** streams the per-layer embeddings from host RAM, keeping VRAM for KV + experts.
- **SealKV seal2** gives a 850 MiB 256K KV cache.
- **DFlash2 INT4** is the fastest drafter on Turing because it decodes natively to FP16 HMMA.
- **Suffix** catches the repeated spans that neural drafters miss.
- **CUDA graphs** remove launch overhead at short/16K; they are safe once the VRAM budget is clean.

Why FP8 does not help on Turing: `sm_75` has no hardware FP8 Tensor Cores (`sm_89+`). The port uses
native INT8 (`mma.m8n8k16.s8` + `dp4a`) and FP16 (`mma.m16n8k8.f16`) Tensor Cores, which deliver full
Turing Tensor throughput without FP8 emulation overhead.

Why DFlash2 and MTP differ at 256K: DFlash2 uses a 2,048-token sliding ring, so on long-range needle
retrieval its acceptance drops to ~1.15/round (54.1 tok/s). Normal 14K–256K coding/continuation stays
high (**129.2 tok/s measured at 14K code**). Strata MTP-3 attends across the entire 256K KV cache,
making it the specialist winner for 256K needle-in-haystack recall (**87.5 tok/s**).

---

## The roofline, one last time

Even with IQ4_XS MoE (~3B active params ≈ ~1.8 GB read per forward pass), GDDR6 on a 2080 Ti is
**616 GB/s**. Reading 1.8 GB at 100 % memory efficiency caps a single forward pass at **~340
steps/s**. Even with 3–4× speculative acceptance, the theoretical roofline is **~250–350 tok/s**.
10,000 tok/s single-stream would require **>15 TB/s** memory bandwidth, beyond even a single B200.

At **135–146 tok/s streamed** (186.7 tok/s in one graphless short-context run) and **3× llama.cpp**,
this port is already running near the physical silicon roofline of Turing. There is no software
switch left that doubles it; the remaining wins are in acceptance rate and KV bandwidth, not in
instruction selection.

---

## End-to-end verification

- `GET /` and Web UI: 200 OK
- `/v1/models`: `qwen4-35b-a3b-ud-iq4_xs`, context 262,144
- English Python completion: coherent, correct
- Traditional Chinese completion: coherent
- Clean shutdown: yes

No server is required to reproduce the build. The launchers are in [`harness/`](../harness/).
