# Tuning Turing

This is the part that is specific to a 22 GB Windows card. The same flags exist on Linux, but the
numbers below are from WDDM and may shift by a few percent.

## The one rule: stay below the WDDM cliff

On Windows, once a process exceeds the GPU's dedicated budget, the driver silently pages allocations
into shared system memory over PCIe. Decode collapses from ~97 % GPU utilization to ~42 %, and the
only visible symptom is a slower token rate.

We measured the cliff directly with the Windows performance counter
`\GPU Process Memory(*)\Shared Usage`:

| Process VRAM | Shared (PCIe) | GPU utilization | Decode |
|---:|---:|---:|---:|
| 20,300 MiB | 0 MB | 97 % | 186.7 tok/s |
| 20,357 MiB | 419 MB | ~50 % | ~70 tok/s |
| 20,594 MiB | 419 MB | 42 % | 76.6 tok/s |

The card reports ~21.95 GB total, but the practical WDDM budget on this machine is ~19.3 GiB for a
single process. Leave at least 300–500 MiB of headroom. The shipped profile uses **19.68 GiB**, which
is deliberately conservative.

Check it while the server runs:

```powershell
Get-Counter '\GPU Process Memory(*)\Shared Usage' -SampleInterval 1 -MaxSamples 10
```

Any non-zero value that grows during decode means you crossed the cliff. Lower `--moe-host-mb`,
lower `--prefill-chunk`, or reduce `--vram-budget`.

## Flags that matter

### `--moe-host-mb`

How much MoE expert data to keep in pinned host RAM instead of VRAM. This is the main VRAM/cliff
control on a 22 GB card.

| Value | Behavior at 256K |
|---:|---|
| `off` / `0` | All experts resident; runs out of VRAM on 22 GB |
| `1200` | 154.1 tok/s code, 3,054 MiB free, 95.6 % cache hit |
| `1500` | Shipped default; 2.55 GiB free, stable at 256K |
| `1800` | Works; slightly less headroom, no speed win |
| `2000` | Risks the WDDM cliff with `draft=int8` |

The partial-layer cache is what makes this work: the planner backs a **tail subset** of layers with
pinned RAM and keeps the rest fully resident, instead of spilling everything. See
`docs/TURING_PORT.md` §13.

### `--prefill-chunk`

Controls how many tokens are prefilled per submission.

| Value | Effect |
|---:|---|
| `256` | Slowest, but useful for isolating prefill bugs (`tr = 32`) |
| `512` | Safe, moderate speed |
| `1024` | **Shipped default**; fastest setting that stays below the cliff |
| `2048` | Reserves hundreds of MiB of scratch for the default chunk; pushes 256K over the cliff |

`prefill_scratch` is allocated for the chunk size, so a larger chunk costs VRAM even when the prompt
is short. 1024 is the balance.

On Windows, the engine synchronizes once per chunk to avoid the 2-second TDR reset. That is why a
256K prefill completes instead of crashing with `cuBLASLt status 13`.

### `--drafter hybrid` / `--quant kv=seal2,draft=int4`

The shipped combination:

- **SealKV `seal2`** — 2-bit trellis KV. 850 MiB for 256K, versus multiple GiB for BF16.
- **DFlash2 `int4`** — the draft model weights are int4, decoded natively to FP16 on Turing.
- **Suffix** — catches repeated spans (code, lists, quoted text) that the neural drafter misses.
- **CUDA graphs** — on by default. They help at short/16K; at 256K the win is smaller because the
  decode is memory-bound, but they do not hurt once the VRAM budget is clean.

`--draft-tokens` controls the verification block size (`m`). The final profile uses the default
block 8. If you are debugging, `--draft-tokens 1` gives `m = 2` and is the easiest way to isolate a
batched-verify bug.

### `--min-confidence`

`0` in the shipped profile. Raising it makes the drafter more conservative. On code,
`--min-confidence 0` gave 3.73 tokens/verify; higher values reduced acceptance without improving
quality.

### `--vram-budget`

`20gb` in the shipped profile. This is the planner's target, not a hard cap; the WDDM cliff is still
the real limit. If you see shared-memory usage, lower the budget or `--moe-host-mb`.

### `--no-vision`

The auto-detected `mmproj` triggered a vision weight shape check on this model bundle. The shipped
profile passes `--no-vision`. If you have a matching vision projector, remove it.

### `--embed-host on`

Streams the PLE (per-layer embeddings) from host RAM. On a 22 GB card this is what keeps the KV cache
and expert cache in VRAM. It costs a little PCIe traffic but is a net win at 256K.

## What did not help

- **`draft=int8`** — hit the WDDM cliff at 20,594 MiB and dropped to 76.6 tok/s. The extra draft
  precision was not worth the VRAM.
- **`--no-cuda-graphs`** — produced the highest single short-context number we saw (186.7 tok/s) but
  lost at 256K and is not representative of sustained chat. Keep graphs on.
- **`tile_rows = 32` everywhere** — fixed one prefill case but slowed 256K prefill. The final fix is
  the aligned tail split, not a global tile change.
- **`kv=int8`** — passed 16K recall but did not beat `seal2` at the final profile and used more VRAM.
- **`moe-cache off`** — 100 % resident VRAM, no headroom, 40.10 tok/s at 256K.

## A tuning loop that works

1. Start with `--drafter none --quant kv=bf16 --no-cuda-graphs --ctx 4096`. Confirm coherent output
   at 50+ tok/s. If this fails, the base model path is broken; do not tune.
2. Add `--quant kv=seal2` and `--ctx 262144`. Confirm coherent output and check VRAM.
3. Add `--drafter hybrid --quant kv=seal2,draft=int4`. Confirm acceptance and coherence.
4. Enable CUDA graphs. Re-check `Shared Usage`.
5. Raise `--moe-host-mb` until `Shared Usage` becomes non-zero, then back off 200–300 MB.
6. Run the 16K and 256K needle tests. If 16K fails but 8K/12K/20K pass, suspect an unaligned final
   prefill chunk, not the drafter.

The full sequence of failures and fixes is in [`CONVERSATION_LOG.md`](CONVERSATION_LOG.md).
