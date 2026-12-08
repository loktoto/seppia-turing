# Harness

The local process manager, launchers, and benchmark scripts used for the numbers in this repository.
They are optional: `seppia.exe` is a normal CLI. This is just the ergonomic layer we used to run it
on Windows and measure it honestly.

## Layout

```
harness/
  local.py              start / stop / status, OpenAI-compatible server on 127.0.0.1:8090
  measure.py            streamed chat benchmark, short + --long needle recall
  benchmark.py          raw llama.cpp-style /completion benchmark (kept for comparison)
  trace.py              summarize a Nsight kernel trace (name, count, time)
  vram_probe.ps1        poll Windows WDDM shared-memory usage (the cliff detector)
  profile*.json         engine profiles
  Start Qwen4*.cmd      one-click Windows launchers
  Stop Qwen4.cmd
```

## Configure

The scripts read paths from environment variables, with repo-relative defaults:

| Variable | Default | Meaning |
|---|---|---|
| `SEPPIA_EXE` | `build/sm75/seppia.exe` | engine binary |
| `QWEN4_MODELS` | `../models/qwen/Qwen4-IQ4` | model directory |
| `QWEN4_MODEL` | `<QWEN4_MODELS>/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | trunk |
| `QWEN4_PLE` | `<QWEN4_MODELS>/Qwen4-35B-A3B-engram-Q8_0.gguf` | PLE |
| `QWEN4_DRAFT` | `<repo>/draft` | DFlash2 draft directory |
| `QWEN4_TOKENIZER` | `<repo>/tokenizer/tokenizer-compat/tokenizer.json` | only for `measure.py --long` |
| `CUDA_PATH` | standard CUDA install | used to prepend `bin` to `PATH` |

On Windows:

```bat
set QWEN4_MODELS=D:\models\qwen\Qwen4-IQ4
set SEPPIA_EXE=D:\AI\LLM\Qwen4-256K\seppia-sm75\seppia.exe
```

## Start / stop

```bat
Start Qwen4.cmd
```

or directly:

```bat
python harness\local.py start --profile harness\profile.json --open
python harness\local.py status
python harness\local.py stop
```

The server binds `127.0.0.1:8090` only. `--open` opens the built-in chat UI. The OpenAI-compatible
API is at `/v1`.

## Benchmark

```bash
python harness/measure.py short --repeat 2
python harness/measure.py 16k --long 16000
python harness/measure.py 256k --long 261000
```

Each run writes a timestamped JSON into `results/`. Long runs fail loudly if the needle is not
recalled or the prompt length is off by more than 128 tokens.

## Watch the WDDM cliff

```powershell
.\harness\vram_probe.ps1 -Seconds 60
```

Any non-zero `Shared Usage` that grows during decode means the process crossed the Windows WDDM
budget and is paging over PCIe. Lower `--moe-host-mb` or `--prefill-chunk`. See
[`../docs/TUNING.md`](../docs/TUNING.md).

## Profiles

| File | Engine | Notes |
|---|---|---|
| `profile.json` | Seppia `sm_75` | shipped daily driver: seal2 + hybrid DFlash2/Suffix, 256K, 1,500 MB host |
| `profile-seppia.json` | Seppia `sm_75` | explicit alias |
| `profile-turing-r2.json` | Seppia `sm_75` | Opt-in adaptive profile for modified 22 GiB cards |
| `profile-turing-r2-strict.json` | Seppia `sm_75` | Same budget with `min_confidence: 0`; scoped text comparison |
| `profile-strata.json` | Strata Hybrid | comparison engine |
| `profile-mtp.json` | Strata MTP-3 | 256K needle specialist |
| `profile-dflash2.json` | nInfer | comparison engine |

The Strata/nInfer profiles are included so the comparison is reproducible, but those binaries are
not part of this repository. Point `local.py` at your own builds or remove those profiles. The
`profile-strata.json` draft paths are `REPLACE_ME/...` on purpose; set them to your own pack files.
