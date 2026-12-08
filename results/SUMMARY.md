# Raw results

Except for the native llama.cpp baseline, the JSON files here are `measure.py` reports: server-reported usage, first-token time, total time,
streamed decode rate, and the generated text (for recall checks).

## Final shipped binary

| File | Workload | Median decode | Recall |
|---|---|---:|---|
| `20261208-065709-seppia-sm75-shipped-short.json` | 3 tasks × 2 repeats, 192 tok | **135.02 tok/s** | — |
| `20261208-065721-seppia-sm75-shipped-16k.json` | 15,975-token needle, 128 tok | **91.96 tok/s** | ✅ |
| `20261208-065734-seppia-sm75-shipped-256k.json` | 260,976-token needle, 128 tok | **54.08 tok/s** | ✅ |

## Optimization checkpoints

| File | What changed | Median decode |
|---|---|---:|
| `20261208-055048-seppia-sm75-champ-short.json` | partial-layer MoE cache, 1,500 MB host | 137.73 tok/s |
| `20261208-055111-seppia-sm75-champ-256k.json` | same, 256K | 45.93 tok/s |
| `20261208-055640-seppia-sm75-m1800-p512-256k.json` | 1,800 MB host, prefill 512 | 51.65 tok/s |
| `20261208-061536-seppia-sm75-qsa16-256k.json` | native FP16 QSA indexer | 50.90 tok/s |
| `20261208-064242-seppia-sm75-split512-16k.json` | aligned tail split | 57.67 tok/s @ 16K |

The final binary combines the QSA indexer, the tail split, and the 1,500 MB host profile, but these runs do not isolate the effect of any single change.

## Comparison engines

| File | Engine | Workload | Median decode |
|---|---|---|---:|
| `20261207-225351-baseline.json` | llama.cpp | short | 44.22 tok/s |
| `20261208-000628-ninfer-dev-p128-rk4-dflash2-6.json` | nInfer | short | 133.24 tok/s |
| `20261208-001608-ninfer-dev-p128-rk4-dflash2-6-nocublas-16k.json` | nInfer | 16K | 91.47 tok/s |
| `20261208-004056-ninfer-dev-p128-rk4-dflash2-6-256k.json` | nInfer | 256K | 60.56 tok/s |
| `20261207-232704-strata-int8-mtp3-mmap.json` | Strata MTP-3 | short | 111.28 tok/s |
| `20261207-232718-strata-int8-mtp3-mmap-256k.json` | Strata MTP-3 | 256K | 87.54 tok/s |
| `20261208-014912-strata-df2-65k-turbo-short.json` | Strata Hybrid | short | 112.29 tok/s |
| `20261208-014927-strata-df2-65k-turbo-256k.json` | Strata Hybrid | 256K | 76.54 tok/s |

The llama.cpp file uses its native `/completion` timing fields, not `measure.py` streaming; the
`median_decode_tps` field is the native decode timing; it is not an identical measurement method.

## Reading a report

```json
{
  "median_streamed_decode_tps": 135.02,
  "results": [
    {
      "usage": {"prompt_tokens": 49, "completion_tokens": 192},
      "first_token_seconds": 0.167,
      "total_seconds": 1.48,
      "streamed_decode_tps": 146.02,
      "end_to_end_output_tps": 130.12,
      "output": "..."
    }
  ]
}
```

`streamed_decode_tps` excludes the first token (prefill/TTFT), which is the number people mean by
"decode speed". `end_to_end_output_tps` includes TTFT, which is why it is lower.
