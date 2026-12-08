# Strata `sm_75` comparison build

Strata is a separate inference engine, not part of this repository's CMake build. We kept it in the
comparison because it is the strongest alternative on this card, and because one of its prefill
kernels had the same Turing shared-memory problem as Seppia.

## The fix

`patches/strata-sm75-gdn.patch` is the `sm_75` delta for Strata's GDN chunk-scan prefill.

The kernel builds two 64×128 FP32 tiles for the KKT solve. The padded layout needs:

```
2 × 64 × (128 + 1) × 4 B = 66,048 B
```

Turing's opt-in shared-memory limit is **65,536 B**. The kernel could not launch on `sm_75` without
either dropping the row pad or shrinking the tile.

The patch adds `include/strata/prefill/gdn_chunk_layout.hpp`:

```cpp
enum class GdnKktLayout { Padded, Swizzled };

constexpr GdnKktLayout gdn_kkt_cuda_layout(int compute_capability) {
    return compute_capability == 75 ? GdnKktLayout::Swizzled : GdnKktLayout::Padded;
}

template<GdnKktLayout Layout>
constexpr int gdn_kkt_index(int row, int col, int state_size) {
    const int stride = state_size + (Layout == GdnKktLayout::Padded ? 1 : 0);
    const int in_row = Layout == GdnKktLayout::Swizzled ? (col ^ (row & 31)) : col;
    return row * stride + in_row;
}
```

On `sm_75` the tiles are exactly **65,536 B** with an XOR swizzle (`col ^ (row & 31)`) that keeps
shared-bank accesses spread. On other architectures the padded layout is unchanged. The patch also
adds a host-only test (`tests/program/gdn_chunk_layout_test.cpp`) that checks the swizzle is a
bijection and that the byte counts match.

Apply it to a Strata checkout:

```bash
git clone https://github.com/Niko1221/Strata.git
cd Strata
git apply /path/to/strata-sm75-gdn.patch
```

The patch is written against the Strata `engine/` tree, so apply it at the repository root.

## Why it is here

The Seppia port and the Strata patch solve the same class of problem: Ampere code assumes 100 KiB of
shared memory, and Turing has 64 KiB. The Seppia fix is `tile_m = 32` in `wgemm_q8`; the Strata fix
is an XOR-swizzled 64 KiB KKT tile. Both keep the fast path instead of falling back to a slow kernel.

The Strata results in the comparison table come from this build:

| Config | Short | 256K time to first text | 256K decode |
|---|---:|---:|---:|
| Strata MTP-3 | 111.28 tok/s | 190.4 s | 87.54 tok/s |
| Strata Hybrid | 112.29 tok/s | 162.8 s | 76.54 tok/s |

In the logged roughly 256K needle workload, Strata MTP-3 streamed at 87.54 tok/s and Seppia
streamed at 54.08 tok/s. Each long-context figure is from one request. These are results for the
recorded configurations, not an isolated test of attention or speculative acceptance. The
[harness notes](BENCHMARKS.md#interpreting-throughput) explain the limits of this comparison.
