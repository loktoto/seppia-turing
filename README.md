# Seppia Turing

**An independent Seppia fork focused on NVIDIA Turing (CUDA `sm_75`).**

[Upstream Seppia](https://github.com/sfumato-ai/seppia) is Sfumato AI's C++20/CUDA inference engine. This fork explores support for Turing-class cards, including the RTX 20-series. It is not an official upstream build or an NVIDIA project.

## Start here

| If you want to… | Go to… |
| --- | --- |
| Use upstream Seppia on a supported GPU | [Upstream README and setup](https://github.com/sfumato-ai/seppia#readme) |
| See stable upstream packages | [Upstream releases](https://github.com/sfumato-ai/seppia/releases) |
| Review the engine structure | [Design notes](DESIGN.md) |
| Review use and redistribution terms | [License](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.txt) |

## Where Turing stands

The Turing work targets compatibility routes for Tensor Core operations, attention and mixture-of-experts kernels on `sm_75`. This branch is pinned to [upstream `5ff85701`](https://github.com/sfumato-ai/seppia/commit/5ff85701c13121a88a5d0c4e9bb04361fe44e349), an older upstream revision. It is not a replacement for the default branch and does not include later upstream fixes. Treat it as a local development preview; do not expose its HTTP server to a network. The port has no verified installer, release binaries or performance claim from this fork. Upstream context-length and throughput figures do not establish Turing performance.

## Credits and license

Seppia was created by **ScrapeGraphAI Inc. (d/b/a Sfumato AI)** and upstream contributors. This fork retains the [Business Source License 1.1](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.txt). Seppia is source-available; consult the license's Additional Use Grant and version-specific change date for applicable terms.

## Preview build

Inspect [the build preset](CMakePresets.json) and the source-build wrappers for [Windows](scripts/build-seppia-turing.cmd) and [Linux](scripts/build-seppia-turing.sh). Both target `sm_75` and assume the CUDA Toolkit, a compatible compiler and CMake installed. A clean build and runtime acceptance on this exact review commit have not yet been verified.
