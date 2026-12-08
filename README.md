# Seppia Turing

**An independent Seppia fork focused on NVIDIA Turing (CUDA `sm_75`).**

[Upstream Seppia](https://github.com/sfumato-ai/seppia) is Sfumato AI's C++20/CUDA inference engine. This fork explores support for Turing-class cards, including the RTX 20-series. It is not an official upstream build or an NVIDIA project.

## Start here

| If you want to… | Go to… |
| --- | --- |
| Review the experimental Turing code | [Turing preview branch](https://github.com/loktoto/seppia-turing/tree/preview/sm75-turing) (older upstream base; not build-verified) |
| Fork the preview and reproduce measurements | [Fork, build and benchmark guide](docs/TURING-VALIDATION.md) |
| Use upstream Seppia on a supported GPU | [Upstream README and setup](https://github.com/sfumato-ai/seppia#readme) |
| See stable upstream packages | [Upstream releases](https://github.com/sfumato-ai/seppia/releases) |
| Review the engine structure | [Design notes](DESIGN.md) |
| Review use and redistribution terms | [License](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.txt) |

## Where Turing stands

The Turing work targets compatibility routes for Tensor Core operations, attention and mixture-of-experts kernels on `sm_75`. The port is experimental, with no verified installer, release binaries or performance claim from this fork. Upstream context-length and throughput figures do not establish Turing performance.

## Credits and license

Seppia was created by **ScrapeGraphAI Inc. (d/b/a Sfumato AI)** and upstream contributors. This fork retains the [Business Source License 1.1](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.txt). Seppia is source-available; consult the license's Additional Use Grant and version-specific change date for applicable terms.
