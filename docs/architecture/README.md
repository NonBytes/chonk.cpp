# How chonk.cpp runs a model

The [Python launcher](../../chonk_launch.py) resolves model files, checks memory, chooses presets and starts the server. [Engine routing](engine-routing.md) selects the executable. The patched server loads the GGUF and moves experts as the model routes tokens.

<picture><source media="(prefers-color-scheme: dark)" srcset="../visuals_v2/chonk_v24_arch_dark.png"><img src="../visuals_v2/chonk_v24_arch_light.png" alt="chonk.cpp v2.4.2 VRAM expert cache, dynamic HostTier, and lazy Engram architecture"></picture>

## Where to look in the source

- [Expert cache](expert-cache.md) explains how VRAM, RAM and disk interact. The [host core](../../csrc/chonk_moe_cache_core.hpp) and [self-test](../../csrc/chonk_selftest.cpp) cover standalone cache behavior.
- The [CUDA fill kernels](../../csrc/chonk_cuda_fill_kernels.cuh), [GDP3 argmax](../../csrc/chonk_gdp3_argmax.cuh) and [compile check](../../csrc/chonk_cuda_verify.cu) live beside the host core.
- The [engine patch](../../patches/chonk-v2.4.patch) integrates chonk with upstream `llama.cpp`. Check the [base and engine pins](../V2_RELEASE_ROADMAP.md#engine-provenance) before applying it. The [engine history](../BENCHMARKS.md#what-changed-in-the-engine) describes the interfaces.

The patch includes [sparse attention](https://github.com/ggml-org/llama.cpp/pull/35176), [GLM-5.4](https://github.com/ggml-org/llama.cpp/pull/35707) and DFlash-2 block controls (`--[no-]spec-draft-full-block`). See [benchmarks and Windows checks](../BENCHMARKS.md) and [archived receipts](../receipts/).

## Host self-test

Run from the repository root with CMake and a C++17 compiler. The default target needs no GPU or weights.

```bash
cmake -S csrc -B build/host
cmake --build build/host
ctest --test-dir build/host --output-on-failure
```

[Build the server](../LINUX.md#build) | [Script index](../../scripts/README.md) | [Documentation](../README.md)
