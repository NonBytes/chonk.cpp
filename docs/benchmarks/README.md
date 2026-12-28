# Benchmark results

Choose the **build and weights** that match your run. [Setup pages](../models/README.md) describe the installer defaults. [Historical tables](../BENCHMARKS.md) retain the original host, prompt and version notes.

| Model | Measurement | Evidence |
| - | - | - |
| [Ling-3.3-flash](ling33.md) | v2.5.0 NVMe default (`7.53 cold / 7.98 warm`, RTX 5090 + 990 PRO, 48 GiB host cache) and pre-release pinned RAM / HostTier | [Builds and evidence](ling33.md#build-and-evidence) |
| [Hy4.1-flash](hy41flash.md) | v2.4.1 `IQ2_M-Q6p` with DFly2.1, seven GPUs | [Cold, warm, edits and PP5.6K](hy41flash.md#hy41-flash-220b) |
| [NemoChonk 95B](nemochonk.md) | v2.4.1 GSQ-RCO `IQ3_XXS` with MTP-2 | [Seven GPUs](nemochonk.md#nemochonk-95b-and-glm-54-754b) |
| [NemoChonk 95B](nemochonk.md#nemochonk-95b-q8_0-mxfp4-v20) | v2.0 `Q8_0-MXFP4` with repeated-prompt warm decode | [Five GPUs and PP32K](nemochonk.md#nemochonk-pp32k-prefill) |
| [GLM-5.4](glm54.md) | GSQ-RCO `IQ1_M` on NVMe | [Windows IOCP comparison](../BENCHMARKS.md#day-1-glm-54-and-deepseek-v41-flash-support) |
| [Qwen4](qwen4.md) | v2.0 Unsloth `UD-IQ4_XS` with DFlash-2 | [Four fresh prompts and a separate edit](../BENCHMARKS.md#qwen4-35b-a3b) |

## Cold Novel decode

<picture><source media="(prefers-color-scheme: dark)" srcset="../charts_v2/card_v24_cold_speedups_dark.png"><img src="../charts_v2/card_v24_cold_speedups_light.png" width="1200" alt="chonk.cpp v2.4.1 cold decode speedups vs untuned CPU expert offload across RTX 3090, RTX 4090, RTX 5090, and RTX 6000 Ada"></picture>

The chart compares v2.4.1 default runs with untuned CPU expert offload on the same host. Both caching and drafting change. The [raw v2.4 logs are external](../BENCHMARKS.md#where-to-find-the-evidence).

[Methodology](methodology.md) | [Serving and live race](serving.md) | [Quality and Mean KLD](quality.md) | [Archived receipts](../receipts/) | [Documentation](../README.md)
