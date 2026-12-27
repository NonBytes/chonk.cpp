# NemoChonk decode and prefill

[Model files and setup](../models/nemochonk.md) | [Methodology](methodology.md) | [All results](README.md)

## NemoChonk-95B and GLM-5.4 (754B)

The v2.4.1 NemoChonk results below used [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) `IQ3_XXS` with `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`. The `nemochonk` alias downloads V3sr `Q8_0-MXFP4` by default.

| Model | GPU / mode | VRAM / Host RAM (MoE cache) | Baseline cold | chonk cold | Speedup | Warm | Edit |
| - | - | -: | -: | -: | -: | -: | -: |
| NemoChonk-95B | RTX 3060 12 GB, `IQ3_XXS` + MTP-2 | 11.0 / 33.8 GiB (4.2 GiB) | 8.99 (`-ot`) | 48.18 | 5.36x | 57.85 | 44.93 |
| NemoChonk-95B | RTX 5080 16 GB, `IQ3_XXS` + MTP-2 | 14.9 / 33.8 GiB (7.9 GiB) | 28.88 (`-ot`) | 115.86 | 4.01x | 129.88 | 119.33 |
| NemoChonk-95B | RTX 3090 24 GB, `IQ3_XXS` + MTP-2 | 22.6 / 33.8 GiB (15.7 GiB) | 24.22 (`-ot`) | 85.89 | 3.55x | 105.13 | 84.02 |
| NemoChonk-95B | RTX 4090 24 GB, `IQ3_XXS` + MTP-2 | 22.6 / 33.7 GiB (15.6 GiB) | 29.59 (`-ot`) | 101.87 | 3.44x | 127.48 | 103.55 |
| NemoChonk-95B | RTX 5090 32 GB, `IQ3_XXS` + MTP-2 | 30.5 / 33.8 GiB (23.3 GiB) | 50.28 (`-ot`) | 195.14 | 3.88x | 258.66 | 197.83 |
| NemoChonk-95B | RTX 6000 Ada 48 GB, `IQ3_XXS` + MTP-2 | 37.5 / 33.7 GiB (30.5 GiB) | 41.75 (`-ot`) | 134.34 | 3.22x | 170.69 | 122.62 |
| NemoChonk-95B | RTX PRO 6000 96 GB Max-Q, `IQ3_XXS` + MTP-2 | 37.7 / 33.8 GiB (30.5 GiB) | 64.60 (`-ot`) | 186.29 | 2.88x | 225.29 | 156.89 |

The separate [GLM-5.4 NVMe run](glm54.md) used a different baseline. For Nemo, the v2.4.1 cold and warm columns measure decode in tok/s on three and two unseen prompts respectively. The default run used unpruned routing with zero direct NVMe traffic. The same-host `-ot` control disabled caching and drafting. Exact prompts, seed and context are absent from the [external run summary](../BENCHMARKS.md#where-to-find-the-evidence).

- NemoChonk `--chonk-fast` (0.0056 KLD) helped PCIe-bound cards. RTX 3060 reached 52.59 cold, 58.58 warm and 46.61 edit. RTX 3090 reached 110.70 warm and 101.28 edit. RTX 4090 reached 132.21 warm.
- Default routing was faster on the PCIe 5.0 16 GB and 32-96 GB cards (96.6-98.7% VRAM hits).
- Historical NemoChonk run (2.4.0, RTX 3090) - 90.62 cold (3.99x vs 22.74 `-ot`), 101.45 warm, 93.04 cold with `CHONK_HY4_FUSED_OPS=1`.

See [routing quality](quality.md) for the WikiText-2 sample and the separate BF16-MXFP4 comparisons.

## NemoChonk-95B Q8_0-MXFP4 (v2.0)

In v2.0 (`2f2ac13`), Cold measures the first request on a running server. Warm repeats the same prompt immediately. Both exclude prefill. C32 includes prefill across 32 concurrent requests.

| GPU | Peak VRAM (MiB) | Cold (tok/s) | Warm (tok/s, repeat prompt) | C32 aggregate (tok/s) |
| - | - | - | - | - |
| RTX 3060 12 GB | 10,019 | 14.9 | 28.1 | N/A |
| RTX A4000 16 GB | 12,967 | 40.3 | 67.3 | N/A |
| RTX 3090 24 GB | 21,672 | 102.6 | 216.7 | 431.8 |
| RTX 4090 24 GB | 21,626 | 112.9 | 236.9 | 443.8 |
| RTX 5090 32 GB | 30,100 | 218.5 | 623.4 | 733.5 |

The [Linux host matrix](../BENCHMARKS.md#vast-hosts) lists MTP decode at 8,192 tokens on the 3060 and 16,384 on the other cards. The short Python request ran twice. The [three-GPU rerun](../BENCHMARKS.md#decode-and-prompt-processing) used startup warmup and `n_match=12`. No seed is listed. [C32](serving.md) ran without a draft.

## NemoChonk PP32K prefill

| GPU | v2.1 (tok/s) | [v2.3-rc1 opt-in](../BENCHMARKS.md#v23-prefill-and-serving-update-rtx-5090--rtx-3090) (tok/s) |
| - | -: | -: |
| RTX 5090 | 12,809 (MXFP8 + overlap) | 14,212 (FP4) |
| RTX 3090 | 3,912 | 4,332 (BF16 GDP) |

On RTX 5090, MXFP8 averaged 0.000001 KLD on WikiText-2. Pure `Q8_0` reached 10,644 tok/s.

See the [v2.1 measurements](../BENCHMARKS.md#v21-prefill-and-serving-update-rtx-5090--rtx-3090) and [v2.3-rc1 evidence limits](../BENCHMARKS.md#compatibility-and-evidence) for the builds and available logs.
