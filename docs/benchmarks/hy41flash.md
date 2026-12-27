# Hy4.1-flash (220B)

[Model files and setup](../models/hy41flash.md) | [Measurement protocol](methodology.md) | [All results](README.md)

[V3sr `IQ2_M-Q6p`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF) (6.04 GiB trunk) + [DFly2.1 Q4_K_M](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF). Same prompts, seven hosts. Compare within rows.

v2.4.1 decode (tok/s), excluding prefill. Cold and warm are geometric means over three and two unseen prompts, respectively. `-ot` uses the same build, untuned CPU experts (`-ot "ffn_.*_exps=CPU"`, `LLAMA_MOE_CACHE_IN_GRAPH=0`) and no draft. Default Hy4.1-flash (DFly2.1) and NemoChonk (MTP-2) runs used unpruned routing and recorded zero direct NVMe traffic. [Benchmark guide](../BENCHMARKS.md).

| GPU / mode | VRAM / Host RAM (MoE cache) | `-ot` cold | chonk cold | Speedup | Warm | Edit | JSON | Agentic |
| - | -: | -: | -: | -: | -: | -: | -: | -: |
| RTX 3060 12 GB (default) | 11.0 / 48.4 GiB (3.8 GiB) | 4.22 | 13.75 | 3.26x | 14.16 | 12.21 | 11.63 | 13.57 |
| RTX 5080 16 GB (default) | 14.8 / 48.3 GiB (7.5 GiB) | 11.30 | 38.88 | 3.44x | 44.67 | 37.06 | 40.37 | 44.58 |
| RTX 3090 24 GB (default) | 22.6 / 48.4 GiB (15.3 GiB) | 15.44 | 41.81 | 2.71x | 45.75 | 49.76 | 39.51 | 43.72 |
| RTX 4090 24 GB (default) | 22.6 / 48.4 GiB (15.2 GiB) | 19.22 | 47.98 | 2.50x | 49.35 | 45.31 | 47.09 | 50.05 |
| RTX 5090 32 GB (default) | 30.4 / 48.3 GiB (22.9 GiB) | 17.53 | 101.13 | 5.77x | 108.32 | 88.94 | 94.42 | 102.81 |
| RTX 5090 32 GB (`CHONK_HY4_FUSED_OPS=1`) | 30.4 / 48.3 GiB (22.9 GiB) | 17.53 | 103.41 | 5.90x | 100.47 | 91.87 | 100.17 | 104.28 |
| RTX 6000 Ada 48 GB (default) | 46.4 / 48.3 GiB (38.9 GiB) | 18.10 | 94.27 | 5.21x | 112.11 | 129.44 | 100.68 | 121.55 |
| RTX PRO 6000 96 GB Max-Q (default) | 54.9 / 48.3 GiB (47.2 GiB) | 28.79 | 115.46 | 4.01x | 141.65 | 120.69 | 115.71 | 138.62 |

- PP5.6K without a draft (tok/s) - 200.9 (3060), 525.8 (5080), 308.5 (3090), 367.1 (4090), 571.8 (5090), 374.4 (6000 Ada), 634.1 (PRO 6000).
- `CHONK_HY4_FUSED_OPS=1` - PRO 6000 112.12 cold, 128.52 JSON, 148.47 agentic. RTX 3090 41.66 cold, 50.36 edit, 45.25 agentic.
- RTX 4090 24 GB, 4-bit `IQ4_XS`, no draft - 23.91 cold (1.89x vs 12.63 `-ot`), 23.02 warm, 22.43 edit.

The v2.4.1 summary omits seed, context and exact prompts. The [run logs are external](../BENCHMARKS.md#where-to-find-the-evidence). [Mean KLD against BF16](quality.md) is unmeasured for this pack.
