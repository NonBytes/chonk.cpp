# Ling-3.3-flash on one GPU

[Setup and weights](../models/ling33.md) | [Methodology](methodology.md) | [All results](README.md)

On v2.5.0 engine `23727490` with zero `CHONK_*` environment flags (`llama-server -c 8192 -b 2048 -ub 512 -fa on -cmoe --moe-cache-mib 12288 --moe-cache-host-mib 49152`, `pp113`/`pp103`, 300 output tokens), `IQ2_XS-Q6p` on an RTX 5090 and Samsung 990 PRO used 55.1-55.6 GiB of resident RAM (RSS) and decoded **7.53 tok/s cold** and **7.98 tok/s warm** (`v250_pr29_gen5_5090_receipt.json`).

## Pre-release measurements

The runs below used `IQ2_XS-Q6p`, temperature 0 and seed 42. Context was 8,192 tokens without a draft and 4,096 tokens with DSpark `Q4_K_M`. The [builds](#build-and-evidence) predate the v2.5.0 release defaults.

Each row shows two requests in order, **cold / warm**. HostTier sizes are requested budgets. Default means no tiering flags or draft in these tests. Each request generated 300 tokens with prompt caching off. The RTX 4090 used a different prompt for the warm follow-up.

| GPU / placement | Mode | Input tokens | Prefill (tok/s) | Decode (tok/s) | DSpark accepted/proposed (cold, warm) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| RTX 3090, 148.30 GiB pinned (HostTier fallback) | Static pinning | 643 | 79.93 / 82.36 | 13.33 / 14.27 | Off |
| RTX 3090, 36 GiB HostTier | Default | 553 | 5.98 / 6.45 | 2.13 / 2.07 | Off |
| RTX 3090, 36 GiB HostTier | Tiered | 565 | 5.99 / 6.30 | 2.48 / 2.67 | Off |
| RTX 3090, 36 GiB HostTier | DSpark | 571 | 5.53 / 6.04 | 1.36 / 1.44 | 190/540, 186/575 |
| RTX 3090, 36 GiB HostTier | Tiered + DSpark | 589 | 5.35 / 5.71 | 1.74 / 1.69 | 206/460, 200/505 |
| RTX 4090, 27.25 GiB HostTier | Default | 113 / 103 | 14.67 / 13.90 | 7.94 / 7.55 | Off |
| RTX 4090, 48 GiB HostTier | Tiered + `io_uring` `READ_FIXED` | 113 / 103 | 14.44 / 15.06 | 10.22 / 10.47 | Off |
| RTX 5090, pinned RAM | Default | 541 | 106.62 / 112.63 | 18.15 / 18.74 | Off |
| RTX 5090, pinned RAM | Tiered | 553 | 105.23 / 109.99 | 17.32 / 18.45 | Off |
| RTX 5090, pinned RAM | DSpark | 559 | 92.90 / 100.54 | 11.11 / 15.60 | 186/580, 211/435 |
| RTX 5090, pinned RAM | Tiered + DSpark | 577 | 92.25 / 97.93 | 15.68 / 11.30 | 214/430, 186/560 |
| RTX 5090, 48 GiB HostTier | Tiered + DSpark | 601 | 47.44 / 50.73 | 10.15 / 11.31 | 195/515, 196/510 |

The [README](../../README.md#gpus--speed) lists 150.2 / 150.3 GiB for the pinned runs; both measure process resident memory (RSS). The 148.30 GiB pinned-expert figure in the pre-release table below counts only pinned expert weights on the older pre-release 5090 run.

**Tiered** runs enabled `CHONK_HOST_RESERVATIONS=1`, `CHONK_TIER_ENGINE=1` and `CHONK_PREFILL_TIER=1` together.

- **RTX 3090 (pinned RAM).** The server pinned 148.30 GiB of experts and used 150.2-151.0 GiB of resident memory (RSS). The requested 48 GiB HostTier could not use direct I/O, so the server switched to static pinning.
- **RTX 3090 (62.7 GiB RAM).** Of the 36 GiB requested, HostTier allocated 27.37 GiB by default and 27.24 GiB with tiering. On this host, tiered decode was fastest with drafting off. Prefill recorded no tier hits.
- **RTX 4090 (Ubuntu 24.04, 385.1 GiB RAM).** With the 48 GiB budget, pageable expansion was enabled. HostTier pinned the whole allocation. RSS was 55.8-56.6 GiB. The direct NVMe read counter reported 7.085 GB/s. The CPK4 fast-open fix came after this run.
- **RTX 5090 (503.5 GiB RAM).** With tiering and 148.30 GiB of experts pinned, DSpark accepted 49.77% of proposals cold. With 48 GiB HostTier it accepted 37.86% cold and 38.43% warm.

*On the 3090 and 5090, cold and warm prompts had different tags. Input lengths varied across configurations. DSpark used a smaller GPU expert cache and a 4,096-token context vs 8,192 without drafting. These runs do not isolate individual settings.*

## Build and evidence

Five external receipts cover the v2.5.0 zero-flag NVMe run and the pre-release table. They are outside the [repository archive](../receipts/).

| GPU and placement | Build | Receipt |
| - | - | - |
| RTX 5090, 48 GiB HostTier with Samsung 990 PRO NVMe (zero flags) | `23727490` (`906ca5bc`) | `v250_pr29_gen5_5090_receipt.json` |
| RTX 3090, pinned | `1fba03fb` | `ling33_3090_pr6_receipt.json` |
| RTX 3090, 62.7 GiB RAM with NVMe | `0eb58efd` | `v250_paired_3090-paired-64g_receipt.json` |
| RTX 4090, HostTier | `d479e7e0` | `d479e7e0_u2404_ling33_receipt.json` |
| RTX 5090, 503.5 GiB RAM | `0eb58efd` | `v250_paired_5090-ling_receipt.json` |

These are individual requests. Keep them separate from the v2.4.1 Cold Novel and Warm Novel geometric means. There is no matched CPU-offload baseline or Mean KLD comparison for these pairs. The pinned RTX 3090 run and the 62.7 GiB run used different hosts.
