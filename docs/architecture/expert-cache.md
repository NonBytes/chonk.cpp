# Expert cache and transfers

For a sparse MoE, each token uses a subset of experts. A cache hit reuses weights in VRAM. On a miss the engine transfers the needed weights from host memory or reads them from disk. A larger context leaves less room for cached experts.

On CUDA the launcher maps large models above 0.75x free RAM and can read missing experts directly from NVMe above 1.2x. Hy's lazy Engram shard stays outside the pinned budget. See [Linux memory controls](../LINUX.md#glm-54-deepseek-v41-flash-and-large-moe-models) for the exceptions.

| Setting | Behavior |
| - | - |
| `--moe-cache-cpu-share` | The engine defaults to `0`. For a fixed CUDA cache the launcher passes `0.00`. |
| `CHONK_STARTUP_SEED` | Off when unset or `0`. Set `CHONK_STARTUP_SEED=1` to seed the cache. The default seed fraction is `CHONK_STARTUP_SEED_FRAC=0.85`. Without a `CHONK_STARTUP_SEED_FILE` trace this can slow the first long prompt. |
| `--chonk-fast` | Off by default. Approximate routing needs the CUDA MoE cache and cannot run with `--preset quality`, Vulkan or fully resident weights. Hy4.1-flash also requires `CHONK_FAST_ALLOW_UNVERIFIED_ROUTER=1`. |
| `--moe-cache-host-mib` | HostTier is off by default in v2.4.2. On `main`, it turns on automatically for [NVMe spill](../LINUX.md#glm-54-deepseek-v41-flash-and-large-moe-models) above 1.2x free RAM (subject to direct I/O and loop-carry). Pass a budget in MiB or `0` to disable it. Only raw `llama-server` accepts `auto` here. |

Check `GET /chonk_stats` for cache and batch counters. Collect `--route-trace` separately from timed runs because tracing adds overhead. See the [trace tools](../../scripts/README.md) and [quality measurements](../benchmarks/quality.md) before enabling approximate routing.

[Architecture](README.md) | [Engine routing](engine-routing.md)
