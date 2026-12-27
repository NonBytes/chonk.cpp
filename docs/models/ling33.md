# Ling-3.3-flash

[Model catalog](README.md) | [Measured configurations](../benchmarks/ling33.md)

The [v2.5.0 installer](../../README.md#quickstart) includes Ling-3.3-flash text support (`bailingmoe3`). Start with automatic pack selection.

```bash
chonk run ling33
```

On CUDA the launcher selects a quant based on available memory and complete packs. To match the benchmark weights, run `chonk run ling33:IQ2_XS`. The [IQ2_XS-Q6p pack](https://huggingface.co/V3sr/Ling-3.3-flash-chonk-GGUF) totals 161.56 GiB (173,469,926,016 B) across 14 shards. The launcher reads checksums from the listing. For manual downloads, get all 14 shards.

Allow for [NVMe spill](../LINUX.md#glm-54-deepseek-v41-flash-and-large-moe-models) on smaller hosts. An RTX 3090 ran with 62.7 GiB RAM and NVMe. The [pinned RTX 3090 run](../benchmarks/ling33.md) used 150.2-151.0 GiB of resident memory.

Drafting is off by default. Run `chonk run ling33 --force-draft` to use the [DSpark draft](https://huggingface.co/V3sr/Ling-3.3-flash-dspark-chonk-GGUF). This recipe covers text only.

## Files

| File | Size | SHA-256 | Notes / Mean KLD |
| - | - | - | - |
| [`Ling-3.3-flash-dspark-Q4_K_M.gguf`](https://huggingface.co/V3sr/Ling-3.3-flash-dspark-chonk-GGUF/resolve/6c9c4f97d8e694b4e2470ede1541695f27a9a2b3/Ling-3.3-flash-dspark-Q4_K_M.gguf) | 3.55 GiB (3,806,780,960 B) | `ec30e87346260e0c7ee26fd95eae20da6370d46346a68fcaf075c447b8ec7230` | Optional DSpark draft |
