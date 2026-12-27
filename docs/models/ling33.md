# Ling-3.3-flash

[Model catalog](README.md) | [Measured configurations](../benchmarks/ling33.md)

**Source only.** The v2.4.2 binaries predate `bailingmoe3`. After a [Linux build](../LINUX.md#build), request the exact text pack from the checkout.

```bash
python3 chonk_launch.py --bin-dir llama_src/build/bin run ling33:IQ2_XS
```

The catalog default for `chonk run ling33` is `IQ2_XS`. Download all 14 shards of [V3sr/Ling-3.3-flash-chonk-GGUF](https://huggingface.co/V3sr/Ling-3.3-flash-chonk-GGUF). The `IQ2_XS-Q6p` pack totals 161.56 GiB (173,469,926,016 B).

Source CUDA can select a different quant automatically. Check for missing parts if loading fails. The launcher discovers shard checksums from the listing. The pre-release tests include a 24 GB RTX 3090 with 62.7 GiB of RAM and NVMe. A separate pinned run used up to 152.7 GiB of resident memory. Plan for [NVMe spill](../LINUX.md#glm-54-deepseek-v41-flash-and-large-moe-models) on smaller hosts.

Drafting is off by default. Add `--force-draft` to the source command for the [DSpark draft](https://huggingface.co/V3sr/Ling-3.3-flash-dspark-chonk-GGUF). This recipe covers text only.

## Files

| File | Size | SHA-256 | Notes / Mean KLD |
| - | - | - | - |
| [`Ling-3.3-flash-dspark-Q4_K_M.gguf`](https://huggingface.co/V3sr/Ling-3.3-flash-dspark-chonk-GGUF/resolve/6c9c4f97d8e694b4e2470ede1541695f27a9a2b3/Ling-3.3-flash-dspark-Q4_K_M.gguf) | 3.55 GiB (3,806,780,960 B) | `ec30e87346260e0c7ee26fd95eae20da6370d46346a68fcaf075c447b8ec7230` | Optional DSpark draft |
