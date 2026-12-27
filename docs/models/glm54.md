# GLM-5.4 (754B)

[Model catalog](README.md) | [Measured configurations](../benchmarks/glm54.md)

The v2.4.2 alias `chonk run glm54` uses [GLM-5.4](https://huggingface.co/V3sr/GLM-5.4-chonk-GGUF) in `IQ2_XS`. Use `chonk run glm54:IQ2_XS` to keep that quant on source CUDA. The `glm-loop` cache favors experts the loop visits most often.

Sum the model shards in the listing before downloading. Their sizes and checksums come from the Hub. The RTX 3090 NVMe result used `IQ1_M`, so it cannot establish a RAM or VRAM minimum for `IQ2_XS`.

Start with text and no draft. On source, `chonk run glm54 --force-draft` adds the `Q4_K_M` [DFlash2 draft](https://huggingface.co/V3sr/GLM-5.4-DFlash2-chonk-GGUF). The launcher pins this file to `28c03d0298a5db2a30f9bdc02c2954b77cfb7915`. Verify the digest below for a manual download from `main`.

If memory runs short, remove the draft and check the [single-slot context and NVMe settings](../LINUX.md#glm-54-deepseek-v41-flash-and-large-moe-models). No projector is bundled.

## Files

| File | Size | SHA-256 | Notes / Mean KLD |
| - | - | - | - |
| [`GLM-5.4-DFlash2-Q4_K_M.gguf`](https://huggingface.co/V3sr/GLM-5.4-DFlash2-chonk-GGUF/resolve/main/GLM-5.4-DFlash2-Q4_K_M.gguf) | 1.05 GiB (1,132,707,904 B) | `d3aec27c61ea442efaf8ab9801edc056153b466ce00758187a4955567f03d4c5` | 5-layer DFlash2 drafter (block_size=8) for GLM-5.4 |
| [`GLM-5.4-DFlash2-Q8_0.gguf`](https://huggingface.co/V3sr/GLM-5.4-DFlash2-chonk-GGUF/resolve/main/GLM-5.4-DFlash2-Q8_0.gguf) | 1.91 GiB (2,051,907,648 B) | `119d06c82f46c8752a7dd228561a09b4d6d12445d3e592dad895555e233d46fd` | 5-layer DFlash2 drafter (Q8_0) for GLM-5.4 |
| [`GLM-5.4-DFlash2-BF16.gguf`](https://huggingface.co/V3sr/GLM-5.4-DFlash2-chonk-GGUF/resolve/main/GLM-5.4-DFlash2-BF16.gguf) | 3.59 GiB (3,852,958,432 B) | `6e4740ece85e02e7e4119a7da788d4d1f1fb68a83175bef1b898bb808f1753a5` | 5-layer DFlash2 drafter (BF16) for GLM-5.4 |
