# Qwen4-35B-A3B

[Model catalog](README.md) | [Measured configurations](../benchmarks/qwen4.md)

With v2.4.2, `chonk run qwen4` selects `Q5_K_M-F16p` and the host table (about 45.92 GiB together). `chonk run qwen4:Q6_K` selects the larger body. The alias has no automatic draft. The historical 24 GB RTX 3090 run used Unsloth `UD-IQ4_XS` with a separate DFlash-2 draft.

For Qwen4-35B-A3B, budget about 32 GB of system RAM. Download shard 1 and the host embedding table in place of shard 2.

Keep the `.gguf_file` extension. If the loader asks for shard 2, check `--ple`, the environment variable below and the patched server path. A dash marks a file without a checksum in this table.

## Vision

Run without a draft. Pass `--no-mmproj-offload` to keep the image encoder on CPU, or `--mmproj-on-demand` to free projector VRAM between images (on Windows, pinned projector weights still count toward shared GPU memory).

For Qwen4, set `CHONK_QWEN4_HOST_PLE=1` and use the patched `llama-server`.

```text
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple Qwen4-35B-A3B-engram-Q8_0.gguf_file -ot "per_layer_token_embd=CPU,token_embd.weight=CUDA0" --mmproj mmproj-Qwen4-35B-A3B-Q8_0.gguf -c 4096 -np 1
```

## Files

| File | Size | SHA-256 | Notes / Mean KLD |
| - | - | - | - |
| [`Qwen4-35B-A3B-Q5_K_M-F16p-00001-of-00002.gguf`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/resolve/main/Qwen4-35B-A3B-Q5_K_M-F16p-00001-of-00002.gguf) | 25.65 GiB (27,540,528,480 B) | `848531daae706062c9f9702ea60ad7a32aa3fe522ede7f1b967d3916ceaca0c8` | 0.037270 KLD vs Q8_0 (92.89% Top-1). Pair with engram table below |
| [`Qwen4-35B-A3B-Q6_K-F16p-00001-of-00002.gguf`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/resolve/main/Qwen4-35B-A3B-Q6_K-F16p-00001-of-00002.gguf) | 29.04 GiB (31,180,854,624 B) | `ee8a480c99c15436e63d2d91f39f3590f4337028fcd2f7e5a9768752024a5b3e` | 0.028761 KLD vs Q8_0 (93.68% Top-1). Pair with engram table below |
| [`Qwen4-35B-A3B-engram-Q8_0.gguf_file`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/resolve/main/Qwen4-35B-A3B-engram-Q8_0.gguf_file) | 20.27 GiB | - | Host embedding table. 0.0000 PLE KLD. Keep the extension |
| [`dflash2-Qwen4-35B-A3B-Q4_K_M.gguf`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/resolve/main/dflash2-Qwen4-35B-A3B-Q4_K_M.gguf) | 229 MiB | - | DFlash-2 draft for text |
| [`mmproj-Qwen4-35B-A3B-Q8_0.gguf`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) | 586 MiB | - | Vision projector |
| [`adapters/qwen4_astra_wsp_v4.gguf`](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/resolve/main/adapters/qwen4_astra_wsp_v4.gguf) | 489 KiB | - | LoRA adapter. 0.000205 KLD over 16 chunks |
| [Unsloth Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) / [ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/main) | Varies | - | Speed tests used Unsloth `UD-IQ4_XS` shard 1 (0.160167 mean KLD). ggml-org lists plain `Q4_K_M` |
