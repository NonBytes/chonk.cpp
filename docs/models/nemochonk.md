# NemoChonk Nano 95B

[Model catalog](README.md) | [Measured configurations](../benchmarks/nemochonk.md)

**v2.4.2** | 51.51 GiB for the model and draft together. The v2.0 Q8_0 tests covered 12-32 GB GPUs. The v2.4.1 speed chart used a different pack, GSQ-RCO `IQ3_XXS`.

`chonk run nemochonk` pairs the 95B `Q8_0-MXFP4` model with the MTP draft. Budget about 64 GB of RAM for a full load of Q8_0 or Q6_K and 48 GB for Compact H128-IQ3_S.

If the full pack exceeds free RAM, check [disk streaming](../LINUX.md#--disk-stream). For a local Compact file, set `CHONK_DUALBANK_ENABLE=1`. For the default files, run this in the download folder.

```bash
chonk -m NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf -md mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf --preset auto
```

## Vision

Run without a draft. Pass `--no-mmproj-offload` to keep the image encoder on CPU, or `--mmproj-on-demand` to free projector VRAM between images (on Windows, pinned projector weights still count toward shared GPU memory).

```text
chonk -m NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf --mmproj mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf -c 8192 -np 1
```

The projector link has no published checksum in this table.

## Files

| File | Size | SHA-256 | Notes / Mean KLD |
| - | - | - | - |
| [`NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf) | 53.38 GB (53,382,838,528 B) | `e79d2191f53f239f8e136d73a755d0cec24f28c12bf636005b4f5465d9cd474a` | v2.0 speed tables. 0.00211 KLD vs BF16-MXFP4 |
| [`NemoChonk-Nano-95B-A7B-Preview-Q6_K-MXFP4.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-Q6_K-MXFP4.gguf) | 52.19 GB (52,189,010,176 B) | `f4a6c4bd3ba7295386db7d239c503aa6d2787b4f3acfbf7e5b8bb3540a64869f` | 0.00475 KLD vs BF16-MXFP4. 0.001809 KLD vs stock over 572 chunks |
| [`NemoChonk-Nano-95B-A7B-Q6K-F16p-DualBank-H128-IQ3_S-im256.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Q6K-F16p-DualBank-H128-IQ3_S-im256.gguf) | 42.38 GiB (45,505,748,960 B) | `37dded6c3c280cd4ae6461f665302ca32cd73d32e1aff729c108a921927870e4` | 0.030447 KLD vs Q6_K-MXFP4. Set `CHONK_DUALBANK_ENABLE=1` |
| [`mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf`](https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/main/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf) | 1.80 GiB (1,928,586,464 B) | `62d56f8c3599cdc8299c33f05ce162053ca425027100b1edefb8ef8080f9069e` | Optional MTP draft |
| [ggml-org Q8_0 projector](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/main/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf) | 1.83 GB | - | Vision projector |
