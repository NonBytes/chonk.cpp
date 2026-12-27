# Hy4.1-flash (220B)

[Model catalog](README.md) | [Measured configurations](../benchmarks/hy41flash.md)

With v2.4.2, `chonk run hy41flash` selects `IQ2_M-Q6p` and DFly2.1. Allow 86.93 GiB on disk including the default draft. The v2.4.1 runs used 48.3-48.4 GiB of host RAM on 12-96 GB GPUs. Leave room for the OS.

Choose a [Hy4.1-flash pack](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF) and download both shards with the same prefix. The engine maps the 33.19 GiB Engram shard on demand, outside VRAM and pinned RAM.
Pair any `hy_v4_flash` GGUF with the DFly2.1 draft. The default draft is `DFly2.1-Q4_K_M`.

A missing second shard or a mismatched prefix prevents a complete load. For manual setup, run this in the directory containing all three files.

```bash
chonk -m Hy4.1-flash-IQ2_M-Q6p-00001-of-00002.gguf -md Hy4.1-flash-DFly2.1-Q4_K_M.gguf --preset auto
```

For vision, omit the draft and pass `--mmproj mmproj-Hy4.1-flash-Q8_0.gguf`. The BF16 projector takes more space.

## Files

| File | Size | SHA-256 | Notes / Mean KLD |
| - | - | - | - |
| [`Hy4.1-flash-IQ2_M-Q6p-00001-of-00002.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-IQ2_M-Q6p-00001-of-00002.gguf) | 53.25 GiB (57,177,205,088 B) | `49a3816690808ff1976d961bd71bdaa6b43f449aa5296549ecd2408c1e7aaf60` | IQ2_M Part 1/2: 6.04 GiB Q6_K/Q8_0/F32 compact trunk, IQ2_S gate/up, IQ3_XXS down, 0 IQ2_XXS |
| [`Hy4.1-flash-IQ2_M-Q6p-00002-of-00002.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-IQ2_M-Q6p-00002-of-00002.gguf) | 33.19 GiB (35,640,346,656 B) | `e82c6a7f53671bd4db8281c62d5c7309530f164cac31b871cbd678a5d2a12908` | IQ2_M Part 2/2 (lazy IQ4_NL Engram table; shared bytes across all 4 packs) |
| [`Hy4.1-flash-IQ3_XS-Q6p-00001-of-00002.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-IQ3_XS-Q6p-00001-of-00002.gguf) | 61.18 GiB (65,689,545,056 B) | `c6dfb51ad84290e563c52cddefc0e36e4c5a724f172088f1fb77f56231fadae4` | IQ3_XS Part 1/2: 6.04 GiB Q6_K/Q8_0/F32 compact trunk, IQ3_XXS gate/up, IQ3_S down, Wiener #35058 |
| [`Hy4.1-flash-IQ3_XS-Q6p-00002-of-00002.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-IQ3_XS-Q6p-00002-of-00002.gguf) | 33.19 GiB (35,640,346,656 B) | `e82c6a7f53671bd4db8281c62d5c7309530f164cac31b871cbd678a5d2a12908` | IQ3_XS Part 2/2 (lazy IQ4_NL Engram table; shared bytes across all 4 packs) |
| [`Hy4.1-flash-IQ4_XS-Q6p-00001-of-00002.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-IQ4_XS-Q6p-00001-of-00002.gguf) | 81.00 GiB (86,970,394,976 B) | `7c6425a378884bc04b805cea7b1b298b87baa2cea2a2897cea59c568275a71bf` | IQ4_XS Part 1/2: 6.04 GiB Q6_K/Q8_0/F32 compact trunk, IQ4_XS gate/up, IQ4_NL down |
| [`Hy4.1-flash-IQ4_XS-Q6p-00002-of-00002.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-IQ4_XS-Q6p-00002-of-00002.gguf) | 33.19 GiB (35,640,346,656 B) | `e82c6a7f53671bd4db8281c62d5c7309530f164cac31b871cbd678a5d2a12908` | IQ4_XS Part 2/2 (lazy IQ4_NL Engram table; shared bytes across all 4 packs) |
| [`Hy4.1-flash-Q4_K_M-Q6p-00001-of-00002.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-Q4_K_M-Q6p-00001-of-00002.gguf) | 89.65 GiB (96,256,584,032 B) | `0f28d0b507ecf7ac7a13e1085cea76f380f9adc03f1d5f6d38722850f9138d1e` | Q4_K_M Part 1/2: 6.04 GiB Q6_K/Q8_0/F32 compact trunk, Q4_K gate/up, Q5_K down |
| [`Hy4.1-flash-Q4_K_M-Q6p-00002-of-00002.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-Q4_K_M-Q6p-00002-of-00002.gguf) | 33.19 GiB (35,640,346,656 B) | `e82c6a7f53671bd4db8281c62d5c7309530f164cac31b871cbd678a5d2a12908` | Q4_K_M Part 2/2 (lazy IQ4_NL Engram table; shared bytes across all 4 packs) |
| [`Hy4.1-flash-DFly2.1-Q4_K_M.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-DFly2.1-Q4_K_M.gguf) | 501.3 MiB (525,674,976 B) | `62ddd4831301d0c17e9edafb3b1af07aa144822b39b696d0cc224a8322e429f7` | Standalone 0.85B DFly2.1 drafter (60-KV schema, default) |
| [`Hy4.1-flash-DFly2.1-Q8_0.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-DFly2.1-Q8_0.gguf) | 868.4 MiB (910,535,136 B) | `0a66d7aeb25ccf38799d01279a0adbc5e567898fa18e68876dae16d0062c9af6` | Standalone 0.85B DFly2.1 drafter (Q8_0) |
| [`Hy4.1-flash-DFly2.1-BF16.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/Hy4.1-flash-DFly2.1-BF16.gguf) | 1.59 GiB (1,709,316,576 B) | `885ad80a7f8160f4619f93bbe62fd5c79db6e0add89870573f439381e903f6f1` | Standalone 0.85B DFly2.1 drafter (BF16) |
| [`mmproj-Hy4.1-flash-Q8_0.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/mmproj-Hy4.1-flash-Q8_0.gguf) | 748.2 MiB (784,523,520 B) | `7788773e0c147e16ff547e81254d5353602167162f1ccf6be2dec8e41d41e16a` | Vision projector (Q8_0) |
| [`mmproj-Hy4.1-flash-BF16.gguf`](https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF/resolve/main/mmproj-Hy4.1-flash-BF16.gguf) | 996.0 MiB (1,044,397,440 B) | `8a006ab19e895a614f9a919bc90fdcfca34ad82e8b2c368accc83ab618a06f15` | Vision projector (BF16) |
