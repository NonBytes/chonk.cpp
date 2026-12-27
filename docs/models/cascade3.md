# Nemotron Labs Cascade-3 30B-A3B

[Model catalog](README.md)

Run `chonk run cascade3` on v2.4.2 for `Q5_1-F16p` (24.65 GiB). Download one file. The `Q8_0` alternative takes 33.19 GiB and has the lowest measured Mean KLD of the three against BF16.

The alias starts in text mode without a draft or projector. No RAM or VRAM minimum was measured here. Check the plan with `--dry-run` and reduce context or switch to the smaller pack if memory runs short.

## Files

| File | Size | SHA-256 | Notes / Mean KLD |
| - | - | - | - |
| [`Nemotron-Labs-Cascade-3-30B-A3B-Q5_1-F16p.gguf`](https://huggingface.co/V3sr/Nemotron-Labs-Cascade-3-30B-A3B-chonk-GGUF/resolve/main/Nemotron-Labs-Cascade-3-30B-A3B-Q5_1-F16p.gguf) | 24.65 GiB (26,463,002,240 B) | `8f1e88dc3696e861f63d9589e26e23d286a6e19f8d65b92fce31e29b35f805dd` | 0.026284 KLD vs BF16 (93.48% Top-1) |
| [`Nemotron-Labs-Cascade-3-30B-A3B-Q5_1-Q8_0-F16p.gguf`](https://huggingface.co/V3sr/Nemotron-Labs-Cascade-3-30B-A3B-chonk-GGUF/resolve/main/Nemotron-Labs-Cascade-3-30B-A3B-Q5_1-Q8_0-F16p.gguf) | 28.92 GiB (31,052,816,000 B) | `2769eacd7e430524e23c2f74fd4e4c298dcaadd16b04a6e655e06e6b9d4e1cfc` | 0.022101 KLD vs BF16 (93.63% Top-1) |
| [`Nemotron-Labs-Cascade-3-30B-A3B-Q8_0.gguf`](https://huggingface.co/V3sr/Nemotron-Labs-Cascade-3-30B-A3B-chonk-GGUF/resolve/main/Nemotron-Labs-Cascade-3-30B-A3B-Q8_0.gguf) | 33.19 GiB (35,642,629,760 B) | `9e574f19900816a380ce462e424e0f38d9c48f570c396abcde708d82e34133a6` | 0.017355 KLD vs BF16 (94.66% Top-1) |
