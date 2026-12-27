# GLM-4.7-Flash

[Model catalog](README.md)

Run `chonk run glm47flash` with v2.5.0 for the single `Q8_0-BF16p` file (31.54 GiB). The pack keeps MLA in BF16 and works in stock `llama.cpp` too.

The text alias has no automatic draft or projector. Check free host RAM and the VRAM estimate with `--dry-run` before loading. If context does not fit, reduce `-c` and use one slot. No measured memory minimum is available for this pack.

## Files

| File | Size | SHA-256 | Notes / Mean KLD |
| - | - | - | - |
| [`GLM-4.7-Flash-Q8_0-BF16p.gguf`](https://huggingface.co/V3sr/GLM-4.7-Flash-chonk-GGUF/resolve/main/GLM-4.7-Flash-Q8_0-BF16p.gguf) | 31.54 GiB (33,862,223,168 B) | `3030f56370431ba5806c6d348fa9b70d0ce458ee827a42c0506c809f42ee2289` | 0.018182 KLD vs BF16 (96.86% Top-1). Keeps MLA in native BF16. Also runs in stock `llama.cpp` |
