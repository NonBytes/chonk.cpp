# Ornith-1.5 35B-A3B

[Model catalog](README.md)

Run `chonk run ornith15` on v2.4.2 for `Q4_K_M-Q8p` (22.00 GiB). Pick one of the four files. The smallest also works with stock `llama.cpp`.

The text alias includes no draft or projector. There is no measured RAM or VRAM minimum here. Use `--dry-run` to check the plan. If the larger packs exceed free memory, try the default quant or a shorter context.

## Files

| File | Size | SHA-256 | Notes / Mean KLD |
| - | - | - | - |
| [`Ornith-1.5-35B-A3B-Q4_K_M-Q8p.gguf`](https://huggingface.co/V3sr/Ornith-1.5-35B-A3B-chonk-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q4_K_M-Q8p.gguf) | 22.00 GiB (23,624,382,752 B) | `298a253b6ed3672f808ea463bab088f95be8349964d692697a1dfffc8db65ae9` | 0.043806 KLD vs BF16 (90.73% Top-1). Also runs in stock `llama.cpp` |
| [`Ornith-1.5-35B-A3B-Q4_K_M-F16p.gguf`](https://huggingface.co/V3sr/Ornith-1.5-35B-A3B-chonk-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q4_K_M-F16p.gguf) | 24.63 GiB (26,441,709,856 B) | `95fbbee26ebffe2bb5b1d730b6c6e71dcb6c0e0fbefdab4f3779c583d7c0c3bc` | 0.039918 KLD vs BF16 (91.08% Top-1) |
| [`Ornith-1.5-35B-A3B-Q5_K_M-F16p.gguf`](https://huggingface.co/V3sr/Ornith-1.5-35B-A3B-chonk-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q5_K_M-F16p.gguf) | 26.52 GiB (28,480,141,600 B) | `4f3bd717988360f091a9aafdf71ec1a62503748ad9cba72d35b5ae1100f3748b` | 0.028103 KLD vs BF16 (93.48% Top-1) |
| [`Ornith-1.5-35B-A3B-Q6_K-F16p.gguf`](https://huggingface.co/V3sr/Ornith-1.5-35B-A3B-chonk-GGUF/resolve/main/Ornith-1.5-35B-A3B-Q6_K-F16p.gguf) | 29.91 GiB (32,116,603,168 B) | `74733f63f79e7ada3c33e0e766c583ed9b477a6265e24a330463864e2e91c1aa` | 0.023866 KLD vs BF16 (93.97% Top-1) |
