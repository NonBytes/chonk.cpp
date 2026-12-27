# Other MoE presets

[Model catalog](README.md)

Use `chonk serve MODEL.gguf --preset auto` with a local GGUF. These are architecture names for presets, with no v2.4.2 download alias, fixed quant, automatic draft or projector. Verify all files against the provider's listing.

| Model | GGUF Architecture | Notes |
| - | - | - |
| MiniMax-M3 | `minimax-m3` | Auto NVMe decode above 1.2x free RAM on CUDA; benchmarks pending |
| Kimi-K3.1 | `kimi-k31` | Auto NVMe decode above 1.2x free RAM on CUDA; benchmarks pending |
| Step-3.5 | `step35` | Auto NVMe decode above 1.2x free RAM on CUDA; benchmarks pending |
| Mistral-Large-4 | `mistral-large4` | Auto NVMe decode above 1.2x free RAM on CUDA; benchmarks pending |
| Gemma-4-26B-A4B | `gemma4` | Compact MoE preset; benchmarks pending |

Check the GGUF architecture if detection fails. Disk use depends on the chosen quant. Check available RAM and VRAM with `chonk doctor` and read the [memory guide](../LINUX.md#less-ram-than-the-model) before increasing context. These presets have no measured fit minimum here.
