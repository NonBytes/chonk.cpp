# GLM-5.4 on NVMe

[Model files and setup](../models/glm54.md) | [Methodology](methodology.md) | [All results](README.md)

On a separate RTX 3090 NVMe test, GLM-5.4 GSQ-RCO `IQ1_M` decoded at 1.29-1.35 tok/s with HostTier (21.6 GiB VRAM, 23.0 GiB host cache). The single-threaded, uncached Windows IOCP baseline measured 0.27 tok/s. Full Q4 benchmarks are pending.

This Windows test belongs to the [external v2.4 records](../BENCHMARKS.md#where-to-find-the-evidence). It compares disk paths on one host. The summary does not specify the exact build, draft, prompt, seed, context or Mean KLD reference.

The result covers neither the alias's `IQ2_XS` pack nor DeepSeek. See the [large-model settings](../LINUX.md#glm-54-deepseek-v41-flash-and-large-moe-models) and the [separate NemoChonk CPU-offload comparison](nemochonk.md#nemochonk-95b-and-glm-54-754b).
