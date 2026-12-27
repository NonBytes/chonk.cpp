# Quality and fidelity

[Methodology](methodology.md) | [Archived pack evaluations](../BENCHMARKS.md#archived-pack-evaluations) | [All results](README.md)

<picture><source media="(prefers-color-scheme: dark)" srcset="../charts_v2/card3_quality_and_vram_envelope_dark.png"><img src="../charts_v2/card3_quality_and_vram_envelope_light.png" width="1200" alt="How close to llama.cpp? KLD drift, token agreement, hosted GGUF KLD, and archived Q8_0 task scores"></picture>

We have not measured Hy4.1-flash `IQ2_M-Q6p` against BF16. For the other models, the reference depends on what the test measures.

- With the same NemoChonk `Q6_K-MXFP4` weights, unpruned routing measured 0.001809 mean KLD against stock `llama.cpp` over 572 WikiText-2 chunks (PPL 6.6908 vs 6.6890).
- Against NemoChonk `BF16-MXFP4` reference weights, `Q8_0-MXFP4` measured 0.00211 mean KLD and `Q6_K-MXFP4` measured 0.00475. Compact H128-IQ3_S measured 0.030447 against `Q6_K-MXFP4`.
- The Qwen4 speed test used Unsloth `UD-IQ4_XS` (0.160167 mean KLD, above the [0.050 cutoff](../BENCHMARKS.md#quantization-error)). Its five matching token hashes compare runs at the same quantization.
- In the [archived W31 run](../BENCHMARKS.md#w31-token-agreement), all ten 512-token NemoChonk edits matched the greedy reference exactly. Only 1/10 short cases matched.
- With approximate `--chonk-fast` routing, NemoChonk-95B `IQ3_XXS` measured 0.005647 mean KLD and 97.06% top-1 agreement over 32 WikiText-2 chunks.

The [Windows RTX 3090 test](../BENCHMARKS.md#quantization-error) reused stock logits for the same-weight comparison. The v2.4.1 [NemoChonk](nemochonk.md) speed row uses GSQ-RCO, while the installer selects Q8_0-MXFP4. The [Qwen4 recipe](qwen4.md) reproduces the quantized comparison. See [Hy4.1-flash](hy41flash.md) for the unpruned configuration.

For primary evidence, check the [receipt archive](../receipts/) and its [coverage limits](../BENCHMARKS.md#where-to-find-the-evidence).
