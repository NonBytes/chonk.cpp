# Qwen4-35B-A3B (v2.0)

[Model files and setup](../models/qwen4.md) | [Methodology](methodology.md) | [All results](README.md)

<picture><source media="(prefers-color-scheme: dark)" srcset="../charts_v2/card1_qwen4_exact_3090_dark.png"><img src="../charts_v2/card1_qwen4_exact_3090_light.png" width="1200" alt="Fresh Qwen4 decode and a separate edit"></picture>

On a Windows RTX 3090, four new prompts averaged 195.7 tok/s with the embedding table in host RAM. All five token hashes matched the quantized reference, including a separate edit.

Download [Unsloth shard 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf), the [host table](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/resolve/main/Qwen4-35B-A3B-engram-Q8_0.gguf_file) and the [draft](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/resolve/main/dflash2-Qwen4-35B-A3B-Q4_K_M.gguf). The table replaces shard 2. Keep the `.gguf_file` extension.

Put the patched `llama-server` on PATH and set both variables in your model folder.

- PowerShell: `$env:CHONK_QWEN4_HOST_PLE=1; $env:CHONK_DFLASH2_BELLMAN=1`
- Bash: `export CHONK_QWEN4_HOST_PLE=1 CHONK_DFLASH2_BELLMAN=1`

```text
llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ple Qwen4-35B-A3B-engram-Q8_0.gguf_file -ot "per_layer_token_embd=CPU,token_embd.weight=CUDA0" -c 8192 -np 1 --spec-type draft-dflash2 --spec-draft-model dflash2-Qwen4-35B-A3B-Q4_K_M.gguf --spec-draft-sampling greedy --spec-draft-n-max 4 --temp 0
```

The [per-prompt table](../BENCHMARKS.md#qwen4-35b-a3b) gives 195.66 tok/s after warmup and 247.26 tok/s on the edit. The run generated 512 tokens per prompt. The command uses 8,192 tokens of context and greedy sampling. The summary gives no seed or same-host CPU-offload rate.

The hash check compares identical quantizations. The [0.160167 Mean KLD](quality.md) concerns the body quantization, above the 0.050 cutoff. The summary does not identify its reference weights.
