# Multi-user serving and live race

[Client settings](../CLIENTS.md#set-the-context-per-slot) | [NemoChonk files](../models/nemochonk.md) | [All results](README.md)

## Throughput across clients

Stop the single-request server. Restart NemoChonk without a draft (32 slots, 512 tokens each).

```bash
chonk -m NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf -c 16384 -np 32
```

32 concurrent requests, aggregate tok/s - RTX 3090 431.8 and RTX 4090 443.8 (v2.0), RTX 5090 812.0 (v2.1).

<picture><source media="(prefers-color-scheme: dark)" srcset="../charts_v2/card4_multiuser_scaling_dark.png"><img src="../charts_v2/card4_multiuser_scaling_light.png" width="1200" alt="Concurrent batch throughput"></picture>

Use the local file path in the command. The [v2.0 batches](../BENCHMARKS.md#concurrent-serving) used Linux, temperature zero and numbered copies of one Python task. At C32, each request had 30 input and 128 output tokens. Rates include prefill. Only the 5090 had a per-setting warmup. The v2.0 5090 result was 733.52 tok/s. See the [v2.1 update](../BENCHMARKS.md#v21-prefill-and-serving-update-rtx-5090--rtx-3090) for the later run.

## Eight coding agents on one RTX 5090

Linux RTX 5090 | Q8_0-MXFP4 | 8 agents | 6.9s parallel vs 16.2s serial | 2.33x faster | 261.7 tok/s | 8/8 PASS on both runs.

![Serial and parallel runs of the same eight Python tasks](../visuals_v2/chonk_v2_5090_8agent_race_readme.gif)

- [Generate and test eight modules](../../examples/chonk_swarm_demo.py)
- [Pick a solution by running tests](../../examples/chonk_best_of_n.py)
- [Browse all examples](../../examples/), including parallel Git diff review

Use `--mock-server` for CPU dry runs. Isolate generated code in a disposable environment without secrets.

The [race](../BENCHMARKS.md#eight-coding-agents-on-one-gpu) compares wall time for the same tasks on one host. Its pass counts apply only to those tasks. The summary does not specify the seed, context or draft. See [methodology](methodology.md) for how aggregate throughput differs from single-user decode.
