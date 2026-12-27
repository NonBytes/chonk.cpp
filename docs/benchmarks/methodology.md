# How to compare runs

Use a row from the [results index](README.md) and its linked [model setup](../models/README.md). Record the launcher and engine commits, patch, OS, driver, GPU, VRAM, host RAM, PCIe link and storage. Save the exact command, GGUF revisions and hashes, quant, draft and routing flags.

## Keep workloads separate

| Workload | What to time |
| - | - |
| Cold Novel | Clear the cache and use unseen coding, prose and reasoning prompts without copied spans. Report decode separately from prompt processing. |
| Warm Novel | Keep weights resident and give the warmed server different unseen prompts. |
| Iterative Edit | Record the reused span, matching settings and any suffix or copy acceleration. Keep edits out of both novel means. |
| Prefill | Count prompt tokens per second at the stated prompt length. Include batch and microbatch sizes. |
| Serving | Report total output over wall time including prefill, concurrency, context per slot and latency. |

Save the prompts or identifiers, input and output token counts, seed, sampling parameters, context and slot count. Match host, build, weights, quant, prompts, seed and context across each comparison. State what changed. Keep JSON, agent tasks and edits separate from the headline.

## Reading the historical results

In v2.4.1 the cold and warm columns are geometric means over three and two unseen prompts respectively. The summaries give no exact prompt text, seed or context. The [v2.0 warm column](nemochonk.md#nemochonk-95b-q8_0-mxfp4-v20) repeats one prompt immediately and cannot substitute for Warm Novel.

The v2.4.1 control ran `-ot "ffn_.*_exps=CPU"` with `LLAMA_MOE_CACHE_IN_GRAPH=0` and no draft. The default runs added both caching and drafting. To isolate one change, hold the other fixed. Record the same-host baseline and absolute rates alongside the ratio.

## Quality and provenance

For [Mean KLD](quality.md), identify the reference engine and weights, corpus, chunk size and count. Separate a routing change on identical weights from a quantization change. Record token agreement independently. Link raw evidence and flag missing fields instead of inferring them from another run.

The [historical guide](../BENCHMARKS.md#where-to-find-the-evidence) describes which runs have [local receipts](../receipts/). The v2.4 charts summarize external records. They establish no rate for later releases.
