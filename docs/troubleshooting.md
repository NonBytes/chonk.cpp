# Troubleshooting

## The server does not start

1. Run `chonk doctor` in a fresh terminal. If the command is missing, check the [install path](../README.md#quickstart).
2. Confirm your [model files](models/README.md) belong to the same quant. Keep both Hy shards. For Qwen4, keep the host table's `.gguf_file` extension.
3. Preview the launch with `--print-cmd`. For Ling or `--engine` routing details, see [engine routing](architecture/engine-routing.md).
4. After loading finishes, run `curl -i http://localhost:8080/health` (`curl.exe` in PowerShell). Expect HTTP 200. Check the server port and [client base URL](CLIENTS.md) if requests still fail.

## Memory or performance problems

Reduce `-c` and start with `-np 1`. Each client shares the total context. Leave space for the draft and projector or try text without either. If the weights exceed free RAM, review [mapping and direct reads](LINUX.md#less-ram-than-the-model) and the [expert cache](architecture/expert-cache.md).

- Slow on Windows? Compare identical workloads at `--temp 0` (client and server). Higher temperatures can reduce draft acceptance. Check PCIe under load, reserve WDDM VRAM and confirm `--print-cmd` shows `-lm none` (`mmap` off).
- VRAM estimate? Override the 24 GB `--dry-run` default with `--vram-gib`.
- Linux `SIGILL`? v1.2.2+ drops v1.2.0's GFNI requirement ([#6](https://github.com/V3sr/chonk.cpp/issues/6)). [Portable builds](https://github.com/V3sr/chonk.cpp/pull/11) require AVX2, FMA, F16C and BMI2.
- `pattern ^ses` warning? JSON Schema conversion requires both anchors. `^ses.*$` matches one line starting with `ses`.

For a reproducible problem, include the command, version, GPU, driver, RAM, quant and error in a [bug report](../.github/CONTRIBUTING.md). Remove private paths, tokens and prompts.
