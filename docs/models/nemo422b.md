# NemoChonk Flash 422B

[Model catalog](README.md)

The v2.4.2 launcher supports `chonk run nemo422b`. Use `chonk run nemo422b:IQ2_M` to pin the catalog choice on source builds.

The [422B repository](https://huggingface.co/V3sr/NemoChonk-Flash-422B-A24B-chonk-GGUF) also lists `IQ2_XS`, `IQ3_XS`, `MXFP4`, `Q4_K_M`, `mtp-MXFP4` and `mmproj`.

Check the combined shard sizes in the listing before downloading. The launcher discovers them at run time. This guide has no fixed checksums or measured RAM or VRAM minimum for that pack. Allow for [NVMe spill](../LINUX.md#glm-54-deepseek-v41-flash-and-large-moe-models) if it exceeds free memory.

The alias downloads neither a draft nor a projector. Use `-md` for a compatible local draft or `--mmproj` for a projector without a draft. Keep every shard of one quant together. The [95B recipe](nemochonk.md) uses different files.
