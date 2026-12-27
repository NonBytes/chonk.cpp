# DeepSeek-V4.1-Flash

[Model catalog](README.md)

Use the local `deepseek41` preset with a compatible GGUF. The v2.4.2 launcher has no `deepseek41` download alias. Replace `MODEL.gguf` with the path to your first shard.

```bash
chonk serve MODEL.gguf --preset auto
```

There is no default quant, automatic draft or projector for this text recipe. Check the provider's shard sizes and checksums. No measured RAM or VRAM minimum is available here.

If the launcher fails to recognize the model, check `general.architecture` for `deepseek41`. CUDA can [read missing experts directly from NVMe](../LINUX.md#glm-54-deepseek-v41-flash-and-large-moe-models) during decode. The [GLM-5.4 result](../benchmarks/glm54.md) covers a different model.
