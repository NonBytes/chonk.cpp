# Engine selection

The [v2.4.2 installers](../../README.md#quickstart) predate `--engine`. Use a [source checkout](../../README.md#source-builds) to select an engine. The backend chooses the GPU API. The engine chooses the server executable.

`--engine auto|cuda-native|llama` selects the inference engine. The default, `auto`, routes all MoEs and all Vulkan runs to `llama` until the native CUDA engine passes qualification. Forcing `cuda-native` on an unsupported configuration stops the launch.

- Use `--engine llama` to select the patched server explicitly.
- Native selection requires a qualified local single-file model, compatible CUDA hardware and a verified optional bundle. A dry run cannot verify the hardware.
- Use `--print-cmd` on the target machine to inspect the command before serving. If forced native mode fails, read the refusal reason and use `auto` for a supported fallback.

[Architecture](README.md) | [Expert cache](expert-cache.md) | [Troubleshooting](../troubleshooting.md)
