<picture><source media="(prefers-color-scheme: dark)" srcset="docs/visuals_v2/chonk_v24_hero_dark.png"><img src="docs/visuals_v2/chonk_v24_hero_light.png" alt="chonk.cpp v2.4.1 measurements: sparse MoE inference on one NVIDIA GPU with standard GGUFs. Cold decode with unpruned routing on V3sr Hy4.1-flash IQ2_M-Q6p: 101.1 tok/s on one RTX 5090, 94.3 tok/s on one RTX 6000 Ada, 41.8 tok/s on one RTX 3090."></picture>

<a name="chonkcpp"></a>Run 95B to 560B MoE models on one GPU with RAM or NVMe offload.

[Quickstart](#quickstart) | [Models](#models) | [Clients](#clients) | [Source builds](#source-builds) | [Docs](#docs) | [Releases](https://github.com/V3sr/chonk.cpp/releases)

## GPUs & Speed

| Model | Draft / Build | RAM used | RTX 3090 | RTX 5090 |
| :-- | :-- | :-- | --: | --: |
| [NemoChonk 95B](docs/benchmarks/nemochonk.md)<br>IQ3_XXS | MTP-2, v2.4.1 | 33.8 GiB | **85.89** | **195.14** |
| [Hy4.1-flash 220B](docs/benchmarks/hy41flash.md)<br>IQ2_M-Q6p | DFly2.1, v2.4.1 | 48.4 / 48.3 GiB | **41.81** | **101.13** |
| [Ling-3.3-flash 560B](docs/benchmarks/ling33.md)<br>IQ2_XS-Q6p | Off, v2.5.0 pre-release | 150.2 / 148.3 GiB | **13.33** | **18.15** |

**Ling-3.3-flash 560B on NVMe** (~55 GiB RAM, no `CHONK_*` overrides, 48 GiB host cache, v2.5.0) reached **7.53 cold / 7.98 warm tok/s** on RTX 5090 + Samsung 990 PRO ([Ling benchmarks](docs/benchmarks/ling33.md)).

Cold decode in tok/s. Ling rows are single-request (300 tokens); Nemo and Hy rows are 3-prompt geometric means. RAM pairs follow GPU order; Ling reports process RSS on the 3090 and pinned experts on the 5090. [Full benchmarks & methodology](docs/benchmarks/README.md).

## Quickstart

[Verify the download](docs/V2_RELEASE_ROADMAP.md#manual-verification) | On WSL2, update the Windows GPU driver only.

**Windows (PowerShell)**

```powershell
Invoke-WebRequest https://raw.githubusercontent.com/V3sr/chonk.cpp/v2.5.0/scripts/install.ps1 -UseBasicParsing -OutFile install.ps1 -ErrorAction Stop
powershell -NoProfile -ExecutionPolicy Bypass -File install.ps1 -Version v2.5.0
```

**Linux (Bash)**

```bash
curl -fLO https://raw.githubusercontent.com/V3sr/chonk.cpp/v2.5.0/scripts/install.sh &&
bash install.sh --version v2.5.0
```

```bash
chonk doctor
chonk run nemochonk --dry-run
chonk run nemochonk
```

The first `chonk run nemochonk` downloads ~51.5 GiB. In another terminal, run `curl.exe -i http://localhost:8080/health` (Windows) or `curl -i http://localhost:8080/health` (Linux).

### Local GGUFs

```bash
chonk -m model.gguf --preset auto
```

<a name="supported-models"></a>

## Models

| Model | Command | Weights |
| :-- | :-- | :-- |
| [Ling-3.3-flash 560B][ling] | `chonk run ling33` | [IQ2_XS-Q6p][ling-gguf] + [optional DSpark][ling-dspark] |
| [NemoChonk 95B][nemo] | `chonk run nemochonk` | [Q8_0-MXFP4][nemo-gguf] |
| [Hy4.1-flash 220B][hy] | `chonk run hy41flash` | [IQ2_M-Q6p][hy-gguf] |
| [NemoChonk Flash 422B][flash] | `chonk run nemo422b` | [IQ2_M][flash-gguf] |
| [GLM-5.4][glm] | `chonk run glm54` | [IQ2_XS][glm-gguf] |

[GLM-5.3-Flash](docs/models/glm53flash.md) | [GLM-4.7-Flash](docs/models/glm47flash.md) | [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | [Qwen4](docs/models/qwen4.md) | [Ornith-1.5](docs/models/ornith15.md) | [Cascade-3](docs/models/cascade3.md)

## Clients

```bash
chonk connect claude-code
chonk connect cursor
chonk connect openclaw
```

[OpenAI-compatible API](docs/CLIENTS.md) at `http://127.0.0.1:8080/v1`

## Docs

- [Model guides](docs/models/README.md) | [Architecture](docs/architecture/README.md) | [Examples](examples/README.md) | [Troubleshooting](docs/troubleshooting.md)
- <a name="faq-architecture--receipts"></a>[Benchmarks](docs/BENCHMARKS.md) | <a name="multi-user-serving--live-race"></a>[Serving](docs/benchmarks/serving.md) | <a name="quality--fidelity"></a>[Quality](docs/benchmarks/quality.md) | [Receipts](docs/receipts/)
- <a name="hy41-flash-220b"></a>[Hy4.1](docs/benchmarks/hy41flash.md#hy41-flash-220b) | <a name="nemochonk-95b-and-glm-54-754b"></a>[NemoChonk & GLM](docs/benchmarks/nemochonk.md#nemochonk-95b-and-glm-54-754b) | <a name="nemochonk-95b-q8_0-mxfp4-v20"></a>[Q8_0](docs/benchmarks/nemochonk.md#nemochonk-95b-q8_0-mxfp4-v20) | <a name="nemochonk-pp32k-prefill"></a>[PP32K](docs/benchmarks/nemochonk.md#nemochonk-pp32k-prefill) | <a name="qwen4-35b-a3b-v20"></a>[Qwen4](docs/benchmarks/qwen4.md#qwen4-35b-a3b-v20)
- <a name="release-history"></a>[Release notes](docs/releases.md) | <a name="whats-new-in-v250"></a>[v2.5.0](docs/releases.md#whats-new-in-v250) | <a name="whats-new-in-v242"></a>[v2.4.2](docs/releases.md#whats-new-in-v242) | <a name="v241"></a>[v2.4.1](docs/releases.md#v241) | <a name="v240"></a>[v2.4.0](docs/releases.md#v240) | <a name="v23"></a>[v2.3](docs/releases.md#v23) | <a name="v22"></a>[v2.2](docs/releases.md#v22) | <a name="v21"></a>[v2.1](docs/releases.md#v21)

### Source builds

Apply [patches/chonk-v2.4.patch](patches/chonk-v2.4.patch) to `llama.cpp` base `5090ef2882aa8c665218b633b840ef48afd186c0` for engine `315052d559543fce19f3844d4995345a7307a9ff`.

[Linux build guide](docs/LINUX.md) | [Build scripts](scripts/README.md)

## Community

<a name="community--commercial"></a>[Issues](https://github.com/V3sr/chonk.cpp/issues) | [Discussions](https://github.com/V3sr/chonk.cpp/discussions) | [Commercial inquiries][contact]

Built on [llama.cpp](https://github.com/ggml-org/llama.cpp). <a name="contributors"></a>[Contributors](docs/contributors.md) | [MIT license](LICENSE)

[contact]: mailto:andy@v3sr.ca
[ling]: docs/models/ling33.md
[nemo]: docs/models/nemochonk.md
[hy]: docs/models/hy41flash.md
[flash]: docs/models/nemo422b.md
[glm]: docs/models/glm54.md
[ling-gguf]: https://huggingface.co/V3sr/Ling-3.3-flash-chonk-GGUF
[ling-dspark]: https://huggingface.co/V3sr/Ling-3.3-flash-dspark-chonk-GGUF
[nemo-gguf]: https://huggingface.co/V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF
[hy-gguf]: https://huggingface.co/V3sr/Hy4.1-flash-chonk-GGUF
[flash-gguf]: https://huggingface.co/V3sr/NemoChonk-Flash-422B-A24B-chonk-GGUF
[glm-gguf]: https://huggingface.co/V3sr/GLM-5.4-chonk-GGUF
