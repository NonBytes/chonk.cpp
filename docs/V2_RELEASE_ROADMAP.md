# chonk.cpp prebuilt releases

Use the [quickstart](../README.md#quickstart) to install the published v2.4.2 binaries. You need 64-bit Python 3.10+, an x86-64 CPU with AVX2, FMA, F16C and BMI2, and a compatible GPU driver. Vulkan also needs a loader.

## Installation and upgrades

1. Download the Bash or PowerShell installer from the release tag.
2. Run the installer with the same version pinned. It selects CUDA or Vulkan, downloads the matching archive and checks its SHA-256 against `SHA256SUMS.txt` before extraction. A missing, ambiguous or mismatched checksum stops installation.

The installers in this checkout preserve unmanaged files. They back up managed files during replacement and attempt to restore them if an upgrade fails. Keep model downloads outside the install directory.

After installing the `chonk` command, the installers print the next steps. Run `chonk doctor` to check your setup and `chonk run nemochonk` to download the model and start the server.

## Release archives

The [release workflow](../.github/workflows/release-binaries.yml) builds four archives. Each includes `llama-server`, `llama-cli`, `llama-perplexity`, the Python launcher, licenses and `BUNDLE_INFO.txt`. Linux archives also include `run_chonk.sh`.

| Backend | Linux tar.gz | Windows zip | Runtime |
| - | - | - | - |
| CUDA | `linux-x64-cuda` | `windows-x64-cuda` | Bundled CUDA 12.8 runtime and cuBLAS libraries. NCCL disabled. |
| Vulkan | `linux-x64-vulkan` | `windows-x64-vulkan` | System Vulkan driver and loader. The launcher sets `LLAMA_NEMOCHONK_GDP3=0`. |

CUDA release builds target `75;80;86;89;120a-real` and enable `CHONK_SM120A_MXFP4_TC` for Blackwell. See the [Linux build guide](LINUX.md) for source builds.

## Engine provenance

The published v2.4.2 archives use `llama.cpp` base `80ca635` and engine `5385768`. Check `BUNDLE_INFO.txt` for the engine commit and patch SHA-256 of a specific archive.

Source builds from `main` apply [`patches/chonk-v2.4.patch`](../patches/chonk-v2.4.patch) to `llama.cpp` base `5090ef2882aa8c665218b633b840ef48afd186c0`. The patch comes from engine commit `b14b2283c353b86839a2bd7c3dd48b387ab8ac43` and includes the [sparse attention backport](https://github.com/ggml-org/llama.cpp/pull/35176).
