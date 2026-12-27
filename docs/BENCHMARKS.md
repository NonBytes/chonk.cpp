# chonk.cpp benchmarks and methodology, v2.0 through v2.4

## v2.4 decode and prefill

The [seven-GPU tables](benchmarks/README.md) and hero chart report v2.4.1 measurements. The v2.4.2 installer and newer source builds came later. Compare each configuration with its own baseline on the same host.

- Cold decode is the geometric mean over three unseen prompts. Warm decode uses two more unseen prompts with the model warmed up. The older v2.0 warm test repeated the same prompt.
- Decode rates exclude prompt processing. PP5.6K measures prompt tokens per second without a draft. Edit, JSON and agent workloads have separate columns.
- The untuned CPU baseline used the same build with `-ot "ffn_.*_exps=CPU"`, `LLAMA_MOE_CACHE_IN_GRAPH=0` and no draft. The default chonk runs used the expert cache, unpruned routing and a draft. The ratios include the effects of both caching and drafting.

Hy4.1-flash used V3sr `IQ2_M-Q6p` with DFly2.1 `Q4_K_M`. NemoChonk-95B used ISTA-DASLab GSQ-RCO `IQ3_XXS` with MTP-2. The `nemochonk` alias and the v2.0 tables use V3sr `Q8_0-MXFP4`.

See [methodology](benchmarks/methodology.md), [serving](benchmarks/serving.md) and [quality](benchmarks/quality.md) for the separate comparisons.

### Where to find the evidence

The v2.4 measurements, including the separate GLM-5.4 NVMe run, come from external run records. This repository includes the summaries and charts. The raw v2.4 logs are outside the [receipt archive](receipts/).

The archive includes the v2.3-rc1 RTX 5090 results, the RTX 3090 phase-pure test, older GPU runs and [pack evaluations](#archived-pack-evaluations). Links below identify the exact files and which measurements they cover.

## v2.3.0 engine (`f1abcd2`, RTX 3090)

v2.3.0 ships engine commit `f1abcd2faf7bb445cf104796d40e75a8e8204f25`. The v2.3 tables in the next section were measured on `v2.3-rc1` and have not been rerun on this commit.

The following prefill and drafting tests used one RTX 3090 24 GB on Windows 11 with 64 GB of RAM.

### What changed in the engine

The first v2.3 patch modified 137 upstream files. The release patch modified 77 for chonk and 11 for the [GLM-5.4 backport](https://github.com/ggml-org/llama.cpp/pull/35707) by Atomic Chat. It also added 126 files.

Six interfaces organize the engine code. `ExpertKey`, `VisitSchedule`, `ExpertStore` and `ExpertSet` handle experts, `DraftPolicy` handles drafting and `HookShim` connects to the upstream code.

### Prefill parity with the earlier v2.3 build

PP32K prompt tok/s on `NemoChonk-Nano-95B-A7B-Preview-Q4_K_M-MXFP4.gguf`. We started each server twice, in the order of the rows.

| Server start | Run 1 | Run 2 | Run 3 |
| - | - | - | - |
| Earlier v2.3, first start | 3,428.38 | 3,553.25 | 3,769.36 |
| `f1abcd2`, first start | 3,443.80 | 3,941.92 | 3,997.40 |
| Earlier v2.3, second start | 3,893.76 | 4,087.76 | 4,062.14 |
| `f1abcd2`, second start | 3,853.64 | 3,898.23 | 3,952.46 |

Excluding the first run after each start, median prefill was 3,947.19 tok/s for `f1abcd2` and 3,915.75 for the earlier build (+0.8%). The best single run was 2.2% lower on `f1abcd2` (3,997.40 vs 4,087.76). Both gaps fall within run-to-run variation.

All 12 runs returned the same eight tokens. We used BF16 GDP, the full-prompt sweep and `-ngl 99 -cmoe --moe-cache-mib 6144 -c 36864 -b 32768 -ub 2048 -lm none`.

### One server for long prompts and drafts

NemoChonk with the MTP draft in one server, `-ub 4096`, `--spec-draft-n-max 2` and `--spec-rs-seq-max 31`. It adds `CHONK_SWEEP_UNIFIED=1 CHONK_PP_SINGLE_SWEEP_MTP=1 CHONK_SUFFIX_PATTERNS=1` to the BF16 sweep settings.

| Test | Run 1 (tok/s) | Run 2 (tok/s) | Drafts accepted | Same output as v2.3 |
| - | - | - | - | - |
| PP32K | 2,881.85 | 3,633.45 | n/a | Yes, both runs |
| JSON list, 192 tokens | 104.11 | 146.42 | 184/184, both runs | Yes, both runs |

Run 1 was the first request of each kind after startup. The JSON list repeated a simple pattern. The server accepted all 184 drafts in each run. The test ran on `222420f`, six commits before `f1abcd2`. Its logs and the prefill parity logs are outside this repository.

To reproduce the settings, set `CHONK_SWEEP_UNIFIED=1` and `CHONK_PP_SINGLE_SWEEP_MTP=1` yourself. The launcher clears inherited `CHONK_SUFFIX_PATTERNS`, so pass `--suffix-patterns`.

### Day-1 GLM-5.4 and DeepSeek-V4.1-Flash support

v2.3.0 added [GLM-5.4](https://github.com/ggml-org/llama.cpp/pull/35707) (`glm-loop`) and DeepSeek-V4.1-Flash (`deepseek41`). The GLM cache weights experts by how often the loop visits them. See [large-model settings](LINUX.md#glm-54-deepseek-v41-flash-and-large-moe-models) for memory mapping and direct NVMe reads.

[V3sr/GLM-5.4-chonk-GGUF](https://huggingface.co/V3sr/GLM-5.4-chonk-GGUF) and the [DFlash2 draft](https://huggingface.co/V3sr/GLM-5.4-DFlash2-chonk-GGUF) are published. Full Q4 benchmarks are pending.

A later RTX 3090 test used GLM-5.4 GSQ-RCO `IQ1_M` on NVMe. With 23.0 GiB of HostTier cache, decode reached 1.29-1.35 tok/s. Single-threaded uncached Windows IOCP measured 0.27 tok/s. This test does not establish performance for Q4 or DeepSeek-V4.1-Flash.

---

## v2.3 prefill and serving update (RTX 5090 & RTX 3090)

Engine commit `80cdf04eabbe6077debf7a4d00ac4fe74be75f92` (`v2.3-rc1`), NemoChonk-Nano-95B-A7B `Q8_0-MXFP4`. Every v2.3 kernel below is off by default in the engine. The v2.1 settings ran on the same v2.3 build with the new kernels off.

### RTX 5090 32 GB prefill (Linux, PCIe 5.0 x16, driver 595.91.07)

| Settings (same machine, 0 errors) | PP16K (tok/s) | PP32K (tok/s) | PP32K vs v2.1 | Expert time at PP32K (ms) | 16/16 Exact | PP32K KL | Swept KL, 3 windows |
| - | - | - | - | - | - | - | - |
| v2.1 exact `Q8_0` (reference) | 8,722.77 | 9,702.82 | n/a | 1,180.4 | reference | reference | reference |
| v2.1 MXFP8 + BF16 `gdp3_v2` | 10,149.73 | 11,619.94 | baseline | 1,082.8 | 16/16 | 0.000000 | n/a |
| v2.3 exact `gdp3_v3` + `shared_overlap` + `full_tail` | 11,109.43 | 12,086.09 | +4.0% | 1,088.6 | 16/16 | 0.000000 | 0.000004 |
| v2.3 BF16 `gdp3_v3` + both + 3-stage `mxf8f6f4` | 11,974.01 | 13,354.72 | +14.9% | 801.7 | 16/16 | 0.000000 | 0.000003 |
| v2.3 BF16 `gdp3_v3` + both + 3-stage `m16n8k64` `mxf4nvf4` | 12,809.62 | 14,212.48 | +22.3% | 662.3 | 16/16 | 0.000000 | 0.000002 |

In the v2.3 rows, exact and BF16 describe GDP only. All three kept MXFP8 enabled. KL compares the top 64 next-token probabilities with the reference. The three windows (two 8K, one 16K) used synthetic text because this host lacked `wiki.test.raw`.

The v2.1 settings reached 11,619.94 prompt tok/s on this host and 12,809.03 on the host in the v2.1 section. Use the control in this table to assess the v2.3 kernels.

Settings for the v2.3 rows, on top of the v2.1 prefill settings:

- All three: `CHONK_GDP3_V3=1 CHONK_GDP_CONV_FUSE_V2=1 CHONK_SWEEP_SHARED_OVERLAP=1 CHONK_SWEEP_FULL_TAIL=1`
- `mxf8f6f4`: add `CHONK_SM120A_MXFP4_TC=1`
- `mxf4nvf4`: add `CHONK_SM120A_MXFP4_TC=1 CHONK_SM120A_MXFP4_TC_FP4=1`

`chonk_launch.py` sets these for NemoChonk on CUDA, except with `--disk-stream`. It replaces inherited values of these variables.

| GPU | Default | Opt-in |
| - | - | - |
| RTX 50-series (`sm_120` or later) | BF16 `gdp3_v3`, conv fusion, `shared_overlap`, MXFP8, `mxf8f6f4` | `--full-tail-sweep` for the `mxf8f6f4` row, plus `--blackwell-fp4-prefill` for the `mxf4nvf4` row |
| RTX 30 and 40-series, A100, H100 (`sm_80` to `sm_90`) | exact `gdp3_v3`, conv fusion, `shared_overlap` | `--full-tail-sweep` |

The launcher leaves `CHONK_SWEEP_FULL_TAIL=0` to keep a checkpoint four tokens before the prompt ends. Every row with `mxf8f6f4`, `mxf4nvf4` or `shared_overlap` used `1`. We have no timing for the exact default settings.

The decode and serving tests below ran with the v2.3 prefill kernels off. The quality preset keeps exact GDP and `Q8_0` experts.

### RTX 5090 single user

The `W<=32` adaptive suffix (`CHONK_ADAPTIVE_SUFFIX_W=1`) returned the same tokens as the control on all five prompts, with 0 errors. Both runs matched the archived greedy hashes on the two code edits only (2/5).

| Prompt | Control (tok/s) | Adaptive suffix (tok/s) | Change |
| - | - | - | - |
| Cold | 153.46 | 158.66 | +3.4% |
| Warm | 205.79 | 215.73 | +4.8% |
| Novel Rust | 140.12 | 145.31 | +3.7% |
| Code Edit 1 | 326.34 | 325.24 | -0.3% |
| Code Edit 2 | 690.17 | 712.76 | +3.3% |

We ran each prompt once. The engine ignored `CHONK_FATE_PREFETCH=1` because normal MoE prefetch was on.

The control also served extra 4K prompts. Its transfer and hit counters (49.41 MiB per token, 89.62% hits) cannot be compared directly with the adaptive run (46.33 MiB per token, 90.41% hits).

### RTX 5090 serving

| Mode | Slots | Output (tok/s) | Mixed batches | Mixed batches avoided | Peak VRAM (MiB) |
| - | - | - | - | - | - |
| Default | 32 | 715.56 | 1 | 0 | 22,550 |
| `--phase-pure-waves` | 32 | 481.74 | 0 | 38 | 22,600 |
| `--phase-pure-waves` | 64 | 324.45 | 0 | 58 | 20,620 |

0 errors, 128 output tokens per request. The 64-slot run used a smaller expert cache (11,264 instead of 14,336 MiB) and has no default run to compare with. Phase-pure batches are meant for long prefills next to active decodes, which this short-prompt test does not measure. They stay off by default.

### RTX 3090 24 GB (Windows 11)

| Settings (same machine, 0 errors) | PP32K run 1 | PP32K run 2 | Best vs control |
| - | - | - | - |
| v2.1 exact settings (control) | 4,016.40 | 4,014.10 | baseline |
| v2.3 exact `gdp3_v3` | 3,964.80 | 4,241.63 | +5.6% |
| v2.3 exact `gdp3_v3` + `shared_overlap` + `full_tail` | 4,147.30 | 4,012.82 | +3.3% |
| v2.3 BF16 `gdp3_v3` + `shared_overlap` + `full_tail` | 4,316.15 | 4,331.67 | +7.85% |

Both exact v2.3 configurations varied by 3% to 7% between runs. Only BF16 beat the control in both runs.

The 4K probe used repeated synthetic text because the script could not find WikiText-2. Top-64 KL was 0.000002 for exact `gdp3_v3` and 0.000004 for BF16. Both selected the same top token.

In a separate microbenchmark, the two-pass WY kernel reduced exact-mode time from 3.749 to 2.227 ms (1.683x, relative L2 error 6.78e-6). Compensated BF16 went from 3.466 to 2.200 ms (1.575x, relative L2 error 7.30e-6). The BF16 error was 416x smaller than in `gdp3_v2`.

| Prompt | Default (tok/s) | `--hetero-moe` + adaptive suffix (tok/s) | Change |
| - | - | - | - |
| Cold | 72.78 | 60.21 | -17.3% |
| Warm | 86.97 | 88.70 | +2.0% |
| Novel Rust | 61.84 | 74.22 | +20.0% |
| Code Edit 1 | 115.78 | 118.82 | +2.6% |
| Code Edit 2 | 231.36 | 226.47 | -2.1% |

One pass per prompt. The default matched all five archived greedy hashes. HeteroMoE computes some cache misses on the CPU and is not guaranteed bit-exact. `CHONK_FATE_PREFETCH=1` was set here too, and the server log says it had no effect.

With `-np 4`, a 4,096-token prompt ran alongside two decode requests. The scheduler avoided six mixed batches and ran four bulk prefill batches with no mixed batches. The first request's code word was still correct afterwards. `GET /chonk_stats` returned the cache, prefill and batch counters.

### Compatibility and evidence

For Qwen4, `-ctkidx` sets the sparse attention index type. With `auto`, a `-ctk` value below 8 bits selects `q8_0` for the index. Before v2.3 the index inherited the low-bit type. To restore an older state, specify both types, for example `-ctk q4_0 -ctkidx q4_0`.

The [RTX 5090 archive](receipts/v23_rc1_rtx5090_evidence.json) covers the v2.3-rc1 numbers above. The [RTX 3090 archive](receipts/v23_rc1_rtx3090_phase_pure_canary.json) covers only the phase-pure test. Its prefill and decode rates came from external server logs. The microbenchmark, KL and hash results came from a separate run report.

---

## v2.1 prefill and serving update (RTX 5090 & RTX 3090)

v2.1 adds the layer-major grouped single-sweep prefill executor, 2nd-stream ping-pong `gdp3_v2` overlap, 4x Q-tile BF16 Tensor Core `lightning_indexer`, and Blackwell `cublasLt` MXFP8 (`VEC32_UE8M0`), all measured on NemoChonk-Nano-95B-A7B `Q8_0-MXFP4` with `-lm none`, `-c 36864`, `-b 32768`, `-ub 2048`.

### RTX 5090 32 GB (Linux, PCIe 5.0 x16 54.3 GB/s, driver 595.99.02)

| Settings (same host, 0 errors) | PP16K (tok/s) | PP32K (tok/s) | PP32K Wall (ms) | WT2 Mean KL | 16/16 Exact |
| - | - | - | - | - | - |
| `rc3` exact oracle (control) | 8,964.54 | 9,582.07 | 3,419.7 | oracle | oracle |
| v2.1 pure exact `Q8_0` (no MXFP8) | 9,670.28 | 10,644.37 | 3,078.4 | 0.000000 (PP32K) | 16/16 |
| v2.1 Blackwell MXFP8 + exact `gdp3_v2` | 9,861.92 | 12,466.67 | 2,628.5 | 0.000000 (max 1e-6) | 16/16 |
| v2.1 Blackwell MXFP8 + BF16 `gdp3_v2` | 11,287.92 | 12,809.03 | 2,558.2 | 0.000001 (max 2e-6) | 16/16 |

On this RTX 5090, PP32K rose from 9,582 to 12,809 tok/s (+33.7%) with peak VRAM of 20,226 MiB.

For decode, `--moe-cache-fit -fitt 2560` gave a 20,209.6 MiB cache. Code Edit 2 reached 764.57 tok/s and matched all 512 tokens. Only the two edits matched the greedy reference (2/5). Cold, Warm and Novel Rust diverged. Repeated 4K reached 575.97 tok/s and Diverse 4K reached 563.38 tok/s.

Aggregate serving reached 417.53 tok/s at 8 slots, 657.61 at 16 and 812.01 at 32. The 32-slot run used 22,552 MiB of VRAM.

### RTX 3090 24 GB (Windows 11, PCIe 4.0 x16, Ryzen 9 9950X3D2, 64 GB RAM)

| Settings (same host, 0 errors) | PP32K (tok/s) | PP32K Wall (ms) | Peak VRAM (MiB) | WT2 Mean KL | 16/16 Exact |
| - | - | - | - | - | - |
| `rc3` exact oracle (control) | 3,236.17 | 10,125.6 | 17,900 | oracle | oracle |
| v2.1 exact `Q8_0` (`exact` `gdp3_v2`) | 3,697.47 | 8,862.3 | 18,129 | 0.000000 (max 1e-6) | 16/16 |
| v2.1 `bf16` `gdp3_v2` | 3,912.38 | ~8,375.5 | 18,129 | 0.000000 (max 1e-6) | 16/16 |

With the full v2.1 combined launcher defaults enabled on RTX 3090 (`--moe-cache-fit -fitt 3776`), single-user decode matched 5/5 bit-exact greedy SHAs (Code Edit 2: 214.28 tok/s, Warm: 95.08 tok/s) and bit-exact sampled SHAs (`temp=0.6, top_k=40`, 184.83 tok/s) with 0 errors.

---

## v2.0 five-GPU baseline

Build `2f2ac13f27b785c79689b4f5bd628d173b51230e`. The Linux runs used NemoChonk 95B Q8_0-MXFP4. Decode excludes prefill. Serving counts generated tokens over elapsed time, including prefill.

## Vast hosts

Host RAM is the installed capacity of each rented machine. We measured peak VRAM on a single short Python request. The 3090, 4090 and 5090 decode results come from the three-GPU rerun.

| GPU | Host RAM (GiB) | Context | Peak VRAM (MiB) | Draft | Backend |
| - | - | - | - | - | - |
| RTX 3060 12 GB | 251.73 | 8192 | 10019 | MTP | CUDA |
| RTX A4000 16 GB | 2003.89 | 16384 | 12967 | MTP | CUDA |
| RTX 3090 24 GB | 125.66 | 16384 | 21672 | MTP | CUDA |
| RTX 4090 24 GB | 503.51 | 16384 | 21626 | MTP | CUDA |
| RTX 5090 32 GB | 123.47 | 16384 | 30100 | MTP | CUDA |

Short code, one request. Host RAM shows installed capacity. The 16 GB RTX A4000 reported 15,352 MiB of VRAM.

| Campaign | RTX | RAM (GiB) | VRAM (MiB) | Architecture | Driver | OS |
| - | - | - | - | - | - | - |
| Five GPUs | 5090 | 251.41 | 32,607 | sm_120 | 610.57.04 | Linux 5.15.0-194-generic |
| Five GPUs | 4090 | 503.52 | 24,564 | sm_89 | 615.71.09 | Linux 6.8.0-155-generic |
| Five GPUs | 3090 | 125.45 | 24,576 | sm_86 | 615.71.09 | Linux 6.8.0-147-generic |
| Five GPUs | A4000 | 2003.89 | 15,352 | sm_86 | 595.112.07 | Linux 6.8.0-151-generic |
| Five GPUs | 3060 | 251.73 | 12,288 | sm_86 | 620.85.02 | Linux 7.0.0-44-generic |
| Decode rerun | 5090 | 123.47 | 32,607 | sm_120 | 580.178.04 | Linux 6.8.0-147-generic |
| Decode rerun | 4090 | 503.51 | 24,564 | sm_89 | 610.57.04 | Linux 6.8.0-138-generic |
| Decode rerun | 3090 | 125.66 | 24,576 | sm_86 | 615.71.09 | Linux 6.8.0-155-generic |

## Decode and prompt processing

We sent the same Python prompt twice to a running server. Cold measures the first request. Warm measures the repeat in the same session.

We reran decode on the 3090, 4090 and 5090 at `2f2ac13` using `n_match=12` with startup warmup enabled. As of `b586071`, `chonk_launch.py` uses `n_match=12` and keeps startup warmup on by default. The five-GPU run covers the A4000 and 3060, C1 to C32 serving, prefill and eight-chunk KLD.

| RTX | Cold | Warm | Diverse 4K | Repeated 4K | PP4K | PP32K |
| - | - | - | - | - | - | - |
| 5090 | 218.53 | 623.40 | 501.28 | 550.06 | 2,879 | 3,852 |
| 4090 | 112.92 | 236.85 | 184.37 | 278.98 | 1,652 | 2,565 |
| 3090 | 102.64 | 216.71 | 172.57 | 254.08 | 1,128 | 2,081 |
| A4000 | 40.34 | 67.29 | 52.30 | 55.18 | 1,175 | 1,198 |
| 3060 | 14.94 | 28.11 | 19.95 | 20.34 | 374 | 384 |

Decode, tok/s excluding prefill. Linux, 41 in / 256 out for code, `temp=0`, `cache_prompt=false`, MTP and session n-gram speculation. Sampling (`temp > 0`) or Windows WDDM can change the rates. Each 4K decode column gives the median of three passes per text, 128 tokens out.

Each edit matched all 512 tokens from its archived greedy control. All six short outputs diverged in the rerun (6/12 sequences matched overall). The table shows decode in tok/s.

| RTX | Code Edit 1 | Code Edit 2 |
| - | - | - |
| 5090 | 380.65 | 734.69 |
| 4090 | 142.19 | 249.75 |
| 3090 | 127.72 | 239.21 |

PP counts prompt tokens/s with one output token. PP32K used a 33,792-token context. The table uses the standard profile. Two experimental 5090 prefill runs exceeded its 30,559 MiB cap.

| RTX | PP4K (prompt tok/s) | PP32K (prompt tok/s) |
| - | - | - |
| 5090 | 2,878.52 | 3,852.05 |
| 4090 | 1,652.03 | 2,565.27 |
| 3090 | 1,128.47 | 2,080.73 |
| A4000 | 1,174.54 | 1,197.80 |
| 3060 | 373.91 | 384.18 |

## From v1.1 to v2.0

These Linux runs used different hosts and settings. The table lists the measured rates for each version. Only v2.0 ran C32.

| RTX | Version | Cold | Warm | Diverse 4K | C8 | C32 |
| - | - | - | - | - | - | - |
| 5090 | [v1.1](receipts/vast_rtx5090_32gb_v1_1_receipt.json) | 94.9 | 171.4 | 122.0 | 143.3 | n/a |
| 5090 | v2.0 | 218.5 | 623.4 | 501.3 | 467.1 | 733.5 |
| 4090 | [v1.1](receipts/vast_rtx4090_24gb_v1_1_receipt.json) | 113.1 | 134.3 | 112.2 | 167.6 | n/a |
| 4090 | v2.0 | 112.9 | 236.9 | 184.4 | 186.9 | 443.8 |
| 3090 | [v1.1](receipts/vast_rtx3090_24gb_v1_1_receipt.json) | 97.5 | 119.3 | 108.2 | 130.6 | n/a |
| 3090 | v2.0 | 102.6 | 216.7 | 172.6 | 215.2 | 431.8 |

Linux, tok/s. The first three rates measure decode. C8 and C32 include prefill across the batch. Both versions used 41 in / 256 out for code and 128 out per batch request. At C8, v1.1 used 45 input tokens and v2.0 used 30 input tokens.

- A [separate RTX 3090 run](receipts/rtx3090_arm_e_100tps_finisher_receipt.json) reached 209.1 tok/s at C8. The table uses the Linux suite common to all three cards.
- On the [same Windows RTX 3090](receipts/rtx3090_v2_release_matrix_receipt.json), stock `llama.cpp` decoded at 37.2 tok/s and v1.1 (the archive's `chonk_v2_q8` entry) at 91.3 tok/s. These are three-run medians with Q8_0-MXFP4, 4K context, 3,806 input and 128 output tokens.

## Concurrent serving

We used Linux, Q8_0-MXFP4, no draft and temperature 0. We streamed one batch per setting using numbered copies of the same Python task (30 input and 128 output tokens each). Only the 5090 ran a 64-token warmup per request at each setting.

At C32 (512 tokens per slot), we divided 4,096 output tokens by wall time including prefill. All 189 requests finished across 18 batches. We did not grade the answers.

Each column doubles the number of simultaneous requests. Rates are total output tok/s.

| RTX | -np 1 | -np 2 | -np 4 | -np 8 | -np 16 | -np 32 |
| - | - | - | - | - | - | - |
| 5090 | 118.89 | 191.57 | 276.66 | 467.10 | 656.16 | 733.52 |
| 4090 | 60.94 | 87.55 | 140.78 | 186.89 | 336.33 | 443.76 |
| 3090 | 56.74 | 90.49 | 136.26 | 215.21 | 313.61 | 431.81 |

At eight requests, the 16 GB A4000 delivered 103.93 tok/s and the 12 GB 3060 delivered 33.93 tok/s. We ran those two batches separately.

| RTX | C32 output tok/s | p95 at C8 | p95 at C16 | p95 at C32 |
| - | - | - | - | - |
| 5090 | 733.52 | 2.19 s | 3.11 s | 5.57 s |
| 4090 | 443.76 | 5.46 s | 6.07 s | 9.19 s |
| 3090 | 431.81 | 4.76 s | 6.52 s | 9.48 s |

p95 is the time by which 95% of clients in that batch finished.

## Eight coding agents on one GPU

Linux RTX 5090 | Q8_0-MXFP4 | 8 agents | 6.9s parallel vs 16.2s serial | 2.33x faster | 261.7 tok/s | 8/8 PASS on both runs.

The [swarm example](https://github.com/V3sr/chonk.cpp/blob/v2.0.0/examples/chonk_swarm_demo.py) executes generated Python. **It is not a sandbox.** Use a disposable environment without secrets.

## W31 token agreement

In the original five-GPU run, W31 matched the greedy control on 11/20 sequences (10/10 edits, 1/10 short cases). Only the 4090 matched Short 1. Every GPU diverged on Short 2.

| RTX | Short 1 | Short 2 | Edit 1 | Edit 2 | Mean KLD (8 chunks) |
| - | - | - | - | - | - |
| 5090 | 11/256 | 35/512 | 512/512 | 512/512 | 0.000000 |
| 4090 | 256/256 | 224/512 | 512/512 | 512/512 | 0.000000 |
| 3090 | 25/256 | 104/512 | 512/512 | 512/512 | 0.000001 |
| A4000 | 212/256 | 116/512 | 512/512 | 512/512 | 0.000000 |
| 3060 | 122/256 | 58/512 | 512/512 | 512/512 | 0.000000 |

Cells count matching token positions. The two short tests used the same 49-token prompt and generated 256 and 512 tokens respectively. Each GPU matched both 512-token edits. The last column gives mean KLD for Q8_0-MXFP4 on eight WikiText-2 chunks.

With `n_match=12`, all six edits in the three-GPU rerun matched the archived control. All six short outputs diverged.

| RTX | Short 1 | Short 2 | Edit 1 | Edit 2 |
| - | - | - | - | - |
| 5090 | 9/256 | 26/512 | 512/512 | 512/512 |
| 4090 | 212/256 | 224/512 | 512/512 | 512/512 |
| 3090 | 25/256 | 104/512 | 512/512 | 512/512 |

## Model downloads and SHA-256 checksums

See [supported models](models/README.md) for download links, file sizes and SHA-256 checksums.

## Quantization error

On a Windows RTX 3090, Q6_K-MXFP4 completed 572/572 WikiText-2 chunks (292,864 tokens processed). Mean KLD was 0.001809 +/- 0.000025 against reused stock logits. PPL was 6.6908 vs 6.6890 for stock. SameTopP was 98.045%.

Compact H128-IQ3_S (42.38 GiB) averaged 0.030447 KLD against Q6_K-MXFP4 on 32 WikiText-2 chunks in an earlier Windows RTX 3090 run. Load it with `CHONK_DUALBANK_ENABLE=1` in chonk.cpp. The v2.0 speed tests used Q8_0-MXFP4. We left out Uniform-IQ3_S because its KLD (0.142915) exceeded 0.050.

The Qwen4 UD-IQ4_XS body scored 0.160167 KLD, above the companion cutoff of 0.050. Download the body separately from Unsloth. The five-prompt test below checks token agreement at that same quantization.

## Archived pack evaluations

These older runs used the public `Q8_0-MXFP4` pack. We did not rerun them on `2f2ac13`.

- [LiveCodeBench v6](receipts/stage3_lcb_v6_colab_g4_receipt.json) on RTX PRO 6000 with 32K context. 89.1% (156/175 problems passed).
- [GPQA Diamond](receipts/stage3_gpqa_diamond_pro6000_receipt.json) on RTX PRO 6000. 82.3% (163/198 correct). We counted all 198 questions, including 22 truncated answers at the 16K cap.
- [WikiText-2](receipts/rtx3090_v2_dual_kld_receipt.json) on RTX 3090, 32 chunks with `BF16-MXFP4` as the reference. `Q8_0-MXFP4` measured 0.00211 mean KLD (98.1% same top-1) and `Q6_K-MXFP4` measured 0.00475 (96.9% same top-1).

## Qwen4-35B-A3B

Qwen4-35B-A3B averaged 195.66 tok/s on four fresh prompts after warmup on a Windows RTX 3090. A separate edit reached 247.26 tok/s. Both rates measure decode.

We kept the per-layer embedding table in host RAM. We generated 512 tokens per prompt in one pass with [Unsloth's UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and a DFlash-2 draft from the [V3sr companions](https://huggingface.co/V3sr/Qwen4-35B-A3B-chonk-GGUF/tree/main). At K2048, SHA-256 hashes of the output tokens confirmed 5/5 bit-exact matches to the quantized reference.

| Prompt | Input tokens | Decode (tok/s) |
| - | - | - |
| Rust interval tree | 17 | 169.53 |
| Graph proof | 25 | 178.17 |
| Queue latency | 29 | 214.72 |
| Short Python function | 46 | 220.20 |
| Separate edit | 616 | 247.26 |

## Community RTX 4070 12 GB (64 GB DDR5, Linux CUDA `sm_89`)

`carteakey` tested an RTX 4070 (12,282 MiB, driver `620.85.02`) on a desktop with an Intel Core i5-12600K, 64 GB DDR5 (61 GiB reported) and Linux `7.3.9-1-cachyos`.

These runs used `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE` (45,696 MiB of experts across 28 layers), `q8_0` KV cache and `MemorySwapMax=0` with zero peak swap. The pack and host differ from the Vast runs above.

### `V3sr/chonk.cpp` v2.0.0 + `#35176` vs `carteakey/megachonk`

`MegaChonk` ([`carteakey/megachonk`](https://github.com/carteakey/megachonk)) is a community RTX 4070 Ada `sm_89` fork of `chonk.cpp`, adding `llama.cpp#35314` (`mm-small-k`), `#33995`, `#34667`, `#35301`, `#35356`, partial `CUDA_Host` layer pinning, and `#13` (`--mmproj-on-demand`).

| Build / Profile | Context | `-ub` | Slots | Steady Decode | Peak Decode | PP2K | PP4K | PP16K | Peak VRAM | Swap |
| - | - | - | - | - | - | - | - | - | - | - |
| v2.0.0 + `#35176` (PR `#14`), `BORROW=0`, no draft | 131072 | 2048 | 1,183 | 41.29 t/s | 45.74 t/s | 573.3 t/s | 645.0 t/s | 741.7 t/s | 11,693 MiB | 0 |
| v2.0.0 + `#35176` (PR `#14`), `BORROW=0`, no draft | 131072 | 4096 | 771 | 36.59 t/s | 40.03 t/s | 744.1 t/s | 835.4 t/s | 981.9 t/s | 11,713 MiB | 0 |
| MegaChonk 6K burst (`v1.2.2`-based branch, `BORROW=1`, streaming prefill) | 6144 | 4096 | 2,075 | 51.59 t/s | 54.41 t/s | 1,029.4 t/s | 1,209.8 t/s | n/a | 11,777 MiB | 0 |
| MegaChonk 128K daily (`v2.0.0` + `#35314` + partial-pin, `BORROW=0`) | 131072 | 2048 | 1,183 | 42.33 t/s | 44.25 t/s | n/a | 671.8 t/s | 791.5 t/s | 11,605 MiB | 0 |
| MegaChonk 128K max-prefill (`76a8362`, `BORROW=0`) | 131072 | 4096 | 771 | 37.08 t/s | 38.37 t/s | 793.8 t/s | 887.7 t/s | 1,056.6 t/s | 11,655 MiB | 0 |
| MegaChonk 128K partial-pin 24/28 (`v1.2.2`-based branch, needle run, `10.3 GiB` min free RAM) | 131072 | 512 | n/a | 39.50 t/s | n/a | n/a | n/a | 323.7 t/s (130K) | 11,377 MiB | 0 |

PP4K used 4,325 prompt tokens and PP16K used 18,302. The MegaChonk 6K build started in 27.8 s (328.3 tok/s at PP512). With `-ub 512`, the MegaChonk 128K daily build measured 323.8 tok/s at PP4K and 333.0 at PP16K.

Two retrieval tests returned the expected text.

- MegaChonk partial-pin 24/28 retrieved the needle at 98.05% depth in 129,999 tokens, with 39.50 tok/s decode, 323.7 tok/s prefill and 10,266 MiB minimum free RAM.
- v2.0.0 + `#35176` with `-ub 2048` and `CHONK_TURBO=1` retrieved `COBALT-4419` at 21,370 tokens, with 726.9 tok/s prefill and 34.39 tok/s decode.

The KLD test compared 4,088 positions against `llama.cpp` with f16 KV and the same `MXFP4_MOE` file. It used eight chunks at `n_ctx=1024`, where the sparse-attention mask is inactive.

- v2.0.0 + `#35176` (PR `#14`, `q8_0` KV): `0.002872 +/- 0.000112`, median `0.000671`, `Same top p: 97.896 +/- 0.224%`.
- MegaChonk (`q8_0` KV, identical in full-pin and partial-pin `24/28`): `0.002763 +/- 0.000109`, median `0.000619`, `Same top p: 98.043 +/- 0.217%`.

### Notes for other 12 GB owners

On this card, `CHONK_TURBO=1` slowed steady decode at `-c 131072` on v2.0.0 + `#35176`. Rates fell from 41.29 to 34.82 tok/s at `-ub 2048` and from 36.59 to 30.69 tok/s at `-ub 4096`.

The 1.80 GiB MTP draft with `--spec-rs-seq-max 31` left 403-832 expert slots. Decode reached 23.8-33.8 tok/s with MTP and 42.3-51.6 without it. Both MTP runs lost their connections before finishing. With `--spec-type ngram-mod` alone and 889 slots, repeated warm code reached 55.34 tok/s and diverse text reached 35.55 tok/s.

With `--mmproj-on-demand` (PR #13), the GPU encoded a 512x512 PNG in 1.56 s warm and 3.78 s cold. VRAM peaked at 8,421 MiB, up from 8,245 MiB after loading and 8,165 MiB idle.

On MegaChonk with #35356, `--moe-cache-fit` reserved the full 3,219 MiB projector size and left 171 slots. Commit `18bb55f` removed that reservation and restored 1,101 slots. In chonk.cpp v2.0.1, direct `llama-server` runs with `-fit` and `--mmproj-on-demand` reserve space for projector compute buffers only.

## Published comparisons

### What Strata measured

On an RTX 5090, Strata Ultra reported 10,116.3 prompt tok/s at PP32K. Separate chonk.cpp runs measured 3,852.05 in v2.0, 12,809.03 in v2.1 and 14,212.48 with opt-in v2.3-rc1 kernels. The hosts, prompts and model packs differed, so these rates cannot establish a relative speedup.

| Engine | Workload | RTX 5090 | RTX 4090 | RTX 3090 |
| - | - | - | - | - |
| chonk.cpp v2.0 | Cold | 218.5 | 112.9 | 102.6 |
| chonk.cpp v2.0 | Diverse 4K | 501.3 | 184.4 | 172.6 |
| chonk.cpp v2.0 | Code Edit 1 | 380.7 | 142.2 | 127.7 |
| chonk.cpp v2.0 | Code Edit 2 | 734.7 | 249.8 | 239.2 |
| chonk.cpp v2.0 | Warm | 623.4 | 236.9 | 216.7 |
| chonk.cpp v2.0 | Concurrent C32 (aggregate) | 733.5 | 443.8 | 431.8 |
| chonk.cpp v2.0 | PP32K | 3,852 | 2,565 | 2,081 |
| chonk.cpp v2.1 | PP32K | 12,809 | n/a | 3,912 |
| chonk.cpp v2.3-rc1 (opt-in) | PP32K | 14,212 | n/a | 4,332 |
| Strata | Ultra DMTP-5 | 326.5 | 139.5 | 119.7 |
| Strata | Compact DMTP-5 | 367.8 | 210.3 | 146.6 |
| Strata | Controller limit (requests) | 1 | 1 | 1 |
| Strata | Ultra PP32K | 10,116 | 7,350 | 3,178 |

Rates in tok/s. PP32K counts prompt tokens. C32 counts total output across 32 requests. Our public `Q8_0-MXFP4` GGUF on `2f2ac13` matched the greedy control on 512/512 tokens for Code Edit 2 on each card. [Strata 0.2.36](https://github.com/Niko1221/Strata/releases/tag/v0.2.36) used a writing prompt, 128K context and Ultra or Compact `.strata` packs.

We didn't measure Strata batch throughput. The limit applies to the NemoChonk controller. Strata sets `PARALLEL_MAX = 1` in `nemochonk_family.py:89` in [0.2.36](https://github.com/Niko1221/Strata/blob/v0.2.36/terminal/strata_control/nemochonk_family.py#L89) and [0.2.36.1](https://github.com/Niko1221/Strata/blob/v0.2.36.1/terminal/strata_control/nemochonk_family.py#L89). Strata also ships GGUF code. Both engines publish their code under MIT. Upstream llama.cpp also supports expert caching and parallel serving.

Strata Compact measured 0.0669 mean KL against BF16 in [0.2.35](https://github.com/Niko1221/Strata/releases/tag/v0.2.35) and 0.0418 against the original model in the [pack card](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata). Our H128-IQ3_S reference was Q6_K-MXFP4. The references and samples differ, so the KL scores cannot rank the files.

### Windows checks and credits

On a Windows RTX 3090 at `2f2ac13`, `/tokenize` returned HTTP 200 for three 100,000-character inputs and one 98,000-character input. `nemo_vision` and `qwen_vision` also returned HTTP 200. We checked response status only.

chonk.cpp builds on [llama.cpp](https://github.com/ggml-org/llama.cpp) by the ggml authors (MIT). Thanks to [lesterppo for the CPU portability warning in #11](https://github.com/V3sr/chonk.cpp/pull/11) and SampleGHUsername for [#8](https://github.com/V3sr/chonk.cpp/issues/8).

Mistral and NVIDIA pretrained NemoChonk through the Nemotron Coalition. The [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) covers its weights. (c) 2026 Mistral. [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) uses Apache-2.0. We used [Unsloth's UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and the [ggml-org projector](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF).

### Experimental Flags

We left `--ludicrous` off. It prunes cold experts and can change the output.
