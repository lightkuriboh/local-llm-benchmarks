# RTX 3090 Single-GPU Full Benchmark Report (`rtx3090-20261215`)

> **Privacy Notice**: All local filesystem paths, usernames, hostnames, and GPU UUIDs have been stripped. Hardware model names (`NVIDIA GeForce RTX 3090`, `NVIDIA GeForce RTX 3080 Ti Laptop GPU`), engine versions, and model filenames/tags are preserved for reproducibility.

## 1. Executive Summary

This report documents the completed **31-model-configuration / 285-job** offline benchmark run executed strictly on a single **NVIDIA GeForce RTX 3090 (24 GiB VRAM, eGPU over Thunderbolt 3, 250 W power cap)** across both **llama.cpp (`llama-server`)** and **Ollama**, comparing five workloads: long-form text generation (`text`), verifiable bilingual instruction following (`if_eval`: 20 English + 10 Vietnamese prompts), multimodal vision (`vision`), and two multi-step agentic coding projects (`solar3d` and `circuit`) executed under both **OpenCode** and **Zed ACP**.

| Headline Metric | Value |
| :--- | :--- |
| **Run ID** | `rtx3090-20261215` (final status: `completed`, exit `0`) |
| **Catalog** | **31** runnable model configurations (**5** excluded/incompatible; see §9) |
| **Jobs Completed** | **285 / 285** (`224` succeeded · `13` partial · `41` failed · `7` skipped) |
| **Trials & Telemetry** | **2,287** trials · **380,715** NVML/host telemetry samples in SQLite WAL |
| **Cumulative Job Wall Time** | **26.79 hours** (96,457.0 s across all suites; resumable offline orchestrator) |
| **Strict GPU Isolation** | **274/278** measured jobs had exact `0.0 MiB` non-selected GPU ΔVRAM (3 jobs `0.75–1.25 MiB`; 1 job `168.25 MiB` transient) |
| **PCIe / eGPU Stability** | **`0` `BadDLLP`, `0` `BadTLP`, `0` `RxErr`, `0` non-fatal/Xid errors** across the entire ~23h20m final unattended run |
| **Top Instruction Following** | **`30/30`** (`EN 20/20`, `VI 10/10`) — `hauhaucs-qwen3.8-27b-q5kp-default` (`llamacpp`, `31.2 tok/s`) |
| **Fastest Decode (`if_eval`)** | **`351.1 tok/s`** — `lfm2.5-8b-a1b-q4` (`llamacpp`, `26/30` IF) |
| **Fastest Decode (`text`)** | **`343.6 tok/s`** — `lfm2.5-8b-a1b-q4` (`llamacpp`) |
| **Agentic Coding Builds** | **232** runs (`113` emitted files · **`23`** `solar3d` `HTML_OK + JS_OK` · **`26`** `circuit` `HTML_OK + JS_OK` · **`3`** `circuit` `VERIFY_PASS`) |

### Key Takeaways

1. **Thunderbolt 3 eGPU stability solved permanently**: Prior to booting with `pcie_aspm=off pcie_port_pm=off`, the RTX 3090 eGPU accumulated ~160 `BadDLLP`/s and suffered a fatal `Xid 79` link drop under load. Adding both kernel parameters plus a `250 W` power limit eliminated **100%** of AER errors (`TOTAL_ERR_COR = 0`, `TOTAL_ERR_NONFATAL = 0`) through ~23h20m of continuous unattended inference.
2. **Author README custom recipes + speculative decoding deliver up to +126% decode speedups on `llama.cpp`**: Pairing default vs. custom configs on identical weights shows `+126.2%` on `gemma4-31b-qat` (`30.1 → 68.1 tok/s`, IF also rising `22 → 25/30`), `+120.1%` on `hauhaucs-qwen3.8-27b-q5kp` (`31.2 → 68.7 tok/s`), `+87.7%` on `gemma4-12b-qat`, `+87.4%` on `hauhaucs-qwen3.8-27b-iq2m`, and `+27.7%` on `qwen4-35b-a3b` (`106.0 → 135.4 tok/s`, `29/30` IF).
3. **Best overall quality/speed Pareto frontier**:
   - **Best overall accuracy**: `hauhaucs-qwen3.8-27b-q5kp-default` (`llamacpp`, **`30/30`** IF, `31.2 tok/s`).
   - **Best fast high-accuracy model**: `qwen4-35b-a3b-custom` (`llamacpp`, **`29/30`** IF, **`135.4 tok/s`** — 4.3× faster than dense 27B at 1 point lower IF).
   - **Best ultra-fast compact model**: `lfm2.5-8b-a1b-q4` (`llamacpp`, **`351.1 tok/s`**, `26/30` IF).
   - **Best verified agentic coder (within 540 s budget)**: `qwen3.8-uncensored-27b-q2-mm-mtp` (`llamacpp` — passed `verify.js` on **both** OpenCode and Zed ACP) and `qwen3.5-mythos-distilled-9b-q8` (`llamacpp/zed-acp` — `VERIFY_PASS`).
4. **Separating raw accuracy from thinking-budget truncation matters**: Several reasoning-heavy models (notably `gemma4-uncensored-26b-a4b-q4-mm`) exhausted the `2048`-token `if_eval` budget inside `<think>` before writing a final answer. On `llamacpp`, `gemma4-uncensored-26b-a4b-q4-mm` scored `12/30` raw, **yet `12/12` (100%) on the 12 prompts where it emitted a final answer** (`18` thinking-capped). Similarly, `muse-glimmer-uncensored-30b-q4-mm [ollama]` and `hauhaucs-qwen3.8-27b-q5kp-default [ollama]` both scored **`29/29` (100%)** finished-only (`1` thinking-capped each).
5. **Ollama v0.40.14 compatibility gaps vs. `llama.cpp`**: Stock `llama-server` ran **all 31** catalog models (including `lfm2`, `lfm2moe`, `qwen4-35b-a3b`, and `inkling-2-mini`). Ollama v0.40.14 crashed on `lfm2`/`lfm2moe` GPU inference and failed on `inkling-2-mini-default` and `qwen4-35b-a3b-default` (where fail-fast logic skipped downstream suites and immediately deleted ephemeral disk stores).
6. **External HDD tier is viable with spin-up warmup**: All 6 cold external-HDD model accesses completed cleanly on attempt 1 after `35.5–35.6 s` of platter spin-up via the orchestrator's `wake_external_hdd_file()` helper.

## 2. Test Environment & Methodology

| Component | Specification |
| :--- | :--- |
| **OS / Kernel** | Linux `7.0.0-44-generic` (`x86_64`) |
| **Kernel PCIe Flags** | `pcie_aspm=off pcie_port_pm=off` |
| **Target GPU (Isolated)** | `NVIDIA GeForce RTX 3090` (24,576 MiB VRAM, Thunderbolt 3 eGPU, `250.00 W` power limit) |
| **Non-Selected GPU (Idle)** | `NVIDIA GeForce RTX 3080 Ti Laptop GPU` (16,384 MiB VRAM; hidden from inference processes) |
| **llama.cpp** | `version: 1.1.1-dev (build 13026, commit 4f96610ea)` |
| **Ollama** | `ollama version is 0.40.14` (`OLLAMA_NO_CLOUD=1`, ephemeral `OLLAMA_MODELS` per imported GGUF) |
| **Node.js (Coding Verifier)** | `v24.21.0` |
| **Agent Harnesses** | `direct` (API), `opencode` (CLI), `zed-acp` (Zed external ACP agent) |
| **Cooldown / Agent Timeout** | `5000 ms` between trials · `540 s` per coding harness |
| **Execution Mode** | Detached `systemd --user` service, `Linger=yes`, 100% offline, crash-safe `master_progress.json` + SQLite WAL |

### Storage & Execution Tiers

Models were executed from well-known compatible small-to-large first, testing **engine defaults before custom README recipes** (and testing **external-HDD Tier 3** last with automatic spin-up warmup). Local GGUF models imported temporarily into Ollama used an isolated ephemeral `OLLAMA_MODELS` directory that was deleted immediately after each model finished.

| Tier | Description | Configs | Jobs Recorded | Succeeded | Partial | Failed | Skipped |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tier1_standard` | Standard (NVMe / Ollama Existing) | 13 | 118 | 83 | 10 | 25 | 0 |
| `tier2_default` | Local GGUF (Engine Defaults) | 6 | 58 | 45 | 1 | 5 | 7 |
| `tier2_custom` | Local GGUF (Author README Custom) | 6 | 49 | 45 | 1 | 3 | 0 |
| `tier3_ext_default` | External HDD GGUF (Engine Defaults) | 3 | 30 | 26 | 0 | 4 | 0 |
| `tier3_ext_custom` | External HDD GGUF (Author README Custom) | 3 | 30 | 25 | 1 | 4 | 0 |

## 3. Benchmark Suites & Reproducibility

All prompt definitions are committed verbatim in `suites/` (the vision suite uses a `.template` file whose image paths are substituted at runtime from a gitignored `.local-bench-env` file):

| Suite | File | Harnesses | Prompts | Max Tokens | Verification |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `text` | `suites/rtx3090_text_long.toml` | `direct` | 3 | Long-form (1,536+) | Throughput, TTFT, cold load, VRAM, `tok/J` |
| `if_eval` | `suites/rtx3090_instruction_following.toml` | `direct` | 30 (20 EN + 10 VI) | 2,048 | Deterministic rule verifier (`scripts/verify_if_eval.py`) |
| `vision` | `suites/rtx3090_vision.toml.template` | `direct` | 3 (vision models only) | 512–1,024 | Multimodal base64 image understanding + telemetry |
| `solar3d` | `suites/rtx3090_agent_solar_3d.toml` | `opencode`, `zed-acp` | 1 (3D Solar System) | Multi-step (540 s) | `index.html` present (`HTML_OK`) + `node --check` (`JS_OK`) |
| `circuit` | `suites/rtx3090_agent_circuit_lab.toml` | `opencode`, `zed-acp` | 1 (4-bit ALU Lab) | Multi-step (540 s) | `HTML_OK` + `JS_OK` + automated `verify.js` (`VERIFY_PASS`) |

### Exact Prompt Titles Included

- **`text`** (3 prompts): `rust_ring_buffer` (Rust Generic RingBuffer + Tests), `gpu_kv_cache_essay` (Roofline & KV Cache Quantization Deep Dive), `rate_limiter_design` (Sliding-Window Token Bucket in Python + JSON Schema)
- **`if_eval`** (30 prompts): `if_en_01` (EN-01: Raw JSON Coffee Shop Schema), `if_en_02` (EN-02: Exact 5 Bold-Titled Bullet Tips), `if_en_03` (EN-03: Lipogram Without Letter E), `if_en_04` (EN-04: Exact 35-Word CPU Cache Paragraph), `if_en_05` (EN-05: Exact Start/End Phrases & 3 Sentences), `if_en_06` (EN-06: Strict 4x4 Markdown Table), `if_en_07` (EN-07: 5-Line Acrostic Poem (SPARK)), `if_en_08` (EN-08: Raw CSV With Exact Arithmetic), `if_en_09` (EN-09: ALL CAPS & Forbidden Words), `if_en_10` (EN-10: Two-Section Pros/Cons With === Divider), `if_en_11` (EN-11: Exact Keyword Frequencies (clock x3, time x2)), `if_en_12` (EN-12: Sorted Raw JSON Array of 5 Countries), `if_en_13` (EN-13: Two Paragraphs With Zero Commas or Exclamation Marks), `if_en_14` (EN-14: Strict 3-Tag XML Support Classification), `if_en_15` (EN-15: All-Lowercase Reverse Countdown (5. to 1.)), `if_en_16` (EN-16: Strict 4-Line Quoted Dialogue), `if_en_17` (EN-17: Pure Raw Python Bracket Matcher (No Fences/Comments/Imports)), `if_en_18` (EN-18: Strict 5-Line KEY=VALUE Mars Summary), `if_en_19` (EN-19: Maximum 6-Letter Words Only), `if_en_20` (EN-20: Exact 5-Line Integer Math Trace), `if_vi_01` (VI-01: JSON Thuần Mô Tả Phở Bò Hà Nội), `if_vi_02` (VI-02: Đúng 5 Dòng Đánh Số Lợi Ích Đọc Sách), `if_vi_03` (VI-03: Bảng Markdown So Sánh 3 Thành Phố Việt Nam), `if_vi_04` (VI-04: Từ Cấm Tiếng Việt & Đúng 3 Câu), `if_vi_05` (VI-05: Mở Đầu & Kết Thúc Chính Xác + 2 Đoạn Văn), `if_vi_06` (VI-06: Hai Phần Ưu/Nhược Điểm Ngăn Cách Bởi ---), `if_vi_07` (VI-07: Đúng Tần Suất Từ Khóa (biển x3, gió x2)), `if_vi_08` (VI-08: Phân Loại Đánh Giá Khách Hàng Bằng XML Tiếng Việt), `if_vi_09` (VI-09: CSV Hóa Đơn Đi Chợ Tiếng Việt + Đúng Phép Nhân), `if_vi_10` (VI-10: Chuỗi Tính Toán 4 Bước Tiếng Việt)
- **`vision`** (3 prompts): `vision_tea_room` (Indoor Tea Room Portrait Analysis), `vision_canal_parasol` (Water Town Canal & Parasol Scene), `vision_fan_portrait_json` (Structured Visual Extraction (Silk Fan Portrait))
- **`solar3d`** (1 prompts): `solar_system_3d` (3D Interactive Solar System Observatory)
- **`circuit`** (1 prompts): `circuit_logic_lab` (Interactive Digital Logic Circuit & 4-Bit ALU Studio)

### Model Catalog & Run Configurations

Each entry below lists its architecture, quantization, approximate size, vision flag, engines tested, sampling/context config, and extra `llama-server` flags (where applicable; local GGUF paths omitted).

| # | Slug | Tier | Arch | Quant | ~GiB | Vision | Engines | Ctx / KV | Mode / Sampling & Extra Flags |
| ---: | :--- | :--- | :--- | :--- | ---: | :---: | :--- | :--- | :--- |
| 1 | `phi4-mini-q4` | T1 | phi3 | Q4_K_M | 2.5 | No | llamacpp, ollama | 32768/f16 | custom (T=0.2, p=0.95) |
| 2 | `lfm2.5-2.6b-q8` | T1 | lfm2 | Q8_0 | 2.9 | No | llamacpp, ollama | 32768/f16 | custom (T=0.3, p=0.95, k=50) |
| 3 | `lfm2.5-8b-a1b-q4` | T1 | lfm2moe | Q4_K_M | 5.0 | No | llamacpp, ollama | 32768/f16 | custom (T=0.3, p=0.95, k=50) |
| 4 | `gemma4-uncensored-e2b-q8-mm` | T1 | gemma4 | Q8_0 | 6.0 | Yes | llamacpp, ollama | 32768/f16 | custom (T=1.0, p=0.95, k=64) |
| 5 | `lfm2-12b-a1b-q4` | T1 | lfm2moe | i1-Q4_K_M | 6.6 | No | llamacpp, ollama | 32768/f16 | custom (T=0.3, p=0.95, k=50) |
| 6 | `gemma4-uncensored-e4b-q8-mm` | T1 | gemma4 | Q8_0 | 9.1 | Yes | llamacpp, ollama | 32768/f16 | custom (T=1.0, p=0.95, k=64) |
| 7 | `qwen3.5-mythos-distilled-9b-q8` | T1 | qwen35 | Q8_0 | 9.5 | No | llamacpp, ollama | 32768/f16 | custom (T=0.6, p=0.95, k=20) |
| 8 | `qwen3-coder-30b-a3b-q2` | T1 | qwen3moe | IQ2_M | 10.5 | No | llamacpp, ollama | 32768/f16 | custom (T=0.7, p=0.8, k=20) |
| 9 | `qwen3.8-uncensored-27b-q2-mm-mtp` | T1 | qwen35 | IQ2_M | 12.0 | Yes | llamacpp, ollama | 32768/f16 | custom (T=0.6, p=0.95, k=20) |
| 10 | `gemma4-uncensored-26b-a4b-q4-mm` | T1 | gemma4 | Q4_K_M | 17.0 | Yes | llamacpp, ollama | 24576/f16 | custom (T=1.0, p=0.95, k=64, `--no-mmproj-offload`) |
| 11 | `qwen3.6-35b-a3b-iq4xs` | T1 | qwen35moe | IQ4_XS | 18.5 | Yes | llamacpp, ollama | 24576/q8_0 | custom (T=1.0, p=0.95, k=20, `--no-mmproj-offload -np 1`) |
| 12 | `muse-glimmer-uncensored-30b-q4-mm` | T1 | muse-glimmer | Q4_K_M | 19.8 | Yes | ollama, llamacpp | 16384/q8_0 | custom (T=0.7, p=0.95) |
| 13 | `qwen3.8-uncensored-27b-q4-mm-mtp` | T1 | qwen35 | Q4_K_M | 20.3 | Yes | llamacpp, ollama | 16384/q8_0 | custom (T=0.6, p=0.95, k=20, `--no-mmproj-offload`) |
| 14 | `gemma4-12b-qat-default` | T2a (def) | gemma4 | Q4_K_M | 8.0 | Yes | llamacpp, ollama | 32768/f16 | defaults |
| 15 | `bonsai-2.5-27b-default` | T2a (def) | qwen35 (ternary Hadamard) | Q2_0 | 8.8 | Yes | llamacpp, ollama | 32768/f16 | defaults |
| 16 | `qwythos-9b-v2-default` | T2a (def) | qwen35 | MTP-Q8_0 | 10.5 | Yes | llamacpp, ollama | 32768/f16 | defaults |
| 17 | `inkling-2-mini-default` | T2a (def) | inkling2_loop | AD-Q4_K | 17.5 | Yes | llamacpp, ollama | 24576/f16 | defaults |
| 18 | `gemma4-31b-qat-default` | T2a (def) | gemma4 | Q4_K_M | 19.2 | Yes | llamacpp, ollama | 16384/f16 | defaults |
| 19 | `qwen4-35b-a3b-default` | T2a (def) | qwen4exp | Mix-33G | 22.5 | No | llamacpp, ollama | 16384/f16 | defaults |
| 20 | `gemma4-12b-qat-custom` | T2b (cust) | gemma4 | Q4_K_M | 8.0 | Yes | llamacpp, ollama | 32768/f16 | custom (T=0.6, p=0.9, k=64, min_p=0.05, draft=`mtp-gemma-4-12B-it.gguf`, `--spec-type draft-mtp`) |
| 21 | `bonsai-2.5-27b-custom` | T2b (cust) | qwen35 (ternary Hadamard) | Q2_0 | 8.8 | Yes | llamacpp, ollama | 32768/f16 | custom (T=1.0, p=0.95, k=20, min_p=0.0, pp=0.0, `-np 1 --min-p 0 --temp 1.0 --top-p 0.95 --top-k 20`) |
| 22 | `qwythos-9b-v2-custom` | T2b (cust) | qwen35 | MTP-Q8_0 | 10.5 | Yes | llamacpp, ollama | 32768/f16 | custom (T=0.6, p=0.95, k=20, `--spec-type draft-mtp --spec-draft-n-max 6`) |
| 23 | `inkling-2-mini-custom` | T2b (cust) | inkling2_loop | AD-Q4_K | 17.5 | Yes | llamacpp | 24576/q8_0 | custom (T=1.0, p=0.95, draft=`dspark-Inkling-2-Mini-Q8_0.gguf`, `--no-mmproj-offload --no-op-offload --fit off --cache-ram 0 -np 1 --spec-type draft-dspark --spec-draft-n-max 3 -ngld 99`) |
| 24 | `gemma4-31b-qat-custom` | T2b (cust) | gemma4 | Q4_K_M | 19.2 | Yes | llamacpp, ollama | 16384/q8_0 | custom (T=0.6, p=0.9, k=64, min_p=0.05, draft=`mtp-gemma-4-31B-it.gguf`, `--no-mmproj-offload --spec-type draft-mtp -np 1`) |
| 25 | `qwen4-35b-a3b-custom` | T2b (cust) | qwen4exp | Mix-33G | 22.5 | No | llamacpp | 24576/q8_0 | custom (T=1.0, p=0.95, k=20, min_p=0.0, `--lazy-mode on -ot per_layer_token_embd=CPU --spec-type draft-mtp --spec-draft-n-max 2 -np 1 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0`) |
| 26 | `hauhaucs-qwen3.8-27b-iq2m-default` | T3a (def) | qwen35 | IQ2_M | 10.3 | Yes | llamacpp, ollama | 32768/f16 | defaults |
| 27 | `qwen3.6-27b-fable-fusion-default` | T3a (def) | qwen35 | NEO-MTP-Q4_K_M | 18.5 | Yes | llamacpp, ollama | 20480/q8_0 | defaults |
| 28 | `hauhaucs-qwen3.8-27b-q5kp-default` | T3a (def) | qwen35 | Q5_K_P | 20.2 | Yes | llamacpp, ollama | 16384/q8_0 | defaults |
| 29 | `hauhaucs-qwen3.8-27b-iq2m-custom` | T3b (cust) | qwen35 | IQ2_M | 10.3 | Yes | llamacpp, ollama | 32768/f16 | custom (T=1.0, p=0.95, k=20, min_p=0.0, pp=0.0, `--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0`) |
| 30 | `qwen3.6-27b-fable-fusion-custom` | T3b (cust) | qwen35 | NEO-MTP-Q4_K_M | 18.5 | Yes | llamacpp, ollama | 20480/q8_0 | custom (T=0.8, p=0.95, k=20, `--no-mmproj-offload --spec-type draft-mtp --spec-draft-n-max 2 -np 1`) |
| 31 | `hauhaucs-qwen3.8-27b-q5kp-custom` | T3b (cust) | qwen35 | Q5_K_P | 20.2 | Yes | llamacpp, ollama | 16384/q8_0 | custom (T=1.0, p=0.95, k=20, min_p=0.0, pp=0.0, `--no-mmproj-offload --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0 -np 1`) |

## 4. Instruction-Following Leaderboard (20 EN + 10 VI)

Every model/engine that completed `if_eval` (58 entries, 1,740 prompt evaluations) was graded deterministically by `scripts/verify_if_eval.py`. **Think-Cap** counts prompts where the model hit the `2,048`-token cap inside `<think>` with 0 final response characters (`stop_reason=length`). **Finished-Only** computes accuracy across the remaining prompts where a final answer was emitted.

| Rank | Model | Engine | Tier | Total | EN | VI | Pass % | Think-Cap | Finished-Only | Decode (t/s) |
| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `hauhaucs-qwen3.8-27b-q5kp-default` | `llamacpp` | T3a (def) | **30/30** | 20/20 | 10/10 | 100.0% | 0 | 30/30 (100%) | 31.2 |
| 2 | `qwen4-35b-a3b-custom` | `llamacpp` | T2b (cust) | **29/30** | 19/20 | 10/10 | 96.7% | 0 | 29/30 (97%) | 135.4 |
| 3 | `muse-glimmer-uncensored-30b-q4-mm` | `ollama` | T1 | **29/30** | 19/20 | 10/10 | 96.7% | 1 | 29/29 (100%) | 36.2 |
| 4 | `muse-glimmer-uncensored-30b-q4-mm` | `llamacpp` | T1 | **29/30** | 19/20 | 10/10 | 96.7% | 0 | 29/30 (97%) | 36.0 |
| 5 | `hauhaucs-qwen3.8-27b-q5kp-default` | `ollama` | T3a (def) | **29/30** | 19/20 | 10/10 | 96.7% | 1 | 29/29 (100%) | 30.7 |
| 6 | `qwen4-35b-a3b-default` | `llamacpp` | T2a (def) | **28/30** | 18/20 | 10/10 | 93.3% | 1 | 28/29 (97%) | 106.0 |
| 7 | `hauhaucs-qwen3.8-27b-q5kp-custom` | `llamacpp` | T3b (cust) | **28/30** | 18/20 | 10/10 | 93.3% | 2 | 28/28 (100%) | 68.7 |
| 8 | `hauhaucs-qwen3.8-27b-iq2m-default` | `llamacpp` | T3a (def) | **28/30** | 18/20 | 10/10 | 93.3% | 2 | 28/28 (100%) | 39.8 |
| 9 | `qwen3.8-uncensored-27b-q2-mm-mtp` | `llamacpp` | T1 | **28/30** | 19/20 | 9/10 | 93.3% | 1 | 28/29 (97%) | 38.5 |
| 10 | `inkling-2-mini-default` | `llamacpp` | T2a (def) | **27/30** | 18/20 | 9/10 | 90.0% | 3 | 27/27 (100%) | 73.3 |
| 11 | `bonsai-2.5-27b-default` | `llamacpp` | T2a (def) | **27/30** | 18/20 | 9/10 | 90.0% | 2 | 27/28 (96%) | 62.0 |
| 12 | `bonsai-2.5-27b-custom` | `ollama` | T2b (cust) | **27/30** | 19/20 | 8/10 | 90.0% | 3 | 27/27 (100%) | 60.3 |
| 13 | `bonsai-2.5-27b-default` | `ollama` | T2a (def) | **27/30** | 18/20 | 9/10 | 90.0% | 3 | 27/27 (100%) | 60.2 |
| 14 | `qwen3.8-uncensored-27b-q2-mm-mtp` | `ollama` | T1 | **27/30** | 17/20 | 10/10 | 90.0% | 2 | 27/28 (96%) | 37.7 |
| 15 | `qwen3.8-uncensored-27b-q4-mm-mtp` | `llamacpp` | T1 | **27/30** | 18/20 | 9/10 | 90.0% | 3 | 27/27 (100%) | 34.5 |
| 16 | `qwen3.8-uncensored-27b-q4-mm-mtp` | `ollama` | T1 | **27/30** | 18/20 | 9/10 | 90.0% | 2 | 27/28 (96%) | 34.2 |
| 17 | `hauhaucs-qwen3.8-27b-q5kp-custom` | `ollama` | T3b (cust) | **27/30** | 18/20 | 9/10 | 90.0% | 3 | 27/27 (100%) | 31.0 |
| 18 | `lfm2.5-8b-a1b-q4` | `llamacpp` | T1 | **26/30** | 19/20 | 7/10 | 86.7% | 2 | 26/28 (93%) | 351.1 |
| 19 | `qwythos-9b-v2-custom` | `llamacpp` | T2b (cust) | **26/30** | 18/20 | 8/10 | 86.7% | 3 | 26/27 (96%) | 113.6 |
| 20 | `gemma4-uncensored-e4b-q8-mm` | `ollama` | T1 | **26/30** | 19/20 | 7/10 | 86.7% | 0 | 26/30 (87%) | 101.0 |
| 21 | `inkling-2-mini-custom` | `llamacpp` | T2b (cust) | **26/30** | 17/20 | 9/10 | 86.7% | 4 | 26/26 (100%) | 81.0 |
| 22 | `hauhaucs-qwen3.8-27b-iq2m-custom` | `llamacpp` | T3b (cust) | **26/30** | 17/20 | 9/10 | 86.7% | 1 | 26/29 (90%) | 74.6 |
| 23 | `qwythos-9b-v2-custom` | `ollama` | T2b (cust) | **26/30** | 18/20 | 8/10 | 86.7% | 3 | 26/27 (96%) | 73.3 |
| 24 | `bonsai-2.5-27b-custom` | `llamacpp` | T2b (cust) | **26/30** | 18/20 | 8/10 | 86.7% | 4 | 26/26 (100%) | 61.9 |
| 25 | `hauhaucs-qwen3.8-27b-iq2m-default` | `ollama` | T3a (def) | **26/30** | 17/20 | 9/10 | 86.7% | 4 | 26/26 (100%) | 38.6 |
| 26 | `gemma4-31b-qat-custom` | `ollama` | T2b (cust) | **26/30** | 17/20 | 9/10 | 86.7% | 3 | 26/27 (96%) | 30.1 |
| 27 | `gemma4-uncensored-e4b-q8-mm` | `llamacpp` | T1 | **25/30** | 17/20 | 8/10 | 83.3% | 0 | 25/30 (83%) | 101.8 |
| 28 | `qwythos-9b-v2-default` | `ollama` | T2a (def) | **25/30** | 16/20 | 9/10 | 83.3% | 4 | 25/26 (96%) | 77.5 |
| 29 | `gemma4-31b-qat-custom` | `llamacpp` | T2b (cust) | **25/30** | 17/20 | 8/10 | 83.3% | 5 | 25/25 (100%) | 68.1 |
| 30 | `qwen3-coder-30b-a3b-q2` | `ollama` | T1 | **24/30** | 16/20 | 8/10 | 80.0% | 0 | 24/30 (80%) | 145.8 |
| 31 | `hauhaucs-qwen3.8-27b-iq2m-custom` | `ollama` | T3b (cust) | **24/30** | 16/20 | 8/10 | 80.0% | 6 | 24/24 (100%) | 38.6 |
| 32 | `gemma4-uncensored-e2b-q8-mm` | `llamacpp` | T1 | **23/30** | 16/20 | 7/10 | 76.7% | 0 | 23/30 (77%) | 162.4 |
| 33 | `gemma4-uncensored-e2b-q8-mm` | `ollama` | T1 | **23/30** | 16/20 | 7/10 | 76.7% | 0 | 23/30 (77%) | 160.5 |
| 34 | `gemma4-31b-qat-default` | `ollama` | T2a (def) | **23/30** | 14/20 | 9/10 | 76.7% | 7 | 23/23 (100%) | 30.2 |
| 35 | `qwen3-coder-30b-a3b-q2` | `llamacpp` | T1 | **22/30** | 14/20 | 8/10 | 73.3% | 0 | 22/30 (73%) | 143.9 |
| 36 | `qwen3.5-mythos-distilled-9b-q8` | `llamacpp` | T1 | **22/30** | 15/20 | 7/10 | 73.3% | 7 | 22/23 (96%) | 79.6 |
| 37 | `qwythos-9b-v2-default` | `llamacpp` | T2a (def) | **22/30** | 15/20 | 7/10 | 73.3% | 5 | 22/25 (88%) | 79.6 |
| 38 | `qwen3.5-mythos-distilled-9b-q8` | `ollama` | T1 | **22/30** | 15/20 | 7/10 | 73.3% | 8 | 22/22 (100%) | 77.6 |
| 39 | `qwen3.6-27b-fable-fusion-default` | `llamacpp` | T3a (def) | **22/30** | 16/20 | 6/10 | 73.3% | 8 | 22/22 (100%) | 34.3 |
| 40 | `gemma4-31b-qat-default` | `llamacpp` | T2a (def) | **22/30** | 14/20 | 8/10 | 73.3% | 7 | 22/23 (96%) | 30.1 |
| 41 | `gemma4-12b-qat-custom` | `llamacpp` | T2b (cust) | **19/30** | 14/20 | 5/10 | 63.3% | 11 | 19/19 (100%) | 136.5 |
| 42 | `qwen3.6-27b-fable-fusion-default` | `ollama` | T3a (def) | **19/30** | 15/20 | 4/10 | 63.3% | 11 | 19/19 (100%) | 34.3 |
| 43 | `qwen3.6-35b-a3b-iq4xs` | `ollama` | T1 | **18/30** | 14/20 | 4/10 | 60.0% | 12 | 18/18 (100%) | 140.6 |
| 44 | `qwen3.6-27b-fable-fusion-custom` | `ollama` | T3b (cust) | **18/30** | 11/20 | 7/10 | 60.0% | 10 | 18/20 (90%) | 34.2 |
| 45 | `phi4-mini-q4` | `ollama` | T1 | **16/30** | 10/20 | 6/10 | 53.3% | 0 | 16/30 (53%) | 189.2 |
| 46 | `qwen3.6-35b-a3b-iq4xs` | `llamacpp` | T1 | **16/30** | 12/20 | 4/10 | 53.3% | 14 | 16/16 (100%) | 150.3 |
| 47 | `gemma4-12b-qat-custom` | `ollama` | T2b (cust) | **16/30** | 11/20 | 5/10 | 53.3% | 14 | 16/16 (100%) | 68.9 |
| 48 | `qwen3.6-27b-fable-fusion-custom` | `llamacpp` | T3b (cust) | **16/30** | 10/20 | 6/10 | 53.3% | 14 | 16/16 (100%) | 56.7 |
| 49 | `gemma4-12b-qat-default` | `llamacpp` | T2a (def) | **14/30** | 9/20 | 5/10 | 46.7% | 15 | 14/15 (93%) | 72.7 |
| 50 | `phi4-mini-q4` | `llamacpp` | T1 | **13/30** | 9/20 | 4/10 | 43.3% | 0 | 13/30 (43%) | 195.6 |
| 51 | `gemma4-12b-qat-default` | `ollama` | T2a (def) | **13/30** | 9/20 | 4/10 | 43.3% | 15 | 13/15 (87%) | 72.2 |
| 52 | `gemma4-uncensored-26b-a4b-q4-mm` | `llamacpp` | T1 | **12/30** | 7/20 | 5/10 | 40.0% | 18 | 12/12 (100%) | 131.3 |
| 53 | `gemma4-uncensored-26b-a4b-q4-mm` | `ollama` | T1 | **8/30** | 5/20 | 3/10 | 26.7% | 20 | 8/10 (80%) | 118.3 |
| 54 | `lfm2-12b-a1b-q4` | `llamacpp` | T1 | **0/30** | 0/20 | 0/10 | 0.0% | 0 | 0/30 (0%) | 305.8 |
| 55 | `lfm2.5-2.6b-q8` | `llamacpp` | T1 | **0/30** | 0/20 | 0/10 | 0.0% | 30 | 0/0 (0%) | 201.7 |
| 56 | `lfm2-12b-a1b-q4` | `ollama` | T1 | **0/30** | 0/20 | 0/10 | 0.0% | 0 | 0/30 (0%) | - |
| 57 | `lfm2.5-2.6b-q8` | `ollama` | T1 | **0/30** | 0/20 | 0/10 | 0.0% | 0 | 0/30 (0%) | - |
| 58 | `lfm2.5-8b-a1b-q4` | `ollama` | T1 | **0/30** | 0/20 | 0/10 | 0.0% | 0 | 0/30 (0%) | - |

### Hardest Instruction-Following Prompts (Lowest Pass Rate Across 58 Runs)

| Prompt ID | Lang | Title | Passed / 58 | Think-Capped |
| :--- | :---: | :--- | ---: | ---: |
| `if_en_03` | EN | EN-03: Lipogram Without Letter E | 4/58 (7%) | 42 |
| `if_vi_07` | VI | VI-07: Đúng Tần Suất Từ Khóa (biển x3, gió x2) | 17/58 (29%) | 28 |
| `if_en_11` | EN | EN-11: Exact Keyword Frequencies (clock x3, time x2) | 18/58 (31%) | 27 |
| `if_en_04` | EN | EN-04: Exact 35-Word CPU Cache Paragraph | 29/58 (50%) | 19 |
| `if_en_09` | EN | EN-09: ALL CAPS & Forbidden Words | 29/58 (50%) | 18 |
| `if_en_19` | EN | EN-19: Maximum 6-Letter Words Only | 30/58 (52%) | 17 |
| `if_vi_08` | VI | VI-08: Phân Loại Đánh Giá Khách Hàng Bằng XML Tiếng Việt | 31/58 (53%) | 16 |
| `if_vi_05` | VI | VI-05: Mở Đầu & Kết Thúc Chính Xác + 2 Đoạn Văn | 33/58 (57%) | 16 |
| `if_en_13` | EN | EN-13: Two Paragraphs With Zero Commas or Exclamation Marks | 34/58 (59%) | 16 |
| `if_vi_04` | VI | VI-04: Từ Cấm Tiếng Việt & Đúng 3 Câu | 38/58 (66%) | 13 |

## 5. Throughput, Latency, VRAM & Efficiency (`text` & `if_eval` & `vision`)

Sorted by catalog execution order (Tier 1 → Tier 3b). `Cold Load` reflects first-trial model/server load latency (including external HDD spin-up/read on Tier 3).

### 5.1 Long-Form Text (`text` suite — 60 jobs)

| Model | Engine | Tier | Status | Decode t/s | Prefill t/s | TTFT | Cold Load | Peak VRAM (MiB) | tok/J | Wall |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `phi4-mini-q4` | `llamacpp` | T1 | succeeded | 200.1 | 6020.9 | 111ms | 4.85s | 7759 | 0.58 | 22.9s |
| `phi4-mini-q4` | `ollama` | T1 | succeeded | 195.5 | 109.8 | 4.15s | 7.07s | 7968 | 0.42 | 31.9s |
| `lfm2.5-2.6b-q8` | `llamacpp` | T1 | succeeded | 201.1 | 6468.3 | 56ms | 4.04s | 4927 | 0.78 | 47.6s |
| `lfm2.5-2.6b-q8` | `ollama` | T1 | failed | - | - | - | - | 1255 | - | 8.1s |
| `lfm2.5-8b-a1b-q4` | `llamacpp` | T1 | succeeded | 343.6 | 3180.1 | 91ms | 7.48s | 6903 | 1.34 | 35.2s |
| `lfm2.5-8b-a1b-q4` | `ollama` | T1 | failed | - | - | - | - | 1255 | - | 8.0s |
| `gemma4-uncensored-e2b-q8-mm` | `llamacpp` | T1 | succeeded | 161.4 | 2588.7 | 116ms | 5.86s | 4981 | 0.62 | 56.0s |
| `gemma4-uncensored-e2b-q8-mm` | `ollama` | T1 | succeeded | 158.0 | 2215.4 | 1.45s | 3.94s | 5757 | 0.58 | 56.5s |
| `lfm2-12b-a1b-q4` | `llamacpp` | T1 | succeeded | 308.5 | 3865.9 | 67ms | 10.10s | 8693 | 1.23 | 21.7s |
| `lfm2-12b-a1b-q4` | `ollama` | T1 | failed | - | - | - | - | 1255 | - | 7.8s |
| `gemma4-uncensored-e4b-q8-mm` | `llamacpp` | T1 | succeeded | 101.1 | 2515.2 | 144ms | 13.13s | 8007 | 0.39 | 1m 26s |
| `gemma4-uncensored-e4b-q8-mm` | `ollama` | T1 | succeeded | 99.5 | 1923.0 | 2.01s | 5.38s | 8827 | 0.36 | 1m 19s |
| `qwen3.5-mythos-distilled-9b-q8` | `llamacpp` | T1 | succeeded | 81.7 | 1209.0 | 230ms | 23.04s | 10558 | 0.23 | 1m 53s |
| `qwen3.5-mythos-distilled-9b-q8` | `ollama` | T1 | succeeded | 79.4 | 1109.9 | 2.47s | 6.44s | 10695 | 0.22 | 1m 47s |
| `qwen3-coder-30b-a3b-q2` | `llamacpp` | T1 | succeeded | 143.6 | 2355.3 | 147ms | 17.38s | 16233 | 0.55 | 49.6s |
| `qwen3-coder-30b-a3b-q2` | `ollama` | T1 | succeeded | 144.7 | 32.6 | 8.59s | 7.57s | 16629 | 0.37 | 58.3s |
| `qwen3.8-uncensored-27b-q2-mm-mtp` | `llamacpp` | T1 | succeeded | 38.4 | 450.7 | 691ms | 17.57s | 16215 | 0.15 | 3m 45s |
| `qwen3.8-uncensored-27b-q2-mm-mtp` | `ollama` | T1 | succeeded | 37.6 | 436.5 | 3.78s | 8.86s | 16471 | 0.14 | 3m 38s |
| `gemma4-uncensored-26b-a4b-q4-mm` | `llamacpp` | T1 | succeeded | 132.1 | 1293.3 | 311ms | 26.66s | 18155 | 0.51 | 1m 29s |
| `gemma4-uncensored-26b-a4b-q4-mm` | `ollama` | T1 | succeeded | 117.5 | 1198.4 | 4.56s | 12.48s | 19715 | 0.40 | 1m 23s |
| `qwen3.6-35b-a3b-iq4xs` | `llamacpp` | T1 | succeeded | 151.9 | 874.5 | 276ms | 74.16s | 19255 | 0.58 | 2m 11s |
| `qwen3.6-35b-a3b-iq4xs` | `ollama` | T1 | succeeded | 140.5 | 769.5 | 4.73s | 13.13s | 20359 | 0.47 | 1m 16s |
| `muse-glimmer-uncensored-30b-q4-mm` | `llamacpp` | T1 | succeeded | 35.9 | 925.0 | 342ms | 13.27s | 20629 | 0.14 | 3m 45s |
| `muse-glimmer-uncensored-30b-q4-mm` | `ollama` | T1 | succeeded | 35.9 | 805.8 | 11.86s | 34.26s | 21065 | 0.13 | 4m 03s |
| `qwen3.8-uncensored-27b-q4-mm-mtp` | `llamacpp` | T1 | succeeded | 34.3 | 473.1 | 618ms | 34.53s | 18593 | 0.13 | 4m 02s |
| `qwen3.8-uncensored-27b-q4-mm-mtp` | `ollama` | T1 | succeeded | 34.0 | 450.6 | 5.14s | 13.13s | 20601 | 0.13 | 3m 49s |
| `gemma4-12b-qat-default` | `llamacpp` | T2a (def) | succeeded | 72.1 | 1120.2 | 478ms | 12.24s | 9901 | 0.28 | 2m 05s |
| `gemma4-12b-qat-default` | `ollama` | T2a (def) | succeeded | 71.6 | 1233.0 | 2.58s | 6.41s | 10973 | 0.26 | 2m 02s |
| `bonsai-2.5-27b-default` | `llamacpp` | T2a (def) | succeeded | 61.7 | 466.7 | 671ms | 9.69s | 12493 | 0.24 | 2m 21s |
| `bonsai-2.5-27b-default` | `ollama` | T2a (def) | succeeded | 60.3 | 170.6 | 3.86s | 6.62s | 12943 | 0.22 | 2m 26s |
| `qwythos-9b-v2-default` | `llamacpp` | T2a (def) | succeeded | 79.2 | 1338.2 | 239ms | 11.31s | 11851 | 0.30 | 1m 54s |
| `qwythos-9b-v2-default` | `ollama` | T2a (def) | succeeded | 77.3 | 1165.0 | 2.67s | 7.10s | 12255 | 0.28 | 1m 54s |
| `inkling-2-mini-default` | `llamacpp` | T2a (def) | succeeded | 72.6 | 925.3 | 417ms | 18.38s | 18369 | 0.28 | 2m 04s |
| `inkling-2-mini-default` | `ollama` | T2a (def) | failed | - | - | - | - | 1135 | - | 10.4s |
| `gemma4-31b-qat-default` | `llamacpp` | T2a (def) | succeeded | 30.0 | 497.2 | 1.02s | 28.07s | 22811 | 0.11 | 4m 33s |
| `gemma4-31b-qat-default` | `ollama` | T2a (def) | succeeded | 29.9 | 572.7 | 5.67s | 13.82s | 22965 | 0.11 | 4m 09s |
| `qwen4-35b-a3b-default` | `llamacpp` | T2a (def) | succeeded | 105.6 | 669.5 | 382ms | 13.54s | 21579 | 0.40 | 1m 32s |
| `qwen4-35b-a3b-default` | `ollama` | T2a (def) | failed | - | - | - | - | 1135 | - | 10.3s |
| `gemma4-12b-qat-custom` | `llamacpp` | T2b (cust) | succeeded | 115.1 | 1180.3 | 384ms | 9.70s | 10251 | 0.44 | 1m 20s |
| `gemma4-12b-qat-custom` | `ollama` | T2b (cust) | succeeded | 68.4 | 1326.6 | 2.58s | 6.43s | 10973 | 0.25 | 2m 04s |
| `bonsai-2.5-27b-custom` | `llamacpp` | T2b (cust) | succeeded | 61.7 | 475.0 | 664ms | 9.70s | 12493 | 0.24 | 2m 21s |
| `bonsai-2.5-27b-custom` | `ollama` | T2b (cust) | succeeded | 60.1 | 464.8 | 2.97s | 6.60s | 12943 | 0.22 | 2m 24s |
| `qwythos-9b-v2-custom` | `llamacpp` | T2b (cust) | succeeded | 85.6 | 1021.5 | 301ms | 11.31s | 12441 | 0.33 | 1m 47s |
| `qwythos-9b-v2-custom` | `ollama` | T2b (cust) | succeeded | 73.4 | 1202.0 | 2.67s | 7.11s | 12255 | 0.27 | 1m 59s |
| `inkling-2-mini-custom` | `llamacpp` | T2b (cust) | succeeded | 83.5 | 831.0 | 323ms | 18.58s | 18873 | 0.32 | 1m 56s |
| `gemma4-31b-qat-custom` | `llamacpp` | T2b (cust) | succeeded | 59.0 | 580.1 | 682ms | 27.46s | 21097 | 0.23 | 2m 27s |
| `gemma4-31b-qat-custom` | `ollama` | T2b (cust) | succeeded | 29.9 | 619.1 | 5.37s | 13.82s | 21881 | 0.11 | 4m 01s |
| `qwen4-35b-a3b-custom` | `llamacpp` | T2b (cust) | succeeded | 120.4 | 610.0 | 404ms | 14.13s | 22363 | 0.46 | 1m 24s |
| `hauhaucs-qwen3.8-27b-iq2m-default` | `llamacpp` | T3a (def) | succeeded | 39.9 | 437.2 | 713ms | 62.68s | 14739 | 0.15 | 4m 22s |
| `hauhaucs-qwen3.8-27b-iq2m-default` | `ollama` | T3a (def) | succeeded | 38.6 | 423.0 | 3.53s | 8.11s | 14995 | 0.14 | 3m 36s |
| `qwen3.6-27b-fable-fusion-default` | `llamacpp` | T3a (def) | succeeded | 34.6 | 397.0 | 624ms | 106.72s | 19637 | 0.13 | 5m 35s |
| `qwen3.6-27b-fable-fusion-default` | `ollama` | T3a (def) | succeeded | 34.3 | 389.7 | 5.52s | 14.38s | 19887 | 0.13 | 4m 07s |
| `hauhaucs-qwen3.8-27b-q5kp-default` | `llamacpp` | T3a (def) | succeeded | 31.3 | 452.0 | 647ms | 111.75s | 21079 | 0.12 | 6m 04s |
| `hauhaucs-qwen3.8-27b-q5kp-default` | `ollama` | T3a (def) | succeeded | 30.7 | 438.6 | 7.48s | 20.15s | 21329 | 0.11 | 4m 39s |
| `hauhaucs-qwen3.8-27b-iq2m-custom` | `llamacpp` | T3b (cust) | succeeded | 53.4 | 395.5 | 776ms | 63.07s | 15363 | 0.20 | 3m 34s |
| `hauhaucs-qwen3.8-27b-iq2m-custom` | `ollama` | T3b (cust) | succeeded | 38.5 | 430.6 | 3.46s | 7.97s | 14995 | 0.14 | 3m 37s |
| `qwen3.6-27b-fable-fusion-custom` | `llamacpp` | T3b (cust) | succeeded | 53.0 | 354.5 | 697ms | 71.76s | 19491 | 0.20 | 3m 44s |
| `qwen3.6-27b-fable-fusion-custom` | `ollama` | T3b (cust) | succeeded | 34.1 | 394.6 | 7.70s | 20.95s | 19887 | 0.12 | 4m 15s |
| `hauhaucs-qwen3.8-27b-q5kp-custom` | `llamacpp` | T3b (cust) | succeeded | 55.1 | 413.6 | 709ms | 61.44s | 20807 | 0.21 | 3m 28s |
| `hauhaucs-qwen3.8-27b-q5kp-custom` | `ollama` | T3b (cust) | succeeded | 30.8 | 445.5 | 5.30s | 13.65s | 21329 | 0.11 | 4m 32s |

### 5.2 Multimodal Vision (`vision` suite — 45 jobs)

| Model | Engine | Tier | Status | Decode t/s | Prefill t/s | TTFT | Peak VRAM (MiB) | tok/J | Wall |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemma4-uncensored-e2b-q8-mm` | `llamacpp` | T1 | succeeded | 161.0 | 3361.2 | 201ms | 5123 | 0.62 | 29.0s |
| `gemma4-uncensored-e2b-q8-mm` | `ollama` | T1 | succeeded | 158.1 | 2634.2 | 1.91s | 6183 | 0.52 | 35.0s |
| `gemma4-uncensored-e4b-q8-mm` | `llamacpp` | T1 | succeeded | 100.8 | 2516.9 | 268ms | 8149 | 0.38 | 45.5s |
| `gemma4-uncensored-e4b-q8-mm` | `ollama` | T1 | succeeded | 99.1 | 2151.8 | 2.56s | 9243 | 0.33 | 45.8s |
| `qwen3.8-uncensored-27b-q2-mm-mtp` | `llamacpp` | T1 | succeeded | 38.2 | 823.7 | 2.97s | 16569 | 0.14 | 2m 07s |
| `qwen3.8-uncensored-27b-q2-mm-mtp` | `ollama` | T1 | succeeded | 37.4 | 608.8 | 8.20s | 16677 | 0.12 | 2m 26s |
| `gemma4-uncensored-26b-a4b-q4-mm` | `llamacpp` | T1 | succeeded | 131.4 | 54.4 | 7.31s | 18155 | 0.39 | 1m 14s |
| `gemma4-uncensored-26b-a4b-q4-mm` | `ollama` | T1 | succeeded | 116.0 | 610.7 | 6.38s | 20289 | 0.33 | 1m 01s |
| `qwen3.6-35b-a3b-iq4xs` | `llamacpp` | T1 | succeeded | 149.6 | 58.1 | 37.90s | 19255 | 0.27 | 2m 38s |
| `qwen3.6-35b-a3b-iq4xs` | `ollama` | T1 | succeeded | 138.0 | 985.5 | 7.53s | 20563 | 0.36 | 1m 03s |
| `muse-glimmer-uncensored-30b-q4-mm` | `llamacpp` | T1 | succeeded | 35.8 | 763.0 | 1.69s | 20979 | 0.13 | 1m 43s |
| `muse-glimmer-uncensored-30b-q4-mm` | `ollama` | T1 | succeeded | 35.2 | 572.5 | 11.54s | 22265 | 0.10 | 2m 01s |
| `qwen3.8-uncensored-27b-q4-mm-mtp` | `llamacpp` | T1 | succeeded | 34.3 | 60.4 | 37.19s | 18595 | 0.11 | 4m 30s |
| `qwen3.8-uncensored-27b-q4-mm-mtp` | `ollama` | T1 | succeeded | 33.8 | 619.6 | 9.48s | 20793 | 0.11 | 2m 47s |
| `gemma4-12b-qat-default` | `llamacpp` | T2a (def) | succeeded | 72.9 | 1092.1 | 626ms | 9933 | 0.27 | 1m 02s |
| `gemma4-12b-qat-default` | `ollama` | T2a (def) | succeeded | 70.6 | 1446.9 | 3.39s | 11055 | 0.25 | 1m 21s |
| `bonsai-2.5-27b-default` | `llamacpp` | T2a (def) | succeeded | 61.5 | 898.0 | 2.73s | 12833 | 0.21 | 1m 24s |
| `bonsai-2.5-27b-default` | `ollama` | T2a (def) | succeeded | 59.5 | 650.6 | 7.12s | 13143 | 0.19 | 1m 49s |
| `qwythos-9b-v2-default` | `llamacpp` | T2a (def) | succeeded | 78.8 | 1954.4 | 1.29s | 12191 | 0.28 | 57.9s |
| `qwythos-9b-v2-default` | `ollama` | T2a (def) | succeeded | 77.0 | 1060.0 | 5.36s | 12457 | 0.23 | 1m 03s |
| `inkling-2-mini-default` | `llamacpp` | T2a (def) | succeeded | 72.0 | 1234.4 | 1.16s | 18535 | 0.26 | 1m 18s |
| `inkling-2-mini-default` | `ollama` | T2a (def) | skipped | - | - | - | - | - | - |
| `gemma4-31b-qat-default` | `llamacpp` | T2a (def) | succeeded | 30.4 | 434.4 | 1.48s | 23013 | 0.11 | 2m 00s |
| `gemma4-31b-qat-default` | `ollama` | T2a (def) | succeeded | 30.3 | 405.5 | 6.89s | 23165 | 0.10 | 2m 02s |
| `gemma4-12b-qat-custom` | `llamacpp` | T2b (cust) | succeeded | 114.1 | 1161.8 | 587ms | 10283 | 0.43 | 43.6s |
| `gemma4-12b-qat-custom` | `ollama` | T2b (cust) | succeeded | 67.6 | 1431.7 | 3.39s | 11055 | 0.23 | 1m 13s |
| `bonsai-2.5-27b-custom` | `llamacpp` | T2b (cust) | succeeded | 61.4 | 894.7 | 2.74s | 12833 | 0.21 | 1m 27s |
| `bonsai-2.5-27b-custom` | `ollama` | T2b (cust) | succeeded | 59.6 | 651.6 | 7.08s | 13143 | 0.18 | 1m 31s |
| `qwythos-9b-v2-custom` | `llamacpp` | T2b (cust) | succeeded | 103.2 | 1767.3 | 1.42s | 12783 | 0.36 | 48.7s |
| `qwythos-9b-v2-custom` | `ollama` | T2b (cust) | succeeded | 72.6 | 1063.9 | 5.39s | 12457 | 0.22 | 1m 13s |
| `inkling-2-mini-custom` | `llamacpp` | T2b (cust) | succeeded | 71.6 | 102.3 | 11.38s | 18885 | 0.21 | 1m 48s |
| `gemma4-31b-qat-custom` | `llamacpp` | T2b (cust) | succeeded | 54.3 | 45.6 | 8.81s | 21093 | 0.17 | 1m 34s |
| `gemma4-31b-qat-custom` | `ollama` | T2b (cust) | succeeded | 30.0 | 452.4 | 6.48s | 22081 | 0.10 | 2m 00s |
| `hauhaucs-qwen3.8-27b-iq2m-default` | `llamacpp` | T3a (def) | succeeded | 39.7 | 868.7 | 2.82s | 15073 | 0.14 | 2m 34s |
| `hauhaucs-qwen3.8-27b-iq2m-default` | `ollama` | T3a (def) | succeeded | 38.3 | 635.4 | 7.63s | 15185 | 0.13 | 2m 39s |
| `qwen3.6-27b-fable-fusion-default` | `llamacpp` | T3a (def) | succeeded | 34.1 | 882.8 | 2.69s | 19991 | 0.12 | 2m 24s |
| `qwen3.6-27b-fable-fusion-default` | `ollama` | T3a (def) | succeeded | 33.8 | 637.4 | 9.06s | 20093 | 0.11 | 2m 34s |
| `hauhaucs-qwen3.8-27b-q5kp-default` | `llamacpp` | T3a (def) | succeeded | 30.9 | 843.6 | 2.85s | 21417 | 0.11 | 2m 56s |
| `hauhaucs-qwen3.8-27b-q5kp-default` | `ollama` | T3a (def) | succeeded | 30.4 | 619.7 | 9.60s | 21523 | 0.10 | 2m 56s |
| `hauhaucs-qwen3.8-27b-iq2m-custom` | `llamacpp` | T3b (cust) | succeeded | 64.8 | 808.3 | 3.03s | 15699 | 0.22 | 1m 17s |
| `hauhaucs-qwen3.8-27b-iq2m-custom` | `ollama` | T3b (cust) | succeeded | 38.4 | 637.9 | 7.63s | 15185 | 0.12 | 1m 40s |
| `qwen3.6-27b-fable-fusion-custom` | `llamacpp` | T3b (cust) | succeeded | 54.8 | 55.7 | 39.59s | 19491 | 0.14 | 4m 09s |
| `qwen3.6-27b-fable-fusion-custom` | `ollama` | T3b (cust) | succeeded | 33.9 | 637.2 | 9.07s | 20093 | 0.11 | 2m 39s |
| `hauhaucs-qwen3.8-27b-q5kp-custom` | `llamacpp` | T3b (cust) | succeeded | 68.5 | 52.6 | 42.68s | 20807 | 0.17 | 3m 26s |
| `hauhaucs-qwen3.8-27b-q5kp-custom` | `ollama` | T3b (cust) | succeeded | 30.5 | 620.3 | 9.62s | 21523 | 0.10 | 2m 35s |

## 6. Default vs. Author README Custom A/B Comparison

Compares `*-default` (engine defaults, no speculative draft) against `*-custom` (author README sampling, KV cache, and speculative draft model where available) on **`if_eval`** (30 prompts) and **`text`** (3 prompts).

### 6.1 `llama.cpp` (`if_eval` + `text`)

| Base Model | Default IF t/s | Custom IF t/s | Δ IF Speed | Default Text t/s | Custom Text t/s | Δ Text Speed | VRAM (Def → Cust MiB) | IF Score (Def → Cust) | Δ IF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemma4-31b-qat` | 30.1 | 68.1 | **+126.2%** | 30.0 | 59.0 | +96.8% | 22813 → 21097 | 22/30 → 25/30 | +3 |
| `hauhaucs-qwen3.8-27b-q5kp` | 31.2 | 68.7 | **+120.1%** | 31.3 | 55.1 | +76.1% | 21079 → 20807 | 30/30 → 28/30 | -2 |
| `gemma4-12b-qat` | 72.7 | 136.5 | **+87.7%** | 72.1 | 115.1 | +59.6% | 9901 → 10251 | 14/30 → 19/30 | +5 |
| `hauhaucs-qwen3.8-27b-iq2m` | 39.8 | 74.6 | **+87.4%** | 39.9 | 53.4 | +33.8% | 14739 → 15363 | 28/30 → 26/30 | -2 |
| `qwen3.6-27b-fable-fusion` | 34.3 | 56.7 | **+65.0%** | 34.6 | 53.0 | +53.1% | 19637 → 19491 | 22/30 → 16/30 | -6 |
| `qwythos-9b-v2` | 79.6 | 113.6 | **+42.7%** | 79.2 | 85.6 | +8.0% | 11851 → 12443 | 22/30 → 26/30 | +4 |
| `qwen4-35b-a3b` | 106.0 | 135.4 | **+27.7%** | 105.6 | 120.4 | +14.1% | 21579 → 22363 | 28/30 → 29/30 | +1 |
| `inkling-2-mini` | 73.3 | 81.0 | **+10.5%** | 72.6 | 83.5 | +15.0% | 18369 → 18871 | 27/30 → 26/30 | -1 |
| `bonsai-2.5-27b` | 62.0 | 61.9 | **0.0%** | 61.7 | 61.7 | +0.0% | 12493 → 12493 | 27/30 → 26/30 | -1 |

### 6.2 `Ollama` (`if_eval` + `text`)

| Base Model | Default IF t/s | Custom IF t/s | Δ IF Speed | Default Text t/s | Custom Text t/s | IF Score (Def → Cust) | Δ IF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bonsai-2.5-27b` | 60.2 | 60.3 | +0.1% | 60.3 | 60.1 | 27/30 → 27/30 | +0 |
| `gemma4-12b-qat` | 72.2 | 68.9 | -4.5% | 71.6 | 68.4 | 13/30 → 16/30 | +3 |
| `gemma4-31b-qat` | 30.2 | 30.1 | -0.3% | 29.9 | 29.9 | 23/30 → 26/30 | +3 |
| `hauhaucs-qwen3.8-27b-iq2m` | 38.6 | 38.6 | -0.1% | 38.6 | 38.5 | 26/30 → 24/30 | -2 |
| `hauhaucs-qwen3.8-27b-q5kp` | 30.7 | 31.0 | +1.2% | 30.7 | 30.8 | 29/30 → 27/30 | -2 |
| `qwen3.6-27b-fable-fusion` | 34.3 | 34.2 | -0.1% | 34.3 | 34.1 | 19/30 → 18/30 | -1 |
| `qwythos-9b-v2` | 77.5 | 73.3 | -5.4% | 77.3 | 73.4 | 25/30 → 26/30 | +1 |

## 7. `llama.cpp` vs. `Ollama` Head-to-Head (`if_eval`)

Identical model slugs executed on both engines (`if_eval` suite, 30 prompts). Positive `Δ` means Ollama was faster; negative means `llama.cpp` was faster.

| Model | llama.cpp t/s | Ollama t/s | Δ (Ollama vs llama.cpp) | VRAM (llama / ollama MiB) | IF (llama → ollama) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `bonsai-2.5-27b-custom` | 61.9 | 60.3 | -2.7% | 12493 / 12943 | 26/30 → 27/30 |
| `bonsai-2.5-27b-default` | 62.0 | 60.2 | -2.8% | 12493 / 12943 | 27/30 → 27/30 |
| `gemma4-12b-qat-custom` | 136.5 | 68.9 | -49.5% | 10251 / 10975 | 19/30 → 16/30 |
| `gemma4-12b-qat-default` | 72.7 | 72.2 | -0.7% | 9901 / 10975 | 14/30 → 13/30 |
| `gemma4-31b-qat-custom` | 68.1 | 30.1 | -55.8% | 21097 / 21881 | 25/30 → 26/30 |
| `gemma4-31b-qat-default` | 30.1 | 30.2 | +0.2% | 22813 / 22967 | 22/30 → 23/30 |
| `gemma4-uncensored-26b-a4b-q4-mm` | 131.3 | 118.3 | -9.9% | 18157 / 19715 | 12/30 → 8/30 |
| `gemma4-uncensored-e2b-q8-mm` | 162.4 | 160.5 | -1.2% | 4981 / 5769 | 23/30 → 23/30 |
| `gemma4-uncensored-e4b-q8-mm` | 101.8 | 101.0 | -0.7% | 8007 / 8839 | 25/30 → 26/30 |
| `hauhaucs-qwen3.8-27b-iq2m-custom` | 74.6 | 38.6 | -48.3% | 15363 / 14997 | 26/30 → 24/30 |
| `hauhaucs-qwen3.8-27b-iq2m-default` | 39.8 | 38.6 | -3.0% | 14739 / 14997 | 28/30 → 26/30 |
| `hauhaucs-qwen3.8-27b-q5kp-custom` | 68.7 | 31.0 | -54.9% | 20807 / 21329 | 28/30 → 27/30 |
| `hauhaucs-qwen3.8-27b-q5kp-default` | 31.2 | 30.7 | -1.9% | 21079 / 21329 | 30/30 → 29/30 |
| `inkling-2-mini-default` | 73.3 | - | - | 18369 / - | 27/30 → skipped |
| `lfm2-12b-a1b-q4` | 305.8 | - | - | 8697 / 1255 | 0/30 → 0/30 |
| `lfm2.5-2.6b-q8` | 201.7 | - | - | 4927 / 3989 | 0/30 → 0/30 |
| `lfm2.5-8b-a1b-q4` | 351.1 | - | - | 6905 / 1255 | 26/30 → 0/30 |
| `muse-glimmer-uncensored-30b-q4-mm` | 36.0 | 36.2 | +0.4% | 20631 / 21067 | 29/30 → 29/30 |
| `phi4-mini-q4` | 195.6 | 189.2 | -3.3% | 9936 / 10295 | 13/30 → 16/30 |
| `qwen3-coder-30b-a3b-q2` | 143.9 | 145.8 | +1.4% | 16233 / 16633 | 22/30 → 24/30 |
| `qwen3.5-mythos-distilled-9b-q8` | 79.6 | 77.6 | -2.5% | 11091 / 11245 | 22/30 → 22/30 |
| `qwen3.6-27b-fable-fusion-custom` | 56.7 | 34.2 | -39.6% | 19491 / 19887 | 16/30 → 18/30 |
| `qwen3.6-27b-fable-fusion-default` | 34.3 | 34.3 | -0.2% | 19637 / 19887 | 22/30 → 19/30 |
| `qwen3.6-35b-a3b-iq4xs` | 150.3 | 140.6 | -6.5% | 19255 / 20359 | 16/30 → 18/30 |
| `qwen3.8-uncensored-27b-q2-mm-mtp` | 38.5 | 37.7 | -2.2% | 16215 / 16471 | 28/30 → 27/30 |
| `qwen3.8-uncensored-27b-q4-mm-mtp` | 34.5 | 34.2 | -0.9% | 18595 / 20603 | 27/30 → 27/30 |
| `qwen4-35b-a3b-default` | 106.0 | - | - | 21579 / - | 28/30 → skipped |
| `qwythos-9b-v2-custom` | 113.6 | 73.3 | -35.5% | 12443 / 12255 | 26/30 → 26/30 |
| `qwythos-9b-v2-default` | 79.6 | 77.5 | -2.7% | 11851 / 12255 | 22/30 → 25/30 |

## 8. Agentic Coding Benchmarks (`solar3d` & `circuit`)

Total coding harness runs: **232** (`opencode` + `zed-acp`, 540 s timeout each).
- **Full `circuit` 4-bit ALU `VERIFY_PASS`**: **3** builds
- **`circuit` `HTML_OK + JS_OK`**: **26** builds
- **`solar3d` `HTML_OK + JS_OK`**: **23** builds
- **Builds emitting at least 1 file**: **113** / 232

> Note: A harness run can hit the `540 s` wall-clock timeout while finishing prose/explanation *after* already writing valid, verified files to `workspace/`. Verification checks run on the workspace artifacts regardless of timeout.

### 8.1 Full `VERIFY_PASS` Builds (`circuit` — 4-bit ALU Simulator)

| Model | Engine | Harness | Harness Status | Files | Verification | Decode t/s | Wall |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: |
| `qwen3.5-mythos-distilled-9b-q8` | `llamacpp` | `zed-acp` | timeout | 7 | **7 files · HTML_OK · JS_OK · VERIFY_PASS** | 73.8 | 9m 00s |
| `qwen3.8-uncensored-27b-q2-mm-mtp` | `llamacpp` | `opencode` | succeeded | 6 | **6 files · HTML_OK · JS_OK · VERIFY_PASS** | 36.4 | 8m 59s |
| `qwen3.8-uncensored-27b-q2-mm-mtp` | `llamacpp` | `zed-acp` | succeeded | 6 | **6 files · HTML_OK · JS_OK · VERIFY_PASS** | 36.4 | 8m 04s |

### 8.2 All Builds Producing Clean `HTML_OK + JS_OK` (`solar3d` & `circuit`)

| Project | Model | Engine | Harness | Status | Files | Verification | Decode t/s | Wall |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: |
| `circuit` | `qwen3.5-mythos-distilled-9b-q8` | `llamacpp` | `zed-acp` | timeout | 7 | 7 files · HTML_OK · JS_OK · VERIFY_PASS | 73.8 | 9m 00s |
| `circuit` | `qwen3.8-uncensored-27b-q2-mm-mtp` | `llamacpp` | `opencode` | succeeded | 6 | 6 files · HTML_OK · JS_OK · VERIFY_PASS | 36.4 | 8m 59s |
| `circuit` | `qwen3.8-uncensored-27b-q2-mm-mtp` | `llamacpp` | `zed-acp` | succeeded | 6 | 6 files · HTML_OK · JS_OK · VERIFY_PASS | 36.4 | 8m 04s |
| `circuit` | `gemma4-uncensored-e2b-q8-mm` | `ollama` | `opencode` | succeeded | 6 | 6 files · HTML_OK · JS_OK · VERIFY_FAIL | 146.1 | 3m 02s |
| `circuit` | `gemma4-uncensored-e2b-q8-mm` | `llamacpp` | `zed-acp` | failed | 6 | 6 files · HTML_OK · JS_OK · VERIFY_FAIL | 142.3 | 4m 34s |
| `circuit` | `qwythos-9b-v2-custom` | `llamacpp` | `zed-acp` | failed | 6 | 6 files · HTML_OK · JS_OK · VERIFY_FAIL | 137.6 | 3m 59s |
| `circuit` | `qwythos-9b-v2-custom` | `llamacpp` | `opencode` | failed | 6 | 6 files · HTML_OK · JS_OK · VERIFY_FAIL | 124.1 | 3m 51s |
| `circuit` | `gemma4-uncensored-26b-a4b-q4-mm` | `llamacpp` | `opencode` | failed | 5 | 5 files · HTML_OK · JS_OK | 120.7 | 2m 29s |
| `circuit` | `qwen3-coder-30b-a3b-q2` | `ollama` | `opencode` | succeeded | 10 | 10 files · HTML_OK · JS_OK · VERIFY_FAIL | 104.0 | 6m 49s |
| `circuit` | `qwen3-coder-30b-a3b-q2` | `llamacpp` | `opencode` | succeeded | 7 | 7 files · HTML_OK · JS_OK · VERIFY_FAIL | 100.1 | 4m 43s |
| `circuit` | `qwen3-coder-30b-a3b-q2` | `llamacpp` | `zed-acp` | timeout | 7 | 7 files · HTML_OK · JS_OK · VERIFY_FAIL | 98.4 | 9m 00s |
| `circuit` | `gemma4-uncensored-e4b-q8-mm` | `ollama` | `opencode` | succeeded | 5 | 5 files · HTML_OK · JS_OK · VERIFY_FAIL | 91.4 | 5m 13s |
| `circuit` | `gemma4-uncensored-e4b-q8-mm` | `ollama` | `zed-acp` | timeout | 4 | 4 files · HTML_OK · JS_OK | 90.3 | 9m 05s |
| `circuit` | `qwythos-9b-v2-default` | `llamacpp` | `opencode` | failed | 6 | 6 files · HTML_OK · JS_OK · VERIFY_FAIL | 73.1 | 6m 48s |
| `circuit` | `qwythos-9b-v2-default` | `llamacpp` | `zed-acp` | succeeded | 6 | 6 files · HTML_OK · JS_OK · VERIFY_FAIL | 72.9 | 6m 33s |
| `circuit` | `qwen3.5-mythos-distilled-9b-q8` | `llamacpp` | `opencode` | failed | 5 | 5 files · HTML_OK · JS_OK | 72.8 | 7m 07s |
| `circuit` | `qwen3.5-mythos-distilled-9b-q8` | `ollama` | `opencode` | failed | 6 | 6 files · HTML_OK · JS_OK · VERIFY_FAIL | 72.3 | 8m 04s |
| `circuit` | `qwythos-9b-v2-default` | `ollama` | `opencode` | timeout | 6 | 6 files · HTML_OK · JS_OK · VERIFY_FAIL | 71.8 | 9m 00s |
| `circuit` | `qwythos-9b-v2-default` | `ollama` | `zed-acp` | failed | 6 | 6 files · HTML_OK · JS_OK · VERIFY_FAIL | 71.3 | 8m 29s |
| `circuit` | `qwythos-9b-v2-custom` | `ollama` | `opencode` | timeout | 6 | 6 files · HTML_OK · JS_OK · VERIFY_FAIL | 68.7 | 9m 00s |
| `circuit` | `qwythos-9b-v2-custom` | `ollama` | `zed-acp` | timeout | 6 | 6 files · HTML_OK · JS_OK · VERIFY_FAIL | 68.4 | 9m 02s |
| `circuit` | `gemma4-12b-qat-custom` | `ollama` | `opencode` | succeeded | 6 | 6 files · HTML_OK · JS_OK · VERIFY_FAIL | 63.7 | 8m 33s |
| `circuit` | `qwen3.8-uncensored-27b-q2-mm-mtp` | `ollama` | `zed-acp` | timeout | 5 | 5 files · HTML_OK · JS_OK | 36.0 | 9m 00s |
| `circuit` | `gemma4-31b-qat-default` | `llamacpp` | `opencode` | failed | 4 | 4 files · HTML_OK · JS_OK | 28.9 | 5m 12s |
| `circuit` | `gemma4-31b-qat-default` | `ollama` | `zed-acp` | succeeded | 4 | 4 files · HTML_OK · JS_OK | 28.9 | 5m 42s |
| `circuit` | `gemma4-31b-qat-default` | `ollama` | `opencode` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 28.9 | 7m 30s |
| `solar3d` | `gemma4-uncensored-e2b-q8-mm` | `llamacpp` | `zed-acp` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 147.3 | 1m 55s |
| `solar3d` | `gemma4-uncensored-e2b-q8-mm` | `ollama` | `zed-acp` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 145.8 | 2m 40s |
| `solar3d` | `qwythos-9b-v2-custom` | `llamacpp` | `opencode` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 130.2 | 3m 35s |
| `solar3d` | `gemma4-12b-qat-custom` | `llamacpp` | `zed-acp` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 127.8 | 2m 23s |
| `solar3d` | `qwythos-9b-v2-custom` | `llamacpp` | `zed-acp` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 122.7 | 2m 35s |
| `solar3d` | `qwen3-coder-30b-a3b-q2` | `llamacpp` | `opencode` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 115.0 | 1m 46s |
| `solar3d` | `gemma4-uncensored-26b-a4b-q4-mm` | `ollama` | `zed-acp` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 110.0 | 2m 39s |
| `solar3d` | `gemma4-uncensored-26b-a4b-q4-mm` | `ollama` | `opencode` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 109.2 | 5m 24s |
| `solar3d` | `qwen3-coder-30b-a3b-q2` | `ollama` | `opencode` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 101.9 | 7m 34s |
| `solar3d` | `qwen3-coder-30b-a3b-q2` | `llamacpp` | `zed-acp` | succeeded | 7 | 7 files · HTML_OK · JS_OK | 97.3 | 5m 48s |
| `solar3d` | `gemma4-uncensored-e4b-q8-mm` | `ollama` | `zed-acp` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 91.9 | 4m 23s |
| `solar3d` | `gemma4-uncensored-e4b-q8-mm` | `llamacpp` | `opencode` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 91.2 | 5m 29s |
| `solar3d` | `gemma4-uncensored-e4b-q8-mm` | `llamacpp` | `zed-acp` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 90.0 | 5m 30s |
| `solar3d` | `qwen3.5-mythos-distilled-9b-q8` | `llamacpp` | `zed-acp` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 77.7 | 3m 32s |
| `solar3d` | `qwythos-9b-v2-default` | `llamacpp` | `zed-acp` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 74.4 | 4m 31s |
| `solar3d` | `qwythos-9b-v2-default` | `llamacpp` | `opencode` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 74.2 | 4m 57s |
| `solar3d` | `qwythos-9b-v2-default` | `ollama` | `zed-acp` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 74.0 | 3m 54s |
| `solar3d` | `qwen3.5-mythos-distilled-9b-q8` | `ollama` | `opencode` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 72.3 | 7m 12s |
| `solar3d` | `qwythos-9b-v2-custom` | `ollama` | `opencode` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 69.8 | 5m 27s |
| `solar3d` | `qwythos-9b-v2-custom` | `ollama` | `zed-acp` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 68.9 | 8m 07s |
| `solar3d` | `qwen3.8-uncensored-27b-q2-mm-mtp` | `llamacpp` | `zed-acp` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 36.7 | 6m 31s |
| `solar3d` | `qwen3.8-uncensored-27b-q2-mm-mtp` | `llamacpp` | `opencode` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 36.7 | 6m 21s |
| `solar3d` | `gemma4-31b-qat-default` | `ollama` | `zed-acp` | succeeded | 5 | 5 files · HTML_OK · JS_OK | 28.8 | 6m 08s |

## 9. GPU Isolation, Hardware Stability, External HDD & Failures

### 9.1 Strict Single-GPU Isolation Audit

- **274 / 278** measured jobs recorded exact **`0.0 MiB`** ΔVRAM on the non-selected `NVIDIA GeForce RTX 3080 Ti Laptop GPU` (7 skipped jobs had no trial telemetry).
- Minor `<= 1.25 MiB` driver/compositor fluctuations:
  - `qwen3.5-mythos-distilled-9b-q8|llamacpp|circuit`: `1.00 MiB`
  - `qwen3.5-mythos-distilled-9b-q8|llamacpp|solar3d`: `1.25 MiB`
  - `qwen3-coder-30b-a3b-q2|ollama|solar3d`: `0.75 MiB`
- Single transient > 5 MiB (unrelated desktop session allocation on the laptop GPU during early run):
  - `phi4-mini-q4|llamacpp|solar3d`: `168.25 MiB`

### 9.2 PCIe / Thunderbolt 3 eGPU Stability

After adding `pcie_aspm=off pcie_port_pm=off` to the Linux kernel command line and setting `nvidia-smi -pl 250` on the RTX 3090, the final ~23h20m unattended systemd run completed with:
- `aer_dev_correctable`: `RxErr = 0`, `BadTLP = 0`, `BadDLLP = 0`, `TOTAL_ERR_COR = 0`
- `aer_dev_nonfatal`: `TOTAL_ERR_NONFATAL = 0`
- Zero `Xid 79` GPU drop events; post-run idle state confirmed `6.5 W`, `49 °C`, `4 MiB` used.
- Zero fallback-to-no-draft events (`fallback_no_draft = 0` across all custom speculative-decoding runs).
- Ephemeral Ollama temporary store (`.tmp-ollama/`) was automatically purged after every imported model (returning host disk to `102 GiB` free at completion).

### 9.3 Tier 3 External HDD Spin-Up Timings

| Cold Access | Model GGUF Filename | Spin-Up Ready | Attempts |
| ---: | :--- | ---: | ---: |
| 1 | `Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ2_M.gguf` | `35.5 s` | 1 |
| 2 | `Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-MTP-Q4_K_M.gguf` | `35.5 s` | 1 |
| 3 | `Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q5_K_P.gguf` | `35.6 s` | 1 |
| 4 | `Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ2_M.gguf` | `35.6 s` | 1 |
| 5 | `Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-MTP-Q4_K_M.gguf` | `35.6 s` | 1 |
| 6 | `Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q5_K_P.gguf` | `35.6 s` | 1 |

### 9.4 Known Failures, Behavioral Notes & Excluded Models

- **Ollama v0.40.14 architecture failures**: `lfm2.5-2.6b-q8`, `lfm2.5-8b-a1b-q4`, and `lfm2-12b-a1b-q4` failed `/api/chat` on GPU under Ollama v0.40.14; `inkling-2-mini-default` and `qwen4-35b-a3b-default` failed initial load/preparation on Ollama and were fail-fast skipped on remaining suites (`7` skipped jobs total).
- **Model quality anomalies on both engines**: `lfm2.5-2.6b-q8` frequently collapsed into a `<think>` loop; `lfm2-12b-a1b-q4` (`The-Deckard-II-HERETIC`) produced degenerate/garbled text outputs.
- **Coding harness timeouts**: The coding suites recorded 46 `failed`/`partial` jobs across `solar3d` and `circuit` (out of 232 individual harness runs: 153 `succeeded`, 19 `timeout` at 540 s, and 60 `failed` — e.g., agent runtime errors or harness aborts after exhausting context/tool steps, including Ollama `lfm2` crashes).
- **`fallback_no_draft`**: No models triggered draft-model fallback during this run.

#### Excluded / Incompatible Local Model Folders (5)

| Folder / Model | Reason | Detected Files | Remediation |
| :--- | :--- | :--- | :--- |
| `alesha-pro_Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF` | Missing split shard 2 (`*-00002-of-00002.gguf` / `ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf`). Only shard 1 (`Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf`, 15.47 GiB, split 0/2) is present on disk. | Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf (15.47 GiB), mmproj-F16.gguf, dflash2-q4_0-sel4.pack, Strata source repo | Download `ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf` (11.52 GB) and symlink it to `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf` (or build the bundled Strata engine). |
| `Qwen3.8-9b-uncensored` | Incomplete/truncated GGUF download: `Qwen3.8-9B-Distill-uncensored-heretic.Q8_0.gguf` is 2.55 GiB on disk while its GGUF tensor table expects ~9.5 GiB (EOF before tensor data end). | Qwen3.8-9B-Distill-uncensored-heretic.Q8_0.gguf (2.55 GiB TRUNCATED), mmproj-f16.gguf (0.86 GiB OK) | Re-download `Qwen3.8-9B-Distill-uncensored-heretic.Q8_0.gguf` (or Q4_K_M / Q6_K) via `hf download`. |
| `prism-ml_Ternary-Bonsai-2-27B-gguf` | Contains only custom PrismML tensor types `PQ2_0` (ttype=142) and `PTQ1_0` (ttype=143). Per PrismML README, stock llama.cpp and Ollama reject both as unknown tensor types. | Ternary-Bonsai-2-27B-PQ2_0.gguf (6.71 GiB), Ternary-Bonsai-2-27B-PTQ1_0.gguf (5.54 GiB), mmproj-BF16/Q8_0 | Install/build the `PrismML-Eng/llama.cpp` fork binary and point `--binary-path` to it (note: Bonsai 2.5 27B `Q2_0` DOES run on stock llama.cpp b13026 & Ollama 0.40.14 and IS benchmarked!). |
| `amd_instella` | Architecture `instella-moe` (`amd.Instella-MoE-16B-A3B-Think.f16.gguf.Q2_K.gguf`) is not implemented in installed llama.cpp b13026 or Ollama 0.40.14. | amd.Instella-MoE-16B-A3B-Think.f16.gguf.Q2_K.gguf (6.07 GiB, arch=instella-moe) | Requires an upstream llama.cpp/vLLM build adding `instella-moe` support. |
| `LMF2.5 (350M & 1.2B files)` | Excluded per >=2B parameter filter (2.6B and 8B-A1B models in the same folder ARE benchmarked). | LFM2.5-350M-Uncensored.i1-Q6_K.gguf, LFM2.5-1.2B-Thinking-...Q8_0.gguf | Pass explicit filter if sub-2B models are desired later. |

## 10. Exploring the Full Results Interactively

All 285 jobs, 232 coding builds, 58 IF summaries (1,740 prompt checks), 2,290 trials, and 381,673 telemetry samples are stored locally in `./benchmark-outputs/benchmarks.db` (gitignored) and can be explored with the native Rust desktop dashboard:

```bash
./target/release/llm-bench sync --data-dir ./benchmark-outputs
./target/release/llm-bench-dashboard --data-dir ./benchmark-outputs
```
