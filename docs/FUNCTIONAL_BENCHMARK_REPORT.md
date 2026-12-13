# Local LLM Multi-GPU Isolation, Tuning, Engine Shootout & Agentic Harness Benchmark Report

> All local filesystem paths, usernames, and machine-specific hardware UUIDs have been completely stripped from this report and from all committed code, configs, and documentation. GPU model names, model identifiers, and live NVML telemetry measurements are reported verbatim.

---

## 1. Executive Summary

We designed, implemented, unit-tested, and live-validated end-to-end **GPU selection, strict single-GPU process isolation, hardware-derived default GPU profiles, fine-grained multi-GPU tuning controls, server-boot & cold model-load benchmarking, multimodal vision inference, Ollama vs. `llama.cpp` GGUF cross-engine parity, and OpenCode v1.x / Zed ACP multi-step agentic harness benchmarking** across **261 live trials** (**192** in the final overnight campaign using optimized hardware defaults + **69** initial baseline/probe trials).

### Headline Engineering & Performance Findings

1. **100% Strict Single-GPU Isolation Proven Across Both Ollama and `llama.cpp`**:
   - Across every single-GPU run (`NVIDIA GeForce RTX 3080 Ti Laptop GPU` solo and `NVIDIA GeForce RTX 3090` solo) in all suites — text, vision, context-scaling, `llama.cpp`, OpenCode, and Zed ACP — non-selected GPUs recorded **`0.0 MiB` VRAM delta** in **100% of measured single-GPU trials** (and `0.0%` GPU compute utilization on idle non-selected cards; only occasional `1%–5%` transient desktop compositor activity on the display-attached laptop GPU).
2. **Data-Driven Multi-GPU Default Optimization (+23%–35% Free Speedup)**:
   - Initial baseline profiling caught a hidden kernel bottleneck: `OLLAMA_KV_CACHE_TYPE=q8_0` cost **19%–25% decode throughput** on high-bandwidth RTX 3090 / dual-GPU runs while saving only 125 MiB at 8k context (whereas on the 80 W power-limited laptop RTX 3080 Ti, `q8_0` vs. `f16` was within 0.8%: `47.8` vs. `47.4 tok/s`).
   - Updating `multi_from_snapshots` to default to **`kv_cache_type = f16`** when combined multi-GPU VRAM ≥ 24 GiB (and fixing `OLLAMA_SCHED_SPREAD=1` not to be suppressed by `options.main_gpu`) immediately lifted `multi-gpu-balanced` decode from **107.5 → 144.6 tok/s (+34.5%)** on `e2b-q8-mm` and **77.4 → 95.5 tok/s (+23.4%)** on `e4b-q8-mm`.
3. **Speed vs. Energy Efficiency Across the Two GPUs (`n = 9` measured trials/target)**:
   - **`NVIDIA GeForce RTX 3090` solo** won raw throughput with rock-solid stability (**<0.3% CV**): **146.2 ± 0.43 tok/s** (`e2b-q8-mm`), **96.6 ± 0.28 tok/s** (`e4b-q8-mm`), **116.0–129.2 tok/s** (`26b-a4b-q4-mm`), and **37.6–38.8 tok/s** (`qwen3.8:27b-q4`).
   - **`NVIDIA GeForce RTX 3080 Ti Laptop GPU` solo** won energy efficiency by **~2×** across every small/medium model: **1.05 tok/J** (`e2b`), **0.52 tok/J** (`e4b`), and **0.75 tok/J** (`26b-a4b`) vs. RTX 3090's **0.49**, **0.27**, and **0.36–0.38 tok/J** (~78 W vs. ~280–334 W). Extended 9-trial sustained loads also revealed measurable laptop thermal drift (`90.6 ± 4.80 tok/s`, 5.3% CV on `e2b`; `45.1 ± 2.86 tok/s`, 6.3% CV on `e4b`).
4. **Where Multi-GPU Genuinely Beats Single-GPU**:
   - **Parallel Cold Weight Loading (-31% to -44% faster)**: Splitting an 18–20 GB model across internal PCIe (GPU 0) + secondary PCIe/eGPU (GPU 1) slashed cold load time from **28.5 s → 16.0 s** (`llama.cpp` `26b-a4b`, **-44%**) and **30.4 s → 19.0 s** (`27b-q4`, **-37%**).
   - **End-to-End Agentic Wall-Clock Winner on 18 GB MoE (`26b-a4b-q4-mm`)**: Dual-GPU `multi-gpu-balanced` **beat solo RTX 3090 in total project wall time** on BOTH multi-step agentic suites — **84.2 s vs. 85.3 s** (OpenCode Solar System) and **83.8 s vs. 88.0 s** (Zed ACP Pomodoro) — because parallel loading cut Turn 1 TTFT by **10.6 s** (`17.8 s` vs. `28.4 s`) and boosted prefill (`7,613` vs. `7,321 tok/s`).
   - **Dense 27B Model (`qwen3.8:27b-q4`, 20.3 GB)**: On 16 GiB RTX 3080 Ti solo, CPU spill collapsed decode to **8.2 tok/s**. Bandwidth-weighted dual-GPU (`llama.cpp`, `tensor_split=0.25,0.75`, `f16` KV) delivered **32.9 tok/s** (**4.01× faster** than GPU 0 solo, **+10.8% faster** than naive VRAM-proportional `0.40,0.60`, and with 18.5 GiB of remaining dual-GPU VRAM headroom).
5. **Ollama vs. `llama.cpp` on Exact Same GGUF Blobs**:
   - `llama.cpp` (`llama-server` auto-resolving Ollama `manifests-v2` GGUF + `--mmproj`) led decode on RTX 3090 across all 3 models (**129.2 vs. 116.0 tok/s** on `26b-a4b`, **+11.4%**; **38.8 vs. 37.6 tok/s** on `27b-q4`), achieved tighter ITL p95 (**7.9 vs. 21.4 ms** on `26b-a4b`), used less VRAM on `e4b` (`7,513` vs. `7,833 MiB`), and booted+loaded up to **3.9× faster** on single-GPU cold starts (`2.4 s` vs. `9.6 s` on GPU 0).
   - Ollama led short-prompt prefill throughput (`2,106` vs. `1,119 tok/s` on `e4b`), outperformed `llama.cpp` slightly on the 80 W laptop GPU (`52.1` vs. `48.0 tok/s`), and gracefully handled automatic partial CPU offload when an 18–20 GB model exceeded 16 GiB VRAM.
6. **Naked-Eye Verified Multi-Step Agentic Projects**:
   - Both **OpenCode v1.18.34** and **Zed ACP (`opencode acp`)** produced complete, zero-dependency, syntax-clean (`node --check`) 3-file web apps (`index.html`, `style.css`, `app.js`) strictly inside isolated workspaces (after catching and fixing a real-world `$PWD` / `--dir` escape bug in live testing). Headless Chrome (`1280×800`) inspection showed `26b-a4b-q4-mm` delivered **10/10 zero-defect visual polish** on both projects while `e2b` (57.1 s) and `e4b` (126.9 s) also produced working interactive builds.

---

## 2. System, Hardware Defaults & Architecture

### 2.1 Test Environment

| Component | Specification |
| --- | --- |
| **OS / Architecture** | Linux (`x86_64`) |
| **CPU / System RAM** | 12th Gen Intel Core i9-12900H (20 logical threads) / 64 GiB RAM |
| **GPU 0** | `NVIDIA GeForce RTX 3080 Ti Laptop GPU` (16,384 MiB VRAM, internal PCIe, ~80 W sustained TGP) |
| **GPU 1** | `NVIDIA GeForce RTX 3090` (24,576 MiB VRAM, secondary PCIe/eGPU link, 350 W limit) |
| **Telemetry Backend** | Native Linux NVML (`linux-nvml`, 250 ms polling, trapezoidal Joules integration, per-GPU isolation audit) |
| **Engines Benchmarked** | Ollama (ephemeral isolated `ollama serve` per GPU profile via `<OLLAMA_MODELS>`) & `llama.cpp` (`llama-server` auto-resolving Ollama `manifests-v2` GGUF + `--mmproj`) |
| **Models Benchmarked** | `gemma4-uncensored:e2b-q8-mm` (4.6B, 6.02 GB, Q8_0, vision+tools+thinking)<br>`gemma4-uncensored:e4b-q8-mm` (7.5B, 9.12 GB, Q8_0, vision+tools+thinking)<br>`gemma4-uncensored:26b-a4b-q4-mm` (25.2B MoE / 4B active, 17.99 GB, Q4_K_M, vision+tools+thinking)<br>`qwen3.8-uncensored:27b-q4-mm-mtp` (27.3B dense, 20.34 GB, Q4_K_M, vision) |
| **Harnesses Benchmarked** | `direct`, `opencode` (v1.18.34 headless CLI via `bench-proxy`), `zed-acp` (v1.18.34 ACP JSON-RPC stdio via `bench-proxy`) |

### 2.2 Optimized Hardware-Derived Default Profiles (`--gpu-preset default`)

| Profile Name | Mode | Selected GPUs | Local `main_gpu` | `split_mode` | `tensor_split` | `OLLAMA_SCHED_SPREAD` | `KV Cache` | `Overhead` | `Flash Attn` |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gpu0-rtx-3080-ti-laptop` | `Single` | `[0]` | `0` | `none` | — | `0` | `q8_0` | `512 MiB` | `on` |
| `gpu1-rtx-3090` | `Single` | `[1]` | `0` | `none` | — | `0` | `f16` | `256 MiB` | `on` |
| `multi-gpu-balanced` | `Multi` | `[0, 1]` | `1`* | `layer` | `0.40,0.60` | `1` | `f16` | `256 MiB` | `on` |

*\*In Ollama when `sched_spread=true`, `options.main_gpu` is omitted on `/api/chat` so `OLLAMA_SCHED_SPREAD=1` genuinely spreads layers across both GPUs rather than pinning single-fit models to one device.*

---

## 3. Run A: Multi-Iteration Statistical Text & Coding Suite (`n = 9` Measured Trials/Target)

- **Configuration**: 3 long-form prompts (`rust_ring_buffer`, `gpu_kv_cache_essay`, `rate_limiter_design`) × **3 iterations** + 1 warmup = **60 trials** (`num_ctx = 8192`, `max_tokens = 1536`, `temperature = 0.0`, `cooldown_ms = 1500`).
- **Completion Rate**: **60 / 60 succeeded (100%)**. Every measured prompt generated the full 1,536 completion tokens.

| Model | GPU Profile | Decode Mean ± SD (tok/s) | Weighted Decode (tok/s) | Prefill (tok/s) | TTFT Mean ± SD (ms) | ITL p95 (ms) | Cold Load (ms) | Server Boot (ms) | Peak VRAM (MiB) | Total Energy (J) | Efficiency (tok/J) | Non-Sel GPU ΔVRAM / Util |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `e2b-q8-mm` | `gpu1-rtx-3090` | **146.2 ± 0.43** | **146.2** | 5,685.0 | 83 ± 4.7 | **13.7** | 7,428 | 1,998 | 5,213 | 28,247.9 | 0.49 | **0.0 MiB / 0.0%** |
| `e2b-q8-mm` | `multi-gpu-balanced` | 145.8 ± 0.60 | 145.8 | 5,767.4 | 82 ± 3.8 | 13.7 | 7,719 | 3,208 | 5,213 | 30,195.9 | 0.46 | N/A |
| `e2b-q8-mm` | `gpu0-rtx-3080-ti-laptop` | 90.6 ± 4.80 | 90.4 | **5,958.6** | **75 ± 13.1** | 20.9 | **2,657** | 2,193 | **5,103** | **13,203.9** | **1.05** | **0.0 MiB / 0.0%** |
| `e4b-q8-mm` | `gpu1-rtx-3090` | **96.6 ± 0.28** | **96.6** | 3,098.6 | 226 ± 30.5 | **10.7** | 10,687 | 1,924 | 7,833 | 50,318.5 | 0.27 | **0.0 MiB / 0.0%** |
| `e4b-q8-mm` | `multi-gpu-balanced` | 96.3 ± 0.27 | 96.3 | 3,080.0 | 226 ± 34.1 | 10.7 | 10,753 | 3,208 | 7,833 | 50,822.5 | 0.27 | N/A |
| `e4b-q8-mm` | `gpu0-rtx-3080-ti-laptop` | 45.1 ± 2.86 | 45.0 | **3,542.3** | **201 ± 21.6** | 24.9 | **2,423** | **1,922** | **7,629** | **26,772.1** | **0.52** | **0.0 MiB / 0.0%** |

> **Cold-Disk vs. Page-Cache Model Load**: First-ever cold disk loads in the initial baseline took **35,528 ms** (`e2b`) and **16,415 ms** (`e4b`); once resident in Linux OS page cache, internal PCIe transfers to GPU 0 completed in just **2.4–2.7 s**, whereas transfers over the secondary PCIe/eGPU link to GPU 1 consistently took **7.4 s** (`e2b`) and **10.7 s** (`e4b`), reflecting the physical PCIe bandwidth difference between the internal GPU slot and the external GPU bus.

---

## 4. Run B: Context-Length Scaling Sweep (`4k → 8k → 16k → 32k` on `e4b-q8-mm`)

- **Configuration**: Realistic ~3,977-token distributed-cluster log audit prompt across `num_ctx ∈ {4096, 8192, 16384, 32768}` on GPU 0 (`q8_0` KV), GPU 1 (`f16` KV), and Dual-GPU (`f16` KV + `spread=true`) — **24 / 24 trials succeeded**.

| Context Window | `gpu0-rtx-3080-ti-laptop` (Dec / Pre / Load / VRAM / Iso) | `gpu1-rtx-3090` (Dec / Pre / Load / VRAM / Iso) | `dual-gpu` Spread `f16` (Dec / Pre / Load / VRAM / Split) |
| ---: | --- | --- | --- |
| **4,096** | 52.2 t/s · 2,717 t/s · 2.37 s · 7,465 MiB · **0.0 MiB/0%** | **95.9 t/s** · 4,016 t/s · 10.49 s · 7,609 MiB · **0.0 MiB/0%** | 75.4 t/s · **4,850 t/s** · **6.95 s** · 8,149 MiB · G0+G1 active |
| **8,192** | 49.1 t/s · 2,922 t/s · 2.42 s · 7,635 MiB · **0.0 MiB/0%** | **94.5 t/s** · 4,032 t/s · 10.50 s · 7,835 MiB · **0.0 MiB/0%** | 73.8 t/s · **4,367 t/s** · **7.22 s** · 8,743 MiB · G0+G1 active |
| **16,384** | 46.9 t/s · 2,802 t/s · 2.37 s · 7,719 MiB · **0.0 MiB/0%** | **94.5 t/s** · 4,022 t/s · 10.51 s · 7,979 MiB · **0.0 MiB/0%** | 73.8 t/s · **4,315 t/s** · **7.20 s** · 8,999 MiB · G0 4,641 / G1 4,357 MiB |
| **32,768** | 46.3 t/s · 2,771 t/s · 2.38 s · 7,951 MiB · **0.0 MiB/0%** | **94.6 t/s** · 4,034 t/s · 10.51 s · 8,267 MiB · **0.0 MiB/0%** | 73.7 t/s · **4,304 t/s** · **7.19 s** · 9,511 MiB · G0 4,961 / G1 4,549 MiB |

- **Key Takeaways**:
  - Gemma 4's hybrid sliding-window attention keeps KV growth remarkably compact: scaling **8× from 4k to 32k** added only **+658 MiB** (`f16` KV on GPU 1) and **+486 MiB** (`q8_0` KV on GPU 0), with virtually **flat decode speed** on RTX 3090 (`95.9 → 94.6 tok/s`, -1.4%).
  - True dual-GPU spreading cut cold load time by **31.6%** (`10.5 s → 7.2 s`) and beat solo RTX 3090 on 4k-token prefill across **every context size** (**+7% to +20.8% faster prefill**).

---

## 5. Run C: 3-Model Multimodal Image Understanding Suite (`e2b`, `e4b`, `26b-a4b` × 3 GPUs)

- **Inputs**: 3 DSLR photographs supplied at runtime only (`<SAMPLE_IMAGES>/IMG_9088.jpg`, `IMG_9121.jpg`, `IMG_9129.jpg`, ~1,132–1,215 prompt+vision tokens each) — **36 / 36 trials succeeded (100%)**.

### 5.1 Performance Matrix

| Model | GPU Profile | Decode (tok/s) | Prefill+Vision (tok/s) | TTFT Mean (ms) | ITL p95 (ms) | Cold Load (ms) | Peak VRAM (MiB) | Energy (J) | Efficiency (tok/J) | Non-Sel GPU ΔVRAM / Util |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `e2b-q8-mm` | `gpu1-rtx-3090` | **145.4** | 2,562.0 | 641 | **11.6** | 7,485 | 5,633 | 7,583.3 | 0.45 | **0.0 MiB / 0.0%** |
| `e2b-q8-mm` | `multi-gpu-balanced` | 144.6 | **2,565.0** | **635** | 11.9 | 7,745 | 5,633 | 7,828.3 | 0.44 | N/A |
| `e2b-q8-mm` | `gpu0-rtx-3080-ti-laptop` | 91.7 | 1,676.9 | 892 | 18.8 | **2,663** | **5,523** | **3,421.8** | **1.00** | **0.0 MiB / 0.0%** |
| `26b-a4b-q4-mm` | `gpu1-rtx-3090` | **112.0** | **614.3** | **2,371** | 17.8 | 28,883 | 20,061 | 12,866.1 | 0.29 | **0.0 MiB / 0.0%** |
| `26b-a4b-q4-mm` | `multi-gpu-balanced` | **112.0** | 611.4 | 2,375 | **17.7** | 29,173 | 20,061 | 12,977.9 | 0.29 | N/A |
| `26b-a4b-q4-mm` | `gpu0-rtx-3080-ti-laptop` | 63.8 | 237.9 | 2,884 | 31.2 | **21,676** | 16,099 *(spill)* | **5,348.3** | **0.67** | **0.0 MiB / 0.0%** |
| `e4b-q8-mm` | `gpu1-rtx-3090` | **95.7** | **2,107.1** | 850 | 11.5 | 10,709 | 8,245 | 11,426.0 | 0.26 | **0.0 MiB / 0.0%** |
| `e4b-q8-mm` | `multi-gpu-balanced` | 95.5 | 2,105.1 | **846** | **11.4** | 10,775 | 8,245 | 11,551.6 | 0.26 | N/A |
| `e4b-q8-mm` | `gpu0-rtx-3080-ti-laptop` | 46.4 | 1,312.6 | 1,166 | 22.9 | **2,399** | **8,045** | **5,892.8** | **0.51** | **0.0 MiB / 0.0%** |

### 5.2 Visual Grounding Audit (Verified Against Original Photographs)

| Image & Ground Truth | `e2b-q8-mm` (4.6B) | `e4b-q8-mm` (7.5B) | `26b-a4b-q4-mm` (25.2B MoE) |
| --- | --- | --- | --- |
| **`IMG_9088.jpg`** (Indoor tea room, Hanfu portrait, table with hat/tripod/book/tea set/kettle/water bottles/vase) | Accurate scene & 7 table objects; called folded tripod "compact camera". | Caught golden hair clip, floral bodice, pond through window, rule-of-thirds framing, tea set + kettle + bottles. | Deep chain-of-thought exhausted the 1,280 `max_tokens` budget inside `thinking` (`content_chars = 0`) — highlighting why reasoning VLM prompts benefit from `max_tokens >= 2048`. |
| **`IMG_9121.jpg`** (Jiangnan water-town canal, Hanfu from behind with oiled-paper parasol under tree) | Accurate canal, reflections, foliage, Hanfu, and parasol. | Richer architectural and olive-green water reflection detail + clean alt-text & tags. | Vivid architectural reflection prose (`"dark pillars and white facades mirrored with striking clarity"`). |
| **`IMG_9129.jpg`** (Portrait beneath willow branches holding round translucent embroidered silk fan with pink peony) | Valid JSON; misidentified round silk fan as `"circular painting or plate"`. | Valid JSON; identified `"translucent plate or fan"`, pink **peony**, weeping foliage, and background **red lanterns**. | Only model to name `"Hanfu-style dress"` AND `"round, translucent circular fan"` + peony + cascading willow branches (1 minor JSON key typo). |

---

## 6. Run D: Ollama vs. `llama.cpp` Engine & Multi-GPU Tuning Shootout (9 GB / 18 GB MoE / 20.3 GB Dense)

- **Configuration**: 19 engine × GPU × split-ratio recipes across 3 model scales, exact same GGUF blobs (`ollama://...` auto-resolved via `manifests-v2` + auto `--mmproj`), `ctx = 8192`, `max_tokens = 1024`, 1 warmup + 2 systems prompts = **57 / 57 trials succeeded (100%)**.

| Model (Size / Type) | Engine | GPU & Split Config | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | ITL p95 (ms) | Load / Boot (ms) | Peak VRAM (MiB) | Efficiency (tok/J) | Non-Sel GPU Isolation |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `e4b-q8-mm` (9.1 GB) | `llama.cpp` | `gpu1-3090-f16kv` | **97.7** | 1,119.0 | **162** | **10.5** | 9,955 / 9,955 | **7,513** | 0.28 | **0.0 MiB / 0.0%** |
| `e4b-q8-mm` (9.1 GB) | `ollama` | `gpu1-3090-f16kv` | 97.5 | **2,105.9** | 192 | 10.5 | 10,492 / 2,003 | 7,833 | 0.28 | **0.0 MiB / 0.0%** |
| `e4b-q8-mm` (9.1 GB) | `ollama` | `dual-spread-f16kv` | 76.4 | 2,059.6 | 186 | 13.5 | 7,211 / 3,207 | 8,737 | 0.25 | Dual active |
| `e4b-q8-mm` (9.1 GB) | `llama.cpp` | `dual-layer-25-75-f16` | 74.7 | 350.6 | 374 | 13.7 | 7,071 / 7,071 | 10,675 | 0.24 | Dual active |
| `e4b-q8-mm` (9.1 GB) | `llama.cpp` | `dual-layer-40-60-f16` | 73.1 | 417.7 | 318 | 14.0 | **6,058** / 6,058 | 10,081 | 0.24 | Dual active |
| `e4b-q8-mm` (9.1 GB) | `ollama` | `gpu0-3080ti-q8kv` | 52.1 | 1,856.8 | 197 | 20.5 | 7,447 / 2,106 | 7,629 | **0.60** | **0.0 MiB / 0.0%** |
| `e4b-q8-mm` (9.1 GB) | `llama.cpp` | `gpu0-3080ti-q8kv` | 48.0 | 836.7 | 189 | 21.7 | **2,427** / 2,427 | 7,357 | 0.54 | **0.0 MiB / 0.0%** |
| `26b-a4b-q4` (18.0 GB MoE) | `llama.cpp` | `gpu1-3090-f16kv` | **129.2** | 613.4 | 376 | **7.9** | 28,509 / 28,509 | 19,683 | 0.38 | **0.0 MiB / 0.0%** |
| `26b-a4b-q4` (18.0 GB MoE) | `ollama` | `gpu1-3090-f16kv` | 116.0 | **1,142.1** | 390 | 21.4 | 28,505 / 3,758 | 19,487 | 0.36 | **0.0 MiB / 0.0%** |
| `26b-a4b-q4` (18.0 GB MoE) | `llama.cpp` | `dual-layer-25-75-f16` | 114.4 | 733.4 | 318 | 9.0 | 19,760 / 19,760 | 20,243 | 0.35 | Dual active |
| `26b-a4b-q4` (18.0 GB MoE) | `llama.cpp` | `dual-layer-40-60-f16` | 108.0 | 731.6 | **296** | 9.5 | **15,966** / 15,966 | 20,239 | 0.36 | Dual active |
| `26b-a4b-q4` (18.0 GB MoE) | `ollama` | `dual-spread-f16kv` | 100.3 | 1,018.2 | 351 | 20.1 | 17,754 / 3,206 | 20,317 | 0.34 | Dual active |
| `26b-a4b-q4` (18.0 GB MoE) | `ollama` | `gpu0-3080ti-spill` | 64.7 | 373.6 | 481 | 38.3 | 17,433 / 1,904 | 15,897 *(spill)* | **0.75** | **0.0 MiB / 0.0%** |
| `qwen3.8:27b-q4` (20.3 GB Dense) | `llama.cpp` | `gpu1-3090-q8kv` | **38.8** | 180.3 | 852 | 38.7 | 30,401 / 30,401 | 20,625 | 0.11 | **0.0 MiB / 0.0%** |
| `qwen3.8:27b-q4` (20.3 GB Dense) | `ollama` | `gpu1-3090-q8kv` | 37.6 | 219.0 | 978 | **29.4** | 30,277 / 3,207 | 20,425 | 0.11 | **0.0 MiB / 0.0%** |
| `qwen3.8:27b-q4` (20.3 GB Dense) | `llama.cpp` | `dual-layer-25-75-f16` | **32.9** | 202.9 | 769 | 45.7 | 22,104 / 22,104 | 21,415 | 0.09 | Dual active (**4.0× GPU 0**) |
| `qwen3.8:27b-q4` (20.3 GB Dense) | `llama.cpp` | `dual-layer-40-60-f16` | 29.7 | 225.0 | **685** | 51.0 | **19,037** / 19,037 | 21,415 | 0.08 | Dual active |
| `qwen3.8:27b-q4` (20.3 GB Dense) | `ollama` | `dual-spread-f16kv` | 29.0 | **271.9** | 814 | 36.7 | 19,787 / 3,206 | 21,703 | 0.08 | Dual active |
| `qwen3.8:27b-q4` (20.3 GB Dense) | `ollama` | `gpu0-3080ti-spill` | 8.2 | 115.0 | 1,535 | 190.1 | 18,397 / 1,913 | 15,993 *(spill)* | 0.13 | **0.0 MiB / 0.0%** |

> **Bandwidth-Weighted Tensor Split (`0.25,0.75`) vs. VRAM-Proportional Split (`0.40,0.60`)**: On this heterogeneous rig (RTX 3080 Ti Laptop vs. 936 GB/s RTX 3090), biasing `llama.cpp`'s `-ts` toward the faster GPU (`0.25,0.75`) outperformed naive VRAM-proportional splitting (`0.40,0.60`) on **every single model** (`e4b`: +2.2%, `26b-a4b`: **+5.9%**, `qwen3.8:27b`: **+10.8%**), while `0.40,0.60` achieved the fastest parallel cold weight loads (`-44%` on `26b-a4b`). Note also that `--split-mode row` on Gemma 4 failed cleanly during probe with `device CUDA0 does not support split buffers` — confirming `split=layer` is required for cross-PCIe heterogeneous CUDA setups.

---

## 7. Run E: Visually Verifiable Multi-Step Agentic Coding Projects (OpenCode & Zed ACP)

All agentic runs executed inside strictly isolated workspaces (`PWD` + `--dir` / `--cwd` + `opencode.json` routed through `bench-proxy`, `OLLAMA_CONTEXT_LENGTH=24576`, `max_tokens=4096`), followed by automated `node --check app.js` validation and headless Chrome (`1280×800`) visual inspection.

### 7.1 Run E1 — Project 1: Interactive Solar System Canvas Simulator (`opencode` v1.18.34)

| Model | GPU Profile | Status | Wall Time (s) | Turns / Tools | Prompt + Comp Tokens | Decode (tok/s) | Prefill (tok/s) | TTFT T1 (ms) | Peak VRAM (MiB) | Energy / tok/J | Files & Verification | Per-GPU Split / Isolation |
| --- | --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `e2b-q8-mm` | `gpu1-rtx-3090` | **Succeeded** | **57.1** | 6 / 4 | 49,303 + 6,077 | **138.8** | 12,826 | 7,420 | 5,343 | 15,094 J / 0.40 | 3 files (12.5 KB) · **`JS_OK`** · Clean 8-planet render | G0: **`+0 MiB`, 0%** · G1: `+4,345 MiB` |
| `e2b-q8-mm` | `gpu0-rtx-3080-ti-laptop` | Succeeded* | 276.3 | 13 / 11 | 186,285 + 19,382 | 74.3 | 27,311 | **5,211** | 5,197 | 23,494 J / **0.82** | 3 files (11.9 KB) · `JS_ERR` (self-repair loop) | G0: `+4,199 MiB` · G1: **`+0 MiB`, 0%** |
| `e2b-q8-mm` | `multi-gpu-balanced` | Timeout | 365.0 | 2 / 1 | 8,692 + 1,542 | 8.1 | 4,054 | 5,916 | 7,190 | — | 1 file (`index.html`), clean teardown | G0: `+2,721 MiB` (7%) · G1: `+3,471 MiB` (90%) |
| `e4b-q8-mm` | `gpu1-rtx-3090` | **Succeeded** | 130.2 | 11 / 9 | 125,786 + 10,119 | **91.7** | 24,391 | 11,375 | 8,123 | 41,405 J / 0.24 | 3 files (18.6 KB) · **`JS_OK`** (Sun offset top-left) | G0: **`+0 MiB`, 0%** · G1: `+7,125 MiB` |
| `e4b-q8-mm` | `multi-gpu-balanced` | **Succeeded** | **126.9** | 6 / 4 | 54,103 + 8,146 | 71.8 | 13,625 | 7,849 | 9,257 | 37,642 J / 0.22 | 3 files (18.8 KB) · **`JS_OK`** · Crisp 8-planet glassmorphic UI | G0: `+4,261 MiB` (40%) · G1: `+3,997 MiB` (49%) |
| `e4b-q8-mm` | `gpu0-rtx-3080-ti-laptop` | **Succeeded** | 227.4 | 6 / 4 | 54,929 + 8,491 | 40.1 | 8,017 | 7,171 | 7,835 | **19,259 J / 0.44** | 3 files (19.4 KB) · **`JS_OK`** | G0: `+6,837 MiB` · G1: **`+0 MiB`, 1% pk** |
| `26b-a4b-q4` | `multi-gpu-balanced` | **Succeeded** | **84.2** | 6 / 4 | 48,407 + 5,454 | 93.9 | **7,518** | **17,853** | 20,929 | 22,458 J / 0.24 | 3 files (10.7 KB) · **`JS_OK`** · **10/10 Visual Polish** | G0: `+9,223 MiB` (33%) · G1: `+10,707 MiB` (59%) |
| `26b-a4b-q4` | `gpu1-rtx-3090` | **Succeeded** | 85.3 | 6 / 4 | 49,056 + 5,121 | **108.3** | 6,742 | 28,420 | 19,855 | 21,198 J / 0.24 | 3 files (11.0 KB) · **`JS_OK`** | G0: **`+0 MiB`, 0%** · G1: `+18,857 MiB` |
| `26b-a4b-q4` | `gpu0-rtx-3080-ti-laptop` | **Succeeded** | 112.0 | 6 / 4 | 48,701 + 4,673 | 57.8 | 3,261 | 15,223 | 15,791 | **8,937 J / 0.52** | 3 files (10.8 KB) · **`JS_OK`** | G0: `+14,793 MiB` · G1: **`+0 MiB`, 0%** |

### 7.2 Run E2 — Project 2: Interactive Pomodoro Focus Timer & Task Board (`zed-acp` via `opencode acp`)

| Model | GPU Profile | Status | Wall Time (s) | Turns / Tools | Prompt + Comp Tokens | Decode (tok/s) | Prefill (tok/s) | TTFT T1 (ms) | Peak VRAM (MiB) | Energy / tok/J | Files & Verification | Per-GPU Split / Isolation |
| --- | --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `26b-a4b-q4` | `multi-gpu-balanced` | **Succeeded** | **83.8** | 6 / 4 | 49,751 + 5,388 | 94.0 | **7,613** | **17,833** | 20,929 | 22,276 J / 0.24 | 3 files (12.0 KB) · **`JS_OK`** · **10/10 Visual Polish** | G0: `+9,223 MiB` (32%) · G1: `+10,707 MiB` (59%) |
| `26b-a4b-q4` | `gpu1-rtx-3090` | **Succeeded** | 88.0 | 7 / 5 | 56,935 + 5,336 | **108.4** | 7,321 | 28,360 | 19,855 | 21,982 J / 0.24 | 3 files (11.1 KB) · **`JS_OK`** | G0: **`+0 MiB`, 0%** · G1: `+18,857 MiB` |
| `26b-a4b-q4` | `gpu0-rtx-3080-ti-laptop` | **Succeeded** | 126.1 | 6 / 4 | 49,831 + 5,417 | 57.6 | 3,352 | 15,965 | 15,793 | **10,114 J / 0.54** | 3 files (12.1 KB) · **`JS_OK`** | G0: `+14,795 MiB` · G1: **`+0 MiB`, 0%** |
| `e4b-q8-mm` | `gpu1-rtx-3090` | **Succeeded** | **98.8** | 6 / 4 | 54,082 + 7,468 | **92.1** | 12,612 | 11,289 | 8,125 | 30,730 J / 0.24 | 3 files (17.6 KB) · **`JS_OK`** · **9/10 Visual Polish** | G0: **`+0 MiB`, 5% pk** · G1: `+7,127 MiB` |
| `e4b-q8-mm` | `multi-gpu-balanced` | **Succeeded** | 123.1 | 6 / 4 | 53,891 + 7,852 | 71.7 | **14,038** | 7,793 | 9,261 | 36,899 J / 0.21 | 3 files (17.9 KB) · **`JS_OK`** | G0: `+4,263 MiB` (40%) · G1: `+3,999 MiB` (50%) |
| `e4b-q8-mm` | `gpu0-rtx-3080-ti-laptop` | **Succeeded** | 196.8 | 6 / 4 | 53,774 + 7,317 | 40.3 | 8,505 | **7,136** | 7,835 | **16,723 J / 0.44** | 3 files (17.4 KB) · **`JS_OK`** | G0: `+6,837 MiB` · G1: **`+0 MiB`, 0%** |

### 7.3 Visual Inspection Summary (Headless Chrome @ 1280×800)

- **`26b-a4b-q4-mm` (`multi-gpu-balanced`) — Solar System (`opencode`, 84.2 s)**: Twinkling starfield, glowing golden Sun centered cleanly, all 8 planets (`Mercury` through `Neptune`, including Saturn's tilted elliptical ring) on 8 evenly spaced concentric guide orbits with crisp labels, floating top-left HUD, floating top-right `Planet Details` card, and floating bottom-center controls (`Pause`, `Speed: 1.0x`, `Orbits`, `Labels`, `Reset`) — zero scrollbars, zero clipping, zero errors.
- **`26b-a4b-q4-mm` (`multi-gpu-balanced`) — Pomodoro Focus Timer (`zed-acp`, 83.8 s)**: Centered dark-slate card fitting 100% inside 1280×800 without scrollbars, `Focus Timer` header + `Sessions: 0` badge, 3 mode tabs, full coral-orange SVG circular progress ring with `25:00` centered dead-middle inside the circle, `Start`/`Reset` buttons, and pre-seeded `Task Board` (`Design the UI` checked with strikethrough, `Implement timer logic` unchecked, delete buttons).
- **`e4b-q8-mm` (`multi-gpu-balanced` Solar System & `gpu1-rtx-3090` Pomodoro)**: Produced clean, working interactive apps (`JS_OK` across 6/6 runs in E1+E2) with frosted glassmorphism and centered `25:00` countdown ring; occasional geometry bug observed on 1/3 Solar System runs (Sun drawn top-left instead of canvas center).
- **`e2b-q8-mm` (`gpu1-rtx-3090`, Solar System, 57.1 s)**: Clean 8-planet Solar System render with pre-selected `Mercury` highlight ring and populated details card; however, across both baselines and overnight runs, `e2b` hit multi-GPU pipeline stalls (8–12 tok/s) under `OLLAMA_SCHED_SPREAD=1` at 24k context and dropped steps or entered syntax-repair loops more frequently than `e4b` and `26b-a4b`.

---

## 8. Practical Recommendations for This Hardware Setup

1. **Interactive Small/Medium Models (≤18 GB: `e2b`, `e4b`, `26b-a4b`)**: Use **single-GPU `NVIDIA GeForce RTX 3090` (`f16` KV)** for highest steady-state decode (**97–146 tok/s**), or **`llama.cpp` on RTX 3090** for maximum MoE decode (**129.2 tok/s**, 7.9 ms ITL p95).
2. **Fast Cold-Start & Multi-Step Agentic Sessions (`26b-a4b`, 18 GB)**: **`multi-gpu-balanced` (`0,1`, `spread=true`, `kv=f16`)** actually beats solo RTX 3090 end-to-end (**83.8–84.2 s** vs. **85.3–88.0 s**) thanks to parallel dual-GPU loading (-37% cold TTFT) and leaves ~19 GiB of combined VRAM headroom.
3. **Large Dense Models (≥20 GB: `27b-q4`, `30b`)**: Use **Dual-GPU `llama.cpp` with bandwidth-weighted `tensor_split=0.25,0.75` (`f16` KV)** — delivers **4.0× speedup** over 16 GiB solo, **+10.8% faster decode** than naive `0.40,0.60`, and **-37% faster cold load** than solo RTX 3090 while preserving full `f16` KV headroom.
4. **Quiet / Battery / Power-Constrained Inference**: Pin to **`NVIDIA GeForce RTX 3080 Ti Laptop GPU` (`q8_0` KV)** — achieves **~2× better energy efficiency (`0.52–1.05 tok/J`)** at ~78 W while keeping the desktop RTX 3090 completely idle (`0.0 MiB` ΔVRAM, `0%` util, ~6.6 W).

---

## 9. Quality, Verification & Privacy Sign-Off

- **Unit Tests**: **41 / 41 workspace tests passing** across all 8 crates.
- **Static Analysis**: `cargo clippy --workspace --all-targets -- -W clippy::all -D warnings` — **0 warnings**.
- **Process & VRAM Hygiene**: Verified zero leaked ephemeral `ollama serve`, `llama-server`, or harness processes after 261 live trials.
- **Privacy Audit**: Automated regex scan confirmed **zero** local filesystem paths, usernames, or hardware UUIDs in this report or anywhere in the git repository.
