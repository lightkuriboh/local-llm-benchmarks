# Local LLM Multi-GPU Isolation, Tuning & Agentic Harness Benchmark Report

> All local filesystem paths, usernames, and machine-specific hardware UUIDs have been stripped from this report. GPU model names, workload metrics, and verified telemetry measurements are preserved verbatim from live execution.

---

## 1. Executive Summary

This report documents live functional validation of **GPU selection, strict single-GPU process isolation, hardware-derived default GPU profiles, fine-grained multi-GPU tuning controls, server-boot & cold model-load benchmarking, multimodal vision support, and OpenCode v1.x / Zed ACP harness integration** across **60 end-to-end benchmark trials** spanning **5 suites**.

### Headline Findings

1. **100% Strict Single-GPU Isolation Verified by NVML**:
   - Across all single-GPU runs (`NVIDIA GeForce RTX 3080 Ti Laptop GPU` solo and `NVIDIA GeForce RTX 3090` solo), spawning an ephemeral isolated `ollama serve` with `CUDA_DEVICE_ORDER=PCI_BUS_ID`, NVML-resolved `CUDA_VISIBLE_DEVICES`, and `OLLAMA_VULKAN=0` resulted in **`0.0 MiB` VRAM delta** on the non-selected GPU in **100% of measured single-GPU trials** (and `0.0%` GPU compute utilization on idle non-selected GPUs; only occasional `5%` transient desktop-compositor activity on the display-attached laptop GPU).
2. **Speed vs. Efficiency Trade-off Between GPUs**:
   - **Peak Throughput Winner — `NVIDIA GeForce RTX 3090` solo**: Reached **145.6 tok/s** decode on `gemma4-uncensored:e2b-q8-mm` and **97.0 tok/s** on `gemma4-uncensored:e4b-q8-mm` (2.07× faster than the laptop RTX 3080 Ti on `e4b`), completing the 6-turn OpenCode Solar System project in **99.6 s** (vs. **196.3 s** on the laptop GPU).
   - **Energy Efficiency Winner — `NVIDIA GeForce RTX 3080 Ti Laptop GPU` solo**: Delivered **1.12 tok/J** on `e2b` and **0.54 tok/J** on `e4b` (vs. **0.50 tok/J** and **0.28 tok/J** on the RTX 3090) — **1.9×–2.2× more tokens per Joule** due to its ~78–80 W sustained draw versus ~275–334 W on the RTX 3090.
3. **Fine-Grained Multi-GPU Tuning Discovery (`kv=f16` vs. `kv=q8_0`)**:
   - Comparing custom multi-GPU configs on `gemma4-uncensored:e4b-q8-mm` revealed that `OLLAMA_KV_CACHE_TYPE=q8_0` imposes a **19–25% decode speed penalty** on Gemma 4's hybrid attention kernels (**78.0 tok/s** vs. **95.8 tok/s** with `kv=f16`, a **+22.8% gain**) while saving only **125 MiB** of VRAM at 8,192 context (`7,709 MiB` vs. `7,834 MiB`).
   - Under large agentic contexts (`num_ctx = 24,576` over OpenAI `/v1/chat/completions`), `multi-gpu-balanced` genuinely split `e4b-q8-mm` **~51% / 49%** across both GPUs (`+4,111 MiB` on GPU 0, `+3,961 MiB` on GPU 1), achieving the **highest prefill throughput of all 3 configs (13,924.1 tok/s)** and **+59% faster decode** than the laptop GPU solo (**65.7** vs. **41.2 tok/s**), while trailing the solo RTX 3090 (**92.4 tok/s**) because cross-bus activation transfer + `q8_0` KV cache slows sequential layer decode when a model already fits comfortably inside 24 GiB VRAM.
4. **Startup & Cold-Load Visibility**:
   - Server boot (`server_startup_ms`) averaged **1.9–2.1 s** for single-GPU isolated instances and **3.1–3.3 s** for dual-GPU instances (probing two CUDA devices).
   - Cold disk-to-VRAM model loading (`cold_load_duration_ms`) cleanly distinguished first-time cold disk reads (**35.5 s** for `e2b`, **16.4 s** for `e4b`) from OS page-cache-warmed reloads (**5.9–7.2 s** for `e2b`, **7.1–12.0 s** for `e4b`) and warm steady-state requests (**1–133 ms**).
5. **Real-World Agentic Isolation Bug Caught & Fixed Live**:
   - Live OpenCode v1.18.34 testing uncovered that Node/Bun CLIs honor the inherited `$PWD` environment variable when `chdir()` alone is used, causing file writes to escape into the caller's working directory unless both `PWD` and `--dir <workspace>` are explicitly set. Fixing this in `bench-harness` achieved **100% isolated workspace creation** across all subsequent runs, confirmed by unit regression test + live runs.

---

## 2. Test System & Architecture

### 2.1 Hardware & Software Environment

| Component | Specification |
| --- | --- |
| **OS / Architecture** | Linux (`x86_64`) |
| **CPU / System RAM** | 12th Gen Intel Core i9-12900H (20 logical threads) / 64 GiB RAM |
| **GPU 0** | `NVIDIA GeForce RTX 3080 Ti Laptop GPU` (16,384 MiB VRAM, internal PCIe) |
| **GPU 1** | `NVIDIA GeForce RTX 3090` (24,576 MiB VRAM, secondary PCIe / eGPU link) |
| **Telemetry Backend** | Native Linux NVML (`linux-nvml`, 250 ms sampling interval, trapezoidal energy integration) |
| **Inference Engine** | Ollama (ephemeral isolated `ollama serve` per GPU profile via `<OLLAMA_MODELS>`) |
| **Models Tested** | `gemma4-uncensored:e2b-q8-mm` (4.6B, 6.02 GB, Q8_0, vision + tools + thinking)<br>`gemma4-uncensored:e4b-q8-mm` (7.5B, 9.12 GB, Q8_0, vision + tools + thinking) |
| **Harnesses Tested** | `direct` (native `/api/chat`), `opencode` (v1.18.34 headless CLI via `bench-proxy`), `zed-acp` (v1.18.34 ACP JSON-RPC stdio via `bench-proxy`) |

### 2.2 Auto-Derived Default GPU Configurations (`--gpu-preset default`)

From live NVML hardware discovery (VRAM capacity, laptop vs. desktop form factor, and VRAM ratio `16384 : 24576 = 0.40 : 0.60`), `llm-bench` automatically derived three isolated profiles:

| Profile Name | Mode | Selected GPUs | Local `main_gpu` | `split_mode` | `tensor_split` | `OLLAMA_SCHED_SPREAD` | `OLLAMA_KV_CACHE_TYPE` | `OLLAMA_GPU_OVERHEAD` | `OLLAMA_FLASH_ATTENTION` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gpu0-rtx-3080-ti-laptop` | `Single` | `[0]` | `0` | `none` | — | `0` (`false`) | `q8_0` | `512 MiB` | `1` (`true`) |
| `gpu1-rtx-3090` | `Single` | `[1]` | `0` | `none` | — | `0` (`false`) | `f16` | `256 MiB` | `1` (`true`) |
| `multi-gpu-balanced` | `Multi` | `[0, 1]` | `1` | `layer` | `0.40,0.60` | `1` (`true`) | `q8_0` | `256 MiB` | `1` (`true`) |

---

## 3. Suite 1: Long-Form Text & Coding One-Off Benchmarks

- **Methodology**: 1 warmup (`READY`, excluded from steady-state throughput/latency, used to capture cold `server_startup_ms` + `cold_load_duration_ms`) + 3 long-form prompts (`rust_ring_buffer`, `gpu_kv_cache_essay`, `rate_limiter_design`), `num_ctx = 8192`, `max_tokens = 1536`, `temperature = 0.0`, `cooldown_ms = 1500`.
- **Completion Rate**: **24 / 24 trials succeeded (100%)** — every measured prompt generated the full 1,536 tokens (reasoning + code/prose) across ~191–226 prompt tokens.

### 3.1 Aggregated Performance & Startup Matrix

| Model | GPU Profile | Decode (tok/s) | Prefill (tok/s) | E2E (tok/s) | TTFT Mean (ms) | ITL p95 (ms) | Cold Load (ms) | Server Boot (ms) | Peak Total VRAM (MiB) | Total Energy (J) | Efficiency (tok/J) | Non-Sel GPU ΔVRAM / Max Util |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `e2b-q8-mm` | `gpu1-rtx-3090` | **145.6** | 3,485.7 | 144.4 | 105 | 13.7 | 6,998 | 1,899 | 5,207 | 9,139.5 | 0.50 | **0.0 MiB / 0.0%** |
| `e2b-q8-mm` | `multi-gpu-balanced` | 108.2 | 3,724.5 | 107.7 | 100 | 15.5 | 7,225 | 3,076 | 5,183 | 10,905.3 | 0.42 | N/A (both selected) |
| `e2b-q8-mm` | `gpu0-rtx-3080-ti-laptop` | 94.5 | **4,003.5** | 94.2 | **92** | 17.5 | 35,528 *(cold disk)* | 2,046 | 5,097 | **4,121.1** | **1.12** | **0.0 MiB / 0.0%** |
| `e4b-q8-mm` | `gpu1-rtx-3090` | **97.0** | **2,655.3** | 95.8 | 233 | **10.7** | 10,694 | 2,003 | 7,833 | 16,303.3 | 0.28 | **0.0 MiB / 0.0%** |
| `e4b-q8-mm` | `multi-gpu-balanced` | 78.2 | 2,598.3 | 77.5 | **220** | 13.2 | 10,778 | 3,207 | 7,709 | 18,641.3 | 0.25 | N/A (both selected) |
| `e4b-q8-mm` | `gpu0-rtx-3080-ti-laptop` | 46.9 | 2,191.7 | 46.6 | 237 | 23.1 | 16,415 *(cold disk)* | **1,879** | 7,629 | **8,505.1** | **0.54** | **0.0 MiB / 0.0%** |

### 3.2 Per-GPU Telemetry & Isolation Verification (Measured Prompts)

| Model | Profile | GPU 0 (RTX 3080 Ti Laptop) Peak VRAM / Util / Mean Power | GPU 1 (RTX 3090) Peak VRAM / Util / Mean Power | Thermal / Throttle Observation |
| --- | --- | --- | --- | --- |
| `e2b-q8-mm` | `gpu0-rtx-3080-ti-laptop` | 4,639 MiB (`+4,099 MiB`) / 82–93% / 73.5–79.8 W | **458 MiB (`+0 MiB`) / 0% / 6.5–6.6 W** | Stable 92.5–97.3 tok/s |
| `e2b-q8-mm` | `gpu1-rtx-3090` | **540 MiB (`+0 MiB`) / 0% / 11.5–11.9 W** | 4,667 MiB (`+4,209 MiB`) / 88–90% / 264.7–279.8 W | Rock-solid 144.8–146.0 tok/s (6.9 ms median ITL) |
| `e2b-q8-mm` | `multi-gpu-balanced` | 540 MiB (`+0 MiB` steady; `+193 MiB` init) / 0% / 11.1 W | 4,643 MiB (`+4,185 MiB`) / 90–91% / 235.6–249.3 W | `main_gpu=1` kept weights on GPU 1; `q8_0` KV reduced decode to 108.2 tok/s |
| `e4b-q8-mm` | `gpu0-rtx-3080-ti-laptop` | 7,171 MiB (`+6,631 MiB`) / 95–97% / 78.1–80.0 W | **458 MiB (`+0 MiB`) / 0% / 6.6–6.7 W** | Laptop 80 W TGP throttle visible across prompts: 50.4 → 47.1 → 43.5 tok/s |
| `e4b-q8-mm` | `gpu1-rtx-3090` | **540 MiB (`+0 MiB`) / 0% / 11.4–12.0 W** | 7,293 MiB (`+6,835 MiB`) / 93% / 313.7–334.2 W | Zero thermal throttling: 96.8 → 97.0 → 97.1 tok/s |
| `e4b-q8-mm` | `multi-gpu-balanced` | 540 MiB (`+0 MiB` steady; `+193 MiB` init) / 0% / 11.1 W | 7,169 MiB (`+6,711 MiB`) / 92–93% / 294.3–308.0 W | Consistent 78.1–78.2 tok/s with `q8_0` KV |

---

## 4. Suite 2: Multimodal Image Understanding Benchmarks

- **Inputs**: Three high-resolution DSLR photographs supplied via runtime-only suite configuration (`<SAMPLE_IMAGES>/IMG_9088.jpg` 2048×1365, `<SAMPLE_IMAGES>/IMG_9121.jpg` 1365×2048, `<SAMPLE_IMAGES>/IMG_9129.jpg` 1365×2048), each encoding to ~1,198–1,215 total prompt+vision tokens in Gemma 4's native multimodal projector.
- **Completion Rate**: **24 / 24 trials succeeded (100%)**.

### 4.1 Aggregated Vision Profiling Matrix

| Model | GPU Profile | Decode (tok/s) | Prefill+Vision (tok/s) | E2E (tok/s) | TTFT Mean (ms) | ITL p95 (ms) | Cold Load (ms) | Server Boot (ms) | Peak Total VRAM (MiB) | Total Energy (J) | Efficiency (tok/J) | Non-Sel GPU ΔVRAM / Max Util |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `e2b-q8-mm` | `gpu1-rtx-3090` | **145.6** | **2,582.3** | 134.9 | **636** | **11.5** | 7,170 | 4,067 | 5,633 | 7,486.0 | 0.46 | **0.0 MiB / 0.0%** |
| `e2b-q8-mm` | `multi-gpu-balanced` | 107.5 | 2,527.6 | 101.6 | 647 | 16.1 | 7,213 | 3,208 | 5,607 | 9,060.1 | 0.38 | N/A |
| `e2b-q8-mm` | `gpu0-rtx-3080-ti-laptop` | 94.0 | 482.0* | 77.3 | 2,666* | 18.2 | **5,911** | 2,070 | 5,523 | **3,507.8** | **0.98** | **0.0 MiB / 0.0%** |
| `e4b-q8-mm` | `gpu1-rtx-3090` | **95.1** | **2,100.1** | 88.1 | 869 | **12.2** | 11,975 | 3,081 | 8,245 | 11,569.8 | 0.26 | **0.0 MiB / 0.0%** |
| `e4b-q8-mm` | `multi-gpu-balanced` | 77.4 | 2,052.9 | 73.0 | **848** | 20.9 | 11,046 | 3,209 | 8,121 | 13,356.1 | 0.23 | N/A |
| `e4b-q8-mm` | `gpu0-rtx-3080-ti-laptop` | 45.7 | 1,277.3 | 43.3 | 1,250 | 24.2 | 7,114 | **1,923** | 8,045 | **5,937.2** | **0.50** | **0.0 MiB / 0.0%** |

*\*Note on first-image projector initialization*: On `e2b-q8-mm` (`gpu0`), the first vision prompt after the text-only warmup allocated **+422 MiB** VRAM (`4,643 → 5,065 MiB`) and took **6,278 ms** TTFT (197.2 tok/s prefill) to initialize the vision projector CUDA graph; Vision Prompts 2 & 3 immediately dropped to **847 ms** and **874 ms** TTFT (**1,741.7** and **1,711.9 tok/s** prefill). Both models required **+418–424 MiB** of extra VRAM when processing high-resolution images compared to text-only runs.

### 4.2 Visual Understanding Accuracy Audit (Verified Against Ground-Truth Photographs)

| Image & Ground Truth | `gemma4-uncensored:e2b-q8-mm` (4.6B) | `gemma4-uncensored:e4b-q8-mm` (7.5B) |
| --- | --- | --- |
| **`IMG_9088.jpg`** — Woman in sage/white Hanfu seated on wooden bench by window overlooking water/greenery; table holds dark blue hat, black tripod/gimbal, hardcover book, white tea set on tray, woven tissue box, glasses, white gooseneck kettle, water bottles, glass vase with branch. | **Strong**: Accurately described subject attire, expression, golden window lighting, and listed 7 table items (hat, black device, books, teacups, teapot, glass vase with plant, water bottles, white kettle). Missed woven tissue box & eyeglasses; described tripod as "compact camera". | **Superior**: Caught the subtle golden hair clip, floral bodice print, wooden sofa, water/pond visible through window, and rule-of-thirds framing. Listed dark blue hat, reddish-brown book, teacup/saucer, wooden tray with teapot & 2 cups, potted plant in vase, electric kettle, and 2 water bottles. |
| **`IMG_9121.jpg`** — Woman in Hanfu with floral hairpiece seen from behind on stone steps beside Jiangnan water-town canal holding an oiled-paper parasol under an overarching leafy tree. | **Strong**: Accurately captured overarching green tree canopy, whitewashed dark-tiled East Asian buildings, mirror-like canal reflections, Hanfu, and parasol. | **Superior**: Richer architectural & reflection fidelity (deep olive-green water reflections, wooden window frames, bright contrast of white parasol, clean alt-text & 5 accurate tags). |
| **`IMG_9129.jpg`** — Portrait beneath willow branches in front of stone balustrade, canal, traditional tiled wooden buildings with red lanterns; subject holds translucent round silk fan (`tuanshan`) with pink peony. | **Good (1 minor misclassification)**: Valid JSON schema, accurate attire, floral dark headpiece, stone balustrade, canal, and pink flower artwork — misidentified the round translucent silk fan as `"a circular painting or plate"`. | **Superior**: Valid JSON schema, identified `"Small, circular, translucent plate or fan"`, recognized the pink **peony**, weeping willow foliage, traditional Chinese architecture, stone balustrade, and background **red lanterns**. |

---

## 5. Suite 3: Multi-Step Agentic Coding Projects (OpenCode & Zed ACP)

Both projects ran through `bench-proxy` with `OLLAMA_CONTEXT_LENGTH=24576` and `max_tokens=4096` inside strictly isolated per-trial workspaces, generating multi-file zero-dependency HTML/CSS/JS applications verifiable directly in any browser.

### 5.1 Suite 3A — Project 1: Interactive Solar System Canvas Simulator (`opencode` v1.18.34, `gemma4-uncensored:e4b-q8-mm`)

| GPU Profile | Status | Wall Time (s) | Turns / Tools | Prompt + Completion Tokens | Decode (tok/s) | Prefill (tok/s) | TTFT Turn 1 (ms)* | ITL p95 (ms) | Peak Total VRAM (MiB) | Energy (J) / tok/J | Per-GPU Active Split & Isolation |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gpu1-rtx-3090` | **Succeeded** | **99.6** | 6 / 4 | 52,285 + 7,583 | **92.4** | 12,348.8 | 11,223 | **21.7** | 8,123 | 31,363.3 J / 0.24 | G0: **`+0 MiB`, 0% util**; G1: `+7,125 MiB`, 90% mean util, 302.1 W |
| `multi-gpu-balanced` | **Succeeded** | 119.1 | 6 / 4 | 51,547 + 6,948 | 65.7 | **13,924.1** | **7,731** | 30.4 | 9,071 | 34,949.8 J / 0.20 | **G0: `+4,111 MiB` (41% mean / 82% peak, 71.3 W) + G1: `+3,961 MiB` (61% mean / 100% peak, 222.0 W)** |
| `gpu0-rtx-3080-ti-laptop` | **Succeeded** | 196.3 | 6 / 4 | 52,243 + 7,432 | 41.2 | 4,771.1 | 8,093 | 49.8 | 7,835 | **16,485.0 J / 0.45** | G0: `+6,837 MiB`, 93% mean util, 77.2 W; G1: **`+0 MiB`, 0% util** |

*\*Note*: OpenAI `/v1/chat/completions` omits Ollama's native `load_duration`, so Turn 1 TTFT includes cold model weight loading (~7.7–11.2 s) plus initial ~7.2k-token OpenCode system+tools prefill. Subsequent turns reused KV prefix cache cleanly.

- **Workspace & Visual Verification (Headless Chrome @ 1280×800 + `node --check app.js`)**:
  - **All 3 runs** created all 3 expected files (`index.html`, `style.css`, `app.js`, **16.5–18.5 KB** total) strictly inside `<BENCH_DATA>/runs/<run_id>/<target>/01_project-solar-system/workspace`, executed `node --check app.js` via OpenCode's bash tool, and exited with `0` syntax errors.
  - **`multi-gpu-balanced` build** produced the strongest visual result on naked-eye inspection: glowing central Sun, all 8 named planets visibly separated on distinct orbits (`Mercury` through `Neptune`) with live animated motion trails, glassmorphic `Planet Details` HUD card (`Name`, `Radius`, `Period`, `Fact`), and bottom control bar (`Pause`, `Orbital Speed 1x` slider, `Orbits` & `Labels` toggles, `Reset`).
  - **`gpu1-rtx-3090` build** rendered a crisp twinkling starfield, glowing Sun, Saturn's elliptical ring, and sleek purple bottom HUD controls, though orbital radii were scaled tightly around the Sun.
  - **`gpu0-rtx-3080-ti-laptop` build** rendered a starfield and crisp blue orbital rings, though oversized planet radii overlapped at center.

### 5.2 Suite 3B — Project 2: Interactive Pomodoro Focus Timer & Task Board (`zed-acp` via `opencode acp`, `gemma4-uncensored:e2b-q8-mm`)

| GPU Profile | Status | Wall Time (s) | Turns / Tools | Prompt + Completion Tokens | Decode (tok/s) | Prefill (tok/s) | TTFT Turn 1 (ms) | ITL p95 (ms) | Peak Total VRAM (MiB) | Energy (J) / tok/J | Per-GPU Active Split & Isolation |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gpu1-rtx-3090` | **Succeeded** | **58.7** | 6 / 4 | 49,155 + 6,471 | **139.6** | **19,599.3** | 7,887 | **14.4** | 5,343 | 16,015.1 J / 0.40 | G0: **`+0 MiB`**, 0.1% mean / 5% transient desktop; G1: `+4,345 MiB`, 82% util, 259.0 W |
| `gpu0-rtx-3080-ti-laptop` | **Succeeded** *(partial files)* | 80.4 | 4 / 2 | 26,265 + 5,893 | 82.6 | 10,152.7 | **5,123** | 37.6 | 5,197 | **6,634.3 J / 0.89** | G0: `+4,199 MiB`, 86% util, 75.5 W; G1: **`+0 MiB`, 0% util** |
| `multi-gpu-balanced` | **Timeout (360s)** | 365.1 | 3 / 2 | 16,254 + 3,555 | 12.2 | 8,632.0 | 6,005 | 122.3 | 6,727 | 62,958.7 J / 0.06 | G0: `+2,659 MiB` (8% mean util) + G1: `+3,069 MiB` (90% mean util) |

- **Workspace & Visual Verification**:
  - **`gpu1-rtx-3090` build**: Completed all 3 files (`index.html`, `style.css`, `app.js`, **13.3 KB**, `node --check app.js` passed) in **58.7 s**. Visual verification confirmed a clean dark-mode card UI with coral-highlighted `Focus (25:00)` / `Short Break (05:00)` / `Long Break (15:00)` tabs, SVG circular ring, `25:00` countdown, `Start` / `Reset` controls, and interactive `Task Board` input + `Add` button (minor CSS polish note: countdown text rendered below rather than centered inside the SVG ring).
  - **`gpu0-rtx-3080-ti-laptop` build**: The 4.6B model exited cleanly after writing `index.html` and `style.css` (6.8 KB), omitting `app.js` — illustrating why smaller 4.6B models exhibit higher multi-step completion variance than 7.5B `e4b` (which achieved 3/3 full 3-file completions in Suite 3A).
  - **`multi-gpu-balanced` timeout diagnostics**: Spreading `e2b-q8-mm` at 24k context across GPU 0 (`+2,659 MiB`, 8% util) and GPU 1 (`+3,069 MiB`, 90% util) caused severe cross-bus pipeline stalls (decode dropped to **12.2 tok/s**, ITL p95 **122.3 ms**) on Turn 3. `llm-bench` enforced the 360 s timeout cleanly, terminated the ACP & isolated Ollama process groups without leaking VRAM or zombie processes, and recorded full diagnostic telemetry.

---

## 6. Suite 4: Fine-Grained Multi-GPU Tuning Verification

To validate fine-grained `--gpu-config` parameter sweeps on `gemma4-uncensored:e4b-q8-mm` (`num_ctx = 8192`, `max_tokens = 1024`, `warmup = 1`), we compared three explicit multi-GPU profiles:

| Custom `--gpu-config` Profile | `spread` | `kv` | `overhead` | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | ITL p95 (ms) | Cold Load (ms) | Server Boot (ms) | Peak Total VRAM (MiB) | Energy (J) / tok/J |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dual-spread-f16kv` | `true` | **`f16`** | `512 MiB` | **95.8** | 3,110.1 | 270 | **11.1** | 11,002 | 3,207 | 7,834 | **3,779.8 J / 0.27** |
| `dual-nospread-q8kv` | `false` | `q8_0` | `256 MiB` | 78.2 | **3,255.4** | 261 | 13.1 | **10,752** | 3,207 | **7,709** | 3,984.3 J / 0.26 |
| `dual-spread-q8kv` | `true` | `q8_0` | `256 MiB` | 78.0 | 3,233.0 | **250** | 13.3 | 10,784 | 3,263 | **7,709** | 4,001.1 J / 0.26 |

### Key Tuning Takeaway

- Switching from `kv=q8_0` to `kv=f16` delivered **+22.8% faster decode** (**95.8** vs. **78.0 tok/s**), **-16.5% lower ITL p95** (**11.1** vs. **13.3 ms**), and **-5.5% lower total energy** (**3,780 J** vs. **4,001 J**) for only **+125 MiB** VRAM (`7,834` vs. `7,709 MiB`).
- Because both `e2b` (6.0 GB) and `e4b` (9.1 GB) fit entirely within a single GPU's VRAM (16 GiB or 24 GiB), **single-GPU `gpu1-rtx-3090` with `kv=f16`** is optimal for interactive latency & agentic coding, **`gpu0-rtx-3080-ti-laptop`** is optimal for power-constrained / quiet operation (**~2× better tok/J**), and **multi-GPU splitting (`0,1;spread=true`)** should be reserved for large models (≥20 GB, e.g., 27B–30B Q4/Q8) or massive context windows that exceed a single card's VRAM.

---

## 7. Verification Summary & Privacy Audit

- **Unit Tests**: **41 / 41 workspace unit tests passing** across all 8 crates (including new tests for GPU profile auto-generation, `parse_spec`, UUID-preferred `isolation_env`, `local_main_gpu` mapping, `apply_gpu_isolation_audit`, cold-load warmup preservation, legacy SQLite schema migration, `manifests-v2` + `mmproj` resolution, base64 multimodal payloads for Ollama & OpenAI, ACP `session/request_permission` auto-approval, and `$PWD` harness workspace isolation).
- **Static Analysis**: `cargo clippy --workspace --all-targets -- -W clippy::all -D warnings` passed with **0 warnings**.
- **Process & VRAM Hygiene**: Verified zero leaked ephemeral `ollama serve` or harness child processes after all 60 live trials.
- **Privacy Sanitization**: Verified zero local filesystem paths, zero usernames, and zero personal directory references in this report and across all tracked repository source, config, and documentation files.
