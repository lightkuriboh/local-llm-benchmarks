# Implementation Plan & Feature Tracker

> **Project**: `llm-bench` — Cross-Platform Rust Local LLM & Agentic Harness Benchmark Suite
> **Platform Priority**: **P0** Linux (Ubuntu 24.04+ first) → **P1** macOS (Apple Silicon) → **P3** Windows 11
> **Last Updated**: 2026-12-07

---

## Status Legend

| Badge | Meaning |
| :---: | :--- |
| ✅ | **Implemented & Live-Verified** — built, tested, and validated end-to-end on real hardware/engines |
| 🟡 | **Implemented / Scaffolded (Pending Live E2E)** — code compiles & unit-tested, needs live verification against real external binaries/OS |
| ⬜ | **Pending (Planned)** — committed to P0 polish, P1, or P3 roadmap; not yet implemented |
| 💡 | **Recommended (Future Backlog)** — high-value enhancements recommended after P1/P3 core milestones |

---

## 1. At-a-Glance Status Dashboard

| Domain | ✅ Done & Live-Verified | 🟡 Coded / Pending E2E | ⬜ Pending (Roadmap) | 💡 Recommended Future |
| :--- | :--- | :--- | :--- | :--- |
| **Core & Storage** | Workspace, SQLite WAL, metrics math, weighted aggregation, CSV/JSON export, isolated workspaces | — | GUI run delete, TOML suite/recipe import-export UI, skill file picker | Parquet export, multi-run A/B statistical diff, CoW/git-worktree workspaces |
| **Hardware Telemetry** | Linux multi-GPU NVML (VRAM, SM/Mem util, power W, temp, clocks), CPU/RAM/swap, Joules & `tok/J` | `nvidia-smi` fallback, AMD DRM sysfs, Windows NVML | macOS Unified Memory + `IOReport`/Metal (P1), Windows DXGI/PDH (P3) | Thermal soak / clock-decay drift tracker, PCIe/NVLink bandwidth monitoring |
| **Inference Engines** | **Ollama (P0)** (discovery, streaming, VRAM flush), **`llama.cpp` (P0)** (`llama-server`, recipes, Ollama GGUF blob auto-discovery) | **vLLM (P1)** lifecycle/client, **MLX (P1 macOS)** scaffold | vLLM Prometheus `/metrics` & live CUDA E2E, MLX live Apple Silicon E2E, `llama-server` `/metrics` scrape, Ollama `/api/show` metadata | Context-length scaling sweep (`1k→128k`), concurrency/batching (`-np N`), recipe grid-search auto-tuner, SGLang / LM Studio / ExLlamaV3 |
| **Proxy & Harnesses** | **Direct** baseline, `bench-proxy` SSE/NDJSON timing interception (unit + mock SSE verified) | **OpenCode (P0)**, **Zed ACP (P0)**, **Zed Workspace (P0)**, **P1 presets** (Aider, Kilo, Cline, Goose, Codex, Claude Code, Custom) | Live E2E runs with OpenCode & Zed ACP via `bench-proxy`, GUI harness editor, live E2E of P1 harnesses, Windows Job Objects & PS quoting | Built-in coding repo eval suites (`seed_dir`), automated `pass@k` test-runner hooks, LLM-as-a-judge quality rubrics |
| **MCP Capability** | **MCP Server** (`llm-bench mcp-serve` stdio JSON-RPC 2.0: 9 tools, 3 resources) | **MCP Client** (stdio tool caller & harness config injection) | Live E2E test of `McpClient` tool-calling loop, Streamable HTTP MCP transport | Curated MCP tool-calling accuracy & latency benchmark suite |
| **Desktop GUI & CLI** | Pure-Rust `eframe`/`egui` 5-tab GUI (Wayland/X11 verified), CLI (`gui/run/models/hw/runs/show/export/mcp-serve`) | — | Column sorting/filtering in Results, multi-run overlay charts, `.deb`/AppImage (P0), `.app`/`.dmg` (P1), `.msi`/WinGet (P3) | Shareable HTML/Markdown reports, remote GPU worker mode, CI regression gate |

---

## 2. ✅ Already Implemented (Current Baseline)

### 2.1 Core Data Layer, Metrics & Isolation (`crates/bench-core`)
- [x] ✅ **Cargo Workspace** (8 modular crates, zero compiler warnings, 25 MB self-contained release binary)
- [x] ✅ **Domain Models** (`models.rs`): `BenchmarkRun`, `ModelTarget`, `OllamaRecipe`, `LlamaCppRecipe`, `VllmRecipe`, `MlxRecipe`, `SamplingParams`, `PromptItem`, `PromptSuite`, `HarnessConfig`, `McpServerConfig`, `TrialResult`, `TrialMetrics`, `AggregatedMetrics`, `TelemetrySample`, `TelemetrySummary`
- [x] ✅ **Metrics & Aggregation Engine** (`metrics.rs`, unit-tested):
  - Monotonic `Instant` timing: `load_duration_ms`, `ttft_ms`, `prefill_duration_ms`, `decode_duration_ms`, `e2e_duration_ms`, `harness_overhead_ms`, `mcp_tool_duration_ms`, `tpot_ms`
  - Streaming jitter: `itl_mean_ms`, `itl_p50_ms`, `itl_p95_ms`, `itl_p99_ms`, `itl_stddev_ms`
  - Throughput: uncached `prefill_tps`, `gross_prefill_tps`, `decode_tps`, `e2e_tps`
  - Token provenance: `EngineExact` / `ProxyExact` / `EstimatedHeuristic`, `cached_prompt_tokens`, `kv_cache_hit_ratio`, inline `<think>` / `reasoning` extraction
  - Hardware efficiency: trapezoidal GPU energy (`total_energy_joules`), `tokens_per_joule`, `joules_per_1k_tokens`, `tokens_per_watt`, `tokens_per_gb_vram`
  - Aggregated suite stats across prompts: token-weighted decode/prefill/E2E TPS + mean/p50/p95/min/max/stddev + pass rate
- [x] ✅ **SQLite Persistence** (`storage.rs`, WAL mode, bundled SQLite, integration-tested): persists runs, trials, per-trial hardware time-series samples, saved recipes/harnesses/MCP servers, plus flat **CSV** and nested **JSON** exporters
- [x] ✅ **Workspace Isolation & System Prompt Engine** (`workspace.rs`, integration-tested):
  - Template renderer (`{{workspace_dir}}`, `{{output_dir}}`, `{{model}}`, `{{config}}`, `{{prompt_id}}`, `{{run_id}}`) + skill file composition + SHA-256 prompt fingerprint
  - Deterministic folder isolation (`runs/<run_id>/<engine>__<model>__<config>__<harness>/<idx>_<prompt>/workspace/`)
  - Pre/post workspace file-hash scanner (`files_created`, `files_modified`, `total_bytes_written`)
  - Cross-platform folder launcher (`xdg-open` Linux, `open` macOS, `explorer` Windows)

### 2.2 Hardware Telemetry (`crates/bench-telemetry`)
- [x] ✅ **Linux NVIDIA NVML** (`linux.rs`): dynamically loads `libnvidia-ml.so.1`, verified live on multi-GPU rig (RTX 3080 Ti Laptop + RTX 3090) capturing VRAM, SM util%, mem-controller util%, watts, °C, and clocks at configurable interval (default 250 ms)
- [x] ✅ **Host System Telemetry** (`lib.rs`): CPU util%, RAM used/total/delta, and Swap via `sysinfo`
- [x] 🟡 **Linux Fallbacks** (`linux.rs`): `nvidia-smi` CSV fallback and AMD ROCm `/sys/class/drm/card*/device/` sysfs reader implemented (pending validation on AMD/no-NVML host)
- [x] 🟡 **Windows NVML Backend** (`windows.rs`): implemented behind `#[cfg(target_os = "windows")]` (pending Windows build/test)

### 2.3 Inference Engines (`crates/bench-engines`)
- [x] ✅ **Ollama Engine — P0** (`ollama.rs`): live-verified discovery (`/api/tags`), loopback `.no_proxy()` client, streaming `/api/chat` NDJSON metrics, sequential VRAM flush (`keep_alive: 0` + `/api/ps` verification), and local Ollama GGUF manifest-to-blob resolver
- [x] ✅ **`llama.cpp` Engine — P0** (`llamacpp.rs`, `openai.rs`): live-verified `llama-server` auto-detection, CUDA `LD_LIBRARY_PATH` preservation, full recipe flags (`-ngl`, `-c`, `-b`, `-ub`, `-fa`, `-ctk`, `-ctv`, `--split-mode`, `-ts`, `-t`, `-tb`, `--load-mode`, `--jinja`, `--no-warmup`, `-md`, `--metrics`, `--slots`, `extra_args`), `ollama://<tag>` GGUF loading, `/health` polling, SSE `timings`/`usage` extraction, and deterministic teardown
- [x] 🟡 **vLLM Engine — P1** (`vllm.rs`): recipe schema + `vllm serve` launcher + existing-server connector + OpenAI SSE client coded (pending live CUDA/ROCm validation)
- [x] 🟡 **MLX Engine — P1 macOS only** (`mlx.rs`): recipe schema + `mlx_lm.server` launcher + compile/runtime macOS guard coded (pending Apple Silicon validation)

### 2.4 Local Telemetry Reverse Proxy & Harnesses (`crates/bench-proxy`, `crates/bench-harness`)
- [x] ✅ **Telemetry Intercepting Proxy** (`bench-proxy/src/lib.rs`, async integration-tested): ephemeral `127.0.0.1:<port>` Axum proxy supporting OpenAI + Ollama routes, auto-injecting `stream_options.include_usage` & `timings_per_token`, zero-buffering chunk passthrough, multi-turn accumulation, and `proxy_trace.jsonl` logging
- [x] ✅ **Direct Harness — P0**: live-verified baseline runner against Ollama and `llama.cpp`
- [x] 🟡 **OpenCode Harness — P0** (`bench-harness/src/lib.rs`): auto-detects binary, generates isolated `.opencode.json` pointed at `bench-proxy` + MCP servers, invokes `opencode -c <workspace> -p <prompt> -f json -q` (pending live E2E test)
- [x] 🟡 **Zed ACP & Zed Workspace — P0** (`bench-harness/src/lib.rs`): discovers Zed's external ACP agent registry (`~/.local/share/zed/external_agents/registry/`), implements headless ACP stdio JSON-RPC (`initialize` → `session/new` → `session/prompt`), and generates `.zed/settings.json` + `BENCHMARK_PROMPT.md` for interactive Zed runs (pending live E2E test)
- [x] 🟡 **P1 Harness Presets**: pre-configured command/env templates for `aider`, `kilo`, `cline`, `goose`, `codex`, `claude-code`, plus extensible custom CLI template with placeholder substitution

### 2.5 MCP Server & Client (`crates/bench-mcp`, `crates/bench-runner/src/mcp_backend.rs`)
- [x] ✅ **Built-in MCP Server (`llm-bench mcp-serve`)**: live-verified stdio JSON-RPC 2.0 (`2024-11-05` / `2025-03-26`) exposing 9 tools (`list_models`, `get_hardware_status`, `list_recipes`, `list_harnesses`, `run_benchmark`, `list_runs`, `get_run_metrics`, `compare_runs`, `inspect_output`) and 3 resources (`bench://hardware`, `bench://runs`, `bench://recipes`)
- [x] 🟡 **Built-in MCP Client (`bench-mcp/src/client.rs`)**: pure-Rust stdio JSON-RPC client (`initialize` → `tools/list` → `tools/call`) wired into `Direct` multi-turn tool loop and external harness config injection (pending live E2E tool-call test)

### 2.6 Native Desktop App, CLI & Documentation (`crates/bench-app`, `docs/`, `configs/`)
- [x] ✅ **Native Rust Desktop GUI** (`eframe`/`egui`): verified launch on Linux Wayland/X11; includes all 5 tabs (Benchmark Runner, Results & Analytics with `egui_plot` bar & telemetry timeline charts, Output Inspector with workspace file viewer & OS folder opener, Recipes/Harnesses/MCP Config, Live Multi-GPU Hardware Monitor)
- [x] ✅ **CLI Subcommands**: `gui`, `run`, `models`, `hw`, `runs`, `show`, `export`, `mcp-serve`
- [x] ✅ **Design Docs & Example Configs**: Architecture/ADRs, Metrics deep dive, Harnesses/MCP design, Linux/macOS/Windows platform docs, and starter TOML configs

---

## 3. 🚧 Pending — Active P0 Polish & Verification (Linux / Ubuntu)

These items complete the P0 Linux experience to production polish before moving to P1:

| ID | Task | Target Files | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| **P0-1** | **Live E2E Test of OpenCode & Zed ACP via `bench-proxy`** | `crates/bench-harness/src/lib.rs`, `crates/bench-proxy/src/lib.rs` | Run a real local coding prompt via `--harness opencode` and `--harness zed-acp`, verifying `proxy_trace.jsonl` captures multi-turn prefill/decode metrics and created files appear in `workspace/` |
| **P0-2** | **Live E2E Test of `McpClient` Direct Tool-Calling Loop** | `crates/bench-mcp/src/client.rs`, `crates/bench-runner/src/lib.rs` | Connect a lightweight test stdio MCP server (or self-test `llm-bench mcp-serve`), verify `tool_calls_count > 0` and `mcp_tool_duration_ms` separated from LLM decode time |
| **P0-3** | **GUI Harness, Suite & Skill File Management** | `crates/bench-app/src/ui/{runner_tab.rs,config_tab.rs}` | Add UI forms to create/edit custom harnesses, import/export `PromptSuite` & `ModelTarget` TOML files, attach skill `.md` files, and delete historical runs in Results tab |
| **P0-4** | **Results Table Sorting, Filtering & Multi-Run Comparison** | `crates/bench-app/src/ui/results_tab.rs` | Clickable column header sorting (decode TPS, prefill TPS, TTFT, VRAM, tok/J), search/filter by model/engine/harness, and side-by-side comparison across two saved `run_id`s |
| **P0-5** | **Enriched Engine Metadata Scraping** | `crates/bench-engines/src/{ollama.rs,llamacpp.rs}` | Query Ollama `POST /api/show` (record architecture/quant/template) and scrape `llama-server` `/metrics` Prometheus endpoint (KV cache utilization %, slot stats) into `metadata.json` |
| **P0-6** | **Warmup Context Parity Fix** | `crates/bench-runner/src/lib.rs` | Ensure Ollama warmup uses the same `num_ctx` & system prompt length profile as measured prompts so prompt #1 never pays a cold KV-cache reallocation penalty (observed during initial Ollama trial!) |
| **P0-7** | **Linux Packaging & GitHub Actions CI** | `.github/workflows/ci.yml`, `packaging/linux/` | Automated `cargo test`, `cargo clippy`, release builds, and `.deb` (`cargo-deb`) / portable `AppImage` artifacts for Ubuntu 24.04+ |

---

## 4. 🚧 Pending — Phase 1 (P1): macOS (Apple Silicon) + vLLM + MLX + P1 Harnesses

Detailed platform design: [PLATFORM_MACOS.md](./PLATFORM_MACOS.md).

### Track 1A — macOS Platform Parity & MLX
- [ ] ⬜ **P1-1 Apple Silicon Hardware Telemetry (`crates/bench-telemetry/src/macos.rs`)**:
  - SoC model & GPU core count via `sysctl` / IOKit (`AGXAccelerator`)
  - Unified Memory metrics (`hw.memsize`, `MTLDevice.recommendedMaxWorkingSetSize`, Mach `host_statistics64` wired/active/compressed)
  - Privilege-free GPU/ANE/CPU power (Watts) & GPU util% via `IOReport` (with optional `powermetrics` fallback) feeding the existing trapezoidal Joules & `tok/J` integrator
- [ ] ⬜ **P1-2 MLX Engine Validation (`crates/bench-engines/src/mlx.rs`, macOS only)**:
  - Auto-discover `mlx_lm.server` (Homebrew, `uv`, `pyenv`, venv)
  - Validate `--kv-bits`, `--kv-group-size`, `--max-kv-size`, `--adapter-path`, and OpenAI streaming timings + clean memory release on server teardown
- [ ] ⬜ **P1-3 macOS GUI & Packaging**:
  - Verify Retina HiDPI rendering, Homebrew path detection (`/opt/homebrew/bin`), `open <path>` folder launcher
  - Build `.app` bundle + `.dmg` + GitHub Actions `macos-14` CI job

### Track 1B — vLLM Engine Full Validation (Linux CUDA / ROCm)
- [ ] ⬜ **P1-4 vLLM Lifecycle & `/metrics` Integration (`crates/bench-engines/src/vllm.rs`)**:
  - Live-verify `vllm serve` startup/teardown, CUDA memory release, tensor parallelism (`--tensor-parallel-size`), `--kv-cache-dtype`, and `--enable-prefix-caching`
  - Scrape vLLM Prometheus `/metrics` (`vllm:gpu_cache_usage_perc`, `vllm:time_to_first_token_seconds`, prefix cache hit rate)

### Track 1C — P1 Harnesses & Streamable HTTP MCP
- [ ] ⬜ **P1-5 Validate P1 Agentic Harnesses End-to-End**:
  - Live verification through `bench-proxy` for **Aider**, **Kilo Code CLI**, **Cline CLI**, **Goose**, **Codex CLI**, and **Claude Code**
- [ ] ⬜ **P1-6 Streamable HTTP MCP Transport (`crates/bench-mcp`)**:
  - Add optional HTTP/SSE MCP server mode (`llm-bench mcp-serve --http 127.0.0.1:7331`) alongside stdio for remote/browser MCP clients

---

## 5. 🚧 Pending — Phase 3 (P3): Windows 11 Support

Detailed platform design: [PLATFORM_WINDOWS.md](./PLATFORM_WINDOWS.md).

- [ ] ⬜ **P3-1 Windows Telemetry Completion (`crates/bench-telemetry/src/windows.rs`)**:
  - Validate `nvml.dll` loading on Windows NVIDIA drivers
  - Add DXGI (`IDXGIAdapter3::QueryVideoMemoryInfo`) + PDH GPU Engine counters for AMD/Intel GPUs
- [ ] ⬜ **P3-2 Process & Path Hardening**:
  - Wrap spawned `llama-server.exe` and external harness processes in Win32 Job Objects (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) to prevent orphaned GPU allocations on crash
  - Verify `.exe` discovery, PowerShell/CMD quoting, `explorer.exe` folder opening, and short slug paths under Windows `MAX_PATH`
- [ ] ⬜ **P3-3 Windows Packaging & CI**:
  - `cargo-wix` / NSIS `.msi` installer, WinGet manifest, and GitHub Actions `windows-latest` CI
  - Optional WSL2 bridge adapter for running Linux `vLLM` from Windows UI

---

## 6. 💡 Recommended for Future (High-Value Backlog)

Features not required for P0/P1/P3 baseline parity, but **strongly recommended** to make `llm-bench` a best-in-class local LLM engineering tool:

### Tier A — High Impact / Highest Engineering Value
1. **💡 Automated Quality Verifier Hooks (`pass@k` + Speed × Quality Pareto Chart)**
   - *What*: Attach an optional verification command per prompt (e.g., `cargo test`, `pytest`, `tsc --noEmit`, or JSON schema validator) that runs automatically inside each trial's isolated `workspace/` after the model/harness finishes.
   - *Why*: Fast garbage isn't useful! Plotting **Correctness (`pass@1`) vs. Decode `tok/s` vs. `tok/J`** lets you spot the exact quantization (e.g. `IQ2_M` vs `Q4_K_M` vs `Q8_0`) where quality drops off a cliff.
2. **💡 Context-Length Scaling Sweep (`1k → 4k → 16k → 32k → 64k → 128k`)**
   - *What*: A dedicated benchmark mode that pads a controlled prompt to target token lengths and plots **Prefill `tok/s`, Decode `tok/s`, TTFT, and VRAM vs. Context Length**.
   - *Why*: Local models that run at 100 tok/s at 2k context often collapse to 12 tok/s or OOM at 32k context; this sweep exposes KV-cache scaling (`f16` vs `q8_0` vs `q4_0` KV) immediately.
3. **💡 Multi-Run Regression Diff & Statistical Significance**
   - *What*: Select any two runs (e.g., before vs. after upgrading `llama.cpp`, CUDA driver, or model quant) and compute Δ% deltas with Welch's t-test / confidence intervals across repeated iterations.
   - *Why*: Separates real speedups from thermal or OS noise.
4. **💡 `llama.cpp` Recipe Grid-Search / Auto-Tuner**
   - *What*: Define parameter ranges (e.g. `-fa [on,off]` × `-ctk/-ctv [f16,q8_0,q4_0]` × `-ub [256,512,1024]` × `--tensor-split [0.35,0.65 | 0.4,0.6]`) and let `llm-bench` sweep them sequentially to find the Pareto-optimal recipe for your exact multi-GPU hardware.
   - *Why*: Eliminates manual trial-and-error when tuning 20B–70B models across asymmetric GPUs (like RTX 3080 Ti 16 GB + RTX 3090 24 GB).

### Tier B — Deeper Hardware & Throughput Science
5. **💡 Concurrency & Continuous-Batching Benchmarks (`N = 1, 2, 4, 8` parallel requests)**
   - *What*: Test multi-slot serving throughput (`llama-server -np N` and `vLLM`) alongside single-user latency to measure total aggregate `tok/s` vs. per-user ITL degradation.
6. **💡 Thermal Soak & Clock-Decay Stress Mode**
   - *What*: Sustained 10–30 minute continuous generation loop tracking die temperature, GPU boost clock decay, and `tok/s` drift over time.
   - *Why*: Critical for laptop GPUs and eGPU enclosures that throttle 20–40% after 3 minutes of sustained inference.
7. **💡 Speculative Decoding & MTP Bench Helper**
   - *What*: Parse `llama-server` draft acceptance rate (`draft_accepted / draft_total`) and measure net speedup of `-md <draft.gguf>` or MTP models (`-mtp`).
8. **💡 Additional Local Engines**
   - *What*: First-class adapters for **SGLang**, **LM Studio (`lms`)**, **ExLlamaV2/V3**, **ik_llama.cpp**, and **TensorRT-LLM**.

### Tier C — Agentic Evaluation, Reporting & Ecosystem
9. **💡 Built-in Curated Coding & MCP Eval Suites**
   - *What*: Ship ready-to-run mini repositories (`seed_dir` for Rust, Python, TypeScript bug-fixes & refactors) plus a deterministic **MCP Tool-Calling Benchmark** (measures schema adherence, tool selection accuracy, and multi-step completion).
10. **💡 LLM-as-a-Judge Rubric Scoring**
    - *What*: Optionally score saved `response.md` / `workspace/` diffs using a designated local or API judge model with structured 1–5 rubrics (correctness, completeness, code quality).
11. **💡 One-Click Shareable Reports & Analytics Export**
    - *What*: Export a self-contained **Markdown** or **HTML** report (summary tables, SVG charts, exact hardware fingerprint, and `llama-server` CLI recipes) for GitHub/team sharing, plus **Apache Parquet** export for DuckDB/Polars.
12. **💡 Git Worktree / Copy-on-Write (`reflink`) Workspace Cloning**
    - *What*: Replace recursive file copies with instant `git worktree` or filesystem CoW clones (`FICLONE` on Linux Btrfs/XFS, `clonefile` on macOS APFS) when benchmarking harnesses on large starter repositories.
13. **💡 Remote Worker Mode (Laptop UI → Headless GPU Box)**
    - *What*: Run `llm-bench-worker` over SSH/HTTP on a headless Linux GPU rig while driving runs and viewing live charts from the macOS/Windows desktop UI.

---

## 7. Tracking & Maintenance Rules

- **Update on every milestone**: Whenever a task moves from ⬜ → 🟡 (coded) or 🟡 → ✅ (live-verified), update both the **At-a-Glance Dashboard** and the item checkbox with the verification command/date.
- **Keep cross-platform boundaries strict**: All OS-specific logic stays behind traits (`GpuTelemetryBackend`, `ActiveEngineSession`, `HarnessConfig`, `open_in_file_manager`) inside `#[cfg(target_os = ...)]` modules.
- **Schema portability**: Keep SQLite, `metadata.json`, `telemetry.json`, and `proxy_trace.jsonl` schemas OS-agnostic so runs captured on Ubuntu, macOS, and Windows can be freely imported and compared in the same UI.
