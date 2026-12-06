# System Architecture & Architecture Decision Records (ADRs)

This document details the architecture of `llm-bench` and explicitly documents **WHY** each major technical decision was chosen over alternatives.

---

## 1. High-Level Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                          bench-app (Single Rust Binary)                      │
│   [Desktop GUI: eframe/egui]    [CLI: clap]    [MCP Server: stdio JSON-RPC]  │
└───────────────┬──────────────────────┬───────────────────────┬───────────────┘
                │                      │                       │
                ▼                      ▼                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                        bench-runner (Sequential Orchestrator)                │
│  1. Workspace Isolation + System Prompt Render + Output Folder Registry      │
│  2. Sequential Model x Config Lifecycle (Prepare -> Warmup -> Run -> Flush)  │
│  3. Telemetry Sampler Handle (250ms async ring/time-series recorder)         │
│  4. Artifact Writer (prompt.md, response.md, metadata.json, telemetry.json)  │
└───────┬──────────────────────────┬───────────────────────────┬───────────────┘
        │                          │                           │
        ▼                          ▼                           ▼
┌───────────────────┐    ┌───────────────────────┐    ┌────────────────────────┐
│   bench-harness   │    │      bench-proxy      │    │    bench-telemetry     │
│  - Direct         │───▶│ Local Loopback Reverse│    │  - Linux: NVML + sysfs │
│  - OpenCode (P0)  │    │ Proxy (127.0.0.1:ephm)│    │    + nvidia-smi + /proc│
│  - Zed / ACP (P0) │    │ Intercepts SSE/NDJSON │    │  - macOS (P1): IOReport│
│  - Kilo/Cline(P1) │    │ Measures TTFT, ITL,   │    │  - Win (P3): NVML/DXGI │
│  - Aider/Goose    │    │ Tokens, Engine Timings│    └────────────────────────┘
│  - Custom CLI     │    └──────────┬────────────┘
└────────┬──────────┘               │
         │ (optional MCP tools)     ▼
         ▼                ┌───────────────────────┐    ┌────────────────────────┐
┌───────────────────┐     │     bench-engines     │    │       bench-core       │
│     bench-mcp     │     │  - Ollama (P0)        │    │  - Domain Models       │
│  - MCP Server     │     │  - llama.cpp (P0)     │    │  - Metrics Math Engine │
│  - MCP Client     │     │  - vLLM (P1)          │    │  - SQLite (WAL) Store  │
└───────────────────┘     │  - MLX (P1 macOS)     │    │  - CSV/JSON Exporter   │
                          └───────────────────────┘    └────────────────────────┘
```

---

## 2. Crate Responsibilities

| Crate | Purpose | Key Dependencies |
| :--- | :--- | :--- |
| `bench-core` | Pure domain models, SQLite persistence (`rusqlite` bundled), exact metrics & percentile math, aggregation engine, workspace isolation & system prompt renderer | `rusqlite`, `serde`, `serde_json`, `chrono`, `uuid`, `csv`, `thiserror` |
| `bench-telemetry` | Cross-platform hardware sampling (Multi-GPU VRAM/util/power/temp/clocks + CPU/RAM/Swap) and trapezoidal energy (Joules) integration | `nvml-wrapper`, `sysinfo`, `tokio` |
| `bench-engines` | Engine lifecycle abstraction (`Ollama`, `llama.cpp` with Ollama GGUF blob auto-discovery, `vLLM`, `MLX`), streaming API parsers, VRAM flushing | `reqwest` (`no_proxy`), `tokio`, `serde_json` |
| `bench-proxy` | Ephemeral loopback HTTP reverse proxy (`axum`) intercepting OpenAI & Ollama streams to capture turn-by-turn timings & tokens even when an external harness drives the LLM | `axum`, `tokio`, `reqwest`, `futures` |
| `bench-harness` | Configurable adapters for Direct, OpenCode, Zed/ACP, Kilo, Cline, Aider, Goose, Codex, Claude Code, and custom templates | `tokio::process`, `serde`, `toml` |
| `bench-mcp` | Zero-bloat stdio JSON-RPC 2.0 MCP Server (exposing benchmark tools/resources) and MCP Client (connecting to external tool servers) | `tokio`, `serde_json` |
| `bench-runner` | Sequential benchmark state machine connecting engines, proxy, telemetry, harnesses, MCP client, workspace isolation, and SQLite storage | All core crates |
| `bench-app` | Native desktop GUI (`eframe`/`egui` + `egui_plot` + `egui_extras`), CLI (`clap`), and `mcp-serve` entrypoint | `eframe`, `egui_plot`, `egui_extras`, `clap` |

---

## 3. Architecture Decision Records (ADRs)

### ADR-001: Pure-Rust Native GUI (`eframe`/`egui`) over Tauri / Electron

**Decision**: Use `eframe`/`egui` (+ `egui_plot`, `egui_extras`) for the desktop GUI instead of Tauri v2, Electron, or a browser-based SPA.

**Why**:
1. **Observer-Effect Minimization (Critical for Benchmarking)**: Electron and WebKitGTK (Tauri) spawn multi-process browser engines that consume 200–600 MB of RAM and actively allocate GPU surfaces/textures for compositing. When benchmarking a 24 GB model on an RTX 3090 or a 16 GB laptop GPU, the benchmark app itself must have a negligible (<30 MB RAM, near-zero GPU compute) footprint so it does not skew VRAM headroom or `tok/s`.
2. **Zero System Dev-Package Friction on Ubuntu**: Tauri on Linux requires `libwebkit2gtk-4.1-dev`, `libgtk-3-dev`, `libayatana-appindicator3-dev`, plus a Node/JS frontend build toolchain. `eframe` dynamically loads `libwayland-client.so.0` / `libX11.so.6` / `libGL.so.1` at runtime and compiles into a single self-contained Rust binary across Linux, macOS, and Windows.
3. **High-Frequency Telemetry Plotting**: Immediate-mode `egui` + `egui_plot` effortlessly renders 4 Hz real-time multi-GPU VRAM/Power/Utilization time-series charts without React DOM reconciliation overhead.
4. **Trade-off**: Less CSS-styled "marketing polish" than HTML/CSS, mitigated by a crisp dark engineering theme, structured dashboards, sortable tables, and exportable JSON/CSV data.

---

### ADR-002: Sequential Model Execution with Deterministic VRAM Flush

**Decision**: Always execute `Model × Config` combinations **strictly sequentially**, explicitly unloading the previous model and verifying VRAM quiescence before loading the next.

**Why**:
1. **Eliminates VRAM & PCIe Contention**: Local GPUs (even multi-GPU setups like RTX 3080 Ti 16 GB + RTX 3090 24 GB) have finite VRAM and shared PCIe/host memory bandwidth. Running two models concurrently causes layer spilling to system RAM, severe KV cache thrashing, and meaningless throughput numbers.
2. **Reproducible Cold vs. Warm Separation**:
   - Between distinct `Model × Config` entries:
     - **Ollama**: send `POST /api/generate` with `keep_alive: 0` (and verify `/api/ps` reports 0 loaded models), wait up to configurable cooldown (default 1.5s) for VRAM drop.
     - **llama.cpp / vLLM / MLX**: gracefully terminate child server (`SIGTERM` → wait → `SIGKILL` on Unix; Job Object on Windows), ensuring CUDA/Metal contexts are completely freed before spawning the next recipe.
   - Within the same `Model × Config` across a prompt list:
     - Optional **warmup prompt** (discarded from aggregate stats) so prompt #1 doesn't pay a 15-second cold disk-read penalty while prompts #2..N are warm — OR explicitly flag `cold_start: true` and report `load_duration_ms` separately from `prefill_duration_ms`.

---

### ADR-003: Local Telemetry Intercepting Reverse Proxy (`bench-proxy`) for External Harnesses

**Decision**: Route external agentic harnesses (OpenCode, Zed, Kilo, Cline, Aider, Goose, etc.) through an embedded Rust loopback reverse proxy (`http://127.0.0.1:<ephemeral_port>`) rather than trying to parse each harness's stdout logs for token/timing metrics.

**Why**:
1. **Harnesses Don't Report Prefill or ITL**: CLI/IDE agentic tools summarize total cost or wall-clock time at best; almost none expose `prompt_eval_duration`, `prefill_tps`, `ttft_ms`, `itl_p95_ms`, `cached_prompt_tokens`, or per-turn breakdown across multi-step tool-calling loops.
2. **Engine-Agnostic & Harness-Agnostic**: Every modern harness speaks either OpenAI-compatible HTTP (`/v1/chat/completions`) or Ollama HTTP (`/api/chat`). By proxying those streams in Rust with zero buffering delay (forwarding every SSE/NDJSON chunk immediately as it arrives while timestamping with `std::time::Instant`), we obtain **identical, apples-to-apples instrumentation** whether the harness is Direct, OpenCode, Zed, Kilo, Cline, Aider, or Goose.
3. **Full Auditability**: Every turn in an agentic session is appended to `proxy_trace.jsonl` inside that trial's isolated output folder, capturing the exact prompt, tool calls, reasoning tokens, and engine timings.
4. **Proxy-Bypass Safety**: Upstream loopback requests explicitly disable environment HTTP proxies (`reqwest::ClientBuilder::no_proxy()`) so corporate/sandbox `HTTP_PROXY` variables never break `127.0.0.1` traffic to Ollama or `llama-server`.

---

### ADR-004: Ollama GGUF Blob Auto-Discovery for `llama.cpp` Recipes

**Decision**: Allow `llama.cpp` recipes to point either to an explicit `.gguf` file path OR automatically resolve a local Ollama model tag (e.g., `ollama://qwen2.5-coder:0.5b-q8`) to its underlying GGUF blob in `/usr/share/ollama/.ollama/models/blobs/` (Linux) or `~/.ollama/models/blobs/` (macOS/Linux/Windows).

**Why**:
1. **True Apples-to-Apples Engine Comparison**: Developers frequently want to test "Ollama defaults vs. `llama-server` with `-fa on -ctk q8_0 -ctv q8_0 --tensor-split ...`" on the **exact same quantized weights** without duplicating 20 GB GGUF files on disk.
2. **Zero Extra Disk Space**: Ollama stores unmodified GGUF files as content-addressed `sha256-*` blobs referenced by standard OCI manifest JSON files. Reading the manifest lets `llama-server -m <blob_path>` load it read-only immediately.

---

### ADR-005: SQLite (WAL Mode) + Isolated Per-Trial Output Directories

**Decision**: Store all structured metrics, run configs, telemetry time-series, and folder pointers in a single local SQLite database (`rusqlite` bundled, WAL journal mode), while storing unstructured artifacts (workspaces, generated code, raw responses, logs, proxy traces) on the filesystem under a deterministic directory tree.

**Why**:
1. **Best of Both Worlds**: SQLite makes cross-run aggregation, filtering, percentile queries, and leaderboard sorting instantaneous and ACID-safe, while plain directories let the user inspect generated code with `zed`, `code`, `git diff`, or their OS file manager.
2. **Deterministic Output Isolation**:
   ```text
   <data_dir>/runs/<run_id>/
     run_summary.json
     <model_slug>__<config_slug>__<harness_slug>/
       <prompt_index>_<prompt_slug>/
         workspace/          # Isolated CWD given to harness / referenced in system prompt
         prompt.md           # Exact system + user prompt rendered
         response.md         # Final assistant output
         metadata.json       # Complete trial metrics + created file manifest
         telemetry.json      # 250ms hardware samples during this trial
         proxy_trace.jsonl   # Per-turn LLM API telemetry trace
         harness.log         # Harness stdout/stderr (for external harnesses)
   ```
3. **System Prompt Isolation Enforcement**: Even in Direct mode (or when a harness runs inside `workspace/`), our rendered system prompt instructs the model to treat its assigned workspace folder as its exclusive boundary, prevents cross-contamination across prompts, and records a before/after file manifest so every file created or modified is tracked automatically.

---

### ADR-006: Dual MCP Architecture (Built-in MCP Server + MCP Client)

**Decision**: Implement MCP (Model Context Protocol, JSON-RPC 2.0 over stdio) in **both** directions inside `bench-mcp`.

**Why**:
1. **MCP Server (`llm-bench mcp-serve`)**: Turns the benchmark suite into an agent-callable tool. An IDE agent (Zed, OpenCode, Antigravity, Claude Code) can ask *"benchmark my new Qwen3 llama.cpp recipe against Ollama on these 3 prompts and compare tok/s and VRAM"* without leaving the editor.
2. **MCP Client (Tool-Use Benchmarking & Harness Propagation)**: Real-world local LLM evaluation increasingly depends on **MCP tool calling**, not just raw chat completion. Storing MCP server definitions in `llm-bench` lets us:
   - Inject those MCP server definitions directly into OpenCode / Zed / Goose harness configs during a run, AND
   - Execute direct multi-turn MCP tool-calling loops in `Direct` mode while separating **LLM inference latency** from **MCP tool execution latency**.
