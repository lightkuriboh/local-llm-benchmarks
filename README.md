# `llm-bench` — Cross-Platform Rust Local LLM & Agentic Harness Benchmark Suite

A pure-Rust desktop application, CLI runner, and MCP server/client for benchmarking local LLMs sequentially across **Ollama (P0)**, **llama.cpp (P0)**, **vLLM (P1)**, and **MLX (P1 macOS only)** — complete with multi-GPU hardware telemetry, agentic harness interception (OpenCode, Zed/ACP, Kilo, Cline, Aider, Goose), isolated output workspaces, and SQLite analytics.

## Quickstart (Ubuntu / Linux — P0)

```bash
# Build workspace
cargo build --release

# Launch the native desktop GUI
cargo run --release -- gui

# Inspect local Ollama models, auto-resolved GGUF blobs, llama-server, and installed harnesses
cargo run --release -- models

# Inspect live multi-GPU & host hardware telemetry
cargo run --release -- hw

# Run a sequential multi-model Ollama benchmark (built-in 3-prompt trial suite)
cargo run --release -- run \
  --name "ollama-small-trial" \
  --engine ollama \
  --model qwen2.5-coder:0.5b-q8 \
  --model qwen2.5-coder:1.5b-q8

# Benchmark the EXACT SAME GGUF model on llama.cpp with a custom recipe (Flash Attention + Q8 KV cache)
cargo run --release -- run \
  --name "llamacpp-fa-q8kv" \
  --engine llamacpp \
  --config-name fa-q8kv \
  --model ollama://qwen2.5-coder:0.5b-q8 \
  --llama-ngl 99 --llama-ctx 4096 --llama-fa on --llama-ctk q8_0 --llama-ctv q8_0

# Start the built-in MCP stdio JSON-RPC 2.0 server (for Zed, OpenCode, Claude Code, Antigravity)
cargo run --release -- mcp-serve
```

## Implementation Status

See the living tracker in **[docs/IMPLEMENTATION_PLAN.md](./docs/IMPLEMENTATION_PLAN.md)** for the full breakdown of what is done, pending, and recommended next:

- **✅ Implemented & Live-Verified (P0 Linux)**: Native Rust `eframe`/`egui` 5-tab GUI, CLI, SQLite WAL store + CSV/JSON export, multi-GPU Linux NVML telemetry + Joules/`tok/J`, **Ollama (P0)** + **`llama.cpp` (P0)** with Ollama GGUF blob auto-discovery, `bench-proxy` SSE/NDJSON telemetry proxy, isolated per-trial workspaces + system prompt renderer, and built-in **MCP Server (`mcp-serve`)**.
- **🟡 Coded / Pending Live E2E**: OpenCode (P0), Zed ACP & Zed Workspace (P0), P1 harness presets (Aider, Kilo, Cline, Goose, Codex, Claude Code), `McpClient` tool-calling loop, vLLM (P1) & MLX (P1 macOS) engine adapters, AMD sysfs & Windows NVML telemetry.
- **⬜ Pending Roadmap**: P0 Linux polish & live harness E2E → **P1** macOS Apple Silicon (`IOReport` unified memory + `mlx_lm.server`) & vLLM `/metrics` → **P3** Windows 11 (DXGI/PDH + Win32 Job Objects).
- **💡 Recommended Future Backlog**: Automated `pass@k` verifier hooks, context-length scaling sweeps (`1k→128k`), `llama.cpp` recipe auto-tuner, multi-run statistical regression diffs, concurrency batching, thermal soak tests, and shareable HTML/Markdown reports.

## Documentation & Cross-Platform Plans

- **[Implementation Plan & Cross-Platform Roadmap](./docs/IMPLEMENTATION_PLAN.md)** — P0 Linux → P1 macOS → P3 Windows tracker
- **[System Architecture & ADRs](./docs/DESIGN_ARCHITECTURE.md)** — Why pure Rust `egui`, why sequential VRAM flush, why Local Reverse Proxy, why dual MCP
- **[Metrics, Timing & Telemetry Design](./docs/DESIGN_METRICS.md)** — Prefill vs. TTFT, KV cache pitfalls, exact token accounting, ITL percentiles, Joules & `tokens/J`, weighted aggregation
- **[Harnesses, Workspace Isolation & MCP](./docs/DESIGN_HARNESSES_AND_MCP.md)** — OpenCode, Zed/ACP, Aider, Kilo, Cline, Goose, system prompt isolation, MCP Server + Client
- **Platform Specs**: [Linux (P0)](./docs/PLATFORM_LINUX.md) · [macOS (P1)](./docs/PLATFORM_MACOS.md) · [Windows (P3)](./docs/PLATFORM_WINDOWS.md)
