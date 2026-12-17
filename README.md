# `llm-bench` — Cross-Platform Rust Local LLM & Agentic Harness Benchmark Suite

A pure-Rust desktop application, CLI runner, and MCP server/client for benchmarking local LLMs sequentially across **Ollama (P0)**, **llama.cpp (P0)**, **vLLM (P1)**, and **MLX (P1 macOS only)** — complete with multi-GPU hardware telemetry, agentic harness interception (OpenCode, Zed/ACP, Kilo, Cline, Aider, Goose), isolated output workspaces, and SQLite analytics.

## Quickstart (Ubuntu / Linux — P0)

```bash
# Build workspace
cargo build --release

# Launch the native Rust desktop dashboard & benchmark runner (SQLite WAL backed)
cargo run --release --bin llm-bench-dashboard -- --data-dir ./benchmark-outputs
# (or simply `./target/release/llm-bench-dashboard` — auto-detects `./benchmark-outputs`)

# Install Linux desktop entry (app launcher icon) + ~/.local/bin/llm-bench-dashboard
./scripts/install_desktop_entry.sh

# Sync orchestrator JSON progress & evaluation artifacts into SQLite without opening the GUI
cargo run --release -- sync --data-dir ./benchmark-outputs

# Print resolved model file paths for a stored run (/ollama/<tag> for Ollama-only models)
cargo run --release -- model-paths --data-dir ./benchmark-outputs

# Inspect full run config (paths, sampling, recipe, GPU isolation, reproduce command) for a model
cargo run --release -- show-config gemma4-12b-qat-custom

# Import a CSV/JSONL/JSON/TOML dataset into SQLite (also editable in Tasks Studio) or TOML
cargo run --release -- import-dataset ./my_dataset.jsonl --save --out-toml ./suites/my_dataset.toml

# Rate (0-5 stars) and annotate a run or result folder, then list/export annotations
cargo run --release -- annotate <run_id> run --stars 5 --note "Solid baseline" --tags "keeper"
cargo run --release -- annotations <run_id> --min-stars 4 --export-csv annotations.csv

# Launch the legacy in-GUI runner workbench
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

# Benchmark across all hardware-derived GPU profiles (each GPU strictly isolated + balanced multi-GPU)
cargo run --release -- run \
  --name "gpu-matrix" \
  --engine ollama \
  --model gemma4-uncensored:e2b-q8-mm \
  --model gemma4-uncensored:e4b-q8-mm \
  --gpu-preset default \
  --num-ctx 8192 --max-tokens 1536 --warmup 1

# Fine-grained multi-GPU tuning comparison (KV cache type, scheduler spread, overhead, split mode)
cargo run --release -- run \
  --name "multigpu-tuning" \
  --engine ollama \
  --model gemma4-uncensored:e4b-q8-mm \
  --gpu-config "0,1;split=layer;spread=true;kv=q8_0;overhead=256;name=dual-spread-q8kv" \
  --gpu-config "0,1;split=layer;spread=true;kv=f16;overhead=512;name=dual-spread-f16kv" \
  --warmup 1

# Run a multi-step agentic coding benchmark via OpenCode or Zed ACP with full proxy telemetry
cargo run --release -- run \
  --name "agentic-eval" \
  --engine ollama \
  --model gemma4-uncensored:e4b-q8-mm \
  --gpu-preset default \
  --harness opencode \
  --num-ctx 24576 --max-tokens 4096

# Benchmark the EXACT SAME GGUF model on llama.cpp with a custom recipe (Flash Attention + Q8 KV cache)
cargo run --release -- run \
  --name "llamacpp-fa-q8kv" \
  --engine llamacpp \
  --config-name fa-q8kv \
  --model ollama://qwen2.5-coder:0.5b-q8 \
  --llama-ngl 99 --llama-ctx 4096 --llama-fa on --llama-ctk q8_0 --llama-ctv q8_0

# Benchmark with deterministic run ID, crash-safe checkpointing, and hierarchical local outputs
cargo run --release -- \
  --data-dir ./benchmark-outputs \
  run \
  --name "rtx3090-eval" \
  --run-id rtx3090-eval \
  --resume \
  --output-layout hierarchical \
  --engine llamacpp \
  --model ollama://qwen2.5-coder:0.5b-q8 \
  --gpu-config 1 \
  --temperature 0.6 --top-p 0.95 --top-k 20 --min-p 0.0

# Offline-safe scheduled multi-model suite (RTX 3090, llama.cpp + Ollama ephemeral import, OpenCode + Zed ACP)
cp .local-bench-env.example .local-bench-env   # set local GGUF_BASE_DIR & VISION_IMAGE_DIR (gitignored)
python3 scripts/run_offline_rtx3090_suite.py --run-id rtx3090-full-suite --dry-run
./scripts/install_offline_schedule.sh rtx3090-full-suite   # arm systemd user timer for 07:30 local time

# Start the built-in MCP stdio JSON-RPC 2.0 server (13 tools, 4 resources; auto-detects ./benchmark-outputs)
cargo run --release -- mcp-serve
```

## Resumable Output Structure

By default (`--output-layout hierarchical`), `llm-bench` stores outputs in a clean navigable tree under `<data_dir>/runs/<run_id>/` (e.g. gitignored `./benchmark-outputs/runs/<run_id>/`):

```text
benchmark-outputs/runs/<run_id>/
  reproducibility_manifest.json   # Full snapshot of prompts, model configs, sampling & GPU recipes
  progress.json / progress.jsonl  # Atomic crash-safe checkpoint for `--resume` / `--retry-failed`
  summary.md / run_summary.json   # Incrementally updated Markdown leaderboard & metrics
  models/<model>/<engine>/<config>/<harness>/<task>/
    workspace/                    # Generated project files (open index.html directly)
    prompt.md, response.md, metadata.json, telemetry.json, harness.log
```

## Implementation Status

See the living tracker in **[docs/IMPLEMENTATION_PLAN.md](./docs/IMPLEMENTATION_PLAN.md)** for the full breakdown of what is done, pending, and recommended next:

- **✅ Implemented & Live-Verified (P0 Linux)**: Native Rust `eframe`/`egui` 5-tab GUI, CLI, SQLite WAL store + CSV/JSON export, multi-GPU Linux NVML telemetry (UUID/PCI bus ID, per-GPU VRAM/power/Joules/`tok/J`, and non-selected GPU isolation auditing), **strict single-GPU & fine-grained multi-GPU configuration/tuning** (ephemeral isolated `ollama serve` + `llama-server` + `vLLM` process isolation, hardware-derived `--gpu-preset default|tuning`, custom `--gpu-config` specs, and `--recipes-file` matrices), **server boot + cold model-load benchmarking**, **multimodal vision prompts** (Ollama + OpenAI-compatible base64), **OpenCode (v1.x) & Zed ACP live-verified multi-step agentic harness execution** with `bench-proxy` telemetry & `$PWD`/workspace isolation, and built-in **MCP Server (`mcp-serve`)**.
- **🟡 Coded / Pending Live E2E**: Zed Workspace (P0 interactive), P1 harness presets (Aider, Kilo, Cline, Goose, Codex, Claude Code), `McpClient` tool-calling loop, vLLM (P1) & MLX (P1 macOS) engine adapters, AMD sysfs & Windows NVML telemetry.
- **⬜ Pending Roadmap**: P0 Linux polish & live harness E2E → **P1** macOS Apple Silicon (`IOReport` unified memory + `mlx_lm.server`) & vLLM `/metrics` → **P3** Windows 11 (DXGI/PDH + Win32 Job Objects).
- **💡 Recommended Future Backlog**: Automated `pass@k` verifier hooks, context-length scaling sweeps (`1k→128k`), `llama.cpp` recipe auto-tuner, multi-run statistical regression diffs, concurrency batching, thermal soak tests, and shareable HTML/Markdown reports.

## Documentation & Cross-Platform Plans

- **[Implementation Plan & Cross-Platform Roadmap](./docs/IMPLEMENTATION_PLAN.md)** — P0 Linux → P1 macOS → P3 Windows tracker
- **[Dashboard & SQLite Backend Design](./docs/DESIGN_DASHBOARD.md)** — Native Rust monitoring dashboard (`llm-bench-dashboard`), additive SQLite schema, and atomic run ingestion
- **[Desktop Entry, Icon & GUI Runner Design](./docs/DESIGN_RUNNER_AND_DESKTOP.md)** — XDG `.desktop` installer, GPU power-limit controls, preset task suites, expandable harnesses, and live in-GUI execution
- **[Task/Dataset CRUD & Result Annotations Design](./docs/DESIGN_TASKS_AND_ANNOTATIONS.md)** — `Tasks Studio` suite/prompt CRUD, CSV/JSONL/JSON/TOML import & write-back, multi-select `Run Setup`, Lightroom-style `Inspector` with 0–5 star ratings (`0`–`5` shortcuts), and `annotate` / `annotations` / `import-dataset` CLI
- **[System Architecture & ADRs](./docs/DESIGN_ARCHITECTURE.md)** — Why pure Rust `egui`, why sequential VRAM flush, why Local Reverse Proxy, why dual MCP
- **[Metrics, Timing & Telemetry Design](./docs/DESIGN_METRICS.md)** — Prefill vs. TTFT, KV cache pitfalls, exact token accounting, ITL percentiles, Joules & `tokens/J`, weighted aggregation
- **[Harnesses, Workspace Isolation & MCP](./docs/DESIGN_HARNESSES_AND_MCP.md)** — OpenCode, Zed/ACP, Aider, Kilo, Cline, Goose, system prompt isolation, MCP Server + Client
- **Platform Specs**: [Linux (P0)](./docs/PLATFORM_LINUX.md) · [macOS (P1)](./docs/PLATFORM_MACOS.md) · [Windows (P3)](./docs/PLATFORM_WINDOWS.md)
