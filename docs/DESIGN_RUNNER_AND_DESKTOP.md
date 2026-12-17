# Design Document: Desktop Entry, Icon & Full GUI Benchmark Runner

## 1. Goals & Scope

This document specifies the evolution of `llm-bench-dashboard` from a read-only monitor into a **complete, native-Rust Linux desktop application** featuring:

1. **First-class Linux Desktop Integration**: A custom vector/PNG icon (`assets/icons/llm-bench-dashboard.{svg,png}`), an embedded window/taskbar icon (pure Rust RGBA, zero extra crates), a `StartupWMClass` / Wayland `app_id`, and an idempotent XDG `.desktop` installer (`scripts/install_desktop_entry.sh`).
2. **End-to-End GUI Run Setup (`Run Setup` tab)**: Everything previously configured via CLI flags or orchestrator scripts — models (Ollama & local/external GGUF + `mmproj` + `draft`), sampling & engine tuning, strict GPU isolation & multi-GPU tuning, GPU power limits, predefined & custom task suites, and expandable coding harness agents.
3. **Live In-GUI Execution & Progress Monitoring**: Runs sequential `BenchmarkPlan` workloads asynchronously via the existing `bench-runner` (`BenchmarkRunner::execute_plan`) with real-time step progress, token stream preview, per-trial event logs, live 1 Hz GPU telemetry, and clean cancellation — without blocking the 60 FPS `egui` thread.
4. **Unified Results Storage**: Pure-Rust GUI/CLI runs write directly to SQLite WAL (`benchmark_runs`, `trial_results`, `telemetry_samples`). When loading a run without `master_progress.json`, `bench-core::ingest` synthesizes `SuiteJobRecord`, `CodingVerificationRecord`, and summary metadata directly from `trial_results` + `aggregate_trials` so `Overview`, `Models`, `Analytics`, `Coding Agents`, and `Hardware` display GUI runs identically to Python-orchestrated runs.
5. **CLI Parity & Privacy**: Generates a copyable equivalent `llm-bench run ...` command from the current GUI configuration (for unattended `systemd --user` runs) and stores **zero hardcoded local paths, usernames, hostnames, or GPU UUIDs** in any tracked file.

---

## 2. Linux Desktop Entry & Icon

| Artifact | Location | Purpose |
| :--- | :--- | :--- |
| Vector icon | `assets/icons/llm-bench-dashboard.svg` | Scalable icon (dark slate tile, cyan/amber gauge arc, lightning bolt) installed to `~/.local/share/icons/hicolor/scalable/apps/`. |
| Raster icon | `assets/icons/llm-bench-dashboard.png` | 256×256 anti-aliased RGBA PNG installed to `~/.local/share/icons/hicolor/256x256/apps/` for docks/DEs that prefer raster icons. |
| Window icon | `dashboard::theme::app_window_icon()` | Procedural 64×64 RGBA `egui::IconData` passed to `ViewportBuilder::with_icon(...)` + `.with_app_id("llm-bench-dashboard")` (no `image` crate needed). |
| Installer | `scripts/install_desktop_entry.sh` | Idempotent installer (`--build`, `--uninstall`). Resolves `REPO_ROOT` dynamically, writes `~/.local/bin/llm-bench-dashboard` wrapper + `~/.local/bin/llm-bench` symlink, writes `~/.local/share/applications/llm-bench-dashboard.desktop`, and refreshes `update-desktop-database` / `gtk-update-icon-cache` when present. |

The launcher wrapper forwards all CLI arguments and defaults to `--data-dir "$REPO_ROOT/benchmark-outputs"` only when neither `--data-dir` nor `LLM_BENCH_DATA_DIR` is supplied, so launching from the GNOME/KDE Activities menu always opens the user's benchmark database while allowing explicit overrides.

---

## 3. GPU Power Limit Management (`bench-telemetry`)

```rust
pub struct GpuPowerLimits {
    pub index: u32,
    pub name: String,
    pub current_limit_w: Option<f32>,
    pub default_limit_w: Option<f32>,
    pub min_limit_w: Option<f32>,
    pub max_limit_w: Option<f32>,
    pub persistence_mode: Option<bool>,
    pub supported: bool,
}
```

- **Querying (`HardwareMonitor::query_gpu_power_limits`)**: On Linux, executes `nvidia-smi --query-gpu=index,name,power.limit,power.default_limit,power.min_limit,power.max_limit,persistence_mode --format=csv,noheader,nounits`. GPUs reporting `[N/A]` for `power.limit` (e.g. firmware-locked laptop GPUs such as the RTX 3080 Ti Laptop GPU) are flagged `supported = false` and shown as read-only with an explanatory note.
- **Applying (`set_gpu_power_limit(gpu_index, watts)`)**:
  1. Validates `watts` against the queried `[min_limit_w, max_limit_w]` bounds and refuses unsupported GPUs before invoking any command.
  2. When running as `root` (`geteuid() == 0`), invokes `nvidia-smi -i <idx> -pl <watts>` directly.
  3. When unprivileged, invokes the sanctioned desktop PolicyKit helper `pkexec nvidia-smi -i <idx> -pl <watts>` (prompting the user via the OS authentication dialog — no passwords are ever stored or read by `llm-bench`).
  4. If `pkexec` is unavailable or cancelled, surfaces the error alongside a one-click **Copy `sudo` command** button (`sudo nvidia-smi -i <idx> -pl <watts>`).
- **UI**: Exposed both inside `Run Setup → GPU & Power Limit` and inside the `Hardware` tab, featuring a slider within `[min, max]`, quick preset pills (e.g. `200 W`, `250 W (eGPU safe)`, `300 W`, `Default`), **Apply (pkexec)**, **Reset Default**, and **Refresh**.

---

## 4. `Run Setup` Tab Architecture (`dashboard/setup.rs`)

Organized into five clear configuration sections plus a persistent launch/monitor header:

1. **Models & Engine Recipes**:
   - **Ollama Discovery**: Async `discover_ollama_models(&ollama_url)` with size/params/quant metadata; each model can be checked for **Ollama** and/or **`llama.cpp` (`ollama://`)**.
   - **Local / External GGUF Target Builder**: Add and persist `ModelTarget` entries to SQLite (`saved_configs`, kind `model_target`) with engine (`llamacpp` or `ollama` ephemeral import), GGUF path, optional `mmproj`, optional draft model (`-md`), config label, and async native file picker (`zenity --file-selection` / `kdialog` when installed).
   - **Clone from Previous Run**: Dropdown populated from `snapshot.meta.catalog` that copies a previously benchmarked model's resolved path, `mmproj`, `draft`, `ctx_size`, KV cache type, sampling, and `extra_args` into the builder.
2. **Run Config & Sampling**:
   - `run_name`, optional deterministic `run_id`, `--resume`, `--retry-failed`, `output_layout` (`hierarchical` / `flat`).
   - Quick sampling presets (`Deterministic T=0`, `Balanced T=0.6`, `Thinking T=1.0 min_p=0`, `Engine Defaults`) plus editable `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `presence_penalty`, `max_tokens`, `seed`.
   - `llama.cpp` tuning (`n_gpu_layers`, `ctx_size`, `batch_size`, `ubatch_size`, `flash_attn`, `cache_type_k/v`, `load_mode`, `jinja`, `no_warmup`, `extra_args`) and `Ollama` tuning (`keep_alive`, `spawn_isolated_server`, `flush_after_model`, `Modelfile` directives).
   - Execution loop controls (`iterations`, `warmup_runs`, `cooldown_ms`, `telemetry_interval_ms`, `harness_timeout_secs`).
3. **GPU Selection & Power Limit**:
   - Hardware-derived profiles via `default_gpu_configs_for_hardware(&gpus)` (strict single-GPU isolation + balanced multi-GPU) plus `auto` and `cpu-only`.
   - Fine-grained custom GPU spec box validated live with `GpuRunConfig::parse_spec`.
   - Inline GPU power limit controls (shared with `Hardware` tab).
4. **Predefined Tasks / Prompt Suites (`bench_app::presets`)**:
   - Auto-discovers all current TOML suites under `suites/` (`rtx3090_text_long.toml`, `rtx3090_instruction_following.toml`, `rtx3090_vision.toml.template`, `rtx3090_agent_solar_3d.toml`, `rtx3090_agent_circuit_lab.toml`), the built-in 3-prompt trial suite, and any user-saved `PromptSuite` in SQLite.
   - Vision template (`rtx3090_vision.toml.template`) automatically resolves `{{VISION_IMAGE_DIR}}` from environment / `.local-bench-env` (with an inline editable override input and warning badge if unresolved).
   - Supports **First-N / quick subset** selection (e.g. run 1–3 prompts of the 30-prompt IF suite for a smoke test), loading an arbitrary `.toml` suite file, or writing a **Custom Inline Prompt**.
5. **Harness Agents**:
   - **Core (P0)**: `direct`, `opencode`, `zed-acp` — with live availability probes (`detect_harness_availability`), detected path tooltips, and timeout overrides.
   - **Popular & Expandable (P1)**: `aider`, `cline`, `claude-code`, `goose`, `kilo`, `codex`, `zed-workspace` (7 popular harnesses ready out of the box), plus discovered Zed external ACP agents (`discover_zed_external_agents`).
   - **Custom Harness Builder**: Expandable form to define and persist custom `HarnessKind::Custom` harnesses (`name`, `binary`, `args_template`, `env`, `timeout_secs`, `inject_mcp_servers`) to SQLite (`saved_configs`, kind `harness`), with delete support.
6. **Launch & Live Progress Monitor**:
   - Displays exact matrix math (`targets × gpu_profiles × harnesses × prompts × iterations = total_steps`).
   - **Start Benchmark** runs `BenchmarkRunner::execute_plan` on the background Tokio runtime, streaming `RunnerEvent` updates into a live progress bar, multibyte-safe token stream preview, per-trial event log, and a global top-bar active-run pill across all tabs.
   - **Stop / Cancel** flips `Arc<AtomicBool>` cleanly (also triggered on `eframe::App::on_exit`).
   - **Copy CLI Command** renders an equivalent `llm-bench run ...` command for terminal/`systemd` execution.
   - On `RunFinished`, automatically switches to and reloads the new run in the dashboard.

---

## 5. Verification Strategy

1. **Unit Tests**:
   - `bench-telemetry`: CSV parsing for `nvidia-smi` power limits (including `[N/A]` laptop GPUs) and min/max bounds checks.
   - `bench-core`: Synthesized `SuiteJobRecord` & `CodingVerificationRecord` from `trial_results` without `master_progress.json`.
   - `bench-app`: `discover_preset_suites` loading all 5 `suites/rtx3090_*.toml` files + builtin trial, `build_benchmark_plan` matrix sizing, CLI equivalence formatting, and headless `egui::Context::run` rendering across all 8 tabs (including `Setup` idle & active-running states).
2. **Desktop Entry Verification**:
   - Run `./scripts/install_desktop_entry.sh` and confirm `~/.local/share/applications/llm-bench-dashboard.desktop`, SVG/PNG icons, and `~/.local/bin/llm-bench-dashboard` exist and pass validation.
3. **Live Functional Run (`gemma4-uncensored:e2b-q8-mm` on Ollama)**:
   - Execute a real short benchmark on the isolated RTX 3090 using `gemma4-uncensored:e2b-q8-mm` via Ollama, confirm GPU isolation, telemetry capture, synthesized dashboard snapshot (`Overview`, `Models` showing `/ollama/gemma4-uncensored:e2b-q8-mm` + full `Run Config`, `Analytics`, `Hardware`), and clean GUI smoke launch.
