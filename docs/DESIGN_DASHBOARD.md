# Design Document: Native Rust Benchmark Dashboard & SQLite Analytics Backend

## 1. Goals & Scope

`llm-bench-dashboard` is a **native, pure-Rust desktop application** (Linux-first via `eframe`/`egui` supporting both Wayland and X11, plus cross-platform portability) backed by **SQLite (WAL mode)** via `bench-core`.

### Design Principles
- **Monitoring & Analysis First; CLI Triggers Runs**: Following the operational workflow for long-running unattended benchmark suites (e.g. `systemd --user` overnight/offline runs), the dashboard focuses exclusively on **live progress monitoring, hardware telemetry, structured database storage, A/B comparisons, and artifact inspection**. Starting/resuming suites remains CLI-driven (with read-only copyable command helpers in the UI).
- **Zero-Disruption Concurrent Access**: Uses SQLite `WAL` mode (`busy_timeout = 5000 ms`) with purely additive tables (`CREATE TABLE IF NOT EXISTS`). A live `llm-bench run` process can write trials and telemetry continuously while the dashboard syncs and queries the same `benchmarks.db` safely without locking stalls.
- **100% Offline & Zero Extra Dependencies**: Built solely on existing workspace crates (`eframe`, `egui`, `egui_extras`, `egui_plot`, `rusqlite` bundled, `tokio`, `serde`, `serde_json`, `bench-telemetry`). No browser engine, no Node runtime, no outbound network requests.
- **Non-Blocking 60 FPS UI**: All SQLite ingestion/queries and 1 Hz NVML/`sysinfo` hardware polling execute on background Tokio worker threads (`spawn_blocking`) communicating immutable snapshots over `mpsc` channels. On-disk prompt/response/workspace previews are lazily loaded and cached per selection.
- **Privacy-Safe Artifacts & Documentation**: No personal paths, usernames, or GPU UUIDs are hardcoded. Data directory resolution follows `--data-dir` → `LLM_BENCH_DATA_DIR` → `./benchmark-outputs` (if present in the current working directory) → XDG default data directory.
- **Full Unicode / Vietnamese Glyph Support**: Registers a system sans-serif fallback font on Linux (e.g. `Noto Sans`, `Ubuntu`, `DejaVu Sans`, `Liberation Sans`) so Vietnamese instruction-following prompts and responses render crisply alongside monospace metrics.

---

## 2. System Architecture

```text
+-------------------------------------------------------------------+
|  CLI / systemd Runner (external, triggers & writes runs)          |
|   - `llm-bench run` -> benchmarks.db (runs, trials, telemetry)    |
|   - `run_offline_rtx3090_suite.py` -> master_progress.json,       |
|       reproducibility_master.json, master.log,                    |
|       instruction_following_eval.json, workspaces/                |
+-------------------------------+-----------------------------------+
                                | (read-only files + SQLite WAL)
                                v
+-------------------------------------------------------------------+
|  bench-core Backend (Rust)                                        |
|   - `ingest.rs`: atomic, idempotent, mtime-gated run ingestion    |
|   - `storage.rs`: additive SQLite tables + typed query API        |
+-------------------------------+-----------------------------------+
                                | (background tokio spawn_blocking)
                                v
+-------------------------------------------------------------------+
|  bench-app Desktop Frontend (`llm-bench-dashboard` / `dashboard`) |
|   - `dashboard/mod.rs`: app shell, font loader, async sync loop   |
|   - `dashboard/overview.rs`: KPI cards, tier bars, live log tail  |
|   - `dashboard/models.rs`: catalog & resolved model file paths    |
|   - `dashboard/analytics.rs`: charts, Pareto plot, leaderboard    |
|   - `dashboard/if_eval.rs`: EN/VI leaderboard & 30-prompt viewer  |
|   - `dashboard/coding.rs`: agent matrix, code viewer, xdg-open    |
|   - `dashboard/compare.rs`: Default vs Custom & Engine A/B views  |
|   - `dashboard/hardware.rs`: live 1 Hz GPU/CPU + trial replay     |
+-------------------------------------------------------------------+
```

---

## 3. SQLite Schema Additions (`bench-core/src/storage.rs`)

Existing tables (`benchmark_runs`, `trial_results`, `telemetry_samples`, `saved_configs`) remain completely untouched for backwards compatibility. Five additive tables persist orchestrator progress and evaluation artifacts for fast SQL querying and offline durability:

| Table | Primary Key | Purpose |
| :--- | :--- | :--- |
| `suite_runs_meta` | `run_id` | Orchestrator run totals (`total_planned_jobs`), timestamps, GPU name, engine versions, full `catalog_json`, `synced_at`. |
| `suite_jobs` | `(run_id, job_key)` | Per-`(model, engine, suite)` status, tier, catalog sort order, wall time, throughput, latency, peak VRAM, `tok/J`, non-selected GPU ΔVRAM, draft-fallback flag, and error text. |
| `coding_verifications` | `(run_id, job_key, harness)` | Normalized agentic build outcomes (`file_count`, `has_html`, `js_syntax_ok`, `verify_script_ok`, `verify_summary`, `rel_workspace`, `files_json`). |
| `if_eval_summaries` | `(run_id, model_slug, engine)` | Aggregate 30-prompt EN/VI instruction-following scores **plus** `thinking_exhausted_count` and `finished_only_passed / finished_only_total` (separating raw accuracy from reasoning-budget cutoffs). |
| `if_eval_items` | `(run_id, model_slug, engine, prompt_id)` | Individual per-prompt verdict (`passed`, `summary`, `checks_json`, `completion_tokens`, `reasoning_tokens_est`, `stop_reason`, `response_chars`). |

### Ingestion Contract (`bench-core/src/ingest.rs`)
1. `sync_run_dir_to_store(store, run_dir)` parses:
   - `reproducibility_master.json` (optional) — maps `model_slug` → `(display_name, tier, sort_order)` and captures engine/GPU metadata.
   - `master_progress.json` (required for orchestrator runs) — extracts `total_planned_jobs` and every recorded job's metrics, `harness_results`, and `if_eval` summary.
   - `models/<slug_fs>/<engine>/rtx3090/direct/instruction_following_eval.json` (optional, discovered via `rel_qa_md` sibling path) — imports all 30 per-prompt EN/VI verdicts and computes `thinking_exhausted_count`.
2. Ensures a corresponding `benchmark_runs` parent row exists (inserting a placeholder row only when missing, without clobbering an existing runner row).
3. Executes all `INSERT ... ON CONFLICT DO UPDATE` upserts inside a **single SQLite transaction** so concurrent UI readers always see a consistent snapshot.
4. Re-running ingestion is 100% idempotent. The dashboard polls `(master_progress.json mtime, byte_len)` before triggering a sync so idle monitoring performs zero writes.

---

## 4. Desktop UI Views (`crates/bench-app/src/dashboard/`)

1. **Persistent Top Bar**:
   - Run selector dropdown (showing job progress & status), live progress indicator, `Auto-refresh` toggle (`5s` interval), `Sync Now` button, `Open Run Folder` button, and resolved data-directory indicator.
2. **Overview & Live Monitor** *(default landing tab)*:
   - Top KPI cards: Job Progress (`done/total` + status breakdown), Top Instruction-Following score, Fastest Decode throughput, Verified Coding Builds (`VERIFY_PASS` & `HTML_OK + JS_OK`), and Live GPU snapshot.
   - Overall progress bar + per-tier breakdown bars (`tier1_standard`, `tier2_default`, `tier2_custom`, `tier3_ext_default`, `tier3_ext_custom`).
   - Live tail of `runs/<run_id>/master.log` (last 200 lines, filter input, auto-scroll toggle).
   - Compact live GPU isolation strip (all detected GPUs side-by-side) + CLI trigger command reference with one-click copy buttons.
3. **Models & File Paths**:
   - Filterable catalog across Source (`Ollama (/ollama/...)`, `Local GGUF`, `External HDD`), Tier, and substring search (matching slug, display name, quant, architecture, and path).
   - Displays each model's resolved file path alongside a compact `Run Config` summary chip and one-click **Copy** / **Open Dir** actions (never calling blocking `stat()` during rendering so sleeping external HDDs stay spun down).
   - A 4-sub-tab **Model Run Inspector** shows: **Run Config** (per-engine structured Sampling & Catalog, Engine Recipe, GPU Config & Run Env, recipe-variant notice when multiple `ctx_size`/configs ran, and a copyable `llama-server` or `ollama` + `Modelfile` reproduce snippet), **Paths & Notes** (full unwrapped `Model File`, `mmproj`, `Draft Model`, `Config TOML`, and README notes), **Raw (JSON / TOML)** (lazy-cached pretty `recipe_json`, `gpu_config_json`, and `configs/<slug>__<engine>.toml`), and **Suite Runs** (every job across suites/engines for that model).
   - Resolution order (zero hardcoded paths): recorded `trial_results.recipe_json` (`model_source` / `mmproj_path` / `spec_draft_model`) → `GGUF_BASE_DIR` / `EXT_GGUF_BASE_DIR` (from env or `.local-bench-env`) joined with `gguf_rel_path` → `$GGUF_BASE_DIR/<rel>` / `$EXT_GGUF_BASE_DIR/<rel>` placeholder. Models stored only in Ollama (`ollama_existing` or `ollama://` without a local GGUF) are formatted as **`/ollama/<tag>`**.
   - Model paths and quick **Run Config** jump links are also surfaced in **Analytics** (click-to-copy path column, `Cfg` jump button, tooltip), **IF Eval** & **Coding Agents** detail headers, and **A/B Compare** hover tooltips plus an interactive side-by-side **Run Config Diff** panel (highlighting differing sampling, `ctx_size`, KV cache, `draft`, `extra_args`, and `Modelfile` fields).
4. **Throughput & Analytics**:
   - Multi-dimensional filters (Tier, Engine, Suite, Status, substring search).
   - Interactive `egui_plot` **Bar Chart** (selectable metric: `Decode tok/s`, `Prefill tok/s`, `TTFT ms`, `Cold Load ms`, `Peak VRAM MiB`, `Efficiency tok/J`) and **Scatter Plot** (e.g. `Decode tok/s` vs. `IF Score` or `Peak VRAM MiB`).
   - Sortable virtualized `TableBuilder` with click-to-sort headers and non-selected GPU ΔVRAM isolation audit column.
5. **Instruction Following (EN/VI)**:
   - Sortable leaderboard showing Overall (`/30`), English (`/20`), Vietnamese (`/10`), Pass %, **Finished-Only Accuracy** (excluding thinking-budget cutoffs), Thinking-Capped count, and Decode `tok/s`.
   - Master-detail 30-prompt inspector: language & verdict filters (`All`/`EN`/`VI`, `All`/`PASS`/`FAIL`/`Thinking-Capped`), token & reasoning counts, expandable rule-by-rule check results, and lazy-loaded verbatim `prompt.md` + `response.md` side-by-side viewer.
6. **Coding Agents**:
   - Filterable table across Project (`solar3d`, `circuit`), Harness (`opencode`, `zed-acp`), Engine, and Verification status (`VERIFY_PASS`, `HTML_OK + JS_OK`, `Has Files`, `Empty/Failed`).
   - One-click **Open `index.html`** (via system browser / `xdg-open`), **Open `workspace/`**, and inline file picker + source preview pane (capped safely at 256 KiB per file).
7. **A/B Comparisons**:
   - **Default vs. Custom README** pairing (`*-default` vs `*-custom`): grouped bar chart + delta table for Decode `tok/s` (`%` speedup), Peak VRAM delta, IF score delta, and coding verification outcomes.
   - **Engine Comparison (`llama.cpp` vs. `Ollama`)**: side-by-side throughput, cold-load latency, VRAM, and IF score deltas for identical model slugs.
8. **Hardware & Telemetry**:
   - Live 1 Hz multi-GPU & host CPU/RAM/Swap cards and 120-second scrolling `egui_plot` charts.
   - Historical trial replay: select any stored `trial_results` row from SQLite and inspect its recorded `telemetry_samples` (GPU power, temperature, VRAM, and SM utilization over elapsed seconds).

---

## 5. CLI & Entry Points

- `llm-bench-dashboard [--data-dir <dir>] [--run-id <id>] [--refresh-secs 5]` — standalone native desktop binary (also launches with zero flags when `./benchmark-outputs` is present).
- `llm-bench` (no subcommand) or `llm-bench dashboard` — launches the same monitoring-first dashboard.
- `llm-bench gui` — launches the legacy in-GUI runner workbench.
- `llm-bench sync [--data-dir <dir>] [--run-id <id>]` — headless CLI command to sync orchestrator JSON artifacts into `benchmarks.db`.
- `llm-bench model-paths [--data-dir <dir>] [--run-id <id>]` — print resolved model file paths (or `/ollama/<tag>` for Ollama-only models) for a stored run (defaults to the most populated/latest run).
- `llm-bench show-config <model> [--engine <e>] [--run-id <id>] [--raw]` — inspect a model's full run configuration (paths, sampling, recorded engine recipe, GPU config, and copyable reproduce command/snippet; `--raw` outputs JSON).

---

## 6. Verification Strategy

1. **Unit & Integration Tests (`bench-core`)**:
   - Additive migration idempotency on fresh and legacy SQLite DBs.
   - Roundtrip & idempotent ingestion of `master_progress.json`, `reproducibility_master.json`, and `instruction_following_eval.json` (including `thinking_exhausted_count` & `finished_only` math).
   - Typed queries (`load_suite_jobs`, `load_coding_verifications`, `load_if_eval_summaries`, `load_if_eval_items`).
2. **Headless GUI Functional Tests (`bench-app`)**:
   - Drive every single dashboard view (`Overview`, `Analytics`, `InstructionFollowing`, `CodingAgents`, `Compare`, `Hardware`) through real `egui::Context::run` layout frames populated with realistic populated snapshots (and empty snapshots) to verify zero panics, zero table/plot ID collisions, and clean filter/sort/A/B delta state transitions.
3. **Live Linux End-to-End Test**:
   - Run `llm-bench sync --data-dir ./benchmark-outputs` against the live 280+-job run database and verify row counts.
   - Launch `llm-bench-dashboard --data-dir ./benchmark-outputs` under the active Linux Wayland/X11 session (and test `--exit-after-frames` smoke flag if needed for deterministic automated startup/rendering confirmation without leaving a stray window open).
