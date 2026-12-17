# Agentic Harnesses, Workspace Isolation, Skills & MCP Design

---

## 1. Why Leverage Existing Harnesses First?

Building a full coding agent harness from scratch (file editing ASTs, diff patching, LSP diagnostics, shell sandboxing, context compaction, permission prompts) is an entire product of its own — and developers want to know how local models perform inside the **actual harnesses they use daily** (OpenCode, Zed, Kilo, Cline, Aider, Goose, Codex, Claude Code).

`llm-bench` separates concerns cleanly:
- **`bench-engines`** owns inference engine lifecycle & recipes (`Ollama`, `llama.cpp`, `vLLM`, `MLX`).
- **`bench-proxy`** owns exact LLM telemetry interception (works identically across *every* harness!).
- **`bench-harness`** owns invoking the harness inside an isolated workspace with injected config pointing at `bench-proxy`.
- **`bench-mcp`** owns MCP Server (exposing benchmarks to agents) and MCP Client (giving models/harnesses benchmarkable tools).

---

## 2. Harness Priority & Selection Rationale

### P0 Harnesses (Implemented & Verified Now)
1. **`direct` (Built-in Streaming Baseline)**
   - *Why*: Zero harness noise. Isolates raw engine + model + recipe performance (prefill, decode, ITL, VRAM, energy) and optionally runs a clean multi-turn MCP tool-calling loop.
2. **`opencode` (OpenCode CLI — P0)**
   - *Why*: Fast, terminal-native open-source agentic coding harness with first-class non-interactive mode (`opencode -c <workspace> -p "<prompt>" -f json`), custom OpenAI-compatible/Ollama provider config, and native MCP support.
   - *Integration*: Before launching `opencode`, `bench-harness` writes an isolated project `.opencode.json` / environment variables pointing its provider base URL to `http://127.0.0.1:<proxy_port>/v1` (or Ollama endpoint), sets `CWD` to the trial's isolated `workspace/`, injects the rendered benchmark system prompt, captures stdout/stderr to `harness.log`, and reads exact multi-turn LLM metrics from `bench-proxy`.
3. **`zed` & `zed-acp` (Zed Editor & Agent Client Protocol — P0)**
   - *Why*: Zed is Rust-native and pioneered **ACP (Agent Client Protocol)** — an open JSON-RPC 2.0 over stdio standard used by Zed's external agent registry (`~/.local/share/zed/external_agents/registry/`).
   - *Two Modes*:
     - **`zed-acp` (Headless Automated)**: Spawns any ACP-compatible agent binary (such as `opencode`, `kilo`, `goose`, `corust-agent`, `mistral-vibe` from Zed's registry or user config) over stdio JSON-RPC (`initialize` → `session/new` → `session/prompt`) with environment pointing to `bench-proxy` and `cwd` locked to `workspace/`. Fully automated, zero UI interaction required!
     - **`zed-workspace` (Interactive Guided Launch)**: Generates an isolated `.zed/settings.json` inside `workspace/` configuring `language_models.openai_compatible` / `language_models.ollama` to point at `http://127.0.0.1:<proxy_port>`, opens `zed --new --wait <workspace>` (plus a `BENCHMARK_PROMPT.md` file), and records all live turns through `bench-proxy` until the user closes the Zed window or clicks "Finish Trial".

### P1 Recommended Agentic Harnesses (Pre-configured Templates & Adapters)
Why we chose these specific harnesses as our recommended P1 roster:
4. **`aider` (Recommended #1 for Reproducible Headless Coding Evals)**
   - *Why*: Arguably the cleanest headless coding benchmark harness available (`aider --model openai/<model> --openai-api-base <proxy_url>/v1 --yes-always --no-auto-commits --message "<prompt>"`). Deterministic exit codes, built-in repo map, clean diff outputs in `workspace/`, zero TUI hangs.
5. **`kilo` (Kilo Code CLI — User Requested)**
   - *Why*: Strong open-source fork/evolution of Roo/Cline architecture with structured modes (Architect / Code / Debug), MCP support, and OpenAI-compatible local endpoints (also present in Zed's ACP registry!).
6. **`cline` (Cline CLI — User Requested)**
   - *Why*: Widely adopted Plan/Act coding agent with rich tool use and strong community benchmarks against local Qwen/Gemma/DeepSeek coding models.
7. **`goose` (Block's Rust Agent Harness)**
   - *Why*: Pure-Rust, MCP-native CLI agent (`goose run --text "<prompt>"`), natively speaks OpenAI-compatible endpoints (`OPENAI_HOST=<proxy_url>`) and connects directly to MCP servers — an ideal companion to test **local LLM + MCP tool calling**.
8. **`codex` (OpenAI Codex CLI)** & **`claude` (Claude Code via Anthropic/OpenAI adapter)**
   - *Why*: High-signal real-world coding harnesses; Codex CLI supports custom OpenAI-compatible providers (`--config model_providers...`), letting developers compare how local models behave under SOTA agent scaffolds.
9. **`custom` (User-Defined Command Template)**
   - *Why*: Future-proof escape hatch. Users can configure any binary, args, env vars, and optional config-file template using placeholders:
     `{{proxy_url}}`, `{{proxy_openai_url}}`, `{{proxy_ollama_url}}`, `{{model}}`, `{{workspace}}`, `{{prompt}}`, `{{prompt_file}}`, `{{system_prompt}}`, `{{system_prompt_file}}`.

---

## 3. System Prompt & Output Workspace Isolation

Every benchmark suite has a configurable **System Prompt Template** (editable in the GUI and TOML config). The default isolation prompt is:

```text
You are being evaluated in an automated local LLM benchmark.
- Assigned Workspace Directory: {{workspace_dir}}
- Model Under Test: {{model}} (Config: {{config}})
- Prompt ID: {{prompt_id}}

Strict Isolation & Output Rules:
1. Perform all file creation and edits strictly inside {{workspace_dir}}. Do not read or modify files outside this directory.
2. Produce self-contained, complete solutions without asking follow-up questions.
3. If writing code without filesystem tools, emit complete runnable code blocks clearly labeled with their target relative file path (e.g., `// file: src/main.rs`).
```

### Workspace Isolation Guarantees
1. Every `(run_id, model, config, harness, prompt)` gets its own freshly created directory:
   `<data_dir>/runs/<run_id>/<model>__<config>__<harness>/<idx>_<prompt_slug>/workspace/`
2. Optional **Seed Template Directory**: A prompt can specify `seed_dir` (e.g., a starter repo with failing tests). Before the trial starts, `bench-runner` deep-copies `seed_dir` into `workspace/`, hashes every initial file, and after the trial scans `workspace/` to compute:
   - `files_created`
   - `files_modified`
   - `output_bytes_written`
3. Every trial's `output_dir` and `workspace_dir` absolute paths are stored in SQLite (`trial_results.output_dir`) so the Desktop UI's **Output Inspector** can browse files, render `response.md`, inspect `proxy_trace.jsonl`, and launch the OS file manager (`xdg-open` / `open` / `explorer.exe`) in one click.

---

## 4. Skills & Prompt Suite Packaging

Prompts and evaluation rules are stored as portable TOML/JSON **Prompt Suites** (`configs/prompts.example.toml`) with optional **Skill / Instruction Bundles**:
- A suite can reference Markdown skill/instruction files (e.g., `skills/rust-coding-standards.md`), whose content is deterministically composed into the system prompt before `bench-runner` executes.
- Every skill file's SHA-256 hash is recorded in `benchmark_runs.config_snapshot_json` so you always know *which* system prompt / skill revision produced a given benchmark score.

---

## 5. MCP (Model Context Protocol) Architecture

`bench-mcp` implements MCP JSON-RPC 2.0 over newline-delimited `stdio` (`2024-11-05` / `2025-03-26` compatible) in pure Rust with zero external runtime dependencies.

### 5.1 Built-in MCP Server (`llm-bench mcp-serve`)

Any MCP host (Zed, OpenCode, Claude Code, Goose, Antigravity) can register:

```json
{
  "mcpServers": {
    "llm-bench": {
      "command": "/path/to/llm-bench",
      "args": ["mcp-serve"]
    }
  }
}
```

#### Exposed Tools
| Tool Name | Arguments | Returns |
| :--- | :--- | :--- |
| `list_models` | `{ engine?: "ollama" \| "llamacpp" \| "all" }` | Live discovered Ollama models + local GGUF blobs & saved recipes |
| `get_hardware_status` | `{}` | Live per-GPU VRAM/util/power/temp/clocks + CPU/RAM/swap snapshot |
| `list_recipes` | `{}` | All configured `llama.cpp`, `vLLM`, `MLX`, and `Ollama` recipes |
| `list_harnesses` | `{}` | All configured harness adapters and binary availability status |
| `run_benchmark` | `{ models: [...], prompts?: [...], suite_id?: string, run_id?, mmproj?, ctx_size?, harness?, system_prompt?, max_tokens?, temperature?, gpu_preset?, gpu_configs?, images? }` | Executes sequential benchmark, stores in SQLite, returns full per-trial + aggregated metrics & output folder paths |
| `list_runs` | `{ limit?: number }` | Recent benchmark runs from SQLite with summary stats |
| `get_run_metrics` | `{ run_id: string, include_trials?: bool }` | Aggregated leaderboard, `suite_jobs`, `if_eval_summaries`, annotation count, and (when `include_trials` is true, default) full per-prompt trials |
| `compare_runs` | `{ run_ids: string[] }` | Cross-run / cross-model comparison table (TPS, prefill, TTFT, VRAM, tok/J) |
| `inspect_output` | `{ trial_id: string, include_response?: bool }` | Resolved output folder path, annotation (stars/note/tags), workspace file manifest, prompt, response, and proxy trace summary |
| `list_suites` | `{}` | Saved prompt suites & imported datasets stored in SQLite (with prompt & agentic counts) |
| `import_dataset` | `{ file: string, name?, save?: bool, out_toml? }` | Imports `.toml`, `.toml.template`, `.jsonl`, `.json`, `.csv`, or `.tsv` into a `PromptSuite`, optionally saving to SQLite or writing TOML |
| `annotate_result` | `{ run_id: string, target_key: string, stars?: 0..5, note?, tags?, kind? }` | Upserts (or clears when 0 + empty) a 0–5 star rating, note, and tags in SQLite |
| `list_annotations` | `{ run_id: string, min_stars?: 0..5 }` | Lists stored inspection ratings, notes, and tags for a run |

#### Exposed Resources
- `bench://hardware` — live JSON hardware snapshot
- `bench://runs` — JSON list of stored benchmark runs
- `bench://recipes` — JSON list of configured engine recipes
- `bench://suites` — JSON list of saved task suites & imported datasets

### 5.2 Built-in MCP Client (For Tool-Use Benchmarking & Harness Injection)

Users can register external stdio MCP servers (e.g., filesystem, git, sqlite, calculator) in `llm-bench`:
1. **In Direct Mode**: `bench-mcp::McpClient` spawns the configured MCP server(s), calls `initialize` + `tools/list`, converts MCP tool schemas to OpenAI/Ollama `tools` JSON definitions, executes `tools/call` when the model emits tool calls, and measures **both LLM inference time and MCP tool execution time** separately.
2. **In External Harness Mode**: `bench-harness` serializes the enabled MCP server entries into the harness's native config (`opencode.json`, `.zed/settings.json`, Goose profile) so the agent harness has the exact same toolset across every tested model!
