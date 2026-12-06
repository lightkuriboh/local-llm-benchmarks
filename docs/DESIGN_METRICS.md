# Metrics, Timing, Token Accounting & Telemetry Design

> **Goal**: Produce scientifically defensible, reproducible, apples-to-apples local LLM benchmarks — and explain **how** every number is measured and **why** naive measurement methods mislead.

---

## 1. Why Naive LLM Benchmarking Lies

Common mistakes in ad-hoc LLM benchmarks:
1. **Confusing TTFT with Prefill Time**: Time-to-First-Token (`TTFT`) includes HTTP overhead, model loading (if cold), prompt tokenization, prompt evaluation (prefill), AND sampling the 1st output token. Treating `prompt_tokens / TTFT` as prefill speed artificially collapses prefill throughput on cold loads or short prompts!
2. **Counting Streaming Chunks as Tokens**: SSE/NDJSON chunks frequently contain multiple tokens (or 0 tokens for keepalive / tool-call deltas / empty role headers). Estimating `chunks / seconds` can be off by 20–50%.
3. **Averaging Per-Prompt `tok/s` Instead of Weighted Aggregation**: If Prompt A produces 10 tokens at 120 tok/s and Prompt B produces 1,000 tokens at 40 tok/s, the arithmetic mean (80 tok/s) severely overstates actual generation speed (~40.3 tok/s). We compute **both** arithmetic mean/median (for per-prompt distribution) AND **token-weighted aggregate TPS** (`Σ completion_tokens / Σ decode_duration_s`).
4. **Ignoring KV Prefix Cache Reuse**: In multi-turn harness runs or repeated system prompts, `llama.cpp` and `vLLM` reuse cached KV states (`cache_n` / `cached_tokens`). Dividing the *full* `prompt_tokens` by a tiny cached prefill time creates fake "50,000 tok/s prefill" spikes! We explicitly track `cached_prompt_tokens` and compute **effective uncached prefill TPS** alongside gross prefill TPS.
5. **Using Wall-Clock `SystemTime` Instead of Monotonic `Instant`**: NTP adjustments or suspend/resume can jump wall-clock timestamps backwards or forwards. Every duration in `llm-bench` is measured exclusively with Rust's monotonic `std::time::Instant`.
6. **Forgetting Multi-GPU & Energy Dynamics**: On multi-GPU machines (e.g., RTX 3080 Ti 16 GB + RTX 3090 24 GB) or laptops under thermal limits, `tok/s` alone hides VRAM spilling to host RAM, GPU memory-controller bottlenecks, thermal throttling, and power draw.

---

## 2. Complete Metrics Taxonomy

### 2.1 Timing & Latency Metrics (Monotonic Clock + Engine Instrumentation)

All client-side timestamps use `std::time::Instant` captured at the exact byte-boundary of HTTP request/stream events:

```text
t_req_start         t_first_token              t_tok[i]        t_last_token   t_req_end
    │                     │                       │                  │            │
    ├────── TTFT ─────────┤                       │                  │            │
    │  [load] + [prefill] │◄── ITL_1 ──►...◄── ITL_i ──►...          │            │
    │                     ├─────────── Client Decode Span ───────────┤            │
    ├─────────────────────────────── E2E Wall Duration ───────────────────────────┤
```

| Metric | Unit | Source / Formula | What It Reveals |
| :--- | :--- | :--- | :--- |
| `load_duration_ms` | ms | Engine-reported (`ollama.load_duration / 1e6`) or `llama-server` startup readiness time | Cold-start model loading / disk-to-VRAM transfer overhead |
| `ttft_ms` | ms | `t_first_nonempty_delta - t_req_start` | User-perceived responsiveness (includes prefill + first token sample + queue) |
| `prefill_duration_ms` | ms | **Primary**: Engine-reported (`ollama.prompt_eval_duration / 1e6` or `llama.timings.prompt_ms`). **Fallback**: `max(ttft_ms - load_duration_ms, 0)` | Pure prompt ingestion / KV-cache fill compute time |
| `decode_duration_ms` | ms | **Primary**: Engine-reported (`ollama.eval_duration / 1e6` or `llama.timings.predicted_ms`). **Fallback**: `t_last_token - t_first_token` | Pure autoregressive token generation time |
| `e2e_duration_ms` | ms | `t_req_end - t_req_start` (across all turns in a harness trial) | Total elapsed time including tool execution & harness overhead |
| `harness_overhead_ms` | ms | `max(e2e_duration_ms - sum(llm_turn_e2e_ms), 0)` | Time spent outside the LLM (harness logic, file I/O, MCP tools) |
| `tpot_ms` | ms/tok | `decode_duration_ms / max(completion_tokens - 1, 1)` | Average Time Per Output Token (inverse of decode TPS) |
| `itl_mean_ms` | ms | Mean of `Δt_i = t_chunk[i] - t_chunk[i-1]` for non-empty token chunks | Smoothness of streaming output |
| `itl_p50_ms` / `itl_p95_ms` / `itl_p99_ms` | ms | Nearest-rank / linear-interpolated percentiles of chunk `Δt_i` | Tail stutter / GC / OS scheduling / thermal hiccups |
| `itl_stddev_ms` | ms | Sample standard deviation of `Δt_i` | Token delivery jitter |

### 2.2 Throughput Metrics

| Metric | Unit | Formula | Notes |
| :--- | :--- | :--- | :--- |
| `prefill_tps` | tok/s | `uncached_prompt_tokens / (prefill_duration_ms / 1000.0)` | Uses `prompt_tokens - cached_prompt_tokens` when cache info is present to avoid inflated spikes |
| `gross_prefill_tps` | tok/s | `prompt_tokens / (prefill_duration_ms / 1000.0)` | Effective prompt throughput *including* prefix cache benefits |
| `decode_tps` | tok/s | `completion_tokens / (decode_duration_ms / 1000.0)` | Pure generation speed (bandwidth-bound for batch=1) |
| `e2e_tps` | tok/s | `completion_tokens / (e2e_duration_ms / 1000.0)` | Effective user-perceived output rate including prefill & load |

### 2.3 Token Accounting & Provenance

Because different engines report tokens differently, every trial records a `token_count_source` provenance enum:

1. **`EngineExact` (Preferred — P0 for Ollama & llama.cpp)**:
   - **Ollama (`/api/chat` final NDJSON chunk with `done: true`)**:
     - `prompt_tokens = prompt_eval_count`
     - `completion_tokens = eval_count`
   - **llama.cpp (`llama-server /v1/chat/completions` with `stream_options: { include_usage: true }` and `timings_per_token: true`)**:
     - `prompt_tokens = timings.prompt_n` (or `usage.prompt_tokens`)
     - `cached_prompt_tokens = timings.cache_n` (or `usage.prompt_tokens_details.cached_tokens`)
     - `completion_tokens = timings.predicted_n` (or `usage.completion_tokens`)
   - **vLLM / MLX (OpenAI-compatible `stream_options: { include_usage: true }`)**:
     - `usage.prompt_tokens`, `usage.completion_tokens`, `usage.prompt_tokens_details.cached_tokens`
2. **`ReasoningSplit`**:
   - For reasoning/thinking models (`qwen3`, `deepseek-r1`, `gemma4` with `<think>...</think>` or `message.reasoning` / `delta.reasoning_content`), we separate `reasoning_chars` / `reasoning_tokens_est` from `answer_chars`, while keeping `completion_tokens` equal to the true total tokens generated by the engine (since thinking tokens consume real GPU decode time!).
3. **`EstimatedHeuristic` (Fallback only when an engine/proxy omits usage)**:
   - Uses a deterministic byte/word-subword heuristic (`ceil(utf8_bytes / 3.8)` tuned for code+English BPE) and explicitly flags `token_count_source = EstimatedHeuristic` in the UI & DB so estimated numbers are never silently mixed with exact engine counts!

### 2.4 Hardware Utilization & Energy Metrics

During every trial, `bench-telemetry` spawns an async sampler (default **250 ms** interval, 4 Hz — low enough to add <0.2% CPU overhead while capturing 40+ points on a 10-second run).

#### Per-GPU Metrics (Supports Multi-GPU Systems Natively)
Collected via **NVML** (`nvml-wrapper` → `libnvidia-ml.so.1`) on Linux/Windows, with `nvidia-smi` fallback and AMD sysfs support:
- `vram_used_mib` (baseline pre-trial, mean during trial, peak, and `vram_delta_mib = peak - baseline`)
- `vram_total_mib` and `vram_util_pct`
- `gpu_util_pct` (SM compute utilization: mean, peak)
- `mem_util_pct` (VRAM memory controller utilization: mean, peak — **crucial diagnostic**: high `mem_util_pct` + moderate `gpu_util_pct` confirms memory-bandwidth-bound decode; high `gpu_util_pct` confirms compute-bound prefill!)
- `power_watts` (instantaneous GPU board power via `nvmlDeviceGetPowerUsage`, mean & peak)
- `temp_celsius` (peak die temperature)
- `gpu_clock_mhz` & `mem_clock_mhz` (detects thermal/power clock throttling!)

#### Host System Metrics (`sysinfo` / `/proc`)
- `cpu_util_pct` (mean, peak — immediately catches accidental CPU layer offloading!)
- `ram_used_mib` (baseline, peak, delta)
- `swap_used_mib` (peak — warns if model spilled into swap!)

#### Derived Energy & Efficiency Metrics
Using **trapezoidal numerical integration** over the timestamped GPU power samples (summed across active GPUs):

$$E_{\text{trial}} \text{ (Joules)} = \sum_{k=1}^{N-1} \frac{P(t_{k-1}) + P(t_k)}{2} \cdot (t_k - t_{k-1})$$

From $E_{\text{trial}}$ we derive:
- **`total_energy_joules`**: Total GPU energy consumed by the trial (J)
- **`tokens_per_joule`**: `completion_tokens / total_energy_joules` — *the gold-standard hardware efficiency metric for local LLMs*
- **`joules_per_1k_tokens`**: `1000.0 * total_energy_joules / completion_tokens`
- **`tokens_per_watt`**: `decode_tps / mean_total_gpu_power_watts`
- **`tokens_per_gb_vram`**: `decode_tps / (peak_total_vram_mib / 1024.0)`

### 2.5 Agentic / Harness & Workspace Quality Proxies

When running prompts with system-prompt isolation or external harnesses:
- `llm_turns`: Number of LLM API round-trips intercepted by `bench-proxy`
- `tool_calls_count`: Total tool/function invocations requested by the model
- `mcp_tool_duration_ms`: Time spent executing MCP tools (when MCP client is active)
- `output_files_created`: Count of files written into the trial's isolated `workspace/`
- `output_bytes_written`: Total bytes written into `workspace/`
- `status`: `Succeeded` | `Failed` | `Timeout` | `Cancelled`

---

## 3. Aggregation Formulas (Across a Prompt List / Suite)

For each unique `(model_id, config_name, harness_name)` within a benchmark run:

| Aggregated Metric | Formula | Why |
| :--- | :--- | :--- |
| `weighted_decode_tps` | $\frac{\sum \text{completion\_tokens}_i}{\sum \text{decode\_duration\_s}_i}$ | True overall generation throughput across variable-length responses |
| `weighted_prefill_tps` | $\frac{\sum \text{uncached\_prompt\_tokens}_i}{\sum \text{prefill\_duration\_s}_i}$ | True overall prefill throughput weighted by prompt size |
| `mean_decode_tps`, `p50_decode_tps`, `p95_decode_tps`, `min_decode_tps`, `max_decode_tps`, `stddev_decode_tps` | Standard descriptive statistics over succeeded trials | Shows consistency vs. variance across prompt types (short Q&A vs. long coding) |
| `mean_ttft_ms`, `p50_ttft_ms`, `p95_ttft_ms` | Latency distribution across prompts | Captures worst-case responsiveness |
| `mean_itl_p95_ms` | Mean of per-trial p95 inter-token latency | Captures streaming smoothness across the suite |
| `total_energy_joules` & `agg_tokens_per_joule` | $\sum E_i$ and $\frac{\sum \text{completion\_tokens}_i}{\sum E_i}$ | True suite-level energy efficiency |
| `peak_vram_mib` | $\max_i(\text{peak\_vram\_mib}_i)$ | Worst-case VRAM footprint across the entire prompt list |
| `success_rate_pct` | $100 \times \frac{\text{succeeded}}{\text{attempted}}$ | Reliability / OOM / timeout stability |

---

## 4. Reproducibility Controls

To ensure fair comparisons across `Model × Config` pairs:
1. **Fixed Seed**: Default `seed = 42`, `temperature = 0.0` (or user-configured) recorded in `metadata.json`.
2. **Optional Warmup Trial**: Configurable `warmup_runs` (default 0 for quick runs, recommended 1 for publication benchmarks) executes a short dummy prompt before timing starts so CUDA kernels / mmap pages are resident.
3. **Cooldown Delay**: Configurable `cooldown_ms` between models (default 1000 ms) after VRAM flush to let GPU clocks/thermals settle.
4. **Environment Fingerprint**: Every run snapshots CPU model, GPU models & driver versions, OS kernel, Ollama/llama-server binary version, and exact CLI flags into `benchmark_runs.environment_json`.
