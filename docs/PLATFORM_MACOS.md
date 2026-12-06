# Platform Plan — P1: macOS (Apple Silicon Primary)

**Status**: Planned (P1) — Architecture & Trait Boundaries Already Prepared

---

## 1. Target Environment
- **Hardware**: Apple Silicon (M1 / M2 / M3 / M4 family, Unified Memory Architecture) — `aarch64-apple-darwin` (primary), Intel x86_64 (best-effort)
- **OS**: macOS 14 Sonoma / macOS 15 Sequoia+
- **GUI**: `eframe`/`egui` renders natively via Cocoa + Metal/OpenGL with Retina HiDPI support.

## 2. Key Architectural Differences vs. Linux

### 2.1 Unified Memory Architecture (UMA) vs. Discrete VRAM
On Apple Silicon, CPU and GPU share a single physical LPDDR pool:
- Instead of discrete GPU VRAM (`vram_used_mib`), macOS exposes:
  - Total physical memory (`sysctl hw.memsize`)
  - Metal recommended max working set (`MTLDevice.recommendedMaxWorkingSetSize`, typically ~66–75% of RAM, tunable via `sysctl iogpu.wired_limit_mb`)
  - Active / Wired / Compressed memory via Mach `host_statistics64`
- **Telemetry Mapping (`bench-telemetry/src/macos.rs`)**:
  - Populate `GpuSnapshot.name` with Apple Silicon SoC name + GPU core count (from IOKit `AGXAccelerator`).
  - Populate `vram_total_mib` with `recommendedMaxWorkingSetSize` and `vram_used_mib` with Metal allocated / wired memory delta.
  - Sample GPU utilization %, GPU power (Watts), ANE power (Watts), and CPU package power (Watts) using **IOReport** (`libIOReport.dylib`, privilege-free — same approach as `macmon`/`mactop`) with an optional `sudo powermetrics` fallback mode.
  - Energy calculation (`tokens_per_joule`) works identically using the exact same trapezoidal integrator in `bench-core`!

### 2.2 MLX Inference Engine (`mlx_lm.server` — macOS P1 Only)
- **Compile-time & Runtime Guard**: Enabled when `cfg!(target_os = "macos")`, returning a clean platform error on Linux/Windows.
- **Discovery**: Auto-detect `mlx_lm.server` / `python3 -m mlx_lm.server` across Homebrew, `uv`, `pyenv`, `conda`, and user-configured virtualenv paths.
- **Recipe Schema** (already defined in `bench-core::MlxRecipe`):
  - `model`: Hugging Face repo ID (e.g., `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit`) or local MLX directory
  - `adapter_path`: optional LoRA adapter
  - `kv_bits` / `kv_group_size`: quantized KV cache on Apple Silicon
  - `max_kv_size` / `prompt_cache_size`
  - `temp`, `top_p`, `max_tokens`, `seed`
- **Lifecycle**: Spawn `mlx_lm.server --model ... --host 127.0.0.1 --port <ephemeral>`, wait for `/v1/models` readiness, stream via `bench-proxy`, terminate process between models to release wired Unified Memory completely.

### 2.3 Ollama & llama.cpp on macOS
- **Ollama**: Runs via Ollama.app (`http://127.0.0.1:11434`), GGUF blobs live under `~/.ollama/models/` (already included in our Ollama GGUF discovery search paths!).
- **llama.cpp**: Installed via `brew install llama.cpp` (`/opt/homebrew/bin/llama-server`) with Metal backend (`-ngl 99` offloads all layers to Metal automatically).

## 3. P1 Implementation Checklist for macOS
1. [ ] Implement `MacOsHardwareBackend` in `crates/bench-telemetry/src/macos.rs` using `IOReport` + `MTLCreateSystemDefaultDevice` (`objc2-metal` or small FFI shim) + `mach2` `host_statistics64`.
2. [ ] Implement `MlxEngine` process lifecycle and `/v1/chat/completions` streaming in `crates/bench-engines/src/mlx.rs`.
3. [ ] Add Homebrew path discovery (`/opt/homebrew/bin`) to `llama-server`, `opencode`, `zed`, `aider`, `goose` auto-detectors.
4. [ ] Verify `open <path>` folder launcher (already wired under `#[cfg(target_os = "macos")]`).
5. [ ] Add GitHub Actions `macos-14` CI job + `.app` bundle (`cargo-bundle`) and `.dmg` packaging script.
