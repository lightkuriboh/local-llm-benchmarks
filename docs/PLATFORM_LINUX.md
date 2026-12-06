# Platform Plan — P0: Linux (Ubuntu 24.04+ First)

**Status**: Active / Implemented in P0

---

## 1. Target Environment
- **Primary Distro**: Ubuntu 24.04 LTS (Noble) and derivatives (Zorin OS 18+, Pop!_OS, Linux Mint 22)
- **Display Servers**: Wayland (native) and X11/XWayland via `eframe`/`winit`
- **Architectures**: `x86_64` (primary), `aarch64` (secondary)

## 2. Inference Engines on Linux
- **Ollama (P0)**:
  - Default endpoint: `http://127.0.0.1:11434` (configurable via `OLLAMA_HOST`).
  - HTTP client explicitly sets `.no_proxy()` on loopback URLs to avoid `HTTP_PROXY` interference.
  - Model GGUF manifest lookup checks both `/usr/share/ollama/.ollama/models` (systemd service default) and `$HOME/.ollama/models` (user daemon default).
- **llama.cpp (P0)**:
  - Auto-detects `llama-server` on `$PATH`, `$LLAMA_CPP_HOME/bin/llama-server`, `$LLAMA_CPP_HOME/build/bin/llama-server`, and `$HOME/.llama.cpp/bin/llama-server`.
  - Preserves `LD_LIBRARY_PATH` (including CUDA `/usr/local/cuda/lib64` and `llama-server`'s parent directory for `libggml-cuda.so` / `libllama.so`).
  - Supports multi-GPU tuning via `--tensor-split`, `--split-mode`, `-ngl`, `-fa`, `-ctk`, `-ctv`, `-b`, `-ub`, `--load-mode`.
- **vLLM (P1)**:
  - Linux CUDA / ROCm primary platform (`vllm serve <model> --port <port>`).
  - Supports tensor parallelism (`--tensor-parallel-size`), KV cache dtype, prefix caching, and Prometheus `/metrics` scraping.

## 3. Hardware Telemetry on Linux
1. **NVIDIA GPUs (Primary)**: `nvml-wrapper` dynamically `dlopen`s `libnvidia-ml.so.1` — zero compile-time CUDA SDK dependency, sub-millisecond polling across multiple GPUs (e.g. RTX 3080 Ti + RTX 3090).
2. **NVIDIA Fallback**: `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` if NVML library path differs.
3. **AMD ROCm GPUs (Secondary)**: Reads `/sys/class/drm/card*/device/gpu_busy_percent`, `mem_info_vram_used`, `mem_info_vram_total`, and `hwmon/hwmon*/power1_average` & `temp1_input`.
4. **Host CPU / RAM / Swap**: `sysinfo` crate reading `/proc/stat` and `/proc/meminfo`.

## 4. File System, Processes & Packaging
- **Data Directory**: `$XDG_DATA_HOME/llm-bench` (default `~/.local/share/llm-bench`), overrideable via `LLM_BENCH_DATA_DIR` or `--data-dir`.
- **Open Output Folder**: `xdg-open <path>` detached child process.
- **Process Cleanup**: `SIGTERM` followed by grace period (3s) and `SIGKILL` to prevent orphaned `llama-server` GPU allocations.
- **Build & Runtime Deps on Ubuntu**:
  - Build: Rust toolchain (`rustup`), `build-essential`, `pkg-config`, `libx11-dev` (already standard on Ubuntu dev machines).
  - Runtime: `libGL.so.1` / `libEGL.so.1`, `libwayland-client.so.0` or `libX11.so.6`, `libxkbcommon.so.0` (all pre-installed on Ubuntu Desktop).
- **Future Distribution**: `.deb` via `cargo-deb` and portable `AppImage`.
