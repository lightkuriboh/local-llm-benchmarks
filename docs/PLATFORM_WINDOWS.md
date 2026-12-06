# Platform Plan — P3: Windows 11

**Status**: Planned (P3) — Architecture & Trait Boundaries Already Prepared

---

## 1. Target Environment
- **OS**: Windows 11 (23H2+) / Windows 10 (64-bit, `x86_64-pc-windows-msvc`)
- **GUI**: `eframe`/`egui` renders natively via Win32 + WGL/DirectX (angle/wgpu), zero WebView2 runtime coupling.

## 2. Key Architectural Differences vs. Linux

### 2.1 Hardware Telemetry (`bench-telemetry/src/windows.rs`)
- **NVIDIA GPUs (Primary)**: `nvml-wrapper` supports Windows natively by loading `nvml.dll` from `%SystemRoot%\System32\nvml.dll` or `%ProgramFiles%\NVIDIA Corporation\NVSMI\nvml.dll` — virtually identical code path to Linux!
- **AMD / Intel GPUs (Secondary)**: Use `windows` crate with:
  - `IDXGIAdapter3::QueryVideoMemoryInfo` for dedicated + shared VRAM usage
  - Performance Data Helper (`PDH`) counters `\GPU Engine(*)\Utilization Percentage` for compute/copy engine utilization
- **Host CPU / RAM / Pagefile**: `sysinfo` crate (`GlobalMemoryStatusEx`).

### 2.2 Process Lifecycle & Orphan Prevention
- Unlike POSIX `SIGTERM`, Windows processes lack graceful console signals when spawned detached.
- **Solution**: Wrap every spawned `llama-server.exe` and external harness process inside a **Win32 Job Object** (`CreateJobObjectW` + `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` + `AssignProcessToJobObject`). If `llm-bench` exits or crashes, Windows automatically terminates all child servers and frees GPU VRAM immediately.

### 2.3 Inference Engines & Paths on Windows
- **Ollama**: Runs as a Windows tray app at `http://127.0.0.1:11434`; GGUF blobs live at `%USERPROFILE%\.ollama\models\`.
- **llama.cpp**: Supports CUDA (`llama-server.exe` with `cublas`/`cudart` DLLs), Vulkan, and SYCL builds; discovery searches `%PATH%`, `%LLAMA_CPP_HOME%`, and `%LOCALAPPDATA%\llama.cpp`.
- **vLLM**: Not natively supported on Win32; P3 plan adds optional **WSL2 bridge mode** (`wsl.exe -e vllm serve ...` forwarding localhost port).
- **MLX**: Disabled (`macOS only`).

### 2.4 Data Directories & Path Handling
- **Data Directory**: `%LOCALAPPDATA%\llm-bench` via `directories` crate.
- **Open Output Folder**: `explorer.exe <path>` (already wired under `#[cfg(target_os = "windows")]`).
- **Path Lengths**: Enforce short deterministic slugs (`<= 40 chars`) for `<model_slug>__<config_slug>` directories so nested `workspace/` paths never hit Windows `MAX_PATH` (260 chars).

## 3. P3 Implementation Checklist for Windows
1. [ ] Enable `nvml-wrapper` Windows target + add DXGI/PDH fallback in `crates/bench-telemetry/src/windows.rs`.
2. [ ] Implement Win32 Job Object guard for child `llama-server.exe` and harness processes in `crates/bench-engines` & `crates/bench-harness`.
3. [ ] Add PowerShell / `cmd.exe` command quoting & `.exe` binary discovery for harnesses (`opencode.exe`, `aider.exe`, `goose.exe`, `zed.exe`).
4. [ ] Test `explorer.exe` folder opening and Windows Firewall loopback prompts on `127.0.0.1`.
5. [ ] Add GitHub Actions `windows-latest` CI job + `.msi` (`cargo-wix`) and WinGet manifest.
