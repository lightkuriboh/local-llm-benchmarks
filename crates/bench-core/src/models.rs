use anyhow::{anyhow, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Default benchmark isolation system prompt template.
pub const DEFAULT_SYSTEM_PROMPT: &str = "\
You are being evaluated in an automated local LLM benchmark.
- Assigned Workspace Directory: {{workspace_dir}}
- Model Under Test: {{model}} (Config: {{config}})
- Prompt ID: {{prompt_id}}

Strict Isolation & Output Rules:
1. Perform all file creation and edits strictly inside {{workspace_dir}}. Do not read or modify files outside this directory.
2. Produce self-contained, complete solutions without asking follow-up questions.
3. If responding without filesystem tools, emit complete runnable code blocks clearly labeled with their target relative file path (e.g., `// file: src/main.rs`).";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineKind {
    Ollama,
    LlamaCpp,
    Vllm,
    Mlx,
}

impl EngineKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Ollama => "ollama",
            Self::LlamaCpp => "llamacpp",
            Self::Vllm => "vllm",
            Self::Mlx => "mlx",
        }
    }

    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Ollama => "Ollama (P0)",
            Self::LlamaCpp => "llama.cpp (P0)",
            Self::Vllm => "vLLM (P1)",
            Self::Mlx => "MLX (P1 macOS)",
        }
    }

    pub fn is_supported_on_current_os(&self) -> bool {
        !matches!(self, Self::Mlx) || cfg!(target_os = "macos")
    }
}

impl std::fmt::Display for EngineKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    pub max_tokens: u32,
    pub seed: Option<i64>,
    pub repeat_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            min_p: None,
            max_tokens: 512,
            seed: Some(42),
            repeat_penalty: None,
            presence_penalty: None,
        }
    }
}

/// Directory organization for trial output artifacts under `<data_dir>/runs/<run_id>/`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WorkspaceLayout {
    /// Human-navigable hierarchy:
    /// `models/<model>/<engine>/<config>/<harness>/<task>/workspace/`
    #[default]
    Hierarchical,
    /// Legacy flat combo folder: `<engine>__<model>__<config>__<harness>/<nn>_<task>/workspace/`
    LegacyFlat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GpuSelectionMode {
    /// Inherit system default (all visible GPUs without explicit env isolation)
    #[default]
    Auto,
    /// Pin strictly to a single GPU (hides all non-selected GPUs via CUDA/HIP/ROCR/Vulkan env vars)
    Single,
    /// Pin to an explicit multi-GPU set with fine-grained split/scheduling parameters
    Multi,
    /// Force CPU-only inference (hides all GPUs via empty visible device lists)
    CpuOnly,
}

impl GpuSelectionMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Single => "single",
            Self::Multi => "multi",
            Self::CpuOnly => "cpu_only",
        }
    }
}

/// First-class GPU isolation & multi-GPU tuning configuration applied to inference engines
/// (Ollama isolated server, llama.cpp, vLLM) and recorded alongside every trial result.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct GpuRunConfig {
    /// Human-readable configuration profile label (e.g. "gpu0-rtx-3080-ti", "multi-gpu-layer")
    #[serde(default)]
    pub profile_name: String,
    /// Isolation mode: Auto, Single, Multi, or CpuOnly
    #[serde(default)]
    pub mode: GpuSelectionMode,
    /// Physical NVML / PCI-bus-ordered GPU indices to expose (e.g. [0], [1], [0, 1])
    #[serde(default)]
    pub gpu_indices: Vec<u32>,
    /// Optional explicit NVML GPU UUIDs (immune to CUDA vs NVML device ordering differences)
    #[serde(default)]
    pub gpu_uuids: Vec<String>,
    /// Primary GPU index *within the visible selected subset* (default 0)
    #[serde(default)]
    pub main_gpu: Option<u32>,
    /// Multi-GPU split strategy for llama.cpp: "none", "layer", or "row"
    #[serde(default)]
    pub split_mode: Option<String>,
    /// Relative tensor split weights across selected GPUs (e.g. "0.40,0.60")
    #[serde(default)]
    pub tensor_split: Option<String>,
    /// For Ollama multi-GPU: spread layers across all visible GPUs (`OLLAMA_SCHED_SPREAD=1`)
    #[serde(default)]
    pub sched_spread: Option<bool>,
    /// GPU VRAM overhead reserve in MiB (`OLLAMA_GPU_OVERHEAD`, converted to bytes)
    #[serde(default)]
    pub gpu_overhead_mib: Option<u64>,
    /// Flash Attention toggle (`OLLAMA_FLASH_ATTENTION` / llama.cpp `-fa`)
    #[serde(default)]
    pub flash_attention: Option<bool>,
    /// KV cache quantization type (`f16`, `q8_0`, `q4_0`) for Ollama (`OLLAMA_KV_CACHE_TYPE`) / llama.cpp
    #[serde(default)]
    pub kv_cache_type: Option<String>,
    /// Parallel request slots (`OLLAMA_NUM_PARALLEL`)
    #[serde(default)]
    pub num_parallel: Option<u32>,
    /// Additional engine-level environment variables for fine-grained GPU/runtime tuning
    #[serde(default)]
    pub extra_env: BTreeMap<String, String>,
}

fn short_gpu_slug(name: &str) -> String {
    let cleaned = name
        .replace("NVIDIA GeForce ", "")
        .replace("NVIDIA ", "")
        .replace("AMD Radeon ", "")
        .replace("Laptop GPU", "laptop");
    crate::workspace::slugify(&cleaned, 24)
}

impl GpuRunConfig {
    pub fn auto() -> Self {
        Self {
            profile_name: "gpu-auto".to_string(),
            mode: GpuSelectionMode::Auto,
            ..Default::default()
        }
    }

    pub fn cpu_only() -> Self {
        Self {
            profile_name: "cpu-only".to_string(),
            mode: GpuSelectionMode::CpuOnly,
            split_mode: Some("none".to_string()),
            sched_spread: Some(false),
            ..Default::default()
        }
    }

    /// Build a single-GPU isolated configuration with default hyperparameters tuned to the GPU's VRAM spec.
    pub fn single_from_snapshot(gpu: &GpuSnapshot) -> Self {
        let slug = short_gpu_slug(&gpu.name);
        let profile_name = if slug.is_empty() {
            format!("gpu{}", gpu.index)
        } else {
            format!("gpu{}-{}", gpu.index, slug)
        };
        let is_high_vram = gpu.vram_total_mib >= 20_480.0;
        let is_laptop = gpu.name.to_ascii_lowercase().contains("laptop");
        Self {
            profile_name,
            mode: GpuSelectionMode::Single,
            gpu_indices: vec![gpu.index],
            gpu_uuids: gpu.uuid.iter().cloned().collect(),
            main_gpu: Some(0), // Inside isolated 1-GPU view, selected GPU is always local device 0
            split_mode: Some("none".to_string()),
            tensor_split: None,
            sched_spread: Some(false),
            gpu_overhead_mib: Some(if is_laptop { 512 } else { 256 }),
            flash_attention: Some(true),
            kv_cache_type: Some(if is_high_vram { "f16" } else { "q8_0" }.to_string()),
            num_parallel: Some(1),
            extra_env: BTreeMap::new(),
        }
    }

    /// Build a multi-GPU configuration with VRAM-proportional `tensor_split` and largest-VRAM `main_gpu`.
    pub fn multi_from_snapshots(
        gpus: &[GpuSnapshot],
        split_mode: &str,
        profile_name: impl Into<String>,
    ) -> Self {
        let indices: Vec<u32> = gpus.iter().map(|g| g.index).collect();
        let uuids: Vec<String> = gpus.iter().filter_map(|g| g.uuid.clone()).collect();
        let total_vram: f64 = gpus.iter().map(|g| g.vram_total_mib.max(1.0)).sum();
        let tensor_split = if gpus.len() >= 2 && total_vram > 0.0 {
            let weights: Vec<String> = gpus
                .iter()
                .map(|g| format!("{:.2}", g.vram_total_mib.max(1.0) / total_vram))
                .collect();
            Some(weights.join(","))
        } else {
            None
        };
        let main_gpu_pos = gpus
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.vram_total_mib.total_cmp(&b.vram_total_mib))
            .map(|(pos, _)| pos as u32)
            .unwrap_or(0);

        Self {
            profile_name: profile_name.into(),
            mode: if indices.len() <= 1 {
                GpuSelectionMode::Single
            } else {
                GpuSelectionMode::Multi
            },
            gpu_indices: indices,
            gpu_uuids: if uuids.len() == gpus.len() {
                uuids
            } else {
                Vec::new()
            },
            main_gpu: Some(main_gpu_pos),
            split_mode: Some(split_mode.to_string()),
            tensor_split,
            sched_spread: Some(gpus.len() >= 2),
            gpu_overhead_mib: Some(256),
            flash_attention: Some(true),
            // Prefer f16 KV when combined multi-GPU VRAM >= 24 GiB to avoid Q8_0 KV dequantization overhead
            kv_cache_type: Some(if total_vram >= 24_576.0 { "f16" } else { "q8_0" }.to_string()),
            num_parallel: Some(1),
            extra_env: BTreeMap::new(),
        }
    }

    /// True if this config requires explicit process-level GPU isolation or engine-level env overrides.
    pub fn requires_isolated_env(&self) -> bool {
        self.mode != GpuSelectionMode::Auto
            || self.sched_spread.is_some()
            || self.gpu_overhead_mib.is_some()
            || self.flash_attention.is_some()
            || self.kv_cache_type.is_some()
            || self.num_parallel.is_some()
            || !self.extra_env.is_empty()
    }

    /// Populate `gpu_uuids` from detected hardware snapshots when only `gpu_indices` were specified.
    pub fn resolve_uuids(&mut self, detected_gpus: &[GpuSnapshot]) {
        if self.gpu_indices.is_empty() || self.gpu_uuids.len() == self.gpu_indices.len() {
            return;
        }
        let mut resolved = Vec::with_capacity(self.gpu_indices.len());
        for &idx in &self.gpu_indices {
            if let Some(uuid) = detected_gpus
                .iter()
                .find(|g| g.index == idx)
                .and_then(|g| g.uuid.clone())
            {
                resolved.push(uuid);
            } else {
                return;
            }
        }
        self.gpu_uuids = resolved;
    }

    /// Return the value for `CUDA_VISIBLE_DEVICES` (prefers NVML UUIDs when available to eliminate
    /// PCI-bus vs CUDA-fastest-first ordering mismatches).
    pub fn cuda_visible_devices_value(&self) -> Option<String> {
        match self.mode {
            GpuSelectionMode::Auto => None,
            GpuSelectionMode::CpuOnly => Some(String::new()),
            GpuSelectionMode::Single | GpuSelectionMode::Multi => {
                if !self.gpu_uuids.is_empty() && self.gpu_uuids.len() == self.gpu_indices.len() {
                    Some(self.gpu_uuids.join(","))
                } else if !self.gpu_indices.is_empty() {
                    Some(
                        self.gpu_indices
                            .iter()
                            .map(|i| i.to_string())
                            .collect::<Vec<_>>()
                            .join(","),
                    )
                } else {
                    None
                }
            }
        }
    }

    /// Resolve `main_gpu` to the 0-based local ordinal inside the isolated process's visible GPU set.
    pub fn local_main_gpu(&self) -> Option<u32> {
        let mg = self.main_gpu?;
        if self.gpu_indices.is_empty() {
            return Some(mg);
        }
        if (mg as usize) < self.gpu_indices.len() {
            Some(mg)
        } else {
            self.gpu_indices
                .iter()
                .position(|&idx| idx == mg)
                .map(|p| p as u32)
                .or(Some(0))
        }
    }

    /// Return numeric GPU index CSV for backends that take integer device ordinals (`HIP_VISIBLE_DEVICES`,
    /// `ROCR_VISIBLE_DEVICES`, `GGML_VK_VISIBLE_DEVICES`).
    pub fn numeric_visible_devices_value(&self) -> Option<String> {
        match self.mode {
            GpuSelectionMode::Auto => None,
            GpuSelectionMode::CpuOnly => Some(String::new()),
            GpuSelectionMode::Single | GpuSelectionMode::Multi => {
                if self.gpu_indices.is_empty() {
                    None
                } else {
                    Some(
                        self.gpu_indices
                            .iter()
                            .map(|i| i.to_string())
                            .collect::<Vec<_>>()
                            .join(","),
                    )
                }
            }
        }
    }

    /// Compute the full set of process environment variables enforcing GPU visibility isolation
    /// and runtime GPU hyperparameters for spawned inference servers.
    pub fn isolation_env(&self, for_ollama: bool) -> Vec<(String, String)> {
        let mut env = Vec::new();
        if let Some(cuda_val) = self.cuda_visible_devices_value() {
            env.push(("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()));
            env.push(("CUDA_VISIBLE_DEVICES".to_string(), cuda_val));
        }
        if let Some(num_val) = self.numeric_visible_devices_value() {
            env.push(("HIP_VISIBLE_DEVICES".to_string(), num_val.clone()));
            env.push(("ROCR_VISIBLE_DEVICES".to_string(), num_val.clone()));
            if self.mode == GpuSelectionMode::CpuOnly {
                env.push(("GGML_VK_VISIBLE_DEVICES".to_string(), String::new()));
            }
            if for_ollama {
                // Prevent Ollama's Vulkan discovery from bypassing CUDA_VISIBLE_DEVICES or using iGPU
                env.push(("OLLAMA_VULKAN".to_string(), "0".to_string()));
            }
        }
        if for_ollama {
            if let Some(spread) = self.sched_spread {
                env.push((
                    "OLLAMA_SCHED_SPREAD".to_string(),
                    if spread { "1" } else { "0" }.to_string(),
                ));
            }
            if let Some(overhead_mib) = self.gpu_overhead_mib {
                env.push((
                    "OLLAMA_GPU_OVERHEAD".to_string(),
                    (overhead_mib * 1024 * 1024).to_string(),
                ));
            }
            if let Some(fa) = self.flash_attention {
                env.push((
                    "OLLAMA_FLASH_ATTENTION".to_string(),
                    if fa { "1" } else { "0" }.to_string(),
                ));
            }
            if let Some(kv) = &self.kv_cache_type {
                if !kv.trim().is_empty() {
                    env.push(("OLLAMA_KV_CACHE_TYPE".to_string(), kv.trim().to_string()));
                }
            }
            if let Some(np) = self.num_parallel {
                env.push(("OLLAMA_NUM_PARALLEL".to_string(), np.max(1).to_string()));
            }
        }
        for (k, v) in &self.extra_env {
            env.push((k.clone(), v.clone()));
        }
        env
    }

    /// Parse a concise GPU configuration spec string into a `GpuRunConfig`.
    /// Examples:
    /// - `"auto"`, `"cpu"`, `"all"`
    /// - `"0"`, `"gpu0"`, `"1"`, `"gpu1"`
    /// - `"0,1"` (multi-GPU with VRAM-proportional defaults)
    /// - `"0,1;split=row;tensor_split=0.35,0.65;spread=true;fa=true;kv=q8_0;main_gpu=1;overhead=512;name=dual-row"`
    pub fn parse_spec(spec: &str, detected_gpus: &[GpuSnapshot]) -> Result<Self> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err(anyhow!("Empty GPU config spec"));
        }
        let mut parts = trimmed.split(';').map(|s| s.trim()).filter(|s| !s.is_empty());
        let head = parts.next().unwrap();
        let head_lower = head.to_ascii_lowercase();

        let mut cfg = match head_lower.as_str() {
            "auto" => Self::auto(),
            "cpu" | "cpu_only" | "cpu-only" => Self::cpu_only(),
            "all" | "multi" => {
                if detected_gpus.is_empty() {
                    Self::auto()
                } else if detected_gpus.len() == 1 {
                    Self::single_from_snapshot(&detected_gpus[0])
                } else {
                    Self::multi_from_snapshots(detected_gpus, "layer", "multi-gpu-layer")
                }
            }
            other => {
                let mut indices = Vec::new();
                for tok in other.split(',') {
                    let clean = tok.trim().strip_prefix("gpu").unwrap_or(tok.trim());
                    let idx: u32 = clean.parse().map_err(|_| {
                        anyhow!(
                            "Invalid GPU index '{}' in spec '{}'. Expected integer index (e.g. 0, 1, 0,1, all, cpu, auto).",
                            tok,
                            spec
                        )
                    })?;
                    if !indices.contains(&idx) {
                        indices.push(idx);
                    }
                }
                if indices.is_empty() {
                    return Err(anyhow!("No GPU indices specified in '{}'", spec));
                }
                if indices.len() == 1 {
                    let idx = indices[0];
                    if let Some(snap) = detected_gpus.iter().find(|g| g.index == idx) {
                        Self::single_from_snapshot(snap)
                    } else {
                        Self {
                            profile_name: format!("gpu{}", idx),
                            mode: GpuSelectionMode::Single,
                            gpu_indices: vec![idx],
                            main_gpu: Some(0),
                            split_mode: Some("none".into()),
                            sched_spread: Some(false),
                            flash_attention: Some(true),
                            ..Default::default()
                        }
                    }
                } else {
                    let selected_snaps: Vec<GpuSnapshot> = indices
                        .iter()
                        .filter_map(|&idx| detected_gpus.iter().find(|g| g.index == idx).cloned())
                        .collect();
                    if selected_snaps.len() == indices.len() {
                        let label = format!(
                            "multi-gpu-{}",
                            indices
                                .iter()
                                .map(|i| i.to_string())
                                .collect::<Vec<_>>()
                                .join("-")
                        );
                        Self::multi_from_snapshots(&selected_snaps, "layer", label)
                    } else {
                        Self {
                            profile_name: format!(
                                "multi-gpu-{}",
                                indices
                                    .iter()
                                    .map(|i| i.to_string())
                                    .collect::<Vec<_>>()
                                    .join("-")
                            ),
                            mode: GpuSelectionMode::Multi,
                            gpu_indices: indices,
                            main_gpu: Some(0),
                            split_mode: Some("layer".into()),
                            sched_spread: Some(true),
                            flash_attention: Some(true),
                            ..Default::default()
                        }
                    }
                }
            }
        };

        // Apply optional fine-grained `key=value` overrides
        for kv in parts {
            let Some((k, v)) = kv.split_once('=') else {
                return Err(anyhow!(
                    "Invalid GPU tuning option '{}' in '{}' (expected key=value)",
                    kv,
                    spec
                ));
            };
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match key.as_str() {
                "name" | "profile" => cfg.profile_name = val.to_string(),
                "split" | "split_mode" => cfg.split_mode = Some(val.to_string()),
                "tensor_split" | "ts" => cfg.tensor_split = Some(val.to_string()),
                "main_gpu" | "main" => {
                    cfg.main_gpu = Some(val.parse().map_err(|_| {
                        anyhow!("Invalid main_gpu value '{}' in '{}'", val, spec)
                    })?);
                }
                "spread" | "sched_spread" => {
                    cfg.sched_spread = Some(matches!(
                        val.to_ascii_lowercase().as_str(),
                        "1" | "true" | "yes" | "on"
                    ));
                }
                "fa" | "flash_attn" | "flash_attention" => {
                    cfg.flash_attention = Some(matches!(
                        val.to_ascii_lowercase().as_str(),
                        "1" | "true" | "yes" | "on"
                    ));
                }
                "kv" | "kv_cache" | "kv_cache_type" => cfg.kv_cache_type = Some(val.to_string()),
                "overhead" | "gpu_overhead_mib" => {
                    cfg.gpu_overhead_mib = Some(val.parse().map_err(|_| {
                        anyhow!("Invalid overhead MiB value '{}' in '{}'", val, spec)
                    })?);
                }
                "parallel" | "num_parallel" => {
                    cfg.num_parallel = Some(val.parse().map_err(|_| {
                        anyhow!("Invalid num_parallel value '{}' in '{}'", val, spec)
                    })?);
                }
                other if other.starts_with("env:") => {
                    let env_key = k.trim()[4..].to_string();
                    cfg.extra_env.insert(env_key, val.to_string());
                }
                other => {
                    return Err(anyhow!(
                        "Unknown GPU config option '{}' in '{}'. Valid keys: name, split, tensor_split, main_gpu, spread, fa, kv, overhead, parallel, env:<KEY>",
                        other,
                        spec
                    ));
                }
            }
        }

        cfg.resolve_uuids(detected_gpus);
        Ok(cfg)
    }
}

/// Generate hardware-aware default GPU configurations from detected GPU specs:
/// - One isolated Single-GPU profile for each detected GPU (tuned to its VRAM capacity)
/// - When 2+ GPUs are detected, a VRAM-proportional Multi-GPU balanced profile (`layer` split + spread)
pub fn default_gpu_configs_for_hardware(gpus: &[GpuSnapshot]) -> Vec<GpuRunConfig> {
    if gpus.is_empty() {
        return vec![GpuRunConfig::cpu_only()];
    }
    let mut configs: Vec<GpuRunConfig> = gpus
        .iter()
        .map(GpuRunConfig::single_from_snapshot)
        .collect();
    if gpus.len() >= 2 {
        configs.push(GpuRunConfig::multi_from_snapshots(
            gpus,
            "layer",
            "multi-gpu-balanced",
        ));
    }
    configs
}

/// Extended multi-GPU tuning preset matrix (adds Q8_0 KV, no-spread, and row-split variants
/// alongside hardware defaults) for systematic multi-GPU hyperparameter sweeps.
pub fn tuning_gpu_configs_for_hardware(gpus: &[GpuSnapshot]) -> Vec<GpuRunConfig> {
    let mut configs = default_gpu_configs_for_hardware(gpus);
    if gpus.len() >= 2 {
        let mut q8_layer =
            GpuRunConfig::multi_from_snapshots(gpus, "layer", "multi-gpu-layer-q8kv");
        q8_layer.kv_cache_type = Some("q8_0".to_string());
        configs.push(q8_layer);

        let mut no_spread =
            GpuRunConfig::multi_from_snapshots(gpus, "layer", "multi-gpu-layer-nospread");
        no_spread.sched_spread = Some(false);
        configs.push(no_spread);

        let row_split = GpuRunConfig::multi_from_snapshots(gpus, "row", "multi-gpu-row-f16kv");
        configs.push(row_split);
    }
    configs
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OllamaRecipe {
    /// Base URL, defaults to http://127.0.0.1:11434
    pub base_url: String,
    /// Optional context length override (`num_ctx`)
    pub num_ctx: Option<u32>,
    /// Optional GPU layer count (`num_gpu`)
    pub num_gpu: Option<i32>,
    /// Optional CPU thread count (`num_thread`)
    pub num_thread: Option<u32>,
    /// Optional Ollama `main_gpu` option override
    #[serde(default)]
    pub main_gpu: Option<u32>,
    /// Keep-alive duration during a prompt list (e.g. "5m"); flushed to 0 between models
    pub keep_alive: String,
    /// Explicitly unload model (`keep_alive: 0`) after finishing this model config
    pub flush_after_model: bool,
    /// Spawn a dedicated ephemeral `ollama serve` on an ephemeral port with explicit GPU isolation env vars.
    /// Automatically enabled when `gpu_config` specifies Single/Multi/CpuOnly or server-level tuning.
    #[serde(default)]
    pub spawn_isolated_server: bool,
    /// Optional explicit path to `ollama` binary when spawning isolated server
    #[serde(default)]
    pub binary_path: Option<PathBuf>,
    /// Optional `OLLAMA_MODELS` directory override (auto-discovered if None)
    #[serde(default)]
    pub models_dir: Option<PathBuf>,
    /// Optional local `.gguf` file to temporarily import into an isolated ephemeral Ollama store
    /// before benchmarking (avoids mutating the system Ollama registry and frees disk space after teardown).
    #[serde(default)]
    pub import_gguf_path: Option<PathBuf>,
    /// Optional local multimodal projector `.gguf` (`mmproj`) to attach when temporarily importing a GGUF.
    #[serde(default)]
    pub import_mmproj_path: Option<PathBuf>,
    /// Extra Modelfile lines (e.g. `RENDERER qwen4`, `PARSER qwen4`, `PARAMETER top_k 20`)
    /// appended when temporarily importing a local GGUF into Ollama.
    #[serde(default)]
    pub import_modelfile_directives: Vec<String>,
    /// Delete the temporary imported Ollama store directory immediately on teardown (default true when importing).
    #[serde(default)]
    pub delete_imported_after_run: bool,
    /// Optional GPU selection & multi-GPU tuning configuration
    #[serde(default)]
    pub gpu_config: Option<GpuRunConfig>,
}

impl Default for OllamaRecipe {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:11434".to_string(),
            num_ctx: Some(4096),
            num_gpu: None,
            num_thread: None,
            main_gpu: None,
            keep_alive: "5m".to_string(),
            flush_after_model: true,
            spawn_isolated_server: false,
            binary_path: None,
            models_dir: None,
            import_gguf_path: None,
            import_mmproj_path: None,
            import_modelfile_directives: Vec::new(),
            delete_imported_after_run: true,
            gpu_config: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlamaCppRecipe {
    /// Path to llama-server binary (auto-detected if None)
    pub binary_path: Option<PathBuf>,
    /// Explicit .gguf path OR `ollama://<model:tag>` resolved from local Ollama blobs
    pub model_source: String,
    /// Optional multimodal projector `.gguf` path (`--mmproj`)
    #[serde(default)]
    pub mmproj_path: Option<PathBuf>,
    /// Number of GPU layers (`-ngl`), e.g. 99 for full offload
    pub n_gpu_layers: i32,
    /// Context size (`--ctx-size`)
    pub ctx_size: u32,
    /// Logical batch size (`--batch-size`)
    pub batch_size: u32,
    /// Physical micro-batch size (`--ubatch-size`)
    pub ubatch_size: u32,
    /// Flash Attention mode: "auto", "on", "off"
    pub flash_attn: String,
    /// KV cache quantization for K (e.g., "f16", "q8_0", "q4_0")
    pub cache_type_k: Option<String>,
    /// KV cache quantization for V (e.g., "f16", "q8_0", "q4_0")
    pub cache_type_v: Option<String>,
    /// Primary GPU index (`--main-gpu`) within visible CUDA/Vulkan devices
    #[serde(default)]
    pub main_gpu: Option<u32>,
    /// Multi-GPU split mode: "layer", "row", "none"
    pub split_mode: Option<String>,
    /// Multi-GPU tensor split ratio, e.g. "0.4,0.6"
    pub tensor_split: Option<String>,
    /// CPU generation threads (`-t`)
    pub threads: Option<u32>,
    /// CPU prompt batch threads (`-tb`)
    pub threads_batch: Option<u32>,
    /// Load mode: "auto", "mmap", "mlock", "mmap+mlock"
    pub load_mode: Option<String>,
    /// Enable Jinja chat templates (`--jinja`)
    pub jinja: bool,
    /// Disable server startup warmup (`--no-warmup`)
    pub no_warmup: bool,
    /// Optional speculative decoding draft model path
    pub spec_draft_model: Option<PathBuf>,
    /// Additional raw CLI arguments passed to llama-server
    pub extra_args: Vec<String>,
    /// Optional port (0 = auto ephemeral port)
    pub port: u16,
    /// Optional GPU selection & multi-GPU tuning configuration
    #[serde(default)]
    pub gpu_config: Option<GpuRunConfig>,
}

impl Default for LlamaCppRecipe {
    fn default() -> Self {
        Self {
            binary_path: None,
            model_source: String::new(),
            mmproj_path: None,
            n_gpu_layers: 99,
            ctx_size: 4096,
            batch_size: 2048,
            ubatch_size: 512,
            flash_attn: "on".to_string(),
            cache_type_k: Some("f16".to_string()),
            cache_type_v: Some("f16".to_string()),
            main_gpu: None,
            split_mode: None,
            tensor_split: None,
            threads: None,
            threads_batch: None,
            load_mode: Some("auto".to_string()),
            jinja: true,
            no_warmup: true,
            spec_draft_model: None,
            extra_args: Vec::new(),
            port: 0,
            gpu_config: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VllmRecipe {
    /// Either connect to an existing vLLM server URL or spawn `vllm serve`
    pub base_url: Option<String>,
    pub binary_path: Option<PathBuf>,
    pub model: String,
    pub tensor_parallel_size: u32,
    pub gpu_memory_utilization: f32,
    pub max_model_len: Option<u32>,
    pub quantization: Option<String>,
    pub kv_cache_dtype: Option<String>,
    pub enable_prefix_caching: bool,
    pub extra_args: Vec<String>,
    pub port: u16,
    /// Optional GPU selection & multi-GPU tuning configuration
    #[serde(default)]
    pub gpu_config: Option<GpuRunConfig>,
}

impl Default for VllmRecipe {
    fn default() -> Self {
        Self {
            base_url: None,
            binary_path: None,
            model: String::new(),
            tensor_parallel_size: 1,
            gpu_memory_utilization: 0.90,
            max_model_len: Some(4096),
            quantization: None,
            kv_cache_dtype: None,
            enable_prefix_caching: false,
            extra_args: Vec::new(),
            port: 0,
            gpu_config: None,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MlxRecipe {
    /// macOS Apple Silicon only (`mlx_lm.server`)
    pub base_url: Option<String>,
    pub python_or_binary: Option<PathBuf>,
    pub model: String,
    pub adapter_path: Option<PathBuf>,
    pub kv_bits: Option<u8>,
    pub kv_group_size: Option<u32>,
    pub max_kv_size: Option<u32>,
    pub extra_args: Vec<String>,
    pub port: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EngineRecipe {
    Ollama(OllamaRecipe),
    LlamaCpp(LlamaCppRecipe),
    Vllm(VllmRecipe),
    Mlx(MlxRecipe),
}

impl EngineRecipe {
    pub fn kind(&self) -> EngineKind {
        match self {
            Self::Ollama(_) => EngineKind::Ollama,
            Self::LlamaCpp(_) => EngineKind::LlamaCpp,
            Self::Vllm(_) => EngineKind::Vllm,
            Self::Mlx(_) => EngineKind::Mlx,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelTarget {
    /// Unique identifier for this config entry
    pub id: String,
    /// Human-readable label for the recipe/config (e.g. "default", "fa-q8kv", "gpu1-rtx-3090")
    pub config_name: String,
    /// Model identifier (e.g. "qwen2.5-coder:0.5b-q8" or GGUF filename)
    pub model_id: String,
    /// Engine-specific recipe and lifecycle parameters
    pub recipe: EngineRecipe,
    /// Sampling parameters applied to prompts
    pub sampling: SamplingParams,
    /// Optional GPU isolation & multi-GPU hyperparameter configuration
    #[serde(default)]
    pub gpu_config: Option<GpuRunConfig>,
    /// Optional capability hint: if `Some(false)`, multimodal prompts with images are cleanly skipped.
    #[serde(default)]
    pub supports_vision: Option<bool>,
    /// Optional provenance / README recommended configuration notes recorded in manifests.
    #[serde(default)]
    pub notes: Option<String>,
}

impl ModelTarget {
    pub fn ollama(model_id: impl Into<String>, config_name: impl Into<String>) -> Self {
        let model_id = model_id.into();
        let config_name = config_name.into();
        Self {
            id: format!("ollama:{}:{}", model_id, config_name),
            config_name,
            model_id,
            recipe: EngineRecipe::Ollama(OllamaRecipe::default()),
            sampling: SamplingParams::default(),
            gpu_config: None,
            supports_vision: None,
            notes: None,
        }
    }

    pub fn llamacpp(
        model_id: impl Into<String>,
        config_name: impl Into<String>,
        recipe: LlamaCppRecipe,
    ) -> Self {
        let model_id = model_id.into();
        let config_name = config_name.into();
        let gpu_config = recipe.gpu_config.clone();
        Self {
            id: format!("llamacpp:{}:{}", model_id, config_name),
            config_name,
            model_id,
            recipe: EngineRecipe::LlamaCpp(recipe),
            sampling: SamplingParams::default(),
            gpu_config,
            supports_vision: None,
            notes: None,
        }
    }

    /// Attach a `GpuRunConfig`, syncing engine-specific flags (isolated Ollama server, llama.cpp
    /// split/tensor_split/main_gpu/flash_attn/kv_cache, vLLM tensor_parallel_size) and updating
    /// `config_name` + `id` so multiple GPU configurations can be benchmarked side by side.
    pub fn with_gpu_config(mut self, cfg: GpuRunConfig) -> Self {
        if !cfg.profile_name.trim().is_empty() {
            if self.config_name.is_empty() || self.config_name == "default" {
                self.config_name = cfg.profile_name.clone();
            } else if !self.config_name.contains(&cfg.profile_name) {
                self.config_name = format!("{}-{}", self.config_name, cfg.profile_name);
            }
        }
        self.id = format!(
            "{}:{}:{}",
            self.recipe.kind().as_str(),
            self.model_id,
            self.config_name
        );

        match &mut self.recipe {
            EngineRecipe::Ollama(r) => {
                if cfg.requires_isolated_env() {
                    r.spawn_isolated_server = true;
                }
                if cfg.mode == GpuSelectionMode::CpuOnly {
                    r.num_gpu = Some(0);
                }
                if let Some(mg) = cfg.main_gpu {
                    r.main_gpu = Some(mg);
                }
                r.gpu_config = Some(cfg.clone());
            }
            EngineRecipe::LlamaCpp(r) => {
                if cfg.mode == GpuSelectionMode::CpuOnly {
                    r.n_gpu_layers = 0;
                }
                if let Some(mg) = cfg.main_gpu {
                    r.main_gpu = Some(mg);
                }
                if let Some(sm) = &cfg.split_mode {
                    r.split_mode = Some(sm.clone());
                }
                if let Some(ts) = &cfg.tensor_split {
                    r.tensor_split = Some(ts.clone());
                }
                if let Some(fa) = cfg.flash_attention {
                    r.flash_attn = if fa { "on" } else { "off" }.to_string();
                }
                if let Some(kv) = &cfg.kv_cache_type {
                    r.cache_type_k = Some(kv.clone());
                    r.cache_type_v = Some(kv.clone());
                }
                r.gpu_config = Some(cfg.clone());
            }
            EngineRecipe::Vllm(r) => {
                if cfg.mode == GpuSelectionMode::Multi && cfg.gpu_indices.len() >= 2 {
                    r.tensor_parallel_size = cfg.gpu_indices.len() as u32;
                } else if cfg.mode == GpuSelectionMode::Single {
                    r.tensor_parallel_size = 1;
                }
                r.gpu_config = Some(cfg.clone());
            }
            EngineRecipe::Mlx(_) => {}
        }

        self.gpu_config = Some(cfg);
        self
    }

    /// Return the effective GPU configuration from either `ModelTarget` or its nested `EngineRecipe`.
    pub fn effective_gpu_config(&self) -> Option<&GpuRunConfig> {
        self.gpu_config.as_ref().or(match &self.recipe {
            EngineRecipe::Ollama(r) => r.gpu_config.as_ref(),
            EngineRecipe::LlamaCpp(r) => r.gpu_config.as_ref(),
            EngineRecipe::Vllm(r) => r.gpu_config.as_ref(),
            EngineRecipe::Mlx(_) => None,
        })
    }
}

fn is_false(b: &bool) -> bool {
    !*b
}

fn is_zero_u8(v: &u8) -> bool {
    *v == 0
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct PromptItem {
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub category: String,
    pub prompt: String,
    /// Optional override for system prompt on this item
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt_override: Option<String>,
    /// Optional seed workspace directory copied into isolated trial workspace
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_dir: Option<PathBuf>,
    /// Optional per-prompt max_tokens override
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens_override: Option<u32>,
    /// Optional image file paths for multimodal vision prompts (base64-encoded at request time)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<PathBuf>,
    /// Marks multi-step agentic/workspace coding tasks
    #[serde(default, skip_serializing_if = "is_false")]
    pub is_agentic: bool,
    /// Optional verification command for agentic tasks (e.g. `node verify.mjs`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification_cmd: Option<String>,
    /// Free-form curation tags (e.g. `["vietnamese", "json"]`)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    /// Optional reference / ground-truth answer or rubric
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_output: Option<String>,
    /// Evaluator / dataset curation notes
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub notes: String,
    /// Optional difficulty label (`easy`, `medium`, `hard`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub difficulty: Option<String>,
    /// Dataset curation star rating (`0..=5`)
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    pub rating: u8,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct PromptSuite {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub system_prompt_template: String,
    /// Optional skill / instruction markdown files composed into the system prompt
    #[serde(default)]
    pub skill_files: Vec<PathBuf>,
    #[serde(default)]
    pub prompts: Vec<PromptItem>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HarnessKind {
    Direct,
    OpenCode,
    ZedAcp,
    ZedWorkspace,
    Kilo,
    Cline,
    Aider,
    Goose,
    Codex,
    ClaudeCode,
    Custom,
}

impl HarnessKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::OpenCode => "opencode",
            Self::ZedAcp => "zed_acp",
            Self::ZedWorkspace => "zed_workspace",
            Self::Kilo => "kilo",
            Self::Cline => "cline",
            Self::Aider => "aider",
            Self::Goose => "goose",
            Self::Codex => "codex",
            Self::ClaudeCode => "claude_code",
            Self::Custom => "custom",
        }
    }

    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Direct => "Direct (Baseline — P0)",
            Self::OpenCode => "OpenCode CLI (P0)",
            Self::ZedAcp => "Zed ACP Agent (P0)",
            Self::ZedWorkspace => "Zed Workspace (P0)",
            Self::Kilo => "Kilo Code CLI (P1)",
            Self::Cline => "Cline CLI (P1)",
            Self::Aider => "Aider (P1 Recommended)",
            Self::Goose => "Goose MCP Agent (P1)",
            Self::Codex => "Codex CLI (P1)",
            Self::ClaudeCode => "Claude Code (P1)",
            Self::Custom => "Custom CLI Template",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarnessConfig {
    pub name: String,
    pub kind: HarnessKind,
    /// Binary name or explicit path (unused for Direct)
    pub binary: Option<String>,
    /// Argument template supporting `{{proxy_url}}`, `{{proxy_openai_url}}`,
    /// `{{proxy_ollama_url}}`, `{{model}}`, `{{workspace}}`, `{{prompt}}`,
    /// `{{prompt_file}}`, `{{system_prompt}}`, `{{system_prompt_file}}`
    pub args_template: Vec<String>,
    /// Environment variables injected into the harness process (supports same placeholders)
    pub env: BTreeMap<String, String>,
    /// Per-trial timeout in seconds
    pub timeout_secs: u64,
    /// Whether to pass configured MCP servers into the harness config
    pub inject_mcp_servers: bool,
    pub notes: String,
}

impl HarnessConfig {
    pub fn direct() -> Self {
        Self {
            name: "direct".to_string(),
            kind: HarnessKind::Direct,
            binary: None,
            args_template: Vec::new(),
            env: BTreeMap::new(),
            timeout_secs: 300,
            inject_mcp_servers: true,
            notes: "Zero-overhead built-in streaming baseline with optional direct MCP tool loop."
                .to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub enabled: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenCountSource {
    EngineExact,
    ProxyExact,
    EstimatedHeuristic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrialStatus {
    Succeeded,
    Failed,
    Timeout,
    Cancelled,
    Skipped,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuSnapshot {
    pub index: u32,
    #[serde(default)]
    pub uuid: Option<String>,
    #[serde(default)]
    pub pci_bus_id: Option<String>,
    pub name: String,
    pub vendor: String,
    pub vram_used_mib: f64,
    pub vram_total_mib: f64,
    pub gpu_util_pct: f32,
    pub mem_util_pct: f32,
    pub power_watts: Option<f32>,
    pub temp_celsius: Option<f32>,
    pub gpu_clock_mhz: Option<u32>,
    pub mem_clock_mhz: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetrySample {
    pub timestamp_ms: i64,
    pub elapsed_ms: f64,
    pub cpu_util_pct: f32,
    pub ram_used_mib: f64,
    pub ram_total_mib: f64,
    pub swap_used_mib: f64,
    pub gpus: Vec<GpuSnapshot>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GpuTelemetrySummary {
    pub index: u32,
    pub name: String,
    pub vram_total_mib: f64,
    pub vram_baseline_mib: f64,
    pub vram_mean_mib: f64,
    pub vram_peak_mib: f64,
    pub vram_delta_mib: f64,
    pub gpu_util_mean_pct: f32,
    pub gpu_util_peak_pct: f32,
    pub mem_util_mean_pct: f32,
    pub mem_util_peak_pct: f32,
    pub power_mean_watts: Option<f32>,
    pub power_peak_watts: Option<f32>,
    pub energy_joules: Option<f64>,
    pub temp_peak_celsius: Option<f32>,
    pub gpu_clock_mean_mhz: Option<f32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TelemetrySummary {
    pub sample_count: usize,
    pub cpu_util_mean_pct: f32,
    pub cpu_util_peak_pct: f32,
    pub ram_baseline_mib: f64,
    pub ram_peak_mib: f64,
    pub ram_delta_mib: f64,
    pub swap_peak_mib: f64,
    pub total_vram_peak_mib: f64,
    pub total_vram_delta_mib: f64,
    pub total_power_mean_watts: Option<f64>,
    pub total_energy_joules: Option<f64>,
    pub gpus: Vec<GpuTelemetrySummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareEnvironment {
    pub os_name: String,
    pub os_version: String,
    pub kernel_version: String,
    pub arch: String,
    pub cpu_brand: String,
    pub cpu_cores_logical: usize,
    pub ram_total_mib: f64,
    pub gpus: Vec<GpuSnapshot>,
    pub telemetry_backend: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialMetrics {
    // Timing (ms)
    pub load_duration_ms: f64,
    #[serde(default)]
    pub server_startup_ms: f64,
    pub ttft_ms: f64,
    pub prefill_duration_ms: f64,
    pub decode_duration_ms: f64,
    pub e2e_duration_ms: f64,
    pub harness_overhead_ms: f64,
    pub mcp_tool_duration_ms: f64,
    pub tpot_ms: f64,
    pub itl_mean_ms: f64,
    pub itl_p50_ms: f64,
    pub itl_p95_ms: f64,
    pub itl_p99_ms: f64,
    pub itl_stddev_ms: f64,

    // Throughput (tokens/sec)
    pub prefill_tps: f64,
    pub gross_prefill_tps: f64,
    pub decode_tps: f64,
    pub e2e_tps: f64,

    // Token accounting
    pub prompt_tokens: u64,
    pub cached_prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens_est: u64,
    pub total_tokens: u64,
    pub token_count_source: TokenCountSource,
    pub stop_reason: Option<String>,

    // Agentic / proxy / efficiency / GPU isolation audit
    pub llm_turns: u32,
    pub tool_calls_count: u32,
    pub kv_cache_hit_ratio: f64,
    pub tokens_per_joule: Option<f64>,
    pub joules_per_1k_tokens: Option<f64>,
    pub tokens_per_watt: Option<f64>,
    pub tokens_per_gb_vram: Option<f64>,
    /// Max VRAM delta observed on any non-selected GPU during an isolated run (should be ~0 MiB)
    #[serde(default)]
    pub non_selected_gpu_max_vram_delta_mib: Option<f64>,
    /// Max compute utilization observed on any non-selected GPU during an isolated run
    #[serde(default)]
    pub non_selected_gpu_max_util_pct: Option<f32>,
}

impl Default for TrialMetrics {
    fn default() -> Self {
        Self {
            load_duration_ms: 0.0,
            server_startup_ms: 0.0,
            ttft_ms: 0.0,
            prefill_duration_ms: 0.0,
            decode_duration_ms: 0.0,
            e2e_duration_ms: 0.0,
            harness_overhead_ms: 0.0,
            mcp_tool_duration_ms: 0.0,
            tpot_ms: 0.0,
            itl_mean_ms: 0.0,
            itl_p50_ms: 0.0,
            itl_p95_ms: 0.0,
            itl_p99_ms: 0.0,
            itl_stddev_ms: 0.0,
            prefill_tps: 0.0,
            gross_prefill_tps: 0.0,
            decode_tps: 0.0,
            e2e_tps: 0.0,
            prompt_tokens: 0,
            cached_prompt_tokens: 0,
            completion_tokens: 0,
            reasoning_tokens_est: 0,
            total_tokens: 0,
            token_count_source: TokenCountSource::EngineExact,
            stop_reason: None,
            llm_turns: 1,
            tool_calls_count: 0,
            kv_cache_hit_ratio: 0.0,
            tokens_per_joule: None,
            joules_per_1k_tokens: None,
            tokens_per_watt: None,
            tokens_per_gb_vram: None,
            non_selected_gpu_max_vram_delta_mib: None,
            non_selected_gpu_max_util_pct: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceManifest {
    pub output_dir: PathBuf,
    pub workspace_dir: PathBuf,
    pub files_created: Vec<String>,
    pub files_modified: Vec<String>,
    pub total_bytes_written: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialResult {
    pub id: String,
    pub run_id: String,
    pub engine: EngineKind,
    pub model_id: String,
    pub config_name: String,
    pub harness_name: String,
    pub prompt_id: String,
    pub prompt_title: String,
    pub iteration: u32,
    pub is_warmup: bool,
    pub status: TrialStatus,
    pub error_message: Option<String>,
    pub started_at: DateTime<Utc>,
    pub finished_at: DateTime<Utc>,
    pub metrics: TrialMetrics,
    pub telemetry: TelemetrySummary,
    pub output_dir: PathBuf,
    pub workspace_dir: PathBuf,
    pub files_created: Vec<String>,
    pub output_bytes_written: u64,
    pub response_preview: String,
    pub recipe_json: String,
    #[serde(default)]
    pub gpu_config: Option<GpuRunConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AggregatedMetrics {
    pub engine: EngineKind,
    pub model_id: String,
    pub config_name: String,
    pub harness_name: String,
    #[serde(default)]
    pub gpu_profile: String,
    #[serde(default)]
    pub selected_gpus: Vec<u32>,
    pub trials_attempted: usize,
    pub trials_succeeded: usize,
    pub success_rate_pct: f64,

    // Weighted aggregate throughput (mathematically sound across variable lengths)
    pub weighted_decode_tps: f64,
    pub weighted_prefill_tps: f64,
    pub weighted_e2e_tps: f64,

    // Distribution of decode TPS across prompts
    pub mean_decode_tps: f64,
    pub p50_decode_tps: f64,
    pub p95_decode_tps: f64,
    pub min_decode_tps: f64,
    pub max_decode_tps: f64,
    pub stddev_decode_tps: f64,

    // Latency & startup distributions
    pub mean_prefill_tps: f64,
    pub mean_ttft_ms: f64,
    pub p50_ttft_ms: f64,
    pub p95_ttft_ms: f64,
    pub mean_itl_p95_ms: f64,
    pub mean_load_duration_ms: f64,
    /// Cold model-load duration (ms) including warmup cold loads so startup cost is never hidden
    #[serde(default)]
    pub cold_load_duration_ms: f64,
    /// Dedicated inference server boot/startup duration (ms) when spawned per configuration
    #[serde(default)]
    pub server_startup_ms: f64,
    pub total_e2e_duration_ms: f64,

    // Totals & hardware
    pub total_prompt_tokens: u64,
    pub total_cached_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub peak_vram_mib: f64,
    pub peak_gpu_util_pct: f32,
    pub total_energy_joules: Option<f64>,
    pub agg_tokens_per_joule: Option<f64>,
    pub mean_tokens_per_watt: Option<f64>,
    #[serde(default)]
    pub non_selected_gpu_max_vram_delta_mib: Option<f64>,
    #[serde(default)]
    pub non_selected_gpu_max_util_pct: Option<f32>,
    pub total_files_created: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkRun {
    pub id: String,
    pub name: String,
    pub suite_name: String,
    pub created_at: DateTime<Utc>,
    pub finished_at: Option<DateTime<Utc>>,
    pub status: String,
    pub system_prompt_hash: String,
    pub output_root_dir: PathBuf,
    pub environment: HardwareEnvironment,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkPlan {
    pub run_name: String,
    pub suite: PromptSuite,
    pub targets: Vec<ModelTarget>,
    pub harnesses: Vec<HarnessConfig>,
    pub mcp_servers: Vec<McpServerConfig>,
    pub iterations: u32,
    pub warmup_runs: u32,
    pub cooldown_ms: u64,
    pub telemetry_interval_ms: u64,
    pub notes: String,
    /// Optional deterministic run directory ID (required for clean `--resume` across restarts).
    #[serde(default)]
    pub run_id_override: Option<String>,
    /// Output directory layout under `<data_dir>/runs/<run_id>/`.
    #[serde(default)]
    pub workspace_layout: WorkspaceLayout,
    /// When true, load `<run_dir>/progress.json` and skip already-completed steps.
    #[serde(default)]
    pub resume_from_checkpoint: bool,
    /// When resuming from a checkpoint, also re-attempt previously `Failed` or `Timeout` steps.
    #[serde(default)]
    pub retry_failed_on_resume: bool,
}

/// Discovered model metadata returned by engines (e.g. Ollama `/api/tags` or local GGUF scan)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredModel {
    pub engine: EngineKind,
    pub model_id: String,
    pub size_bytes: u64,
    pub family: Option<String>,
    pub parameter_size: Option<String>,
    pub quantization: Option<String>,
    /// Resolved local GGUF file path if available (allows running Ollama models via llama.cpp!)
    pub gguf_path: Option<PathBuf>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_engine_and_harness_kinds() {
        let engines = [
            (EngineKind::Ollama, "ollama", "Ollama (P0)"),
            (EngineKind::LlamaCpp, "llamacpp", "llama.cpp (P0)"),
            (EngineKind::Vllm, "vllm", "vLLM (P1)"),
            (EngineKind::Mlx, "mlx", "MLX (P1 macOS)"),
        ];
        for (k, s, d) in engines {
            assert_eq!(k.as_str(), s);
            assert_eq!(k.display_name(), d);
            assert_eq!(k.to_string(), s);
        }
        assert!(EngineKind::Ollama.is_supported_on_current_os());
        assert!(EngineKind::LlamaCpp.is_supported_on_current_os());
        assert!(EngineKind::Vllm.is_supported_on_current_os());
        assert_eq!(
            EngineKind::Mlx.is_supported_on_current_os(),
            cfg!(target_os = "macos")
        );

        let harnesses = [
            HarnessKind::Direct,
            HarnessKind::OpenCode,
            HarnessKind::ZedAcp,
            HarnessKind::ZedWorkspace,
            HarnessKind::Kilo,
            HarnessKind::Cline,
            HarnessKind::Aider,
            HarnessKind::Goose,
            HarnessKind::Codex,
            HarnessKind::ClaudeCode,
            HarnessKind::Custom,
        ];
        for h in harnesses {
            assert!(!h.as_str().is_empty());
            assert!(!h.display_name().is_empty());
        }
    }

    #[test]
    fn test_defaults_and_constructors() {
        let s = SamplingParams::default();
        assert_eq!(s.temperature, 0.0);
        assert_eq!(s.max_tokens, 512);

        let o = OllamaRecipe::default();
        assert_eq!(o.base_url, "http://127.0.0.1:11434");
        assert!(o.flush_after_model);

        let l = LlamaCppRecipe::default();
        assert_eq!(l.n_gpu_layers, 99);
        assert_eq!(l.flash_attn, "on");

        let v = VllmRecipe::default();
        assert_eq!(v.tensor_parallel_size, 1);

        let m = MlxRecipe::default();
        assert_eq!(m.port, 0);

        assert_eq!(EngineRecipe::Ollama(o).kind(), EngineKind::Ollama);
        assert_eq!(EngineRecipe::LlamaCpp(l.clone()).kind(), EngineKind::LlamaCpp);
        assert_eq!(EngineRecipe::Vllm(v).kind(), EngineKind::Vllm);
        assert_eq!(EngineRecipe::Mlx(m).kind(), EngineKind::Mlx);

        let t_o = ModelTarget::ollama("qwen:0.5b", "cfg");
        assert_eq!(t_o.id, "ollama:qwen:0.5b:cfg");
        let t_l = ModelTarget::llamacpp("qwen:0.5b", "fa", l);
        assert_eq!(t_l.id, "llamacpp:qwen:0.5b:fa");

        let d = HarnessConfig::direct();
        assert_eq!(d.kind, HarnessKind::Direct);
        assert_eq!(d.name, "direct");

        let tm = TrialMetrics::default();
        assert_eq!(tm.llm_turns, 1);
        assert_eq!(tm.token_count_source, TokenCountSource::EngineExact);
    }

    #[test]
    fn test_gpu_run_config_defaults_tuning_parse_and_isolation_env() {
        let gpus = vec![
            GpuSnapshot {
                index: 0,
                name: "NVIDIA GeForce RTX 3080 Ti Laptop GPU".into(),
                vendor: "NVIDIA".into(),
                uuid: Some("GPU-aaaa-0000".into()),
                pci_bus_id: Some("00000000:01:00.0".into()),
                vram_used_mib: 500.0,
                vram_total_mib: 16384.0,
                gpu_util_pct: 0.0,
                mem_util_pct: 0.0,
                power_watts: Some(20.0),
                temp_celsius: Some(45.0),
                gpu_clock_mhz: Some(210),
                mem_clock_mhz: Some(405),
            },
            GpuSnapshot {
                index: 1,
                name: "NVIDIA GeForce RTX 3090".into(),
                vendor: "NVIDIA".into(),
                uuid: Some("GPU-bbbb-1111".into()),
                pci_bus_id: Some("00000000:59:00.0".into()),
                vram_used_mib: 100.0,
                vram_total_mib: 24576.0,
                gpu_util_pct: 0.0,
                mem_util_pct: 0.0,
                power_watts: Some(8.0),
                temp_celsius: Some(36.0),
                gpu_clock_mhz: Some(210),
                mem_clock_mhz: Some(405),
            },
        ];

        let defaults = default_gpu_configs_for_hardware(&gpus);
        assert_eq!(defaults.len(), 3);
        assert_eq!(defaults[0].mode, GpuSelectionMode::Single);
        assert_eq!(defaults[0].gpu_indices, vec![0]);
        assert_eq!(defaults[0].gpu_uuids, vec!["GPU-aaaa-0000".to_string()]);
        assert_eq!(defaults[0].kv_cache_type.as_deref(), Some("q8_0"));
        assert_eq!(defaults[0].gpu_overhead_mib, Some(512));

        assert_eq!(defaults[1].mode, GpuSelectionMode::Single);
        assert_eq!(defaults[1].gpu_indices, vec![1]);
        assert_eq!(defaults[1].gpu_uuids, vec!["GPU-bbbb-1111".to_string()]);
        assert_eq!(defaults[1].kv_cache_type.as_deref(), Some("f16"));
        assert_eq!(defaults[1].gpu_overhead_mib, Some(256));

        assert_eq!(defaults[2].mode, GpuSelectionMode::Multi);
        assert_eq!(defaults[2].gpu_indices, vec![0, 1]);
        assert_eq!(defaults[2].tensor_split.as_deref(), Some("0.40,0.60"));
        assert_eq!(defaults[2].main_gpu, Some(1));
        assert_eq!(defaults[2].sched_spread, Some(true));
        assert_eq!(defaults[2].kv_cache_type.as_deref(), Some("f16"));

        let tuning = tuning_gpu_configs_for_hardware(&gpus);
        assert!(tuning.len() >= 6);
        assert!(tuning.iter().any(|c| c.split_mode.as_deref() == Some("row")));
        assert!(tuning
            .iter()
            .any(|c| c.profile_name == "multi-gpu-layer-q8kv"
                && c.kv_cache_type.as_deref() == Some("q8_0")));
        assert!(tuning
            .iter()
            .any(|c| c.profile_name == "multi-gpu-layer-nospread"
                && c.sched_spread == Some(false)));

        // Verify strict single-GPU isolation environment prefers UUID + disables Vulkan
        let env0: BTreeMap<String, String> = defaults[0].isolation_env(true).into_iter().collect();
        assert_eq!(env0.get("CUDA_DEVICE_ORDER").map(String::as_str), Some("PCI_BUS_ID"));
        assert_eq!(env0.get("CUDA_VISIBLE_DEVICES").map(String::as_str), Some("GPU-aaaa-0000"));
        assert_eq!(env0.get("OLLAMA_VULKAN").map(String::as_str), Some("0"));
        assert_eq!(env0.get("OLLAMA_SCHED_SPREAD").map(String::as_str), Some("0"));
        assert_eq!(env0.get("OLLAMA_GPU_OVERHEAD").map(String::as_str), Some("536870912"));
        assert_eq!(env0.get("OLLAMA_FLASH_ATTENTION").map(String::as_str), Some("1"));
        assert_eq!(env0.get("OLLAMA_KV_CACHE_TYPE").map(String::as_str), Some("q8_0"));

        // Verify CPU-only hides all GPUs
        let cpu_env: BTreeMap<String, String> =
            GpuRunConfig::cpu_only().isolation_env(true).into_iter().collect();
        assert_eq!(cpu_env.get("CUDA_VISIBLE_DEVICES").map(String::as_str), Some(""));
        assert_eq!(cpu_env.get("OLLAMA_VULKAN").map(String::as_str), Some("0"));

        // Verify parse_spec & local_main_gpu mapping
        let parsed = GpuRunConfig::parse_spec(
            "0,1;split=row;tensor_split=0.35,0.65;spread=true;kv=f16;fa=false;overhead=128;main_gpu=1;name=tuned-row",
            &gpus,
        )
        .unwrap();
        assert_eq!(parsed.profile_name, "tuned-row");
        assert_eq!(parsed.mode, GpuSelectionMode::Multi);
        assert_eq!(parsed.gpu_indices, vec![0, 1]);
        assert_eq!(parsed.gpu_uuids, vec!["GPU-aaaa-0000", "GPU-bbbb-1111"]);
        assert_eq!(parsed.split_mode.as_deref(), Some("row"));
        assert_eq!(parsed.tensor_split.as_deref(), Some("0.35,0.65"));
        assert_eq!(parsed.sched_spread, Some(true));
        assert_eq!(parsed.kv_cache_type.as_deref(), Some("f16"));
        assert_eq!(parsed.flash_attention, Some(false));
        assert_eq!(parsed.gpu_overhead_mib, Some(128));
        assert_eq!(parsed.local_main_gpu(), Some(1));

        let single_phys1 = GpuRunConfig::parse_spec("1;main_gpu=1", &gpus).unwrap();
        assert_eq!(single_phys1.mode, GpuSelectionMode::Single);
        assert_eq!(single_phys1.gpu_indices, vec![1]);
        assert_eq!(single_phys1.local_main_gpu(), Some(0));

        assert_eq!(GpuRunConfig::parse_spec("cpu", &gpus).unwrap().mode, GpuSelectionMode::CpuOnly);
        assert_eq!(GpuRunConfig::parse_spec("auto", &gpus).unwrap().mode, GpuSelectionMode::Auto);
        assert!(GpuRunConfig::parse_spec("bad_gpu_idx", &gpus).is_err());

        // Verify ModelTarget::with_gpu_config activates isolated server on Ollama
        let target = ModelTarget::ollama("gemma4:e2b", "base").with_gpu_config(defaults[1].clone());
        assert!(target.config_name.contains(&defaults[1].profile_name));
        assert!(target.effective_gpu_config().is_some());
        if let EngineRecipe::Ollama(r) = &target.recipe {
            assert!(r.spawn_isolated_server);
        } else {
            panic!("Expected Ollama recipe");
        }

        // Additional GPU config & ModelTarget::with_gpu_config coverage
        let mut bare_single = GpuRunConfig::parse_spec("7;fa=off;parallel=2;env:FOO=bar", &[]).unwrap();
        assert_eq!(bare_single.profile_name, "gpu7");
        assert_eq!(bare_single.cuda_visible_devices_value().as_deref(), Some("7"));
        assert_eq!(bare_single.extra_env.get("FOO").map(String::as_str), Some("bar"));
        bare_single.resolve_uuids(&gpus); // index 7 not in gpus -> no-op
        assert!(bare_single.gpu_uuids.is_empty());

        let bare_multi = GpuRunConfig::parse_spec("0,1;name=m;split=row;ts=1,2", &[]).unwrap();
        assert_eq!(bare_multi.mode, GpuSelectionMode::Multi);
        let mut empty_mg = GpuRunConfig { main_gpu: Some(2), ..Default::default() };
        assert_eq!(empty_mg.local_main_gpu(), Some(2));
        empty_mg.mode = GpuSelectionMode::Single;
        assert_eq!(empty_mg.cuda_visible_devices_value(), None);
        assert!(GpuRunConfig { extra_env: BTreeMap::from([("A".into(), "1".into())]), ..Default::default() }.requires_isolated_env());

        // Error branches
        for bad in ["", "   ", "0;noequals", "0;main=abc", "0;overhead=xyz", "0;parallel=nah", "0;bogus=1"] {
            assert!(GpuRunConfig::parse_spec(bad, &gpus).is_err(), "expected err for {}", bad);
        }

        // LlamaCpp, vLLM, MLX with_gpu_config
        let cpu = GpuRunConfig::cpu_only();
        let ol_cpu = ModelTarget::ollama("m", "default").with_gpu_config(cpu.clone());
        assert_eq!(ol_cpu.config_name, "cpu-only");
        let lc_cpu = ModelTarget::llamacpp("m", "default", LlamaCppRecipe::default()).with_gpu_config(cpu);
        if let EngineRecipe::LlamaCpp(r) = &lc_cpu.recipe {
            assert_eq!(r.n_gpu_layers, 0);
        }
        let lc_multi = ModelTarget::llamacpp("m", "c", LlamaCppRecipe::default()).with_gpu_config(bare_multi.clone());
        if let EngineRecipe::LlamaCpp(r) = &lc_multi.recipe {
            assert_eq!(r.split_mode.as_deref(), Some("row"));
            assert_eq!(r.tensor_split.as_deref(), Some("1,2"));
        }
        let mut vllm = ModelTarget::ollama("m", "c");
        vllm.recipe = EngineRecipe::Vllm(VllmRecipe::default());
        let vllm_m = vllm.clone().with_gpu_config(bare_multi);
        if let EngineRecipe::Vllm(r) = &vllm_m.recipe {
            assert_eq!(r.tensor_parallel_size, 2);
        }
        let vllm_s = vllm.with_gpu_config(bare_single.clone());
        if let EngineRecipe::Vllm(r) = &vllm_s.recipe {
            assert_eq!(r.tensor_parallel_size, 1);
        }
        let mut mlx = ModelTarget::ollama("m", "c");
        mlx.recipe = EngineRecipe::Mlx(MlxRecipe::default());
        let mlx2 = mlx.with_gpu_config(bare_single);
        assert!(mlx2.effective_gpu_config().is_some());
    }
}

