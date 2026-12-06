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
        match self {
            Self::Mlx => cfg!(target_os = "macos"),
            _ => true,
        }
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
    pub max_tokens: u32,
    pub seed: Option<i64>,
    pub repeat_penalty: Option<f32>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            max_tokens: 512,
            seed: Some(42),
            repeat_penalty: None,
        }
    }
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
    /// Keep-alive duration during a prompt list (e.g. "5m"); flushed to 0 between models
    pub keep_alive: String,
    /// Explicitly unload model (`keep_alive: 0`) after finishing this model config
    pub flush_after_model: bool,
}

impl Default for OllamaRecipe {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:11434".to_string(),
            num_ctx: Some(4096),
            num_gpu: None,
            num_thread: None,
            keep_alive: "5m".to_string(),
            flush_after_model: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlamaCppRecipe {
    /// Path to llama-server binary (auto-detected if None)
    pub binary_path: Option<PathBuf>,
    /// Explicit .gguf path OR `ollama://<model:tag>` resolved from local Ollama blobs
    pub model_source: String,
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
}

impl Default for LlamaCppRecipe {
    fn default() -> Self {
        Self {
            binary_path: None,
            model_source: String::new(),
            n_gpu_layers: 99,
            ctx_size: 4096,
            batch_size: 2048,
            ubatch_size: 512,
            flash_attn: "on".to_string(),
            cache_type_k: Some("f16".to_string()),
            cache_type_v: Some("f16".to_string()),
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
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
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

impl Default for MlxRecipe {
    fn default() -> Self {
        Self {
            base_url: None,
            python_or_binary: None,
            model: String::new(),
            adapter_path: None,
            kv_bits: None,
            kv_group_size: None,
            max_kv_size: None,
            extra_args: Vec::new(),
            port: 0,
        }
    }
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
    /// Human-readable label for the recipe/config (e.g. "default", "fa-q8kv")
    pub config_name: String,
    /// Model identifier (e.g. "qwen2.5-coder:0.5b-q8" or GGUF filename)
    pub model_id: String,
    /// Engine-specific recipe and lifecycle parameters
    pub recipe: EngineRecipe,
    /// Sampling parameters applied to prompts
    pub sampling: SamplingParams,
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
        }
    }

    pub fn llamacpp(
        model_id: impl Into<String>,
        config_name: impl Into<String>,
        recipe: LlamaCppRecipe,
    ) -> Self {
        let model_id = model_id.into();
        let config_name = config_name.into();
        Self {
            id: format!("llamacpp:{}:{}", model_id, config_name),
            config_name,
            model_id,
            recipe: EngineRecipe::LlamaCpp(recipe),
            sampling: SamplingParams::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptItem {
    pub id: String,
    pub title: String,
    pub category: String,
    pub prompt: String,
    /// Optional override for system prompt on this item
    pub system_prompt_override: Option<String>,
    /// Optional seed workspace directory copied into isolated trial workspace
    pub seed_dir: Option<PathBuf>,
    /// Optional per-prompt max_tokens override
    pub max_tokens_override: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptSuite {
    pub id: String,
    pub name: String,
    pub description: String,
    pub system_prompt_template: String,
    /// Optional skill / instruction markdown files composed into the system prompt
    pub skill_files: Vec<PathBuf>,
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuSnapshot {
    pub index: u32,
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

    // Agentic / proxy / efficiency
    pub llm_turns: u32,
    pub tool_calls_count: u32,
    pub kv_cache_hit_ratio: f64,
    pub tokens_per_joule: Option<f64>,
    pub joules_per_1k_tokens: Option<f64>,
    pub tokens_per_watt: Option<f64>,
    pub tokens_per_gb_vram: Option<f64>,
}

impl Default for TrialMetrics {
    fn default() -> Self {
        Self {
            load_duration_ms: 0.0,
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AggregatedMetrics {
    pub engine: EngineKind,
    pub model_id: String,
    pub config_name: String,
    pub harness_name: String,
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

    // Latency distributions
    pub mean_prefill_tps: f64,
    pub mean_ttft_ms: f64,
    pub p50_ttft_ms: f64,
    pub p95_ttft_ms: f64,
    pub mean_itl_p95_ms: f64,
    pub mean_load_duration_ms: f64,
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
}

