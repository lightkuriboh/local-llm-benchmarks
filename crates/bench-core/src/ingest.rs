use crate::models::{
    BenchmarkRun, EngineRecipe, GpuRunConfig, GpuSelectionMode, HardwareEnvironment,
    LlamaCppRecipe, OllamaRecipe,
};
use crate::storage::BenchmarkStore;
use anyhow::{Context, Result};
use chrono::Utc;
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

/// Metadata for an orchestrator suite run synced from `master_progress.json`
/// and `reproducibility_master.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct SuiteRunMeta {
    pub run_id: String,
    pub total_planned_jobs: u32,
    pub created_at: String,
    pub updated_at: String,
    pub target_gpu_name: String,
    pub llama_server_version: String,
    pub ollama_version: String,
    pub catalog: Vec<CatalogModelInfo>,
    pub incompatible: Vec<IncompatibleModelRecord>,
    pub synced_at: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct CatalogModelInfo {
    #[serde(default)]
    pub slug: String,
    #[serde(default)]
    pub display_name: String,
    #[serde(default)]
    pub tier: String,
    #[serde(default)]
    pub source_kind: String,
    #[serde(default)]
    pub ollama_tag: Option<String>,
    #[serde(default)]
    pub gguf_rel_path: Option<String>,
    #[serde(default)]
    pub mmproj_rel_path: Option<String>,
    #[serde(default)]
    pub draft_rel_path: Option<String>,
    #[serde(default)]
    pub approx_vram_gb: Option<f64>,
    #[serde(default)]
    pub supports_vision: bool,
    #[serde(default)]
    pub engines: Vec<String>,
    #[serde(default)]
    pub architecture: String,
    #[serde(default)]
    pub quantization: String,
    #[serde(default)]
    pub use_engine_defaults: bool,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub ctx_size: Option<u32>,
    #[serde(default)]
    pub kv_cache_type: Option<String>,
    #[serde(default)]
    pub llama_extra_args: Vec<String>,
    #[serde(default)]
    pub ollama_modelfile_directives: Vec<String>,
    #[serde(default)]
    pub llama_fallback_no_draft: bool,
    #[serde(default)]
    pub readme_notes: String,
    #[serde(default)]
    pub sort_order: usize,
}

impl CatalogModelInfo {
    /// Concise single-line summary of catalog sampling overrides.
    pub fn sampling_summary(&self) -> String {
        let mut parts = Vec::new();
        if let Some(t) = self.temperature {
            parts.push(format!("T={}", format_compact_f32(t)));
        }
        if let Some(p) = self.top_p {
            parts.push(format!("top_p={}", format_compact_f32(p)));
        }
        if let Some(k) = self.top_k {
            parts.push(format!("top_k={}", k));
        }
        if let Some(mp) = self.min_p {
            parts.push(format!("min_p={}", format_compact_f32(mp)));
        }
        if let Some(rp) = self.repeat_penalty {
            parts.push(format!("rep={}", format_compact_f32(rp)));
        }
        if let Some(pp) = self.presence_penalty {
            parts.push(format!("pp={}", format_compact_f32(pp)));
        }
        if parts.is_empty() {
            if self.use_engine_defaults {
                "engine defaults".into()
            } else {
                "-".into()
            }
        } else {
            parts.join(" · ")
        }
    }

    pub fn mode_label(&self) -> &'static str {
        if self.use_engine_defaults {
            "engine defaults"
        } else {
            "custom README"
        }
    }
}

fn format_compact_f32(v: f32) -> String {
    let s = format!("{:.3}", v);
    let s = s.trim_end_matches('0');
    if let Some(stripped) = s.strip_suffix('.') {
        format!("{}.0", stripped)
    } else {
        s.to_string()
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct IncompatibleModelRecord {
    #[serde(default)]
    pub folder_or_name: String,
    #[serde(default)]
    pub reason: String,
    #[serde(default, deserialize_with = "deserialize_string_or_vec")]
    pub detected_files: String,
    #[serde(default)]
    pub remediation: String,
}

fn deserialize_string_or_vec<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let val = Option::<serde_json::Value>::deserialize(deserializer)?;
    match val {
        None | Some(serde_json::Value::Null) => Ok(String::new()),
        Some(serde_json::Value::String(s)) => Ok(s),
        Some(serde_json::Value::Array(arr)) => {
            let parts: Vec<String> = arr
                .into_iter()
                .map(|v| match v {
                    serde_json::Value::String(s) => s,
                    other => other.to_string(),
                })
                .collect();
            Ok(parts.join(", "))
        }
        Some(other) => Ok(other.to_string()),
    }
}

/// Normalized per-`(model, engine, suite)` job record.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct SuiteJobRecord {
    pub run_id: String,
    pub job_key: String,
    pub model_slug: String,
    pub display_name: String,
    pub tier: String,
    pub sort_order: usize,
    pub engine: String,
    pub suite: String,
    pub status: String,
    pub wall_s: f64,
    pub decode_tps: f64,
    pub prefill_tps: f64,
    pub ttft_ms: f64,
    pub cold_load_ms: f64,
    pub peak_vram_mib: f64,
    pub tok_per_joule: Option<f64>,
    pub non_sel_vram_delta: Option<f64>,
    pub trials_succeeded: u32,
    pub trials_attempted: u32,
    pub fallback_no_draft: bool,
    pub error_message: String,
    pub finished_at: String,
}

/// Normalized agentic coding verification record.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct CodingVerificationRecord {
    pub run_id: String,
    pub job_key: String,
    pub harness: String,
    pub model_slug: String,
    pub tier: String,
    pub sort_order: usize,
    pub engine: String,
    pub suite: String,
    pub status: String,
    pub wall_s: f64,
    pub decode_tps: f64,
    pub prefill_tps: f64,
    pub file_count: usize,
    pub has_html: bool,
    pub js_syntax_ok: Option<bool>,
    pub verify_script_ok: Option<bool>,
    pub verify_summary: String,
    pub rel_workspace: String,
    pub files: Vec<String>,
}

/// Aggregate EN/VI instruction-following summary per `(model, engine)`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct IfEvalSummaryRecord {
    pub run_id: String,
    pub model_slug: String,
    pub engine: String,
    pub tier: String,
    pub sort_order: usize,
    pub model_slug_fs: String,
    pub total_passed: u32,
    pub total_prompts: u32,
    pub en_passed: u32,
    pub en_total: u32,
    pub vi_passed: u32,
    pub vi_total: u32,
    pub pass_rate_pct: f64,
    pub thinking_exhausted_count: u32,
    pub finished_only_passed: u32,
    pub finished_only_total: u32,
    pub decode_tps: f64,
    pub rel_qa_md: String,
}

impl IfEvalSummaryRecord {
    pub fn finished_only_pct(&self) -> f64 {
        if self.finished_only_total == 0 {
            0.0
        } else {
            (self.finished_only_passed as f64) * 100.0 / (self.finished_only_total as f64)
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct IfCheckDetail {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub detail: String,
}

/// Per-prompt instruction-following verification record.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct IfEvalItemRecord {
    pub run_id: String,
    pub model_slug: String,
    pub engine: String,
    pub prompt_id: String,
    pub title: String,
    pub language: String,
    pub passed: bool,
    pub summary: String,
    pub checks: Vec<IfCheckDetail>,
    pub completion_tokens: u32,
    pub reasoning_tokens_est: u32,
    pub stop_reason: String,
    pub response_chars: u32,
}

impl IfEvalItemRecord {
    /// Returns true when the model hit the token budget inside `<think>` reasoning
    /// with no final answer emitted.
    pub fn is_thinking_exhausted(&self) -> bool {
        if self.passed {
            return false;
        }
        (self.response_chars == 0
            && self.stop_reason.eq_ignore_ascii_case("length")
            && self.reasoning_tokens_est > 0)
            || self.summary.to_ascii_lowercase().contains("exhausted")
    }
}

/// Lightweight trial row for the Historical Telemetry Replay picker (avoids deserializing full JSON blobs).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct TrialIndexRow {
    pub id: String,
    pub engine: String,
    pub model_id: String,
    pub harness_name: String,
    pub prompt_id: String,
    pub status: String,
    pub started_at: String,
    pub output_dir: String,
    pub decode_tps: f64,
    pub prefill_tps: f64,
    pub ttft_ms: f64,
}

/// User inspection rating (`0..=5` stars), note, and tags for a run or result folder.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResultAnnotation {
    pub run_id: String,
    pub target_key: String,
    pub target_kind: String,
    pub stars: u8,
    pub note: String,
    pub tags: String,
    pub updated_at: String,
}

impl ResultAnnotation {
    pub fn is_empty(&self) -> bool {
        self.stars == 0 && self.note.trim().is_empty() && self.tags.trim().is_empty()
    }
}

/// Canonicalize a trial/coding/IF path into a stable annotation key relative to `runs/<run_id>/`.
///
/// - Run-level key `"run"` is returned unchanged.
/// - Strips `run_dir` prefix or falls back to splitting on `runs/<run_id>/` so absolute paths,
///   relative `./benchmark-outputs/...` paths, and `models/...` paths all resolve identically.
/// - Normalizes `\` to `/`, trims leading `./` and surrounding `/`, and strips a trailing `/workspace`.
pub fn canonical_annotation_key(run_id: &str, run_dir: &Path, raw_path: &str) -> String {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() || trimmed == "run" {
        return "run".to_string();
    }
    let norm = trimmed.replace('\\', "/");
    let run_dir_norm = run_dir
        .to_string_lossy()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_string();

    let rel = if !run_dir_norm.is_empty() && norm.starts_with(&run_dir_norm) {
        let rest = &norm[run_dir_norm.len()..];
        if rest.is_empty() || rest.starts_with('/') {
            rest
        } else {
            norm.as_str()
        }
    } else {
        let marker = format!("runs/{}/", run_id);
        if let Some(pos) = norm.find(&marker) {
            &norm[pos + marker.len()..]
        } else {
            norm.as_str()
        }
    };

    let mut clean = rel.trim_start_matches("./").trim_matches('/');
    if let Some(stripped) = clean.strip_suffix("/workspace") {
        clean = stripped.trim_end_matches('/');
    } else if clean == "workspace" {
        clean = "";
    }
    if clean.is_empty() {
        "run".to_string()
    } else {
        clean.to_string()
    }
}

/// Resolve a stored `output_dir` or `rel_workspace` to its actual directory on disk, tolerating
/// relative paths or moved working directories.
pub fn resolve_result_dir(run_id: &str, run_dir: &Path, raw_path: &str) -> PathBuf {
    let key = canonical_annotation_key(run_id, run_dir, raw_path);
    if key == "run" {
        return run_dir.to_path_buf();
    }
    let candidate = run_dir.join(&key);
    if candidate.exists() {
        return candidate;
    }
    let raw = Path::new(raw_path);
    if raw.exists() {
        return raw.to_path_buf();
    }
    candidate
}

/// Lightweight entry for the dashboard run selector dropdown.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct RunListEntry {
    pub run_id: String,
    pub name: String,
    pub status: String,
    pub created_at: String,
    pub updated_at: String,
    pub recorded_jobs: usize,
    pub total_planned_jobs: u32,
    pub trial_count: usize,
}

/// Report returned by syncing a single run directory into SQLite.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct SyncReport {
    pub run_id: String,
    pub jobs_upserted: usize,
    pub coding_upserted: usize,
    pub if_summaries_upserted: usize,
    pub if_items_upserted: usize,
    pub skipped_no_progress: bool,
}

/// Machine-local root directories for resolving relative GGUF paths (never hardcoded).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelPathRoots {
    pub gguf_base_dir: Option<PathBuf>,
    pub ext_gguf_base_dir: Option<PathBuf>,
    pub vision_image_dir: Option<PathBuf>,
}

impl ModelPathRoots {
    /// Discover `GGUF_BASE_DIR`, `EXT_GGUF_BASE_DIR`, and `VISION_IMAGE_DIR` from environment
    /// variables first, then `.local-bench-env` under `data_dir`, `data_dir.parent()`, or `.`.
    pub fn discover(data_dir: &Path) -> Self {
        let mut roots = Self {
            gguf_base_dir: non_empty_env_path("GGUF_BASE_DIR"),
            ext_gguf_base_dir: non_empty_env_path("EXT_GGUF_BASE_DIR"),
            vision_image_dir: non_empty_env_path("VISION_IMAGE_DIR"),
        };
        if roots.all_set() {
            return roots;
        }
        let mut candidates = vec![data_dir.join(".local-bench-env")];
        if let Some(parent) = data_dir.parent() {
            if !parent.as_os_str().is_empty() {
                candidates.push(parent.join(".local-bench-env"));
            }
        }
        candidates.push(PathBuf::from(".local-bench-env"));
        for env_path in candidates {
            if let Ok(raw) = fs::read_to_string(&env_path) {
                roots.merge_dotenv(&raw);
                if roots.all_set() {
                    break;
                }
            }
        }
        roots
    }

    fn all_set(&self) -> bool {
        self.gguf_base_dir.is_some()
            && self.ext_gguf_base_dir.is_some()
            && self.vision_image_dir.is_some()
    }

    pub fn merge_dotenv(&mut self, contents: &str) {
        for raw_line in contents.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let line = line.strip_prefix("export ").map(str::trim).unwrap_or(line);
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let key = k.trim();
            let val = strip_matching_quotes(v.trim());
            if val.is_empty() {
                continue;
            }
            match key {
                "GGUF_BASE_DIR" if self.gguf_base_dir.is_none() => {
                    self.gguf_base_dir = Some(PathBuf::from(val));
                }
                "EXT_GGUF_BASE_DIR" if self.ext_gguf_base_dir.is_none() => {
                    self.ext_gguf_base_dir = Some(PathBuf::from(val));
                }
                "VISION_IMAGE_DIR" if self.vision_image_dir.is_none() => {
                    self.vision_image_dir = Some(PathBuf::from(val));
                }
                _ => {}
            }
        }
    }

    pub fn resolve_rel(&self, source_kind: &str, rel: &str) -> String {
        let is_ext = source_kind == "ext_gguf";
        let base = if is_ext {
            self.ext_gguf_base_dir.as_deref()
        } else {
            self.gguf_base_dir.as_deref()
        };
        match base {
            Some(dir) => dir.join(rel).to_string_lossy().into_owned(),
            None if is_ext => format!("$EXT_GGUF_BASE_DIR/{}", rel),
            None => format!("$GGUF_BASE_DIR/{}", rel),
        }
    }
}

fn non_empty_env_path(key: &str) -> Option<PathBuf> {
    std::env::var(key)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn strip_matching_quotes(s: &str) -> &str {
    if s.len() >= 2 {
        let bytes = s.as_bytes();
        if (bytes[0] == b'"' && bytes[s.len() - 1] == b'"')
            || (bytes[0] == b'\'' && bytes[s.len() - 1] == b'\'')
        {
            return &s[1..s.len() - 1];
        }
    }
    s
}

/// Normalize an Ollama tag, `ollama://` URI, or `/ollama/...` path into `/ollama/<tag>`.
pub fn normalize_ollama_virtual_path(tag_or_uri: &str) -> String {
    let trimmed = tag_or_uri.trim();
    if let Some(rest) = trimmed.strip_prefix("ollama://") {
        format!("/ollama/{}", rest.trim_start_matches('/'))
    } else if let Some(rest) = trimmed.strip_prefix("/ollama/") {
        format!("/ollama/{}", rest.trim_start_matches('/'))
    } else {
        format!("/ollama/{}", trimmed)
    }
}

/// Format a model's displayable file path (returning `/ollama/<tag>` when the model lives only in Ollama).
pub fn format_model_file_path(
    source_kind: &str,
    ollama_tag: Option<&str>,
    gguf_rel_path: Option<&str>,
    recipe_model_source: Option<&str>,
    fallback_name: &str,
    roots: &ModelPathRoots,
) -> (String, bool) {
    if let Some(src) = recipe_model_source.map(str::trim).filter(|s| !s.is_empty()) {
        if src.starts_with("ollama://") || src.starts_with("/ollama/") {
            if gguf_rel_path.is_none() {
                return (normalize_ollama_virtual_path(src), true);
            }
        } else {
            return (src.to_string(), false);
        }
    }
    if let Some(rel) = gguf_rel_path.map(str::trim).filter(|s| !s.is_empty()) {
        return (roots.resolve_rel(source_kind, rel), false);
    }
    if let Some(tag) = ollama_tag.map(str::trim).filter(|s| !s.is_empty()) {
        return (normalize_ollama_virtual_path(tag), true);
    }
    if source_kind == "ollama_existing" || source_kind == "ollama" {
        return (normalize_ollama_virtual_path(fallback_name), true);
    }
    (fallback_name.to_string(), false)
}

/// Resolved filesystem (or `/ollama/<tag>` virtual) path metadata for a single model.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelPathInfo {
    pub primary_path: String,
    pub is_ollama_only: bool,
    pub source_kind: String,
    pub mmproj_path: Option<String>,
    pub draft_path: Option<String>,
    pub rel_path: Option<String>,
}

impl ModelPathInfo {
    /// Returns the parent directory for a real local/external filesystem path (without performing disk `stat`).
    /// Returns `None` for `/ollama/...` virtual paths or unresolved `$ENV_VAR/...` placeholders.
    pub fn parent_dir(&self) -> Option<PathBuf> {
        if self.is_ollama_only || self.primary_path.is_empty() || self.primary_path.starts_with('$') {
            return None;
        }
        Path::new(&self.primary_path)
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
    }

    pub fn source_label(&self) -> &'static str {
        if self.is_ollama_only {
            "Ollama"
        } else {
            match self.source_kind.as_str() {
                "local_gguf" => "Local GGUF",
                "ext_gguf" => "External HDD",
                _ => "File",
            }
        }
    }
}

/// Extra run-level environment settings read from `reproducibility_master.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct RunEnvDetails {
    pub node_version: String,
    pub gpu_vram_mib: Option<u64>,
    pub gpu_power_limit_w: String,
    pub gpu_initial_temp_c: String,
    pub project_timeout_secs: Option<u64>,
    pub cooldown_ms: Option<u64>,
    pub selected_suites: Vec<String>,
}

/// Recorded per-`(model_slug, engine)` runtime configuration extracted from `trial_results`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelRunConfig {
    pub model_slug: String,
    pub engine: String,
    pub recorded_model_id: String,
    pub config_name: String,
    pub harnesses: Vec<String>,
    pub trial_count: usize,
    pub succeeded_count: usize,
    pub recipe_variant_count: usize,
    pub observed_ctx_sizes: Vec<u32>,
    pub recipe: Option<EngineRecipe>,
    pub gpu_config: Option<GpuRunConfig>,
    pub recipe_json: String,
    pub gpu_config_json: String,
    pub config_toml_rel: Option<String>,
}

impl ModelRunConfig {
    pub fn ctx_size(&self) -> Option<u32> {
        match self.recipe.as_ref()? {
            EngineRecipe::LlamaCpp(r) => Some(r.ctx_size),
            EngineRecipe::Ollama(r) => r.num_ctx,
            EngineRecipe::Vllm(r) => r.max_model_len,
            EngineRecipe::Mlx(_) => None,
        }
    }

    pub fn kv_cache_label(&self) -> String {
        match self.recipe.as_ref() {
            Some(EngineRecipe::LlamaCpp(r)) => match (&r.cache_type_k, &r.cache_type_v) {
                (Some(k), Some(v)) if k == v => k.clone(),
                (Some(k), Some(v)) => format!("{}/{}", k, v),
                (Some(k), None) => k.clone(),
                (None, Some(v)) => v.clone(),
                (None, None) => "default".into(),
            },
            _ => self
                .gpu_config
                .as_ref()
                .and_then(|g| g.kv_cache_type.clone())
                .unwrap_or_else(|| "default".into()),
        }
    }

    /// Concise single-line summary for tables and tooltips.
    pub fn short_summary(&self) -> String {
        let mut parts = Vec::new();
        if let Some(ctx) = self.ctx_size() {
            parts.push(format!("ctx={}", ctx));
        }
        match self.recipe.as_ref() {
            Some(EngineRecipe::LlamaCpp(r)) => {
                parts.push(format!("kv={}", self.kv_cache_label()));
                parts.push(format!("fa={}", r.flash_attn));
                parts.push(format!("ngl={}", r.n_gpu_layers));
                if r.spec_draft_model.is_some()
                    || r.extra_args.iter().any(|a| a == "--spec-type")
                {
                    parts.push("spec".into());
                }
            }
            Some(EngineRecipe::Ollama(r)) => {
                let kv = self.kv_cache_label();
                if kv != "default" {
                    parts.push(format!("kv={}", kv));
                }
                if r.spawn_isolated_server {
                    parts.push("isolated".into());
                }
            }
            _ => {}
        }
        if let Some(g) = &self.gpu_config {
            let gpus = match g.mode {
                GpuSelectionMode::CpuOnly => "CPU".to_string(),
                GpuSelectionMode::Auto => "GPU=auto".to_string(),
                GpuSelectionMode::Single | GpuSelectionMode::Multi => {
                    let ids: Vec<String> = g.gpu_indices.iter().map(|i| i.to_string()).collect();
                    if g.profile_name.is_empty() {
                        format!("GPU=[{}]", ids.join(","))
                    } else {
                        format!("GPU=[{}] ({})", ids.join(","), g.profile_name)
                    }
                }
            };
            parts.push(gpus);
        }
        if parts.is_empty() {
            "-".into()
        } else {
            parts.join(" · ")
        }
    }

    pub fn pretty_recipe_json(&self) -> String {
        pretty_json_or_raw(&self.recipe_json)
    }

    pub fn pretty_gpu_config_json(&self) -> String {
        pretty_json_or_raw(&self.gpu_config_json)
    }

    /// Build a copyable shell command/snippet reproducing this engine run configuration.
    pub fn render_reproduce_command(
        &self,
        catalog: Option<&CatalogModelInfo>,
        path_info: Option<&ModelPathInfo>,
    ) -> String {
        match self.recipe.as_ref() {
            Some(EngineRecipe::LlamaCpp(r)) => {
                let model_display = path_info
                    .filter(|p| !p.is_ollama_only)
                    .map(|p| p.primary_path.as_str());
                render_llama_server_command(r, self.gpu_config.as_ref(), model_display)
            }
            Some(EngineRecipe::Ollama(r)) => {
                let tag = catalog
                    .and_then(|c| c.ollama_tag.as_deref())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(self.recorded_model_id.as_str());
                let directives = catalog
                    .map(|c| c.ollama_modelfile_directives.as_slice())
                    .unwrap_or(&[]);
                render_ollama_reproduce_snippet(
                    r,
                    self.gpu_config.as_ref(),
                    tag,
                    path_info,
                    directives,
                )
            }
            Some(EngineRecipe::Vllm(r)) => {
                format!("vllm serve {}", shell_quote(&r.model))
            }
            Some(EngineRecipe::Mlx(r)) => {
                format!("mlx_lm.server --model {}", shell_quote(&r.model))
            }
            None => "(no recorded engine recipe JSON)".into(),
        }
    }
}

fn pretty_json_or_raw(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "{}" {
        return "{}".into();
    }
    serde_json::from_str::<serde_json::Value>(trimmed)
        .ok()
        .and_then(|v| serde_json::to_string_pretty(&v).ok())
        .unwrap_or_else(|| raw.to_string())
}

fn shell_quote(s: &str) -> String {
    if s.is_empty() {
        return "''".into();
    }
    let safe = s
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b"-_./:=@,+".contains(&b));
    if safe {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

fn gpu_env_prefix(gpu: Option<&GpuRunConfig>) -> Vec<String> {
    let mut env = Vec::new();
    let Some(g) = gpu else {
        return env;
    };
    match g.mode {
        GpuSelectionMode::Single | GpuSelectionMode::Multi => {
            if !g.gpu_indices.is_empty() {
                let ids: Vec<String> = g.gpu_indices.iter().map(|i| i.to_string()).collect();
                env.push(format!("CUDA_VISIBLE_DEVICES={}", ids.join(",")));
            }
        }
        GpuSelectionMode::CpuOnly => {
            env.push("CUDA_VISIBLE_DEVICES=''".into());
        }
        GpuSelectionMode::Auto => {}
    }
    for (k, v) in &g.extra_env {
        env.push(format!("{}={}", k, shell_quote(v)));
    }
    env
}

/// Render a shell-quoted `llama-server` command matching `bench-engines::llamacpp::build_llama_server_args`.
pub fn render_llama_server_command(
    recipe: &LlamaCppRecipe,
    gpu: Option<&GpuRunConfig>,
    model_override: Option<&str>,
) -> String {
    let mut parts = gpu_env_prefix(gpu);
    let bin = recipe
        .binary_path
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| "llama-server".into());
    parts.push(shell_quote(&bin));

    let model = model_override
        .filter(|s| !s.is_empty())
        .unwrap_or(recipe.model_source.as_str());
    parts.push("-m".into());
    parts.push(shell_quote(model));
    parts.push("--host".into());
    parts.push("127.0.0.1".into());
    parts.push("--port".into());
    parts.push(if recipe.port == 0 {
        "8080".into()
    } else {
        recipe.port.to_string()
    });
    parts.push("-ngl".into());
    parts.push(recipe.n_gpu_layers.to_string());
    parts.push("-c".into());
    parts.push(recipe.ctx_size.to_string());
    parts.push("-b".into());
    parts.push(recipe.batch_size.to_string());
    parts.push("-ub".into());
    parts.push(recipe.ubatch_size.to_string());
    parts.push("-fa".into());
    parts.push(shell_quote(&recipe.flash_attn));

    if let Some(ctk) = recipe.cache_type_k.as_deref().filter(|s| !s.trim().is_empty()) {
        parts.push("-ctk".into());
        parts.push(shell_quote(ctk));
    }
    if let Some(ctv) = recipe.cache_type_v.as_deref().filter(|s| !s.trim().is_empty()) {
        parts.push("-ctv".into());
        parts.push(shell_quote(ctv));
    }
    if let Some(mg) = recipe.main_gpu {
        parts.push("--main-gpu".into());
        parts.push(mg.to_string());
    }
    if let Some(mm) = &recipe.mmproj_path {
        parts.push("--mmproj".into());
        parts.push(shell_quote(&mm.to_string_lossy()));
    }
    if let Some(sm) = recipe.split_mode.as_deref().filter(|s| !s.trim().is_empty()) {
        parts.push("--split-mode".into());
        parts.push(shell_quote(sm));
    }
    if let Some(ts) = recipe.tensor_split.as_deref().filter(|s| !s.trim().is_empty()) {
        parts.push("-ts".into());
        parts.push(shell_quote(ts));
    }
    if let Some(t) = recipe.threads {
        parts.push("-t".into());
        parts.push(t.to_string());
    }
    if let Some(tb) = recipe.threads_batch {
        parts.push("-tb".into());
        parts.push(tb.to_string());
    }
    if let Some(lm) = recipe.load_mode.as_deref().filter(|s| !s.trim().is_empty()) {
        parts.push("--load-mode".into());
        parts.push(shell_quote(lm));
    }
    if recipe.jinja {
        parts.push("--jinja".into());
    } else {
        parts.push("--no-jinja".into());
    }
    if recipe.no_warmup {
        parts.push("--no-warmup".into());
    }
    if let Some(draft) = &recipe.spec_draft_model {
        parts.push("-md".into());
        parts.push(shell_quote(&draft.to_string_lossy()));
    }
    for extra in &recipe.extra_args {
        parts.push(shell_quote(extra));
    }
    parts.join(" ")
}

/// Render a copyable Ollama reproduce command (plus ephemeral Modelfile when imported from a GGUF).
pub fn render_ollama_reproduce_snippet(
    recipe: &OllamaRecipe,
    gpu: Option<&GpuRunConfig>,
    model_tag: &str,
    path_info: Option<&ModelPathInfo>,
    directives: &[String],
) -> String {
    let mut lines = Vec::new();
    let mut env = gpu_env_prefix(gpu);
    if let Some(g) = gpu {
        if g.flash_attention == Some(true) {
            env.push("OLLAMA_FLASH_ATTENTION=1".into());
        }
        if let Some(kv) = g.kv_cache_type.as_deref().filter(|s| !s.is_empty()) {
            env.push(format!("OLLAMA_KV_CACHE_TYPE={}", kv));
        }
        if let Some(np) = g.num_parallel {
            env.push(format!("OLLAMA_NUM_PARALLEL={}", np));
        }
        if let Some(ov) = g.gpu_overhead_mib {
            env.push(format!("OLLAMA_GPU_OVERHEAD={}", ov * 1024 * 1024));
        }
        if g.sched_spread == Some(true) {
            env.push("OLLAMA_SCHED_SPREAD=1".into());
        }
    }
    env.push("OLLAMA_NO_CLOUD=1".into());

    if let Some(info) = path_info.filter(|p| !p.is_ollama_only) {
        lines.push("# Modelfile (ephemeral GGUF import):".into());
        lines.push(format!("FROM {}", info.primary_path));
        if let Some(mm) = info.mmproj_path.as_deref() {
            lines.push(format!("FROM {}", mm));
        }
        if let Some(ctx) = recipe.num_ctx {
            lines.push(format!("PARAMETER num_ctx {}", ctx));
        }
        for d in directives {
            lines.push(d.clone());
        }
        lines.push(String::new());
    }

    let prefix = if env.is_empty() {
        String::new()
    } else {
        format!("{} ", env.join(" "))
    };
    lines.push(format!("{}ollama serve", prefix));
    if let Some(ctx) = recipe.num_ctx {
        lines.push(format!(
            "ollama run {}  # num_ctx={} keep_alive={}",
            shell_quote(model_tag),
            ctx,
            recipe.keep_alive
        ));
    } else {
        lines.push(format!(
            "ollama run {}  # keep_alive={}",
            shell_quote(model_tag),
            recipe.keep_alive
        ));
    }
    lines.join("\n")
}

/// Immutable snapshot passed from background worker to the `egui` dashboard.
#[derive(Debug, Clone, Default)]
pub struct DashboardRunData {
    pub run_id: String,
    pub run_dir: PathBuf,
    pub run_row: Option<BenchmarkRun>,
    pub meta: Option<SuiteRunMeta>,
    pub run_env: RunEnvDetails,
    pub jobs: Vec<SuiteJobRecord>,
    pub coding: Vec<CodingVerificationRecord>,
    pub if_summaries: Vec<IfEvalSummaryRecord>,
    pub trial_index: Vec<TrialIndexRow>,
    pub model_paths: BTreeMap<String, ModelPathInfo>,
    pub run_configs: BTreeMap<(String, String), ModelRunConfig>,
    pub annotations: BTreeMap<String, ResultAnnotation>,
    pub log_tail: Vec<String>,
    pub loaded_at_utc: String,
}

impl DashboardRunData {
    pub fn model_path_info(&self, slug: &str) -> Option<&ModelPathInfo> {
        self.model_paths.get(slug)
    }

    pub fn model_path_display(&self, slug: &str) -> &str {
        self.model_paths
            .get(slug)
            .map(|p| p.primary_path.as_str())
            .unwrap_or("-")
    }

    pub fn catalog_model(&self, slug: &str) -> Option<&CatalogModelInfo> {
        self.meta
            .as_ref()?
            .catalog
            .iter()
            .find(|m| m.slug == slug)
    }

    pub fn run_config(&self, slug: &str, engine: &str) -> Option<&ModelRunConfig> {
        self.run_configs.get(&(slug.to_string(), engine.to_string()))
    }

    pub fn annotation(&self, raw_key_or_path: &str) -> Option<&ResultAnnotation> {
        let key = canonical_annotation_key(&self.run_id, &self.run_dir, raw_key_or_path);
        self.annotations.get(&key)
    }

    pub fn engines_for_model(&self, slug: &str) -> Vec<String> {
        let mut set = BTreeSet::new();
        for (s, e) in self.run_configs.keys() {
            if s == slug {
                set.insert(e.clone());
            }
        }
        for j in &self.jobs {
            if j.model_slug == slug {
                set.insert(j.engine.clone());
            }
        }
        if let Some(cm) = self.catalog_model(slug) {
            for e in &cm.engines {
                set.insert(e.clone());
            }
        }
        set.into_iter().collect()
    }
}

// --- Raw orchestrator JSON deserialization types ---

#[derive(Debug, Deserialize)]
struct RawMasterProgress {
    #[serde(default)]
    run_id: String,
    #[serde(default)]
    created_at: String,
    #[serde(default)]
    updated_at: String,
    #[serde(default)]
    total_planned_jobs: u32,
    #[serde(default)]
    jobs: BTreeMap<String, RawJobEntry>,
}

#[derive(Debug, Default, Deserialize)]
struct RawJobEntry {
    #[serde(default)]
    job_key: String,
    #[serde(default)]
    model_slug: String,
    #[serde(default)]
    engine: String,
    #[serde(default)]
    suite: String,
    #[serde(default)]
    status: String,
    #[serde(default)]
    wall_s: f64,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    error_message: Option<String>,
    #[serde(default)]
    fallback_no_draft: bool,
    #[serde(default)]
    finished_at: String,
    #[serde(default)]
    metrics: Option<RawJobMetrics>,
    #[serde(default)]
    harness_results: BTreeMap<String, RawHarnessResult>,
    #[serde(default)]
    if_eval: Option<RawIfEvalSummary>,
}

#[derive(Debug, Default, Deserialize)]
struct RawJobMetrics {
    #[serde(default)]
    decode_tps: Option<f64>,
    #[serde(default)]
    prefill_tps: Option<f64>,
    #[serde(default)]
    ttft_ms: Option<f64>,
    #[serde(default)]
    cold_load_ms: Option<f64>,
    #[serde(default)]
    peak_vram_mib: Option<f64>,
    #[serde(default)]
    tok_per_joule: Option<f64>,
    #[serde(default)]
    non_sel_vram_delta: Option<f64>,
    #[serde(default)]
    trials_succeeded: Option<u32>,
    #[serde(default)]
    trials_attempted: Option<u32>,
}

#[derive(Debug, Default, Deserialize)]
struct RawHarnessResult {
    #[serde(default)]
    status: String,
    #[serde(default)]
    wall_s: f64,
    #[serde(default)]
    decode_tps: Option<f64>,
    #[serde(default)]
    prefill_tps: Option<f64>,
    #[serde(default)]
    rel_workspace: String,
    #[serde(default)]
    verify_summary: String,
    #[serde(default)]
    verification: Option<RawHarnessVerification>,
}

#[derive(Debug, Default, Deserialize)]
struct RawHarnessVerification {
    #[serde(default)]
    files: Vec<String>,
    #[serde(default)]
    js_syntax_ok: Option<bool>,
    #[serde(default)]
    verify_script_ok: Option<bool>,
    #[serde(default)]
    summary: String,
}

#[derive(Debug, Default, Deserialize)]
struct RawIfEvalSummary {
    #[serde(default)]
    model_slug_fs: String,
    #[serde(default)]
    total_passed: u32,
    #[serde(default)]
    total_prompts: u32,
    #[serde(default)]
    en_passed: u32,
    #[serde(default)]
    en_total: u32,
    #[serde(default)]
    vi_passed: u32,
    #[serde(default)]
    vi_total: u32,
    #[serde(default)]
    pass_rate_pct: f64,
    #[serde(default)]
    rel_qa_md: String,
}

#[derive(Debug, Default, Deserialize)]
struct RawIfEvalFile {
    #[serde(default)]
    model_slug_fs: String,
    #[serde(default)]
    per_prompt: Vec<RawIfEvalItem>,
}

#[derive(Debug, Default, Deserialize)]
struct RawIfEvalItem {
    #[serde(default)]
    id: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    language: String,
    #[serde(default)]
    passed: bool,
    #[serde(default)]
    summary: String,
    #[serde(default)]
    checks: Vec<IfCheckDetail>,
    #[serde(default)]
    completion_tokens: Option<u32>,
    #[serde(default)]
    reasoning_tokens_est: Option<u32>,
    #[serde(default)]
    stop_reason: Option<String>,
    #[serde(default)]
    response_chars: Option<u32>,
}

#[derive(Debug, Default, Deserialize)]
struct RawReproMaster {
    #[serde(default)]
    environment: RawReproEnv,
    #[serde(default)]
    models: Vec<CatalogModelInfo>,
    #[serde(default)]
    incompatible_or_excluded: Vec<IncompatibleModelRecord>,
}

#[derive(Debug, Default, Deserialize)]
struct RawReproEnv {
    #[serde(default)]
    target_gpu: Option<RawTargetGpu>,
    #[serde(default)]
    llama_server_version: String,
    #[serde(default)]
    ollama_version: String,
    #[serde(default)]
    node_version: String,
    #[serde(default)]
    project_timeout_secs: Option<u64>,
    #[serde(default)]
    cooldown_ms: Option<u64>,
    #[serde(default)]
    selected_suites: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
struct RawTargetGpu {
    #[serde(default)]
    name: String,
    #[serde(default)]
    vram_mib: Option<u64>,
    #[serde(default, deserialize_with = "deserialize_string_or_vec")]
    power_limit_w: String,
    #[serde(default, deserialize_with = "deserialize_string_or_vec")]
    temp_c: String,
}

fn load_run_env_details(run_dir: &Path) -> RunEnvDetails {
    let path = run_dir.join("reproducibility_master.json");
    let Ok(raw) = fs::read_to_string(path) else {
        return RunEnvDetails::default();
    };
    let Ok(parsed) = serde_json::from_str::<RawReproMaster>(&raw) else {
        return RunEnvDetails::default();
    };
    let e = parsed.environment;
    let gpu = e.target_gpu.unwrap_or_default();
    RunEnvDetails {
        node_version: e.node_version,
        gpu_vram_mib: gpu.vram_mib,
        gpu_power_limit_w: gpu.power_limit_w,
        gpu_initial_temp_c: gpu.temp_c,
        project_timeout_secs: e.project_timeout_secs,
        cooldown_ms: e.cooldown_ms,
        selected_suites: e.selected_suites,
    }
}

/// Returns `(mtime_nanos_since_epoch, byte_len)` for fast change detection.
pub fn file_fingerprint(path: &Path) -> Option<(u128, u64)> {
    let meta = fs::metadata(path).ok()?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    Some((mtime, meta.len()))
}

/// Read the last `max_lines` of a UTF-8 log file efficiently (seeking at most 256 KiB from EOF).
/// Handles partial/invalid UTF-8 bytes safely via `from_utf8_lossy`.
pub fn read_log_tail(path: &Path, max_lines: usize) -> Vec<String> {
    if max_lines == 0 {
        return Vec::new();
    }
    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(_) => return Vec::new(),
    };
    const MAX_WINDOW: u64 = 256 * 1024;
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let truncated = len > MAX_WINDOW;
    if truncated && file.seek(SeekFrom::End(-(MAX_WINDOW as i64))).is_err() {
        return Vec::new();
    }
    let mut buf = Vec::new();
    if file.read_to_end(&mut buf).is_err() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&buf);
    let mut lines: Vec<&str> = text.lines().collect();
    if truncated && !lines.is_empty() {
        // Drop potentially sliced first partial line
        lines.remove(0);
    }
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].iter().map(|s| (*s).to_string()).collect()
}

/// Safely read a UTF-8 text file up to `max_bytes`, appending a truncation notice when exceeded.
pub fn read_text_file_capped(path: &Path, max_bytes: usize) -> Result<String> {
    let mut file = File::open(path)
        .with_context(|| format!("Failed to open {}", path.display()))?;
    let total_len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let mut buf = Vec::with_capacity((total_len as usize).min(max_bytes));
    file.by_ref()
        .take(max_bytes as u64)
        .read_to_end(&mut buf)?;
    let mut text = String::from_utf8_lossy(&buf).into_owned();
    if total_len > max_bytes as u64 {
        text.push_str(&format!(
            "\n\n... [truncated: showing first {} of {} bytes] ...",
            max_bytes, total_len
        ));
    }
    Ok(text)
}

/// Atomically and idempotently ingest a single orchestrator run directory into SQLite.
/// Returns `skipped_no_progress = true` when `master_progress.json` does not exist.
pub fn sync_run_dir_to_store(store: &BenchmarkStore, run_dir: &Path) -> Result<SyncReport> {
    let fallback_run_id = run_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();

    let progress_path = run_dir.join("master_progress.json");
    if !progress_path.is_file() {
        return Ok(SyncReport {
            run_id: fallback_run_id,
            skipped_no_progress: true,
            ..Default::default()
        });
    }

    let progress_raw = fs::read_to_string(&progress_path)
        .with_context(|| format!("Failed reading {}", progress_path.display()))?;
    let progress: RawMasterProgress = serde_json::from_str(&progress_raw)
        .with_context(|| format!("Failed parsing {}", progress_path.display()))?;

    let run_id = if progress.run_id.trim().is_empty() {
        fallback_run_id
    } else {
        progress.run_id.clone()
    };

    // Optional reproducibility metadata
    let repro_path = run_dir.join("reproducibility_master.json");
    let repro: RawReproMaster = if repro_path.is_file() {
        match fs::read_to_string(&repro_path).and_then(|s| {
            serde_json::from_str::<RawReproMaster>(&s)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
        }) {
            Ok(r) => r,
            Err(e) => {
                tracing::warn!(
                    "Ignoring unreadable reproducibility_master.json for '{}': {}",
                    run_id,
                    e
                );
                RawReproMaster::default()
            }
        }
    } else {
        RawReproMaster::default()
    };

    let mut catalog: Vec<CatalogModelInfo> = repro.models;
    let mut catalog_lookup: HashMap<String, (String, String, usize)> = HashMap::new();
    for (idx, m) in catalog.iter_mut().enumerate() {
        m.sort_order = idx;
        let disp = if m.display_name.is_empty() {
            m.slug.clone()
        } else {
            m.display_name.clone()
        };
        let tier = if m.tier.is_empty() {
            "unknown".to_string()
        } else {
            m.tier.clone()
        };
        catalog_lookup.insert(m.slug.clone(), (disp, tier, idx));
    }

    let target_gpu_name = repro
        .environment
        .target_gpu
        .map(|g| g.name)
        .unwrap_or_default();
    let catalog_json = serde_json::to_string(&catalog)?;
    let incompatible_json = serde_json::to_string(&repro.incompatible_or_excluded)?;
    let synced_at = Utc::now().to_rfc3339();

    let mut jobs: Vec<SuiteJobRecord> = Vec::with_capacity(progress.jobs.len());
    let mut coding: Vec<CodingVerificationRecord> = Vec::new();
    let mut if_summaries: Vec<IfEvalSummaryRecord> = Vec::new();
    let mut if_items: Vec<IfEvalItemRecord> = Vec::new();

    for (map_key, raw) in progress.jobs {
        let job_key = if raw.job_key.is_empty() {
            map_key
        } else {
            raw.job_key
        };
        let (model_slug, engine, suite) = if !raw.model_slug.is_empty()
            && !raw.engine.is_empty()
            && !raw.suite.is_empty()
        {
            (raw.model_slug, raw.engine, raw.suite)
        } else {
            let parts: Vec<&str> = job_key.split('|').collect();
            (
                parts.first().copied().unwrap_or("").to_string(),
                parts.get(1).copied().unwrap_or("").to_string(),
                parts.get(2).copied().unwrap_or("").to_string(),
            )
        };

        let (display_name, tier, sort_order) = catalog_lookup
            .get(&model_slug)
            .cloned()
            .unwrap_or_else(|| (model_slug.clone(), "unknown".to_string(), 9999));

        let m = raw.metrics.unwrap_or_default();
        let decode_tps = m.decode_tps.unwrap_or(0.0);
        let error_message = raw
            .error
            .or(raw.error_message)
            .unwrap_or_default();

        jobs.push(SuiteJobRecord {
            run_id: run_id.clone(),
            job_key: job_key.clone(),
            model_slug: model_slug.clone(),
            display_name,
            tier: tier.clone(),
            sort_order,
            engine: engine.clone(),
            suite: suite.clone(),
            status: raw.status,
            wall_s: raw.wall_s,
            decode_tps,
            prefill_tps: m.prefill_tps.unwrap_or(0.0),
            ttft_ms: m.ttft_ms.unwrap_or(0.0),
            cold_load_ms: m.cold_load_ms.unwrap_or(0.0),
            peak_vram_mib: m.peak_vram_mib.unwrap_or(0.0),
            tok_per_joule: m.tok_per_joule,
            non_sel_vram_delta: m.non_sel_vram_delta,
            trials_succeeded: m.trials_succeeded.unwrap_or(0),
            trials_attempted: m.trials_attempted.unwrap_or(0),
            fallback_no_draft: raw.fallback_no_draft,
            error_message,
            finished_at: raw.finished_at,
        });

        for (harness, hr) in raw.harness_results {
            let ver = hr.verification.unwrap_or_default();
            let verify_summary = if !hr.verify_summary.is_empty() {
                hr.verify_summary
            } else {
                ver.summary
            };
            let has_html = ver.files.iter().any(|f| {
                let lower = f.to_ascii_lowercase();
                lower == "index.html" || lower.ends_with("/index.html")
            }) || verify_summary.contains("HTML_OK");
            let file_count = ver.files.len();
            coding.push(CodingVerificationRecord {
                run_id: run_id.clone(),
                job_key: job_key.clone(),
                harness,
                model_slug: model_slug.clone(),
                tier: tier.clone(),
                sort_order,
                engine: engine.clone(),
                suite: suite.clone(),
                status: hr.status,
                wall_s: hr.wall_s,
                decode_tps: hr.decode_tps.unwrap_or(0.0),
                prefill_tps: hr.prefill_tps.unwrap_or(0.0),
                file_count,
                has_html,
                js_syntax_ok: ver.js_syntax_ok,
                verify_script_ok: ver.verify_script_ok,
                verify_summary,
                rel_workspace: hr.rel_workspace,
                files: ver.files,
            });
        }

        if let Some(ie) = raw.if_eval {
            let mut model_slug_fs = ie.model_slug_fs.clone();
            let mut thinking_exhausted_count = 0_u32;
            let mut loaded_items: Vec<IfEvalItemRecord> = Vec::new();

            if !ie.rel_qa_md.trim().is_empty() {
                let eval_json_path = run_dir
                    .join(&ie.rel_qa_md)
                    .with_file_name("instruction_following_eval.json");
                if eval_json_path.is_file() {
                    if let Ok(raw_str) = fs::read_to_string(&eval_json_path) {
                        if let Ok(parsed) = serde_json::from_str::<RawIfEvalFile>(&raw_str) {
                            if model_slug_fs.is_empty() {
                                model_slug_fs = parsed.model_slug_fs;
                            }
                            for item in parsed.per_prompt {
                                let rec = IfEvalItemRecord {
                                    run_id: run_id.clone(),
                                    model_slug: model_slug.clone(),
                                    engine: engine.clone(),
                                    prompt_id: item.id,
                                    title: item.title,
                                    language: if item.language.is_empty() {
                                        "en".to_string()
                                    } else {
                                        item.language.to_ascii_lowercase()
                                    },
                                    passed: item.passed,
                                    summary: item.summary,
                                    checks: item.checks,
                                    completion_tokens: item.completion_tokens.unwrap_or(0),
                                    reasoning_tokens_est: item.reasoning_tokens_est.unwrap_or(0),
                                    stop_reason: item.stop_reason.unwrap_or_default(),
                                    response_chars: item.response_chars.unwrap_or(0),
                                };
                                if rec.is_thinking_exhausted() {
                                    thinking_exhausted_count += 1;
                                }
                                loaded_items.push(rec);
                            }
                        }
                    }
                }
            }

            let finished_only_total = if !loaded_items.is_empty() {
                loaded_items
                    .iter()
                    .filter(|i| !i.is_thinking_exhausted())
                    .count() as u32
            } else {
                ie.total_prompts.saturating_sub(thinking_exhausted_count)
            };
            let finished_only_passed = if !loaded_items.is_empty() {
                loaded_items
                    .iter()
                    .filter(|i| i.passed && !i.is_thinking_exhausted())
                    .count() as u32
            } else {
                ie.total_passed
            };

            if_summaries.push(IfEvalSummaryRecord {
                run_id: run_id.clone(),
                model_slug,
                engine,
                tier,
                sort_order,
                model_slug_fs,
                total_passed: ie.total_passed,
                total_prompts: ie.total_prompts,
                en_passed: ie.en_passed,
                en_total: ie.en_total,
                vi_passed: ie.vi_passed,
                vi_total: ie.vi_total,
                pass_rate_pct: ie.pass_rate_pct,
                thinking_exhausted_count,
                finished_only_passed,
                finished_only_total,
                decode_tps,
                rel_qa_md: ie.rel_qa_md,
            });
            if_items.extend(loaded_items);
        }
    }

    // Write everything atomically in a single SQLite transaction
    let mut conn = store.lock_conn()?;
    let tx = conn.transaction()?;

    // Ensure a parent `benchmark_runs` row exists without overwriting an active runner row
    let placeholder_env = HardwareEnvironment {
        os_name: std::env::consts::OS.to_string(),
        os_version: String::new(),
        kernel_version: String::new(),
        arch: std::env::consts::ARCH.to_string(),
        cpu_brand: String::new(),
        cpu_cores_logical: 0,
        ram_total_mib: 0.0,
        gpus: Vec::new(),
        telemetry_backend: "synced".to_string(),
    };
    let created_for_run = if progress.created_at.is_empty() {
        synced_at.clone()
    } else {
        progress.created_at.clone()
    };
    let inferred_status = if progress.total_planned_jobs > 0
        && jobs.len() >= progress.total_planned_jobs as usize
    {
        "completed"
    } else {
        "running"
    };
    tx.execute(
        "INSERT OR IGNORE INTO benchmark_runs
         (id, name, suite_name, created_at, finished_at, status, system_prompt_hash, output_root_dir, environment_json, notes)
         VALUES (?1, ?2, ?3, ?4, NULL, ?5, '', ?6, ?7, 'synced from master_progress.json')",
        params![
            run_id,
            format!("Suite Run ({})", run_id),
            "suite",
            created_for_run,
            inferred_status,
            run_dir.to_string_lossy().to_string(),
            serde_json::to_string(&placeholder_env)?,
        ],
    )?;

    tx.execute(
        "INSERT INTO suite_runs_meta
         (run_id, total_planned_jobs, created_at, updated_at, target_gpu_name,
          llama_server_version, ollama_version, catalog_json, incompatible_json, synced_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
         ON CONFLICT(run_id) DO UPDATE SET
           total_planned_jobs = excluded.total_planned_jobs,
           created_at = excluded.created_at,
           updated_at = excluded.updated_at,
           target_gpu_name = excluded.target_gpu_name,
           llama_server_version = excluded.llama_server_version,
           ollama_version = excluded.ollama_version,
           catalog_json = excluded.catalog_json,
           incompatible_json = excluded.incompatible_json,
           synced_at = excluded.synced_at",
        params![
            run_id,
            progress.total_planned_jobs as i64,
            progress.created_at,
            progress.updated_at,
            target_gpu_name,
            repro.environment.llama_server_version,
            repro.environment.ollama_version,
            catalog_json,
            incompatible_json,
            synced_at,
        ],
    )?;

    {
        let mut stmt = tx.prepare(
            "INSERT INTO suite_jobs
             (run_id, job_key, model_slug, display_name, tier, sort_order, engine, suite, status,
              wall_s, decode_tps, prefill_tps, ttft_ms, cold_load_ms, peak_vram_mib,
              tok_per_joule, non_sel_vram_delta, trials_succeeded, trials_attempted,
              fallback_no_draft, error_message, finished_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22)
             ON CONFLICT(run_id, job_key) DO UPDATE SET
               model_slug = excluded.model_slug,
               display_name = excluded.display_name,
               tier = excluded.tier,
               sort_order = excluded.sort_order,
               engine = excluded.engine,
               suite = excluded.suite,
               status = excluded.status,
               wall_s = excluded.wall_s,
               decode_tps = excluded.decode_tps,
               prefill_tps = excluded.prefill_tps,
               ttft_ms = excluded.ttft_ms,
               cold_load_ms = excluded.cold_load_ms,
               peak_vram_mib = excluded.peak_vram_mib,
               tok_per_joule = excluded.tok_per_joule,
               non_sel_vram_delta = excluded.non_sel_vram_delta,
               trials_succeeded = excluded.trials_succeeded,
               trials_attempted = excluded.trials_attempted,
               fallback_no_draft = excluded.fallback_no_draft,
               error_message = excluded.error_message,
               finished_at = excluded.finished_at",
        )?;
        for j in &jobs {
            stmt.execute(params![
                j.run_id,
                j.job_key,
                j.model_slug,
                j.display_name,
                j.tier,
                j.sort_order as i64,
                j.engine,
                j.suite,
                j.status,
                j.wall_s,
                j.decode_tps,
                j.prefill_tps,
                j.ttft_ms,
                j.cold_load_ms,
                j.peak_vram_mib,
                j.tok_per_joule,
                j.non_sel_vram_delta,
                j.trials_succeeded as i64,
                j.trials_attempted as i64,
                if j.fallback_no_draft { 1 } else { 0 },
                j.error_message,
                j.finished_at,
            ])?;
        }
    }

    {
        let mut stmt = tx.prepare(
            "INSERT INTO coding_verifications
             (run_id, job_key, harness, model_slug, tier, sort_order, engine, suite, status,
              wall_s, decode_tps, prefill_tps, file_count, has_html, js_syntax_ok,
              verify_script_ok, verify_summary, rel_workspace, files_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19)
             ON CONFLICT(run_id, job_key, harness) DO UPDATE SET
               model_slug = excluded.model_slug,
               tier = excluded.tier,
               sort_order = excluded.sort_order,
               engine = excluded.engine,
               suite = excluded.suite,
               status = excluded.status,
               wall_s = excluded.wall_s,
               decode_tps = excluded.decode_tps,
               prefill_tps = excluded.prefill_tps,
               file_count = excluded.file_count,
               has_html = excluded.has_html,
               js_syntax_ok = excluded.js_syntax_ok,
               verify_script_ok = excluded.verify_script_ok,
               verify_summary = excluded.verify_summary,
               rel_workspace = excluded.rel_workspace,
               files_json = excluded.files_json",
        )?;
        for c in &coding {
            stmt.execute(params![
                c.run_id,
                c.job_key,
                c.harness,
                c.model_slug,
                c.tier,
                c.sort_order as i64,
                c.engine,
                c.suite,
                c.status,
                c.wall_s,
                c.decode_tps,
                c.prefill_tps,
                c.file_count as i64,
                if c.has_html { 1 } else { 0 },
                c.js_syntax_ok.map(|b| if b { 1_i64 } else { 0_i64 }),
                c.verify_script_ok.map(|b| if b { 1_i64 } else { 0_i64 }),
                c.verify_summary,
                c.rel_workspace,
                serde_json::to_string(&c.files)?,
            ])?;
        }
    }

    {
        let mut stmt = tx.prepare(
            "INSERT INTO if_eval_summaries
             (run_id, model_slug, engine, tier, sort_order, model_slug_fs,
              total_passed, total_prompts, en_passed, en_total, vi_passed, vi_total,
              pass_rate_pct, thinking_exhausted_count, finished_only_passed,
              finished_only_total, decode_tps, rel_qa_md)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18)
             ON CONFLICT(run_id, model_slug, engine) DO UPDATE SET
               tier = excluded.tier,
               sort_order = excluded.sort_order,
               model_slug_fs = excluded.model_slug_fs,
               total_passed = excluded.total_passed,
               total_prompts = excluded.total_prompts,
               en_passed = excluded.en_passed,
               en_total = excluded.en_total,
               vi_passed = excluded.vi_passed,
               vi_total = excluded.vi_total,
               pass_rate_pct = excluded.pass_rate_pct,
               thinking_exhausted_count = excluded.thinking_exhausted_count,
               finished_only_passed = excluded.finished_only_passed,
               finished_only_total = excluded.finished_only_total,
               decode_tps = excluded.decode_tps,
               rel_qa_md = excluded.rel_qa_md",
        )?;
        for s in &if_summaries {
            stmt.execute(params![
                s.run_id,
                s.model_slug,
                s.engine,
                s.tier,
                s.sort_order as i64,
                s.model_slug_fs,
                s.total_passed as i64,
                s.total_prompts as i64,
                s.en_passed as i64,
                s.en_total as i64,
                s.vi_passed as i64,
                s.vi_total as i64,
                s.pass_rate_pct,
                s.thinking_exhausted_count as i64,
                s.finished_only_passed as i64,
                s.finished_only_total as i64,
                s.decode_tps,
                s.rel_qa_md,
            ])?;
        }
    }

    {
        let mut stmt = tx.prepare(
            "INSERT INTO if_eval_items
             (run_id, model_slug, engine, prompt_id, title, language, passed, summary,
              checks_json, completion_tokens, reasoning_tokens_est, stop_reason, response_chars)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
             ON CONFLICT(run_id, model_slug, engine, prompt_id) DO UPDATE SET
               title = excluded.title,
               language = excluded.language,
               passed = excluded.passed,
               summary = excluded.summary,
               checks_json = excluded.checks_json,
               completion_tokens = excluded.completion_tokens,
               reasoning_tokens_est = excluded.reasoning_tokens_est,
               stop_reason = excluded.stop_reason,
               response_chars = excluded.response_chars",
        )?;
        for item in &if_items {
            stmt.execute(params![
                item.run_id,
                item.model_slug,
                item.engine,
                item.prompt_id,
                item.title,
                item.language,
                if item.passed { 1 } else { 0 },
                item.summary,
                serde_json::to_string(&item.checks)?,
                item.completion_tokens as i64,
                item.reasoning_tokens_est as i64,
                item.stop_reason,
                item.response_chars as i64,
            ])?;
        }
    }

    tx.commit()?;

    Ok(SyncReport {
        run_id,
        jobs_upserted: jobs.len(),
        coding_upserted: coding.len(),
        if_summaries_upserted: if_summaries.len(),
        if_items_upserted: if_items.len(),
        skipped_no_progress: false,
    })
}

/// Sync all subdirectories under `<data_dir>/runs/` that contain `master_progress.json`.
pub fn sync_all_runs_in_data_dir(
    store: &BenchmarkStore,
    data_dir: &Path,
) -> Result<Vec<SyncReport>> {
    let runs_dir = data_dir.join("runs");
    if !runs_dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut dirs: Vec<PathBuf> = fs::read_dir(&runs_dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();

    let mut reports = Vec::new();
    for dir in dirs {
        match sync_run_dir_to_store(store, &dir) {
            Ok(rep) if !rep.skipped_no_progress => reports.push(rep),
            Ok(_) => {}
            Err(e) => {
                tracing::warn!("Failed syncing run directory {}: {}", dir.display(), e);
            }
        }
    }
    Ok(reports)
}

impl BenchmarkStore {
    pub fn list_suite_run_metas(&self) -> Result<Vec<SuiteRunMeta>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT run_id, total_planned_jobs, created_at, updated_at, target_gpu_name,
                    llama_server_version, ollama_version, catalog_json, incompatible_json, synced_at
             FROM suite_runs_meta
             ORDER BY created_at DESC",
        )?;
        let rows = stmt.query_map([], parse_suite_run_meta)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn get_suite_run_meta(&self, run_id: &str) -> Result<Option<SuiteRunMeta>> {
        let conn = self.lock_conn()?;
        let row = conn
            .query_row(
                "SELECT run_id, total_planned_jobs, created_at, updated_at, target_gpu_name,
                        llama_server_version, ollama_version, catalog_json, incompatible_json, synced_at
                 FROM suite_runs_meta
                 WHERE run_id = ?1",
                params![run_id],
                parse_suite_run_meta,
            )
            .optional()?;
        Ok(row)
    }

    /// List all runs combining `benchmark_runs` and `suite_runs_meta` with live job/trial counts,
    /// ordered most recently created first.
    pub fn list_run_entries(&self) -> Result<Vec<RunListEntry>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT
                r.id,
                r.name,
                r.status,
                r.created_at,
                COALESCE(m.updated_at, r.finished_at, r.created_at) AS updated_at,
                (SELECT COUNT(*) FROM suite_jobs j WHERE j.run_id = r.id) AS recorded_jobs,
                COALESCE(m.total_planned_jobs, 0) AS total_planned_jobs,
                (SELECT COUNT(*) FROM trial_results t WHERE t.run_id = r.id) AS trial_count
             FROM benchmark_runs r
             LEFT JOIN suite_runs_meta m ON m.run_id = r.id
             ORDER BY r.created_at DESC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(RunListEntry {
                run_id: row.get(0)?,
                name: row.get(1)?,
                status: row.get(2)?,
                created_at: row.get(3)?,
                updated_at: row.get(4)?,
                recorded_jobs: row.get::<_, i64>(5)?.max(0) as usize,
                total_planned_jobs: row.get::<_, i64>(6)?.max(0) as u32,
                trial_count: row.get::<_, i64>(7)?.max(0) as usize,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn get_suite_jobs(&self, run_id: &str) -> Result<Vec<SuiteJobRecord>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT run_id, job_key, model_slug, display_name, tier, sort_order, engine, suite, status,
                    wall_s, decode_tps, prefill_tps, ttft_ms, cold_load_ms, peak_vram_mib,
                    tok_per_joule, non_sel_vram_delta, trials_succeeded, trials_attempted,
                    fallback_no_draft, error_message, finished_at
             FROM suite_jobs
             WHERE run_id = ?1
             ORDER BY sort_order ASC, model_slug ASC, engine ASC, suite ASC",
        )?;
        let rows = stmt.query_map(params![run_id], |row| {
            Ok(SuiteJobRecord {
                run_id: row.get(0)?,
                job_key: row.get(1)?,
                model_slug: row.get(2)?,
                display_name: row.get(3)?,
                tier: row.get(4)?,
                sort_order: row.get::<_, i64>(5)?.max(0) as usize,
                engine: row.get(6)?,
                suite: row.get(7)?,
                status: row.get(8)?,
                wall_s: row.get(9)?,
                decode_tps: row.get(10)?,
                prefill_tps: row.get(11)?,
                ttft_ms: row.get(12)?,
                cold_load_ms: row.get(13)?,
                peak_vram_mib: row.get(14)?,
                tok_per_joule: row.get(15)?,
                non_sel_vram_delta: row.get(16)?,
                trials_succeeded: row.get::<_, i64>(17)?.max(0) as u32,
                trials_attempted: row.get::<_, i64>(18)?.max(0) as u32,
                fallback_no_draft: row.get::<_, i64>(19)? != 0,
                error_message: row.get(20)?,
                finished_at: row.get(21)?,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn get_coding_verifications(&self, run_id: &str) -> Result<Vec<CodingVerificationRecord>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT run_id, job_key, harness, model_slug, tier, sort_order, engine, suite, status,
                    wall_s, decode_tps, prefill_tps, file_count, has_html, js_syntax_ok,
                    verify_script_ok, verify_summary, rel_workspace, files_json
             FROM coding_verifications
             WHERE run_id = ?1
             ORDER BY sort_order ASC, model_slug ASC, suite ASC, engine ASC, harness ASC",
        )?;
        let rows = stmt.query_map(params![run_id], |row| {
            let files_json: String = row.get(18)?;
            let files: Vec<String> = serde_json::from_str(&files_json).unwrap_or_default();
            Ok(CodingVerificationRecord {
                run_id: row.get(0)?,
                job_key: row.get(1)?,
                harness: row.get(2)?,
                model_slug: row.get(3)?,
                tier: row.get(4)?,
                sort_order: row.get::<_, i64>(5)?.max(0) as usize,
                engine: row.get(6)?,
                suite: row.get(7)?,
                status: row.get(8)?,
                wall_s: row.get(9)?,
                decode_tps: row.get(10)?,
                prefill_tps: row.get(11)?,
                file_count: row.get::<_, i64>(12)?.max(0) as usize,
                has_html: row.get::<_, i64>(13)? != 0,
                js_syntax_ok: row.get::<_, Option<i64>>(14)?.map(|v| v != 0),
                verify_script_ok: row.get::<_, Option<i64>>(15)?.map(|v| v != 0),
                verify_summary: row.get(16)?,
                rel_workspace: row.get(17)?,
                files,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn get_if_eval_summaries(&self, run_id: &str) -> Result<Vec<IfEvalSummaryRecord>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT run_id, model_slug, engine, tier, sort_order, model_slug_fs,
                    total_passed, total_prompts, en_passed, en_total, vi_passed, vi_total,
                    pass_rate_pct, thinking_exhausted_count, finished_only_passed,
                    finished_only_total, decode_tps, rel_qa_md
             FROM if_eval_summaries
             WHERE run_id = ?1
             ORDER BY total_passed DESC, decode_tps DESC, model_slug ASC",
        )?;
        let rows = stmt.query_map(params![run_id], |row| {
            Ok(IfEvalSummaryRecord {
                run_id: row.get(0)?,
                model_slug: row.get(1)?,
                engine: row.get(2)?,
                tier: row.get(3)?,
                sort_order: row.get::<_, i64>(4)?.max(0) as usize,
                model_slug_fs: row.get(5)?,
                total_passed: row.get::<_, i64>(6)?.max(0) as u32,
                total_prompts: row.get::<_, i64>(7)?.max(0) as u32,
                en_passed: row.get::<_, i64>(8)?.max(0) as u32,
                en_total: row.get::<_, i64>(9)?.max(0) as u32,
                vi_passed: row.get::<_, i64>(10)?.max(0) as u32,
                vi_total: row.get::<_, i64>(11)?.max(0) as u32,
                pass_rate_pct: row.get(12)?,
                thinking_exhausted_count: row.get::<_, i64>(13)?.max(0) as u32,
                finished_only_passed: row.get::<_, i64>(14)?.max(0) as u32,
                finished_only_total: row.get::<_, i64>(15)?.max(0) as u32,
                decode_tps: row.get(16)?,
                rel_qa_md: row.get(17)?,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn get_if_eval_items(
        &self,
        run_id: &str,
        model_slug: &str,
        engine: &str,
    ) -> Result<Vec<IfEvalItemRecord>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT run_id, model_slug, engine, prompt_id, title, language, passed, summary,
                    checks_json, completion_tokens, reasoning_tokens_est, stop_reason, response_chars
             FROM if_eval_items
             WHERE run_id = ?1 AND model_slug = ?2 AND engine = ?3
             ORDER BY prompt_id ASC",
        )?;
        let rows = stmt.query_map(params![run_id, model_slug, engine], |row| {
            let checks_json: String = row.get(8)?;
            let checks: Vec<IfCheckDetail> = serde_json::from_str(&checks_json).unwrap_or_default();
            Ok(IfEvalItemRecord {
                run_id: row.get(0)?,
                model_slug: row.get(1)?,
                engine: row.get(2)?,
                prompt_id: row.get(3)?,
                title: row.get(4)?,
                language: row.get(5)?,
                passed: row.get::<_, i64>(6)? != 0,
                summary: row.get(7)?,
                checks,
                completion_tokens: row.get::<_, i64>(9)?.max(0) as u32,
                reasoning_tokens_est: row.get::<_, i64>(10)?.max(0) as u32,
                stop_reason: row.get(11)?,
                response_chars: row.get::<_, i64>(12)?.max(0) as u32,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Lightweight index of `trial_results` for telemetry replay selection (ordered newest first).
    pub fn list_trial_index(&self, run_id: &str, limit: usize) -> Result<Vec<TrialIndexRow>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT id, engine, model_id, harness_name, prompt_id, status, started_at, output_dir,
                    COALESCE(CAST(json_extract(metrics_json, '$.decode_tps') AS REAL), 0.0),
                    COALESCE(CAST(json_extract(metrics_json, '$.prefill_tps') AS REAL), 0.0),
                    COALESCE(CAST(json_extract(metrics_json, '$.ttft_ms') AS REAL), 0.0)
             FROM trial_results
             WHERE run_id = ?1
             ORDER BY started_at DESC
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(
            params![run_id, limit.min(i64::MAX as usize) as i64],
            |row| {
                let raw_status: String = row.get(5)?;
                Ok(TrialIndexRow {
                    id: row.get(0)?,
                    engine: row.get(1)?,
                    model_id: row.get(2)?,
                    harness_name: row.get(3)?,
                    prompt_id: row.get(4)?,
                    status: raw_status.trim_matches('"').to_string(),
                    started_at: row.get(6)?,
                    output_dir: row.get(7)?,
                    decode_tps: row.get(8)?,
                    prefill_tps: row.get(9)?,
                    ttft_ms: row.get(10)?,
                })
            },
        )?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Resolve the displayable file path (or `/ollama/<tag>` virtual path for Ollama-only models)
    /// for every model in `run_id`, combining catalog metadata, recorded `trial_results.recipe_json`,
    /// and local `GGUF_BASE_DIR` / `EXT_GGUF_BASE_DIR` roots (from env or `.local-bench-env`).
    pub fn resolve_run_model_paths(
        &self,
        data_dir: &Path,
        run_id: &str,
        catalog: &[CatalogModelInfo],
        jobs: &[SuiteJobRecord],
    ) -> Result<BTreeMap<String, ModelPathInfo>> {
        let roots = ModelPathRoots::discover(data_dir);
        #[derive(Default)]
        struct RecipePaths {
            engine: String,
            model_source: Option<String>,
            mmproj_path: Option<String>,
            draft_path: Option<String>,
        }
        let mut recipe_by_model: HashMap<String, RecipePaths> = HashMap::new();
        {
            let conn = self.lock_conn()?;
            let mut stmt = conn.prepare(
                "SELECT DISTINCT model_id, engine,
                        json_extract(recipe_json, '$.model_source'),
                        json_extract(recipe_json, '$.mmproj_path'),
                        json_extract(recipe_json, '$.spec_draft_model')
                 FROM trial_results
                 WHERE run_id = ?1",
            )?;
            let rows = stmt.query_map(params![run_id], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, Option<String>>(2)?,
                    row.get::<_, Option<String>>(3)?,
                    row.get::<_, Option<String>>(4)?,
                ))
            })?;
            for r in rows {
                let (model_id, engine, src, mm, dr) = r?;
                let src_is_file = src
                    .as_deref()
                    .map(|s| !s.trim().is_empty() && !s.starts_with("ollama://"))
                    .unwrap_or(false);
                let entry = recipe_by_model.entry(model_id).or_default();
                let cur_is_file = entry
                    .model_source
                    .as_deref()
                    .map(|s| !s.trim().is_empty() && !s.starts_with("ollama://"))
                    .unwrap_or(false);
                if src_is_file && !cur_is_file {
                    entry.engine = engine;
                    entry.model_source = src;
                } else if entry.model_source.is_none() {
                    if src.as_deref().map(|s| !s.trim().is_empty()).unwrap_or(false) {
                        entry.model_source = src;
                    }
                    if entry.engine.is_empty() {
                        entry.engine = engine;
                    }
                }
                if entry.mmproj_path.is_none()
                    && mm.as_deref().map(|s| !s.trim().is_empty()).unwrap_or(false)
                {
                    entry.mmproj_path = mm;
                }
                if entry.draft_path.is_none()
                    && dr.as_deref().map(|s| !s.trim().is_empty()).unwrap_or(false)
                {
                    entry.draft_path = dr;
                }
            }
        }

        let mut out: BTreeMap<String, ModelPathInfo> = BTreeMap::new();
        let mut known_model_ids: std::collections::HashSet<String> = std::collections::HashSet::new();

        for m in catalog {
            known_model_ids.insert(m.slug.clone());
            if let Some(tag) = m.ollama_tag.as_deref() {
                known_model_ids.insert(tag.to_string());
            }
            let rec = recipe_by_model
                .get(&m.slug)
                .or_else(|| m.ollama_tag.as_deref().and_then(|t| recipe_by_model.get(t)));
            let (primary_path, is_ollama_only) = format_model_file_path(
                &m.source_kind,
                m.ollama_tag.as_deref(),
                m.gguf_rel_path.as_deref(),
                rec.and_then(|r| r.model_source.as_deref()),
                &m.slug,
                &roots,
            );
            let mmproj_path = rec
                .and_then(|r| r.mmproj_path.clone())
                .or_else(|| {
                    m.mmproj_rel_path
                        .as_deref()
                        .map(|rel| roots.resolve_rel(&m.source_kind, rel))
                });
            let draft_path = rec
                .and_then(|r| r.draft_path.clone())
                .or_else(|| {
                    m.draft_rel_path
                        .as_deref()
                        .map(|rel| roots.resolve_rel(&m.source_kind, rel))
                });
            out.insert(
                m.slug.clone(),
                ModelPathInfo {
                    primary_path,
                    is_ollama_only,
                    source_kind: m.source_kind.clone(),
                    mmproj_path,
                    draft_path,
                    rel_path: m.gguf_rel_path.clone(),
                },
            );
        }

        // Cover any suite_jobs model_slugs absent from catalog (e.g., partial/legacy meta)
        for j in jobs {
            if out.contains_key(&j.model_slug) {
                continue;
            }
            let rec = recipe_by_model
                .get(&j.model_slug)
                .or_else(|| recipe_by_model.get(&j.display_name));
            let source_kind = if rec
                .and_then(|r| r.model_source.as_deref())
                .map(|s| !s.starts_with("ollama://") && !s.is_empty())
                .unwrap_or(false)
            {
                "local_gguf"
            } else if j.engine == "ollama" {
                "ollama"
            } else {
                "unknown"
            };
            let fallback = if !j.display_name.is_empty()
                && !j.display_name.contains(' ')
                && source_kind == "ollama"
            {
                j.display_name.as_str()
            } else {
                j.model_slug.as_str()
            };
            let (primary_path, is_ollama_only) = format_model_file_path(
                source_kind,
                None,
                None,
                rec.and_then(|r| r.model_source.as_deref()),
                fallback,
                &roots,
            );
            out.insert(
                j.model_slug.clone(),
                ModelPathInfo {
                    primary_path,
                    is_ollama_only,
                    source_kind: source_kind.to_string(),
                    mmproj_path: rec.and_then(|r| r.mmproj_path.clone()),
                    draft_path: rec.and_then(|r| r.draft_path.clone()),
                    rel_path: None,
                },
            );
        }

        // Standalone CLI runs with no catalog and no suite_jobs
        if catalog.is_empty() && jobs.is_empty() {
            for (model_id, rec) in recipe_by_model {
                if known_model_ids.contains(&model_id) {
                    continue;
                }
                let source_kind = if rec.engine == "ollama" {
                    "ollama"
                } else {
                    "local_gguf"
                };
                let (primary_path, is_ollama_only) = format_model_file_path(
                    source_kind,
                    None,
                    None,
                    rec.model_source.as_deref(),
                    &model_id,
                    &roots,
                );
                out.insert(
                    model_id,
                    ModelPathInfo {
                        primary_path,
                        is_ollama_only,
                        source_kind: source_kind.to_string(),
                        mmproj_path: rec.mmproj_path,
                        draft_path: rec.draft_path,
                        rel_path: None,
                    },
                );
            }
        }

        Ok(out)
    }

    /// Load recorded per-`(model_slug, engine)` runtime recipes & GPU configs from `trial_results`.
    pub fn load_run_configs(
        &self,
        run_id: &str,
        run_dir: &Path,
        catalog: &[CatalogModelInfo],
    ) -> Result<BTreeMap<(String, String), ModelRunConfig>> {
        let mut id_to_slug: HashMap<String, String> = HashMap::new();
        for m in catalog {
            id_to_slug.insert(m.slug.clone(), m.slug.clone());
            if let Some(tag) = m.ollama_tag.as_deref() {
                id_to_slug.insert(tag.to_string(), m.slug.clone());
            }
            id_to_slug.insert(format!("bench-{}:latest", m.slug), m.slug.clone());
        }

        #[derive(Default)]
        struct Acc {
            recorded_model_id: String,
            config_name: String,
            harnesses: BTreeSet<String>,
            trial_count: usize,
            succeeded_count: usize,
            distinct_recipes: BTreeSet<String>,
            observed_ctx: BTreeSet<u32>,
            latest_recipe_json: String,
            latest_gpu_json: String,
        }
        let mut accs: BTreeMap<(String, String), Acc> = BTreeMap::new();
        {
            let conn = self.lock_conn()?;
            let mut stmt = conn.prepare(
                "SELECT model_id, engine, config_name, harness_name, status, recipe_json, gpu_config_json
                 FROM trial_results
                 WHERE run_id = ?1
                 ORDER BY started_at ASC",
            )?;
            let rows = stmt.query_map(params![run_id], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, String>(4)?,
                    row.get::<_, String>(5)?,
                    row.get::<_, String>(6)?,
                ))
            })?;
            for r in rows {
                let (model_id, engine, config_name, harness_name, status_raw, recipe_json, gpu_json) =
                    r?;
                let slug = id_to_slug
                    .get(&model_id)
                    .cloned()
                    .unwrap_or_else(|| model_id.clone());
                let entry = accs.entry((slug, engine)).or_default();
                entry.trial_count += 1;
                if status_raw.trim_matches('"').eq_ignore_ascii_case("succeeded") {
                    entry.succeeded_count += 1;
                }
                if !harness_name.is_empty() {
                    entry.harnesses.insert(harness_name);
                }
                if !recipe_json.trim().is_empty() {
                    entry.distinct_recipes.insert(recipe_json.clone());
                    if let Ok(parsed) = serde_json::from_str::<EngineRecipe>(&recipe_json) {
                        let ctx = match &parsed {
                            EngineRecipe::LlamaCpp(x) => Some(x.ctx_size),
                            EngineRecipe::Ollama(x) => x.num_ctx,
                            EngineRecipe::Vllm(x) => x.max_model_len,
                            EngineRecipe::Mlx(_) => None,
                        };
                        if let Some(c) = ctx {
                            entry.observed_ctx.insert(c);
                        }
                    }
                    entry.latest_recipe_json = recipe_json;
                }
                if !gpu_json.trim().is_empty() {
                    entry.latest_gpu_json = gpu_json;
                }
                entry.recorded_model_id = model_id;
                entry.config_name = config_name;
            }
        }

        let mut out = BTreeMap::new();
        for ((slug, engine), acc) in accs {
            let recipe = serde_json::from_str::<EngineRecipe>(&acc.latest_recipe_json).ok();
            let gpu_config = if acc.latest_gpu_json.trim().is_empty() {
                None
            } else {
                serde_json::from_str::<GpuRunConfig>(&acc.latest_gpu_json).ok()
            };
            let rel_toml = format!("configs/{}__{}.toml", slug, engine);
            let config_toml_rel = if run_dir.join(&rel_toml).is_file() {
                Some(rel_toml)
            } else {
                None
            };
            out.insert(
                (slug.clone(), engine.clone()),
                ModelRunConfig {
                    model_slug: slug,
                    engine,
                    recorded_model_id: acc.recorded_model_id,
                    config_name: acc.config_name,
                    harnesses: acc.harnesses.into_iter().collect(),
                    trial_count: acc.trial_count,
                    succeeded_count: acc.succeeded_count,
                    recipe_variant_count: acc.distinct_recipes.len(),
                    observed_ctx_sizes: acc.observed_ctx.into_iter().collect(),
                    recipe,
                    gpu_config,
                    recipe_json: acc.latest_recipe_json,
                    gpu_config_json: acc.latest_gpu_json,
                    config_toml_rel,
                },
            );
        }
        Ok(out)
    }

    /// Load a complete dashboard snapshot for `run_id` using lightweight SQL queries plus log tail.
    pub fn load_dashboard_snapshot(
        &self,
        data_dir: &Path,
        run_id: &str,
        log_tail_lines: usize,
    ) -> Result<DashboardRunData> {
        let run_row = self.get_run(run_id)?;
        let mut meta = self.get_suite_run_meta(run_id)?;
        let mut jobs = self.get_suite_jobs(run_id)?;
        let mut coding = self.get_coding_verifications(run_id)?;
        let if_summaries = self.get_if_eval_summaries(run_id)?;
        let trial_index = self.list_trial_index(run_id, 5000)?;
        let run_dir = data_dir.join("runs").join(run_id);

        // Synthesize suite/coding views for pure-Rust GUI/CLI runs without master_progress.json
        if jobs.is_empty() && !trial_index.is_empty() {
            if let Ok(trials) = self.get_trials_for_run(run_id) {
                let suite_label = run_row
                    .as_ref()
                    .map(|r| r.suite_name.clone())
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| "direct".into());
                let agg = crate::metrics::aggregate_trials(&trials);
                for (idx, a) in agg.iter().enumerate() {
                    let suite = if a.harness_name == "direct" {
                        suite_label.clone()
                    } else {
                        a.harness_name.clone()
                    };
                    let status = if a.trials_succeeded == a.trials_attempted && a.trials_attempted > 0 {
                        "succeeded"
                    } else if a.trials_succeeded > 0 {
                        "partial"
                    } else {
                        "failed"
                    };
                    let wall_s: f64 = trials
                        .iter()
                        .filter(|t| {
                            !t.is_warmup
                                && t.engine == a.engine
                                && t.model_id == a.model_id
                                && t.config_name == a.config_name
                                && t.harness_name == a.harness_name
                        })
                        .map(|t| t.metrics.e2e_duration_ms / 1000.0)
                        .sum();
                    let first_err = trials
                        .iter()
                        .find(|t| {
                            !t.is_warmup
                                && t.engine == a.engine
                                && t.model_id == a.model_id
                                && t.config_name == a.config_name
                                && t.harness_name == a.harness_name
                                && t.error_message.is_some()
                        })
                        .and_then(|t| t.error_message.clone())
                        .unwrap_or_default();
                    jobs.push(SuiteJobRecord {
                        run_id: run_id.to_string(),
                        job_key: format!(
                            "{}|{}|{}|{}",
                            a.model_id,
                            a.engine.as_str(),
                            a.config_name,
                            a.harness_name
                        ),
                        model_slug: a.model_id.clone(),
                        display_name: format!("{} ({})", a.model_id, a.config_name),
                        tier: "gui_or_cli".into(),
                        sort_order: idx,
                        engine: a.engine.as_str().to_string(),
                        suite,
                        status: status.into(),
                        wall_s,
                        decode_tps: a.weighted_decode_tps,
                        prefill_tps: a.weighted_prefill_tps,
                        ttft_ms: a.mean_ttft_ms,
                        cold_load_ms: a.cold_load_duration_ms,
                        peak_vram_mib: a.peak_vram_mib,
                        tok_per_joule: a.agg_tokens_per_joule,
                        non_sel_vram_delta: a.non_selected_gpu_max_vram_delta_mib,
                        trials_succeeded: a.trials_succeeded as u32,
                        trials_attempted: a.trials_attempted as u32,
                        fallback_no_draft: false,
                        error_message: first_err,
                        finished_at: run_row
                            .as_ref()
                            .and_then(|r| r.finished_at)
                            .map(|t| t.to_rfc3339())
                            .unwrap_or_default(),
                    });
                }

                if coding.is_empty() {
                    for t in trials.iter().filter(|t| !t.is_warmup && t.harness_name != "direct") {
                        let has_html = t.files_created.iter().any(|f| {
                            let lc = f.to_ascii_lowercase();
                            lc == "index.html" || lc.ends_with("/index.html")
                        });
                        let rel_workspace = t
                            .workspace_dir
                            .strip_prefix(&run_dir)
                            .map(|p| p.to_string_lossy().replace('\\', "/"))
                            .unwrap_or_else(|_| t.workspace_dir.to_string_lossy().into_owned());
                        let status = format!("{:?}", t.status).to_ascii_lowercase();
                        coding.push(CodingVerificationRecord {
                            run_id: run_id.to_string(),
                            job_key: format!("{}|{}", t.model_id, t.prompt_id),
                            harness: t.harness_name.clone(),
                            model_slug: t.model_id.clone(),
                            tier: "gui_or_cli".into(),
                            sort_order: 0,
                            engine: t.engine.as_str().to_string(),
                            suite: t.prompt_id.clone(),
                            status,
                            wall_s: t.metrics.e2e_duration_ms / 1000.0,
                            decode_tps: t.metrics.decode_tps,
                            prefill_tps: t.metrics.prefill_tps,
                            file_count: t.files_created.len(),
                            has_html,
                            js_syntax_ok: None,
                            verify_script_ok: None,
                            verify_summary: format!(
                                "{} files | {}",
                                t.files_created.len(),
                                if has_html { "HTML_OK" } else { "NO_HTML" }
                            ),
                            rel_workspace,
                            files: t.files_created.clone(),
                        });
                    }
                }

                if meta.is_none() && !jobs.is_empty() {
                    meta = Some(SuiteRunMeta {
                        run_id: run_id.to_string(),
                        total_planned_jobs: jobs.len() as u32,
                        created_at: run_row
                            .as_ref()
                            .map(|r| r.created_at.to_rfc3339())
                            .unwrap_or_default(),
                        updated_at: run_row
                            .as_ref()
                            .and_then(|r| r.finished_at)
                            .map(|t| t.to_rfc3339())
                            .unwrap_or_default(),
                        target_gpu_name: run_row
                            .as_ref()
                            .and_then(|r| r.environment.gpus.first())
                            .map(|g| g.name.clone())
                            .unwrap_or_default(),
                        ..Default::default()
                    });
                }
            }
        }

        let run_env = load_run_env_details(&run_dir);
        let catalog = meta.as_ref().map(|m| m.catalog.as_slice()).unwrap_or(&[]);
        let model_paths = self.resolve_run_model_paths(data_dir, run_id, catalog, &jobs)?;
        let run_configs = self.load_run_configs(run_id, &run_dir, catalog)?;
        let annotations = self.list_result_annotations_map(run_id)?;
        let log_tail = read_log_tail(&run_dir.join("master.log"), log_tail_lines);
        Ok(DashboardRunData {
            run_id: run_id.to_string(),
            run_dir,
            run_row,
            meta,
            run_env,
            jobs,
            coding,
            if_summaries,
            trial_index,
            model_paths,
            run_configs,
            annotations,
            log_tail,
            loaded_at_utc: Utc::now().format("%H:%M:%S UTC").to_string(),
        })
    }

    /// Upsert (or delete when empty) a `0..=5` star rating, note, and tags for a run or result.
    /// Returns the stored annotation (`None` if deleted because empty).
    pub fn upsert_result_annotation(
        &self,
        run_id: &str,
        target_key: &str,
        target_kind: &str,
        stars: u8,
        note: &str,
        tags: &str,
    ) -> Result<Option<ResultAnnotation>> {
        let clamped = stars.min(5);
        let note_clean = note.trim();
        let tags_clean = tags.trim();
        let key = target_key.trim().trim_matches('/');
        let key = if key.is_empty() { "run" } else { key };
        let kind = if target_kind.trim().is_empty() {
            if key == "run" {
                "run"
            } else {
                "trial"
            }
        } else {
            target_kind.trim()
        };

        let conn = self.lock_conn()?;
        if clamped == 0 && note_clean.is_empty() && tags_clean.is_empty() {
            conn.execute(
                "DELETE FROM result_annotations WHERE run_id = ?1 AND target_key = ?2",
                params![run_id, key],
            )?;
            return Ok(None);
        }

        let updated_at = Utc::now().to_rfc3339();
        conn.execute(
            "INSERT INTO result_annotations (run_id, target_key, target_kind, stars, note, tags, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(run_id, target_key) DO UPDATE SET
               target_kind = excluded.target_kind,
               stars = excluded.stars,
               note = excluded.note,
               tags = excluded.tags,
               updated_at = excluded.updated_at",
            params![run_id, key, kind, clamped as i64, note_clean, tags_clean, updated_at],
        )?;
        Ok(Some(ResultAnnotation {
            run_id: run_id.to_string(),
            target_key: key.to_string(),
            target_kind: kind.to_string(),
            stars: clamped,
            note: note_clean.to_string(),
            tags: tags_clean.to_string(),
            updated_at,
        }))
    }

    /// List all annotations for `run_id`, optionally filtering by `min_stars`.
    pub fn list_result_annotations(
        &self,
        run_id: &str,
        min_stars: Option<u8>,
    ) -> Result<Vec<ResultAnnotation>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT run_id, target_key, target_kind, stars, note, tags, updated_at
             FROM result_annotations
             WHERE run_id = ?1
             ORDER BY CASE WHEN target_key = 'run' THEN 0 ELSE 1 END, stars DESC, updated_at DESC",
        )?;
        let rows = stmt.query_map(params![run_id], |r| {
            Ok(ResultAnnotation {
                run_id: r.get(0)?,
                target_key: r.get(1)?,
                target_kind: r.get(2)?,
                stars: r.get::<_, i64>(3)?.clamp(0, 5) as u8,
                note: r.get(4)?,
                tags: r.get(5)?,
                updated_at: r.get(6)?,
            })
        })?;
        let min_s = min_stars.unwrap_or(0);
        let mut out = Vec::new();
        for r in rows {
            let ann = r?;
            if ann.stars >= min_s {
                out.push(ann);
            }
        }
        Ok(out)
    }

    /// Load annotations keyed by `target_key`.
    pub fn list_result_annotations_map(
        &self,
        run_id: &str,
    ) -> Result<BTreeMap<String, ResultAnnotation>> {
        let mut map = BTreeMap::new();
        for ann in self.list_result_annotations(run_id, None)? {
            map.insert(ann.target_key.clone(), ann);
        }
        Ok(map)
    }

    /// Export annotations for `run_id` as CSV (optionally filtered by `min_stars`).
    pub fn export_annotations_csv(
        &self,
        run_id: &str,
        path: impl AsRef<Path>,
        min_stars: Option<u8>,
    ) -> Result<usize> {
        let rows = self.list_result_annotations(run_id, min_stars)?;
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut wtr = csv::Writer::from_path(path)?;
        wtr.write_record([
            "run_id",
            "target_key",
            "target_kind",
            "stars",
            "tags",
            "note",
            "updated_at",
        ])?;
        for r in &rows {
            wtr.write_record([
                r.run_id.as_str(),
                r.target_key.as_str(),
                r.target_kind.as_str(),
                &r.stars.to_string(),
                r.tags.as_str(),
                r.note.as_str(),
                r.updated_at.as_str(),
            ])?;
        }
        wtr.flush()?;
        Ok(rows.len())
    }

    /// Export annotations for `run_id` as pretty-printed JSON (optionally filtered by `min_stars`).
    pub fn export_annotations_json(
        &self,
        run_id: &str,
        path: impl AsRef<Path>,
        min_stars: Option<u8>,
    ) -> Result<usize> {
        let rows = self.list_result_annotations(run_id, min_stars)?;
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, serde_json::to_string_pretty(&rows)?)?;
        Ok(rows.len())
    }
}

fn parse_suite_run_meta(row: &rusqlite::Row<'_>) -> rusqlite::Result<SuiteRunMeta> {
    let catalog_json: String = row.get(7)?;
    let incompatible_json: String = row.get(8)?;
    Ok(SuiteRunMeta {
        run_id: row.get(0)?,
        total_planned_jobs: row.get::<_, i64>(1)?.max(0) as u32,
        created_at: row.get(2)?,
        updated_at: row.get(3)?,
        target_gpu_name: row.get(4)?,
        llama_server_version: row.get(5)?,
        ollama_version: row.get(6)?,
        catalog: serde_json::from_str(&catalog_json).unwrap_or_default(),
        incompatible: serde_json::from_str(&incompatible_json).unwrap_or_default(),
        synced_at: row.get(9)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("llm_bench_ingest_{}_{}", tag, uuid::Uuid::new_v4()));
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn test_sync_roundtrip_idempotency_and_thinking_exhausted() {
        let root = temp_dir("roundtrip");
        let run_dir = root.join("runs/demo-run");
        let if_dir = run_dir.join("models/model-a/llamacpp/rtx3090/direct");
        fs::create_dir_all(&if_dir).unwrap();

        fs::write(
            run_dir.join("reproducibility_master.json"),
            r#"{
              "environment": {
                "target_gpu": { "name": "NVIDIA GeForce RTX 3090" },
                "llama_server_version": "build-13026",
                "ollama_version": "0.40.14"
              },
              "models": [
                { "slug": "model-a", "display_name": "Model A", "tier": "tier1_standard", "approx_vram_gb": 5.5, "engines": ["llamacpp"] }
              ],
              "incompatible_or_excluded": [
                { "folder_or_name": "broken-model", "reason": "missing shard", "detected_files": "shard1.gguf", "remediation": "re-download" }
              ]
            }"#,
        )
        .unwrap();

        fs::write(
            if_dir.join("instruction_following_eval.json"),
            r#"{
              "model_slug_fs": "model-a",
              "engine": "llamacpp",
              "per_prompt": [
                { "id": "if_en_01", "title": "JSON", "language": "en", "passed": true, "summary": "PASS", "checks": [{"name":"json","ok":true,"detail":"ok"}], "completion_tokens": 42, "reasoning_tokens_est": 10, "stop_reason": "stop", "response_chars": 120 },
                { "id": "if_en_02", "title": "Lipogram", "language": "en", "passed": false, "summary": "FAIL (empty content: exhausted 2048 tokens in thinking)", "checks": [{"name":"non_empty","ok":false,"detail":"empty"}], "completion_tokens": 2048, "reasoning_tokens_est": 1800, "stop_reason": "length", "response_chars": 0 },
                { "id": "if_vi_01", "title": "Tiếng Việt", "language": "vi", "passed": false, "summary": "FAIL (word count)", "checks": [{"name":"words","ok":false,"detail":"got 12"}], "completion_tokens": 30, "reasoning_tokens_est": 0, "stop_reason": "stop", "response_chars": 85 }
              ]
            }"#,
        )
        .unwrap();

        fs::write(
            run_dir.join("master_progress.json"),
            r#"{
              "run_id": "demo-run",
              "created_at": "2026-12-15T00:00:00Z",
              "updated_at": "2026-12-15T01:00:00Z",
              "total_planned_jobs": 4,
              "jobs": {
                "model-a|llamacpp|if_eval": {
                  "model_slug": "model-a",
                  "engine": "llamacpp",
                  "suite": "if_eval",
                  "status": "succeeded",
                  "wall_s": 12.5,
                  "metrics": { "decode_tps": 95.2, "prefill_tps": 3200.0, "ttft_ms": 48.0, "cold_load_ms": 1800.0, "peak_vram_mib": 6400.0, "tok_per_joule": 0.45, "non_sel_vram_delta": 0.0, "trials_succeeded": 3, "trials_attempted": 3 },
                  "if_eval": { "model_slug_fs": "model-a", "total_passed": 1, "total_prompts": 3, "en_passed": 1, "en_total": 2, "vi_passed": 0, "vi_total": 1, "pass_rate_pct": 33.3, "rel_qa_md": "models/model-a/llamacpp/rtx3090/direct/instruction_following_qa.md" }
                },
                "model-a|llamacpp|circuit": {
                  "model_slug": "model-a",
                  "engine": "llamacpp",
                  "suite": "circuit",
                  "status": "succeeded",
                  "wall_s": 88.0,
                  "metrics": { "decode_tps": 80.0, "trials_succeeded": 1, "trials_attempted": 1 },
                  "harness_results": {
                    "opencode": {
                      "status": "succeeded",
                      "wall_s": 40.0,
                      "decode_tps": 81.5,
                      "rel_workspace": "models/model-a/llamacpp/rtx3090/opencode/circuit/workspace",
                      "verify_summary": "3 files | HTML_OK | JS_OK | VERIFY_PASS",
                      "verification": { "files": ["index.html", "sim.js", "verify.js"], "js_syntax_ok": true, "verify_script_ok": true }
                    }
                  }
                },
                "model-a|ollama|text": {
                  "model_slug": "model-a",
                  "engine": "ollama",
                  "suite": "text",
                  "status": "skipped",
                  "error": "Skipped due to crash"
                }
              }
            }"#,
        )
        .unwrap();

        fs::write(run_dir.join("master.log"), "line1\nline2\nline3\n").unwrap();

        let store = BenchmarkStore::open(root.join("benchmarks.db")).unwrap();
        let rep1 = sync_run_dir_to_store(&store, &run_dir).unwrap();
        assert_eq!(rep1.run_id, "demo-run");
        assert_eq!(rep1.jobs_upserted, 3);
        assert_eq!(rep1.coding_upserted, 1);
        assert_eq!(rep1.if_summaries_upserted, 1);
        assert_eq!(rep1.if_items_upserted, 3);
        assert!(!rep1.skipped_no_progress);

        // Repeat sync must be completely idempotent
        let rep2 = sync_all_runs_in_data_dir(&store, &root).unwrap();
        assert_eq!(rep2.len(), 1);
        assert_eq!(rep2[0].jobs_upserted, 3);

        let snap = store.load_dashboard_snapshot(&root, "demo-run", 10).unwrap();
        assert_eq!(snap.jobs.len(), 3);
        assert_eq!(snap.coding.len(), 1);
        assert!(snap.coding[0].has_html);
        assert_eq!(snap.coding[0].verify_script_ok, Some(true));
        assert_eq!(snap.coding[0].file_count, 3);
        assert_eq!(snap.log_tail, vec!["line1", "line2", "line3"]);

        let meta = snap.meta.unwrap();
        assert_eq!(meta.total_planned_jobs, 4);
        assert_eq!(meta.target_gpu_name, "NVIDIA GeForce RTX 3090");
        assert_eq!(meta.incompatible.len(), 1);
        assert_eq!(meta.incompatible[0].detected_files, "shard1.gguf");

        let sum = &snap.if_summaries[0];
        assert_eq!(sum.thinking_exhausted_count, 1);
        assert_eq!(sum.finished_only_passed, 1);
        assert_eq!(sum.finished_only_total, 2);
        assert!((sum.finished_only_pct() - 50.0).abs() < 0.01);

        let items = store
            .get_if_eval_items("demo-run", "model-a", "llamacpp")
            .unwrap();
        assert_eq!(items.len(), 3);
        assert!(!items[0].is_thinking_exhausted());
        assert!(items[1].is_thinking_exhausted());
        assert!(!items[2].is_thinking_exhausted());
        assert_eq!(items[2].title, "Tiếng Việt");

        let entries = store.list_run_entries().unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].recorded_jobs, 3);
        assert_eq!(entries[0].total_planned_jobs, 4);
        assert_eq!(entries[0].status, "running");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_read_log_tail_and_capped_text() {
        let root = temp_dir("logtail");
        let log = root.join("test.log");
        let content: String = (0..500).map(|i| format!("row-{:03}\n", i)).collect();
        fs::write(&log, content).unwrap();

        let tail = read_log_tail(&log, 5);
        assert_eq!(tail, vec!["row-495", "row-496", "row-497", "row-498", "row-499"]);

        // Large file (> 256 KiB) skips partial first line cleanly
        let big = root.join("big.log");
        let big_content = "x".repeat(300 * 1024) + "\npenultimate\nlast\n";
        fs::write(&big, big_content).unwrap();
        let big_tail = read_log_tail(&big, 2);
        assert_eq!(big_tail, vec!["penultimate", "last"]);

        // Missing file returns empty
        assert!(read_log_tail(&root.join("nope.log"), 10).is_empty());

        // Capped text read
        let capped = read_text_file_capped(&log, 20).unwrap();
        assert!(capped.contains("[truncated:"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_skip_dir_without_master_progress() {
        let root = temp_dir("skip");
        let empty_run = root.join("runs/plain-cli-run");
        fs::create_dir_all(&empty_run).unwrap();
        let store = BenchmarkStore::open(root.join("benchmarks.db")).unwrap();
        let rep = sync_run_dir_to_store(&store, &empty_run).unwrap();
        assert!(rep.skipped_no_progress);
        assert_eq!(rep.jobs_upserted, 0);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_model_file_path_resolution_and_dotenv() {
        assert_eq!(
            normalize_ollama_virtual_path("phi4:mini-q4"),
            "/ollama/phi4:mini-q4"
        );
        assert_eq!(
            normalize_ollama_virtual_path("ollama://gemma4:e2b"),
            "/ollama/gemma4:e2b"
        );
        assert_eq!(
            normalize_ollama_virtual_path("/ollama/qwen3:8b"),
            "/ollama/qwen3:8b"
        );

        let mut roots = ModelPathRoots::default();
        roots.merge_dotenv(
            "# comment\nexport GGUF_BASE_DIR=\"/srv/models/gguf\"\nEXT_GGUF_BASE_DIR='/mnt/ext/gguf'\n",
        );
        assert_eq!(roots.gguf_base_dir, Some(PathBuf::from("/srv/models/gguf")));
        assert_eq!(roots.ext_gguf_base_dir, Some(PathBuf::from("/mnt/ext/gguf")));

        // Ollama-only -> /ollama/<tag>
        let (p, is_ol) = format_model_file_path(
            "ollama_existing",
            Some("phi4:mini-q4"),
            None,
            Some("ollama://phi4:mini-q4"),
            "phi4-mini-q4",
            &roots,
        );
        assert_eq!(p, "/ollama/phi4:mini-q4");
        assert!(is_ol);

        // Local GGUF with exact recipe_json path wins over roots
        let (p, is_ol) = format_model_file_path(
            "local_gguf",
            None,
            Some("uncensored/a.gguf"),
            Some("/custom/recorded/a.gguf"),
            "model-a",
            &roots,
        );
        assert_eq!(p, "/custom/recorded/a.gguf");
        assert!(!is_ol);

        // Local GGUF without recipe_json uses GGUF_BASE_DIR
        let (p, is_ol) = format_model_file_path(
            "local_gguf",
            None,
            Some("uncensored/a.gguf"),
            None,
            "model-a",
            &roots,
        );
        assert_eq!(p, "/srv/models/gguf/uncensored/a.gguf");
        assert!(!is_ol);

        // External HDD GGUF uses EXT_GGUF_BASE_DIR
        let (p, is_ol) = format_model_file_path(
            "ext_gguf",
            None,
            Some("uncensored/b.gguf"),
            None,
            "model-b",
            &roots,
        );
        assert_eq!(p, "/mnt/ext/gguf/uncensored/b.gguf");
        assert!(!is_ol);

        // Without roots, falls back to clean env placeholder
        let empty = ModelPathRoots::default();
        let (p, is_ol) = format_model_file_path(
            "ext_gguf",
            None,
            Some("uncensored/b.gguf"),
            None,
            "model-b",
            &empty,
        );
        assert_eq!(p, "$EXT_GGUF_BASE_DIR/uncensored/b.gguf");
        assert!(!is_ol);
        let info = ModelPathInfo {
            primary_path: p,
            is_ollama_only: false,
            source_kind: "ext_gguf".into(),
            ..Default::default()
        };
        assert_eq!(info.parent_dir(), None);

        // Sync + resolve roundtrip with .local-bench-env and catalog fields
        let root = temp_dir("model_paths");
        let data_dir = root.join("benchmark-outputs");
        let run_dir = data_dir.join("runs/r1");
        fs::create_dir_all(&run_dir).unwrap();
        fs::write(
            root.join(".local-bench-env"),
            "GGUF_BASE_DIR=/tmp/fake_nvme\nEXT_GGUF_BASE_DIR=/tmp/fake_ext\n",
        )
        .unwrap();
        fs::write(
            run_dir.join("reproducibility_master.json"),
            r#"{
              "models": [
                { "slug": "ol-only", "source_kind": "ollama_existing", "ollama_tag": "phi4:mini-q4", "tier": "tier1_standard" },
                { "slug": "nvme-m", "source_kind": "local_gguf", "gguf_rel_path": "dir/m.gguf", "mmproj_rel_path": "dir/mm.gguf", "draft_rel_path": "dir/dr.gguf", "tier": "tier2_custom" },
                { "slug": "ext-m", "source_kind": "ext_gguf", "gguf_rel_path": "dir/e.gguf", "tier": "tier3_ext_default" }
              ]
            }"#,
        )
        .unwrap();
        fs::write(
            run_dir.join("master_progress.json"),
            r#"{ "run_id": "r1", "total_planned_jobs": 0, "jobs": {} }"#,
        )
        .unwrap();
        let store = BenchmarkStore::open(data_dir.join("benchmarks.db")).unwrap();
        sync_run_dir_to_store(&store, &run_dir).unwrap();
        let snap = store.load_dashboard_snapshot(&data_dir, "r1", 10).unwrap();
        assert_eq!(snap.model_path_display("ol-only"), "/ollama/phi4:mini-q4");
        assert!(snap.model_path_info("ol-only").unwrap().is_ollama_only);
        assert_eq!(snap.model_path_info("ol-only").unwrap().parent_dir(), None);
        assert_eq!(
            snap.model_path_display("nvme-m"),
            "/tmp/fake_nvme/dir/m.gguf"
        );
        assert_eq!(
            snap.model_path_info("nvme-m").unwrap().mmproj_path.as_deref(),
            Some("/tmp/fake_nvme/dir/mm.gguf")
        );
        assert_eq!(
            snap.model_path_info("nvme-m").unwrap().draft_path.as_deref(),
            Some("/tmp/fake_nvme/dir/dr.gguf")
        );
        assert_eq!(
            snap.model_path_info("nvme-m").unwrap().parent_dir(),
            Some(PathBuf::from("/tmp/fake_nvme/dir"))
        );
        assert_eq!(snap.model_path_display("ext-m"), "/tmp/fake_ext/dir/e.gguf");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_run_config_loading_and_reproduce_commands() {
        let recipe = LlamaCppRecipe {
            model_source: "/models/my model.gguf".into(),
            mmproj_path: Some(PathBuf::from("/models/mmproj.gguf")),
            spec_draft_model: Some(PathBuf::from("/models/draft.gguf")),
            n_gpu_layers: 99,
            ctx_size: 49152,
            batch_size: 2048,
            ubatch_size: 512,
            flash_attn: "on".into(),
            cache_type_k: Some("q8_0".into()),
            cache_type_v: Some("q8_0".into()),
            jinja: true,
            no_warmup: true,
            extra_args: vec!["--spec-type".into(), "draft-mtp".into()],
            ..Default::default()
        };
        let gpu = GpuRunConfig {
            profile_name: "rtx3090".into(),
            mode: GpuSelectionMode::Single,
            gpu_indices: vec![1],
            flash_attention: Some(true),
            kv_cache_type: Some("q8_0".into()),
            num_parallel: Some(1),
            gpu_overhead_mib: Some(256),
            ..Default::default()
        };
        let cmd = render_llama_server_command(&recipe, Some(&gpu), None);
        assert!(cmd.starts_with("CUDA_VISIBLE_DEVICES=1 llama-server -m '/models/my model.gguf'"));
        assert!(cmd.contains("-c 49152"));
        assert!(cmd.contains("-ctk q8_0 -ctv q8_0"));
        assert!(cmd.contains("-md /models/draft.gguf"));
        assert!(cmd.contains("--spec-type draft-mtp"));

        let ol_recipe = OllamaRecipe {
            num_ctx: Some(32768),
            spawn_isolated_server: true,
            ..Default::default()
        };
        let pinfo = ModelPathInfo {
            primary_path: "/models/a.gguf".into(),
            is_ollama_only: false,
            source_kind: "local_gguf".into(),
            ..Default::default()
        };
        let snip = render_ollama_reproduce_snippet(
            &ol_recipe,
            Some(&gpu),
            "bench-a:latest",
            Some(&pinfo),
            &["RENDERER gemma4".into()],
        );
        assert!(snip.contains("FROM /models/a.gguf"));
        assert!(snip.contains("RENDERER gemma4"));
        assert!(snip.contains("OLLAMA_KV_CACHE_TYPE=q8_0"));
        assert!(snip.contains("ollama run bench-a:latest"));

        let cm = CatalogModelInfo {
            slug: "a".into(),
            temperature: Some(0.6),
            top_p: Some(0.95),
            top_k: Some(20),
            min_p: Some(0.0),
            ..Default::default()
        };
        assert_eq!(cm.sampling_summary(), "T=0.6 · top_p=0.95 · top_k=20 · min_p=0.0");

        let mut roots = ModelPathRoots::default();
        roots.merge_dotenv("VISION_IMAGE_DIR=/tmp/photos\n");
        assert_eq!(roots.vision_image_dir, Some(PathBuf::from("/tmp/photos")));
    }

    #[test]
    fn test_result_annotations_and_canonical_key() {
        let run_dir = Path::new("/data/bench/runs/r1");
        assert_eq!(canonical_annotation_key("r1", run_dir, "run"), "run");
        assert_eq!(
            canonical_annotation_key("r1", run_dir, "/data/bench/runs/r1/models/m/ollama/direct/p1"),
            "models/m/ollama/direct/p1"
        );
        assert_eq!(
            canonical_annotation_key("r1", run_dir, "./other/runs/r1/models/m/ollama/direct/p1/"),
            "models/m/ollama/direct/p1"
        );
        assert_eq!(
            canonical_annotation_key("r1", run_dir, "models\\m\\ollama\\opencode\\p1\\workspace"),
            "models/m/ollama/opencode/p1"
        );

        let dir = temp_dir("ann");
        let store = BenchmarkStore::open(dir.join("bench.db")).unwrap();
        let saved = store
            .upsert_result_annotation("r1", "models/m/p1", "trial", 9, "Great output", "keeper")
            .unwrap()
            .unwrap();
        assert_eq!(saved.stars, 5); // clamped
        store
            .upsert_result_annotation("r1", "run", "run", 4, "Solid run", "")
            .unwrap();
        let all = store.list_result_annotations("r1", None).unwrap();
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].target_key, "run"); // run-level sorts first
        assert_eq!(store.list_result_annotations("r1", Some(5)).unwrap().len(), 1);

        let csv_p = dir.join("ann.csv");
        let json_p = dir.join("ann.json");
        assert_eq!(store.export_annotations_csv("r1", &csv_p, Some(4)).unwrap(), 2);
        assert_eq!(store.export_annotations_json("r1", &json_p, Some(5)).unwrap(), 1);
        assert!(fs::read_to_string(&csv_p).unwrap().contains("Great output"));
        assert!(fs::read_to_string(&json_p).unwrap().contains("keeper"));

        // Clearing to 0 stars + empty note/tags deletes the row
        let deleted = store
            .upsert_result_annotation("r1", "models/m/p1", "trial", 0, "  ", "")
            .unwrap();
        assert!(deleted.is_none());
        assert_eq!(store.list_result_annotations("r1", None).unwrap().len(), 1);

        // ResultAnnotation::is_empty and resolve_result_dir
        assert!(ResultAnnotation::default().is_empty());
        assert!(!saved.is_empty());
        let real_trial = dir.join("runs/r1/models/m/p1");
        fs::create_dir_all(&real_trial).unwrap();
        assert_eq!(resolve_result_dir("r1", &dir.join("runs/r1"), "run"), dir.join("runs/r1"));
        assert_eq!(
            resolve_result_dir("r1", &dir.join("runs/r1"), "./other/runs/r1/models/m/p1"),
            real_trial
        );
        let fallback_dir = dir.join("elsewhere");
        fs::create_dir_all(&fallback_dir).unwrap();
        assert_eq!(
            resolve_result_dir("r1", &dir.join("runs/r1"), &fallback_dir.to_string_lossy()),
            fallback_dir
        );
        let missing = resolve_result_dir("r1", &dir.join("runs/r1"), "models/nope");
        assert_eq!(missing, dir.join("runs/r1/models/nope"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_snapshot_synthesis_model_paths_and_run_config_helpers() {
        use crate::models::{EngineKind, MlxRecipe, TelemetrySummary, TrialMetrics, TrialResult, TrialStatus, VllmRecipe};
        let root = temp_dir("synth");
        let store = BenchmarkStore::open(root.join("benchmarks.db")).unwrap();
        let run_dir = root.join("runs/synth-run");
        fs::create_dir_all(run_dir.join("configs")).unwrap();
        fs::write(run_dir.join("configs/m-local__llamacpp.toml"), "ctx = 8192\n").unwrap();

        let run = BenchmarkRun {
            id: "synth-run".into(),
            name: "Synth".into(),
            suite_name: "Custom Suite".into(),
            created_at: Utc::now(),
            finished_at: Some(Utc::now()),
            status: "completed".into(),
            system_prompt_hash: "h".into(),
            output_root_dir: run_dir.clone(),
            environment: HardwareEnvironment {
                os_name: "Linux".into(),
                os_version: "1".into(),
                kernel_version: "6".into(),
                arch: "x86_64".into(),
                cpu_brand: "CPU".into(),
                cpu_cores_logical: 8,
                ram_total_mib: 32768.0,
                gpus: vec![],
                telemetry_backend: "mock".into(),
            },
            notes: "n".into(),
        };
        store.insert_run(&run).unwrap();

        let lc_recipe = EngineRecipe::LlamaCpp(LlamaCppRecipe {
            model_source: "/models/m-local.gguf".into(),
            mmproj_path: Some("/models/mm.gguf".into()),
            spec_draft_model: Some("/models/draft.gguf".into()),
            ctx_size: 8192,
            cache_type_k: Some("q8_0".into()),
            cache_type_v: Some("f16".into()),
            ..Default::default()
        });
        let ol_recipe = EngineRecipe::Ollama(OllamaRecipe {
            num_ctx: Some(4096),
            spawn_isolated_server: true,
            ..Default::default()
        });
        let gpu_cfg = GpuRunConfig {
            profile_name: "rtx3090".into(),
            mode: GpuSelectionMode::Single,
            gpu_indices: vec![1],
            kv_cache_type: Some("q8_0".into()),
            ..Default::default()
        };

        let make_trial = |id: &str, engine: EngineKind, model: &str, harness: &str, status: TrialStatus, err: Option<&str>, recipe: &EngineRecipe, files: Vec<&str>| {
            let out_d = run_dir.join(format!("models/{}/{}/rtx3090/{}/p1", model, engine.as_str(), harness));
            let ws_d = out_d.join("workspace");
            TrialResult {
                id: id.into(),
                run_id: "synth-run".into(),
                engine,
                model_id: model.into(),
                config_name: "rtx3090".into(),
                harness_name: harness.into(),
                prompt_id: "p1".into(),
                prompt_title: "P1".into(),
                iteration: 1,
                is_warmup: false,
                status,
                error_message: err.map(str::to_string),
                started_at: Utc::now(),
                finished_at: Utc::now(),
                metrics: TrialMetrics {
                    decode_tps: 50.0,
                    prefill_tps: 1000.0,
                    completion_tokens: 100,
                    prompt_tokens: 50,
                    decode_duration_ms: 2000.0,
                    prefill_duration_ms: 50.0,
                    e2e_duration_ms: 2100.0,
                    ttft_ms: 50.0,
                    ..Default::default()
                },
                telemetry: TelemetrySummary::default(),
                output_dir: out_d,
                workspace_dir: ws_d,
                files_created: files.into_iter().map(str::to_string).collect(),
                output_bytes_written: 120,
                response_preview: "ok".into(),
                recipe_json: serde_json::to_string(recipe).unwrap(),
                gpu_config: Some(gpu_cfg.clone()),
            }
        };

        // Succeeded direct llamacpp
        store.insert_trial(&make_trial("t1", EngineKind::LlamaCpp, "m-local", "direct", TrialStatus::Succeeded, None, &lc_recipe, vec![]), &[]).unwrap();
        // Partial coding opencode (1 ok + 1 failed)
        store.insert_trial(&make_trial("t2", EngineKind::LlamaCpp, "m-local", "opencode", TrialStatus::Succeeded, None, &lc_recipe, vec!["index.html"]), &[]).unwrap();
        store.insert_trial(&make_trial("t3", EngineKind::LlamaCpp, "m-local", "opencode", TrialStatus::Failed, Some("boom"), &lc_recipe, vec![]), &[]).unwrap();
        // Failed ollama
        store.insert_trial(&make_trial("t4", EngineKind::Ollama, "ol:latest", "direct", TrialStatus::Failed, Some("err"), &ol_recipe, vec![]), &[]).unwrap();

        let snap = store.load_dashboard_snapshot(&root, "synth-run", 50).unwrap();
        assert_eq!(snap.jobs.len(), 3);
        assert!(snap.jobs.iter().any(|j| j.status == "succeeded"));
        assert!(snap.jobs.iter().any(|j| j.status == "partial" && j.error_message == "boom"));
        assert!(snap.jobs.iter().any(|j| j.status == "failed"));
        assert_eq!(snap.coding.len(), 2);
        assert!(snap.coding.iter().any(|c| c.has_html));
        assert!(snap.model_paths.contains_key("m-local"));
        assert!(snap.model_paths.contains_key("ol:latest"));
        assert_eq!(snap.model_path_display("missing"), "-");
        assert!(!snap.engines_for_model("m-local").is_empty());
        assert!(snap.annotation("run").is_none());

        // Standalone resolve_run_model_paths with empty catalog and empty jobs
        let standalone = store.resolve_run_model_paths(&root, "synth-run", &[], &[]).unwrap();
        assert_eq!(standalone.len(), 2);

        // ModelRunConfig helper coverage across all 4 engines + None
        let cfg_lc = snap.run_config("m-local", "llamacpp").unwrap();
        assert_eq!(cfg_lc.kv_cache_label(), "q8_0/f16");
        assert!(cfg_lc.short_summary().contains("spec"));
        assert!(cfg_lc.render_reproduce_command(None, snap.model_path_info("m-local")).contains("llama-server"));
        assert!(cfg_lc.pretty_recipe_json().contains("llama_cpp"));
        assert!(cfg_lc.pretty_gpu_config_json().contains("rtx3090"));
        assert!(cfg_lc.config_toml_rel.is_some());

        let cfg_ol = snap.run_config("ol:latest", "ollama").unwrap();
        assert_eq!(cfg_ol.ctx_size(), Some(4096));
        assert!(cfg_ol.short_summary().contains("isolated"));
        assert!(cfg_ol.render_reproduce_command(None, snap.model_path_info("ol:latest")).contains("ollama run"));

        let cfg_vllm = ModelRunConfig {
            recipe: Some(EngineRecipe::Vllm(VllmRecipe { model: "org/m".into(), max_model_len: Some(2048), ..Default::default() })),
            gpu_config: Some(GpuRunConfig::cpu_only()),
            ..Default::default()
        };
        assert_eq!(cfg_vllm.ctx_size(), Some(2048));
        assert!(cfg_vllm.short_summary().contains("CPU"));
        assert!(cfg_vllm.render_reproduce_command(None, None).contains("vllm serve"));

        let cfg_mlx = ModelRunConfig {
            recipe: Some(EngineRecipe::Mlx(MlxRecipe { model: "mlx/m".into(), ..Default::default() })),
            gpu_config: Some(GpuRunConfig::auto()),
            ..Default::default()
        };
        assert_eq!(cfg_mlx.ctx_size(), None);
        assert!(cfg_mlx.short_summary().contains("GPU=auto"));
        assert!(cfg_mlx.render_reproduce_command(None, None).contains("mlx_lm.server"));

        let cfg_none = ModelRunConfig::default();
        assert_eq!(cfg_none.short_summary(), "-");
        assert_eq!(cfg_none.pretty_recipe_json(), "{}");
        assert!(cfg_none.render_reproduce_command(None, None).contains("no recorded"));

        // IncompatibleModelRecord deserialize_string_or_vec variants
        let inc_arr: IncompatibleModelRecord = serde_json::from_str(r#"{"detected_files":["a", 1]}"#).unwrap();
        assert_eq!(inc_arr.detected_files, "a, 1");
        let inc_num: IncompatibleModelRecord = serde_json::from_str(r#"{"detected_files":42}"#).unwrap();
        assert_eq!(inc_num.detected_files, "42");
        let inc_null: IncompatibleModelRecord = serde_json::from_str(r#"{"detected_files":null}"#).unwrap();
        assert_eq!(inc_null.detected_files, "");

        let cm_def = CatalogModelInfo { use_engine_defaults: true, ..Default::default() };
        assert_eq!(cm_def.sampling_summary(), "engine defaults");
        assert_eq!(cm_def.mode_label(), "engine defaults");
        let cm_cust = CatalogModelInfo { use_engine_defaults: false, repeat_penalty: Some(1.1), presence_penalty: Some(0.2), ..Default::default() };
        assert_eq!(cm_cust.mode_label(), "custom README");
        assert!(cm_cust.sampling_summary().contains("rep=1.1"));

        let _ = fs::remove_dir_all(&root);
    }
}
