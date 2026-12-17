use crate::dashboard::theme::{
    self, ACCENT_AMBER, ACCENT_BLUE, ACCENT_CYAN, ACCENT_GREEN, ACCENT_PURPLE, ACCENT_RED,
    ACCENT_SLATE, TEXT_MUTED,
};
use crate::dashboard::{DashboardApp, DashboardTab};
use crate::presets::{load_suite_file, SuitePreset};
use anyhow::{anyhow, Result};
use bench_core::{
    default_gpu_configs_for_hardware, merge_prompt_suites, BenchmarkPlan, DiscoveredModel,
    EngineRecipe, GpuRunConfig, GpuSnapshot, HarnessConfig, HarnessKind, LlamaCppRecipe,
    McpServerConfig, ModelPathRoots, ModelTarget, PromptItem, PromptSuite, SamplingParams,
    WorkspaceLayout, DEFAULT_SYSTEM_PROMPT,
};
use bench_harness::{default_harness_presets, detect_harness_availability, HarnessAvailability};
use eframe::egui::{self, RichText};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TaskSourceMode {
    #[default]
    Preset,
    CustomToml,
    InlinePrompt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DraftEngineChoice {
    #[default]
    LlamaCpp,
    OllamaImport,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilePickTarget {
    DraftGguf,
    DraftMmproj,
    DraftSpec,
    VisionDir,
    CustomSuiteToml,
    TaskImportDataset,
    TaskSeedDir,
    TaskImage,
    TaskExportToml,
    TaskExportJsonl,
    InspectorExportCsv,
    InspectorExportJson,
}

pub struct SetupState {
    pub ollama_url: String,
    pub discovered_models: Vec<DiscoveredModel>,
    pub discovery_busy: bool,
    pub discovery_status: String,

    // Selected Ollama models (separate sets for Ollama vs llama.cpp via ollama://)
    pub selected_ollama_models: BTreeSet<String>,
    pub selected_ollama_as_llama: BTreeSet<String>,

    // Saved ModelTargets from SQLite
    pub saved_targets: Vec<ModelTarget>,
    pub selected_saved_ids: BTreeSet<String>,

    // Draft GGUF target builder
    pub draft_engine: DraftEngineChoice,
    pub draft_label: String,
    pub draft_config_name: String,
    pub draft_gguf_path: String,
    pub draft_mmproj_path: String,
    pub draft_spec_path: String,
    pub draft_vision: bool,
    pub draft_delete_after_import: bool,

    // Clone from previous catalog
    pub clone_catalog_slug: Option<String>,

    // Run metadata & loop
    pub run_name: String,
    pub run_id_override: String,
    pub resume: bool,
    pub retry_failed: bool,
    pub layout_hierarchical: bool,
    pub iterations: u32,
    pub warmup_runs: u32,
    pub cooldown_ms: u64,
    pub telemetry_interval_ms: u64,
    pub harness_timeout_secs: u64,

    // Sampling
    pub temperature: f32,
    pub top_p: f32,
    pub top_k_str: String,
    pub min_p_str: String,
    pub repeat_penalty_str: String,
    pub presence_penalty_str: String,
    pub max_tokens: u32,
    pub seed_str: String,

    // Engine tuning (llama.cpp)
    pub llama_ngl: i32,
    pub llama_ctx: u32,
    pub llama_batch: u32,
    pub llama_ubatch: u32,
    pub llama_fa: String,
    pub llama_ctk: String,
    pub llama_ctv: String,
    pub llama_load_mode: String,
    pub llama_jinja: bool,
    pub llama_no_warmup: bool,
    pub llama_extra_args: String,

    // Engine tuning (Ollama)
    pub ollama_keep_alive: String,
    pub ollama_isolated: bool,
    pub ollama_flush: bool,
    pub ollama_modelfile_directives: String,

    // GPU selection
    pub available_gpu_profiles: Vec<GpuRunConfig>,
    pub selected_gpu_profiles: BTreeSet<String>,
    pub custom_gpu_spec: String,

    // Tasks / Prompt Suites
    pub task_mode: TaskSourceMode,
    pub preset_suites: Vec<SuitePreset>,
    pub selected_preset_ids: BTreeSet<String>,
    pub vision_image_dir: String,
    pub limit_prompts: bool,
    pub limit_prompts_count: usize,
    pub custom_toml_path: String,
    pub custom_toml_suite: Option<PromptSuite>,
    pub custom_toml_error: String,
    pub inline_title: String,
    pub inline_prompt: String,
    pub inline_system_prompt: String,

    // Harnesses
    pub harnesses: Vec<HarnessConfig>,
    pub harness_availability: Vec<HarnessAvailability>,
    pub selected_harnesses: BTreeSet<String>,
    pub zed_external_agents: Vec<String>,
    pub custom_harness_names: BTreeSet<String>,
    pub new_h_name: String,
    pub new_h_binary: String,
    pub new_h_args: String,
    pub new_h_env: String,
    pub new_h_timeout: u64,
    pub new_h_mcp: bool,
    pub new_h_notes: String,

    // MCP Servers (external stdio servers injected into direct/agentic runs)
    pub mcp_servers: Vec<McpServerConfig>,
    pub new_mcp_name: String,
    pub new_mcp_cmd: String,
    pub new_mcp_args: String,
    pub new_mcp_env: String,
    pub mcp_probe_status: BTreeMap<String, String>,
    pub mcp_server_snippet: String,

    // Active runner state
    pub is_running: bool,
    pub cancel_flag: Arc<AtomicBool>,
    pub progress_step: usize,
    pub progress_total: usize,
    pub active_run_id: Option<String>,
    pub active_banner: String,
    pub live_stream_buf: String,
    pub event_log: VecDeque<String>,
    pub feedback: String,
}

impl SetupState {
    pub fn new(
        data_dir: &Path,
        ollama_url: String,
        detected_gpus: &[GpuSnapshot],
        saved_targets: Vec<ModelTarget>,
        saved_harnesses: Vec<HarnessConfig>,
        preset_suites: Vec<SuitePreset>,
        zed_external_agents: Vec<String>,
    ) -> Self {
        let mut available_gpu_profiles = default_gpu_configs_for_hardware(detected_gpus);
        available_gpu_profiles.push(GpuRunConfig::auto());
        available_gpu_profiles.push(GpuRunConfig::cpu_only());

        let mut selected_gpu_profiles = BTreeSet::new();
        // Default to the first single-GPU profile if available, else auto
        if let Some(first_single) = available_gpu_profiles
            .iter()
            .find(|p| p.mode == bench_core::GpuSelectionMode::Single)
        {
            selected_gpu_profiles.insert(first_single.profile_name.clone());
        }

        let builtin_names: BTreeSet<String> = default_harness_presets()
            .iter()
            .map(|h| h.name.clone())
            .collect();
        let mut harnesses = default_harness_presets();
        let mut custom_harness_names = BTreeSet::new();
        for saved in saved_harnesses {
            if !builtin_names.contains(&saved.name) {
                custom_harness_names.insert(saved.name.clone());
            }
            if let Some(slot) = harnesses.iter_mut().find(|h| h.name == saved.name) {
                *slot = saved;
            } else {
                harnesses.push(saved);
            }
        }
        let harness_availability = detect_harness_availability(&harnesses);
        let mut selected_harnesses = BTreeSet::new();
        selected_harnesses.insert("direct".into());

        let roots = ModelPathRoots::discover(data_dir);
        let vision_image_dir = roots
            .vision_image_dir
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();

        let mut selected_preset_ids = BTreeSet::new();
        if let Some(first) = preset_suites.first() {
            selected_preset_ids.insert(first.id.clone());
        }

        Self {
            ollama_url,
            discovered_models: Vec::new(),
            discovery_busy: false,
            discovery_status: "Click Refresh Ollama to discover models.".into(),
            selected_ollama_models: BTreeSet::new(),
            selected_ollama_as_llama: BTreeSet::new(),
            saved_targets,
            selected_saved_ids: BTreeSet::new(),
            draft_engine: DraftEngineChoice::LlamaCpp,
            draft_label: String::new(),
            draft_config_name: "custom".into(),
            draft_gguf_path: String::new(),
            draft_mmproj_path: String::new(),
            draft_spec_path: String::new(),
            draft_vision: false,
            draft_delete_after_import: true,
            clone_catalog_slug: None,
            run_name: format!("gui-bench-{}", chrono::Local::now().format("%m%d-%H%M")),
            run_id_override: String::new(),
            resume: false,
            retry_failed: false,
            layout_hierarchical: true,
            iterations: 1,
            warmup_runs: 0,
            cooldown_ms: 1000,
            telemetry_interval_ms: 250,
            harness_timeout_secs: 300,
            temperature: 0.6,
            top_p: 0.95,
            top_k_str: String::new(),
            min_p_str: String::new(),
            repeat_penalty_str: String::new(),
            presence_penalty_str: String::new(),
            max_tokens: 512,
            seed_str: "42".into(),
            llama_ngl: 99,
            llama_ctx: 8192,
            llama_batch: 2048,
            llama_ubatch: 512,
            llama_fa: "on".into(),
            llama_ctk: "f16".into(),
            llama_ctv: "f16".into(),
            llama_load_mode: "auto".into(),
            llama_jinja: true,
            llama_no_warmup: true,
            llama_extra_args: String::new(),
            ollama_keep_alive: "5m".into(),
            ollama_isolated: true,
            ollama_flush: true,
            ollama_modelfile_directives: String::new(),
            available_gpu_profiles,
            selected_gpu_profiles,
            custom_gpu_spec: String::new(),
            task_mode: TaskSourceMode::Preset,
            preset_suites,
            selected_preset_ids,
            vision_image_dir,
            limit_prompts: false,
            limit_prompts_count: 3,
            custom_toml_path: String::new(),
            custom_toml_suite: None,
            custom_toml_error: String::new(),
            inline_title: "Quick Prompt".into(),
            inline_prompt: "Explain in 3 concise bullet points how KV cache quantization reduces VRAM usage during LLM decoding.".into(),
            inline_system_prompt: DEFAULT_SYSTEM_PROMPT.into(),
            harnesses,
            harness_availability,
            selected_harnesses,
            zed_external_agents,
            custom_harness_names,
            new_h_name: String::new(),
            new_h_binary: String::new(),
            new_h_args: "--prompt\n{{combined_prompt}}".into(),
            new_h_env: "OPENAI_BASE_URL={{proxy_openai_url}}\nOPENAI_API_KEY=llm-bench-local".into(),
            new_h_timeout: 300,
            new_h_mcp: true,
            new_h_notes: String::new(),
            mcp_servers: Vec::new(),
            new_mcp_name: String::new(),
            new_mcp_cmd: String::new(),
            new_mcp_args: String::new(),
            new_mcp_env: String::new(),
            mcp_probe_status: BTreeMap::new(),
            mcp_server_snippet: build_mcp_server_snippet(data_dir),
            is_running: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            progress_step: 0,
            progress_total: 0,
            active_run_id: None,
            active_banner: "Idle — configure models, GPU, task suite, and harnesses, then click Start Benchmark.".into(),
            live_stream_buf: String::new(),
            event_log: VecDeque::with_capacity(300),
            feedback: String::new(),
        }
    }

    pub fn push_log(&mut self, msg: String) {
        if self.event_log.len() >= 300 {
            self.event_log.pop_front();
        }
        self.event_log.push_back(msg);
    }

    pub fn append_stream(&mut self, delta: &str) {
        self.live_stream_buf.push_str(delta);
        if self.live_stream_buf.len() > 24_000 {
            let mut drain_to = self.live_stream_buf.len() - 16_000;
            while drain_to < self.live_stream_buf.len()
                && !self.live_stream_buf.is_char_boundary(drain_to)
            {
                drain_to += 1;
            }
            self.live_stream_buf.drain(..drain_to);
        }
    }

    pub fn sampling_params(&self) -> Result<SamplingParams> {
        let parse_opt_f32 = |label: &str, s: &str| -> Result<Option<f32>> {
            let t = s.trim();
            if t.is_empty() {
                Ok(None)
            } else {
                t.parse::<f32>()
                    .map(Some)
                    .map_err(|_| anyhow!("Invalid {}: '{}'", label, t))
            }
        };
        let parse_opt_u32 = |label: &str, s: &str| -> Result<Option<u32>> {
            let t = s.trim();
            if t.is_empty() {
                Ok(None)
            } else {
                t.parse::<u32>()
                    .map(Some)
                    .map_err(|_| anyhow!("Invalid {}: '{}'", label, t))
            }
        };
        let parse_opt_i64 = |label: &str, s: &str| -> Result<Option<i64>> {
            let t = s.trim();
            if t.is_empty() {
                Ok(None)
            } else {
                t.parse::<i64>()
                    .map(Some)
                    .map_err(|_| anyhow!("Invalid {}: '{}'", label, t))
            }
        };
        Ok(SamplingParams {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: parse_opt_u32("top_k", &self.top_k_str)?,
            min_p: parse_opt_f32("min_p", &self.min_p_str)?,
            repeat_penalty: parse_opt_f32("repeat_penalty", &self.repeat_penalty_str)?,
            presence_penalty: parse_opt_f32("presence_penalty", &self.presence_penalty_str)?,
            max_tokens: self.max_tokens.max(1),
            seed: parse_opt_i64("seed", &self.seed_str)?,
        })
    }

    pub fn build_draft_target(&self) -> Result<ModelTarget> {
        let gguf = self.draft_gguf_path.trim();
        if gguf.is_empty() {
            return Err(anyhow!("GGUF model path is required."));
        }
        let cfg_name = if self.draft_config_name.trim().is_empty() {
            "custom".to_string()
        } else {
            self.draft_config_name.trim().to_string()
        };
        let label = if self.draft_label.trim().is_empty() {
            Path::new(gguf)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("local-model")
                .to_string()
        } else {
            self.draft_label.trim().to_string()
        };
        let mmproj = non_empty_path(&self.draft_mmproj_path);
        let spec = non_empty_path(&self.draft_spec_path);
        let sampling = self.sampling_params()?;

        let mut target = match self.draft_engine {
            DraftEngineChoice::LlamaCpp => {
                let mut r = self.build_llama_recipe(gguf.to_string());
                r.mmproj_path = mmproj;
                r.spec_draft_model = spec;
                ModelTarget::llamacpp(&label, &cfg_name, r)
            }
            DraftEngineChoice::OllamaImport => {
                let directives: Vec<String> = self
                    .ollama_modelfile_directives
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .map(String::from)
                    .collect();
                let mut t = ModelTarget::ollama(&label, &cfg_name);
                if let EngineRecipe::Ollama(ref mut r) = t.recipe {
                    r.base_url = self.ollama_url.clone();
                    r.num_ctx = Some(self.llama_ctx);
                    r.keep_alive = self.ollama_keep_alive.clone();
                    r.spawn_isolated_server = self.ollama_isolated;
                    r.flush_after_model = self.ollama_flush;
                    r.import_gguf_path = Some(PathBuf::from(gguf));
                    r.import_mmproj_path = mmproj;
                    r.import_modelfile_directives = directives;
                    r.delete_imported_after_run = self.draft_delete_after_import;
                }
                t
            }
        };
        target.sampling = sampling;
        target.supports_vision = Some(self.draft_vision || non_empty_path(&self.draft_mmproj_path).is_some());
        Ok(target)
    }

    fn build_llama_recipe(&self, model_source: String) -> LlamaCppRecipe {
        let extra_args: Vec<String> = self
            .llama_extra_args
            .split_whitespace()
            .map(String::from)
            .collect();
        let opt_kv = |s: &str| -> Option<String> {
            let t = s.trim();
            if t.is_empty() || t == "default" {
                None
            } else {
                Some(t.to_string())
            }
        };
        LlamaCppRecipe {
            model_source,
            n_gpu_layers: self.llama_ngl,
            ctx_size: self.llama_ctx,
            batch_size: self.llama_batch,
            ubatch_size: self.llama_ubatch,
            flash_attn: self.llama_fa.clone(),
            cache_type_k: opt_kv(&self.llama_ctk),
            cache_type_v: opt_kv(&self.llama_ctv),
            load_mode: Some(self.llama_load_mode.clone()),
            jinja: self.llama_jinja,
            no_warmup: self.llama_no_warmup,
            extra_args,
            ..Default::default()
        }
    }

    fn resolve_suite(&self) -> Result<PromptSuite> {
        let mut suite = match self.task_mode {
            TaskSourceMode::Preset => {
                let checked: Vec<&SuitePreset> = self
                    .preset_suites
                    .iter()
                    .filter(|p| self.selected_preset_ids.contains(&p.id))
                    .collect();
                if checked.is_empty() {
                    return Err(anyhow!("Select at least one task suite."));
                }
                for preset in &checked {
                    if preset.is_vision_template && preset.missing_env_hint.is_some() {
                        return Err(anyhow!(
                            "Vision suite '{}' requires VISION_IMAGE_DIR to be set before running.",
                            preset.label
                        ));
                    }
                }
                let suites: Vec<PromptSuite> = checked.iter().map(|p| p.suite.clone()).collect();
                let combined_name = if suites.len() == 1 {
                    suites[0].name.clone()
                } else {
                    format!("Combined ({} suites)", suites.len())
                };
                merge_prompt_suites(&suites, "combined-gui-suite", &combined_name)
            }
            TaskSourceMode::CustomToml => self
                .custom_toml_suite
                .clone()
                .ok_or_else(|| anyhow!("Load a valid custom .toml prompt suite first."))?,
            TaskSourceMode::InlinePrompt => {
                let body = self.inline_prompt.trim();
                if body.is_empty() {
                    return Err(anyhow!("Enter a non-empty inline prompt."));
                }
                let title = if self.inline_title.trim().is_empty() {
                    "Inline Prompt".to_string()
                } else {
                    self.inline_title.trim().to_string()
                };
                PromptSuite {
                    id: "inline-prompt".into(),
                    name: "Inline Prompt".into(),
                    description: "Single custom prompt entered in the GUI.".into(),
                    system_prompt_template: self.inline_system_prompt.clone(),
                    skill_files: Vec::new(),
                    prompts: vec![PromptItem {
                        id: "inline_01".into(),
                        title,
                        category: "custom".into(),
                        prompt: body.to_string(),
                        system_prompt_override: None,
                        seed_dir: None,
                        max_tokens_override: None,
                        images: Vec::new(),
                        ..Default::default()
                    }],
                }
            }
        };
        if self.limit_prompts && self.limit_prompts_count > 0 && suite.prompts.len() > self.limit_prompts_count {
            suite.prompts.truncate(self.limit_prompts_count);
        }
        if suite.prompts.is_empty() {
            return Err(anyhow!("Selected task suite has 0 prompts."));
        }
        Ok(suite)
    }

    pub fn build_plan(&self, detected_gpus: &[GpuSnapshot]) -> Result<(BenchmarkPlan, usize)> {
        let sampling = self.sampling_params()?;

        let mut base_targets = Vec::new();
        for model_id in &self.selected_ollama_models {
            let mut t = ModelTarget::ollama(model_id, "ollama-gui");
            if let EngineRecipe::Ollama(ref mut r) = t.recipe {
                r.base_url = self.ollama_url.clone();
                r.num_ctx = Some(self.llama_ctx);
                r.keep_alive = self.ollama_keep_alive.clone();
                r.spawn_isolated_server = self.ollama_isolated;
                r.flush_after_model = self.ollama_flush;
            }
            t.sampling = sampling.clone();
            base_targets.push(t);
        }
        for model_id in &self.selected_ollama_as_llama {
            let r = self.build_llama_recipe(format!("ollama://{}", model_id));
            let mut t = ModelTarget::llamacpp(model_id, "llamacpp-gui", r);
            t.sampling = sampling.clone();
            base_targets.push(t);
        }
        for saved in &self.saved_targets {
            if self.selected_saved_ids.contains(&saved.id) {
                let mut cloned = saved.clone();
                cloned.sampling = sampling.clone();
                base_targets.push(cloned);
            }
        }
        if base_targets.is_empty() {
            return Err(anyhow!("Select at least one Ollama model or saved GGUF target."));
        }

        let mut gpu_profiles: Vec<GpuRunConfig> = self
            .available_gpu_profiles
            .iter()
            .filter(|p| self.selected_gpu_profiles.contains(&p.profile_name))
            .cloned()
            .collect();
        let spec = self.custom_gpu_spec.trim();
        if !spec.is_empty() {
            let cfg = GpuRunConfig::parse_spec(spec, detected_gpus)
                .map_err(|e| anyhow!("Invalid custom GPU spec: {}", e))?;
            gpu_profiles.push(cfg);
        }

        let targets: Vec<ModelTarget> = if gpu_profiles.is_empty() {
            base_targets
        } else {
            let mut expanded = Vec::with_capacity(base_targets.len() * gpu_profiles.len());
            for base in &base_targets {
                for gcfg in &gpu_profiles {
                    expanded.push(base.clone().with_gpu_config(gcfg.clone()));
                }
            }
            expanded
        };

        let mut harnesses: Vec<HarnessConfig> = self
            .harnesses
            .iter()
            .filter(|h| self.selected_harnesses.contains(&h.name))
            .cloned()
            .collect();
        for h in &mut harnesses {
            if self.harness_timeout_secs > 0 && h.kind != HarnessKind::Direct {
                h.timeout_secs = self.harness_timeout_secs;
            }
        }
        if harnesses.is_empty() {
            return Err(anyhow!("Select at least one harness (e.g. direct)."));
        }

        let suite = self.resolve_suite()?;
        let iterations = self.iterations.max(1);
        let total_steps =
            targets.len() * harnesses.len() * suite.prompts.len() * (iterations as usize + self.warmup_runs as usize);

        let run_id_override = {
            let t = self.run_id_override.trim();
            if t.is_empty() { None } else { Some(t.to_string()) }
        };
        let run_name = if self.run_name.trim().is_empty() {
            "gui-benchmark".to_string()
        } else {
            self.run_name.trim().to_string()
        };

        let plan = BenchmarkPlan {
            run_name,
            suite,
            targets,
            harnesses,
            mcp_servers: self.mcp_servers.clone(),
            iterations,
            warmup_runs: self.warmup_runs,
            cooldown_ms: self.cooldown_ms,
            telemetry_interval_ms: self.telemetry_interval_ms.max(50),
            notes: "Launched from llm-bench-dashboard Run Setup".into(),
            run_id_override,
            workspace_layout: if self.layout_hierarchical {
                WorkspaceLayout::Hierarchical
            } else {
                WorkspaceLayout::LegacyFlat
            },
            resume_from_checkpoint: self.resume,
            retry_failed_on_resume: self.retry_failed,
        };
        Ok((plan, total_steps))
    }

    pub fn matrix_counts(&self) -> (usize, usize, usize, usize, usize) {
        let base_models = self.selected_ollama_models.len()
            + self.selected_ollama_as_llama.len()
            + self.selected_saved_ids.len();
        let gpus = (self.selected_gpu_profiles.len()
            + usize::from(!self.custom_gpu_spec.trim().is_empty()))
        .max(1);
        let harnesses = self.selected_harnesses.len();
        let raw_prompts = match self.task_mode {
            TaskSourceMode::Preset => self
                .preset_suites
                .iter()
                .filter(|p| self.selected_preset_ids.contains(&p.id))
                .map(|p| p.suite.prompts.len())
                .sum(),
            TaskSourceMode::CustomToml => self
                .custom_toml_suite
                .as_ref()
                .map(|s| s.prompts.len())
                .unwrap_or(0),
            TaskSourceMode::InlinePrompt => usize::from(!self.inline_prompt.trim().is_empty()),
        };
        let prompts = if self.limit_prompts && self.limit_prompts_count > 0 {
            raw_prompts.min(self.limit_prompts_count)
        } else {
            raw_prompts
        };
        let iters = self.iterations.max(1) as usize + self.warmup_runs as usize;
        (base_models, gpus, harnesses, prompts, base_models * gpus * harnesses * prompts * iters)
    }

    /// Generate a concise equivalent `llm-bench run` CLI command for terminal / systemd use.
    pub fn render_cli_command(&self, data_dir: &Path) -> String {
        let mut parts = vec![
            "llm-bench".to_string(),
            "--data-dir".into(),
            quote_arg(&data_dir.to_string_lossy()),
            "run".into(),
            "--name".into(),
            quote_arg(if self.run_name.trim().is_empty() { "bench" } else { self.run_name.trim() }),
        ];
        if !self.run_id_override.trim().is_empty() {
            parts.push("--run-id".into());
            parts.push(quote_arg(self.run_id_override.trim()));
        }
        if self.resume {
            parts.push("--resume".into());
        }
        if self.retry_failed {
            parts.push("--retry-failed".into());
        }
        if !self.selected_ollama_models.is_empty() {
            parts.push("--engine".into());
            parts.push("ollama".into());
            for m in &self.selected_ollama_models {
                parts.push("--model".into());
                parts.push(quote_arg(m));
            }
            parts.push("--num-ctx".into());
            parts.push(self.llama_ctx.to_string());
        } else if !self.selected_ollama_as_llama.is_empty() {
            parts.push("--engine".into());
            parts.push("llamacpp".into());
            for m in &self.selected_ollama_as_llama {
                parts.push("--model".into());
                parts.push(quote_arg(&format!("ollama://{}", m)));
            }
            parts.push("--llama-ctx".into());
            parts.push(self.llama_ctx.to_string());
            parts.push("--llama-ngl".into());
            parts.push(self.llama_ngl.to_string());
            parts.push("--llama-fa".into());
            parts.push(self.llama_fa.clone());
        } else if let Some(first) = self
            .saved_targets
            .iter()
            .find(|t| self.selected_saved_ids.contains(&t.id))
        {
            parts.push("--engine".into());
            parts.push(match &first.recipe {
                EngineRecipe::LlamaCpp(_) => "llamacpp".into(),
                EngineRecipe::Ollama(_) => "ollama".into(),
                EngineRecipe::Vllm(_) => "vllm".into(),
                EngineRecipe::Mlx(_) => "mlx".into(),
            });
            parts.push("--model".into());
            let src = match &first.recipe {
                EngineRecipe::LlamaCpp(r) => r.model_source.as_str(),
                _ => first.model_id.as_str(),
            };
            parts.push(quote_arg(src));
        }

        for pname in &self.selected_gpu_profiles {
            if let Some(cfg) = self
                .available_gpu_profiles
                .iter()
                .find(|p| &p.profile_name == pname)
            {
                let spec = match cfg.mode {
                    bench_core::GpuSelectionMode::CpuOnly => "cpu".to_string(),
                    bench_core::GpuSelectionMode::Auto => "auto".to_string(),
                    _ => cfg
                        .gpu_indices
                        .iter()
                        .map(|i| i.to_string())
                        .collect::<Vec<_>>()
                        .join(","),
                };
                if !spec.is_empty() {
                    parts.push("--gpu-config".into());
                    parts.push(spec);
                }
            }
        }
        if !self.custom_gpu_spec.trim().is_empty() {
            parts.push("--gpu-config".into());
            parts.push(quote_arg(self.custom_gpu_spec.trim()));
        }

        for h in &self.selected_harnesses {
            parts.push("--harness".into());
            parts.push(quote_arg(h));
        }
        if self.task_mode == TaskSourceMode::Preset {
            let checked: Vec<&SuitePreset> = self
                .preset_suites
                .iter()
                .filter(|p| self.selected_preset_ids.contains(&p.id))
                .collect();
            if checked.len() == 1 {
                if let Some(sp) = &checked[0].source_path {
                    parts.push("--prompts-file".into());
                    parts.push(quote_arg(&sp.to_string_lossy()));
                }
            } else if checked.len() > 1 {
                parts.push("# (multi-suite merged in GUI; export a combined TOML from Tasks Studio for CLI)".into());
            }
        } else if self.task_mode == TaskSourceMode::CustomToml && !self.custom_toml_path.trim().is_empty() {
            parts.push("--prompts-file".into());
            parts.push(quote_arg(self.custom_toml_path.trim()));
        } else if self.task_mode == TaskSourceMode::InlinePrompt && !self.inline_prompt.trim().is_empty() {
            parts.push("--prompt".into());
            parts.push(quote_arg(self.inline_prompt.trim()));
        }

        parts.push("--temperature".into());
        parts.push(format!("{:.2}", self.temperature));
        parts.push("--top-p".into());
        parts.push(format!("{:.2}", self.top_p));
        parts.push("--max-tokens".into());
        parts.push(self.max_tokens.to_string());
        parts.push("--iterations".into());
        parts.push(self.iterations.max(1).to_string());
        if self.warmup_runs > 0 {
            parts.push("--warmup".into());
            parts.push(self.warmup_runs.to_string());
        }
        parts.push("--cooldown-ms".into());
        parts.push(self.cooldown_ms.to_string());
        parts.join(" ")
    }
}

fn non_empty_path(s: &str) -> Option<PathBuf> {
    let t = s.trim();
    if t.is_empty() {
        None
    } else {
        Some(PathBuf::from(t))
    }
}

fn build_mcp_server_snippet(data_dir: &Path) -> String {
    let exe_cmd = std::env::current_exe()
        .ok()
        .and_then(|p| {
            p.parent().map(|dir| {
                let cli = dir.join("llm-bench");
                if cli.is_file() {
                    cli.to_string_lossy().into_owned()
                } else {
                    "llm-bench".to_string()
                }
            })
        })
        .unwrap_or_else(|| "llm-bench".to_string());
    let abs_data = std::fs::canonicalize(data_dir)
        .unwrap_or_else(|_| data_dir.to_path_buf())
        .to_string_lossy()
        .into_owned();
    let val = serde_json::json!({
        "mcpServers": {
            "llm-bench": {
                "command": exe_cmd,
                "args": ["--data-dir", abs_data, "mcp-serve"]
            }
        }
    });
    serde_json::to_string_pretty(&val).unwrap_or_default()
}

fn quote_arg(s: &str) -> String {
    if !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_./:=@,+".contains(&b))
    {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

pub fn show(app: &mut DashboardApp, ui: &mut egui::Ui) {
    // Actions collected to avoid borrow conflicts while rendering
    let mut do_start = false;
    let mut do_cancel = false;
    let mut do_copy_cli = false;
    let mut do_refresh_ollama = false;
    let mut do_save_target = false;
    let mut delete_target_id: Option<String> = None;
    let mut do_clone_catalog: Option<String> = None;
    let mut do_reload_suites = false;
    let mut do_open_tasks = false;
    let mut do_load_custom_toml = false;
    let mut do_probe_harnesses = false;
    let mut do_save_harness = false;
    let mut delete_harness_name: Option<String> = None;
    let mut do_add_mcp = false;
    let mut toggle_mcp: Option<McpServerConfig> = None;
    let mut test_mcp: Option<McpServerConfig> = None;
    let mut delete_mcp_name: Option<String> = None;
    let mut pick_file: Option<(FilePickTarget, &'static str, bool)> = None;

    // Persistent top Launch & Live Monitor Card
    theme::card_frame().show(ui, |ui| {
        let (models_n, gpus_n, h_n, p_n, total_steps) = app.setup.matrix_counts();
        ui.horizontal_wrapped(|ui| {
            ui.strong("Run Setup & Launcher");
            ui.separator();
            theme::badge(
                ui,
                &format!(
                    "{} model × {} GPU × {} harness × {} prompt = {} steps",
                    models_n, gpus_n, h_n, p_n, total_steps
                ),
                if total_steps > 0 { ACCENT_CYAN } else { ACCENT_SLATE },
            );

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Copy CLI Command").clicked() {
                    do_copy_cli = true;
                }
                if app.setup.is_running {
                    let stop_btn = egui::Button::new(RichText::new("Stop / Cancel").strong().color(egui::Color32::WHITE))
                        .fill(egui::Color32::from_rgb(185, 28, 28));
                    if ui.add(stop_btn).clicked() {
                        do_cancel = true;
                    }
                    ui.spinner();
                } else {
                    let start_btn = egui::Button::new(RichText::new("Start Benchmark").strong().color(egui::Color32::WHITE))
                        .fill(egui::Color32::from_rgb(22, 163, 74));
                    if ui.add_enabled(total_steps > 0, start_btn).clicked() {
                        do_start = true;
                    }
                }
            });
        });

        if !app.setup.feedback.is_empty() {
            ui.label(RichText::new(&app.setup.feedback).small().color(ACCENT_AMBER));
        }

        // Live progress monitor when running or after a run produced logs
        if app.setup.is_running || !app.setup.event_log.is_empty() {
            ui.add_space(6.0);
            let frac = if app.setup.progress_total > 0 {
                (app.setup.progress_step as f32 / app.setup.progress_total as f32).clamp(0.0, 1.0)
            } else if app.setup.is_running {
                0.0
            } else {
                1.0
            };
            ui.add(
                egui::ProgressBar::new(frac)
                    .desired_height(16.0)
                    .text(format!(
                        "[{}/{}] {}",
                        app.setup.progress_step, app.setup.progress_total, app.setup.active_banner
                    ))
                    .fill(if app.setup.is_running { ACCENT_BLUE } else { ACCENT_GREEN }),
            );
            ui.add_space(4.0);
            ui.columns(2, |cols| {
                theme::code_frame().show(&mut cols[0], |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Live Event Log").small().strong().color(TEXT_MUTED));
                        if !app.setup.is_running && ui.small_button("Clear").clicked() {
                            app.setup.event_log.clear();
                            app.setup.live_stream_buf.clear();
                        }
                    });
                    egui::ScrollArea::vertical()
                        .id_salt("setup_event_log_scroll")
                        .max_height(120.0)
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            for line in &app.setup.event_log {
                                ui.label(RichText::new(line).small().monospace());
                            }
                        });
                });
                theme::code_frame().show(&mut cols[1], |ui| {
                    ui.label(RichText::new("Live Output Stream").small().strong().color(TEXT_MUTED));
                    egui::ScrollArea::vertical()
                        .id_salt("setup_stream_scroll")
                        .max_height(120.0)
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            let mut ro = app.setup.live_stream_buf.as_str();
                            ui.add(
                                egui::TextEdit::multiline(&mut ro)
                                    .font(egui::TextStyle::Monospace)
                                    .desired_width(f32::INFINITY)
                                    .frame(false),
                            );
                        });
                });
            });
        }
    });

    ui.add_space(8.0);

    egui::ScrollArea::vertical()
        .id_salt("setup_main_scroll")
        .show(ui, |ui| {
            let locked = app.setup.is_running;

            // SECTION 1: MODELS & ENGINE RECIPES
            theme::card_frame().show(ui, |ui| {
                egui::CollapsingHeader::new(RichText::new("1. Models & Engine Recipes").strong())
                    .id_salt("sec_models")
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.add_enabled_ui(!locked, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new("Ollama URL:").small().color(TEXT_MUTED));
                                ui.add(
                                    egui::TextEdit::singleline(&mut app.setup.ollama_url)
                                        .desired_width(210.0),
                                );
                                if ui
                                    .add_enabled(!app.setup.discovery_busy, egui::Button::new("Refresh Ollama"))
                                    .clicked()
                                {
                                    do_refresh_ollama = true;
                                }
                                if app.setup.discovery_busy {
                                    ui.spinner();
                                }
                                ui.label(
                                    RichText::new(&app.setup.discovery_status)
                                        .small()
                                        .color(TEXT_MUTED),
                                );
                            });

                            if !app.setup.discovered_models.is_empty() {
                                ui.add_space(4.0);
                                theme::code_frame().show(ui, |ui| {
                                    egui::ScrollArea::vertical()
                                        .id_salt("setup_ollama_list")
                                        .max_height(150.0)
                                        .show(ui, |ui| {
                                            egui::Grid::new("setup_ollama_grid")
                                                .num_columns(5)
                                                .spacing([14.0, 3.0])
                                                .striped(true)
                                                .show(ui, |ui| {
                                                    ui.strong("Ollama");
                                                    ui.strong("llama.cpp");
                                                    ui.strong("Model Tag");
                                                    ui.strong("Size");
                                                    ui.strong("Params / Quant");
                                                    ui.end_row();
                                                    for m in &app.setup.discovered_models {
                                                        let mut sel_o = app.setup.selected_ollama_models.contains(&m.model_id);
                                                        if ui.checkbox(&mut sel_o, "").changed() {
                                                            if sel_o {
                                                                app.setup.selected_ollama_models.insert(m.model_id.clone());
                                                            } else {
                                                                app.setup.selected_ollama_models.remove(&m.model_id);
                                                            }
                                                        }
                                                        let mut sel_l = app.setup.selected_ollama_as_llama.contains(&m.model_id);
                                                        if ui.checkbox(&mut sel_l, "").changed() {
                                                            if sel_l {
                                                                app.setup.selected_ollama_as_llama.insert(m.model_id.clone());
                                                            } else {
                                                                app.setup.selected_ollama_as_llama.remove(&m.model_id);
                                                            }
                                                        }
                                                        ui.label(RichText::new(&m.model_id).small().monospace());
                                                        ui.label(
                                                            RichText::new(format!("{:.2} GB", (m.size_bytes as f64) / 1e9))
                                                                .small()
                                                                .monospace(),
                                                        );
                                                        ui.label(
                                                            RichText::new(format!(
                                                                "{} / {}",
                                                                m.parameter_size.as_deref().unwrap_or("-"),
                                                                m.quantization.as_deref().unwrap_or("-")
                                                            ))
                                                            .small()
                                                            .color(TEXT_MUTED),
                                                        );
                                                        ui.end_row();
                                                    }
                                                });
                                        });
                                });
                            }

                            ui.add_space(6.0);
                            // Clone from previous catalog
                            if let Some(meta) = &app.snapshot.meta {
                                if !meta.catalog.is_empty() {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(
                                            RichText::new("Clone config from current run catalog:")
                                                .small()
                                                .color(TEXT_MUTED),
                                        );
                                        let lbl = app
                                            .setup
                                            .clone_catalog_slug
                                            .as_deref()
                                            .unwrap_or("Pick a catalog model...");
                                        egui::ComboBox::from_id_salt("setup_clone_cat")
                                            .selected_text(lbl)
                                            .width(280.0)
                                            .show_ui(ui, |ui| {
                                                for cm in &meta.catalog {
                                                    ui.selectable_value(
                                                        &mut app.setup.clone_catalog_slug,
                                                        Some(cm.slug.clone()),
                                                        &cm.slug,
                                                    );
                                                }
                                            });
                                        if let Some(slug) = app.setup.clone_catalog_slug.clone() {
                                            if ui.small_button("Load into Builder").clicked() {
                                                do_clone_catalog = Some(slug);
                                            }
                                        }
                                    });
                                    ui.add_space(4.0);
                                }
                            }

                            // Saved targets list
                            if !app.setup.saved_targets.is_empty() {
                                ui.label(RichText::new("Saved GGUF / Custom Targets (SQLite):").small().strong());
                                for t in &app.setup.saved_targets {
                                    ui.horizontal_wrapped(|ui| {
                                        let mut checked = app.setup.selected_saved_ids.contains(&t.id);
                                        if ui.checkbox(&mut checked, "").changed() {
                                            if checked {
                                                app.setup.selected_saved_ids.insert(t.id.clone());
                                            } else {
                                                app.setup.selected_saved_ids.remove(&t.id);
                                            }
                                        }
                                        let eng = match &t.recipe {
                                            EngineRecipe::Ollama(_) => "ollama",
                                            EngineRecipe::LlamaCpp(_) => "llamacpp",
                                            EngineRecipe::Vllm(_) => "vllm",
                                            EngineRecipe::Mlx(_) => "mlx",
                                        };
                                        theme::badge(ui, eng, theme::engine_color(eng));
                                        ui.label(RichText::new(format!("{} ({})", t.model_id, t.config_name)).small().strong());
                                        let path_s = match &t.recipe {
                                            EngineRecipe::LlamaCpp(r) => r.model_source.as_str(),
                                            EngineRecipe::Ollama(r) => r
                                                .import_gguf_path
                                                .as_ref()
                                                .and_then(|p| p.to_str())
                                                .unwrap_or("/ollama/..."),
                                            EngineRecipe::Vllm(r) => r.model.as_str(),
                                            EngineRecipe::Mlx(r) => r.model.as_str(),
                                        };
                                        ui.label(RichText::new(path_s).small().monospace().color(TEXT_MUTED));
                                        if ui.small_button("Delete").clicked() {
                                            delete_target_id = Some(t.id.clone());
                                        }
                                    });
                                }
                                ui.add_space(4.0);
                            }

                            // Add Local / External GGUF Target Builder
                            egui::CollapsingHeader::new("+ Add Local / External GGUF Target")
                                .id_salt("sec_add_gguf")
                                .default_open(false)
                                .show(ui, |ui| {
                                    egui::Grid::new("draft_gguf_grid")
                                        .num_columns(3)
                                        .spacing([8.0, 4.0])
                                        .show(ui, |ui| {
                                            ui.label("Engine:");
                                            ui.horizontal(|ui| {
                                                ui.selectable_value(&mut app.setup.draft_engine, DraftEngineChoice::LlamaCpp, "llama.cpp");
                                                ui.selectable_value(&mut app.setup.draft_engine, DraftEngineChoice::OllamaImport, "Ollama (ephemeral import)");
                                            });
                                            ui.label("");
                                            ui.end_row();

                                            ui.label("Model label:");
                                            ui.add(egui::TextEdit::singleline(&mut app.setup.draft_label).hint_text("e.g. qwen3.8-27b-q5").desired_width(240.0));
                                            ui.horizontal(|ui| {
                                                ui.label("Config:");
                                                ui.add(egui::TextEdit::singleline(&mut app.setup.draft_config_name).desired_width(120.0));
                                            });
                                            ui.end_row();

                                            ui.label("GGUF path:");
                                            ui.add(egui::TextEdit::singleline(&mut app.setup.draft_gguf_path).hint_text("/path/to/model.gguf").desired_width(420.0));
                                            if ui.small_button("Browse...").clicked() {
                                                pick_file = Some((FilePickTarget::DraftGguf, "Select GGUF model file", false));
                                            }
                                            ui.end_row();

                                            ui.label("mmproj (opt):");
                                            ui.add(egui::TextEdit::singleline(&mut app.setup.draft_mmproj_path).hint_text("optional mmproj-*.gguf").desired_width(420.0));
                                            if ui.small_button("Browse...").clicked() {
                                                pick_file = Some((FilePickTarget::DraftMmproj, "Select mmproj GGUF", false));
                                            }
                                            ui.end_row();

                                            if app.setup.draft_engine == DraftEngineChoice::LlamaCpp {
                                                ui.label("Draft -md (opt):");
                                                ui.add(egui::TextEdit::singleline(&mut app.setup.draft_spec_path).hint_text("optional speculative draft .gguf").desired_width(420.0));
                                                if ui.small_button("Browse...").clicked() {
                                                    pick_file = Some((FilePickTarget::DraftSpec, "Select draft GGUF", false));
                                                }
                                                ui.end_row();
                                            }
                                        });
                                    ui.horizontal(|ui| {
                                        ui.checkbox(&mut app.setup.draft_vision, "Supports vision");
                                        if app.setup.draft_engine == DraftEngineChoice::OllamaImport {
                                            ui.checkbox(&mut app.setup.draft_delete_after_import, "Delete ephemeral store after run");
                                        }
                                        if ui.button("Save & Select Target").clicked() {
                                            do_save_target = true;
                                        }
                                    });
                                });
                        });
                    });
            });

            ui.add_space(8.0);

            // SECTION 2: RUN CONFIG & SAMPLING
            theme::card_frame().show(ui, |ui| {
                egui::CollapsingHeader::new(RichText::new("2. Run Config, Sampling & Engine Tuning").strong())
                    .id_salt("sec_config")
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.add_enabled_ui(!locked, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.label("Run name:");
                                ui.add(egui::TextEdit::singleline(&mut app.setup.run_name).desired_width(180.0));
                                ui.label("Run ID (opt):");
                                ui.add(egui::TextEdit::singleline(&mut app.setup.run_id_override).hint_text("auto-generated").desired_width(160.0));
                                ui.checkbox(&mut app.setup.resume, "Resume");
                                ui.checkbox(&mut app.setup.retry_failed, "Retry failed");
                                ui.checkbox(&mut app.setup.layout_hierarchical, "Hierarchical dirs");
                            });
                            ui.add_space(4.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new("Presets:").small().color(TEXT_MUTED));
                                if ui.small_button("Deterministic (T=0)").clicked() {
                                    app.setup.temperature = 0.0;
                                    app.setup.top_p = 1.0;
                                    app.setup.top_k_str.clear();
                                    app.setup.min_p_str.clear();
                                }
                                if ui.small_button("Balanced (T=0.6)").clicked() {
                                    app.setup.temperature = 0.6;
                                    app.setup.top_p = 0.95;
                                    app.setup.top_k_str = "20".into();
                                    app.setup.min_p_str.clear();
                                }
                                if ui.small_button("Thinking (T=1.0, min_p=0)").clicked() {
                                    app.setup.temperature = 1.0;
                                    app.setup.top_p = 0.95;
                                    app.setup.top_k_str = "20".into();
                                    app.setup.min_p_str = "0.0".into();
                                }
                                if ui.small_button("Gemma4 (T=0.6, k=64)").clicked() {
                                    app.setup.temperature = 0.6;
                                    app.setup.top_p = 0.9;
                                    app.setup.top_k_str = "64".into();
                                    app.setup.min_p_str = "0.05".into();
                                    app.setup.repeat_penalty_str = "1.1".into();
                                }
                            });
                            ui.add_space(4.0);

                            ui.columns(3, |cols| {
                                theme::code_frame().show(&mut cols[0], |ui| {
                                    ui.label(RichText::new("Sampling").small().strong().color(ACCENT_BLUE));
                                    egui::Grid::new("setup_samp_grid").num_columns(2).spacing([8.0, 3.0]).show(ui, |ui| {
                                        ui.label("temperature");
                                        ui.add(egui::DragValue::new(&mut app.setup.temperature).speed(0.05).range(0.0..=2.0));
                                        ui.end_row();
                                        ui.label("top_p");
                                        ui.add(egui::DragValue::new(&mut app.setup.top_p).speed(0.02).range(0.0..=1.0));
                                        ui.end_row();
                                        ui.label("top_k");
                                        ui.add(egui::TextEdit::singleline(&mut app.setup.top_k_str).hint_text("default").desired_width(80.0));
                                        ui.end_row();
                                        ui.label("min_p");
                                        ui.add(egui::TextEdit::singleline(&mut app.setup.min_p_str).hint_text("default").desired_width(80.0));
                                        ui.end_row();
                                        ui.label("repeat_penalty");
                                        ui.add(egui::TextEdit::singleline(&mut app.setup.repeat_penalty_str).hint_text("default").desired_width(80.0));
                                        ui.end_row();
                                        ui.label("presence_penalty");
                                        ui.add(egui::TextEdit::singleline(&mut app.setup.presence_penalty_str).hint_text("default").desired_width(80.0));
                                        ui.end_row();
                                        ui.label("max_tokens");
                                        ui.add(egui::DragValue::new(&mut app.setup.max_tokens).speed(64).range(16..=65536));
                                        ui.end_row();
                                        ui.label("seed");
                                        ui.add(egui::TextEdit::singleline(&mut app.setup.seed_str).hint_text("none").desired_width(80.0));
                                        ui.end_row();
                                    });
                                });

                                theme::code_frame().show(&mut cols[1], |ui| {
                                    ui.label(RichText::new("llama.cpp Tuning").small().strong().color(ACCENT_CYAN));
                                    egui::Grid::new("setup_llama_grid").num_columns(2).spacing([8.0, 3.0]).show(ui, |ui| {
                                        ui.label("ctx_size");
                                        ui.add(egui::DragValue::new(&mut app.setup.llama_ctx).speed(1024).range(512..=262144));
                                        ui.end_row();
                                        ui.label("n_gpu_layers");
                                        ui.add(egui::DragValue::new(&mut app.setup.llama_ngl).range(-1..=999));
                                        ui.end_row();
                                        ui.label("batch / ubatch");
                                        ui.horizontal(|ui| {
                                            ui.add(egui::DragValue::new(&mut app.setup.llama_batch).speed(128).range(32..=16384));
                                            ui.add(egui::DragValue::new(&mut app.setup.llama_ubatch).speed(64).range(32..=8192));
                                        });
                                        ui.end_row();
                                        ui.label("flash_attn");
                                        egui::ComboBox::from_id_salt("setup_fa").selected_text(&app.setup.llama_fa).show_ui(ui, |ui| {
                                            for v in ["on", "off", "auto"] {
                                                ui.selectable_value(&mut app.setup.llama_fa, v.into(), v);
                                            }
                                        });
                                        ui.end_row();
                                        ui.label("KV K / V");
                                        ui.horizontal(|ui| {
                                            egui::ComboBox::from_id_salt("setup_ctk").selected_text(&app.setup.llama_ctk).width(60.0).show_ui(ui, |ui| {
                                                for v in ["f16", "q8_0", "q4_0", "default"] {
                                                    ui.selectable_value(&mut app.setup.llama_ctk, v.into(), v);
                                                }
                                            });
                                            egui::ComboBox::from_id_salt("setup_ctv").selected_text(&app.setup.llama_ctv).width(60.0).show_ui(ui, |ui| {
                                                for v in ["f16", "q8_0", "q4_0", "default"] {
                                                    ui.selectable_value(&mut app.setup.llama_ctv, v.into(), v);
                                                }
                                            });
                                        });
                                        ui.end_row();
                                        ui.label("load_mode");
                                        egui::ComboBox::from_id_salt("setup_lm").selected_text(&app.setup.llama_load_mode).show_ui(ui, |ui| {
                                            for v in ["auto", "mmap", "direct"] {
                                                ui.selectable_value(&mut app.setup.llama_load_mode, v.into(), v);
                                            }
                                        });
                                        ui.end_row();
                                        ui.label("flags");
                                        ui.horizontal(|ui| {
                                            ui.checkbox(&mut app.setup.llama_jinja, "jinja");
                                            ui.checkbox(&mut app.setup.llama_no_warmup, "no_warmup");
                                        });
                                        ui.end_row();
                                        ui.label("extra_args");
                                        ui.add(egui::TextEdit::singleline(&mut app.setup.llama_extra_args).hint_text("--spec-type draft-mtp -np 1").desired_width(150.0));
                                        ui.end_row();
                                    });
                                });

                                theme::code_frame().show(&mut cols[2], |ui| {
                                    ui.label(RichText::new("Ollama & Loop").small().strong().color(ACCENT_PURPLE));
                                    egui::Grid::new("setup_ol_grid").num_columns(2).spacing([8.0, 3.0]).show(ui, |ui| {
                                        ui.label("keep_alive");
                                        ui.add(egui::TextEdit::singleline(&mut app.setup.ollama_keep_alive).desired_width(80.0));
                                        ui.end_row();
                                        ui.label("server");
                                        ui.horizontal(|ui| {
                                            ui.checkbox(&mut app.setup.ollama_isolated, "isolated");
                                            ui.checkbox(&mut app.setup.ollama_flush, "flush");
                                        });
                                        ui.end_row();
                                        ui.label("iterations");
                                        ui.add(egui::DragValue::new(&mut app.setup.iterations).range(1..=50));
                                        ui.end_row();
                                        ui.label("warmup");
                                        ui.add(egui::DragValue::new(&mut app.setup.warmup_runs).range(0..=10));
                                        ui.end_row();
                                        ui.label("cooldown ms");
                                        ui.add(egui::DragValue::new(&mut app.setup.cooldown_ms).speed(250).range(0..=60000));
                                        ui.end_row();
                                        ui.label("telemetry ms");
                                        ui.add(egui::DragValue::new(&mut app.setup.telemetry_interval_ms).speed(50).range(50..=5000));
                                        ui.end_row();
                                        ui.label("agent timeout s");
                                        ui.add(egui::DragValue::new(&mut app.setup.harness_timeout_secs).speed(30).range(30..=7200));
                                        ui.end_row();
                                    });
                                    ui.label(RichText::new("Modelfile directives (ephemeral import):").small().color(TEXT_MUTED));
                                    ui.add(
                                        egui::TextEdit::multiline(&mut app.setup.ollama_modelfile_directives)
                                            .desired_rows(2)
                                            .font(egui::TextStyle::Monospace)
                                            .desired_width(f32::INFINITY),
                                    );
                                });
                            });
                        });
                    });
            });

            ui.add_space(8.0);

            // SECTION 3: GPU SELECTION & POWER LIMIT
            theme::card_frame().show(ui, |ui| {
                egui::CollapsingHeader::new(RichText::new("3. GPU Selection & Power Limit").strong())
                    .id_salt("sec_gpu")
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.add_enabled_ui(!locked, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                for p in &app.setup.available_gpu_profiles {
                                    let mut checked = app.setup.selected_gpu_profiles.contains(&p.profile_name);
                                    let lbl = format!("{} ({:?})", p.profile_name, p.mode);
                                    if ui.checkbox(&mut checked, lbl).changed() {
                                        if checked {
                                            app.setup.selected_gpu_profiles.insert(p.profile_name.clone());
                                        } else {
                                            app.setup.selected_gpu_profiles.remove(&p.profile_name);
                                        }
                                    }
                                }
                            });
                            ui.add_space(4.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.label("Custom GPU spec:");
                                ui.add(
                                    egui::TextEdit::singleline(&mut app.setup.custom_gpu_spec)
                                        .hint_text("e.g. 0,1;split=layer;spread=true;kv=q8_0;overhead=256;name=dual-q8")
                                        .desired_width(420.0),
                                );
                                let spec = app.setup.custom_gpu_spec.trim();
                                if !spec.is_empty() {
                                    match GpuRunConfig::parse_spec(spec, &app.env_snapshot.gpus) {
                                        Ok(cfg) => theme::badge(ui, &format!("VALID ({})", cfg.profile_name), ACCENT_GREEN),
                                        Err(e) => {
                                            theme::badge(ui, "INVALID", ACCENT_RED);
                                            ui.label(RichText::new(e.to_string()).small().color(ACCENT_RED));
                                        }
                                    }
                                }
                            });
                        });
                        ui.add_space(6.0);
                        show_power_limits_body(app, ui, "setup_pwr");
                    });
            });

            ui.add_space(8.0);

            // SECTION 4: PREDEFINED TASKS / PROMPT SUITES
            theme::card_frame().show(ui, |ui| {
                egui::CollapsingHeader::new(RichText::new("4. Predefined Tasks / Prompt Suites").strong())
                    .id_salt("sec_tasks")
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.add_enabled_ui(!locked, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.selectable_value(&mut app.setup.task_mode, TaskSourceMode::Preset, "Predefined Presets");
                                ui.selectable_value(&mut app.setup.task_mode, TaskSourceMode::CustomToml, "Custom TOML File");
                                ui.selectable_value(&mut app.setup.task_mode, TaskSourceMode::InlinePrompt, "Quick Inline Prompt");
                                ui.separator();
                                ui.checkbox(&mut app.setup.limit_prompts, "Limit to first");
                                ui.add_enabled(
                                    app.setup.limit_prompts,
                                    egui::DragValue::new(&mut app.setup.limit_prompts_count).range(1..=100),
                                );
                                ui.label("prompt(s)");
                                ui.separator();
                                if ui.small_button("Reload Suites").clicked() {
                                    do_reload_suites = true;
                                }
                                if ui.small_button("Open Tasks Studio...").clicked() {
                                    do_open_tasks = true;
                                }
                            });
                            ui.add_space(4.0);

                            match app.setup.task_mode {
                                TaskSourceMode::Preset => {
                                    let checked_count = app
                                        .setup
                                        .preset_suites
                                        .iter()
                                        .filter(|p| app.setup.selected_preset_ids.contains(&p.id))
                                        .count();
                                    let checked_prompts: usize = app
                                        .setup
                                        .preset_suites
                                        .iter()
                                        .filter(|p| app.setup.selected_preset_ids.contains(&p.id))
                                        .map(|p| p.suite.prompts.len())
                                        .sum();
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(
                                            RichText::new(format!(
                                                "Check one or more suites to run ({} selected · {} total prompts):",
                                                checked_count, checked_prompts
                                            ))
                                            .small()
                                            .color(TEXT_MUTED),
                                        );
                                        if ui.small_button("Select All").clicked() {
                                            for p in &app.setup.preset_suites {
                                                if !p.is_vision_template || p.missing_env_hint.is_none() {
                                                    app.setup.selected_preset_ids.insert(p.id.clone());
                                                }
                                            }
                                        }
                                        if ui.small_button("Clear").clicked() {
                                            app.setup.selected_preset_ids.clear();
                                        }
                                    });
                                    ui.add_space(2.0);
                                    for preset in &app.setup.preset_suites {
                                        let mut sel = app.setup.selected_preset_ids.contains(&preset.id);
                                        let badge_col = if preset.id.starts_with("saved:") {
                                            ACCENT_PURPLE
                                        } else if preset.category == "agentic" {
                                            ACCENT_AMBER
                                        } else {
                                            ACCENT_BLUE
                                        };
                                        ui.horizontal_wrapped(|ui| {
                                            if ui.checkbox(&mut sel, RichText::new(&preset.label).strong()).changed() {
                                                if sel {
                                                    app.setup.selected_preset_ids.insert(preset.id.clone());
                                                } else {
                                                    app.setup.selected_preset_ids.remove(&preset.id);
                                                }
                                            }
                                            theme::badge(ui, &preset.category, badge_col);
                                            ui.label(RichText::new(&preset.source_label).small().monospace().color(TEXT_MUTED));
                                            if let Some(hint) = &preset.missing_env_hint {
                                                theme::badge(ui, "NEEDS VISION_IMAGE_DIR", ACCENT_AMBER);
                                                ui.label(RichText::new(hint).small().color(ACCENT_AMBER));
                                            }
                                        });
                                    }
                                    ui.add_space(4.0);
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(RichText::new("VISION_IMAGE_DIR (for vision template):").small().color(TEXT_MUTED));
                                        ui.add(egui::TextEdit::singleline(&mut app.setup.vision_image_dir).hint_text("/path/to/images").desired_width(300.0));
                                        if ui.small_button("Browse Dir...").clicked() {
                                            pick_file = Some((FilePickTarget::VisionDir, "Select VISION_IMAGE_DIR", true));
                                        }
                                        if ui.small_button("Apply").clicked() {
                                            do_reload_suites = true;
                                        }
                                    });
                                    if checked_count > 0 {
                                        egui::CollapsingHeader::new(format!("Preview merged prompts ({})", checked_prompts))
                                            .id_salt("setup_preset_preview")
                                            .default_open(false)
                                            .show(ui, |ui| {
                                                let mut idx = 0usize;
                                                for p in app.setup.preset_suites.iter().filter(|p| app.setup.selected_preset_ids.contains(&p.id)) {
                                                    for pr in &p.suite.prompts {
                                                        idx += 1;
                                                        let ag = if pr.is_agentic { " [agentic]" } else { "" };
                                                        ui.label(RichText::new(format!("{:02}. [{}]{} {} ({} · {})", idx, pr.category, ag, pr.title, p.suite.id, pr.id)).small());
                                                    }
                                                }
                                            });
                                    }
                                }
                                TaskSourceMode::CustomToml => {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label("TOML file:");
                                        ui.add(egui::TextEdit::singleline(&mut app.setup.custom_toml_path).desired_width(380.0));
                                        if ui.small_button("Browse...").clicked() {
                                            pick_file = Some((FilePickTarget::CustomSuiteToml, "Select prompt suite TOML", false));
                                        }
                                        if ui.button("Load Suite").clicked() {
                                            do_load_custom_toml = true;
                                        }
                                    });
                                    if !app.setup.custom_toml_error.is_empty() {
                                        ui.label(RichText::new(&app.setup.custom_toml_error).small().color(ACCENT_RED));
                                    }
                                    if let Some(s) = &app.setup.custom_toml_suite {
                                        ui.label(RichText::new(format!("Loaded '{}' ({} prompts)", s.name, s.prompts.len())).small().color(ACCENT_GREEN));
                                    }
                                }
                                TaskSourceMode::InlinePrompt => {
                                    ui.horizontal(|ui| {
                                        ui.label("Title:");
                                        ui.add(egui::TextEdit::singleline(&mut app.setup.inline_title).desired_width(260.0));
                                    });
                                    ui.label(RichText::new("Prompt:").small().color(TEXT_MUTED));
                                    ui.add(egui::TextEdit::multiline(&mut app.setup.inline_prompt).desired_rows(3).desired_width(f32::INFINITY));
                                }
                            }
                        });
                    });
            });

            ui.add_space(8.0);

            // SECTION 5: HARNESS AGENTS (OPENCODE, ZED + EXPANDABLE POPULAR + CUSTOM)
            theme::card_frame().show(ui, |ui| {
                egui::CollapsingHeader::new(RichText::new("5. Harness Agents (Core, Popular & Custom)").strong())
                    .id_salt("sec_harnesses")
                    .default_open(true)
                    .show(ui, |ui| {
                        ui.add_enabled_ui(!locked, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                if ui.small_button("Re-probe Installed").clicked() {
                                    do_probe_harnesses = true;
                                }
                                if !app.setup.zed_external_agents.is_empty() {
                                    ui.label(
                                        RichText::new(format!(
                                            "Zed ACP registry agents: {}",
                                            app.setup.zed_external_agents.join(", ")
                                        ))
                                        .small()
                                        .color(TEXT_MUTED),
                                    );
                                }
                            });
                            ui.add_space(4.0);

                            let avail_map: BTreeMap<&str, &HarnessAvailability> = app
                                .setup
                                .harness_availability
                                .iter()
                                .map(|a| (a.name.as_str(), a))
                                .collect();

                            ui.label(RichText::new("Core (P0):").small().strong().color(ACCENT_CYAN));
                            ui.horizontal_wrapped(|ui| {
                                for h in app.setup.harnesses.iter().filter(|h| matches!(h.kind, HarnessKind::Direct | HarnessKind::OpenCode | HarnessKind::ZedAcp)) {
                                    let avail = avail_map.get(h.name.as_str()).copied();
                                    render_harness_chip(ui, h, avail, &mut app.setup.selected_harnesses);
                                }
                            });
                            ui.add_space(4.0);
                            ui.label(RichText::new("Popular & Expandable (Aider, Cline, Claude Code, Goose, Kilo, Codex, Zed Workspace, Custom):").small().strong().color(ACCENT_PURPLE));
                            ui.horizontal_wrapped(|ui| {
                                for h in app.setup.harnesses.iter().filter(|h| !matches!(h.kind, HarnessKind::Direct | HarnessKind::OpenCode | HarnessKind::ZedAcp)) {
                                    let avail = avail_map.get(h.name.as_str()).copied();
                                    render_harness_chip(ui, h, avail, &mut app.setup.selected_harnesses);
                                    if app.setup.custom_harness_names.contains(&h.name) && ui.small_button("x").clicked() {
                                        delete_harness_name = Some(h.name.clone());
                                    }
                                }
                            });

                            ui.add_space(6.0);
                            egui::CollapsingHeader::new("+ Add / Save Custom Harness Agent (SQLite)")
                                .id_salt("sec_add_harness")
                                .default_open(false)
                                .show(ui, |ui| {
                                    egui::Grid::new("new_harness_grid").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
                                        ui.label("Name:");
                                        ui.add(egui::TextEdit::singleline(&mut app.setup.new_h_name).hint_text("e.g. mistral-vibe").desired_width(200.0));
                                        ui.end_row();
                                        ui.label("Binary:");
                                        ui.add(egui::TextEdit::singleline(&mut app.setup.new_h_binary).hint_text("e.g. vibe or /path/to/bin").desired_width(260.0));
                                        ui.end_row();
                                        ui.label("Args (1/line):");
                                        ui.add(egui::TextEdit::multiline(&mut app.setup.new_h_args).desired_rows(3).font(egui::TextStyle::Monospace).desired_width(360.0));
                                        ui.end_row();
                                        ui.label("Env (KEY=VAL):");
                                        ui.add(egui::TextEdit::multiline(&mut app.setup.new_h_env).desired_rows(2).font(egui::TextStyle::Monospace).desired_width(360.0));
                                        ui.end_row();
                                        ui.label("Timeout (s):");
                                        ui.horizontal(|ui| {
                                            ui.add(egui::DragValue::new(&mut app.setup.new_h_timeout).range(30..=7200));
                                            ui.checkbox(&mut app.setup.new_h_mcp, "Inject MCP servers");
                                        });
                                        ui.end_row();
                                        ui.label("Notes:");
                                        ui.add(egui::TextEdit::singleline(&mut app.setup.new_h_notes).desired_width(360.0));
                                        ui.end_row();
                                    });
                                    ui.label(
                                        RichText::new("Placeholders: {{workspace}}, {{model}}, {{prompt}}, {{combined_prompt}}, {{proxy_openai_url}}, {{proxy_ollama_url}}, {{system_prompt_file}}")
                                            .small()
                                            .color(TEXT_MUTED),
                                    );
                                    if ui.button("Save Custom Harness").clicked() {
                                        do_save_harness = true;
                                    }
                                });
                        });
                    });
            });

            ui.add_space(8.0);

            // SECTION 6: MCP SERVERS (BUILT-IN SERVER SNIPPET & EXTERNAL TOOL INJECTION)
            theme::card_frame().show(ui, |ui| {
                let enabled_mcp_n = app.setup.mcp_servers.iter().filter(|s| s.enabled).count();
                let hdr = if app.setup.mcp_servers.is_empty() {
                    "6. MCP Servers (Built-in Server & External Tool Injection)".to_string()
                } else {
                    format!(
                        "6. MCP Servers ({}/{} enabled for tool injection)",
                        enabled_mcp_n,
                        app.setup.mcp_servers.len()
                    )
                };
                egui::CollapsingHeader::new(RichText::new(hdr).strong())
                    .id_salt("sec_mcp_servers")
                    .default_open(false)
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new("Built-in MCP stdio server (13 tools, 4 resources) — paste into Zed, OpenCode, Claude Code, Goose, or Antigravity:")
                                    .small()
                                    .color(TEXT_MUTED),
                            );
                            if ui.small_button("Copy JSON").clicked() {
                                ui.ctx().copy_text(app.setup.mcp_server_snippet.clone());
                                app.setup.feedback = "Copied llm-bench MCP server JSON config to clipboard.".into();
                            }
                        });
                        ui.add(
                            egui::TextEdit::multiline(&mut app.setup.mcp_server_snippet.as_str())
                                .desired_rows(6)
                                .font(egui::TextStyle::Monospace)
                                .desired_width(f32::INFINITY),
                        );

                        ui.add_space(6.0);
                        ui.add_enabled_ui(!locked, |ui| {
                            ui.label(
                                RichText::new("External MCP Servers (injected into `direct` tool-calling trials and MCP-capable harnesses):")
                                    .small()
                                    .strong(),
                            );
                            if app.setup.mcp_servers.is_empty() {
                                ui.label(
                                    RichText::new("No external MCP servers configured yet.")
                                        .small()
                                        .color(TEXT_MUTED),
                                );
                            } else {
                                for srv in &app.setup.mcp_servers {
                                    ui.horizontal_wrapped(|ui| {
                                        let mut enabled = srv.enabled;
                                        if ui.checkbox(&mut enabled, RichText::new(&srv.name).small().strong()).changed() {
                                            let mut updated = srv.clone();
                                            updated.enabled = enabled;
                                            toggle_mcp = Some(updated);
                                        }
                                        ui.label(
                                            RichText::new(format!("{} {}", srv.command, srv.args.join(" ")))
                                                .small()
                                                .monospace()
                                                .color(TEXT_MUTED),
                                        );
                                        if ui.small_button("Test").clicked() {
                                            test_mcp = Some(srv.clone());
                                        }
                                        if ui.add(egui::Button::new(RichText::new("Delete").small().color(ACCENT_RED)).small()).clicked() {
                                            delete_mcp_name = Some(srv.name.clone());
                                        }
                                        if let Some(st) = app.setup.mcp_probe_status.get(&srv.name) {
                                            let col = if st.starts_with("OK") {
                                                ACCENT_GREEN
                                            } else if st.starts_with("Testing") {
                                                ACCENT_CYAN
                                            } else {
                                                ACCENT_RED
                                            };
                                            ui.label(RichText::new(st).small().color(col));
                                        }
                                    });
                                }
                            }
                            ui.add_space(4.0);
                            egui::Grid::new("new_mcp_grid")
                                .num_columns(2)
                                .spacing([8.0, 4.0])
                                .show(ui, |ui| {
                                    ui.label("Name:");
                                    ui.add(egui::TextEdit::singleline(&mut app.setup.new_mcp_name).hint_text("e.g. filesystem").desired_width(180.0));
                                    ui.end_row();
                                    ui.label("Command:");
                                    ui.add(egui::TextEdit::singleline(&mut app.setup.new_mcp_cmd).hint_text("e.g. npx or /path/to/server").desired_width(280.0));
                                    ui.end_row();
                                    ui.label("Args:");
                                    ui.add(egui::TextEdit::singleline(&mut app.setup.new_mcp_args).hint_text("space-separated arguments").desired_width(340.0));
                                    ui.end_row();
                                    ui.label("Env (opt):");
                                    ui.add(egui::TextEdit::multiline(&mut app.setup.new_mcp_env).hint_text("KEY=VALUE (one per line)").desired_rows(2).desired_width(340.0));
                                    ui.end_row();
                                });
                            if ui
                                .add_enabled(
                                    !app.setup.new_mcp_name.trim().is_empty()
                                        && !app.setup.new_mcp_cmd.trim().is_empty(),
                                    egui::Button::new("+ Add MCP Server").small(),
                                )
                                .clicked()
                            {
                                do_add_mcp = true;
                            }
                        });
                    });
            });
        });

    // Dispatch actions
    if do_start {
        app.start_gui_benchmark();
    }
    if do_cancel {
        app.cancel_gui_benchmark();
    }
    if do_copy_cli {
        let cmd = app.setup.render_cli_command(&app.data_dir);
        ui.ctx().copy_text(cmd);
        app.setup.feedback = "Copied equivalent llm-bench CLI command to clipboard.".into();
    }
    if do_refresh_ollama {
        app.trigger_ollama_discovery();
    }
    if do_save_target {
        match app.setup.build_draft_target() {
            Ok(t) => app.save_custom_target(t),
            Err(e) => app.setup.feedback = format!("Cannot save target: {}", e),
        }
    }
    if let Some(id) = delete_target_id {
        app.delete_custom_target(&id);
    }
    if let Some(slug) = do_clone_catalog {
        app.clone_catalog_into_setup(&slug);
    }
    if do_reload_suites {
        app.reload_preset_suites();
    }
    if do_open_tasks {
        app.active_tab = DashboardTab::Tasks;
    }
    if do_load_custom_toml {
        let p = PathBuf::from(app.setup.custom_toml_path.trim());
        let vis = Some(app.setup.vision_image_dir.as_str());
        match load_suite_file(&p, vis) {
            Ok((suite, _, hint)) => {
                app.setup.custom_toml_suite = Some(suite);
                app.setup.custom_toml_error = hint.unwrap_or_default();
            }
            Err(e) => {
                app.setup.custom_toml_suite = None;
                app.setup.custom_toml_error = format!("Failed loading TOML: {}", e);
            }
        }
    }
    if do_probe_harnesses {
        app.setup.harness_availability = detect_harness_availability(&app.setup.harnesses);
    }
    if do_save_harness {
        let name = app.setup.new_h_name.trim().to_string();
        let bin = app.setup.new_h_binary.trim().to_string();
        if name.is_empty() || bin.is_empty() {
            app.setup.feedback = "Custom harness requires both Name and Binary.".into();
        } else {
            let args_template: Vec<String> = app
                .setup
                .new_h_args
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(String::from)
                .collect();
            let mut env = BTreeMap::new();
            for line in app.setup.new_h_env.lines() {
                if let Some((k, v)) = line.split_once('=') {
                    let kk = k.trim();
                    if !kk.is_empty() {
                        env.insert(kk.to_string(), v.trim().to_string());
                    }
                }
            }
            let cfg = HarnessConfig {
                name: name.clone(),
                kind: HarnessKind::Custom,
                binary: Some(bin),
                args_template,
                env,
                timeout_secs: app.setup.new_h_timeout.max(30),
                inject_mcp_servers: app.setup.new_h_mcp,
                notes: app.setup.new_h_notes.trim().to_string(),
            };
            app.save_custom_harness(cfg);
            app.setup.new_h_name.clear();
            app.setup.new_h_binary.clear();
        }
    }
    if let Some(name) = delete_harness_name {
        app.delete_custom_harness(&name);
    }
    if do_add_mcp {
        let name = app.setup.new_mcp_name.trim().to_string();
        let command = app.setup.new_mcp_cmd.trim().to_string();
        let args: Vec<String> = app
            .setup
            .new_mcp_args
            .split_whitespace()
            .map(String::from)
            .collect();
        let mut env = BTreeMap::new();
        for line in app.setup.new_mcp_env.lines() {
            if let Some((k, v)) = line.split_once('=') {
                let kk = k.trim();
                if !kk.is_empty() {
                    env.insert(kk.to_string(), v.trim().to_string());
                }
            }
        }
        let cfg = McpServerConfig {
            name,
            command,
            args,
            env,
            enabled: true,
        };
        app.save_mcp_server(cfg);
        app.setup.new_mcp_name.clear();
        app.setup.new_mcp_cmd.clear();
        app.setup.new_mcp_args.clear();
        app.setup.new_mcp_env.clear();
    }
    if let Some(srv) = toggle_mcp {
        app.save_mcp_server(srv);
    }
    if let Some(srv) = test_mcp {
        app.trigger_test_mcp_server(srv);
    }
    if let Some(name) = delete_mcp_name {
        app.delete_mcp_server(&name);
    }
    if let Some((target, title, dir)) = pick_file {
        app.trigger_file_pick(target, title, dir);
    }
}

fn render_harness_chip(
    ui: &mut egui::Ui,
    h: &HarnessConfig,
    avail: Option<&HarnessAvailability>,
    selected: &mut BTreeSet<String>,
) {
    let mut checked = selected.contains(&h.name);
    let resp = ui.checkbox(&mut checked, &h.name);
    if checked {
        selected.insert(h.name.clone());
    } else {
        selected.remove(&h.name);
    }
    if let Some(a) = avail {
        if a.available {
            theme::badge(ui, "READY", ACCENT_GREEN);
        } else {
            theme::badge(ui, "missing", ACCENT_SLATE);
        }
    }
    let mut tip = h.notes.clone();
    if let Some(p) = avail.and_then(|a| a.detected_path.as_ref()) {
        if !tip.is_empty() {
            tip.push('\n');
        }
        tip.push_str(&format!("Binary: {}", p.display()));
    }
    if !tip.is_empty() {
        resp.on_hover_text(tip);
    }
}

/// Shared GPU power limit control panel rendered in both `Run Setup` and `Hardware` tabs.
pub fn show_power_limits_body(app: &mut DashboardApp, ui: &mut egui::Ui, id_prefix: &str) {
    let mut refresh = false;
    let mut apply: Option<(u32, u32)> = None;
    let mut copy_sudo: Option<String> = None;

    theme::code_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("GPU Power Limits (nvidia-smi / pkexec)").small().strong().color(ACCENT_AMBER));
            if ui.add_enabled(!app.power_busy, egui::Button::new("Refresh").small()).clicked() {
                refresh = true;
            }
            if app.power_busy {
                ui.spinner();
            }
            if !app.power_status.is_empty() {
                ui.label(RichText::new(&app.power_status).small().color(TEXT_MUTED));
            }
        });

        if app.power_limits.is_empty() {
            ui.label(
                RichText::new("No NVIDIA power-limit telemetry available yet (click Refresh or ensure nvidia-smi is installed).")
                    .small()
                    .color(TEXT_MUTED),
            );
        } else {
            ui.add_space(4.0);
            for lim in &app.power_limits {
                ui.push_id((id_prefix, lim.index), |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new(format!("GPU {}: {}", lim.index, lim.name)).small().strong());
                        if !lim.supported {
                            theme::badge(ui, "Firmware-locked ([N/A])", ACCENT_SLATE);
                            if let Some(d) = lim.default_limit_w {
                                ui.label(RichText::new(format!("default {:.0} W (not adjustable)", d)).small().color(TEXT_MUTED));
                            }
                            return;
                        }
                        let cur = lim.current_limit_w.unwrap_or(0.0);
                        let def = lim.default_limit_w.unwrap_or(cur);
                        let min_w = lim.min_limit_w.unwrap_or(100.0).ceil() as u32;
                        let max_w = lim.max_limit_w.unwrap_or(450.0).floor() as u32;
                        theme::badge(ui, &format!("Now {:.0} W", cur), ACCENT_GREEN);
                        ui.label(RichText::new(format!("(default {:.0} W, range {}–{} W)", def, min_w, max_w)).small().color(TEXT_MUTED));

                        let draft = app
                            .power_draft_w
                            .entry(lim.index)
                            .or_insert_with(|| cur.round() as u32);
                        *draft = (*draft).clamp(min_w, max_w);
                        ui.add(egui::Slider::new(draft, min_w..=max_w).suffix(" W"));

                        for preset_w in [200_u32, 250, 300, def.round() as u32] {
                            if preset_w >= min_w && preset_w <= max_w {
                                let lbl = if preset_w == def.round() as u32 {
                                    format!("Def {}", preset_w)
                                } else {
                                    format!("{}W", preset_w)
                                };
                                if ui.small_button(lbl).clicked() {
                                    *draft = preset_w;
                                }
                            }
                        }
                        let chosen = *draft;
                        if ui.add_enabled(!app.power_busy, egui::Button::new("Apply (pkexec)").small()).clicked() {
                            apply = Some((lim.index, chosen));
                        }
                        if ui.small_button("Copy sudo").clicked() {
                            copy_sudo = Some(lim.sudo_command(chosen));
                        }
                    });
                });
            }
        }
    });

    if refresh {
        app.trigger_refresh_power_limits();
    }
    if let Some((idx, watts)) = apply {
        app.trigger_apply_power_limit(idx, watts);
    }
    if let Some(cmd) = copy_sudo {
        ui.ctx().copy_text(cmd.clone());
        app.power_status = format!("Copied: {}", cmd);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_gpu() -> GpuSnapshot {
        GpuSnapshot {
            index: 1,
            uuid: None,
            pci_bus_id: None,
            name: "NVIDIA GeForce RTX 3090".into(),
            vendor: "NVIDIA".into(),
            vram_used_mib: 0.0,
            vram_total_mib: 24576.0,
            gpu_util_pct: 0.0,
            mem_util_pct: 0.0,
            power_watts: Some(15.0),
            temp_celsius: Some(35.0),
            gpu_clock_mhz: Some(210),
            mem_clock_mhz: None,
        }
    }

    #[test]
    fn test_setup_build_plan_and_cli_command() {
        let gpus = vec![fake_gpu()];
        let mut s = SetupState::new(
            Path::new("."),
            "http://127.0.0.1:11434".into(),
            &gpus,
            Vec::new(),
            Vec::new(),
            vec![],
            Vec::new(),
        );
        // Missing model -> error
        assert!(s.build_plan(&gpus).is_err());

        s.selected_ollama_models.insert("gemma4-uncensored:e2b-q8-mm".into());
        s.task_mode = TaskSourceMode::InlinePrompt;
        s.inline_prompt = "Hello!".into();
        s.iterations = 2;
        s.warmup_runs = 1;

        let (plan, total) = s.build_plan(&gpus).unwrap();
        assert_eq!(plan.targets.len(), 1);
        assert_eq!(plan.harnesses.len(), 1);
        assert_eq!(plan.suite.prompts.len(), 1);
        assert_eq!(total, 3); // 1 * 1 * 1 * (2 + 1)

        let cmd = s.render_cli_command(Path::new("./benchmark-outputs"));
        assert!(cmd.contains("--engine ollama"));
        assert!(cmd.contains("--model gemma4-uncensored:e2b-q8-mm"));
        assert!(cmd.contains("--gpu-config 1"));
        assert!(cmd.contains("--warmup 1"));

        // Verify all 10+ harness presets are registered (opencode, zed-acp, + >= 3 popular)
        let names: BTreeSet<&str> = s.harnesses.iter().map(|h| h.name.as_str()).collect();
        for expected in ["direct", "opencode", "zed-acp", "aider", "cline", "goose", "claude-code", "kilo", "codex"] {
            assert!(names.contains(expected), "missing harness {}", expected);
        }

        // Verify multi-suite preset selection merges cleanly
        let p1 = SuitePreset {
            id: "saved:s1".into(),
            label: "S1".into(),
            category: "saved".into(),
            source_label: "SQLite".into(),
            source_path: None,
            suite: bench_core::starter_prompt_suite("s1", "Suite 1"),
            is_vision_template: false,
            missing_env_hint: None,
        };
        let p2 = SuitePreset {
            id: "saved:s2".into(),
            label: "S2".into(),
            category: "saved".into(),
            source_label: "SQLite".into(),
            source_path: None,
            suite: bench_core::starter_agentic_suite("s2", "Suite 2"),
            is_vision_template: false,
            missing_env_hint: None,
        };
        s.preset_suites = vec![p1, p2];
        s.task_mode = TaskSourceMode::Preset;
        s.selected_preset_ids.insert("saved:s1".into());
        s.selected_preset_ids.insert("saved:s2".into());
        s.mcp_servers.push(McpServerConfig {
            name: "demo-mcp".into(),
            command: "llm-bench".into(),
            args: vec!["mcp-serve".into()],
            env: BTreeMap::new(),
            enabled: true,
        });
        let (merged_plan, merged_total) = s.build_plan(&gpus).unwrap();
        assert_eq!(merged_plan.suite.prompts.len(), 2);
        assert_eq!(merged_plan.mcp_servers.len(), 1);
        assert_eq!(merged_plan.mcp_servers[0].name, "demo-mcp");
        assert_eq!(merged_total, 6); // 1 model * 1 gpu * 1 harness * 2 prompts * 3 iters
        assert!(s.render_cli_command(Path::new(".")).contains("multi-suite"));

        // Additional SetupState edge cases: draft builder, sampling errors, CLI rendering, truncation
        s.draft_gguf_path.clear();
        assert!(s.build_draft_target().is_err());
        s.draft_gguf_path = "/models/my model.gguf".into();
        s.draft_mmproj_path = "/models/mm.gguf".into();
        s.draft_spec_path = "/models/draft.gguf".into();
        s.draft_label.clear();
        s.draft_config_name.clear();
        s.draft_engine = DraftEngineChoice::LlamaCpp;
        let t_lc = s.build_draft_target().unwrap();
        assert_eq!(t_lc.model_id, "my model");
        s.draft_engine = DraftEngineChoice::OllamaImport;
        s.ollama_modelfile_directives = "RENDERER gemma4\n".into();
        let t_ol = s.build_draft_target().unwrap();
        assert!(matches!(t_ol.recipe, EngineRecipe::Ollama(_)));

        s.top_k_str = "bad".into();
        assert!(s.sampling_params().is_err());
        s.top_k_str.clear();
        s.min_p_str = "bad".into();
        assert!(s.sampling_params().is_err());
        s.min_p_str.clear();
        s.seed_str = "bad".into();
        assert!(s.sampling_params().is_err());
        s.seed_str = "42".into();

        s.selected_ollama_models.clear();
        s.selected_ollama_as_llama.insert("m:1b".into());
        assert!(s.render_cli_command(Path::new(".")).contains("ollama://m:1b"));
        s.selected_ollama_as_llama.clear();
        s.saved_targets.push(t_lc.clone());
        s.selected_saved_ids.insert(t_lc.id.clone());
        s.selected_gpu_profiles.clear();
        s.selected_gpu_profiles.insert("cpu-only".into());
        s.custom_gpu_spec = "auto".into();
        s.task_mode = TaskSourceMode::CustomToml;
        s.custom_toml_path = "a b'c.toml".into();
        s.custom_toml_suite = None;
        assert!(s.build_plan(&gpus).is_err());
        let cmd2 = s.render_cli_command(Path::new("."));
        assert!(cmd2.contains("--gpu-config cpu") && cmd2.contains("--prompts-file"));
        s.task_mode = TaskSourceMode::Preset;
        s.selected_preset_ids.clear();
        assert!(s.build_plan(&gpus).is_err());
        s.task_mode = TaskSourceMode::InlinePrompt;
        s.inline_prompt.clear();
        assert!(s.build_plan(&gpus).is_err());
        s.inline_prompt = "ok".into();
        s.selected_harnesses.clear();
        assert!(s.build_plan(&gpus).is_err());

        for _ in 0..310 {
            s.push_log("x".into());
        }
        assert_eq!(s.event_log.len(), 300);
        for _ in 0..3000 {
            s.append_stream("a—🚀中");
        }
        assert!(s.live_stream_buf.len() <= 24_000);
    }
}
