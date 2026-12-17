mod config_tab;
mod hardware_tab;
mod inspector_tab;
mod results_tab;
mod runner_tab;

use crate::presets::builtin_trial_prompt_suite;
use anyhow::Result;
use bench_core::{
    aggregate_trials, default_gpu_configs_for_hardware, AggregatedMetrics, BenchmarkPlan,
    BenchmarkRun, BenchmarkStore, DiscoveredModel, EngineRecipe, GpuRunConfig,
    HardwareEnvironment, HarnessConfig, LlamaCppRecipe, McpServerConfig, ModelTarget, PromptSuite,
    SamplingParams, TelemetrySample, TrialResult,
};
use bench_engines::llamacpp::find_llama_server_binary;
use bench_engines::ollama::discover_ollama_models;
use bench_harness::{
    default_harness_presets, detect_harness_availability, discover_zed_external_agents,
    HarnessAvailability,
};
use bench_runner::{BenchmarkRunner, RunnerEvent};
use bench_telemetry::HardwareMonitor;
use eframe::egui;
use std::collections::{BTreeSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

type InspectorCacheKey = (String, InspectorFileTab, Option<String>);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveTab {
    Runner,
    Results,
    Inspector,
    Config,
    Hardware,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChartMetric {
    DecodeTps,
    PrefillTps,
    TtftMs,
    TokensPerJoule,
    PeakVramMib,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InspectorFileTab {
    Response,
    Prompt,
    Metadata,
    ProxyTrace,
    HarnessLog,
    WorkspaceFiles,
}

pub struct BenchDesktopApp {
    rt: Arc<tokio::runtime::Runtime>,
    store: BenchmarkStore,
    monitor: Arc<HardwareMonitor>,
    data_dir: PathBuf,
    ollama_url: String,

    active_tab: ActiveTab,
    env_snapshot: HardwareEnvironment,
    llama_server_path: Option<PathBuf>,
    zed_acp_agents: Vec<String>,

    // Live hardware polling (1 Hz on dedicated background task — never blocks UI thread)
    live_hw_history: VecDeque<TelemetrySample>,
    hw_rx: mpsc::UnboundedReceiver<TelemetrySample>,
    hw_poll_stop: Arc<AtomicBool>,

    // Discovered models & saved recipes
    discovered_models: Vec<DiscoveredModel>,
    discovery_status: String,
    discovery_rx: Option<mpsc::UnboundedReceiver<Result<Vec<DiscoveredModel>, String>>>,
    saved_targets: Vec<ModelTarget>,
    selected_ollama_models: BTreeSet<String>,
    selected_recipe_ids: BTreeSet<String>,

    // GPU selection & multi-GPU tuning matrix
    available_gpu_profiles: Vec<GpuRunConfig>,
    selected_gpu_profiles: BTreeSet<String>,
    custom_gpu_spec: String,

    // Harnesses & MCP
    harnesses: Vec<HarnessConfig>,
    harness_availability: Vec<HarnessAvailability>,
    selected_harnesses: BTreeSet<String>,
    mcp_servers: Vec<McpServerConfig>,

    // Runner configuration & live execution state
    run_name: String,
    suite: PromptSuite,
    sampling: SamplingParams,
    iterations: u32,
    warmup_runs: u32,
    cooldown_ms: u64,
    telemetry_interval_ms: u64,
    is_running: bool,
    cancel_flag: Arc<AtomicBool>,
    event_rx: Option<mpsc::UnboundedReceiver<RunnerEvent>>,
    progress_step: usize,
    progress_total: usize,
    active_banner: String,
    live_stream_buf: String,
    event_log: VecDeque<String>,

    // Results & Analytics state
    runs: Vec<BenchmarkRun>,
    selected_run_id: Option<String>,
    selected_run_trials: Vec<TrialResult>,
    selected_run_agg: Vec<AggregatedMetrics>,
    selected_trial_for_plot: Option<String>,
    selected_trial_samples: Vec<TelemetrySample>,
    chart_metric: ChartMetric,
    export_feedback: String,

    // Output Inspector state (cached file view to avoid synchronous disk reads every frame)
    inspector_trial_id: Option<String>,
    inspector_tab: InspectorFileTab,
    inspector_selected_ws_file: Option<String>,
    inspector_cache_key: Option<InspectorCacheKey>,
    inspector_cached_content: String,
    inspector_feedback: String,

    // Config editor draft state
    mcp_snippet_text: String,
    draft_llama_name: String,
    draft_llama_model_label: String,
    draft_llama: LlamaCppRecipe,
    draft_mcp_name: String,
    draft_mcp_cmd: String,
    draft_mcp_args: String,
    config_feedback: String,
}

pub fn launch_gui(
    rt: Arc<tokio::runtime::Runtime>,
    store: BenchmarkStore,
    monitor: Arc<HardwareMonitor>,
    data_dir: PathBuf,
    ollama_url: String,
) -> Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1440.0, 920.0])
            .with_min_inner_size([1024.0, 680.0])
            .with_title("llm-bench — Local LLM & Agentic Harness Benchmark Suite"),
        ..Default::default()
    };

    eframe::run_native(
        "llm-bench",
        options,
        Box::new(move |cc| {
            apply_dark_engineering_theme(&cc.egui_ctx);
            Ok(Box::new(BenchDesktopApp::new(
                rt, store, monitor, data_dir, ollama_url,
            )))
        }),
    )
    .map_err(|e| anyhow::anyhow!("eframe GUI launch failed: {}", e))?;

    Ok(())
}

fn apply_dark_engineering_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_rounding = egui::Rounding::same(8.0);
    visuals.widgets.noninteractive.rounding = egui::Rounding::same(6.0);
    visuals.widgets.inactive.rounding = egui::Rounding::same(6.0);
    visuals.widgets.hovered.rounding = egui::Rounding::same(6.0);
    visuals.widgets.active.rounding = egui::Rounding::same(6.0);
    visuals.panel_fill = egui::Color32::from_rgb(17, 19, 24);
    visuals.extreme_bg_color = egui::Color32::from_rgb(11, 13, 17);
    visuals.selection.bg_fill = egui::Color32::from_rgb(41, 98, 255);
    ctx.set_visuals(visuals);
}

impl BenchDesktopApp {
    fn new(
        rt: Arc<tokio::runtime::Runtime>,
        store: BenchmarkStore,
        monitor: Arc<HardwareMonitor>,
        data_dir: PathBuf,
        ollama_url: String,
    ) -> Self {
        let env_snapshot = monitor.environment_snapshot();
        let initial_sample = monitor.sample(0.0);
        let mut live_hw_history = VecDeque::with_capacity(120);
        live_hw_history.push_back(initial_sample);

        // Start off-thread 1 Hz live hardware sampler so GPU queries never block the egui thread
        let (hw_tx, hw_rx) = mpsc::unbounded_channel();
        let hw_poll_stop = Arc::new(AtomicBool::new(false));
        {
            let mon_bg = Arc::clone(&monitor);
            let stop_bg = Arc::clone(&hw_poll_stop);
            let t0 = Instant::now();
            rt.spawn(async move {
                let mut ticker = tokio::time::interval(Duration::from_secs(1));
                ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                ticker.tick().await;
                while !stop_bg.load(Ordering::Relaxed) {
                    ticker.tick().await;
                    if stop_bg.load(Ordering::Relaxed) {
                        break;
                    }
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let mon = Arc::clone(&mon_bg);
                    if let Ok(sample) =
                        tokio::task::spawn_blocking(move || mon.sample(elapsed_ms)).await
                    {
                        if hw_tx.send(sample).is_err() {
                            break;
                        }
                    }
                }
            });
        }

        let exe_path = std::env::current_exe()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| "llm-bench".into());
        let mcp_snippet_text = format!(
            "{{\n  \"mcpServers\": {{\n    \"llm-bench\": {{\n      \"command\": \"{}\",\n      \"args\": [\"mcp-serve\"]\n    }}\n  }}\n}}",
            exe_path
        );

        let mut harnesses = default_harness_presets();
        for saved in store.load_saved_harnesses().unwrap_or_default() {
            if let Some(slot) = harnesses.iter_mut().find(|h| h.name == saved.name) {
                *slot = saved;
            } else {
                harnesses.push(saved);
            }
        }
        let harness_availability = detect_harness_availability(&harnesses);
        let mut selected_harnesses = BTreeSet::new();
        selected_harnesses.insert("direct".to_string());

        let saved_targets = store.load_saved_targets().unwrap_or_default();
        let mcp_servers = store.load_saved_mcp_servers().unwrap_or_default();
        let runs = store.list_runs(100).unwrap_or_default();

        let mut available_gpu_profiles = default_gpu_configs_for_hardware(&env_snapshot.gpus);
        available_gpu_profiles.push(GpuRunConfig::auto());
        available_gpu_profiles.push(GpuRunConfig::cpu_only());
        let selected_gpu_profiles = BTreeSet::new();

        let mut app = Self {
            rt,
            store,
            monitor,
            data_dir,
            ollama_url,
            active_tab: ActiveTab::Runner,
            env_snapshot,
            llama_server_path: find_llama_server_binary(None),
            zed_acp_agents: discover_zed_external_agents(),
            live_hw_history,
            hw_rx,
            hw_poll_stop,
            discovered_models: Vec::new(),
            discovery_status: "Discovering local Ollama models...".into(),
            discovery_rx: None,
            saved_targets,
            selected_ollama_models: BTreeSet::new(),
            selected_recipe_ids: BTreeSet::new(),
            available_gpu_profiles,
            selected_gpu_profiles,
            custom_gpu_spec: String::new(),
            harnesses,
            harness_availability,
            selected_harnesses,
            mcp_servers,
            run_name: format!("bench-{}", chrono::Local::now().format("%m%d-%H%M")),
            suite: builtin_trial_prompt_suite(),
            sampling: SamplingParams::default(),
            iterations: 1,
            warmup_runs: 0,
            cooldown_ms: 800,
            telemetry_interval_ms: 250,
            is_running: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            event_rx: None,
            progress_step: 0,
            progress_total: 0,
            active_banner: "Idle — select models & prompts and click Start Sequential Benchmark"
                .into(),
            live_stream_buf: String::new(),
            event_log: VecDeque::with_capacity(200),
            runs,
            selected_run_id: None,
            selected_run_trials: Vec::new(),
            selected_run_agg: Vec::new(),
            selected_trial_for_plot: None,
            selected_trial_samples: Vec::new(),
            chart_metric: ChartMetric::DecodeTps,
            export_feedback: String::new(),
            inspector_trial_id: None,
            inspector_tab: InspectorFileTab::Response,
            inspector_selected_ws_file: None,
            inspector_cache_key: None,
            inspector_cached_content: String::new(),
            inspector_feedback: String::new(),
            mcp_snippet_text,
            draft_llama_name: "fa-q8kv".into(),
            draft_llama_model_label: "qwen2.5-coder:0.5b-q8".into(),
            draft_llama: LlamaCppRecipe {
                model_source: "ollama://qwen2.5-coder:0.5b-q8".into(),
                cache_type_k: Some("q8_0".into()),
                cache_type_v: Some("q8_0".into()),
                ..Default::default()
            },
            draft_mcp_name: String::new(),
            draft_mcp_cmd: String::new(),
            draft_mcp_args: String::new(),
            config_feedback: String::new(),
        };

        if let Some(first_run) = app.runs.first().cloned() {
            app.select_run(&first_run.id);
        }
        app.trigger_model_discovery();
        app
    }

    pub(crate) fn trigger_model_discovery(&mut self) {
        let url = self.ollama_url.clone();
        self.discovery_status = format!("Querying {}...", url);
        let (tx, rx) = mpsc::unbounded_channel();
        self.discovery_rx = Some(rx);
        self.rt.spawn(async move {
            let res = discover_ollama_models(&url).await.map_err(|e| e.to_string());
            let _ = tx.send(res);
        });
    }

    fn drain_discovery_events(&mut self) {
        let mut finished = false;
        if let Some(rx) = self.discovery_rx.as_mut() {
            while let Ok(res) = rx.try_recv() {
                match res {
                    Ok(list) => {
                        self.discovery_status = format!("Found {} Ollama models", list.len());
                        self.discovered_models = list;
                    }
                    Err(e) => {
                        tracing::debug!("GUI Ollama model discovery failed: {}", e);
                        self.discovery_status = format!("Ollama unavailable: {}", e);
                    }
                }
                finished = true;
            }
        }
        if finished {
            self.discovery_rx = None;
        }
    }

    pub(crate) fn invalidate_inspector_cache(&mut self) {
        self.inspector_cache_key = None;
    }

    pub(crate) fn ensure_inspector_content(&mut self, trial: &TrialResult) {
        let key: InspectorCacheKey = (
            trial.id.clone(),
            self.inspector_tab,
            self.inspector_selected_ws_file.clone(),
        );
        if self.inspector_cache_key.as_ref() == Some(&key) {
            return;
        }
        let content = match self.inspector_tab {
            InspectorFileTab::Response => {
                std::fs::read_to_string(trial.output_dir.join("response.md"))
                    .unwrap_or_else(|_| "(response.md not found)".into())
            }
            InspectorFileTab::Prompt => {
                std::fs::read_to_string(trial.output_dir.join("prompt.md"))
                    .unwrap_or_else(|_| "(prompt.md not found)".into())
            }
            InspectorFileTab::Metadata => {
                std::fs::read_to_string(trial.output_dir.join("metadata.json"))
                    .unwrap_or_else(|_| "(metadata.json not found)".into())
            }
            InspectorFileTab::ProxyTrace => {
                std::fs::read_to_string(trial.output_dir.join("proxy_trace.jsonl"))
                    .unwrap_or_else(|_| "(No proxy trace — trial ran in Direct mode)".into())
            }
            InspectorFileTab::HarnessLog => {
                std::fs::read_to_string(trial.output_dir.join("harness.log"))
                    .unwrap_or_else(|_| "(No external harness log for this trial)".into())
            }
            InspectorFileTab::WorkspaceFiles => {
                if let Some(rel) = &self.inspector_selected_ws_file {
                    std::fs::read_to_string(trial.workspace_dir.join(rel))
                        .unwrap_or_else(|_| format!("Cannot read {}", rel))
                } else {
                    "Select a created file from the middle pane to inspect it.".into()
                }
            }
        };
        self.inspector_cached_content = content;
        self.inspector_cache_key = Some(key);
    }

    pub(crate) fn refresh_runs(&mut self) {
        self.runs = self.store.list_runs(100).unwrap_or_default();
        if let Some(rid) = self.selected_run_id.clone() {
            self.select_run(&rid);
        } else if let Some(first) = self.runs.first().cloned() {
            self.select_run(&first.id);
        }
    }

    pub(crate) fn select_run(&mut self, run_id: &str) {
        self.selected_run_id = Some(run_id.to_string());
        self.selected_run_trials = self.store.get_trials_for_run(run_id).unwrap_or_default();
        self.selected_run_agg = aggregate_trials(&self.selected_run_trials);
        if let Some(first_id) = self.selected_run_trials.first().map(|t| t.id.clone()) {
            self.select_trial_for_plot(&first_id);
            self.inspector_trial_id = Some(first_id);
        } else {
            self.selected_trial_for_plot = None;
            self.selected_trial_samples.clear();
            self.inspector_trial_id = None;
        }
        self.invalidate_inspector_cache();
    }

    pub(crate) fn select_trial_for_plot(&mut self, trial_id: &str) {
        self.selected_trial_for_plot = Some(trial_id.to_string());
        self.selected_trial_samples = self
            .store
            .get_telemetry_samples(trial_id)
            .unwrap_or_default();
    }

    pub(crate) fn start_benchmark(&mut self) {
        if self.is_running {
            return;
        }
        let mut gpu_profiles: Vec<GpuRunConfig> = self
            .available_gpu_profiles
            .iter()
            .filter(|p| self.selected_gpu_profiles.contains(&p.profile_name))
            .cloned()
            .collect();
        let custom_spec = self.custom_gpu_spec.trim();
        if !custom_spec.is_empty() {
            match GpuRunConfig::parse_spec(custom_spec, &self.env_snapshot.gpus) {
                Ok(cfg) => gpu_profiles.push(cfg),
                Err(e) => {
                    self.active_banner = format!("Invalid custom GPU spec '{}': {}", custom_spec, e);
                    return;
                }
            }
        }

        let mut base_targets = Vec::new();
        for model_id in &self.selected_ollama_models {
            let mut t = ModelTarget::ollama(model_id, "ollama-default");
            if let EngineRecipe::Ollama(ref mut r) = t.recipe {
                r.base_url = self.ollama_url.clone();
            }
            t.sampling = self.sampling.clone();
            base_targets.push(t);
        }
        for target in &self.saved_targets {
            if self.selected_recipe_ids.contains(&target.id) {
                let mut cloned = target.clone();
                cloned.sampling = self.sampling.clone();
                base_targets.push(cloned);
            }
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

        if targets.is_empty() {
            self.active_banner = "Select at least one Ollama model or engine recipe first!".into();
            return;
        }
        if self.suite.prompts.is_empty() {
            self.active_banner = "Add at least one prompt before starting!".into();
            return;
        }

        let chosen_harnesses: Vec<HarnessConfig> = self
            .harnesses
            .iter()
            .filter(|h| self.selected_harnesses.contains(&h.name))
            .cloned()
            .collect();

        let plan = BenchmarkPlan {
            run_name: self.run_name.clone(),
            suite: self.suite.clone(),
            targets,
            harnesses: chosen_harnesses,
            mcp_servers: self.mcp_servers.clone(),
            iterations: self.iterations.max(1),
            warmup_runs: self.warmup_runs,
            cooldown_ms: self.cooldown_ms,
            telemetry_interval_ms: self.telemetry_interval_ms,
            notes: "Desktop GUI run".into(),
            run_id_override: None,
            workspace_layout: bench_core::WorkspaceLayout::Hierarchical,
            resume_from_checkpoint: false,
            retry_failed_on_resume: false,
        };

        self.is_running = true;
        self.cancel_flag = Arc::new(AtomicBool::new(false));
        self.live_stream_buf.clear();
        self.event_log.clear();
        self.progress_step = 0;
        self.progress_total = 0;
        self.active_banner = "Starting sequential benchmark...".into();

        let (tx, rx) = mpsc::unbounded_channel();
        self.event_rx = Some(rx);

        let runner = BenchmarkRunner::new(
            self.store.clone(),
            Arc::clone(&self.monitor),
            self.data_dir.clone(),
        );
        let cancel = Arc::clone(&self.cancel_flag);

        self.rt.spawn(async move {
            if let Err(e) = runner.execute_plan(&plan, cancel, Some(tx.clone())).await {
                let _ = tx.send(RunnerEvent::Status {
                    message: format!("Benchmark error: {}", e),
                });
                let _ = tx.send(RunnerEvent::RunFinished {
                    run_id: String::new(),
                    status: "failed".into(),
                });
            }
        });
    }

    fn drain_runner_events(&mut self) {
        let mut drained = Vec::new();
        if let Some(rx) = self.event_rx.as_mut() {
            while let Ok(ev) = rx.try_recv() {
                drained.push(ev);
            }
        }
        let mut finished_run_id: Option<String> = None;
        for ev in drained {
            match ev {
                RunnerEvent::RunStarted {
                    run_id,
                    total_steps,
                } => {
                    self.progress_total = total_steps;
                    self.active_banner = format!("Running {} ({} steps)...", run_id, total_steps);
                    self.push_log(format!("Run {} started ({} steps)", run_id, total_steps));
                }
                RunnerEvent::Status { message } => {
                    self.active_banner = message.clone();
                    self.push_log(message);
                }
                RunnerEvent::TrialStarted {
                    step_index,
                    total_steps,
                    model_id,
                    config_name,
                    harness_name,
                    prompt_title,
                    is_warmup,
                } => {
                    self.progress_step = step_index;
                    self.progress_total = total_steps;
                    self.live_stream_buf.clear();
                    let tag = if is_warmup { " [WARMUP]" } else { "" };
                    self.active_banner = format!(
                        "[{}/{}] {} ({}) via {} -> {}{}",
                        step_index,
                        total_steps,
                        model_id,
                        config_name,
                        harness_name,
                        prompt_title,
                        tag
                    );
                    self.push_log(self.active_banner.clone());
                }
                RunnerEvent::StreamDelta { text } => {
                    append_and_truncate_stream(&mut self.live_stream_buf, &text);
                }
                RunnerEvent::TrialCompleted { trial } => {
                    self.push_log(format!(
                        "  -> {:?} | {:.1} dec tok/s | {:.0} pre tok/s | TTFT {:.0}ms | VRAM {:.0} MiB",
                        trial.status,
                        trial.metrics.decode_tps,
                        trial.metrics.prefill_tps,
                        trial.metrics.ttft_ms,
                        trial.telemetry.total_vram_peak_mib
                    ));
                }
                RunnerEvent::RunFinished { run_id, status } => {
                    self.is_running = false;
                    self.active_banner = format!("Run {} finished ({})", run_id, status);
                    self.push_log(self.active_banner.clone());
                    if !run_id.is_empty() {
                        finished_run_id = Some(run_id);
                    }
                }
            }
        }
        if !self.is_running {
            self.event_rx = None;
        }
        if let Some(rid) = finished_run_id {
            self.refresh_runs();
            self.select_run(&rid);
            self.run_name = format!("bench-{}", chrono::Local::now().format("%m%d-%H%M"));
        }
    }

    fn push_log(&mut self, msg: String) {
        if self.event_log.len() >= 200 {
            self.event_log.pop_front();
        }
        self.event_log.push_back(msg);
    }

    fn drain_live_hardware(&mut self) {
        while let Ok(sample) = self.hw_rx.try_recv() {
            if self.live_hw_history.len() >= 120 {
                self.live_hw_history.pop_front();
            }
            self.live_hw_history.push_back(sample);
        }
    }
}

impl eframe::App for BenchDesktopApp {
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.hw_poll_stop.store(true, Ordering::Relaxed);
        if self.is_running {
            tracing::info!("GUI closing while benchmark is running; signalling cancellation");
            self.cancel_flag.store(true, Ordering::Relaxed);
        }
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.render_ui(ctx);
    }
}

impl BenchDesktopApp {
    pub(crate) fn render_ui(&mut self, ctx: &egui::Context) {
        self.drain_runner_events();
        self.drain_discovery_events();
        self.drain_live_hardware();

        // Keep UI smoothly refreshing during active runs or on hardware dashboard
        if self.is_running || self.active_tab == ActiveTab::Hardware {
            ctx.request_repaint_after(Duration::from_millis(120));
        } else {
            ctx.request_repaint_after(Duration::from_secs(1));
        }

        // Top navigation & live telemetry strip
        egui::TopBottomPanel::top("top_nav").show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.heading(
                    egui::RichText::new("⚡ llm-bench")
                        .strong()
                        .color(egui::Color32::from_rgb(100, 181, 246)),
                );
                ui.separator();

                let tabs = [
                    (ActiveTab::Runner, "🚀 Benchmark Runner"),
                    (ActiveTab::Results, "📊 Results & Analytics"),
                    (ActiveTab::Inspector, "📂 Output Inspector"),
                    (ActiveTab::Config, "🧪 Recipes, Harnesses & MCP"),
                    (ActiveTab::Hardware, "🖥 Hardware Monitor"),
                ];
                for (tab, label) in tabs {
                    let selected = self.active_tab == tab;
                    if ui.selectable_label(selected, label).clicked() {
                        self.active_tab = tab;
                        if tab == ActiveTab::Results || tab == ActiveTab::Inspector {
                            self.refresh_runs();
                        }
                    }
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if let Some(latest) = self.live_hw_history.back() {
                        let total_vram: f64 = latest.gpus.iter().map(|g| g.vram_used_mib).sum();
                        let max_vram: f64 = latest.gpus.iter().map(|g| g.vram_total_mib).sum();
                        let any_power = latest.gpus.iter().any(|g| g.power_watts.is_some());
                        let power_str = if any_power {
                            let total_w: f32 =
                                latest.gpus.iter().filter_map(|g| g.power_watts).sum();
                            format!("{:.0}W", total_w)
                        } else {
                            "N/A".to_string()
                        };
                        ui.label(
                            egui::RichText::new(format!(
                                "{} | {} GPU(s) | VRAM {:.1}/{:.1} GiB | {} | CPU {:.0}%",
                                self.env_snapshot.telemetry_backend,
                                latest.gpus.len(),
                                total_vram / 1024.0,
                                max_vram / 1024.0,
                                power_str,
                                latest.cpu_util_pct
                            ))
                            .small()
                            .color(egui::Color32::from_rgb(156, 204, 101)),
                        );
                    }
                });
            });
            ui.add_space(4.0);
        });

        // Main tab body
        egui::CentralPanel::default().show(ctx, |ui| match self.active_tab {
            ActiveTab::Runner => runner_tab::show(self, ui),
            ActiveTab::Results => results_tab::show(self, ui),
            ActiveTab::Inspector => inspector_tab::show(self, ui),
            ActiveTab::Config => config_tab::show(self, ui),
            ActiveTab::Hardware => hardware_tab::show(self, ui),
        });
    }
}

pub(crate) fn append_and_truncate_stream(buf: &mut String, delta: &str) {
    buf.push_str(delta);
    if buf.len() > 24_000 {
        let mut drain_to = buf.len() - 16_000;
        while drain_to < buf.len() && !buf.is_char_boundary(drain_to) {
            drain_to += 1;
        }
        buf.drain(..drain_to);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_live_stream_truncate_multibyte_utf8_no_panic() {
        let mut buf = String::new();
        // Mix 3-byte (— / 中) and 4-byte (🚀) UTF-8 characters so len - 16_000 lands mid-char
        let chunk = "a—🚀日本語→Δ";
        for _ in 0..2_000 {
            append_and_truncate_stream(&mut buf, chunk);
        }
        assert!(buf.len() <= 24_000);
        assert!(buf.len() >= 15_900);
    }

    fn click_legacy_text(
        app: &mut BenchDesktopApp,
        ctx: &egui::Context,
        size: egui::Vec2,
        needle: &str,
    ) -> bool {
        fn find(shapes: &[egui::epaint::ClippedShape], needle: &str) -> Option<egui::Pos2> {
            fn walk(s: &egui::Shape, needle: &str) -> Option<egui::Pos2> {
                match s {
                    egui::Shape::Text(ts) if ts.galley.text().contains(needle) => {
                        Some(ts.visual_bounding_rect().center())
                    }
                    egui::Shape::Vec(v) => v.iter().find_map(|x| walk(x, needle)),
                    _ => None,
                }
            }
            shapes.iter().find_map(|cs| walk(&cs.shape, needle))
        }
        let base = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
            ..Default::default()
        };
        let out = ctx.run(base.clone(), |ctx| app.render_ui(ctx));
        let Some(pos) = find(&out.shapes, needle) else {
            return false;
        };
        for pressed in [true, false] {
            let mut inp = base.clone();
            inp.events.push(egui::Event::PointerMoved(pos));
            inp.events.push(egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            });
            let _ = ctx.run(inp, |ctx| app.render_ui(ctx));
        }
        let _ = ctx.run(base, |ctx| app.render_ui(ctx));
        true
    }

    #[test]
    fn test_legacy_ui_headless_all_tabs_empty_and_populated() {
        use bench_core::{GpuSnapshot, TelemetrySummary, TrialMetrics, TrialStatus};
        use eframe::App as _;
        let tmp = std::env::temp_dir().join(format!(
            "llm_bench_legacy_ui_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        let store = BenchmarkStore::open(tmp.join("bench.db")).unwrap();
        let rt = Arc::new(tokio::runtime::Runtime::new().unwrap());
        let monitor = Arc::new(HardwareMonitor::new());
        let mut app = BenchDesktopApp::new(
            rt,
            store.clone(),
            monitor,
            tmp.clone(),
            "http://127.0.0.1:9".into(),
        );
        let ctx = egui::Context::default();
        apply_dark_engineering_theme(&ctx);
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1400.0, 900.0),
            )),
            ..Default::default()
        };

        let all_tabs = [
            ActiveTab::Runner,
            ActiveTab::Results,
            ActiveTab::Inspector,
            ActiveTab::Config,
            ActiveTab::Hardware,
        ];
        // 1. Empty across all 5 tabs
        for tab in all_tabs {
            app.active_tab = tab;
            let _ = ctx.run(raw.clone(), |ctx| app.render_ui(ctx));
        }

        // 2. Populate DB with a run, trial, artifacts, telemetry samples, saved target & MCP server
        let out_dir = tmp.join("runs/r1/out");
        let ws_dir = out_dir.join("workspace");
        std::fs::create_dir_all(&ws_dir).unwrap();
        std::fs::write(out_dir.join("response.md"), "Hello response").unwrap();
        std::fs::write(out_dir.join("prompt.md"), "Hello prompt").unwrap();
        std::fs::write(out_dir.join("metadata.json"), "{}").unwrap();
        std::fs::write(out_dir.join("proxy_trace.jsonl"), "{}\n").unwrap();
        std::fs::write(out_dir.join("harness.log"), "ok\n").unwrap();
        std::fs::write(ws_dir.join("main.rs"), "fn main() {}\n").unwrap();

        let gpu = GpuSnapshot {
            index: 0,
            uuid: None,
            pci_bus_id: None,
            name: "Test GPU".into(),
            vendor: "NVIDIA".into(),
            vram_used_mib: 4096.0,
            vram_total_mib: 16384.0,
            gpu_util_pct: 80.0,
            mem_util_pct: 50.0,
            power_watts: Some(150.0),
            temp_celsius: Some(60.0),
            gpu_clock_mhz: Some(1800),
            mem_clock_mhz: Some(7000),
        };
        let run = BenchmarkRun {
            id: "r1".into(),
            name: "Run 1".into(),
            suite_name: "Suite".into(),
            created_at: chrono::Utc::now(),
            finished_at: Some(chrono::Utc::now()),
            status: "completed".into(),
            system_prompt_hash: "h".into(),
            output_root_dir: tmp.join("runs/r1"),
            environment: app.env_snapshot.clone(),
            notes: "note".into(),
        };
        store.insert_run(&run).unwrap();
        let trial = TrialResult {
            id: "t1".into(),
            run_id: "r1".into(),
            engine: bench_core::EngineKind::Ollama,
            model_id: "demo:1b".into(),
            config_name: "default".into(),
            harness_name: "direct".into(),
            prompt_id: "p1".into(),
            prompt_title: "Prompt 1".into(),
            iteration: 1,
            is_warmup: false,
            status: TrialStatus::Succeeded,
            error_message: None,
            started_at: chrono::Utc::now(),
            finished_at: chrono::Utc::now(),
            metrics: TrialMetrics {
                decode_tps: 100.0,
                prefill_tps: 2000.0,
                ttft_ms: 40.0,
                decode_duration_ms: 1000.0,
                prefill_duration_ms: 20.0,
                e2e_duration_ms: 1050.0,
                completion_tokens: 100,
                prompt_tokens: 40,
                tokens_per_joule: Some(0.5),
                ..Default::default()
            },
            telemetry: TelemetrySummary {
                total_vram_peak_mib: 4096.0,
                total_energy_joules: Some(200.0),
                ..Default::default()
            },
            output_dir: out_dir,
            workspace_dir: ws_dir,
            files_created: vec!["main.rs".into()],
            output_bytes_written: 13,
            response_preview: "Hello response".into(),
            recipe_json: "{}".into(),
            gpu_config: None,
        };
        let sample = TelemetrySample {
            timestamp_ms: 1000,
            elapsed_ms: 500.0,
            cpu_util_pct: 20.0,
            ram_used_mib: 8000.0,
            ram_total_mib: 32000.0,
            swap_used_mib: 0.0,
            gpus: vec![gpu],
        };
        store.insert_trial(&trial, std::slice::from_ref(&sample)).unwrap();
        app.live_hw_history.push_back(sample);
        app.saved_targets.push(ModelTarget::ollama("demo:1b", "c1"));
        app.discovered_models.push(DiscoveredModel {
            engine: bench_core::EngineKind::Ollama,
            model_id: "demo:1b".into(),
            size_bytes: 1_000_000_000,
            parameter_size: Some("1B".into()),
            quantization: Some("Q8_0".into()),
            family: Some("llama".into()),
            gguf_path: None,
        });
        app.mcp_servers.push(McpServerConfig {
            name: "m1".into(),
            command: "echo".into(),
            args: vec!["hi".into()],
            env: Default::default(),
            enabled: true,
        });
        app.refresh_runs();

        for tab in all_tabs {
            app.active_tab = tab;
            let _ = ctx.run(raw.clone(), |ctx| app.render_ui(ctx));
        }
        app.active_tab = ActiveTab::Results;
        for metric in [
            ChartMetric::DecodeTps,
            ChartMetric::PrefillTps,
            ChartMetric::TtftMs,
            ChartMetric::TokensPerJoule,
            ChartMetric::PeakVramMib,
        ] {
            app.chart_metric = metric;
            let _ = ctx.run(raw.clone(), |ctx| app.render_ui(ctx));
        }
        app.active_tab = ActiveTab::Inspector;
        app.inspector_selected_ws_file = Some("main.rs".into());
        for ftab in [
            InspectorFileTab::Response,
            InspectorFileTab::Prompt,
            InspectorFileTab::Metadata,
            InspectorFileTab::ProxyTrace,
            InspectorFileTab::HarnessLog,
            InspectorFileTab::WorkspaceFiles,
        ] {
            app.inspector_tab = ftab;
            app.invalidate_inspector_cache();
            let _ = ctx.run(raw.clone(), |ctx| app.render_ui(ctx));
        }

        // Exercise validation branches in start_benchmark
        app.custom_gpu_spec = "invalid_spec".into();
        app.start_benchmark();
        assert!(app.active_banner.contains("Invalid custom GPU spec"));
        app.custom_gpu_spec.clear();
        app.start_benchmark();
        assert!(app.active_banner.contains("Select at least one"));
        app.selected_ollama_models.insert("demo:1b".into());
        app.suite.prompts.clear();
        app.start_benchmark();
        assert!(app.active_banner.contains("Add at least one prompt"));

        // Exercise runner & discovery event draining + log ring cap + on_exit
        let (etx, erx) = mpsc::unbounded_channel();
        app.event_rx = Some(erx);
        app.is_running = true;
        etx.send(RunnerEvent::RunStarted { run_id: "r1".into(), total_steps: 1 }).unwrap();
        etx.send(RunnerEvent::Status { message: "working".into() }).unwrap();
        etx.send(RunnerEvent::TrialStarted {
            step_index: 1,
            total_steps: 1,
            model_id: "demo:1b".into(),
            config_name: "default".into(),
            harness_name: "direct".into(),
            prompt_title: "P1".into(),
            is_warmup: true,
        }).unwrap();
        etx.send(RunnerEvent::StreamDelta { text: "tok ".into() }).unwrap();
        etx.send(RunnerEvent::TrialCompleted { trial: Box::new(trial) }).unwrap();
        etx.send(RunnerEvent::RunFinished { run_id: "r1".into(), status: "completed".into() }).unwrap();
        app.drain_runner_events();
        assert!(!app.is_running);

        let (dtx, drx) = mpsc::unbounded_channel();
        app.discovery_rx = Some(drx);
        dtx.send(Err("offline".into())).unwrap();
        app.drain_discovery_events();
        assert!(app.discovery_status.contains("offline"));

        for i in 0..210 {
            app.push_log(format!("line {}", i));
        }
        assert_eq!(app.event_log.len(), 200);

        // Exercise interactive clicks in Config, Runner, and Results tabs (never Open Folder)
        let big = egui::vec2(1600.0, 1400.0);
        app.active_tab = ActiveTab::Config;
        app.draft_llama_name = "u-cfg".into();
        app.draft_llama_model_label = "u-model".into();
        app.draft_llama.model_source = "ollama://demo:1b".into();
        app.draft_llama.tensor_split = Some("   ".into());
        app.draft_mcp_name = "u-mcp".into();
        app.draft_mcp_cmd = "echo".into();
        app.draft_mcp_args = "ok".into();
        app.zed_acp_agents.push("codex".into());
        for lbl in ["Save llama.cpp Recipe", "+ Add", "direct —", "🗑"] {
            let _ = click_legacy_text(&mut app, &ctx, big, lbl);
        }

        app.active_tab = ActiveTab::Runner;
        if let Some(first) = app.discovered_models.first_mut() {
            first.gguf_path = Some(tmp.join("demo.gguf"));
        }
        for lbl in ["+ llama.cpp", "Load Built-in Trial Suite", "+ Add Prompt", "System Prompt Template", "demo:1b", "🗑"] {
            let _ = click_legacy_text(&mut app, &ctx, big, lbl);
        }
        app.is_running = true;
        let _ = click_legacy_text(&mut app, &ctx, big, "Cancel");
        app.is_running = false;

        app.active_tab = ActiveTab::Results;
        for lbl in ["Reload", "Export CSV", "Export JSON"] {
            let _ = click_legacy_text(&mut app, &ctx, big, lbl);
        }
        // Empty trials branch with non-empty runs
        app.selected_run_trials.clear();
        let _ = ctx.run(raw.clone(), |ctx| app.render_ui(ctx));

        let (dtx_ok, drx_ok) = mpsc::unbounded_channel();
        app.discovery_rx = Some(drx_ok);
        dtx_ok.send(Ok(vec![])).unwrap();
        app.drain_discovery_events();

        // Exercise start_benchmark happy path against a tiny mock Ollama server
        let mock_url: String = app.rt.block_on(async {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move {
                while let Ok((mut sock, _)) = listener.accept().await {
                    tokio::spawn(async move {
                        let mut buf = vec![0u8; 8192];
                        let n = sock.read(&mut buf).await.unwrap_or(0);
                        let req = String::from_utf8_lossy(&buf[..n]);
                        let body = if req.starts_with("POST /api/chat") {
                            "{\"model\":\"mock:1b\",\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},\"done\":true,\"prompt_eval_count\":3,\"eval_count\":1,\"prompt_eval_duration\":1000000,\"eval_duration\":1000000,\"load_duration\":1000000,\"total_duration\":3000000,\"done_reason\":\"stop\"}\n"
                        } else {
                            "{}"
                        };
                        let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body);
                        let _ = sock.write_all(resp.as_bytes()).await;
                    });
                }
            });
            format!("http://{}", addr)
        });
        app.ollama_url = mock_url.clone();
        app.selected_ollama_models.clear();
        app.selected_ollama_models.insert("mock:1b".into());
        let mut saved_ol = ModelTarget::ollama("mock:1b", "saved-ol");
        if let bench_core::EngineRecipe::Ollama(ref mut r) = saved_ol.recipe {
            r.base_url = mock_url;
        }
        let sid = saved_ol.id.clone();
        app.saved_targets = vec![saved_ol];
        app.selected_recipe_ids.clear();
        app.selected_recipe_ids.insert(sid);
        app.selected_gpu_profiles.clear();
        app.custom_gpu_spec = "auto".into();
        app.mcp_servers.clear();
        app.iterations = 1;
        app.warmup_runs = 0;
        app.cooldown_ms = 0;
        app.suite.prompts = vec![bench_core::PromptItem {
            id: "p1".into(),
            title: "P1".into(),
            prompt: "hi".into(),
            ..Default::default()
        }];
        app.start_benchmark();
        for _ in 0..80 {
            std::thread::sleep(Duration::from_millis(20));
            app.drain_runner_events();
            if !app.is_running {
                break;
            }
        }
        assert!(!app.is_running);

        app.is_running = true;
        app.on_exit(None);
        assert!(app.cancel_flag.load(Ordering::Relaxed));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
