mod config_tab;
mod hardware_tab;
mod inspector_tab;
mod results_tab;
mod runner_tab;

use crate::presets::builtin_trial_prompt_suite;
use anyhow::Result;
use bench_core::{
    aggregate_trials, AggregatedMetrics, BenchmarkPlan, BenchmarkRun, BenchmarkStore,
    DiscoveredModel, EngineRecipe, HardwareEnvironment, HarnessConfig, LlamaCppRecipe,
    McpServerConfig, ModelTarget, PromptSuite, SamplingParams, TelemetrySample, TrialResult,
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
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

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

    // Live hardware polling (1 Hz)
    live_hw_history: VecDeque<TelemetrySample>,
    last_hw_poll: Instant,

    // Discovered models & saved recipes
    discovered_models: Arc<Mutex<Vec<DiscoveredModel>>>,
    discovery_status: Arc<Mutex<String>>,
    saved_targets: Vec<ModelTarget>,
    selected_ollama_models: BTreeSet<String>,
    selected_recipe_ids: BTreeSet<String>,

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

    // Output Inspector state
    inspector_trial_id: Option<String>,
    inspector_tab: InspectorFileTab,
    inspector_selected_ws_file: Option<String>,

    // Config editor draft state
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
            last_hw_poll: Instant::now(),
            discovered_models: Arc::new(Mutex::new(Vec::new())),
            discovery_status: Arc::new(Mutex::new("Discovering local Ollama models...".into())),
            saved_targets,
            selected_ollama_models: BTreeSet::new(),
            selected_recipe_ids: BTreeSet::new(),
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

    pub(crate) fn trigger_model_discovery(&self) {
        let url = self.ollama_url.clone();
        let models_arc = Arc::clone(&self.discovered_models);
        let status_arc = Arc::clone(&self.discovery_status);
        *status_arc.lock().unwrap() = format!("Querying {}...", url);
        self.rt.spawn(async move {
            match discover_ollama_models(&url).await {
                Ok(list) => {
                    let n = list.len();
                    *models_arc.lock().unwrap() = list;
                    *status_arc.lock().unwrap() = format!("Found {} Ollama models", n);
                }
                Err(e) => {
                    *status_arc.lock().unwrap() = format!("Ollama unavailable: {}", e);
                }
            }
        });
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
        let mut targets = Vec::new();
        for model_id in &self.selected_ollama_models {
            let mut t = ModelTarget::ollama(model_id, "ollama-default");
            if let EngineRecipe::Ollama(ref mut r) = t.recipe {
                r.base_url = self.ollama_url.clone();
            }
            t.sampling = self.sampling.clone();
            targets.push(t);
        }
        for target in &self.saved_targets {
            if self.selected_recipe_ids.contains(&target.id) {
                let mut cloned = target.clone();
                cloned.sampling = self.sampling.clone();
                targets.push(cloned);
            }
        }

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
                    self.live_stream_buf.push_str(&text);
                    if self.live_stream_buf.len() > 24_000 {
                        let drain_to = self.live_stream_buf.len() - 16_000;
                        self.live_stream_buf.drain(..drain_to);
                    }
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

    fn poll_live_hardware(&mut self) {
        if self.last_hw_poll.elapsed() >= Duration::from_secs(1) {
            self.last_hw_poll = Instant::now();
            let elapsed = self.live_hw_history.len() as f64;
            let sample = self.monitor.sample(elapsed * 1000.0);
            if self.live_hw_history.len() >= 120 {
                self.live_hw_history.pop_front();
            }
            self.live_hw_history.push_back(sample);
        }
    }
}

impl eframe::App for BenchDesktopApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain_runner_events();
        self.poll_live_hardware();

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
                        let total_w: f32 =
                            latest.gpus.iter().filter_map(|g| g.power_watts).sum();
                        ui.label(
                            egui::RichText::new(format!(
                                "{} | {} GPU(s) | VRAM {:.1}/{:.1} GiB | {:.0}W | CPU {:.0}%",
                                self.env_snapshot.telemetry_backend,
                                latest.gpus.len(),
                                total_vram / 1024.0,
                                max_vram / 1024.0,
                                total_w,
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
