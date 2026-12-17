pub mod analytics;
pub mod coding;
pub mod compare;
pub mod hardware;
pub mod if_eval;
pub mod inspector;
pub mod models;
pub mod overview;
pub mod setup;
pub mod tasks;
pub mod theme;

use analytics::{AnalyticsMetric, AnalyticsSortCol, ScatterYAxis};
use anyhow::Result;
use bench_core::{
    export_suite_toml, file_fingerprint, open_in_file_manager, slugify_id,
    sync_all_runs_in_data_dir, sync_run_dir_to_store, BenchmarkStore, DashboardRunData,
    DiscoveredModel, HardwareEnvironment, HarnessConfig, IfEvalItemRecord, McpServerConfig,
    ModelTarget, PromptSuite, RunListEntry, TelemetrySample,
};
use bench_engines::ollama::discover_ollama_models;
use bench_harness::{detect_harness_availability, discover_zed_external_agents};
use bench_runner::{BenchmarkRunner, RunnerEvent};
use bench_telemetry::{set_gpu_power_limit, GpuPowerLimits, HardwareMonitor};
use coding::CodingVerifyFilter;
use compare::CompareMode;
use crate::presets::discover_preset_suites;
use eframe::egui::{self, RichText};
use if_eval::{IfLangFilter, IfSortCol, IfVerdictFilter};
use inspector::InspectorState;
use models::{ModelDetailTab, ModelSourceFilter, RawConfigKind};
use setup::{DraftEngineChoice, FilePickTarget, SetupState};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tasks::TasksState;
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
pub struct DashboardConfig {
    pub data_dir: PathBuf,
    pub ollama_url: String,
    pub initial_run_id: Option<String>,
    pub refresh_secs: u64,
    /// Optional deterministic frame cap for automated headless/live smoke testing.
    pub exit_after_frames: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DashboardTab {
    #[default]
    Overview,
    Setup,
    Tasks,
    Models,
    Analytics,
    Inspector,
    InstructionFollowing,
    CodingAgents,
    Compare,
    Hardware,
}

impl DashboardTab {
    pub const ALL: [Self; 10] = [
        Self::Overview,
        Self::Setup,
        Self::Tasks,
        Self::Models,
        Self::Analytics,
        Self::Inspector,
        Self::InstructionFollowing,
        Self::CodingAgents,
        Self::Compare,
        Self::Hardware,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Overview => "Overview",
            Self::Setup => "Run Setup",
            Self::Tasks => "Tasks Studio",
            Self::Models => "Models",
            Self::Analytics => "Analytics",
            Self::Inspector => "Inspector",
            Self::InstructionFollowing => "IF Eval (EN/VI)",
            Self::CodingAgents => "Coding Agents",
            Self::Compare => "A/B Compare",
            Self::Hardware => "Hardware",
        }
    }
}

enum BgMessage {
    SnapshotLoaded {
        runs: Vec<RunListEntry>,
        snapshot: Box<DashboardRunData>,
        sync_note: String,
    },
    SyncError(String),
    IfItemsLoaded {
        model_slug: String,
        engine: String,
        items: Vec<IfEvalItemRecord>,
    },
    TelemetryReplayLoaded {
        trial_id: String,
        samples: Vec<TelemetrySample>,
    },
    OllamaDiscovered(std::result::Result<Vec<DiscoveredModel>, String>),
    PowerLimitsLoaded(Vec<GpuPowerLimits>),
    PowerLimitApplied(std::result::Result<String, String>),
    FilePicked {
        target: FilePickTarget,
        path: PathBuf,
    },
    McpTested {
        name: String,
        status: String,
    },
    Runner(RunnerEvent),
}

pub struct DashboardApp {
    rt: Option<Arc<tokio::runtime::Runtime>>,
    store: Option<BenchmarkStore>,
    monitor: Option<Arc<HardwareMonitor>>,
    pub data_dir: PathBuf,
    pub refresh_secs: u64,
    pub auto_refresh: bool,
    exit_after_frames: Option<u32>,
    frames_rendered: u32,

    pub active_tab: DashboardTab,
    pub env_snapshot: HardwareEnvironment,
    pub runs: Vec<RunListEntry>,
    pub selected_run_id: Option<String>,
    pub snapshot: DashboardRunData,
    pub is_syncing: bool,
    pub status_banner: String,

    last_poll: Instant,
    known_fingerprints: HashMap<PathBuf, (u128, u64)>,
    bg_tx: mpsc::UnboundedSender<BgMessage>,
    bg_rx: mpsc::UnboundedReceiver<BgMessage>,

    // Live hardware 1 Hz telemetry
    pub live_hw_history: VecDeque<TelemetrySample>,
    hw_rx: mpsc::UnboundedReceiver<TelemetrySample>,
    hw_poll_stop: Arc<AtomicBool>,

    // Overview state
    pub overview_log_filter: String,
    pub overview_log_autoscroll: bool,

    // Analytics state
    pub an_filter_suite: String,
    pub an_filter_engine: String,
    pub an_filter_status: String,
    pub an_search: String,
    pub an_metric: AnalyticsMetric,
    pub an_scatter_y: ScatterYAxis,
    pub an_sort_col: AnalyticsSortCol,
    pub an_sort_desc: bool,

    // Instruction-following state
    pub if_filter_engine: String,
    pub if_search: String,
    pub if_sort_col: IfSortCol,
    pub if_sort_desc: bool,
    pub if_selected_key: Option<(String, String)>,
    pub if_items: Vec<IfEvalItemRecord>,
    pub if_items_loading: bool,
    pub if_lang_filter: IfLangFilter,
    pub if_verdict_filter: IfVerdictFilter,
    pub if_selected_prompt_id: Option<String>,
    pub if_text_cache_key: Option<(String, String, String)>,
    pub if_cached_prompt: String,
    pub if_cached_response: String,

    // Coding agents state
    pub cod_filter_suite: String,
    pub cod_filter_harness: String,
    pub cod_filter_engine: String,
    pub cod_filter_verify: CodingVerifyFilter,
    pub cod_filter_min_stars: u8,
    pub cod_search: String,
    pub cod_selected_key: Option<(String, String)>,
    pub cod_selected_file: Option<String>,
    pub cod_preview_cache_key: Option<(String, String, String)>,
    pub cod_preview_content: String,

    // Compare state
    pub cmp_mode: CompareMode,
    pub cmp_suite: String,
    pub cmp_engine: String,
    pub cmp_selected_label: Option<String>,
    pub cmp_show_unchanged: bool,

    // Models tab state
    pub mod_filter_source: ModelSourceFilter,
    pub mod_search: String,
    pub mod_selected_slug: Option<String>,
    pub mod_selected_engine: Option<String>,
    pub mod_detail_tab: ModelDetailTab,
    pub mod_raw_kind: RawConfigKind,
    pub mod_raw_cache_key: Option<(String, String, RawConfigKind)>,
    pub mod_raw_cache_content: String,

    // Hardware replay & GPU power limit state
    pub hw_trial_search: String,
    pub hw_selected_trial_id: Option<String>,
    pub hw_replay_samples: Vec<TelemetrySample>,
    pub hw_replay_loading: bool,
    pub power_limits: Vec<GpuPowerLimits>,
    pub power_draft_w: BTreeMap<u32, u32>,
    pub power_busy: bool,
    pub power_status: String,

    // Unified Run Setup & live execution state
    pub setup: SetupState,

    // Tasks Studio CRUD & dataset annotation state
    pub tasks: TasksState,

    // Lightroom-style Results Inspector & 0-5 star rating state
    pub inspector: InspectorState,
}

impl DashboardApp {
    pub fn new(
        rt: Arc<tokio::runtime::Runtime>,
        store: BenchmarkStore,
        monitor: Arc<HardwareMonitor>,
        cfg: DashboardConfig,
    ) -> Self {
        let env_snapshot = monitor.environment_snapshot();
        let initial_sample = monitor.sample(0.0);
        let mut live_hw_history = VecDeque::with_capacity(120);
        live_hw_history.push_back(initial_sample);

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

        let saved_targets = store.load_saved_targets().unwrap_or_default();
        let saved_harnesses = store.load_saved_harnesses().unwrap_or_default();
        let saved_suites = store.load_saved_suites().unwrap_or_default();
        let saved_mcp = store.load_saved_mcp_servers().unwrap_or_default();
        let preset_suites = discover_preset_suites(&cfg.data_dir, None, &saved_suites);
        let zed_agents = discover_zed_external_agents();
        let mut setup = SetupState::new(
            &cfg.data_dir,
            cfg.ollama_url.clone(),
            &env_snapshot.gpus,
            saved_targets,
            saved_harnesses,
            preset_suites,
            zed_agents,
        );
        setup.mcp_servers = saved_mcp;

        let (bg_tx, bg_rx) = mpsc::unbounded_channel();
        let mut app = Self::base_state(
            cfg,
            env_snapshot,
            live_hw_history,
            bg_tx,
            bg_rx,
            hw_rx,
            hw_poll_stop,
            setup,
        );
        app.rt = Some(rt);
        app.store = Some(store);
        app.monitor = Some(monitor);
        app.trigger_sync_and_reload(true);
        app.trigger_refresh_power_limits();
        app.trigger_ollama_discovery();
        app
    }

    #[cfg(test)]
    pub fn from_snapshot_for_test(
        runs: Vec<RunListEntry>,
        snapshot: DashboardRunData,
        env_snapshot: HardwareEnvironment,
        live_samples: Vec<TelemetrySample>,
    ) -> Self {
        let (bg_tx, bg_rx) = mpsc::unbounded_channel();
        let (_hw_tx, hw_rx) = mpsc::unbounded_channel();
        let cfg = DashboardConfig {
            data_dir: snapshot
                .run_dir
                .parent()
                .and_then(|p| p.parent())
                .unwrap_or(std::path::Path::new("."))
                .to_path_buf(),
            ollama_url: "http://127.0.0.1:11434".into(),
            initial_run_id: if snapshot.run_id.is_empty() {
                None
            } else {
                Some(snapshot.run_id.clone())
            },
            refresh_secs: 60,
            exit_after_frames: None,
        };
        let setup = SetupState::new(
            &cfg.data_dir,
            cfg.ollama_url.clone(),
            &env_snapshot.gpus,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let mut app = Self::base_state(
            cfg,
            env_snapshot,
            live_samples.into_iter().collect(),
            bg_tx,
            bg_rx,
            hw_rx,
            Arc::new(AtomicBool::new(true)),
            setup,
        );
        app.auto_refresh = false;
        app.runs = runs;
        app.selected_run_id = if snapshot.run_id.is_empty() {
            None
        } else {
            Some(snapshot.run_id.clone())
        };
        app.snapshot = snapshot;
        app
    }

    #[allow(clippy::too_many_arguments)]
    fn base_state(
        cfg: DashboardConfig,
        env_snapshot: HardwareEnvironment,
        live_hw_history: VecDeque<TelemetrySample>,
        bg_tx: mpsc::UnboundedSender<BgMessage>,
        bg_rx: mpsc::UnboundedReceiver<BgMessage>,
        hw_rx: mpsc::UnboundedReceiver<TelemetrySample>,
        hw_poll_stop: Arc<AtomicBool>,
        setup: SetupState,
    ) -> Self {
        Self {
            rt: None,
            store: None,
            monitor: None,
            data_dir: cfg.data_dir,
            refresh_secs: cfg.refresh_secs.max(1),
            auto_refresh: true,
            exit_after_frames: cfg.exit_after_frames,
            frames_rendered: 0,
            active_tab: DashboardTab::Overview,
            env_snapshot,
            runs: Vec::new(),
            selected_run_id: cfg.initial_run_id,
            snapshot: DashboardRunData::default(),
            is_syncing: false,
            status_banner: "Ready".into(),
            last_poll: Instant::now(),
            known_fingerprints: HashMap::new(),
            bg_tx,
            bg_rx,
            live_hw_history,
            hw_rx,
            hw_poll_stop,
            overview_log_filter: String::new(),
            overview_log_autoscroll: true,
            an_filter_suite: "if_eval".into(),
            an_filter_engine: "all".into(),
            an_filter_status: "all".into(),
            an_search: String::new(),
            an_metric: AnalyticsMetric::DecodeTps,
            an_scatter_y: ScatterYAxis::IfScore,
            an_sort_col: AnalyticsSortCol::Decode,
            an_sort_desc: true,
            if_filter_engine: "all".into(),
            if_search: String::new(),
            if_sort_col: IfSortCol::Total,
            if_sort_desc: true,
            if_selected_key: None,
            if_items: Vec::new(),
            if_items_loading: false,
            if_lang_filter: IfLangFilter::All,
            if_verdict_filter: IfVerdictFilter::All,
            if_selected_prompt_id: None,
            if_text_cache_key: None,
            if_cached_prompt: String::new(),
            if_cached_response: String::new(),
            cod_filter_suite: "all".into(),
            cod_filter_harness: "all".into(),
            cod_filter_engine: "all".into(),
            cod_filter_verify: CodingVerifyFilter::All,
            cod_filter_min_stars: 0,
            cod_search: String::new(),
            cod_selected_key: None,
            cod_selected_file: None,
            cod_preview_cache_key: None,
            cod_preview_content: String::new(),
            cmp_mode: CompareMode::DefaultVsCustom,
            cmp_suite: "if_eval".into(),
            cmp_engine: "llamacpp".into(),
            cmp_selected_label: None,
            cmp_show_unchanged: false,
            mod_filter_source: ModelSourceFilter::All,
            mod_search: String::new(),
            mod_selected_slug: None,
            mod_selected_engine: None,
            mod_detail_tab: ModelDetailTab::RunConfig,
            mod_raw_kind: RawConfigKind::RecipeJson,
            mod_raw_cache_key: None,
            mod_raw_cache_content: String::new(),
            hw_trial_search: String::new(),
            hw_selected_trial_id: None,
            hw_replay_samples: Vec::new(),
            hw_replay_loading: false,
            power_limits: Vec::new(),
            power_draft_w: BTreeMap::new(),
            power_busy: false,
            power_status: String::new(),
            setup,
            tasks: TasksState::default(),
            inspector: InspectorState::default(),
        }
    }

    pub fn trigger_sync_and_reload(&mut self, sync_disk: bool) {
        let (Some(rt), Some(store)) = (self.rt.clone(), self.store.clone()) else {
            return;
        };
        if self.is_syncing {
            return;
        }
        self.is_syncing = true;
        self.last_poll = Instant::now();
        let data_dir = self.data_dir.clone();
        let preferred_run = self.selected_run_id.clone();
        let tx = self.bg_tx.clone();

        if sync_disk {
            self.record_current_fingerprints();
        }

        rt.spawn(async move {
            let res = tokio::task::spawn_blocking(move || -> Result<BgMessage> {
                let mut sync_note = String::new();
                if sync_disk {
                    let reports = sync_all_runs_in_data_dir(&store, &data_dir)?;
                    let total_jobs: usize = reports.iter().map(|r| r.jobs_upserted).sum();
                    if !reports.is_empty() {
                        sync_note = format!(
                            "Synced {} run(s), {} jobs",
                            reports.len(),
                            total_jobs
                        );
                    }
                }
                let runs = store.list_run_entries()?;
                let target_id = preferred_run
                    .filter(|id| runs.iter().any(|r| &r.run_id == id))
                    .or_else(|| {
                        runs.iter()
                            .max_by(|a, b| {
                                a.recorded_jobs
                                    .cmp(&b.recorded_jobs)
                                    .then_with(|| a.trial_count.cmp(&b.trial_count))
                                    .then_with(|| a.created_at.cmp(&b.created_at))
                            })
                            .map(|r| r.run_id.clone())
                    });

                let snapshot = if let Some(rid) = target_id {
                    store.load_dashboard_snapshot(&data_dir, &rid, 250)?
                } else {
                    DashboardRunData::default()
                };

                Ok(BgMessage::SnapshotLoaded {
                    runs,
                    snapshot: Box::new(snapshot),
                    sync_note,
                })
            })
            .await;

            match res {
                Ok(Ok(msg)) => {
                    let _ = tx.send(msg);
                }
                Ok(Err(e)) => {
                    let _ = tx.send(BgMessage::SyncError(e.to_string()));
                }
                Err(e) => {
                    let _ = tx.send(BgMessage::SyncError(format!("Worker panicked: {}", e)));
                }
            }
        });
    }

    pub fn select_run(&mut self, run_id: String) {
        self.selected_run_id = Some(run_id.clone());
        self.if_selected_key = None;
        self.if_items.clear();
        self.if_text_cache_key = None;
        self.mod_selected_slug = None;
        self.mod_selected_engine = None;
        self.mod_raw_cache_key = None;
        self.cmp_selected_label = None;
        self.cod_selected_key = None;
        self.cod_preview_cache_key = None;
        self.hw_selected_trial_id = None;
        self.hw_replay_samples.clear();
        self.inspector.reset_for_run();

        let (Some(rt), Some(store)) = (self.rt.clone(), self.store.clone()) else {
            return;
        };
        self.is_syncing = true;
        let data_dir = self.data_dir.clone();
        let tx = self.bg_tx.clone();
        rt.spawn(async move {
            let res = tokio::task::spawn_blocking(move || -> Result<BgMessage> {
                let run_dir = data_dir.join("runs").join(&run_id);
                let _ = sync_run_dir_to_store(&store, &run_dir);
                let runs = store.list_run_entries()?;
                let snapshot = store.load_dashboard_snapshot(&data_dir, &run_id, 250)?;
                Ok(BgMessage::SnapshotLoaded {
                    runs,
                    snapshot: Box::new(snapshot),
                    sync_note: String::new(),
                })
            })
            .await;
            match res {
                Ok(Ok(msg)) => {
                    let _ = tx.send(msg);
                }
                Ok(Err(e)) => {
                    let _ = tx.send(BgMessage::SyncError(e.to_string()));
                }
                Err(e) => {
                    let _ = tx.send(BgMessage::SyncError(format!("Worker panicked: {}", e)));
                }
            }
        });
    }

    /// Jump directly to the Models tab with `slug` (and optional `engine`) focused on Run Config.
    pub fn open_model_config(&mut self, slug: String, engine: Option<String>) {
        self.mod_selected_slug = Some(slug);
        if let Some(eng) = engine {
            self.mod_selected_engine = Some(eng);
        }
        self.mod_detail_tab = ModelDetailTab::RunConfig;
        self.mod_raw_cache_key = None;
        self.active_tab = DashboardTab::Models;
    }

    pub fn trigger_ollama_discovery(&mut self) {
        let Some(rt) = self.rt.clone() else { return };
        if self.setup.discovery_busy {
            return;
        }
        self.setup.discovery_busy = true;
        let url = self.setup.ollama_url.trim().to_string();
        self.setup.discovery_status = format!("Querying {}...", url);
        let tx = self.bg_tx.clone();
        rt.spawn(async move {
            let res = discover_ollama_models(&url).await.map_err(|e| e.to_string());
            let _ = tx.send(BgMessage::OllamaDiscovered(res));
        });
    }

    pub fn trigger_refresh_power_limits(&mut self) {
        let Some(rt) = self.rt.clone() else { return };
        let tx = self.bg_tx.clone();
        rt.spawn(async move {
            if let Ok(limits) = tokio::task::spawn_blocking(bench_telemetry::query_gpu_power_limits).await {
                let _ = tx.send(BgMessage::PowerLimitsLoaded(limits));
            }
        });
    }

    pub fn trigger_apply_power_limit(&mut self, gpu_index: u32, watts: u32) {
        let Some(rt) = self.rt.clone() else { return };
        if self.power_busy {
            return;
        }
        self.power_busy = true;
        self.power_status = format!("Applying {} W to GPU {} (awaiting authorization)...", watts, gpu_index);
        let tx = self.bg_tx.clone();
        rt.spawn(async move {
            let res = tokio::task::spawn_blocking(move || set_gpu_power_limit(gpu_index, watts))
                .await
                .map_err(|e| format!("Worker error: {}", e))
                .and_then(|r| r.map_err(|e| e.to_string()));
            let _ = tx.send(BgMessage::PowerLimitApplied(res));
        });
    }

    pub fn trigger_file_pick(&mut self, target: FilePickTarget, title: &'static str, directory: bool) {
        let Some(rt) = self.rt.clone() else { return };
        let tx = self.bg_tx.clone();
        rt.spawn(async move {
            if let Ok(Some(path)) =
                tokio::task::spawn_blocking(move || theme::pick_path_native(title, directory)).await
            {
                let _ = tx.send(BgMessage::FilePicked { target, path });
            }
        });
    }

    pub fn trigger_save_file_pick(
        &mut self,
        target: FilePickTarget,
        title: &'static str,
        default_name: String,
    ) {
        let Some(rt) = self.rt.clone() else { return };
        let tx = self.bg_tx.clone();
        rt.spawn(async move {
            if let Ok(Some(path)) =
                tokio::task::spawn_blocking(move || theme::pick_save_path_native(title, &default_name))
                    .await
            {
                let _ = tx.send(BgMessage::FilePicked { target, path });
            }
        });
    }

    pub fn save_custom_target(&mut self, target: ModelTarget) {
        if let Some(store) = &self.store {
            if let Err(e) = store.save_config("model_target", &target.id, &target) {
                self.setup.feedback = format!("Failed saving target: {}", e);
                return;
            }
        }
        let id = target.id.clone();
        if let Some(slot) = self.setup.saved_targets.iter_mut().find(|t| t.id == id) {
            *slot = target;
        } else {
            self.setup.saved_targets.push(target);
        }
        self.setup.selected_saved_ids.insert(id.clone());
        self.setup.feedback = format!("Saved and selected target '{}'.", id);
    }

    pub fn delete_custom_target(&mut self, id: &str) {
        if let Some(store) = &self.store {
            let _ = store.delete_config("model_target", id);
        }
        self.setup.saved_targets.retain(|t| t.id != id);
        self.setup.selected_saved_ids.remove(id);
    }

    pub fn save_custom_harness(&mut self, cfg: HarnessConfig) {
        if let Some(store) = &self.store {
            if let Err(e) = store.save_config("harness", &cfg.name, &cfg) {
                self.setup.feedback = format!("Failed saving harness: {}", e);
                return;
            }
        }
        let name = cfg.name.clone();
        if let Some(slot) = self.setup.harnesses.iter_mut().find(|h| h.name == name) {
            *slot = cfg;
        } else {
            self.setup.harnesses.push(cfg);
        }
        self.setup.custom_harness_names.insert(name.clone());
        self.setup.harness_availability = detect_harness_availability(&self.setup.harnesses);
        self.setup.feedback = format!("Saved custom harness '{}'.", name);
    }

    pub fn delete_custom_harness(&mut self, name: &str) {
        if let Some(store) = &self.store {
            let _ = store.delete_config("harness", name);
        }
        self.setup.harnesses.retain(|h| h.name != name);
        self.setup.custom_harness_names.remove(name);
        self.setup.selected_harnesses.remove(name);
        self.setup.harness_availability = detect_harness_availability(&self.setup.harnesses);
    }

    pub fn save_mcp_server(&mut self, cfg: McpServerConfig) {
        if let Some(store) = &self.store {
            if let Err(e) = store.save_config("mcp_server", &cfg.name, &cfg) {
                self.setup.feedback = format!("Failed saving MCP server '{}': {}", cfg.name, e);
                return;
            }
        }
        let name = cfg.name.clone();
        if let Some(slot) = self.setup.mcp_servers.iter_mut().find(|s| s.name == name) {
            *slot = cfg;
        } else {
            self.setup.mcp_servers.push(cfg);
            self.setup.mcp_servers.sort_by(|a, b| a.name.cmp(&b.name));
        }
        self.setup.feedback = format!("Saved MCP server '{}'.", name);
    }

    pub fn delete_mcp_server(&mut self, name: &str) {
        if let Some(store) = &self.store {
            let _ = store.delete_config("mcp_server", name);
        }
        self.setup.mcp_servers.retain(|s| s.name != name);
        self.setup.mcp_probe_status.remove(name);
        self.setup.feedback = format!("Deleted MCP server '{}'.", name);
    }

    pub fn trigger_test_mcp_server(&mut self, cfg: McpServerConfig) {
        let Some(rt) = self.rt.clone() else { return };
        let name = cfg.name.clone();
        self.setup
            .mcp_probe_status
            .insert(name.clone(), "Testing handshake...".into());
        let tx = self.bg_tx.clone();
        rt.spawn(async move {
            let status = match bench_mcp::McpClient::connect(&cfg).await {
                Ok(mut client) => {
                    let res = match client.list_tools().await {
                        Ok(tools) => {
                            let preview: Vec<&str> =
                                tools.iter().take(4).map(|t| t.name.as_str()).collect();
                            let suffix = if tools.len() > 4 { ", ..." } else { "" };
                            format!("OK ({} tools: {}{})", tools.len(), preview.join(", "), suffix)
                        }
                        Err(e) => format!("Error listing tools: {}", e),
                    };
                    client.close().await;
                    res
                }
                Err(e) => format!("Connect error: {}", e),
            };
            let _ = tx.send(BgMessage::McpTested { name, status });
        });
    }

    pub fn reload_preset_suites(&mut self) {
        let saved = self
            .store
            .as_ref()
            .and_then(|s| s.load_saved_suites().ok())
            .unwrap_or_default();
        self.setup.preset_suites = discover_preset_suites(
            &self.data_dir,
            Some(self.setup.vision_image_dir.as_str()),
            &saved,
        );
        let valid_ids: std::collections::HashSet<&str> =
            self.setup.preset_suites.iter().map(|p| p.id.as_str()).collect();
        self.setup
            .selected_preset_ids
            .retain(|id| valid_ids.contains(id.as_str()));
        if self.setup.selected_preset_ids.is_empty() {
            if let Some(first) = self.setup.preset_suites.first() {
                self.setup.selected_preset_ids.insert(first.id.clone());
            }
        }
    }

    /// Save a `PromptSuite` to SQLite (`saved_configs` kind = `"prompt_suite"`), optionally
    /// writing it back atomically to `write_back_toml`, and reload preset suites.
    pub fn save_prompt_suite(
        &mut self,
        mut suite: PromptSuite,
        write_back_toml: Option<&Path>,
    ) -> Option<String> {
        suite.id = slugify_id(&suite.id, "custom-suite");
        if suite.name.trim().is_empty() {
            suite.name = suite.id.clone();
        }
        for p in &mut suite.prompts {
            p.rating = p.rating.min(5);
        }
        if let Some(store) = &self.store {
            if let Err(e) = store.save_config("prompt_suite", &suite.id, &suite) {
                self.tasks.set_err(format!("Failed saving suite to SQLite: {}", e));
                return None;
            }
        }
        if let Some(path) = write_back_toml {
            if let Err(e) = export_suite_toml(&suite, path) {
                self.tasks.set_err(format!(
                    "Saved to SQLite, but write-back to {} failed: {}",
                    path.display(),
                    e
                ));
            }
        }
        let saved_id = suite.id.clone();
        self.reload_preset_suites();
        Some(saved_id)
    }

    /// Delete a SQLite-saved `PromptSuite` by its raw suite ID (without `saved:` prefix).
    pub fn delete_prompt_suite(&mut self, suite_id: &str) {
        if let Some(store) = &self.store {
            let _ = store.delete_config("prompt_suite", suite_id);
        }
        self.setup
            .selected_preset_ids
            .remove(&format!("saved:{}", suite_id));
        self.reload_preset_suites();
    }

    /// Persist a `0..=5` star rating, note, and tags for `target_key` in the currently loaded run
    /// and immediately mirror it into `self.snapshot.annotations` and `self.inspector`.
    pub fn save_result_annotation(
        &mut self,
        target_key: &str,
        target_kind: &str,
        stars: u8,
        note: &str,
        tags: &str,
    ) {
        let run_id = self.snapshot.run_id.clone();
        if run_id.is_empty() {
            return;
        }
        let clamped = stars.min(5);
        let note_clean = note.trim();
        let tags_clean = tags.trim();
        if let Some(store) = &self.store {
            match store.upsert_result_annotation(
                &run_id,
                target_key,
                target_kind,
                clamped,
                note_clean,
                tags_clean,
            ) {
                Ok(Some(ann)) => {
                    self.snapshot.annotations.insert(target_key.to_string(), ann);
                }
                Ok(None) => {
                    self.snapshot.annotations.remove(target_key);
                }
                Err(e) => {
                    self.status_banner = format!("Failed saving annotation: {}", e);
                    return;
                }
            }
        } else if clamped == 0 && note_clean.is_empty() && tags_clean.is_empty() {
            self.snapshot.annotations.remove(target_key);
        } else {
            self.snapshot.annotations.insert(
                target_key.to_string(),
                bench_core::ResultAnnotation {
                    run_id: run_id.clone(),
                    target_key: target_key.to_string(),
                    target_kind: target_kind.to_string(),
                    stars: clamped,
                    note: note_clean.to_string(),
                    tags: tags_clean.to_string(),
                    updated_at: chrono::Utc::now().to_rfc3339(),
                },
            );
        }
        self.inspector
            .on_annotation_updated(&run_id, target_key, clamped, note_clean, tags_clean);
        self.inspector.feedback = if clamped == 0 && note_clean.is_empty() && tags_clean.is_empty() {
            "Cleared annotation.".into()
        } else {
            format!("Saved ({}/5).", clamped)
        };
    }

    pub fn clone_catalog_into_setup(&mut self, slug: &str) {
        let Some(cm) = self.snapshot.catalog_model(slug).cloned() else {
            return;
        };
        let pinfo = self.snapshot.model_path_info(slug).cloned();
        if let Some(t) = cm.temperature {
            self.setup.temperature = t;
        }
        if let Some(p) = cm.top_p {
            self.setup.top_p = p;
        }
        self.setup.top_k_str = cm.top_k.map(|v| v.to_string()).unwrap_or_default();
        self.setup.min_p_str = cm.min_p.map(|v| v.to_string()).unwrap_or_default();
        self.setup.repeat_penalty_str = cm.repeat_penalty.map(|v| v.to_string()).unwrap_or_default();
        self.setup.presence_penalty_str = cm.presence_penalty.map(|v| v.to_string()).unwrap_or_default();
        if let Some(ctx) = cm.ctx_size {
            self.setup.llama_ctx = ctx;
        }
        if let Some(kv) = cm.kv_cache_type.clone() {
            self.setup.llama_ctk = kv.clone();
            self.setup.llama_ctv = kv;
        }
        self.setup.llama_extra_args = cm.llama_extra_args.join(" ");
        self.setup.ollama_modelfile_directives = cm.ollama_modelfile_directives.join("\n");

        if let Some(info) = pinfo {
            if info.is_ollama_only {
                let tag = cm.ollama_tag.unwrap_or_else(|| slug.to_string());
                self.setup.selected_ollama_models.insert(tag.clone());
                self.setup.feedback = format!("Selected Ollama model '{}' with catalog sampling.", tag);
            } else {
                self.setup.draft_engine = DraftEngineChoice::LlamaCpp;
                self.setup.draft_label = cm.slug;
                self.setup.draft_config_name = if cm.use_engine_defaults { "default".into() } else { "custom".into() };
                self.setup.draft_gguf_path = info.primary_path;
                self.setup.draft_mmproj_path = info.mmproj_path.unwrap_or_default();
                self.setup.draft_spec_path = info.draft_path.unwrap_or_default();
                self.setup.draft_vision = cm.supports_vision;
                self.setup.feedback = format!(
                    "Loaded '{}' into GGUF Target Builder — open '+ Add Local / External GGUF Target' and click Save.",
                    slug
                );
            }
        }
    }

    pub fn start_gui_benchmark(&mut self) {
        if self.setup.is_running {
            return;
        }
        let (Some(rt), Some(store), Some(monitor)) =
            (self.rt.clone(), self.store.clone(), self.monitor.clone())
        else {
            self.setup.feedback = "Runtime/store unavailable.".into();
            return;
        };
        let (plan, total_steps) = match self.setup.build_plan(&self.env_snapshot.gpus) {
            Ok(v) => v,
            Err(e) => {
                self.setup.feedback = e.to_string();
                return;
            }
        };

        self.setup.is_running = true;
        self.setup.cancel_flag = Arc::new(AtomicBool::new(false));
        self.setup.progress_step = 0;
        self.setup.progress_total = total_steps;
        self.setup.active_run_id = None;
        self.setup.live_stream_buf.clear();
        self.setup.event_log.clear();
        self.setup.feedback.clear();
        self.setup.active_banner = format!("Starting benchmark ({} steps)...", total_steps);

        let cancel = Arc::clone(&self.setup.cancel_flag);
        let data_dir = self.data_dir.clone();
        let bg_tx = self.bg_tx.clone();
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();

        let fwd_tx = bg_tx.clone();
        rt.spawn(async move {
            while let Some(ev) = ev_rx.recv().await {
                if fwd_tx.send(BgMessage::Runner(ev)).is_err() {
                    break;
                }
            }
        });

        rt.spawn(async move {
            let runner = BenchmarkRunner::new(store, monitor, data_dir);
            if let Err(e) = runner.execute_plan(&plan, cancel, Some(ev_tx.clone())).await {
                let _ = ev_tx.send(RunnerEvent::Status {
                    message: format!("Benchmark error: {}", e),
                });
                let _ = ev_tx.send(RunnerEvent::RunFinished {
                    run_id: String::new(),
                    status: "failed".into(),
                });
            }
        });
    }

    pub fn cancel_gui_benchmark(&mut self) {
        if self.setup.is_running {
            self.setup.cancel_flag.store(true, Ordering::Relaxed);
            self.setup.active_banner = "Cancellation requested — waiting for active step to unwind...".into();
            self.setup.push_log("Cancellation requested by user.".into());
        }
    }

    pub fn select_if_model(&mut self, model_slug: String, engine: String) {
        self.if_selected_key = Some((model_slug.clone(), engine.clone()));
        self.if_selected_prompt_id = None;
        self.if_text_cache_key = None;

        let (Some(rt), Some(store)) = (self.rt.clone(), self.store.clone()) else {
            return;
        };
        let run_id = self.snapshot.run_id.clone();
        if run_id.is_empty() {
            return;
        }
        self.if_items_loading = true;
        let tx = self.bg_tx.clone();
        rt.spawn(async move {
            let slug_c = model_slug.clone();
            let eng_c = engine.clone();
            if let Ok(Ok(items)) = tokio::task::spawn_blocking(move || {
                store.get_if_eval_items(&run_id, &slug_c, &eng_c)
            })
            .await
            {
                let _ = tx.send(BgMessage::IfItemsLoaded {
                    model_slug,
                    engine,
                    items,
                });
            }
        });
    }

    pub fn select_trial_replay(&mut self, trial_id: String) {
        self.hw_selected_trial_id = Some(trial_id.clone());
        let (Some(rt), Some(store)) = (self.rt.clone(), self.store.clone()) else {
            return;
        };
        self.hw_replay_loading = true;
        let tx = self.bg_tx.clone();
        rt.spawn(async move {
            let tid = trial_id.clone();
            if let Ok(Ok(samples)) =
                tokio::task::spawn_blocking(move || store.get_telemetry_samples(&tid)).await
            {
                let _ = tx.send(BgMessage::TelemetryReplayLoaded { trial_id, samples });
            }
        });
    }

    fn record_current_fingerprints(&mut self) {
        self.known_fingerprints.clear();
        let runs_dir = self.data_dir.join("runs");
        if let Ok(entries) = std::fs::read_dir(&runs_dir) {
            for e in entries.flatten() {
                let dir = e.path();
                if dir.is_dir() {
                    let mp = dir.join("master_progress.json");
                    if let Some(fp) = file_fingerprint(&mp) {
                        self.known_fingerprints.insert(mp, fp);
                    }
                    let log = dir.join("master.log");
                    if let Some(fp) = file_fingerprint(&log) {
                        self.known_fingerprints.insert(log, fp);
                    }
                }
            }
        }
    }

    fn detect_disk_changes(&mut self) -> (bool, bool) {
        let mut progress_changed = false;
        let mut log_changed = false;
        let runs_dir = self.data_dir.join("runs");
        if let Ok(entries) = std::fs::read_dir(&runs_dir) {
            for e in entries.flatten() {
                let dir = e.path();
                if !dir.is_dir() {
                    continue;
                }
                let mp = dir.join("master_progress.json");
                if let Some(fp) = file_fingerprint(&mp) {
                    if self.known_fingerprints.get(&mp) != Some(&fp) {
                        self.known_fingerprints.insert(mp, fp);
                        progress_changed = true;
                    }
                }
                let log = dir.join("master.log");
                if let Some(fp) = file_fingerprint(&log) {
                    if self.known_fingerprints.get(&log) != Some(&fp) {
                        self.known_fingerprints.insert(log, fp);
                        log_changed = true;
                    }
                }
            }
        }
        (progress_changed, log_changed)
    }

    fn drain_messages(&mut self) {
        while let Ok(msg) = self.bg_rx.try_recv() {
            match msg {
                BgMessage::SnapshotLoaded {
                    runs,
                    snapshot,
                    sync_note,
                } => {
                    self.is_syncing = false;
                    self.runs = runs;
                    if !snapshot.run_id.is_empty() {
                        self.selected_run_id = Some(snapshot.run_id.clone());
                    }
                    self.status_banner = if sync_note.is_empty() {
                        format!("Updated {}", snapshot.loaded_at_utc)
                    } else {
                        format!("{} ({})", sync_note, snapshot.loaded_at_utc)
                    };
                    // Reset Analytics suite filter if the loaded run has no jobs matching it
                    if self.an_filter_suite != "all"
                        && !snapshot.jobs.is_empty()
                        && !snapshot.jobs.iter().any(|j| j.suite == self.an_filter_suite)
                    {
                        self.an_filter_suite = "all".into();
                    }
                    self.snapshot = *snapshot;
                }
                BgMessage::SyncError(err) => {
                    self.is_syncing = false;
                    self.status_banner = format!("Sync error: {}", err);
                }
                BgMessage::IfItemsLoaded {
                    model_slug,
                    engine,
                    items,
                } => {
                    if self.if_selected_key.as_ref() == Some(&(model_slug, engine)) {
                        self.if_items = items;
                        self.if_items_loading = false;
                        self.if_text_cache_key = None;
                    }
                }
                BgMessage::TelemetryReplayLoaded { trial_id, samples } => {
                    if self.hw_selected_trial_id.as_ref() == Some(&trial_id) {
                        self.hw_replay_samples = samples;
                        self.hw_replay_loading = false;
                    }
                }
                BgMessage::OllamaDiscovered(res) => {
                    self.setup.discovery_busy = false;
                    match res {
                        Ok(list) => {
                            self.setup.discovery_status = format!("Found {} Ollama model(s)", list.len());
                            self.setup.discovered_models = list;
                        }
                        Err(e) => {
                            self.setup.discovery_status = format!("Ollama unavailable: {}", e);
                        }
                    }
                }
                BgMessage::PowerLimitsLoaded(limits) => {
                    for l in &limits {
                        if let Some(cur) = l.current_limit_w {
                            self.power_draft_w.entry(l.index).or_insert_with(|| cur.round() as u32);
                        }
                    }
                    self.power_limits = limits;
                }
                BgMessage::PowerLimitApplied(res) => {
                    self.power_busy = false;
                    match res {
                        Ok(msg) => {
                            self.power_status = msg;
                            self.trigger_refresh_power_limits();
                        }
                        Err(e) => {
                            self.power_status = e;
                        }
                    }
                }
                BgMessage::FilePicked { target, path } => {
                    let s = path.to_string_lossy().into_owned();
                    match target {
                        FilePickTarget::DraftGguf => self.setup.draft_gguf_path = s,
                        FilePickTarget::DraftMmproj => self.setup.draft_mmproj_path = s,
                        FilePickTarget::DraftSpec => self.setup.draft_spec_path = s,
                        FilePickTarget::VisionDir => {
                            self.setup.vision_image_dir = s;
                            self.reload_preset_suites();
                        }
                        FilePickTarget::CustomSuiteToml => self.setup.custom_toml_path = s,
                        FilePickTarget::TaskImportDataset => self.tasks.import_path = s,
                        FilePickTarget::TaskSeedDir => self.tasks.set_seed_dir_path(s),
                        FilePickTarget::TaskImage => self.tasks.append_image_path(s),
                        FilePickTarget::TaskExportToml => self.tasks.export_current_toml(&path),
                        FilePickTarget::TaskExportJsonl => self.tasks.export_current_jsonl(&path),
                        FilePickTarget::InspectorExportCsv => {
                            if let Some(store) = &self.store {
                                match store.export_annotations_csv(&self.snapshot.run_id, &path, None) {
                                    Ok(n) => self.inspector.feedback = format!("Exported {} annotation(s) to CSV.", n),
                                    Err(e) => self.status_banner = format!("Export CSV failed: {}", e),
                                }
                            }
                        }
                        FilePickTarget::InspectorExportJson => {
                            if let Some(store) = &self.store {
                                match store.export_annotations_json(&self.snapshot.run_id, &path, None) {
                                    Ok(n) => self.inspector.feedback = format!("Exported {} annotation(s) to JSON.", n),
                                    Err(e) => self.status_banner = format!("Export JSON failed: {}", e),
                                }
                            }
                        }
                    }
                }
                BgMessage::McpTested { name, status } => {
                    self.setup.mcp_probe_status.insert(name, status);
                }
                BgMessage::Runner(ev) => self.handle_runner_event(ev),
            }
        }
    }

    fn handle_runner_event(&mut self, ev: RunnerEvent) {
        match ev {
            RunnerEvent::RunStarted { run_id, total_steps } => {
                self.setup.progress_total = total_steps;
                self.setup.active_run_id = Some(run_id.clone());
                self.setup.active_banner = format!("Running {} ({} steps)", run_id, total_steps);
                self.setup.push_log(format!("Run {} started ({} steps)", run_id, total_steps));
            }
            RunnerEvent::Status { message } => {
                self.setup.active_banner = message.clone();
                self.setup.push_log(message);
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
                self.setup.progress_step = step_index;
                self.setup.progress_total = total_steps;
                self.setup.live_stream_buf.clear();
                let tag = if is_warmup { " [WARMUP]" } else { "" };
                let msg = format!(
                    "[{}/{}] {} ({}) via {} -> {}{}",
                    step_index, total_steps, model_id, config_name, harness_name, prompt_title, tag
                );
                self.setup.active_banner = msg.clone();
                self.setup.push_log(msg);
            }
            RunnerEvent::StreamDelta { text } => {
                self.setup.append_stream(&text);
            }
            RunnerEvent::TrialCompleted { trial } => {
                self.setup.push_log(format!(
                    "  -> {:?} | {:.1} dec t/s | {:.0} pre t/s | TTFT {:.0}ms | VRAM {:.0} MiB",
                    trial.status,
                    trial.metrics.decode_tps,
                    trial.metrics.prefill_tps,
                    trial.metrics.ttft_ms,
                    trial.telemetry.total_vram_peak_mib
                ));
                if let Some(err) = &trial.error_message {
                    self.setup.push_log(format!("  !! ERROR: {}", err));
                }
            }
            RunnerEvent::RunFinished { run_id, status } => {
                self.setup.is_running = false;
                self.setup.active_banner = format!("Run {} finished ({})", run_id, status);
                self.setup.push_log(self.setup.active_banner.clone());
                self.setup.run_name = format!("gui-bench-{}", chrono::Local::now().format("%m%d-%H%M"));
                if !run_id.is_empty() {
                    self.selected_run_id = Some(run_id.clone());
                    self.select_run(run_id);
                }
            }
        }
    }

    fn drain_hardware(&mut self) {
        while let Ok(sample) = self.hw_rx.try_recv() {
            if self.live_hw_history.len() >= 120 {
                self.live_hw_history.pop_front();
            }
            self.live_hw_history.push_back(sample);
        }
    }

    /// Render the complete dashboard UI into `ctx` (public so headless functional tests can drive it).
    pub fn render_ui(&mut self, ctx: &egui::Context) {
        // Persistent top bar
        egui::TopBottomPanel::top("dash_top_bar")
            .frame(
                egui::Frame::none()
                    .fill(theme::BG_SIDEBAR)
                    .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(12.0, 8.0)),
            )
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("llm-bench")
                            .size(16.0)
                            .strong()
                            .color(theme::ACCENT_CYAN),
                    );
                    theme::badge(ui, "DASHBOARD", theme::ACCENT_BLUE);
                    ui.separator();

                    let selected_lbl = self
                        .selected_run_id
                        .as_deref()
                        .and_then(|rid| self.runs.iter().find(|r| r.run_id == rid))
                        .map(|r| {
                            if r.total_planned_jobs > 0 {
                                format!(
                                    "{} ({}/{})",
                                    r.run_id, r.recorded_jobs, r.total_planned_jobs
                                )
                            } else {
                                format!("{} ({} trials)", r.run_id, r.trial_count)
                            }
                        })
                        .unwrap_or_else(|| "No runs found".into());

                    let mut pick_run: Option<String> = None;
                    egui::ComboBox::from_id_salt("dash_run_selector")
                        .selected_text(selected_lbl)
                        .width(280.0)
                        .show_ui(ui, |ui| {
                            for r in &self.runs {
                                let lbl = if r.total_planned_jobs > 0 {
                                    format!(
                                        "{} — {}/{} jobs ({})",
                                        r.run_id, r.recorded_jobs, r.total_planned_jobs, r.status
                                    )
                                } else {
                                    format!("{} — {} trials ({})", r.run_id, r.trial_count, r.status)
                                };
                                let is_sel = self.selected_run_id.as_deref() == Some(&r.run_id);
                                if ui.selectable_label(is_sel, lbl).clicked() {
                                    pick_run = Some(r.run_id.clone());
                                }
                            }
                        });
                    if let Some(rid) = pick_run {
                        self.select_run(rid);
                    }

                    // Mini progress badge
                    if self.setup.is_running {
                        let txt = format!(
                            "RUNNING {}/{}",
                            self.setup.progress_step, self.setup.progress_total
                        );
                        theme::badge(ui, &txt, theme::ACCENT_CYAN);
                    } else if let Some(meta) = &self.snapshot.meta {
                        let done = self.snapshot.jobs.len();
                        let planned = (meta.total_planned_jobs as usize).max(done);
                        let is_done = planned > 0 && done >= planned;
                        let badge_text = if is_done {
                            format!("DONE {}/{}", done, planned)
                        } else {
                            format!("LIVE {}/{}", done, planned)
                        };
                        theme::badge(
                            ui,
                            &badge_text,
                            if is_done {
                                theme::ACCENT_GREEN
                            } else {
                                theme::ACCENT_AMBER
                            },
                        );
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if !self.snapshot.run_id.is_empty() && ui.button("Open Run Folder").clicked() {
                            if let Err(e) = open_in_file_manager(&self.snapshot.run_dir) {
                                self.status_banner = format!("Open folder failed: {}", e);
                            }
                        }
                        if ui.add_enabled(!self.is_syncing, egui::Button::new("Sync Now")).clicked() {
                            self.trigger_sync_and_reload(true);
                        }
                        if self.is_syncing {
                            ui.spinner();
                        }
                        ui.checkbox(
                            &mut self.auto_refresh,
                            format!("Auto ({}s)", self.refresh_secs),
                        );
                        ui.label(
                            RichText::new(&self.status_banner)
                                .small()
                                .color(theme::TEXT_MUTED),
                        );
                    });
                });
            });

        // Compact left navigation rail
        egui::SidePanel::left("dash_nav_rail")
            .resizable(false)
            .exact_width(168.0)
            .frame(
                egui::Frame::none()
                    .fill(theme::BG_SIDEBAR)
                    .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(10.0, 12.0)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("VIEWS").small().strong().color(theme::TEXT_MUTED));
                ui.add_space(6.0);
                for tab in DashboardTab::ALL {
                    let selected = self.active_tab == tab;
                    let fill = if selected {
                        egui::Color32::from_rgb(30, 58, 110)
                    } else {
                        egui::Color32::TRANSPARENT
                    };
                    let text_col = if selected {
                        egui::Color32::WHITE
                    } else {
                        theme::TEXT_MUTED
                    };
                    let btn = egui::Button::new(RichText::new(tab.label()).strong().color(text_col))
                        .fill(fill)
                        .stroke(if selected {
                            egui::Stroke::new(1.0_f32, theme::ACCENT_BLUE)
                        } else {
                            egui::Stroke::NONE
                        })
                        .min_size(egui::vec2(ui.available_width(), 32.0));
                    if ui.add(btn).clicked() {
                        self.active_tab = tab;
                    }
                    ui.add_space(2.0);
                }

                ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
                    ui.label(
                        RichText::new(format!("SQLite WAL · {}", self.env_snapshot.telemetry_backend))
                            .small()
                            .color(theme::TEXT_MUTED),
                    );
                    let dir_name = self
                        .data_dir
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("data");
                    ui.label(
                        RichText::new(format!("Store: {}", dir_name))
                            .small()
                            .color(theme::TEXT_MUTED),
                    );
                    ui.separator();
                    ui.label(
                        RichText::new("Dashboard & Runner\nGUI + CLI supported")
                            .small()
                            .color(theme::TEXT_MUTED),
                    );
                });
            });

        // Main content area
        egui::CentralPanel::default()
            .frame(
                egui::Frame::none()
                    .fill(theme::BG_CANVAS)
                    .inner_margin(egui::Margin::same(12.0)),
            )
            .show(ctx, |ui| match self.active_tab {
                DashboardTab::Overview => overview::show(self, ui),
                DashboardTab::Setup => setup::show(self, ui),
                DashboardTab::Tasks => tasks::show(self, ui),
                DashboardTab::Models => models::show(self, ui),
                DashboardTab::Analytics => analytics::show(self, ui),
                DashboardTab::Inspector => inspector::show(self, ui),
                DashboardTab::InstructionFollowing => if_eval::show(self, ui),
                DashboardTab::CodingAgents => coding::show(self, ui),
                DashboardTab::Compare => compare::show(self, ui),
                DashboardTab::Hardware => hardware::show(self, ui),
            });
    }
}

impl eframe::App for DashboardApp {
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.hw_poll_stop.store(true, Ordering::Relaxed);
        if self.setup.is_running {
            self.setup.cancel_flag.store(true, Ordering::Relaxed);
        }
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain_messages();
        self.drain_hardware();

        if self.auto_refresh
            && !self.is_syncing
            && self.last_poll.elapsed() >= Duration::from_secs(self.refresh_secs)
        {
            self.last_poll = Instant::now();
            let (progress_changed, log_changed) = self.detect_disk_changes();
            if progress_changed {
                self.trigger_sync_and_reload(true);
            } else if log_changed && !self.snapshot.run_id.is_empty() {
                self.trigger_sync_and_reload(false);
            }
        }

        if let Some(cap) = self.exit_after_frames {
            self.frames_rendered += 1;
            ctx.request_repaint();
            if self.frames_rendered >= cap {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        } else if self.setup.is_running {
            ctx.request_repaint_after(Duration::from_millis(120));
        } else {
            ctx.request_repaint_after(Duration::from_millis(500));
        }

        self.render_ui(ctx);
    }
}

pub fn launch_dashboard(
    rt: Arc<tokio::runtime::Runtime>,
    store: BenchmarkStore,
    monitor: Arc<HardwareMonitor>,
    cfg: DashboardConfig,
) -> Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1480.0, 940.0])
            .with_min_inner_size([1080.0, 680.0])
            .with_app_id("llm-bench-dashboard")
            .with_icon(Arc::new(theme::app_window_icon()))
            .with_title("LLM Bench Dashboard — Local LLM & Agentic Benchmark Suite"),
        ..Default::default()
    };

    eframe::run_native(
        "llm-bench-dashboard",
        options,
        Box::new(move |cc| {
            theme::install_unicode_fonts(&cc.egui_ctx);
            theme::apply_dashboard_theme(&cc.egui_ctx);
            Ok(Box::new(DashboardApp::new(rt, store, monitor, cfg)))
        }),
    )
    .map_err(|e| anyhow::anyhow!("eframe dashboard launch failed: {}", e))?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bench_core::{
        CodingVerificationRecord, GpuSnapshot, IfCheckDetail, IfEvalSummaryRecord,
        IncompatibleModelRecord, SuiteJobRecord, SuiteRunMeta, TrialIndexRow,
    };

    fn sample_env() -> HardwareEnvironment {
        HardwareEnvironment {
            os_name: "Linux".into(),
            os_version: "6.8".into(),
            kernel_version: "6.8.0".into(),
            arch: "x86_64".into(),
            cpu_brand: "Test CPU".into(),
            cpu_cores_logical: 16,
            ram_total_mib: 65536.0,
            gpus: Vec::new(),
            telemetry_backend: "nvml".into(),
        }
    }

    fn sample_telemetry() -> TelemetrySample {
        TelemetrySample {
            timestamp_ms: 1000,
            elapsed_ms: 1000.0,
            cpu_util_pct: 22.5,
            ram_used_mib: 18000.0,
            ram_total_mib: 65536.0,
            swap_used_mib: 0.0,
            gpus: vec![
                GpuSnapshot {
                    index: 0,
                    uuid: None,
                    pci_bus_id: None,
                    name: "GPU Zero".into(),
                    vendor: "NVIDIA".into(),
                    vram_used_mib: 120.0,
                    vram_total_mib: 16384.0,
                    gpu_util_pct: 0.0,
                    mem_util_pct: 0.0,
                    power_watts: Some(12.0),
                    temp_celsius: Some(40.0),
                    gpu_clock_mhz: Some(210),
                    mem_clock_mhz: None,
                },
                GpuSnapshot {
                    index: 1,
                    uuid: None,
                    pci_bus_id: None,
                    name: "NVIDIA GeForce RTX 3090".into(),
                    vendor: "NVIDIA".into(),
                    vram_used_mib: 19200.0,
                    vram_total_mib: 24576.0,
                    gpu_util_pct: 94.0,
                    mem_util_pct: 88.0,
                    power_watts: Some(245.0),
                    temp_celsius: Some(64.0),
                    gpu_clock_mhz: Some(1710),
                    mem_clock_mhz: None,
                },
            ],
        }
    }

    fn sample_snapshot() -> DashboardRunData {
        DashboardRunData {
            run_id: "rtx3090-test".into(),
            run_dir: PathBuf::from("/tmp/nonexistent-llm-bench-test"),
            run_row: None,
            run_env: bench_core::RunEnvDetails {
                node_version: "v24.0.0".into(),
                gpu_power_limit_w: "250.00".into(),
                project_timeout_secs: Some(540),
                cooldown_ms: Some(5000),
                ..Default::default()
            },
            meta: Some(SuiteRunMeta {
                run_id: "rtx3090-test".into(),
                total_planned_jobs: 10,
                created_at: "2026-12-15T00:00:00Z".into(),
                updated_at: "2026-12-15T02:00:00Z".into(),
                target_gpu_name: "NVIDIA GeForce RTX 3090".into(),
                llama_server_version: "build-13026".into(),
                ollama_version: "0.40.14".into(),
                catalog: Vec::new(),
                incompatible: vec![IncompatibleModelRecord {
                    folder_or_name: "partial-shard".into(),
                    reason: "Missing shard 2".into(),
                    detected_files: "shard1.gguf".into(),
                    remediation: "Download shard 2".into(),
                }],
                synced_at: "2026-12-15T02:00:00Z".into(),
            }),
            jobs: vec![
                SuiteJobRecord {
                    run_id: "rtx3090-test".into(),
                    job_key: "qwen-default|llamacpp|if_eval".into(),
                    model_slug: "qwen-default".into(),
                    display_name: "Qwen Default".into(),
                    sort_order: 1,
                    engine: "llamacpp".into(),
                    suite: "if_eval".into(),
                    status: "succeeded".into(),
                    wall_s: 30.0,
                    decode_tps: 50.0,
                    prefill_tps: 2000.0,
                    ttft_ms: 80.0,
                    cold_load_ms: 4000.0,
                    peak_vram_mib: 12000.0,
                    tok_per_joule: Some(0.35),
                    non_sel_vram_delta: Some(0.0),
                    trials_succeeded: 30,
                    trials_attempted: 30,
                    ..Default::default()
                },
                SuiteJobRecord {
                    run_id: "rtx3090-test".into(),
                    job_key: "qwen-custom|llamacpp|if_eval".into(),
                    model_slug: "qwen-custom".into(),
                    display_name: "Qwen Custom".into(),
                    sort_order: 2,
                    engine: "llamacpp".into(),
                    suite: "if_eval".into(),
                    status: "succeeded".into(),
                    wall_s: 20.0,
                    decode_tps: 100.0,
                    prefill_tps: 2200.0,
                    ttft_ms: 70.0,
                    cold_load_ms: 4200.0,
                    peak_vram_mib: 12500.0,
                    tok_per_joule: Some(0.55),
                    non_sel_vram_delta: Some(0.0),
                    trials_succeeded: 30,
                    trials_attempted: 30,
                    ..Default::default()
                },
                SuiteJobRecord {
                    run_id: "rtx3090-test".into(),
                    job_key: "qwen-default|ollama|if_eval".into(),
                    model_slug: "qwen-default".into(),
                    display_name: "Qwen Default".into(),
                    sort_order: 1,
                    engine: "ollama".into(),
                    suite: "if_eval".into(),
                    status: "succeeded".into(),
                    wall_s: 35.0,
                    decode_tps: 45.0,
                    peak_vram_mib: 11800.0,
                    ..Default::default()
                },
            ],
            coding: vec![CodingVerificationRecord {
                run_id: "rtx3090-test".into(),
                job_key: "qwen-default|llamacpp|circuit".into(),
                harness: "opencode".into(),
                model_slug: "qwen-default".into(),
                sort_order: 1,
                engine: "llamacpp".into(),
                suite: "circuit".into(),
                status: "succeeded".into(),
                wall_s: 120.0,
                decode_tps: 49.0,
                file_count: 2,
                has_html: true,
                js_syntax_ok: Some(true),
                verify_script_ok: Some(true),
                verify_summary: "2 files | HTML_OK | JS_OK | VERIFY_PASS".into(),
                rel_workspace: "models/qwen-default/llamacpp/rtx3090/opencode/circuit/workspace".into(),
                files: vec!["index.html".into(), "verify.js".into()],
                ..Default::default()
            }],
            if_summaries: vec![
                IfEvalSummaryRecord {
                    run_id: "rtx3090-test".into(),
                    model_slug: "qwen-default".into(),
                    engine: "llamacpp".into(),
                    total_passed: 28,
                    total_prompts: 30,
                    en_passed: 18,
                    en_total: 20,
                    vi_passed: 10,
                    vi_total: 10,
                    pass_rate_pct: 93.3,
                    thinking_exhausted_count: 1,
                    finished_only_passed: 28,
                    finished_only_total: 29,
                    decode_tps: 50.0,
                    ..Default::default()
                },
                IfEvalSummaryRecord {
                    run_id: "rtx3090-test".into(),
                    model_slug: "qwen-custom".into(),
                    engine: "llamacpp".into(),
                    total_passed: 29,
                    total_prompts: 30,
                    en_passed: 19,
                    en_total: 20,
                    vi_passed: 10,
                    vi_total: 10,
                    pass_rate_pct: 96.7,
                    thinking_exhausted_count: 0,
                    finished_only_passed: 29,
                    finished_only_total: 30,
                    decode_tps: 100.0,
                    ..Default::default()
                },
            ],
            trial_index: vec![TrialIndexRow {
                id: "t-1".into(),
                engine: "llamacpp".into(),
                model_id: "qwen-default".into(),
                harness_name: "direct".into(),
                prompt_id: "if_vi_01".into(),
                status: "succeeded".into(),
                started_at: "2026-12-15T00:05:00Z".into(),
                decode_tps: 50.0,
                ..Default::default()
            }],
            model_paths: std::collections::BTreeMap::from([
                (
                    "qwen-default".into(),
                    bench_core::ModelPathInfo {
                        primary_path: "/ollama/qwen:default".into(),
                        is_ollama_only: true,
                        source_kind: "ollama_existing".into(),
                        ..Default::default()
                    },
                ),
                (
                    "qwen-custom".into(),
                    bench_core::ModelPathInfo {
                        primary_path: "/models/gguf/qwen-custom.gguf".into(),
                        is_ollama_only: false,
                        source_kind: "local_gguf".into(),
                        mmproj_path: Some("/models/gguf/mmproj.gguf".into()),
                        draft_path: Some("/models/gguf/draft.gguf".into()),
                        rel_path: Some("qwen-custom.gguf".into()),
                    },
                ),
            ]),
            run_configs: std::collections::BTreeMap::from([(
                ("qwen-custom".into(), "llamacpp".into()),
                bench_core::ModelRunConfig {
                    model_slug: "qwen-custom".into(),
                    engine: "llamacpp".into(),
                    recorded_model_id: "qwen-custom".into(),
                    config_name: "rtx3090".into(),
                    harnesses: vec!["direct".into(), "opencode".into()],
                    trial_count: 5,
                    succeeded_count: 5,
                    recipe_variant_count: 2,
                    observed_ctx_sizes: vec![32768, 49152],
                    recipe: Some(bench_core::EngineRecipe::LlamaCpp(
                        bench_core::LlamaCppRecipe {
                            model_source: "/models/gguf/qwen-custom.gguf".into(),
                            ctx_size: 49152,
                            cache_type_k: Some("q8_0".into()),
                            cache_type_v: Some("q8_0".into()),
                            extra_args: vec!["--spec-type".into(), "draft-mtp".into()],
                            ..Default::default()
                        },
                    )),
                    gpu_config: Some(bench_core::GpuRunConfig {
                        profile_name: "rtx3090".into(),
                        mode: bench_core::GpuSelectionMode::Single,
                        gpu_indices: vec![1],
                        ..Default::default()
                    }),
                    recipe_json: "{\"type\":\"llama_cpp\",\"ctx_size\":49152}".into(),
                    gpu_config_json: "{\"profile_name\":\"rtx3090\"}".into(),
                    config_toml_rel: None,
                },
            )]),
            log_tail: vec!["INFO started".into(), "OK succeeded".into(), "WARN minor".into()],
            annotations: std::collections::BTreeMap::from([(
                "run".into(),
                bench_core::ResultAnnotation {
                    run_id: "rtx3090-test".into(),
                    target_key: "run".into(),
                    target_kind: "run".into(),
                    stars: 4,
                    note: "Clean baseline run".into(),
                    tags: "baseline".into(),
                    updated_at: "2026-12-15T02:00:00Z".into(),
                },
            )]),
            loaded_at_utc: "02:00:00 UTC".into(),
        }
    }

    #[test]
    fn test_headless_render_all_tabs_empty_and_populated() {
        let ctx = egui::Context::default();
        theme::apply_dashboard_theme(&ctx);
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1440.0, 900.0),
            )),
            ..Default::default()
        };

        // 1. Empty snapshot across all 10 tabs
        assert_eq!(DashboardTab::ALL.len(), 10);
        let mut empty_app = DashboardApp::from_snapshot_for_test(
            Vec::new(),
            DashboardRunData::default(),
            sample_env(),
            Vec::new(),
        );
        for tab in DashboardTab::ALL {
            empty_app.active_tab = tab;
            let _ = ctx.run(raw_input.clone(), |ctx| empty_app.render_ui(ctx));
        }

        // 2. Populated snapshot across all 6 tabs & sub-states
        let runs = vec![RunListEntry {
            run_id: "rtx3090-test".into(),
            name: "RTX 3090 Test".into(),
            status: "running".into(),
            recorded_jobs: 3,
            total_planned_jobs: 10,
            trial_count: 1,
            ..Default::default()
        }];
        let mut app = DashboardApp::from_snapshot_for_test(
            runs,
            sample_snapshot(),
            sample_env(),
            vec![sample_telemetry()],
        );
        app.if_selected_key = Some(("qwen-default".into(), "llamacpp".into()));
        app.if_items = vec![IfEvalItemRecord {
            run_id: "rtx3090-test".into(),
            model_slug: "qwen-default".into(),
            engine: "llamacpp".into(),
            prompt_id: "if_vi_01".into(),
            title: "VI-01: Tiếng Việt kiểm thử".into(),
            language: "vi".into(),
            passed: true,
            summary: "PASS".into(),
            checks: vec![IfCheckDetail {
                name: "word_count".into(),
                ok: true,
                detail: "ok".into(),
            }],
            completion_tokens: 40,
            response_chars: 110,
            ..Default::default()
        }];
        app.cod_selected_key = Some(("qwen-default|llamacpp|circuit".into(), "opencode".into()));
        app.hw_selected_trial_id = Some("t-1".into());
        app.hw_replay_samples = vec![sample_telemetry()];
        app.setup.preset_suites.push(crate::presets::SuitePreset {
            id: "saved:demo".into(),
            label: "Saved: Demo (1 prompts)".into(),
            category: "saved".into(),
            source_label: "SQLite saved".into(),
            source_path: None,
            suite: bench_core::starter_agentic_suite("demo", "Demo Agentic"),
            is_vision_template: false,
            missing_env_hint: None,
        });
        app.save_result_annotation("trial/t-1", "trial", 5, "Great Vietnamese!", "keeper");

        for tab in DashboardTab::ALL {
            app.active_tab = tab;
            let out = ctx.run(raw_input.clone(), |ctx| app.render_ui(ctx));
            assert!(!out.shapes.is_empty(), "Tab {:?} should emit shapes", tab);
        }

        // Exercise Setup tab in active-running state + power limit controls + window icon
        app.power_limits = vec![
            GpuPowerLimits {
                index: 0,
                name: "Locked Laptop GPU".into(),
                default_limit_w: Some(80.0),
                supported: false,
                ..Default::default()
            },
            GpuPowerLimits {
                index: 1,
                name: "NVIDIA GeForce RTX 3090".into(),
                current_limit_w: Some(250.0),
                default_limit_w: Some(350.0),
                min_limit_w: Some(100.0),
                max_limit_w: Some(400.0),
                supported: true,
                ..Default::default()
            },
        ];
        app.setup.is_running = true;
        app.setup.progress_step = 1;
        app.setup.progress_total = 3;
        app.setup.push_log("[1/3] running trial".into());
        app.setup.append_stream("token stream ");
        app.active_tab = DashboardTab::Setup;
        let _ = ctx.run(raw_input.clone(), |ctx| app.render_ui(ctx));
        let icon = theme::app_window_icon();
        assert_eq!(icon.width, 64);
        assert_eq!(icon.rgba.len(), 64 * 64 * 4);

        // Exercise all 4 Models detail sub-tabs
        app.open_model_config("qwen-custom".into(), Some("llamacpp".into()));
        for sub in [
            ModelDetailTab::RunConfig,
            ModelDetailTab::Paths,
            ModelDetailTab::RawConfig,
            ModelDetailTab::SuiteRuns,
        ] {
            app.mod_detail_tab = sub;
            let _ = ctx.run(raw_input.clone(), |ctx| app.render_ui(ctx));
        }

        // Also toggle Compare mode and Analytics scatter mode
        app.active_tab = DashboardTab::Compare;
        app.cmp_mode = CompareMode::LlamaCppVsOllama;
        let _ = ctx.run(raw_input.clone(), |ctx| app.render_ui(ctx));

        app.active_tab = DashboardTab::Analytics;
        app.an_scatter_y = ScatterYAxis::PeakVramGib;
        let _ = ctx.run(raw_input, |ctx| app.render_ui(ctx));
    }

    #[test]
    fn test_ab_pairing_and_sort_math() {
        let snap = sample_snapshot();
        let dc = compare::build_default_vs_custom_pairs(&snap, "llamacpp", "if_eval");
        assert_eq!(dc.len(), 1);
        assert_eq!(dc[0].label, "qwen");
        assert!((dc[0].decode_delta_pct().unwrap() - 100.0).abs() < 0.01);
        assert!((dc[0].vram_delta_mib().unwrap() - 500.0).abs() < 0.01);
        assert_eq!(dc[0].if_delta(), Some(1));
        assert_eq!(dc[0].coding_ok_a, 1);

        let eng = compare::build_engine_ab_pairs(&snap, "if_eval");
        assert_eq!(eng.len(), 1);
        assert_eq!(eng[0].label, "qwen-default");
        assert!((eng[0].decode_delta_pct().unwrap() + 10.0).abs() < 0.01);

        let mut refs: Vec<&SuiteJobRecord> = snap.jobs.iter().collect();
        analytics::sort_jobs(&mut refs, AnalyticsSortCol::Decode, true);
        assert_eq!(refs[0].model_slug, "qwen-custom");
        assert_eq!(refs[2].engine, "ollama");
    }

    /// Live end-to-end GUI functional test driven entirely by environment variables
    /// (zero hardcoded paths). Exercises `DashboardApp::new`, Tasks Studio CRUD,
    /// Run Setup GGUF builder (llama.cpp + Ollama ephemeral import), multi-select
    /// suite checklist, `start_gui_benchmark()`, live `render_ui` loop, all 10 tabs,
    /// Inspector 8 sub-views, Models 4 sub-views, Hardware replay, and annotation persistence.
    ///
    /// Example:
    ///   LLM_BENCH_DATA_DIR=$PWD/benchmark-outputs \
    ///   LLM_BENCH_GUI_E2E_GGUF=/path/to/model.gguf \
    ///   LLM_BENCH_GUI_E2E_MMPROJ=/path/to/mmproj.gguf \
    ///   LLM_BENCH_GUI_E2E_LABEL=ornith-1.5-9b-uncensored-q8 \
    ///   LLM_BENCH_GUI_E2E_RUN_ID=ornith-1.5-9b-gui-test \
    ///   LLM_BENCH_GUI_E2E_GPU_INDEX=1 \
    ///   cargo test -p bench-app --lib -- --ignored --nocapture test_live_gui_gguf_e2e
    #[test]
    #[ignore = "Requires live GPU, llama-server/ollama, and LLM_BENCH_GUI_E2E_GGUF env var"]
    fn test_live_gui_gguf_e2e() {
        let gguf = std::env::var("LLM_BENCH_GUI_E2E_GGUF")
            .expect("set LLM_BENCH_GUI_E2E_GGUF to run live GUI E2E test");
        assert!(Path::new(&gguf).is_file(), "GGUF not found: {}", gguf);
        let mmproj = std::env::var("LLM_BENCH_GUI_E2E_MMPROJ").unwrap_or_default();
        if !mmproj.is_empty() {
            assert!(Path::new(&mmproj).is_file(), "mmproj not found: {}", mmproj);
        }
        let label = std::env::var("LLM_BENCH_GUI_E2E_LABEL").unwrap_or_else(|_| "gui-e2e-model".into());
        let run_id = std::env::var("LLM_BENCH_GUI_E2E_RUN_ID")
            .unwrap_or_else(|_| format!("gui-e2e-{}", chrono::Local::now().format("%Y%m%d-%H%M%S")));
        let gpu_idx: u32 = std::env::var("LLM_BENCH_GUI_E2E_GPU_INDEX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1);
        let engines_raw = std::env::var("LLM_BENCH_GUI_E2E_ENGINES")
            .unwrap_or_else(|_| "llamacpp,ollama".into());
        let engines: Vec<String> = engines_raw
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        let suites_raw = std::env::var("LLM_BENCH_GUI_E2E_SUITES").unwrap_or_else(|_| {
            "file:rtx3090_text_long.toml,file:rtx3090_vision.toml.template".into()
        });
        let suite_ids: Vec<String> = suites_raw
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let ctx_size: u32 = std::env::var("LLM_BENCH_GUI_E2E_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32768);
        let max_tokens: u32 = std::env::var("LLM_BENCH_GUI_E2E_MAX_TOKENS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(2048);

        let data_dir = bench_core::resolve_dashboard_data_dir(
            std::env::var_os("LLM_BENCH_DATA_DIR")
                .map(PathBuf::from)
                .as_deref(),
        );
        println!("[GUI-E2E] data_dir = {}", data_dir.display());
        let store = BenchmarkStore::open(data_dir.join("benchmarks.db")).expect("open store");
        let monitor = Arc::new(HardwareMonitor::new());
        let rt = Arc::new(tokio::runtime::Runtime::new().expect("tokio rt"));

        let cfg = DashboardConfig {
            data_dir: data_dir.clone(),
            ollama_url: "http://127.0.0.1:11434".into(),
            initial_run_id: None,
            refresh_secs: 60,
            exit_after_frames: None,
        };
        let mut app = DashboardApp::new(rt, store.clone(), monitor, cfg);
        let ctx = egui::Context::default();
        theme::install_unicode_fonts(&ctx);
        theme::apply_dashboard_theme(&ctx);
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1480.0, 940.0),
            )),
            ..Default::default()
        };

        // 1. Wait briefly for initial async snapshot, power limits, and Ollama discovery
        let t_init = Instant::now();
        while t_init.elapsed() < Duration::from_secs(15) {
            app.drain_messages();
            app.drain_hardware();
            let _ = ctx.run(raw_input.clone(), |ctx| app.render_ui(ctx));
            if !app.is_syncing && !app.power_limits.is_empty() && !app.setup.discovery_busy {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        println!(
            "[GUI-E2E] init complete: {} runs, {} presets, {} power_limits, {} ollama models",
            app.runs.len(),
            app.setup.preset_suites.len(),
            app.power_limits.len(),
            app.setup.discovered_models.len()
        );
        for pl in &app.power_limits {
            println!(
                "  GPU {}: {} (cur={:?}W, def={:?}W, supported={})",
                pl.index, pl.name, pl.current_limit_w, pl.default_limit_w, pl.supported
            );
        }

        // 2. Functional-test Tasks Studio CRUD + annotation + TOML/JSONL export
        let mut tmp_suite = bench_core::starter_agentic_suite("_e2e_tmp_suite", "E2E Temp Suite");
        tmp_suite.prompts[0].rating = 4;
        tmp_suite.prompts[0].notes = "Temp annotation check".into();
        tmp_suite.prompts[0].tags = vec!["e2e".into(), "agentic".into()];
        let saved_sid = app
            .save_prompt_suite(tmp_suite.clone(), None)
            .expect("save temp suite");
        assert!(
            app.setup
                .preset_suites
                .iter()
                .any(|p| p.id == format!("saved:{}", saved_sid)),
            "saved suite missing from preset_suites"
        );
        app.tasks.load_draft_new(tmp_suite);
        let exp_toml = std::env::temp_dir().join("llm_bench_e2e_tmp.toml");
        let exp_jsonl = std::env::temp_dir().join("llm_bench_e2e_tmp.jsonl");
        app.tasks.export_current_toml(&exp_toml);
        app.tasks.export_current_jsonl(&exp_jsonl);
        assert!(exp_toml.is_file() && exp_jsonl.is_file(), "export files missing");
        app.active_tab = DashboardTab::Tasks;
        let _ = ctx.run(raw_input.clone(), |ctx| app.render_ui(ctx));
        app.delete_prompt_suite(&saved_sid);
        let _ = std::fs::remove_file(&exp_toml);
        let _ = std::fs::remove_file(&exp_jsonl);
        println!("[GUI-E2E] Tasks Studio CRUD + export + delete OK");

        // 3. Configure Run Setup using the exact GUI builder path
        app.active_tab = DashboardTab::Setup;
        app.setup.selected_ollama_models.clear();
        app.setup.selected_ollama_as_llama.clear();
        app.setup.selected_saved_ids.clear();
        app.setup.run_name = format!("GUI E2E: {}", label);
        app.setup.run_id_override = run_id.clone();
        app.setup.resume = true;
        app.setup.retry_failed = false;
        app.setup.iterations = 1;
        app.setup.warmup_runs = 0;
        app.setup.cooldown_ms = 2000;
        app.setup.temperature = 0.6;
        app.setup.top_p = 0.95;
        app.setup.max_tokens = max_tokens;
        app.setup.llama_ctx = ctx_size;
        app.setup.llama_ngl = 99;
        app.setup.llama_fa = "on".into();
        app.setup.llama_ctk = "f16".into();
        app.setup.llama_ctv = "f16".into();
        app.setup.ollama_isolated = true;
        app.setup.ollama_flush = true;
        app.setup.draft_label = label.clone();
        app.setup.draft_config_name = "default".into();
        app.setup.draft_gguf_path = gguf.clone();
        app.setup.draft_mmproj_path = mmproj.clone();
        app.setup.draft_spec_path.clear();
        app.setup.draft_vision = !mmproj.is_empty();
        app.setup.draft_delete_after_import = true;

        for eng in &engines {
            app.setup.draft_engine = match eng.as_str() {
                "llamacpp" => DraftEngineChoice::LlamaCpp,
                "ollama" => DraftEngineChoice::OllamaImport,
                other => panic!("unsupported engine '{}'", other),
            };
            let target = app.setup.build_draft_target().expect("build draft target");
            app.save_custom_target(target);
            println!("[GUI-E2E] saved target: {}", app.setup.feedback);
        }

        // Select ONLY the requested single GPU
        let gpu_profile = app
            .setup
            .available_gpu_profiles
            .iter()
            .find(|p| p.mode == bench_core::GpuSelectionMode::Single && p.gpu_indices == vec![gpu_idx])
            .cloned()
            .unwrap_or_else(|| panic!("No single-GPU profile for index {}", gpu_idx));
        app.setup.selected_gpu_profiles.clear();
        app.setup.selected_gpu_profiles.insert(gpu_profile.profile_name.clone());
        app.setup.custom_gpu_spec.clear();
        println!("[GUI-E2E] selected GPU profile: {}", gpu_profile.profile_name);

        // Multi-select requested preset suites
        app.setup.task_mode = setup::TaskSourceMode::Preset;
        app.setup.selected_preset_ids.clear();
        for sid in &suite_ids {
            let p = app
                .setup
                .preset_suites
                .iter()
                .find(|p| &p.id == sid)
                .unwrap_or_else(|| panic!("Preset suite '{}' not found", sid));
            assert!(
                !p.is_vision_template || p.missing_env_hint.is_none(),
                "Vision preset '{}' missing VISION_IMAGE_DIR",
                sid
            );
            app.setup.selected_preset_ids.insert(sid.clone());
        }
        app.setup.selected_harnesses.clear();
        app.setup.selected_harnesses.insert("direct".into());

        let (m_n, g_n, h_n, p_n, total_steps) = app.setup.matrix_counts();
        println!(
            "[GUI-E2E] matrix: {} model x {} GPU x {} harness x {} prompt = {} steps",
            m_n, g_n, h_n, p_n, total_steps
        );
        assert_eq!(m_n, engines.len());
        assert_eq!(g_n, 1);
        assert!(total_steps > 0);
        let _ = ctx.run(raw_input.clone(), |ctx| app.render_ui(ctx));

        // 4. Launch directly via `start_gui_benchmark()` and render live frames
        app.start_gui_benchmark();
        assert!(
            app.setup.is_running,
            "start_gui_benchmark did not start: {}",
            app.setup.feedback
        );
        let mut printed_logs = 0usize;
        let t_run = Instant::now();
        let timeout = Duration::from_secs(45 * 60);
        while app.setup.is_running {
            assert!(t_run.elapsed() < timeout, "GUI E2E run timed out after 45m");
            app.drain_messages();
            app.drain_hardware();
            while printed_logs < app.setup.event_log.len() {
                if let Some(line) = app.setup.event_log.get(printed_logs) {
                    println!("[{:>6.1}s] {}", t_run.elapsed().as_secs_f64(), line);
                }
                printed_logs += 1;
            }
            let _ = ctx.run(raw_input.clone(), |ctx| app.render_ui(ctx));
            std::thread::sleep(Duration::from_millis(250));
        }
        // Flush any remaining logs
        app.drain_messages();
        while printed_logs < app.setup.event_log.len() {
            if let Some(line) = app.setup.event_log.get(printed_logs) {
                println!("[{:>6.1}s] {}", t_run.elapsed().as_secs_f64(), line);
            }
            printed_logs += 1;
        }
        println!("[GUI-E2E] benchmark finished: {}", app.setup.active_banner);

        // 5. Wait for automatic SnapshotLoaded of the new run
        let t_snap = Instant::now();
        while t_snap.elapsed() < Duration::from_secs(30) {
            app.drain_messages();
            let _ = ctx.run(raw_input.clone(), |ctx| app.render_ui(ctx));
            if app.snapshot.run_id == run_id && !app.is_syncing {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        assert_eq!(app.snapshot.run_id, run_id, "auto-selected run mismatch");
        println!(
            "[GUI-E2E] snapshot loaded: jobs={}, trials={}, model_paths={}, run_configs={}",
            app.snapshot.jobs.len(),
            app.snapshot.trial_index.len(),
            app.snapshot.model_paths.len(),
            app.snapshot.run_configs.len()
        );
        for j in &app.snapshot.jobs {
            println!(
                "  JOB {} | {} | {} | status={} | dec={:.1} t/s | pre={:.0} t/s | ttft={:.0} ms | vram={:.0} MiB | non_sel_d={:?} | {}/{}",
                j.model_slug, j.engine, j.suite, j.status, j.decode_tps, j.prefill_tps,
                j.ttft_ms, j.peak_vram_mib, j.non_sel_vram_delta, j.trials_succeeded, j.trials_attempted
            );
        }
        assert_eq!(app.snapshot.trial_index.len(), total_steps);

        // 6. Exercise all 10 tabs, Inspector 8 file sub-tabs, Models 4 sub-tabs, and annotation persistence
        for tab in DashboardTab::ALL {
            app.active_tab = tab;
            let out = ctx.run(raw_input.clone(), |ctx| app.render_ui(ctx));
            assert!(!out.shapes.is_empty(), "Tab {:?} rendered empty", tab);
        }
        app.active_tab = DashboardTab::Inspector;
        for ftab in inspector::InspectorFileTab::ALL {
            app.inspector.active_file_tab = ftab;
            app.inspector.invalidate_file_cache();
            let _ = ctx.run(raw_input.clone(), |ctx| app.render_ui(ctx));
        }
        app.open_model_config(label.clone(), Some("llamacpp".into()));
        for mtab in [
            ModelDetailTab::RunConfig,
            ModelDetailTab::Paths,
            ModelDetailTab::RawConfig,
            ModelDetailTab::SuiteRuns,
        ] {
            app.mod_detail_tab = mtab;
            let _ = ctx.run(raw_input.clone(), |ctx| app.render_ui(ctx));
        }
        app.save_result_annotation("run", "run", 5, "GUI E2E verified", "e2e");
        assert_eq!(store.list_result_annotations(&run_id, Some(5)).unwrap().len(), 1);
        app.save_result_annotation("run", "run", 0, "", "");
        assert_eq!(store.list_result_annotations(&run_id, None).unwrap().len(), 0);
        println!("[GUI-E2E] all 10 tabs + Inspector 8 sub-views + Models 4 sub-views + annotation roundtrip OK");

        app.hw_poll_stop.store(true, Ordering::Relaxed);
    }
}
