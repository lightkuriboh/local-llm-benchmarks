pub mod analytics;
pub mod coding;
pub mod compare;
pub mod hardware;
pub mod if_eval;
pub mod models;
pub mod overview;
pub mod theme;

use analytics::{AnalyticsMetric, AnalyticsSortCol, ScatterYAxis};
use anyhow::Result;
use bench_core::{
    file_fingerprint, open_in_file_manager, sync_all_runs_in_data_dir, sync_run_dir_to_store,
    BenchmarkStore, DashboardRunData, HardwareEnvironment, IfEvalItemRecord, RunListEntry,
    TelemetrySample,
};
use bench_telemetry::HardwareMonitor;
use coding::CodingVerifyFilter;
use compare::CompareMode;
use eframe::egui::{self, RichText};
use if_eval::{IfLangFilter, IfSortCol, IfVerdictFilter};
use models::{ModelDetailTab, ModelSourceFilter, RawConfigKind};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
pub struct DashboardConfig {
    pub data_dir: PathBuf,
    pub initial_run_id: Option<String>,
    pub refresh_secs: u64,
    /// Optional deterministic frame cap for automated headless/live smoke testing.
    pub exit_after_frames: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DashboardTab {
    #[default]
    Overview,
    Models,
    Analytics,
    InstructionFollowing,
    CodingAgents,
    Compare,
    Hardware,
}

impl DashboardTab {
    pub const ALL: [Self; 7] = [
        Self::Overview,
        Self::Models,
        Self::Analytics,
        Self::InstructionFollowing,
        Self::CodingAgents,
        Self::Compare,
        Self::Hardware,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Overview => "Overview",
            Self::Models => "Models",
            Self::Analytics => "Analytics",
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
}

pub struct DashboardApp {
    rt: Option<Arc<tokio::runtime::Runtime>>,
    store: Option<BenchmarkStore>,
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
    pub an_filter_tier: String,
    pub an_filter_status: String,
    pub an_search: String,
    pub an_metric: AnalyticsMetric,
    pub an_scatter_y: ScatterYAxis,
    pub an_sort_col: AnalyticsSortCol,
    pub an_sort_desc: bool,

    // Instruction-following state
    pub if_filter_engine: String,
    pub if_filter_tier: String,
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
    pub mod_filter_tier: String,
    pub mod_filter_source: ModelSourceFilter,
    pub mod_search: String,
    pub mod_selected_slug: Option<String>,
    pub mod_selected_engine: Option<String>,
    pub mod_detail_tab: ModelDetailTab,
    pub mod_raw_kind: RawConfigKind,
    pub mod_raw_cache_key: Option<(String, String, RawConfigKind)>,
    pub mod_raw_cache_content: String,

    // Hardware replay state
    pub hw_trial_search: String,
    pub hw_selected_trial_id: Option<String>,
    pub hw_replay_samples: Vec<TelemetrySample>,
    pub hw_replay_loading: bool,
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

        let (bg_tx, bg_rx) = mpsc::unbounded_channel();
        let mut app = Self::base_state(
            cfg,
            env_snapshot,
            live_hw_history,
            bg_tx,
            bg_rx,
            hw_rx,
            hw_poll_stop,
        );
        app.rt = Some(rt);
        app.store = Some(store);
        app.trigger_sync_and_reload(true);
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
            initial_run_id: if snapshot.run_id.is_empty() {
                None
            } else {
                Some(snapshot.run_id.clone())
            },
            refresh_secs: 60,
            exit_after_frames: None,
        };
        let mut app = Self::base_state(
            cfg,
            env_snapshot,
            live_samples.into_iter().collect(),
            bg_tx,
            bg_rx,
            hw_rx,
            Arc::new(AtomicBool::new(true)),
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

    fn base_state(
        cfg: DashboardConfig,
        env_snapshot: HardwareEnvironment,
        live_hw_history: VecDeque<TelemetrySample>,
        bg_tx: mpsc::UnboundedSender<BgMessage>,
        bg_rx: mpsc::UnboundedReceiver<BgMessage>,
        hw_rx: mpsc::UnboundedReceiver<TelemetrySample>,
        hw_poll_stop: Arc<AtomicBool>,
    ) -> Self {
        Self {
            rt: None,
            store: None,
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
            an_filter_tier: "all".into(),
            an_filter_status: "all".into(),
            an_search: String::new(),
            an_metric: AnalyticsMetric::DecodeTps,
            an_scatter_y: ScatterYAxis::IfScore,
            an_sort_col: AnalyticsSortCol::Decode,
            an_sort_desc: true,
            if_filter_engine: "all".into(),
            if_filter_tier: "all".into(),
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
            mod_filter_tier: "all".into(),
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
                    if let Some(meta) = &self.snapshot.meta {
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
                        RichText::new("Read-only monitor\nTrigger runs via CLI")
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
                DashboardTab::Models => models::show(self, ui),
                DashboardTab::Analytics => analytics::show(self, ui),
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
            .with_title("llm-bench — Benchmark Monitoring Dashboard"),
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
                    tier: "tier2_default".into(),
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
                    tier: "tier2_custom".into(),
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
                    tier: "tier2_default".into(),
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
                tier: "tier2_default".into(),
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
                    tier: "tier2_default".into(),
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
                    tier: "tier2_custom".into(),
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

        // 1. Empty snapshot across all 6 tabs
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

        for tab in DashboardTab::ALL {
            app.active_tab = tab;
            let out = ctx.run(raw_input.clone(), |ctx| app.render_ui(ctx));
            assert!(!out.shapes.is_empty(), "Tab {:?} should emit shapes", tab);
        }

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
}
