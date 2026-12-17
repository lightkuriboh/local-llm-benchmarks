use crate::dashboard::setup::FilePickTarget;
use crate::dashboard::theme::{
    self, ACCENT_AMBER, ACCENT_BLUE, ACCENT_GREEN, ACCENT_PURPLE, ACCENT_SLATE, TEXT_MUTED,
};
use crate::dashboard::DashboardApp;
use bench_core::{
    canonical_annotation_key, open_in_file_manager, read_text_file_capped, resolve_result_dir,
    TrialIndexRow,
};
use eframe::egui::{self, RichText};
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

const PREVIEW_CAP_BYTES: usize = 256 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InspectorFileTab {
    #[default]
    Response,
    Prompt,
    Workspace,
    Metadata,
    Telemetry,
    HarnessLog,
    ProxyTrace,
    AllFiles,
}

impl InspectorFileTab {
    pub const ALL: [Self; 8] = [
        Self::Response,
        Self::Prompt,
        Self::Workspace,
        Self::Metadata,
        Self::Telemetry,
        Self::HarnessLog,
        Self::ProxyTrace,
        Self::AllFiles,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Response => "Response",
            Self::Prompt => "Prompt",
            Self::Workspace => "Workspace",
            Self::Metadata => "Metadata",
            Self::Telemetry => "Telemetry",
            Self::HarnessLog => "Harness Log",
            Self::ProxyTrace => "Proxy Trace",
            Self::AllFiles => "All Files",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StarFilter {
    #[default]
    All,
    Unrated,
    AtLeast(u8),
}

impl StarFilter {
    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All ratings",
            Self::Unrated => "Unrated (0)",
            Self::AtLeast(1) => ">= 1 star",
            Self::AtLeast(2) => ">= 2 stars",
            Self::AtLeast(3) => ">= 3 stars",
            Self::AtLeast(4) => ">= 4 stars",
            Self::AtLeast(5) => "5 stars only",
            Self::AtLeast(_) => "All ratings",
        }
    }

    pub fn matches(self, stars: u8) -> bool {
        match self {
            Self::All => true,
            Self::Unrated => stars == 0,
            Self::AtLeast(n) => stars >= n,
        }
    }
}

pub struct InspectorState {
    pub filter_model: String,
    pub filter_engine: String,
    pub filter_harness: String,
    pub filter_status: String,
    pub filter_star: StarFilter,
    pub filter_has_note: bool,
    pub search: String,

    pub selected_trial_id: Option<String>,
    pub active_file_tab: InspectorFileTab,
    pub selected_ws_file: Option<String>,
    pub selected_any_file: Option<String>,

    file_cache_key: Option<String>,
    file_cache_content: String,
    ws_files_cache_dir: Option<PathBuf>,
    ws_files_entries: Vec<String>,
    all_files_cache_dir: Option<PathBuf>,
    all_files_entries: Vec<(String, u64, bool)>,

    // Active trial annotation editor draft
    pub draft_run_id: String,
    pub draft_key: Option<String>,
    pub draft_kind: String,
    pub draft_stars: u8,
    pub draft_note: String,
    pub draft_tags: String,
    pub draft_dirty: bool,

    // Shared inline note buffers keyed by "<run_id>|<target_key>" -> (note_draft, dirty)
    pub inline_note_buffers: HashMap<String, (String, bool)>,

    pub feedback: String,
}

impl Default for InspectorState {
    fn default() -> Self {
        Self {
            filter_model: "all".into(),
            filter_engine: "all".into(),
            filter_harness: "all".into(),
            filter_status: "all".into(),
            filter_star: StarFilter::All,
            filter_has_note: false,
            search: String::new(),
            selected_trial_id: None,
            active_file_tab: InspectorFileTab::Response,
            selected_ws_file: None,
            selected_any_file: None,
            file_cache_key: None,
            file_cache_content: String::new(),
            ws_files_cache_dir: None,
            ws_files_entries: Vec::new(),
            all_files_cache_dir: None,
            all_files_entries: Vec::new(),
            draft_run_id: String::new(),
            draft_key: None,
            draft_kind: "trial".into(),
            draft_stars: 0,
            draft_note: String::new(),
            draft_tags: String::new(),
            draft_dirty: false,
            inline_note_buffers: HashMap::new(),
            feedback: String::new(),
        }
    }
}

impl InspectorState {
    pub fn reset_for_run(&mut self) {
        self.filter_model = "all".into();
        self.filter_engine = "all".into();
        self.filter_harness = "all".into();
        self.filter_status = "all".into();
        self.selected_trial_id = None;
        self.selected_ws_file = None;
        self.selected_any_file = None;
        self.file_cache_key = None;
        self.file_cache_content.clear();
        self.ws_files_cache_dir = None;
        self.ws_files_entries.clear();
        self.all_files_cache_dir = None;
        self.all_files_entries.clear();
        self.draft_key = None;
        self.draft_dirty = false;
        self.inline_note_buffers.clear();
    }

    pub fn invalidate_file_cache(&mut self) {
        self.file_cache_key = None;
    }

    /// Force the inline buffer and inspector draft to re-sync from `snapshot.annotations`
    /// after an annotation is saved from any tab.
    pub fn on_annotation_updated(&mut self, run_id: &str, key: &str, stars: u8, note: &str, tags: &str) {
        let buf_id = format!("{}|{}", run_id, key);
        self.inline_note_buffers.insert(buf_id, (note.to_string(), false));
        if self.draft_run_id == run_id && self.draft_key.as_deref() == Some(key) {
            self.draft_stars = stars;
            self.draft_note = note.to_string();
            self.draft_tags = tags.to_string();
            self.draft_dirty = false;
        }
    }

    fn read_cached(&mut self, path: &Path, label: &str) -> &str {
        let key = path.to_string_lossy().into_owned();
        if self.file_cache_key.as_deref() != Some(key.as_str()) {
            self.file_cache_content = if path.is_file() {
                read_text_file_capped(path, PREVIEW_CAP_BYTES)
                    .unwrap_or_else(|e| format!("(Unable to read {}: {})", label, e))
            } else {
                format!("({} not found in this result folder)", label)
            };
            self.file_cache_key = Some(key);
        }
        &self.file_cache_content
    }

    fn list_ws_files(&mut self, ws_dir: &Path) -> &[String] {
        if self.ws_files_cache_dir.as_deref() != Some(ws_dir) {
            let mut raw = Vec::new();
            collect_dir_entries(ws_dir, ws_dir, 4, 500, false, &mut raw);
            let mut out: Vec<String> = raw.into_iter().map(|(rel, _, _)| rel).collect();
            out.sort();
            self.ws_files_entries = out;
            self.ws_files_cache_dir = Some(ws_dir.to_path_buf());
        }
        &self.ws_files_entries
    }

    fn list_all_files(&mut self, dir: &Path) -> &[(String, u64, bool)] {
        if self.all_files_cache_dir.as_deref() != Some(dir) {
            let mut out = Vec::new();
            collect_dir_entries(dir, dir, 3, 500, true, &mut out);
            out.sort_by(|a, b| a.0.cmp(&b.0));
            self.all_files_entries = out;
            self.all_files_cache_dir = Some(dir.to_path_buf());
        }
        &self.all_files_entries
    }
}

/// Reusable compact inline star + quick-note strip used by Overview, Coding Agents, and IF Eval.
/// Shares the exact same SQLite `result_annotations` key via `canonical_annotation_key`.
pub fn show_inline_annotation_strip(
    app: &mut DashboardApp,
    ui: &mut egui::Ui,
    id_salt: &str,
    raw_key_or_path: &str,
    target_kind: &str,
    label: &str,
) {
    let run_id = app.snapshot.run_id.clone();
    if run_id.is_empty() {
        return;
    }
    let key = canonical_annotation_key(&run_id, &app.snapshot.run_dir, raw_key_or_path);
    let existing = app.snapshot.annotations.get(&key).cloned();
    let cur_stars = existing.as_ref().map(|a| a.stars).unwrap_or(0);
    let cur_tags = existing.as_ref().map(|a| a.tags.clone()).unwrap_or_default();
    let stored_note = existing.as_ref().map(|a| a.note.clone()).unwrap_or_default();

    let buf_id = format!("{}|{}", run_id, key);
    let (note_draft, dirty) = app
        .inspector
        .inline_note_buffers
        .entry(buf_id)
        .or_insert_with(|| (stored_note.clone(), false));
    if !*dirty && *note_draft != stored_note {
        *note_draft = stored_note;
    }

    let mut save_req: Option<(u8, String)> = None;
    ui.push_id(id_salt, |ui| {
        ui.horizontal_wrapped(|ui| {
            if !label.is_empty() {
                ui.label(RichText::new(label).small().strong().color(TEXT_MUTED));
            }
            if let Some(new_s) = theme::star_rating_widget(ui, cur_stars, true, true) {
                save_req = Some((new_s, note_draft.clone()));
            }
            let resp = ui.add(
                egui::TextEdit::singleline(note_draft)
                    .hint_text("Inspection note...")
                    .desired_width(220.0),
            );
            if resp.changed() {
                *dirty = true;
            }
            let enter_pressed =
                resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            let save_clicked = ui
                .add_enabled(*dirty, egui::Button::new("Save Note").small())
                .clicked();
            if enter_pressed || save_clicked {
                save_req = Some((cur_stars, note_draft.clone()));
            }
            if *dirty {
                ui.label(RichText::new("*").small().strong().color(ACCENT_AMBER));
            }
        });
    });

    if let Some((stars, note)) = save_req {
        app.save_result_annotation(&key, target_kind, stars, &note, &cur_tags);
    }
}

pub fn show(app: &mut DashboardApp, ui: &mut egui::Ui) {
    let run_id = app.snapshot.run_id.clone();
    if run_id.is_empty() {
        theme::card_frame().show(ui, |ui| {
            ui.label(
                RichText::new("No run selected. Choose a run in the top bar or click Sync Now.")
                    .color(TEXT_MUTED),
            );
        });
        return;
    }

    let mut models = BTreeSet::new();
    let mut engines = BTreeSet::new();
    let mut harnesses = BTreeSet::new();
    let mut statuses = BTreeSet::new();
    for t in &app.snapshot.trial_index {
        models.insert(t.model_id.clone());
        engines.insert(t.engine.clone());
        harnesses.insert(t.harness_name.clone());
        statuses.insert(t.status.clone());
    }

    let mut pick_save: Option<(FilePickTarget, &'static str, String)> = None;
    let mut open_path: Option<PathBuf> = None;

    // 1. Top Run-Level Annotation & Filter Bar
    theme::card_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.strong("Results Inspector");
            let ann_count = app.snapshot.annotations.len();
            theme::badge(
                ui,
                &format!("{} annotated", ann_count),
                if ann_count > 0 { ACCENT_AMBER } else { ACCENT_SLATE },
            );
            ui.separator();
            show_inline_annotation_strip(app, ui, "insp_run_level", "run", "run", "Run rating:");

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Export JSON...").clicked() {
                    pick_save = Some((
                        FilePickTarget::InspectorExportJson,
                        "Export annotations as JSON",
                        format!("{}_annotations.json", run_id),
                    ));
                }
                if ui.small_button("Export CSV...").clicked() {
                    pick_save = Some((
                        FilePickTarget::InspectorExportCsv,
                        "Export annotations as CSV",
                        format!("{}_annotations.csv", run_id),
                    ));
                }
                if !app.inspector.feedback.is_empty() {
                    ui.label(RichText::new(&app.inspector.feedback).small().color(ACCENT_GREEN));
                }
            });
        });
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            egui::ComboBox::from_id_salt("insp_model")
                .selected_text(format!("Model: {}", truncate(&app.inspector.filter_model, 22)))
                .width(170.0)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut app.inspector.filter_model, "all".into(), "All models");
                    for m in &models {
                        ui.selectable_value(&mut app.inspector.filter_model, m.clone(), m);
                    }
                });
            egui::ComboBox::from_id_salt("insp_engine")
                .selected_text(format!("Engine: {}", app.inspector.filter_engine))
                .width(105.0)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut app.inspector.filter_engine, "all".into(), "All");
                    for e in &engines {
                        ui.selectable_value(&mut app.inspector.filter_engine, e.clone(), e);
                    }
                });
            egui::ComboBox::from_id_salt("insp_harness")
                .selected_text(format!("Harness: {}", app.inspector.filter_harness))
                .width(115.0)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut app.inspector.filter_harness, "all".into(), "All");
                    for h in &harnesses {
                        ui.selectable_value(&mut app.inspector.filter_harness, h.clone(), h);
                    }
                });
            egui::ComboBox::from_id_salt("insp_status")
                .selected_text(format!("Status: {}", app.inspector.filter_status))
                .width(110.0)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut app.inspector.filter_status, "all".into(), "All");
                    for s in &statuses {
                        ui.selectable_value(&mut app.inspector.filter_status, s.clone(), s);
                    }
                });
            egui::ComboBox::from_id_salt("insp_star")
                .selected_text(app.inspector.filter_star.label())
                .width(115.0)
                .show_ui(ui, |ui| {
                    for f in [
                        StarFilter::All,
                        StarFilter::Unrated,
                        StarFilter::AtLeast(1),
                        StarFilter::AtLeast(2),
                        StarFilter::AtLeast(3),
                        StarFilter::AtLeast(4),
                        StarFilter::AtLeast(5),
                    ] {
                        ui.selectable_value(&mut app.inspector.filter_star, f, f.label());
                    }
                });
            ui.checkbox(&mut app.inspector.filter_has_note, "Has note");
            ui.add(
                egui::TextEdit::singleline(&mut app.inspector.search)
                    .hint_text("Search model, prompt, note, tags...")
                    .desired_width(210.0),
            );
        });
    });

    // Build filtered trial list
    let search_lc = app.inspector.search.trim().to_ascii_lowercase();
    let filtered: Vec<(TrialIndexRow, String, u8, bool)> = app
        .snapshot
        .trial_index
        .iter()
        .filter_map(|t| {
            if app.inspector.filter_model != "all" && t.model_id != app.inspector.filter_model {
                return None;
            }
            if app.inspector.filter_engine != "all" && t.engine != app.inspector.filter_engine {
                return None;
            }
            if app.inspector.filter_harness != "all" && t.harness_name != app.inspector.filter_harness {
                return None;
            }
            if app.inspector.filter_status != "all" && t.status != app.inspector.filter_status {
                return None;
            }
            let key = if t.output_dir.trim().is_empty() {
                format!("trial/{}", t.id)
            } else {
                canonical_annotation_key(&run_id, &app.snapshot.run_dir, &t.output_dir)
            };
            let ann = app.snapshot.annotations.get(&key);
            let stars = ann.map(|a| a.stars).unwrap_or(0);
            let has_note = ann.map(|a| !a.note.trim().is_empty()).unwrap_or(false);
            if !app.inspector.filter_star.matches(stars) {
                return None;
            }
            if app.inspector.filter_has_note && !has_note {
                return None;
            }
            if !search_lc.is_empty() {
                let note_txt = ann.map(|a| a.note.as_str()).unwrap_or("");
                let tags_txt = ann.map(|a| a.tags.as_str()).unwrap_or("");
                let hay = format!(
                    "{} {} {} {} {} {}",
                    t.model_id, t.prompt_id, t.harness_name, key, note_txt, tags_txt
                )
                .to_ascii_lowercase();
                if !hay.contains(&search_lc) {
                    return None;
                }
            }
            Some((t.clone(), key, stars, has_note))
        })
        .collect();

    // Ensure valid selection
    let cur_pos = app
        .inspector
        .selected_trial_id
        .as_deref()
        .and_then(|id| filtered.iter().position(|(t, _, _, _)| t.id == id));
    let active_pos = cur_pos.or(if filtered.is_empty() { None } else { Some(0) });
    if cur_pos.is_none() {
        app.inspector.selected_trial_id = active_pos.map(|i| filtered[i].0.id.clone());
    }

    let mut new_selection_id: Option<String> = None;

    ui.add_space(8.0);
    let avail_h = ui.available_height().max(260.0);
    let list_w = (ui.available_width() * 0.34).clamp(280.0, 440.0);

    ui.horizontal_top(|ui| {
        // 2. Left master list
        ui.allocate_ui_with_layout(
            egui::vec2(list_w, avail_h),
            egui::Layout::top_down(egui::Align::LEFT),
            |ui| {
                theme::card_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.strong(format!(
                            "Result Folders ({}/{})",
                            filtered.len(),
                            app.snapshot.trial_index.len()
                        ));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let can_next = active_pos.map(|i| i + 1 < filtered.len()).unwrap_or(false);
                            let can_prev = active_pos.map(|i| i > 0).unwrap_or(false);
                            if ui.add_enabled(can_next, egui::Button::new("Next >").small()).clicked() {
                                if let Some(i) = active_pos {
                                    new_selection_id = Some(filtered[i + 1].0.id.clone());
                                }
                            }
                            if ui.add_enabled(can_prev, egui::Button::new("< Prev").small()).clicked() {
                                if let Some(i) = active_pos {
                                    new_selection_id = Some(filtered[i - 1].0.id.clone());
                                }
                            }
                        });
                    });
                    ui.separator();

                    egui::ScrollArea::vertical()
                        .id_salt("insp_trial_list_scroll")
                        .auto_shrink([false, false])
                        .max_height((avail_h - 62.0).max(120.0))
                        .show_rows(ui, 40.0, filtered.len(), |ui, row_range| {
                            for i in row_range {
                                let (t, _key, stars, has_note) = &filtered[i];
                                let is_sel = active_pos == Some(i);
                                let bg = if is_sel {
                                    egui::Color32::from_rgb(30, 58, 110)
                                } else {
                                    egui::Color32::TRANSPARENT
                                };
                                let resp = egui::Frame::none()
                                    .fill(bg)
                                    .rounding(egui::Rounding::same(4.0))
                                    .inner_margin(egui::Margin::symmetric(6.0, 3.0))
                                    .show(ui, |ui| {
                                        ui.set_min_width(ui.available_width());
                                        ui.horizontal(|ui| {
                                            theme::star_rating_readonly(ui, *stars);
                                            if *has_note {
                                                ui.label(RichText::new("[N]").small().strong().color(ACCENT_GREEN));
                                            }
                                            ui.label(
                                                RichText::new(truncate(&t.model_id, 24))
                                                    .small()
                                                    .strong(),
                                            );
                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                ui.label(
                                                    RichText::new(&t.status)
                                                        .small()
                                                        .color(theme::status_color(&t.status)),
                                                );
                                            });
                                        });
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(&t.engine)
                                                    .small()
                                                    .color(theme::engine_color(&t.engine)),
                                            );
                                            ui.label(RichText::new(&t.harness_name).small().color(ACCENT_PURPLE));
                                            ui.label(
                                                RichText::new(truncate(&t.prompt_id, 22))
                                                    .small()
                                                    .monospace()
                                                    .color(TEXT_MUTED),
                                            );
                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                ui.label(
                                                    RichText::new(format!("{} t/s", theme::fmt_tps(t.decode_tps)))
                                                        .small()
                                                        .monospace()
                                                        .color(TEXT_MUTED),
                                                );
                                            });
                                        });
                                    })
                                    .response
                                    .interact(egui::Sense::click());
                                if resp.clicked() {
                                    new_selection_id = Some(t.id.clone());
                                }
                            }
                        });
                });
            },
        );

        ui.add_space(6.0);

        // 3. Right detail & artifact inspector
        let detail_w = ui.available_width().max(300.0);
        ui.allocate_ui_with_layout(
            egui::vec2(detail_w, avail_h),
            egui::Layout::top_down(egui::Align::LEFT),
            |ui| {
                let Some(pos) = active_pos else {
                    theme::card_frame().show(ui, |ui| {
                        ui.label(
                            RichText::new("No trials match the current filters.").color(TEXT_MUTED),
                        );
                    });
                    return;
                };
                let (trial, ann_key, _stars, _has_note) = &filtered[pos];
                let kind = if trial.harness_name != "direct" {
                    "coding"
                } else {
                    "trial"
                };

                // Sync draft buffer when switching trial (auto-saving any pending dirty note first!)
                if app.inspector.draft_run_id != run_id
                    || app.inspector.draft_key.as_deref() != Some(ann_key.as_str())
                {
                    if app.inspector.draft_dirty {
                        if let Some(prev_key) = app.inspector.draft_key.clone() {
                            let prev_kind = app.inspector.draft_kind.clone();
                            let ps = app.inspector.draft_stars;
                            let pn = app.inspector.draft_note.clone();
                            let pt = app.inspector.draft_tags.clone();
                            app.save_result_annotation(&prev_key, &prev_kind, ps, &pn, &pt);
                        }
                    }
                    let existing = app.snapshot.annotations.get(ann_key);
                    app.inspector.draft_run_id = run_id.clone();
                    app.inspector.draft_key = Some(ann_key.clone());
                    app.inspector.draft_kind = kind.to_string();
                    app.inspector.draft_stars = existing.map(|a| a.stars).unwrap_or(0);
                    app.inspector.draft_note = existing.map(|a| a.note.clone()).unwrap_or_default();
                    app.inspector.draft_tags = existing.map(|a| a.tags.clone()).unwrap_or_default();
                    app.inspector.draft_dirty = false;
                    app.inspector.selected_ws_file = None;
                    app.inspector.selected_any_file = None;
                    app.inspector.invalidate_file_cache();
                }

                // Keyboard shortcuts: 0-5 to rate when not typing in a text input; Ctrl+S to save note
                let mut save_now = false;
                if !ui.ctx().wants_keyboard_input() {
                    let pressed_star = ui.input(|i| {
                        if i.key_pressed(egui::Key::Num0) {
                            Some(0)
                        } else if i.key_pressed(egui::Key::Num1) {
                            Some(1)
                        } else if i.key_pressed(egui::Key::Num2) {
                            Some(2)
                        } else if i.key_pressed(egui::Key::Num3) {
                            Some(3)
                        } else if i.key_pressed(egui::Key::Num4) {
                            Some(4)
                        } else if i.key_pressed(egui::Key::Num5) {
                            Some(5)
                        } else {
                            None
                        }
                    });
                    if let Some(s) = pressed_star {
                        app.inspector.draft_stars = s;
                        save_now = true;
                    }
                    let nav = ui.input(|i| {
                        if i.key_pressed(egui::Key::OpenBracket) {
                            Some(-1_isize)
                        } else if i.key_pressed(egui::Key::CloseBracket) {
                            Some(1_isize)
                        } else {
                            None
                        }
                    });
                    if let Some(delta) = nav {
                        let next = (pos as isize + delta).clamp(0, (filtered.len() - 1) as isize) as usize;
                        if next != pos {
                            new_selection_id = Some(filtered[next].0.id.clone());
                        }
                    }
                }
                if ui.input(|i| i.modifiers.command && i.key_pressed(egui::Key::S)) && app.inspector.draft_dirty {
                    save_now = true;
                }

                let result_dir = if trial.output_dir.trim().is_empty() {
                    app.snapshot.run_dir.clone()
                } else {
                    resolve_result_dir(&run_id, &app.snapshot.run_dir, &trial.output_dir)
                };
                let ws_dir = result_dir.join("workspace");
                let html_entry = ws_dir.join("index.html");

                // Header + Rating & Annotation Bar
                theme::card_frame().show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        theme::badge(ui, &trial.status.to_uppercase(), theme::status_color(&trial.status));
                        ui.strong(format!("{} · {}", trial.model_id, trial.prompt_id));
                        theme::badge(ui, &trial.engine, theme::engine_color(&trial.engine));
                        theme::badge(ui, &trial.harness_name, ACCENT_PURPLE);
                        ui.label(
                            RichText::new(format!(
                                "dec {} t/s · pre {} t/s · TTFT {}",
                                theme::fmt_tps(trial.decode_tps),
                                theme::fmt_tps(trial.prefill_tps),
                                theme::fmt_ms(trial.ttft_ms)
                            ))
                            .small()
                            .monospace()
                            .color(TEXT_MUTED),
                        );

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Copy Path").clicked() {
                                ui.ctx().copy_text(result_dir.display().to_string());
                                app.inspector.feedback = "Copied folder path.".into();
                            }
                            if html_entry.is_file() && ui.small_button("Open HTML").clicked() {
                                open_path = Some(html_entry.clone());
                            }
                            if ui
                                .add_enabled(result_dir.exists(), egui::Button::new("Open Folder").small())
                                .clicked()
                            {
                                open_path = Some(result_dir.clone());
                            }
                        });
                    });
                    ui.label(
                        RichText::new(format!("Key: {}", ann_key))
                            .small()
                            .monospace()
                            .color(TEXT_MUTED),
                    );
                    ui.add_space(4.0);

                    // Lightroom-style Rating & Note strip
                    egui::Frame::none()
                        .fill(theme::BG_CARD_ALT)
                        .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                        .rounding(egui::Rounding::same(6.0))
                        .inner_margin(egui::Margin::same(8.0))
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new("Rating:").small().strong());
                                if let Some(new_s) = theme::star_rating_widget(
                                    ui,
                                    app.inspector.draft_stars,
                                    false,
                                    true,
                                ) {
                                    app.inspector.draft_stars = new_s;
                                    save_now = true;
                                }
                                ui.label(
                                    RichText::new(format!("{}/5  (keys 0–5 to rate, [ / ] prev/next)", app.inspector.draft_stars))
                                        .small()
                                        .color(TEXT_MUTED),
                                );
                                ui.separator();
                                ui.label(RichText::new("Tags:").small().color(TEXT_MUTED));
                                if ui
                                    .add(
                                        egui::TextEdit::singleline(&mut app.inspector.draft_tags)
                                            .hint_text("keeper, hallucination, visual-ok")
                                            .desired_width(210.0),
                                    )
                                    .changed()
                                {
                                    app.inspector.draft_dirty = true;
                                }
                                let save_btn = egui::Button::new(
                                    RichText::new(if app.inspector.draft_dirty { "Save Note*" } else { "Save Note" })
                                        .small()
                                        .color(egui::Color32::WHITE),
                                )
                                .fill(if app.inspector.draft_dirty {
                                    egui::Color32::from_rgb(22, 163, 74)
                                } else {
                                    egui::Color32::from_rgb(51, 65, 85)
                                });
                                if ui.add(save_btn).on_hover_text("Save note (Ctrl+S, also auto-saves when switching)").clicked() {
                                    save_now = true;
                                }
                            });
                            ui.add_space(3.0);
                            if ui
                                .add(
                                    egui::TextEdit::multiline(&mut app.inspector.draft_note)
                                        .hint_text("Write your inspection notes for this result folder (saved to SQLite)...")
                                        .desired_rows(2)
                                        .desired_width(f32::INFINITY),
                                )
                                .changed()
                            {
                                app.inspector.draft_dirty = true;
                            }
                        });
                });

                if save_now {
                    let s = app.inspector.draft_stars;
                    let n = app.inspector.draft_note.clone();
                    let t = app.inspector.draft_tags.clone();
                    app.save_result_annotation(ann_key, kind, s, &n, &t);
                }

                ui.add_space(8.0);

                // Artifact Viewer Tabs
                theme::card_frame().show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        for tab in InspectorFileTab::ALL {
                            if ui
                                .selectable_value(&mut app.inspector.active_file_tab, tab, tab.label())
                                .clicked()
                            {
                                app.inspector.invalidate_file_cache();
                            }
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                RichText::new("Preview capped at 256 KiB")
                                    .small()
                                    .color(TEXT_MUTED),
                            );
                        });
                    });
                    ui.separator();

                    let body_h = (avail_h - 270.0).max(160.0);
                    match app.inspector.active_file_tab {
                        InspectorFileTab::Response => {
                            let p = result_dir.join("response.md");
                            let txt = app.inspector.read_cached(&p, "response.md").to_string();
                            render_code_preview(ui, "insp_resp_scroll", body_h, &txt);
                        }
                        InspectorFileTab::Prompt => {
                            let p = result_dir.join("prompt.md");
                            let txt = app.inspector.read_cached(&p, "prompt.md").to_string();
                            render_code_preview(ui, "insp_prompt_scroll", body_h, &txt);
                        }
                        InspectorFileTab::Metadata => {
                            let p = result_dir.join("metadata.json");
                            let txt = app.inspector.read_cached(&p, "metadata.json").to_string();
                            render_code_preview(ui, "insp_meta_scroll", body_h, &txt);
                        }
                        InspectorFileTab::Telemetry => {
                            let p = result_dir.join("telemetry.json");
                            let txt = app.inspector.read_cached(&p, "telemetry.json").to_string();
                            render_code_preview(ui, "insp_tel_scroll", body_h, &txt);
                        }
                        InspectorFileTab::HarnessLog => {
                            let p = result_dir.join("harness.log");
                            let txt = app.inspector.read_cached(&p, "harness.log").to_string();
                            render_code_preview(ui, "insp_hlog_scroll", body_h, &txt);
                        }
                        InspectorFileTab::ProxyTrace => {
                            let p = result_dir.join("proxy_trace.jsonl");
                            let txt = app.inspector.read_cached(&p, "proxy_trace.jsonl").to_string();
                            render_code_preview(ui, "insp_proxy_scroll", body_h, &txt);
                        }
                        InspectorFileTab::Workspace => {
                            let files = app.inspector.list_ws_files(&ws_dir).to_vec();
                            if files.is_empty() {
                                ui.label(
                                    RichText::new("No files inside workspace/ for this trial.")
                                        .small()
                                        .color(TEXT_MUTED),
                                );
                            } else {
                                if app.inspector.selected_ws_file.is_none()
                                    || !files.iter().any(|f| Some(f) == app.inspector.selected_ws_file.as_ref())
                                {
                                    app.inspector.selected_ws_file = files
                                        .iter()
                                        .find(|f| f.eq_ignore_ascii_case("index.html"))
                                        .or_else(|| files.first())
                                        .cloned();
                                }
                                ui.horizontal_top(|ui| {
                                    egui::ScrollArea::vertical()
                                        .id_salt("insp_ws_list")
                                        .max_height(body_h)
                                        .show(ui, |ui| {
                                            ui.set_width(200.0);
                                            for f in &files {
                                                let sel = app.inspector.selected_ws_file.as_ref() == Some(f);
                                                if ui.selectable_label(sel, RichText::new(f).small().monospace()).clicked() {
                                                    app.inspector.selected_ws_file = Some(f.clone());
                                                }
                                            }
                                        });
                                    ui.separator();
                                    if let Some(rel) = app.inspector.selected_ws_file.clone() {
                                        let abs = ws_dir.join(&rel);
                                        let txt = app.inspector.read_cached(&abs, &rel).to_string();
                                        render_code_preview(ui, "insp_ws_prev", body_h, &txt);
                                    }
                                });
                            }
                        }
                        InspectorFileTab::AllFiles => {
                            let entries = app.inspector.list_all_files(&result_dir).to_vec();
                            if entries.is_empty() {
                                ui.label(
                                    RichText::new("Result folder is empty or missing on disk.")
                                        .small()
                                        .color(TEXT_MUTED),
                                );
                            } else {
                                ui.horizontal_top(|ui| {
                                    egui::ScrollArea::vertical()
                                        .id_salt("insp_all_list")
                                        .max_height(body_h)
                                        .show(ui, |ui| {
                                            ui.set_width(240.0);
                                            for (rel, size, is_dir) in &entries {
                                                if *is_dir {
                                                    ui.label(
                                                        RichText::new(format!("{}/", rel))
                                                            .small()
                                                            .monospace()
                                                            .color(ACCENT_BLUE),
                                                    );
                                                } else {
                                                    let sel = app.inspector.selected_any_file.as_ref() == Some(rel);
                                                    let lbl = format!("{} ({})", rel, fmt_bytes(*size));
                                                    if ui.selectable_label(sel, RichText::new(lbl).small().monospace()).clicked() {
                                                        app.inspector.selected_any_file = Some(rel.clone());
                                                    }
                                                }
                                            }
                                        });
                                    ui.separator();
                                    if let Some(rel) = app.inspector.selected_any_file.clone() {
                                        let abs = result_dir.join(&rel);
                                        let txt = app.inspector.read_cached(&abs, &rel).to_string();
                                        render_code_preview(ui, "insp_all_prev", body_h, &txt);
                                    } else {
                                        ui.label(
                                            RichText::new("Click any file on the left to preview it.")
                                                .small()
                                                .color(TEXT_MUTED),
                                        );
                                    }
                                });
                            }
                        }
                    }
                });
            },
        );
    });

    if let Some(next_id) = new_selection_id {
        // Auto-save pending note before switching
        if app.inspector.draft_dirty {
            if let Some(prev_key) = app.inspector.draft_key.clone() {
                let prev_kind = app.inspector.draft_kind.clone();
                let ps = app.inspector.draft_stars;
                let pn = app.inspector.draft_note.clone();
                let pt = app.inspector.draft_tags.clone();
                app.save_result_annotation(&prev_key, &prev_kind, ps, &pn, &pt);
            }
        }
        app.inspector.selected_trial_id = Some(next_id);
        app.inspector.invalidate_file_cache();
    }
    if let Some(p) = open_path {
        if let Err(e) = open_in_file_manager(&p) {
            app.status_banner = format!("Failed to open {}: {}", p.display(), e);
        }
    }
    if let Some((target, title, default_name)) = pick_save {
        app.trigger_save_file_pick(target, title, default_name);
    }
}

fn collect_dir_entries(
    root: &Path,
    dir: &Path,
    depth_left: usize,
    limit: usize,
    include_dirs: bool,
    out: &mut Vec<(String, u64, bool)>,
) {
    if depth_left == 0 || out.len() >= limit || !dir.is_dir() {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        if out.len() >= limit {
            break;
        }
        let path = entry.path();
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let is_dir = meta.is_dir();
        if let Ok(rel) = path.strip_prefix(root) {
            let rel_s = rel.to_string_lossy().replace('\\', "/");
            if is_dir {
                if include_dirs {
                    out.push((rel_s, 0, true));
                }
                collect_dir_entries(root, &path, depth_left - 1, limit, include_dirs, out);
            } else {
                out.push((rel_s, meta.len(), false));
            }
        }
    }
}

fn render_code_preview(ui: &mut egui::Ui, id: &str, height: f32, content: &str) {
    theme::code_frame().show(ui, |ui| {
        egui::ScrollArea::both()
            .id_salt(id)
            .auto_shrink([false, false])
            .max_height(height)
            .show(ui, |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut content.to_string().as_str())
                        .font(egui::TextStyle::Monospace)
                        .desired_width(f32::INFINITY)
                        .frame(false),
                );
            });
    });
}

fn truncate(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn fmt_bytes(b: u64) -> String {
    if b >= 1024 * 1024 {
        format!("{:.1} MiB", b as f64 / (1024.0 * 1024.0))
    } else if b >= 1024 {
        format!("{:.1} KiB", b as f64 / 1024.0)
    } else {
        format!("{} B", b)
    }
}
