use crate::dashboard::setup::FilePickTarget;
use crate::dashboard::theme::{
    self, ACCENT_AMBER, ACCENT_BLUE, ACCENT_CYAN, ACCENT_GREEN, ACCENT_PURPLE, ACCENT_RED,
    ACCENT_SLATE, TEXT_MUTED,
};
use crate::dashboard::{DashboardApp, DashboardTab};
use crate::presets::SuitePreset;
use bench_core::{
    export_suite_jsonl, export_suite_toml, import_dataset_file, slugify_id, starter_agentic_prompt,
    starter_agentic_suite, starter_prompt_suite, PromptItem, PromptSuite, DEFAULT_SYSTEM_PROMPT,
};
use eframe::egui::{self, RichText};
use std::path::{Path, PathBuf};

#[derive(Default)]
pub struct TasksState {
    pub selected_preset_id: Option<String>,
    pub draft: Option<PromptSuite>,
    pub draft_source_path: Option<PathBuf>,
    pub draft_is_saved: bool,
    pub draft_is_vision_template: bool,
    pub draft_dirty: bool,
    pub selected_prompt_idx: Option<usize>,
    pub confirm_delete_suite_id: Option<String>,

    // Dataset import form
    pub import_path: String,
    pub import_name: String,

    // Prompt list filters
    pub prompt_search: String,
    pub filter_agentic_only: bool,
    pub filter_annotated_only: bool,
    pub filter_min_stars: u8,

    // Annotation write-back option
    pub write_back_to_file: bool,

    // Text buffers for the currently selected prompt (avoid cursor fights on Option/Vec fields)
    buf_prompt_idx: Option<usize>,
    buf_max_tokens: String,
    buf_seed_dir: String,
    buf_verify_cmd: String,
    buf_sys_override: String,
    buf_images: String,
    buf_tags: String,
    buf_expected: String,

    pub feedback: String,
    pub feedback_is_error: bool,
}

impl TasksState {
    pub fn set_ok(&mut self, msg: impl Into<String>) {
        self.feedback = msg.into();
        self.feedback_is_error = false;
    }

    pub fn set_err(&mut self, msg: impl Into<String>) {
        self.feedback = msg.into();
        self.feedback_is_error = true;
    }

    pub fn can_write_back_source(&self) -> bool {
        self.draft_source_path
            .as_deref()
            .and_then(|p| p.file_name().and_then(|s| s.to_str()))
            .map(|n| {
                let lc = n.to_ascii_lowercase();
                lc.ends_with(".toml") && !self.draft_is_vision_template
            })
            .unwrap_or(false)
    }

    pub fn load_preset(&mut self, preset: &SuitePreset) {
        self.selected_preset_id = Some(preset.id.clone());
        self.draft = Some(preset.suite.clone());
        self.draft_source_path = preset.source_path.clone();
        self.draft_is_saved = preset.id.starts_with("saved:");
        self.draft_is_vision_template = preset.is_vision_template;
        self.draft_dirty = false;
        self.confirm_delete_suite_id = None;
        self.write_back_to_file = self.can_write_back_source();
        self.selected_prompt_idx = if preset.suite.prompts.is_empty() {
            None
        } else {
            Some(0)
        };
        self.buf_prompt_idx = None;
        self.sync_prompt_buffers();
    }

    pub fn load_draft_new(&mut self, suite: PromptSuite) {
        self.selected_preset_id = None;
        self.draft_source_path = None;
        self.draft_is_saved = false;
        self.draft_is_vision_template = false;
        self.write_back_to_file = false;
        self.draft_dirty = true;
        self.confirm_delete_suite_id = None;
        self.selected_prompt_idx = if suite.prompts.is_empty() { None } else { Some(0) };
        self.draft = Some(suite);
        self.buf_prompt_idx = None;
        self.sync_prompt_buffers();
    }

    pub fn sync_prompt_buffers(&mut self) {
        let Some(suite) = &self.draft else {
            self.buf_prompt_idx = None;
            return;
        };
        let Some(idx) = self.selected_prompt_idx.filter(|&i| i < suite.prompts.len()) else {
            self.buf_prompt_idx = None;
            return;
        };
        if self.buf_prompt_idx == Some(idx) {
            return;
        }
        let p = &suite.prompts[idx];
        self.buf_max_tokens = p.max_tokens_override.map(|v| v.to_string()).unwrap_or_default();
        self.buf_seed_dir = p
            .seed_dir
            .as_ref()
            .map(|d| d.to_string_lossy().into_owned())
            .unwrap_or_default();
        self.buf_verify_cmd = p.verification_cmd.clone().unwrap_or_default();
        self.buf_sys_override = p.system_prompt_override.clone().unwrap_or_default();
        self.buf_images = p
            .images
            .iter()
            .map(|d| d.to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("\n");
        self.buf_tags = p.tags.join(", ");
        self.buf_expected = p.expected_output.clone().unwrap_or_default();
        self.buf_prompt_idx = Some(idx);
    }

    pub fn append_image_path(&mut self, path: String) {
        let Some(idx) = self.selected_prompt_idx else {
            return;
        };
        let Some(suite) = &mut self.draft else {
            return;
        };
        if let Some(p) = suite.prompts.get_mut(idx) {
            p.images.push(PathBuf::from(path));
            self.draft_dirty = true;
            self.buf_prompt_idx = None;
            self.sync_prompt_buffers();
        }
    }

    pub fn set_seed_dir_path(&mut self, path: String) {
        let Some(idx) = self.selected_prompt_idx else {
            return;
        };
        let Some(suite) = &mut self.draft else {
            return;
        };
        if let Some(p) = suite.prompts.get_mut(idx) {
            p.seed_dir = if path.trim().is_empty() {
                None
            } else {
                Some(PathBuf::from(path.trim()))
            };
            p.is_agentic = true;
            self.draft_dirty = true;
            self.buf_prompt_idx = None;
            self.sync_prompt_buffers();
        }
    }

    pub fn export_current_toml(&mut self, path: &Path) {
        let Some(suite) = &self.draft else {
            self.set_err("No suite loaded to export.");
            return;
        };
        match export_suite_toml(suite, path) {
            Ok(()) => self.set_ok(format!("Exported TOML suite to {}.", path.display())),
            Err(e) => self.set_err(format!("Export TOML failed: {}", e)),
        }
    }

    pub fn export_current_jsonl(&mut self, path: &Path) {
        let Some(suite) = &self.draft else {
            self.set_err("No suite loaded to export.");
            return;
        };
        match export_suite_jsonl(suite, path) {
            Ok(()) => self.set_ok(format!("Exported JSONL dataset to {}.", path.display())),
            Err(e) => self.set_err(format!("Export JSONL failed: {}", e)),
        }
    }
}

pub fn show(app: &mut DashboardApp, ui: &mut egui::Ui) {
    if app.tasks.draft.is_none() {
        if let Some(first) = app.setup.preset_suites.first().cloned() {
            app.tasks.load_preset(&first);
        }
    }

    let mut select_preset_id: Option<String> = None;
    let mut do_new_suite = false;
    let mut do_new_agentic_suite = false;
    let mut do_import = false;
    let mut do_duplicate_to_saved = false;
    let mut do_delete_saved_id: Option<String> = None;
    let mut do_save_sqlite = false;
    let mut do_write_back_toml = false;
    let mut do_apply_annotation = false;
    let mut do_use_in_setup = false;
    let mut do_reload = false;
    let mut pick_open: Option<(FilePickTarget, &'static str, bool)> = None;
    let mut pick_save: Option<(FilePickTarget, &'static str, String)> = None;
    let mut toggle_run_preset: Option<String> = None;

    // Left sidebar: Suites & Datasets list + Import
    egui::SidePanel::left("tasks_suite_sidebar")
        .resizable(true)
        .default_width(300.0)
        .width_range(230.0..=440.0)
        .frame(
            egui::Frame::none()
                .fill(theme::BG_CARD)
                .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
                .rounding(egui::Rounding::same(8.0))
                .inner_margin(egui::Margin::same(10.0)),
        )
        .show_inside(ui, |ui| {
            ui.horizontal(|ui| {
                ui.strong("Task Suites & Datasets");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Reload").clicked() {
                        do_reload = true;
                    }
                });
            });
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                if ui.small_button("+ New Suite").clicked() {
                    do_new_suite = true;
                }
                if ui.small_button("+ New Agentic").clicked() {
                    do_new_agentic_suite = true;
                }
            });

            ui.add_space(6.0);
            egui::CollapsingHeader::new(RichText::new("Import Dataset (CSV / JSONL / JSON / TOML)").small().strong())
                .id_salt("tasks_import_hdr")
                .default_open(false)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut app.tasks.import_path)
                                .hint_text("path/to/dataset.jsonl")
                                .desired_width(ui.available_width() - 68.0),
                        );
                        if ui.small_button("Browse...").clicked() {
                            pick_open = Some((
                                FilePickTarget::TaskImportDataset,
                                "Select dataset (CSV/TSV/JSONL/JSON/TOML)",
                                false,
                            ));
                        }
                    });
                    ui.add(
                        egui::TextEdit::singleline(&mut app.tasks.import_name)
                            .hint_text("Optional suite name override")
                            .desired_width(f32::INFINITY),
                    );
                    if ui
                        .add_enabled(
                            !app.tasks.import_path.trim().is_empty(),
                            egui::Button::new("Import & Save to SQLite").small(),
                        )
                        .clicked()
                    {
                        do_import = true;
                    }
                });

            ui.separator();
            ui.label(
                RichText::new("Check the box to include a suite in Run Setup:")
                    .small()
                    .color(TEXT_MUTED),
            );
            ui.add_space(2.0);

            let presets_snapshot = app.setup.preset_suites.clone();
            egui::ScrollArea::vertical()
                .id_salt("tasks_suites_scroll")
                .auto_shrink([false, false])
                .max_height((ui.available_height() - 42.0).max(120.0))
                .show(ui, |ui| {
                    for preset in &presets_snapshot {
                        let is_sel = app.tasks.selected_preset_id.as_deref() == Some(&preset.id);
                        let mut in_run = app.setup.selected_preset_ids.contains(&preset.id);
                        let is_saved = preset.id.starts_with("saved:");
                        let (kind_lbl, kind_col) = if is_saved {
                            ("SAVED", ACCENT_PURPLE)
                        } else if preset.source_path.is_some() {
                            ("FILE", ACCENT_CYAN)
                        } else {
                            ("BUILT-IN", ACCENT_SLATE)
                        };
                        let agentic_n = preset.suite.prompts.iter().filter(|p| p.is_agentic || p.category.contains("agentic")).count();

                        ui.horizontal(|ui| {
                            if ui
                                .checkbox(&mut in_run, "")
                                .on_hover_text("Include in Run Setup checklist")
                                .changed()
                            {
                                toggle_run_preset = Some(preset.id.clone());
                            }
                            let label_text = format!(
                                "{} ({})",
                                preset.suite.name,
                                preset.suite.prompts.len()
                            );
                            if ui
                                .selectable_label(is_sel, RichText::new(label_text).small())
                                .clicked()
                            {
                                select_preset_id = Some(preset.id.clone());
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.add_space(24.0);
                            theme::badge(ui, kind_lbl, kind_col);
                            if agentic_n > 0 {
                                theme::badge(ui, &format!("{} agentic", agentic_n), ACCENT_AMBER);
                            }
                            let rated_n = preset.suite.prompts.iter().filter(|p| p.rating > 0 || !p.notes.is_empty()).count();
                            if rated_n > 0 {
                                theme::badge(ui, &format!("{} ann", rated_n), ACCENT_GREEN);
                            }
                        });
                        ui.add_space(4.0);
                    }
                });

            ui.separator();
            ui.horizontal_wrapped(|ui| {
                let has_draft = app.tasks.draft.is_some();
                if ui
                    .add_enabled(has_draft, egui::Button::new("Duplicate to Saved").small())
                    .clicked()
                {
                    do_duplicate_to_saved = true;
                }
                if app.tasks.draft_is_saved {
                    if let Some(sel_id) = app.tasks.selected_preset_id.clone() {
                        let raw_id = sel_id.strip_prefix("saved:").unwrap_or(&sel_id).to_string();
                        if app.tasks.confirm_delete_suite_id.as_deref() == Some(&raw_id) {
                            let btn = egui::Button::new(
                                RichText::new("Confirm Delete").small().color(egui::Color32::WHITE),
                            )
                            .fill(egui::Color32::from_rgb(185, 28, 28));
                            if ui.add(btn).clicked() {
                                do_delete_saved_id = Some(raw_id);
                            }
                            if ui.small_button("Cancel").clicked() {
                                app.tasks.confirm_delete_suite_id = None;
                            }
                        } else if ui
                            .add(egui::Button::new(RichText::new("Delete").small().color(ACCENT_RED)).small())
                            .clicked()
                        {
                            app.tasks.confirm_delete_suite_id = Some(raw_id);
                        }
                    }
                }
            });
        });

    // Right workspace: Suite metadata + Prompt list + Prompt & Annotation editor
    egui::CentralPanel::default()
        .frame(egui::Frame::none().inner_margin(egui::Margin {
            left: 10.0,
            right: 0.0,
            top: 0.0,
            bottom: 0.0,
        }))
        .show_inside(ui, |ui| {
            if app.tasks.draft.is_none() {
                theme::card_frame().show(ui, |ui| {
                    ui.label(
                        RichText::new("Select a task suite on the left, click + New Suite / + New Agentic, or import a CSV/JSONL/JSON/TOML dataset.")
                            .color(TEXT_MUTED),
                    );
                });
                return;
            }

            let can_write_back = app.tasks.can_write_back_source();
            let source_label = app
                .tasks
                .draft_source_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| {
                    if app.tasks.draft_is_saved {
                        "SQLite saved suite".into()
                    } else {
                        "unsaved / built-in".into()
                    }
                });

            // 1. Suite Header Card
            theme::card_frame().show(ui, |ui| {
                let mut export_stem = String::new();
                if let Some(suite) = &mut app.tasks.draft {
                    export_stem = slugify_id(&suite.id, "suite");
                    ui.horizontal_wrapped(|ui| {
                        ui.strong("Suite Editor");
                        if app.tasks.draft_dirty {
                            theme::badge(ui, "UNSAVED", ACCENT_AMBER);
                        }
                        if app.tasks.draft_is_saved {
                            theme::badge(ui, "SQLITE SAVED", ACCENT_PURPLE);
                        } else if app.tasks.draft_source_path.is_some() {
                            theme::badge(ui, "FILE PRESET", ACCENT_CYAN);
                        } else {
                            theme::badge(ui, "DRAFT", ACCENT_SLATE);
                        }
                        ui.label(RichText::new(&source_label).small().monospace().color(TEXT_MUTED));

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Use in Run Setup").clicked() {
                                do_use_in_setup = true;
                            }
                            if ui.small_button("Export JSONL...").clicked() {
                                pick_save = Some((
                                    FilePickTarget::TaskExportJsonl,
                                    "Export dataset as JSONL",
                                    format!("{}.jsonl", export_stem),
                                ));
                            }
                            if ui.small_button("Export TOML...").clicked() {
                                pick_save = Some((
                                    FilePickTarget::TaskExportToml,
                                    "Export suite as TOML",
                                    format!("{}.toml", export_stem),
                                ));
                            }
                            if ui
                                .add_enabled(can_write_back, egui::Button::new("Write Back .toml").small())
                                .on_hover_text("Atomically overwrite the source .toml file on disk")
                                .clicked()
                            {
                                do_write_back_toml = true;
                            }
                            let save_btn = egui::Button::new(
                                RichText::new("Save to SQLite").small().strong().color(egui::Color32::WHITE),
                            )
                            .fill(egui::Color32::from_rgb(37, 99, 235));
                            if ui.add(save_btn).clicked() {
                                do_save_sqlite = true;
                            }
                        });
                    });

                    ui.add_space(4.0);
                    egui::Grid::new("tasks_suite_meta_grid")
                        .num_columns(4)
                        .spacing([8.0, 4.0])
                        .show(ui, |ui| {
                            ui.label(RichText::new("Name:").small().color(TEXT_MUTED));
                            if ui
                                .add(egui::TextEdit::singleline(&mut suite.name).desired_width(280.0))
                                .changed()
                            {
                                app.tasks.draft_dirty = true;
                            }
                            ui.label(RichText::new("ID:").small().color(TEXT_MUTED));
                            if ui
                                .add(egui::TextEdit::singleline(&mut suite.id).desired_width(200.0))
                                .changed()
                            {
                                app.tasks.draft_dirty = true;
                            }
                            ui.end_row();
                        });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Description:").small().color(TEXT_MUTED));
                        if ui
                            .add(egui::TextEdit::singleline(&mut suite.description).desired_width(f32::INFINITY))
                            .changed()
                        {
                            app.tasks.draft_dirty = true;
                        }
                    });
                    egui::CollapsingHeader::new(RichText::new("System Prompt Template").small())
                        .id_salt("tasks_sys_prompt_hdr")
                        .default_open(false)
                        .show(ui, |ui| {
                            if ui
                                .add(
                                    egui::TextEdit::multiline(&mut suite.system_prompt_template)
                                        .desired_rows(4)
                                        .font(egui::TextStyle::Monospace)
                                        .desired_width(f32::INFINITY),
                                )
                                .changed()
                            {
                                app.tasks.draft_dirty = true;
                            }
                            if ui.small_button("Reset to Default Isolation Prompt").clicked() {
                                suite.system_prompt_template = DEFAULT_SYSTEM_PROMPT.to_string();
                                app.tasks.draft_dirty = true;
                            }
                        });
                }
                let _ = export_stem;
                if !app.tasks.feedback.is_empty() {
                    let col = if app.tasks.feedback_is_error {
                        ACCENT_RED
                    } else {
                        ACCENT_GREEN
                    };
                    ui.add_space(2.0);
                    ui.label(RichText::new(&app.tasks.feedback).small().color(col));
                }
            });

            ui.add_space(8.0);

            // 2. Prompt list (left) + Prompt & Annotation editor (right)
            let avail_h = ui.available_height().max(260.0);
            let avail_w = ui.available_width();
            let list_w = (avail_w * 0.34).clamp(240.0, 400.0);

            ui.horizontal_top(|ui| {
                // Prompt list card
                ui.allocate_ui_with_layout(
                    egui::vec2(list_w, avail_h),
                    egui::Layout::top_down(egui::Align::LEFT),
                    |ui| {
                        theme::card_frame().show(ui, |ui| {
                            let mut add_prompt = false;
                            let mut add_agentic = false;
                            let mut dup_prompt = false;
                            let mut move_up = false;
                            let mut move_down = false;
                            let mut del_prompt = false;

                            let count = app.tasks.draft.as_ref().map(|s| s.prompts.len()).unwrap_or(0);
                            let sel_idx = app.tasks.selected_prompt_idx;

                            ui.horizontal_wrapped(|ui| {
                                ui.strong(format!("Prompts ({})", count));
                            });
                            ui.horizontal_wrapped(|ui| {
                                if ui.small_button("+ Prompt").clicked() {
                                    add_prompt = true;
                                }
                                if ui.small_button("+ Agentic").clicked() {
                                    add_agentic = true;
                                }
                                if ui
                                    .add_enabled(sel_idx.is_some(), egui::Button::new("Dup").small())
                                    .clicked()
                                {
                                    dup_prompt = true;
                                }
                                if ui
                                    .add_enabled(
                                        sel_idx.map(|i| i > 0).unwrap_or(false),
                                        egui::Button::new("Up").small(),
                                    )
                                    .clicked()
                                {
                                    move_up = true;
                                }
                                if ui
                                    .add_enabled(
                                        sel_idx.map(|i| i + 1 < count).unwrap_or(false),
                                        egui::Button::new("Dn").small(),
                                    )
                                    .clicked()
                                {
                                    move_down = true;
                                }
                                if ui
                                    .add_enabled(
                                        sel_idx.is_some(),
                                        egui::Button::new(RichText::new("Del").small().color(ACCENT_RED)).small(),
                                    )
                                    .clicked()
                                {
                                    del_prompt = true;
                                }
                            });

                            ui.add_space(4.0);
                            ui.add(
                                egui::TextEdit::singleline(&mut app.tasks.prompt_search)
                                    .hint_text("Search id, title, tags, notes...")
                                    .desired_width(f32::INFINITY),
                            );
                            ui.horizontal_wrapped(|ui| {
                                ui.checkbox(&mut app.tasks.filter_agentic_only, "Agentic");
                                ui.checkbox(&mut app.tasks.filter_annotated_only, "Annotated");
                                egui::ComboBox::from_id_salt("tasks_min_star")
                                    .selected_text(if app.tasks.filter_min_stars == 0 {
                                        "Min: any".to_string()
                                    } else {
                                        format!("Min: {}*", app.tasks.filter_min_stars)
                                    })
                                    .width(82.0)
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(&mut app.tasks.filter_min_stars, 0, "Any");
                                        for s in 1..=5u8 {
                                            ui.selectable_value(
                                                &mut app.tasks.filter_min_stars,
                                                s,
                                                format!(">= {} / 5", s),
                                            );
                                        }
                                    });
                            });
                            ui.separator();

                            let q = app.tasks.prompt_search.trim().to_ascii_lowercase();
                            let agentic_only = app.tasks.filter_agentic_only;
                            let ann_only = app.tasks.filter_annotated_only;
                            let min_s = app.tasks.filter_min_stars;

                            let scroll_h = (avail_h - 150.0).max(120.0);
                            egui::ScrollArea::vertical()
                                .id_salt("tasks_prompts_scroll")
                                .auto_shrink([false, false])
                                .max_height(scroll_h)
                                .show(ui, |ui| {
                                    if let Some(suite) = &app.tasks.draft {
                                        for (i, p) in suite.prompts.iter().enumerate() {
                                            let is_ag = p.is_agentic || p.category.contains("agentic");
                                            if agentic_only && !is_ag {
                                                continue;
                                            }
                                            let is_ann = p.rating > 0
                                                || !p.notes.trim().is_empty()
                                                || !p.tags.is_empty()
                                                || p.expected_output.is_some()
                                                || p.difficulty.is_some();
                                            if ann_only && !is_ann {
                                                continue;
                                            }
                                            if p.rating < min_s {
                                                continue;
                                            }
                                            if !q.is_empty() {
                                                let hay = format!(
                                                    "{} {} {} {} {}",
                                                    p.id,
                                                    p.title,
                                                    p.category,
                                                    p.tags.join(" "),
                                                    p.notes
                                                )
                                                .to_ascii_lowercase();
                                                if !hay.contains(&q) {
                                                    continue;
                                                }
                                            }
                                            let is_sel = app.tasks.selected_prompt_idx == Some(i);
                                            ui.horizontal(|ui| {
                                                let prefix = if is_ag { "[A] " } else { "" };
                                                let lbl = format!("{:02}. {}{}", i + 1, prefix, p.title);
                                                if ui
                                                    .selectable_label(is_sel, RichText::new(lbl).small())
                                                    .clicked()
                                                {
                                                    app.tasks.selected_prompt_idx = Some(i);
                                                    app.tasks.buf_prompt_idx = None;
                                                }
                                            });
                                            if p.rating > 0 || !p.notes.trim().is_empty() || !p.id.is_empty() {
                                                ui.horizontal(|ui| {
                                                    ui.add_space(14.0);
                                                    ui.label(RichText::new(&p.id).small().monospace().color(TEXT_MUTED));
                                                    if p.rating > 0 {
                                                        theme::star_rating_readonly(ui, p.rating);
                                                    }
                                                    if !p.notes.trim().is_empty() {
                                                        ui.label(RichText::new("[note]").small().color(ACCENT_GREEN));
                                                    }
                                                });
                                            }
                                            ui.add_space(2.0);
                                        }
                                    }
                                });

                            // Apply prompt list mutations
                            if let Some(suite) = &mut app.tasks.draft {
                                if add_prompt {
                                    let n = suite.prompts.len() + 1;
                                    let new_id = unique_prompt_id(&suite.prompts, &format!("prompt_{:02}", n));
                                    suite.prompts.push(PromptItem {
                                        id: new_id,
                                        title: format!("Prompt {}", n),
                                        category: "general".into(),
                                        prompt: String::new(),
                                        ..Default::default()
                                    });
                                    app.tasks.selected_prompt_idx = Some(suite.prompts.len() - 1);
                                    app.tasks.draft_dirty = true;
                                    app.tasks.buf_prompt_idx = None;
                                } else if add_agentic {
                                    let n = suite.prompts.len() + 1;
                                    let new_id = unique_prompt_id(&suite.prompts, &format!("agent_task_{:02}", n));
                                    suite.prompts.push(starter_agentic_prompt(
                                        &new_id,
                                        &format!("Agentic Task {}", n),
                                    ));
                                    app.tasks.selected_prompt_idx = Some(suite.prompts.len() - 1);
                                    app.tasks.draft_dirty = true;
                                    app.tasks.buf_prompt_idx = None;
                                } else if dup_prompt {
                                    if let Some(i) = app.tasks.selected_prompt_idx.filter(|&i| i < suite.prompts.len()) {
                                        let mut clone = suite.prompts[i].clone();
                                        clone.id = unique_prompt_id(&suite.prompts, &format!("{}_copy", clone.id));
                                        clone.title = format!("{} (copy)", clone.title);
                                        suite.prompts.insert(i + 1, clone);
                                        app.tasks.selected_prompt_idx = Some(i + 1);
                                        app.tasks.draft_dirty = true;
                                        app.tasks.buf_prompt_idx = None;
                                    }
                                } else if move_up {
                                    if let Some(i) = app.tasks.selected_prompt_idx.filter(|&i| i > 0 && i < suite.prompts.len()) {
                                        suite.prompts.swap(i - 1, i);
                                        app.tasks.selected_prompt_idx = Some(i - 1);
                                        app.tasks.draft_dirty = true;
                                        app.tasks.buf_prompt_idx = None;
                                    }
                                } else if move_down {
                                    if let Some(i) = app.tasks.selected_prompt_idx.filter(|&i| i + 1 < suite.prompts.len()) {
                                        suite.prompts.swap(i, i + 1);
                                        app.tasks.selected_prompt_idx = Some(i + 1);
                                        app.tasks.draft_dirty = true;
                                        app.tasks.buf_prompt_idx = None;
                                    }
                                } else if del_prompt {
                                    if let Some(i) = app.tasks.selected_prompt_idx.filter(|&i| i < suite.prompts.len()) {
                                        suite.prompts.remove(i);
                                        if suite.prompts.is_empty() {
                                            app.tasks.selected_prompt_idx = None;
                                        } else {
                                            app.tasks.selected_prompt_idx = Some(i.min(suite.prompts.len() - 1));
                                        }
                                        app.tasks.draft_dirty = true;
                                        app.tasks.buf_prompt_idx = None;
                                    }
                                }
                            }
                        });
                    },
                );

                ui.add_space(6.0);

                // Prompt & Annotation editor pane
                let editor_w = (ui.available_width()).max(260.0);
                ui.allocate_ui_with_layout(
                    egui::vec2(editor_w, avail_h),
                    egui::Layout::top_down(egui::Align::LEFT),
                    |ui| {
                        app.tasks.sync_prompt_buffers();
                        theme::card_frame().show(ui, |ui| {
                            egui::ScrollArea::vertical()
                                .id_salt("tasks_editor_scroll")
                                .auto_shrink([false, false])
                                .max_height((avail_h - 24.0).max(160.0))
                                .show(ui, |ui| {
                                    let Some(idx) = app.tasks.selected_prompt_idx else {
                                        ui.label(
                                            RichText::new("Select a prompt on the left or click + Prompt / + Agentic.")
                                                .color(TEXT_MUTED),
                                        );
                                        return;
                                    };
                                    let Some(suite) = &mut app.tasks.draft else {
                                        return;
                                    };
                                    let Some(p) = suite.prompts.get_mut(idx) else {
                                        return;
                                    };

                                    ui.strong(format!("Prompt #{} Editor", idx + 1));
                                    ui.add_space(4.0);

                                    egui::Grid::new("tasks_prompt_fields")
                                        .num_columns(4)
                                        .spacing([8.0, 4.0])
                                        .show(ui, |ui| {
                                            ui.label(RichText::new("ID:").small().color(TEXT_MUTED));
                                            if ui.add(egui::TextEdit::singleline(&mut p.id).desired_width(190.0)).changed() {
                                                app.tasks.draft_dirty = true;
                                            }
                                            ui.label(RichText::new("Category:").small().color(TEXT_MUTED));
                                            ui.horizontal(|ui| {
                                                if ui.add(egui::TextEdit::singleline(&mut p.category).desired_width(140.0)).changed() {
                                                    app.tasks.draft_dirty = true;
                                                }
                                                egui::ComboBox::from_id_salt("tasks_cat_preset")
                                                    .selected_text("...")
                                                    .width(34.0)
                                                    .show_ui(ui, |ui| {
                                                        for cat in [
                                                            "general",
                                                            "coding",
                                                            "reasoning",
                                                            "structured_output",
                                                            "if_eval",
                                                            "vision",
                                                            "agentic_project",
                                                            "custom",
                                                        ] {
                                                            if ui.selectable_label(p.category == cat, cat).clicked() {
                                                                p.category = cat.into();
                                                                app.tasks.draft_dirty = true;
                                                            }
                                                        }
                                                    });
                                            });
                                            ui.end_row();

                                            ui.label(RichText::new("Title:").small().color(TEXT_MUTED));
                                            if ui.add(egui::TextEdit::singleline(&mut p.title).desired_width(260.0)).changed() {
                                                app.tasks.draft_dirty = true;
                                            }
                                            ui.label(RichText::new("Max tokens:").small().color(TEXT_MUTED));
                                            if ui
                                                .add(
                                                    egui::TextEdit::singleline(&mut app.tasks.buf_max_tokens)
                                                        .hint_text("(suite default)")
                                                        .desired_width(110.0),
                                                )
                                                .changed()
                                            {
                                                p.max_tokens_override = app.tasks.buf_max_tokens.trim().parse::<u32>().ok();
                                                app.tasks.draft_dirty = true;
                                            }
                                            ui.end_row();
                                        });

                                    ui.add_space(4.0);
                                    if ui
                                        .checkbox(&mut p.is_agentic, RichText::new("Agentic / Multi-Step Workspace Task").strong())
                                        .changed()
                                    {
                                        app.tasks.draft_dirty = true;
                                    }
                                    if p.is_agentic || p.seed_dir.is_some() || p.verification_cmd.is_some() {
                                        theme::code_frame().show(ui, |ui| {
                                            ui.horizontal(|ui| {
                                                ui.label(RichText::new("Seed dir:").small().color(TEXT_MUTED));
                                                if ui
                                                    .add(
                                                        egui::TextEdit::singleline(&mut app.tasks.buf_seed_dir)
                                                            .hint_text("Optional starter workspace folder")
                                                            .desired_width(300.0),
                                                    )
                                                    .changed()
                                                {
                                                    let t = app.tasks.buf_seed_dir.trim();
                                                    p.seed_dir = if t.is_empty() { None } else { Some(PathBuf::from(t)) };
                                                    app.tasks.draft_dirty = true;
                                                }
                                                if ui.small_button("Browse Dir...").clicked() {
                                                    pick_open = Some((
                                                        FilePickTarget::TaskSeedDir,
                                                        "Select agentic seed directory",
                                                        true,
                                                    ));
                                                }
                                            });
                                            ui.horizontal(|ui| {
                                                ui.label(RichText::new("Verify cmd:").small().color(TEXT_MUTED));
                                                if ui
                                                    .add(
                                                        egui::TextEdit::singleline(&mut app.tasks.buf_verify_cmd)
                                                            .hint_text("e.g. node --check app.js && node verify.mjs")
                                                            .desired_width(f32::INFINITY),
                                                    )
                                                    .changed()
                                                {
                                                    let t = app.tasks.buf_verify_cmd.trim();
                                                    p.verification_cmd = if t.is_empty() { None } else { Some(t.to_string()) };
                                                    app.tasks.draft_dirty = true;
                                                }
                                            });
                                        });
                                    }

                                    ui.add_space(4.0);
                                    ui.label(RichText::new("Prompt:").small().strong().color(ACCENT_CYAN));
                                    if ui
                                        .add(
                                            egui::TextEdit::multiline(&mut p.prompt)
                                                .desired_rows(7)
                                                .desired_width(f32::INFINITY),
                                        )
                                        .changed()
                                    {
                                        app.tasks.draft_dirty = true;
                                    }

                                    egui::CollapsingHeader::new(RichText::new("System Prompt Override & Images (optional)").small())
                                        .id_salt("tasks_prompt_extra_hdr")
                                        .default_open(!p.images.is_empty() || p.system_prompt_override.is_some())
                                        .show(ui, |ui| {
                                            ui.label(RichText::new("System prompt override:").small().color(TEXT_MUTED));
                                            if ui
                                                .add(
                                                    egui::TextEdit::multiline(&mut app.tasks.buf_sys_override)
                                                        .desired_rows(2)
                                                        .font(egui::TextStyle::Monospace)
                                                        .desired_width(f32::INFINITY),
                                                )
                                                .changed()
                                            {
                                                let t = app.tasks.buf_sys_override.trim();
                                                p.system_prompt_override = if t.is_empty() { None } else { Some(app.tasks.buf_sys_override.clone()) };
                                                app.tasks.draft_dirty = true;
                                            }
                                            ui.horizontal(|ui| {
                                                ui.label(RichText::new("Image paths (one per line):").small().color(TEXT_MUTED));
                                                if ui.small_button("+ Add Image...").clicked() {
                                                    pick_open = Some((
                                                        FilePickTarget::TaskImage,
                                                        "Select image file for vision prompt",
                                                        false,
                                                    ));
                                                }
                                            });
                                            if ui
                                                .add(
                                                    egui::TextEdit::multiline(&mut app.tasks.buf_images)
                                                        .desired_rows(2)
                                                        .font(egui::TextStyle::Monospace)
                                                        .desired_width(f32::INFINITY),
                                                )
                                                .changed()
                                            {
                                                p.images = app
                                                    .tasks
                                                    .buf_images
                                                    .lines()
                                                    .map(str::trim)
                                                    .filter(|l| !l.is_empty())
                                                    .map(PathBuf::from)
                                                    .collect();
                                                app.tasks.draft_dirty = true;
                                            }
                                        });

                                    ui.add_space(8.0);
                                    // Dataset Annotation & Write-Back Card
                                    egui::Frame::none()
                                        .fill(theme::BG_CARD_ALT)
                                        .stroke(egui::Stroke::new(1.0_f32, ACCENT_BLUE))
                                        .rounding(egui::Rounding::same(6.0))
                                        .inner_margin(egui::Margin::same(10.0))
                                        .show(ui, |ui| {
                                            ui.horizontal_wrapped(|ui| {
                                                ui.strong("Dataset Annotation & Write-Back");
                                                theme::badge(ui, "CURATION", ACCENT_GREEN);
                                            });
                                            ui.add_space(4.0);
                                            ui.horizontal_wrapped(|ui| {
                                                ui.label(RichText::new("Rating:").small().color(TEXT_MUTED));
                                                if let Some(new_r) = theme::star_rating_widget(ui, p.rating, false, true) {
                                                    p.rating = new_r;
                                                    app.tasks.draft_dirty = true;
                                                }
                                                ui.separator();
                                                ui.label(RichText::new("Difficulty:").small().color(TEXT_MUTED));
                                                let cur_diff = p.difficulty.as_deref().unwrap_or("none").to_string();
                                                egui::ComboBox::from_id_salt("tasks_diff_combo")
                                                    .selected_text(&cur_diff)
                                                    .width(90.0)
                                                    .show_ui(ui, |ui| {
                                                        for opt in ["none", "easy", "medium", "hard"] {
                                                            if ui.selectable_label(cur_diff == opt, opt).clicked() {
                                                                p.difficulty = if opt == "none" { None } else { Some(opt.into()) };
                                                                app.tasks.draft_dirty = true;
                                                            }
                                                        }
                                                    });
                                            });
                                            ui.horizontal(|ui| {
                                                ui.label(RichText::new("Tags (CSV):").small().color(TEXT_MUTED));
                                                if ui
                                                    .add(
                                                        egui::TextEdit::singleline(&mut app.tasks.buf_tags)
                                                            .hint_text("e.g. vietnamese, json, hard-check")
                                                            .desired_width(f32::INFINITY),
                                                    )
                                                    .changed()
                                                {
                                                    p.tags = app
                                                        .tasks
                                                        .buf_tags
                                                        .split([',', ';', '|'])
                                                        .map(str::trim)
                                                        .filter(|s| !s.is_empty())
                                                        .map(str::to_string)
                                                        .collect();
                                                    app.tasks.draft_dirty = true;
                                                }
                                            });
                                            ui.label(RichText::new("Expected output / reference rubric:").small().color(TEXT_MUTED));
                                            if ui
                                                .add(
                                                    egui::TextEdit::multiline(&mut app.tasks.buf_expected)
                                                        .desired_rows(2)
                                                        .desired_width(f32::INFINITY),
                                                )
                                                .changed()
                                            {
                                                let t = app.tasks.buf_expected.trim();
                                                p.expected_output = if t.is_empty() { None } else { Some(app.tasks.buf_expected.clone()) };
                                                app.tasks.draft_dirty = true;
                                            }
                                            ui.label(RichText::new("Annotation notes:").small().color(TEXT_MUTED));
                                            if ui
                                                .add(
                                                    egui::TextEdit::multiline(&mut p.notes)
                                                        .desired_rows(3)
                                                        .desired_width(f32::INFINITY),
                                                )
                                                .changed()
                                            {
                                                app.tasks.draft_dirty = true;
                                            }
                                            ui.add_space(4.0);
                                            ui.horizontal_wrapped(|ui| {
                                                ui.add_enabled(
                                                    can_write_back,
                                                    egui::Checkbox::new(
                                                        &mut app.tasks.write_back_to_file,
                                                        "Also write back to source .toml file",
                                                    ),
                                                );
                                                let apply_btn = egui::Button::new(
                                                    RichText::new("Apply Annotation Back to Dataset")
                                                        .small()
                                                        .strong()
                                                        .color(egui::Color32::WHITE),
                                                )
                                                .fill(egui::Color32::from_rgb(22, 163, 74));
                                                if ui.add(apply_btn).clicked() {
                                                    do_apply_annotation = true;
                                                }
                                            });
                                        });
                                });
                        });
                    },
                );
            });
        });

    // Dispatch actions
    if let Some(pid) = toggle_run_preset {
        if !app.setup.selected_preset_ids.insert(pid.clone()) {
            app.setup.selected_preset_ids.remove(&pid);
        }
    }
    if let Some(pid) = select_preset_id {
        if let Some(preset) = app.setup.preset_suites.iter().find(|p| p.id == pid).cloned() {
            app.tasks.load_preset(&preset);
        }
    }
    if do_new_suite {
        let ts = chrono::Local::now().format("%m%d-%H%M%S");
        let suite = starter_prompt_suite(&format!("custom-suite-{}", ts), "New Task Suite");
        app.tasks.load_draft_new(suite);
        app.tasks.set_ok("Created new draft suite — edit and click Save to SQLite.");
    }
    if do_new_agentic_suite {
        let ts = chrono::Local::now().format("%m%d-%H%M%S");
        let suite = starter_agentic_suite(&format!("agentic-suite-{}", ts), "New Agentic Suite");
        app.tasks.load_draft_new(suite);
        app.tasks.set_ok("Created new draft agentic suite — edit and click Save to SQLite.");
    }
    if do_import {
        let path = PathBuf::from(app.tasks.import_path.trim());
        let name_ov = app.tasks.import_name.trim().to_string();
        let name_ref = if name_ov.is_empty() { None } else { Some(name_ov.as_str()) };
        match import_dataset_file(&path, name_ref) {
            Ok(suite) => {
                let n = suite.prompts.len();
                let saved_id = app.save_prompt_suite(suite.clone(), None);
                if let Some(sid) = saved_id {
                    app.tasks.import_path.clear();
                    app.tasks.import_name.clear();
                    if let Some(preset) = app
                        .setup
                        .preset_suites
                        .iter()
                        .find(|p| p.id == format!("saved:{}", sid))
                        .cloned()
                    {
                        app.tasks.load_preset(&preset);
                    }
                    app.tasks.set_ok(format!("Imported {} prompt(s) and saved as '{}'.", n, sid));
                }
            }
            Err(e) => app.tasks.set_err(format!("Import failed: {}", e)),
        }
    }
    if do_duplicate_to_saved {
        if let Some(mut suite) = app.tasks.draft.clone() {
            let ts = chrono::Local::now().format("%H%M%S");
            suite.id = slugify_id(&format!("{}-copy-{}", suite.id, ts), "suite-copy");
            suite.name = format!("{} (Copy)", suite.name);
            if let Some(sid) = app.save_prompt_suite(suite, None) {
                if let Some(preset) = app
                    .setup
                    .preset_suites
                    .iter()
                    .find(|p| p.id == format!("saved:{}", sid))
                    .cloned()
                {
                    app.tasks.load_preset(&preset);
                }
                app.tasks.set_ok(format!("Duplicated suite into SQLite as '{}'.", sid));
            }
        }
    }
    if let Some(raw_id) = do_delete_saved_id {
        app.delete_prompt_suite(&raw_id);
        app.tasks.confirm_delete_suite_id = None;
        app.tasks.draft = None;
        app.tasks.selected_preset_id = None;
        if let Some(first) = app.setup.preset_suites.first().cloned() {
            app.tasks.load_preset(&first);
        }
        app.tasks.set_ok(format!("Deleted saved suite '{}'.", raw_id));
    }
    if do_save_sqlite {
        if let Some(suite) = app.tasks.draft.clone() {
            let keep_src = app.tasks.draft_source_path.clone();
            if let Some(sid) = app.save_prompt_suite(suite, None) {
                app.tasks.selected_preset_id = Some(format!("saved:{}", sid));
                app.tasks.draft_is_saved = true;
                app.tasks.draft_source_path = keep_src;
                app.tasks.draft_dirty = false;
                app.tasks.set_ok(format!("Saved suite '{}' to SQLite.", sid));
            }
        }
    }
    if do_write_back_toml {
        if let (Some(suite), Some(src)) = (app.tasks.draft.clone(), app.tasks.draft_source_path.clone()) {
            match export_suite_toml(&suite, &src) {
                Ok(()) => {
                    app.tasks.draft_dirty = false;
                    app.reload_preset_suites();
                    app.tasks.set_ok(format!("Wrote suite back to {}.", src.display()));
                }
                Err(e) => app.tasks.set_err(format!("Write-back failed: {}", e)),
            }
        }
    }
    if do_apply_annotation {
        if let Some(suite) = app.tasks.draft.clone() {
            let src_opt = if app.tasks.write_back_to_file && app.tasks.can_write_back_source() {
                app.tasks.draft_source_path.clone()
            } else {
                None
            };
            let keep_src = app.tasks.draft_source_path.clone();
            if let Some(sid) = app.save_prompt_suite(suite, src_opt.as_deref()) {
                app.tasks.selected_preset_id = Some(format!("saved:{}", sid));
                app.tasks.draft_is_saved = true;
                app.tasks.draft_source_path = keep_src;
                app.tasks.draft_dirty = false;
                if let Some(sp) = src_opt {
                    app.tasks.set_ok(format!(
                        "Applied annotation back to SQLite ('{}') and {}.",
                        sid,
                        sp.display()
                    ));
                } else {
                    app.tasks
                        .set_ok(format!("Applied annotation back to SQLite suite '{}'.", sid));
                }
            }
        }
    }
    if do_use_in_setup {
        if app.tasks.draft_dirty {
            if let Some(suite) = app.tasks.draft.clone() {
                if let Some(sid) = app.save_prompt_suite(suite, None) {
                    app.tasks.selected_preset_id = Some(format!("saved:{}", sid));
                    app.tasks.draft_is_saved = true;
                    app.tasks.draft_dirty = false;
                }
            }
        }
        if let Some(pid) = app.tasks.selected_preset_id.clone() {
            app.setup.selected_preset_ids.insert(pid);
        }
        app.setup.task_mode = crate::dashboard::setup::TaskSourceMode::Preset;
        app.active_tab = DashboardTab::Setup;
    }
    if do_reload {
        app.reload_preset_suites();
        if let Some(pid) = app.tasks.selected_preset_id.clone() {
            if let Some(preset) = app.setup.preset_suites.iter().find(|p| p.id == pid).cloned() {
                app.tasks.load_preset(&preset);
            }
        }
        app.tasks.set_ok("Reloaded task suites.");
    }
    if let Some((target, title, dir)) = pick_open {
        app.trigger_file_pick(target, title, dir);
    }
    if let Some((target, title, default_name)) = pick_save {
        app.trigger_save_file_pick(target, title, default_name);
    }
}

fn unique_prompt_id(existing: &[PromptItem], base: &str) -> String {
    let clean = slugify_id(base, "prompt");
    if !existing.iter().any(|p| p.id == clean) {
        return clean;
    }
    let mut n = 2usize;
    loop {
        let cand = format!("{}_{}", clean, n);
        if !existing.iter().any(|p| p.id == cand) {
            return cand;
        }
        n += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unique_prompt_id_collision() {
        let items = vec![
            PromptItem { id: "p".into(), ..Default::default() },
            PromptItem { id: "p_2".into(), ..Default::default() },
        ];
        assert_eq!(unique_prompt_id(&items, "p"), "p_3");
        assert_eq!(unique_prompt_id(&items, "fresh"), "fresh");
    }
}
