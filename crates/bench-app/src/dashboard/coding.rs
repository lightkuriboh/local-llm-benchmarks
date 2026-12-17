use crate::dashboard::theme::{
    self, ACCENT_AMBER, ACCENT_CYAN, ACCENT_GREEN, ACCENT_PURPLE, ACCENT_RED, ACCENT_SLATE,
    TEXT_MUTED,
};
use crate::dashboard::{inspector, DashboardApp};
use bench_core::{
    canonical_annotation_key, open_in_file_manager, read_text_file_capped,
    CodingVerificationRecord,
};
use eframe::egui::{self, RichText};
use egui_extras::{Column, TableBuilder};
use std::collections::BTreeSet;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CodingVerifyFilter {
    #[default]
    All,
    VerifyPass,
    HtmlJsOk,
    HasFiles,
    EmptyOrFailed,
}

impl CodingVerifyFilter {
    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All outcomes",
            Self::VerifyPass => "VERIFY_PASS",
            Self::HtmlJsOk => "HTML_OK + JS_OK",
            Self::HasFiles => "Has files",
            Self::EmptyOrFailed => "Empty / Failed",
        }
    }

    pub fn matches(self, c: &CodingVerificationRecord) -> bool {
        match self {
            Self::All => true,
            Self::VerifyPass => c.verify_script_ok == Some(true),
            Self::HtmlJsOk => c.has_html && c.js_syntax_ok == Some(true),
            Self::HasFiles => c.file_count > 0,
            Self::EmptyOrFailed => c.file_count == 0 || c.status == "failed" || c.status == "timeout",
        }
    }
}

pub fn show(app: &mut DashboardApp, ui: &mut egui::Ui) {
    let mut projects = BTreeSet::new();
    let mut harnesses = BTreeSet::new();
    let mut engines = BTreeSet::new();
    for c in &app.snapshot.coding {
        projects.insert(c.suite.clone());
        harnesses.insert(c.harness.clone());
        engines.insert(c.engine.clone());
    }

    theme::card_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.strong("Coding Agent Verifications");
            ui.separator();

            egui::ComboBox::from_id_salt("cod_proj")
                .selected_text(format!("Project: {}", app.cod_filter_suite))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut app.cod_filter_suite, "all".into(), "All projects");
                    for p in &projects {
                        ui.selectable_value(&mut app.cod_filter_suite, p.clone(), p);
                    }
                });

            egui::ComboBox::from_id_salt("cod_harness")
                .selected_text(format!("Harness: {}", app.cod_filter_harness))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut app.cod_filter_harness, "all".into(), "All harnesses");
                    for h in &harnesses {
                        ui.selectable_value(&mut app.cod_filter_harness, h.clone(), h);
                    }
                });

            egui::ComboBox::from_id_salt("cod_engine")
                .selected_text(format!("Engine: {}", app.cod_filter_engine))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut app.cod_filter_engine, "all".into(), "All engines");
                    for e in &engines {
                        ui.selectable_value(&mut app.cod_filter_engine, e.clone(), e);
                    }
                });

            egui::ComboBox::from_id_salt("cod_verify")
                .selected_text(app.cod_filter_verify.label())
                .show_ui(ui, |ui| {
                    for f in [
                        CodingVerifyFilter::All,
                        CodingVerifyFilter::VerifyPass,
                        CodingVerifyFilter::HtmlJsOk,
                        CodingVerifyFilter::HasFiles,
                        CodingVerifyFilter::EmptyOrFailed,
                    ] {
                        ui.selectable_value(&mut app.cod_filter_verify, f, f.label());
                    }
                });

            egui::ComboBox::from_id_salt("cod_min_stars")
                .selected_text(if app.cod_filter_min_stars == 0 {
                    "Stars: any".to_string()
                } else {
                    format!("Stars: >= {}", app.cod_filter_min_stars)
                })
                .width(96.0)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut app.cod_filter_min_stars, 0, "Any");
                    for s in 1..=5u8 {
                        ui.selectable_value(&mut app.cod_filter_min_stars, s, format!(">= {} / 5", s));
                    }
                });

            ui.add(
                egui::TextEdit::singleline(&mut app.cod_search)
                    .hint_text("Search model...")
                    .desired_width(170.0),
            );
        });
    });

    let search_lc = app.cod_search.trim().to_ascii_lowercase();
    let mut rows: Vec<CodingVerificationRecord> = app
        .snapshot
        .coding
        .iter()
        .filter(|c| {
            (app.cod_filter_suite == "all" || c.suite == app.cod_filter_suite)
                && (app.cod_filter_harness == "all" || c.harness == app.cod_filter_harness)
                && (app.cod_filter_engine == "all" || c.engine == app.cod_filter_engine)
                && app.cod_filter_verify.matches(c)
                && (app.cod_filter_min_stars == 0 || {
                    let k = canonical_annotation_key(
                        &app.snapshot.run_id,
                        &app.snapshot.run_dir,
                        &c.rel_workspace,
                    );
                    app.snapshot
                        .annotations
                        .get(&k)
                        .map(|a| a.stars)
                        .unwrap_or(0)
                        >= app.cod_filter_min_stars
                })
                && (search_lc.is_empty() || c.model_slug.to_ascii_lowercase().contains(&search_lc))
        })
        .cloned()
        .collect();

    // Sort strongest verifications first, then file count, then decode speed
    rows.sort_by(|a, b| {
        verify_rank(b)
            .cmp(&verify_rank(a))
            .then_with(|| b.file_count.cmp(&a.file_count))
            .then_with(|| b.decode_tps.total_cmp(&a.decode_tps))
    });

    ui.add_space(8.0);

    let mut open_path: Option<PathBuf> = None;
    let mut select_row: Option<(String, String)> = None;

    theme::card_frame().show(ui, |ui| {
        ui.push_id("coding_table", |ui| {
            TableBuilder::new(ui)
                .striped(true)
                .resizable(true)
                .min_scrolled_height(190.0)
                .max_scroll_height(260.0)
                .cell_layout(egui::Layout::left_to_right(egui::Align::Center))
                .column(Column::initial(225.0))
                .column(Column::initial(66.0))
                .column(Column::initial(72.0))
                .column(Column::initial(74.0))
                .column(Column::initial(48.0))
                .column(Column::initial(215.0))
                .column(Column::initial(68.0))
                .column(Column::initial(64.0))
                .column(Column::initial(74.0))
                .column(Column::remainder())
                .header(24.0, |mut h| {
                    for lbl in [
                        "Model",
                        "Project",
                        "Engine",
                        "Harness",
                        "Files",
                        "Verification",
                        "Dec t/s",
                        "Wall",
                        "Rating",
                        "Actions",
                    ] {
                        h.col(|ui| {
                            ui.strong(lbl);
                        });
                    }
                })
                .body(|body| {
                    body.rows(24.0, rows.len(), |mut row| {
                        let c = &rows[row.index()];
                        let key = (c.job_key.clone(), c.harness.clone());
                        let selected = app.cod_selected_key.as_ref() == Some(&key);
                        row.set_selected(selected);

                        row.col(|ui| {
                            let resp = ui
                                .selectable_label(selected, RichText::new(&c.model_slug).small());
                            if resp.clicked() {
                                select_row = Some(key.clone());
                            }
                            if let Some(info) = app.snapshot.model_path_info(&c.model_slug) {
                                resp.on_hover_text(theme::model_path_tooltip(info));
                            }
                        });
                        row.col(|ui| {
                            let col = if c.suite == "circuit" {
                                ACCENT_PURPLE
                            } else {
                                ACCENT_CYAN
                            };
                            ui.label(RichText::new(&c.suite).small().color(col));
                        });
                        row.col(|ui| {
                            ui.label(
                                RichText::new(&c.engine)
                                    .small()
                                    .color(theme::engine_color(&c.engine)),
                            );
                        });
                        row.col(|ui| {
                            ui.label(RichText::new(&c.harness).small());
                        });
                        row.col(|ui| {
                            ui.label(RichText::new(format!("{}", c.file_count)).small().monospace());
                        });
                        row.col(|ui| {
                            let col = if c.verify_script_ok == Some(true) {
                                ACCENT_GREEN
                            } else if c.has_html && c.js_syntax_ok == Some(true) {
                                ACCENT_CYAN
                            } else if c.file_count > 0 {
                                ACCENT_AMBER
                            } else if c.status == "failed" {
                                ACCENT_RED
                            } else {
                                ACCENT_SLATE
                            };
                            let text = if c.verify_summary.is_empty() {
                                c.status.as_str()
                            } else {
                                c.verify_summary.as_str()
                            };
                            ui.label(RichText::new(text).small().strong().color(col));
                        });
                        row.col(|ui| {
                            ui.label(
                                RichText::new(theme::fmt_tps(c.decode_tps))
                                    .small()
                                    .monospace(),
                            );
                        });
                        row.col(|ui| {
                            ui.label(
                                RichText::new(theme::fmt_duration(c.wall_s))
                                    .small()
                                    .monospace(),
                            );
                        });
                        row.col(|ui| {
                            let ann_k = canonical_annotation_key(
                                &app.snapshot.run_id,
                                &app.snapshot.run_dir,
                                &c.rel_workspace,
                            );
                            let ann = app.snapshot.annotations.get(&ann_k);
                            let stars = ann.map(|a| a.stars).unwrap_or(0);
                            theme::star_rating_readonly(ui, stars);
                            if ann.map(|a| !a.note.trim().is_empty()).unwrap_or(false) {
                                ui.label(RichText::new("[N]").small().color(ACCENT_GREEN));
                            }
                        });
                        row.col(|ui| {
                            ui.horizontal(|ui| {
                                if ui.small_button("Files").clicked() {
                                    select_row = Some(key.clone());
                                }
                                if !c.rel_workspace.is_empty() {
                                    let ws_abs = app.snapshot.run_dir.join(&c.rel_workspace);
                                    if c.has_html && ui.small_button("Open HTML").clicked() {
                                        open_path = Some(find_html_entry(&ws_abs, &c.files));
                                    }
                                    if ui.small_button("Folder").clicked() {
                                        open_path = Some(ws_abs);
                                    }
                                }
                            });
                        });
                    });
                });
        });
    });

    if let Some(key) = select_row {
        app.cod_selected_key = Some(key);
        app.cod_selected_file = None;
        app.cod_preview_cache_key = None;
    }
    if let Some(p) = open_path {
        if let Err(e) = open_in_file_manager(&p) {
            app.status_banner = format!("Failed to open {}: {}", p.display(), e);
        }
    }

    ui.add_space(8.0);

    // Inline workspace file viewer (capped at 256 KiB)
    theme::card_frame().show(ui, |ui| {
        let selected_rec = app
            .cod_selected_key
            .as_ref()
            .and_then(|(jk, h)| {
                app.snapshot
                    .coding
                    .iter()
                    .find(|c| &c.job_key == jk && &c.harness == h)
            })
            .cloned();

        let Some(rec) = selected_rec else {
            ui.label(
                RichText::new("Select a coding agent row above to browse and preview generated workspace files (capped at 256 KiB).")
                    .color(TEXT_MUTED),
            );
            return;
        };

        ui.horizontal_wrapped(|ui| {
            ui.strong(format!(
                "Workspace Preview: {} · {} · {} ({})",
                rec.model_slug, rec.suite, rec.engine, rec.harness
            ));
            ui.separator();
            ui.label(RichText::new(&rec.rel_workspace).small().monospace().color(TEXT_MUTED));
        });
        inspector::show_inline_annotation_strip(
            app,
            ui,
            &format!("cod_ann_{}_{}", rec.job_key, rec.harness),
            &rec.rel_workspace,
            "coding",
            "Rating:",
        );
        if let Some(info) = app.snapshot.model_path_info(&rec.model_slug).cloned() {
            let mut open_cfg = false;
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Model path:").small().color(TEXT_MUTED));
                if ui.small_button("Copy").clicked() {
                    ui.ctx().copy_text(info.primary_path.clone());
                    app.status_banner = format!("Copied model path for {}", rec.model_slug);
                }
                if ui.small_button("Run Config").clicked() {
                    open_cfg = true;
                }
                ui.label(
                    RichText::new(&info.primary_path)
                        .small()
                        .monospace()
                        .color(theme::source_color(&info)),
                );
            });
            if open_cfg {
                app.open_model_config(rec.model_slug.clone(), Some(rec.engine.clone()));
            }
        }
        ui.add_space(6.0);

        if rec.files.is_empty() {
            ui.label(
                RichText::new("No files were generated in this workspace.")
                    .small()
                    .color(TEXT_MUTED),
            );
            return;
        }

        if app.cod_selected_file.is_none()
            || !rec
                .files
                .iter()
                .any(|f| Some(f) == app.cod_selected_file.as_ref())
        {
            let default_file = rec
                .files
                .iter()
                .find(|f| f.eq_ignore_ascii_case("index.html"))
                .or_else(|| rec.files.first())
                .cloned();
            app.cod_selected_file = default_file;
        }

        egui::SidePanel::left("coding_file_list")
            .resizable(true)
            .default_width(210.0)
            .width_range(140.0..=360.0)
            .show_inside(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("cod_files_scroll")
                    .max_height(260.0)
                    .show(ui, |ui| {
                        for f in &rec.files {
                            let is_sel = app.cod_selected_file.as_ref() == Some(f);
                            if ui.selectable_label(is_sel, RichText::new(f).small().monospace()).clicked() {
                                app.cod_selected_file = Some(f.clone());
                            }
                        }
                    });
            });

        egui::CentralPanel::default()
            .frame(egui::Frame::none())
            .show_inside(ui, |ui| {
                if let Some(rel_file) = app.cod_selected_file.clone() {
                    let cache_key = (rec.job_key.clone(), rec.harness.clone(), rel_file.clone());
                    if app.cod_preview_cache_key.as_ref() != Some(&cache_key) {
                        let abs = app.snapshot.run_dir.join(&rec.rel_workspace).join(&rel_file);
                        app.cod_preview_content = read_text_file_capped(&abs, 256 * 1024)
                            .unwrap_or_else(|e| format!("(Unable to read {}: {})", rel_file, e));
                        app.cod_preview_cache_key = Some(cache_key);
                    }
                    theme::code_frame().show(ui, |ui| {
                        egui::ScrollArea::both()
                            .id_salt("cod_preview_scroll")
                            .max_height(260.0)
                            .show(ui, |ui| {
                                ui.add(
                                    egui::TextEdit::multiline(&mut app.cod_preview_content.as_str())
                                        .font(egui::TextStyle::Monospace)
                                        .desired_width(f32::INFINITY)
                                        .frame(false),
                                );
                            });
                    });
                }
            });
    });
}

fn find_html_entry(ws_abs: &std::path::Path, files: &[String]) -> PathBuf {
    if let Some(f) = files.iter().find(|f| f.eq_ignore_ascii_case("index.html")) {
        return ws_abs.join(f);
    }
    if let Some(f) = files
        .iter()
        .find(|f| f.to_ascii_lowercase().ends_with("/index.html"))
    {
        return ws_abs.join(f);
    }
    ws_abs.join("index.html")
}

fn verify_rank(c: &CodingVerificationRecord) -> u8 {
    if c.verify_script_ok == Some(true) {
        4
    } else if c.has_html && c.js_syntax_ok == Some(true) {
        3
    } else if c.has_html {
        2
    } else if c.file_count > 0 {
        1
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn test_find_html_entry_and_verify_rank() {
        let ws = Path::new("/ws");
        assert_eq!(
            find_html_entry(ws, &["app.js".into(), "INDEX.HTML".into()]),
            ws.join("INDEX.HTML")
        );
        assert_eq!(
            find_html_entry(ws, &["dist/index.html".into()]),
            ws.join("dist/index.html")
        );
        assert_eq!(find_html_entry(ws, &[]), ws.join("index.html"));

        let mut r = CodingVerificationRecord::default();
        assert_eq!(verify_rank(&r), 0);
        r.file_count = 1;
        assert_eq!(verify_rank(&r), 1);
        r.has_html = true;
        assert_eq!(verify_rank(&r), 2);
        r.js_syntax_ok = Some(true);
        assert_eq!(verify_rank(&r), 3);
        r.verify_script_ok = Some(true);
        assert_eq!(verify_rank(&r), 4);
    }
}
