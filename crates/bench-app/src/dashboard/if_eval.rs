use crate::dashboard::theme::{
    self, ACCENT_AMBER, ACCENT_CYAN, ACCENT_GREEN, ACCENT_RED, TEXT_MUTED,
};
use crate::dashboard::{inspector, DashboardApp};
use bench_core::{open_in_file_manager, read_text_file_capped, IfEvalSummaryRecord};
use eframe::egui::{self, RichText};
use egui_extras::{Column, TableBuilder};
use std::collections::BTreeSet;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IfSortCol {
    Model,
    Engine,
    #[default]
    Total,
    En,
    Vi,
    FinishedPct,
    Exhausted,
    Decode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IfLangFilter {
    #[default]
    All,
    En,
    Vi,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IfVerdictFilter {
    #[default]
    All,
    Pass,
    Fail,
    ThinkingCapped,
}

pub fn show(app: &mut DashboardApp, ui: &mut egui::Ui) {
    // 1. Filters & leaderboard
    let mut tiers = BTreeSet::new();
    let mut engines = BTreeSet::new();
    for s in &app.snapshot.if_summaries {
        tiers.insert(s.tier.clone());
        engines.insert(s.engine.clone());
    }

    theme::card_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.strong("Instruction Following (20 EN + 10 VI)");
            ui.separator();
            egui::ComboBox::from_id_salt("if_engine")
                .selected_text(format!("Engine: {}", app.if_filter_engine))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut app.if_filter_engine, "all".into(), "All engines");
                    for e in &engines {
                        ui.selectable_value(&mut app.if_filter_engine, e.clone(), e);
                    }
                });
            egui::ComboBox::from_id_salt("if_tier")
                .selected_text(if app.if_filter_tier == "all" {
                    "Tier: all".to_string()
                } else {
                    format!("Tier: {}", theme::tier_label(&app.if_filter_tier))
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut app.if_filter_tier, "all".into(), "All tiers");
                    for t in &tiers {
                        ui.selectable_value(
                            &mut app.if_filter_tier,
                            t.clone(),
                            theme::tier_label(t),
                        );
                    }
                });
            ui.add(
                egui::TextEdit::singleline(&mut app.if_search)
                    .hint_text("Search model...")
                    .desired_width(180.0),
            );
        });
    });

    let search_lc = app.if_search.trim().to_ascii_lowercase();
    let mut rows: Vec<IfEvalSummaryRecord> = app
        .snapshot
        .if_summaries
        .iter()
        .filter(|s| {
            (app.if_filter_engine == "all" || s.engine == app.if_filter_engine)
                && (app.if_filter_tier == "all" || s.tier == app.if_filter_tier)
                && (search_lc.is_empty() || s.model_slug.to_ascii_lowercase().contains(&search_lc))
        })
        .cloned()
        .collect();

    rows.sort_by(|a, b| {
        let ord = match app.if_sort_col {
            IfSortCol::Model => a.model_slug.cmp(&b.model_slug),
            IfSortCol::Engine => a.engine.cmp(&b.engine),
            IfSortCol::Total => a
                .total_passed
                .cmp(&b.total_passed)
                .then_with(|| a.decode_tps.total_cmp(&b.decode_tps)),
            IfSortCol::En => a.en_passed.cmp(&b.en_passed),
            IfSortCol::Vi => a.vi_passed.cmp(&b.vi_passed),
            IfSortCol::FinishedPct => a.finished_only_pct().total_cmp(&b.finished_only_pct()),
            IfSortCol::Exhausted => a
                .thinking_exhausted_count
                .cmp(&b.thinking_exhausted_count),
            IfSortCol::Decode => a.decode_tps.total_cmp(&b.decode_tps),
        };
        if app.if_sort_desc { ord.reverse() } else { ord }
    });

    ui.add_space(8.0);

    let mut select_model: Option<(String, String)> = None;
    let mut open_qa_path: Option<PathBuf> = None;

    theme::card_frame().show(ui, |ui| {
        ui.push_id("if_leaderboard_table", |ui| {
            TableBuilder::new(ui)
                .striped(true)
                .resizable(true)
                .min_scrolled_height(180.0)
                .max_scroll_height(240.0)
                .cell_layout(egui::Layout::left_to_right(egui::Align::Center))
                .column(Column::initial(32.0))
                .column(Column::initial(240.0))
                .column(Column::initial(74.0))
                .column(Column::initial(74.0))
                .column(Column::initial(64.0))
                .column(Column::initial(64.0))
                .column(Column::initial(66.0))
                .column(Column::initial(118.0))
                .column(Column::initial(78.0))
                .column(Column::initial(78.0))
                .column(Column::remainder())
                .header(24.0, |mut h| {
                    h.col(|ui| {
                        ui.strong("#");
                    });
                    hdr(&mut h, "Model", IfSortCol::Model, &mut app.if_sort_col, &mut app.if_sort_desc);
                    hdr(&mut h, "Engine", IfSortCol::Engine, &mut app.if_sort_col, &mut app.if_sort_desc);
                    hdr(&mut h, "Total", IfSortCol::Total, &mut app.if_sort_col, &mut app.if_sort_desc);
                    hdr(&mut h, "EN", IfSortCol::En, &mut app.if_sort_col, &mut app.if_sort_desc);
                    hdr(&mut h, "VI", IfSortCol::Vi, &mut app.if_sort_col, &mut app.if_sort_desc);
                    h.col(|ui| {
                        ui.strong("Pass %");
                    });
                    hdr(&mut h, "Finished-Only", IfSortCol::FinishedPct, &mut app.if_sort_col, &mut app.if_sort_desc);
                    hdr(&mut h, "Think-Cap", IfSortCol::Exhausted, &mut app.if_sort_col, &mut app.if_sort_desc);
                    hdr(&mut h, "Dec t/s", IfSortCol::Decode, &mut app.if_sort_col, &mut app.if_sort_desc);
                    h.col(|ui| {
                        ui.strong("Actions");
                    });
                })
                .body(|body| {
                    body.rows(22.0, rows.len(), |mut row| {
                        let idx = row.index();
                        let s = &rows[idx];
                        let is_selected = app.if_selected_key.as_ref()
                            == Some(&(s.model_slug.clone(), s.engine.clone()));
                        row.set_selected(is_selected);

                        row.col(|ui| {
                            ui.label(RichText::new(format!("{}", idx + 1)).small().color(TEXT_MUTED));
                        });
                        row.col(|ui| {
                            let resp = ui
                                .selectable_label(is_selected, RichText::new(&s.model_slug).small());
                            if resp.clicked() {
                                select_model = Some((s.model_slug.clone(), s.engine.clone()));
                            }
                            if let Some(info) = app.snapshot.model_path_info(&s.model_slug) {
                                resp.on_hover_text(theme::model_path_tooltip(info));
                            }
                        });
                        row.col(|ui| {
                            ui.label(
                                RichText::new(&s.engine)
                                    .small()
                                    .color(theme::engine_color(&s.engine)),
                            );
                        });
                        row.col(|ui| {
                            let col = if s.pass_rate_pct >= 85.0 {
                                ACCENT_GREEN
                            } else if s.pass_rate_pct >= 60.0 {
                                ACCENT_AMBER
                            } else {
                                ACCENT_RED
                            };
                            ui.label(
                                RichText::new(format!("{}/{}", s.total_passed, s.total_prompts))
                                    .small()
                                    .strong()
                                    .monospace()
                                    .color(col),
                            );
                        });
                        row.col(|ui| {
                            ui.label(
                                RichText::new(format!("{}/{}", s.en_passed, s.en_total))
                                    .small()
                                    .monospace(),
                            );
                        });
                        row.col(|ui| {
                            ui.label(
                                RichText::new(format!("{}/{}", s.vi_passed, s.vi_total))
                                    .small()
                                    .monospace(),
                            );
                        });
                        row.col(|ui| {
                            ui.label(
                                RichText::new(format!("{:.1}%", s.pass_rate_pct))
                                    .small()
                                    .monospace(),
                            );
                        });
                        row.col(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "{}/{} ({:.0}%)",
                                    s.finished_only_passed,
                                    s.finished_only_total,
                                    s.finished_only_pct()
                                ))
                                .small()
                                .monospace()
                                .color(ACCENT_CYAN),
                            );
                        });
                        row.col(|ui| {
                            let col = if s.thinking_exhausted_count == 0 {
                                TEXT_MUTED
                            } else {
                                ACCENT_AMBER
                            };
                            ui.label(
                                RichText::new(format!("{}", s.thinking_exhausted_count))
                                    .small()
                                    .monospace()
                                    .color(col),
                            );
                        });
                        row.col(|ui| {
                            ui.label(
                                RichText::new(theme::fmt_tps(s.decode_tps))
                                    .small()
                                    .monospace(),
                            );
                        });
                        row.col(|ui| {
                            ui.horizontal(|ui| {
                                if ui.small_button("Inspect").clicked() {
                                    select_model = Some((s.model_slug.clone(), s.engine.clone()));
                                }
                                if !s.rel_qa_md.is_empty() && ui.small_button("QA.md").clicked() {
                                    open_qa_path = Some(app.snapshot.run_dir.join(&s.rel_qa_md));
                                }
                            });
                        });
                    });
                });
        });
    });

    if let Some((slug, eng)) = select_model {
        app.select_if_model(slug, eng);
    }
    if let Some(p) = open_qa_path {
        if let Err(e) = open_in_file_manager(&p) {
            app.status_banner = format!("Failed to open QA report: {}", e);
        }
    }

    ui.add_space(8.0);

    // 2. Master-detail 30-prompt inspector
    theme::card_frame().show(ui, |ui| {
        let Some((sel_slug, sel_eng)) = app.if_selected_key.clone() else {
            ui.label(
                RichText::new("Select a model row above to inspect all 30 EN/VI prompts, deterministic checks, and verbatim prompt/response pairs.")
                    .color(TEXT_MUTED),
            );
            return;
        };

        let sel_summary = app
            .snapshot
            .if_summaries
            .iter()
            .find(|s| s.model_slug == sel_slug && s.engine == sel_eng)
            .cloned();

        ui.horizontal_wrapped(|ui| {
            ui.strong(format!("Prompt Inspector: {} [{}]", sel_slug, sel_eng));
            ui.separator();
            ui.selectable_value(&mut app.if_lang_filter, IfLangFilter::All, "All");
            ui.selectable_value(&mut app.if_lang_filter, IfLangFilter::En, "EN");
            ui.selectable_value(&mut app.if_lang_filter, IfLangFilter::Vi, "VI");
            ui.separator();
            ui.selectable_value(&mut app.if_verdict_filter, IfVerdictFilter::All, "All");
            ui.selectable_value(&mut app.if_verdict_filter, IfVerdictFilter::Pass, "PASS");
            ui.selectable_value(&mut app.if_verdict_filter, IfVerdictFilter::Fail, "FAIL");
            ui.selectable_value(
                &mut app.if_verdict_filter,
                IfVerdictFilter::ThinkingCapped,
                "Thinking-Capped",
            );
            if app.if_items_loading {
                ui.spinner();
            }
        });
        if let Some(info) = app.snapshot.model_path_info(&sel_slug).cloned() {
            let mut open_cfg = false;
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Path:").small().color(TEXT_MUTED));
                if ui.small_button("Copy").clicked() {
                    ui.ctx().copy_text(info.primary_path.clone());
                    app.status_banner = format!("Copied model path for {}", sel_slug);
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
                app.open_model_config(sel_slug.clone(), Some(sel_eng.clone()));
            }
        }
        ui.add_space(6.0);

        let filtered_indices: Vec<usize> = app
            .if_items
            .iter()
            .enumerate()
            .filter(|(_, item)| {
                let lang_ok = match app.if_lang_filter {
                    IfLangFilter::All => true,
                    IfLangFilter::En => item.language.eq_ignore_ascii_case("en"),
                    IfLangFilter::Vi => item.language.eq_ignore_ascii_case("vi"),
                };
                let verdict_ok = match app.if_verdict_filter {
                    IfVerdictFilter::All => true,
                    IfVerdictFilter::Pass => item.passed,
                    IfVerdictFilter::Fail => !item.passed && !item.is_thinking_exhausted(),
                    IfVerdictFilter::ThinkingCapped => item.is_thinking_exhausted(),
                };
                lang_ok && verdict_ok
            })
            .map(|(i, _)| i)
            .collect();

        ui.columns(2, |cols| {
            // Left list of prompts
            egui::ScrollArea::vertical()
                .id_salt("if_prompt_list_scroll")
                .max_height(300.0)
                .show(&mut cols[0], |ui| {
                    if filtered_indices.is_empty() {
                        ui.label(
                            RichText::new("No prompts match the current filters.")
                                .small()
                                .color(TEXT_MUTED),
                        );
                    }
                    for &i in &filtered_indices {
                        let item = &app.if_items[i];
                        let selected = app.if_selected_prompt_id.as_deref() == Some(&item.prompt_id);
                        let (tag, col) = if item.passed {
                            ("PASS", ACCENT_GREEN)
                        } else if item.is_thinking_exhausted() {
                            ("CAP ", ACCENT_AMBER)
                        } else {
                            ("FAIL", ACCENT_RED)
                        };
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(tag).small().strong().monospace().color(col));
                            let title = if item.title.is_empty() {
                                item.prompt_id.as_str()
                            } else {
                                item.title.as_str()
                            };
                            if ui.selectable_label(selected, RichText::new(title).small()).clicked() {
                                app.if_selected_prompt_id = Some(item.prompt_id.clone());
                            }
                        });
                    }
                });

            // Right detail pane
            cols[1].vertical(|ui| {
                let selected_item = app
                    .if_selected_prompt_id
                    .as_deref()
                    .and_then(|pid| app.if_items.iter().find(|i| i.prompt_id == pid))
                    .or_else(|| filtered_indices.first().map(|&i| &app.if_items[i]))
                    .cloned();

                let Some(item) = selected_item else {
                    ui.label(RichText::new("No prompt selected.").small().color(TEXT_MUTED));
                    return;
                };

                ui.horizontal_wrapped(|ui| {
                    if item.passed {
                        theme::badge(ui, "PASS", ACCENT_GREEN);
                    } else if item.is_thinking_exhausted() {
                        theme::badge(ui, "THINKING-CAPPED", ACCENT_AMBER);
                    } else {
                        theme::badge(ui, "FAIL", ACCENT_RED);
                    }
                    ui.strong(format!("{} — {}", item.prompt_id, item.title));
                });
                ui.label(
                    RichText::new(format!(
                        "{}  |  tokens: {} (think ~{})  |  chars: {}  |  stop: {}",
                        item.summary,
                        item.completion_tokens,
                        item.reasoning_tokens_est,
                        item.response_chars,
                        if item.stop_reason.is_empty() { "-" } else { &item.stop_reason }
                    ))
                    .small()
                    .color(TEXT_MUTED),
                );
                ui.add_space(4.0);

                // Checks breakdown
                if !item.checks.is_empty() {
                    egui::CollapsingHeader::new(format!(
                        "Verification Checks ({}/{} passed)",
                        item.checks.iter().filter(|c| c.ok).count(),
                        item.checks.len()
                    ))
                    .id_salt("if_checks_hdr")
                    .default_open(!item.passed)
                    .show(ui, |ui| {
                        for chk in &item.checks {
                            ui.horizontal_wrapped(|ui| {
                                let (mark, col) = if chk.ok {
                                    ("[OK]", ACCENT_GREEN)
                                } else {
                                    ("[X] ", ACCENT_RED)
                                };
                                ui.label(RichText::new(mark).small().monospace().color(col));
                                ui.label(RichText::new(&chk.name).small().strong());
                                if !chk.detail.is_empty() {
                                    ui.label(
                                        RichText::new(format!("— {}", chk.detail))
                                            .small()
                                            .color(TEXT_MUTED),
                                    );
                                }
                            });
                        }
                    });
                    ui.add_space(4.0);
                }

                // Lazy-load verbatim prompt.md & response.md
                let prompt_dir = {
                    let base_dir = sel_summary
                        .as_ref()
                        .and_then(|s| {
                            if s.rel_qa_md.is_empty() {
                                None
                            } else {
                                app.snapshot
                                    .run_dir
                                    .join(&s.rel_qa_md)
                                    .parent()
                                    .map(|p| p.to_path_buf())
                            }
                        })
                        .unwrap_or_else(|| {
                            let slug_fs = sel_summary
                                .as_ref()
                                .filter(|s| !s.model_slug_fs.is_empty())
                                .map(|s| s.model_slug_fs.clone())
                                .unwrap_or_else(|| sel_slug.clone());
                            app.snapshot
                                .run_dir
                                .join("models")
                                .join(slug_fs)
                                .join(&sel_eng)
                                .join("rtx3090")
                                .join("direct")
                        });
                    base_dir.join(item.prompt_id.replace('_', "-"))
                };
                let prompt_dir_str = prompt_dir.to_string_lossy().into_owned();
                inspector::show_inline_annotation_strip(
                    app,
                    ui,
                    &format!("if_ann_{}_{}_{}", sel_slug, sel_eng, item.prompt_id),
                    &prompt_dir_str,
                    "trial",
                    "Rating:",
                );
                ui.add_space(4.0);

                let cache_key = (sel_slug.clone(), sel_eng.clone(), item.prompt_id.clone());
                if app.if_text_cache_key.as_ref() != Some(&cache_key) {
                    app.if_cached_prompt = read_text_file_capped(&prompt_dir.join("prompt.md"), 64 * 1024)
                        .unwrap_or_else(|_| "(prompt.md not found on disk)".into());
                    app.if_cached_response = read_text_file_capped(&prompt_dir.join("response.md"), 128 * 1024)
                        .unwrap_or_else(|_| "(response.md not found on disk)".into());
                    app.if_text_cache_key = Some(cache_key);
                }

                egui::ScrollArea::vertical()
                    .id_salt("if_qa_text_scroll")
                    .max_height(210.0)
                    .show(ui, |ui| {
                        ui.label(RichText::new("Prompt").small().strong().color(ACCENT_CYAN));
                        theme::code_frame().show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.add(
                                egui::TextEdit::multiline(&mut app.if_cached_prompt.as_str())
                                    .font(egui::TextStyle::Body)
                                    .desired_width(f32::INFINITY)
                                    .frame(false),
                            );
                        });
                        ui.add_space(4.0);
                        ui.label(RichText::new("Response").small().strong().color(ACCENT_GREEN));
                        theme::code_frame().show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.add(
                                egui::TextEdit::multiline(&mut app.if_cached_response.as_str())
                                    .font(egui::TextStyle::Monospace)
                                    .desired_width(f32::INFINITY)
                                    .frame(false),
                            );
                        });
                    });
            });
        });
    });
}

fn hdr(
    header: &mut egui_extras::TableRow<'_, '_>,
    label: &str,
    col: IfSortCol,
    active: &mut IfSortCol,
    desc: &mut bool,
) {
    header.col(|ui| {
        let ind = theme::sort_indicator(*active == col, *desc);
        if ui
            .button(RichText::new(format!("{}{}", label, ind)).small().strong())
            .clicked()
        {
            if *active == col {
                *desc = !*desc;
            } else {
                *active = col;
                *desc = !matches!(col, IfSortCol::Model | IfSortCol::Engine);
            }
        }
    });
}
