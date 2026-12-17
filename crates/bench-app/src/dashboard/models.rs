use crate::dashboard::theme::{self, ACCENT_BLUE, ACCENT_CYAN, ACCENT_GREEN, TEXT_MUTED};
use crate::dashboard::DashboardApp;
use bench_core::{open_in_file_manager, CatalogModelInfo, ModelPathInfo};
use eframe::egui::{self, RichText};
use egui_extras::{Column, TableBuilder};
use std::collections::BTreeSet;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModelSourceFilter {
    #[default]
    All,
    Ollama,
    LocalGguf,
    ExtHdd,
}

impl ModelSourceFilter {
    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All sources",
            Self::Ollama => "Ollama (/ollama/...)",
            Self::LocalGguf => "Local GGUF",
            Self::ExtHdd => "External HDD",
        }
    }

    fn matches(self, info: &ModelPathInfo) -> bool {
        match self {
            Self::All => true,
            Self::Ollama => info.is_ollama_only,
            Self::LocalGguf => !info.is_ollama_only && info.source_kind != "ext_gguf",
            Self::ExtHdd => !info.is_ollama_only && info.source_kind == "ext_gguf",
        }
    }
}

struct ModelRow {
    order: usize,
    slug: String,
    display_name: String,
    tier: String,
    architecture: String,
    quantization: String,
    approx_vram_gb: Option<f64>,
    supports_vision: bool,
    path_info: ModelPathInfo,
    catalog: Option<CatalogModelInfo>,
}

pub fn show(app: &mut DashboardApp, ui: &mut egui::Ui) {
    let snap = &app.snapshot;

    let mut all_rows: Vec<ModelRow> = Vec::new();
    let mut seen = BTreeSet::new();

    if let Some(meta) = &snap.meta {
        for (idx, m) in meta.catalog.iter().enumerate() {
            seen.insert(m.slug.clone());
            let path_info = snap
                .model_paths
                .get(&m.slug)
                .cloned()
                .unwrap_or_else(|| ModelPathInfo {
                    primary_path: m.slug.clone(),
                    source_kind: m.source_kind.clone(),
                    ..Default::default()
                });
            all_rows.push(ModelRow {
                order: idx + 1,
                slug: m.slug.clone(),
                display_name: if m.display_name.is_empty() {
                    m.slug.clone()
                } else {
                    m.display_name.clone()
                },
                tier: m.tier.clone(),
                architecture: m.architecture.clone(),
                quantization: m.quantization.clone(),
                approx_vram_gb: m.approx_vram_gb,
                supports_vision: m.supports_vision,
                path_info,
                catalog: Some(m.clone()),
            });
        }
    }

    for (slug, info) in &snap.model_paths {
        if seen.contains(slug) {
            continue;
        }
        all_rows.push(ModelRow {
            order: all_rows.len() + 1,
            slug: slug.clone(),
            display_name: slug.clone(),
            tier: "unknown".into(),
            architecture: String::new(),
            quantization: String::new(),
            approx_vram_gb: None,
            supports_vision: false,
            path_info: info.clone(),
            catalog: None,
        });
    }

    let mut tiers = BTreeSet::new();
    for r in &all_rows {
        tiers.insert(r.tier.clone());
    }

    let ollama_cnt = all_rows.iter().filter(|r| r.path_info.is_ollama_only).count();
    let ext_cnt = all_rows
        .iter()
        .filter(|r| !r.path_info.is_ollama_only && r.path_info.source_kind == "ext_gguf")
        .count();
    let local_cnt = all_rows.len().saturating_sub(ollama_cnt + ext_cnt);

    // Filter bar
    theme::card_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.strong(format!("Models & File Paths ({})", all_rows.len()));
            ui.separator();

            egui::ComboBox::from_id_salt("mod_source")
                .selected_text(app.mod_filter_source.label())
                .show_ui(ui, |ui| {
                    for f in [
                        ModelSourceFilter::All,
                        ModelSourceFilter::Ollama,
                        ModelSourceFilter::LocalGguf,
                        ModelSourceFilter::ExtHdd,
                    ] {
                        ui.selectable_value(&mut app.mod_filter_source, f, f.label());
                    }
                });

            egui::ComboBox::from_id_salt("mod_tier")
                .selected_text(if app.mod_filter_tier == "all" {
                    "Tier: all".to_string()
                } else {
                    format!("Tier: {}", theme::tier_label(&app.mod_filter_tier))
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut app.mod_filter_tier, "all".into(), "All tiers");
                    for t in &tiers {
                        ui.selectable_value(
                            &mut app.mod_filter_tier,
                            t.clone(),
                            theme::tier_label(t),
                        );
                    }
                });

            ui.add(
                egui::TextEdit::singleline(&mut app.mod_search)
                    .hint_text("Search model or path...")
                    .desired_width(240.0),
            );

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(format!(
                        "{} local · {} ext HDD · {} /ollama/...",
                        local_cnt, ext_cnt, ollama_cnt
                    ))
                    .small()
                    .color(TEXT_MUTED),
                );
            });
        });
    });

    let q = app.mod_search.trim().to_ascii_lowercase();
    let rows: Vec<&ModelRow> = all_rows
        .iter()
        .filter(|r| {
            app.mod_filter_source.matches(&r.path_info)
                && (app.mod_filter_tier == "all" || r.tier == app.mod_filter_tier)
                && (q.is_empty()
                    || r.slug.to_ascii_lowercase().contains(&q)
                    || r.display_name.to_ascii_lowercase().contains(&q)
                    || r.quantization.to_ascii_lowercase().contains(&q)
                    || r.architecture.to_ascii_lowercase().contains(&q)
                    || r.path_info.primary_path.to_ascii_lowercase().contains(&q))
        })
        .collect();

    ui.add_space(8.0);

    let mut select_slug: Option<String> = None;
    let mut copy_text: Option<(String, String)> = None;
    let mut open_dir: Option<PathBuf> = None;

    theme::card_frame().show(ui, |ui| {
        if rows.is_empty() {
            ui.label(
                RichText::new("No models match the current filter.")
                    .small()
                    .color(TEXT_MUTED),
            );
            return;
        }
        ui.push_id("models_paths_table", |ui| {
            egui::ScrollArea::horizontal()
                .id_salt("models_table_hscroll")
                .show(ui, |ui| {
                    TableBuilder::new(ui)
                        .striped(true)
                        .resizable(true)
                        .min_scrolled_height(260.0)
                        .max_scroll_height(430.0)
                        .cell_layout(egui::Layout::left_to_right(egui::Align::Center))
                        .column(Column::initial(32.0))
                        .column(Column::initial(225.0))
                        .column(Column::initial(92.0))
                        .column(Column::initial(118.0))
                        .column(Column::initial(64.0))
                        .column(Column::initial(48.0))
                        .column(Column::initial(470.0))
                        .column(Column::remainder().at_least(115.0))
                        .header(24.0, |mut h| {
                            for lbl in [
                                "#",
                                "Model",
                                "Source",
                                "Tier",
                                "Quant",
                                "GiB",
                                "Model File Path",
                                "Actions",
                            ] {
                                h.col(|ui| {
                                    ui.strong(lbl);
                                });
                            }
                        })
                        .body(|body| {
                            body.rows(24.0, rows.len(), |mut row| {
                                let r = rows[row.index()];
                                let selected = app.mod_selected_slug.as_deref() == Some(&r.slug);
                                row.set_selected(selected);

                                row.col(|ui| {
                                    ui.label(
                                        RichText::new(format!("{}", r.order))
                                            .small()
                                            .color(TEXT_MUTED),
                                    );
                                });
                                row.col(|ui| {
                                    let resp = ui.selectable_label(
                                        selected,
                                        RichText::new(&r.slug).small(),
                                    );
                                    if resp.clicked() {
                                        select_slug = Some(r.slug.clone());
                                    }
                                    if r.display_name != r.slug {
                                        resp.on_hover_text(&r.display_name);
                                    }
                                });
                                row.col(|ui| {
                                    theme::badge(
                                        ui,
                                        r.path_info.source_label(),
                                        theme::source_color(&r.path_info),
                                    );
                                });
                                row.col(|ui| {
                                    ui.label(
                                        RichText::new(theme::tier_label(&r.tier))
                                            .small()
                                            .color(TEXT_MUTED),
                                    );
                                });
                                row.col(|ui| {
                                    let qtxt = if r.quantization.is_empty() {
                                        "-"
                                    } else {
                                        r.quantization.as_str()
                                    };
                                    ui.label(RichText::new(qtxt).small().monospace());
                                });
                                row.col(|ui| {
                                    let sz = r
                                        .approx_vram_gb
                                        .map(|v| format!("{:.1}", v))
                                        .unwrap_or_else(|| "-".into());
                                    ui.label(RichText::new(sz).small().monospace());
                                });
                                row.col(|ui| {
                                    let col = if r.path_info.is_ollama_only {
                                        theme::ACCENT_PURPLE
                                    } else {
                                        theme::TEXT_PRIMARY
                                    };
                                    let resp = ui.add(
                                        egui::Label::new(
                                            RichText::new(&r.path_info.primary_path)
                                                .small()
                                                .monospace()
                                                .color(col),
                                        )
                                        .truncate(),
                                    );
                                    resp.on_hover_text(theme::model_path_tooltip(&r.path_info));
                                });
                                row.col(|ui| {
                                    ui.horizontal(|ui| {
                                        if ui.small_button("Copy").clicked() {
                                            copy_text = Some((
                                                r.slug.clone(),
                                                r.path_info.primary_path.clone(),
                                            ));
                                        }
                                        if let Some(dir) = r.path_info.parent_dir() {
                                            if ui.small_button("Open Dir").clicked() {
                                                open_dir = Some(dir);
                                            }
                                        }
                                    });
                                });
                            });
                        });
                });
        });
    });

    if let Some(slug) = select_slug {
        app.mod_selected_slug = Some(slug);
    }

    // Selected model details (full unwrapped primary / mmproj / draft paths + metadata)
    ui.add_space(8.0);
    theme::card_frame().show(ui, |ui| {
        let selected_row = app
            .mod_selected_slug
            .as_deref()
            .and_then(|s| all_rows.iter().find(|r| r.slug == s))
            .or_else(|| rows.first().copied());

        let Some(r) = selected_row else {
            ui.label(
                RichText::new("Select a model row above to inspect full file paths (model, mmproj, draft) and run configuration.")
                    .color(TEXT_MUTED),
            );
            return;
        };

        ui.horizontal_wrapped(|ui| {
            ui.strong(&r.display_name);
            theme::badge(
                ui,
                r.path_info.source_label(),
                theme::source_color(&r.path_info),
            );
            if r.supports_vision {
                theme::badge(ui, "VISION", ACCENT_GREEN);
            }
            if let Some(cat) = &r.catalog {
                if !cat.architecture.is_empty() {
                    theme::badge(ui, &cat.architecture, ACCENT_BLUE);
                }
            }
        });
        ui.add_space(6.0);

        egui::Grid::new("model_path_detail_grid")
            .num_columns(3)
            .spacing([10.0, 5.0])
            .show(ui, |ui| {
                path_detail_row(
                    ui,
                    "Model File",
                    &r.path_info.primary_path,
                    r.path_info.parent_dir(),
                    &mut copy_text,
                    &mut open_dir,
                );
                if let Some(mm) = &r.path_info.mmproj_path {
                    let dir = if mm.starts_with('$') {
                        None
                    } else {
                        std::path::Path::new(mm).parent().map(PathBuf::from)
                    };
                    path_detail_row(ui, "mmproj", mm, dir, &mut copy_text, &mut open_dir);
                }
                if let Some(dr) = &r.path_info.draft_path {
                    let dir = if dr.starts_with('$') {
                        None
                    } else {
                        std::path::Path::new(dr).parent().map(PathBuf::from)
                    };
                    path_detail_row(ui, "Draft Model", dr, dir, &mut copy_text, &mut open_dir);
                }
                if let Some(rel) = &r.path_info.rel_path {
                    ui.label(RichText::new("Relative").small().color(TEXT_MUTED));
                    ui.label(RichText::new(rel).small().monospace().color(TEXT_MUTED));
                    ui.label("");
                    ui.end_row();
                }
            });

        if let Some(cat) = &r.catalog {
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                let engines = if cat.engines.is_empty() {
                    "-".to_string()
                } else {
                    cat.engines.join(", ")
                };
                let ctx = cat
                    .ctx_size
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "-".into());
                let kv = cat.kv_cache_type.as_deref().unwrap_or("default");
                let mode = if cat.use_engine_defaults {
                    "engine defaults"
                } else {
                    "custom README"
                };
                ui.label(
                    RichText::new(format!(
                        "Engines: {}  |  Ctx: {}  |  KV: {}  |  Mode: {}",
                        engines, ctx, kv, mode
                    ))
                    .small()
                    .color(ACCENT_CYAN),
                );
            });
            if !cat.readme_notes.trim().is_empty() {
                ui.add_space(3.0);
                ui.label(
                    RichText::new(&cat.readme_notes)
                        .small()
                        .color(TEXT_MUTED),
                );
            }
        }
    });

    if let Some((lbl, txt)) = copy_text {
        ui.ctx().copy_text(txt);
        app.status_banner = format!("Copied path for {}", lbl);
    }
    if let Some(dir) = open_dir {
        if let Err(e) = open_in_file_manager(&dir) {
            app.status_banner = format!("Failed to open {}: {}", dir.display(), e);
        }
    }
}

fn path_detail_row(
    ui: &mut egui::Ui,
    label: &str,
    path: &str,
    openable_dir: Option<PathBuf>,
    copy_out: &mut Option<(String, String)>,
    open_out: &mut Option<PathBuf>,
) {
    ui.label(RichText::new(label).small().color(TEXT_MUTED));
    ui.horizontal(|ui| {
        if ui.small_button("Copy").clicked() {
            *copy_out = Some((label.to_string(), path.to_string()));
        }
        if let Some(dir) = openable_dir {
            if ui.small_button("Open Dir").clicked() {
                *open_out = Some(dir);
            }
        }
    });
    let mut ro = path;
    ui.add(
        egui::TextEdit::singleline(&mut ro)
            .font(egui::TextStyle::Monospace)
            .desired_width(f32::INFINITY)
            .frame(false),
    );
    ui.end_row();
}
