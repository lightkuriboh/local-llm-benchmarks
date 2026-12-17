use crate::dashboard::theme::{
    self, ACCENT_AMBER, ACCENT_BLUE, ACCENT_CYAN, ACCENT_GREEN, ACCENT_PURPLE, TEXT_MUTED,
};
use crate::dashboard::DashboardApp;
use bench_core::{
    open_in_file_manager, read_text_file_capped, CatalogModelInfo, EngineRecipe, ModelPathInfo,
    ModelRunConfig,
};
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModelDetailTab {
    #[default]
    RunConfig,
    Paths,
    RawConfig,
    SuiteRuns,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RawConfigKind {
    #[default]
    RecipeJson,
    GpuConfigJson,
    ConfigToml,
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
    config_chip: String,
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
            let config_chip = make_config_chip(Some(m), snap.run_config(&m.slug, "llamacpp").or_else(|| snap.run_config(&m.slug, "ollama")));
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
                config_chip,
                path_info,
                catalog: Some(m.clone()),
            });
        }
    }

    for (slug, info) in &snap.model_paths {
        if seen.contains(slug) {
            continue;
        }
        let any_cfg = snap
            .run_configs
            .iter()
            .find(|((s, _), _)| s == slug)
            .map(|(_, c)| c);
        all_rows.push(ModelRow {
            order: all_rows.len() + 1,
            slug: slug.clone(),
            display_name: slug.clone(),
            tier: "unknown".into(),
            architecture: String::new(),
            quantization: String::new(),
            approx_vram_gb: None,
            supports_vision: false,
            config_chip: make_config_chip(None, any_cfg),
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
            ui.strong(format!("Models, Paths & Run Configs ({})", all_rows.len()));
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
                    .hint_text("Search model, config, or path...")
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
                    || r.config_chip.to_ascii_lowercase().contains(&q)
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
                        .min_scrolled_height(180.0)
                        .max_scroll_height(275.0)
                        .cell_layout(egui::Layout::left_to_right(egui::Align::Center))
                        .column(Column::initial(30.0))
                        .column(Column::initial(220.0))
                        .column(Column::initial(88.0))
                        .column(Column::initial(112.0))
                        .column(Column::initial(60.0))
                        .column(Column::initial(42.0))
                        .column(Column::initial(145.0))
                        .column(Column::initial(360.0))
                        .column(Column::remainder().at_least(110.0))
                        .header(24.0, |mut h| {
                            for lbl in [
                                "#",
                                "Model",
                                "Source",
                                "Tier",
                                "Quant",
                                "GiB",
                                "Run Config",
                                "Model File Path",
                                "Actions",
                            ] {
                                h.col(|ui| {
                                    ui.strong(lbl);
                                });
                            }
                        })
                        .body(|body| {
                            body.rows(23.0, rows.len(), |mut row| {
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
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&r.config_chip)
                                                .small()
                                                .monospace()
                                                .color(ACCENT_CYAN),
                                        )
                                        .truncate(),
                                    );
                                });
                                row.col(|ui| {
                                    let col = if r.path_info.is_ollama_only {
                                        ACCENT_PURPLE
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
        app.mod_raw_cache_key = None;
    }

    // Extract owned selection so we can mutate app cleanly below
    let selected_info = app
        .mod_selected_slug
        .as_deref()
        .and_then(|s| all_rows.iter().find(|r| r.slug == s))
        .or_else(|| rows.first().copied())
        .map(|r| {
            (
                r.slug.clone(),
                r.display_name.clone(),
                r.supports_vision,
                r.path_info.clone(),
                r.catalog.clone(),
            )
        });

    ui.add_space(8.0);

    // Bottom tabbed Model Run Inspector
    theme::card_frame().show(ui, |ui| {
        let Some((slug, display_name, supports_vision, path_info, catalog)) = selected_info else {
            ui.label(
                RichText::new("Select a model row above to inspect its full run configuration, file paths, raw JSON/TOML, and suite runs.")
                    .color(TEXT_MUTED),
            );
            return;
        };

        // Header line with badges + primary path
        ui.horizontal_wrapped(|ui| {
            ui.strong(&display_name);
            theme::badge(ui, path_info.source_label(), theme::source_color(&path_info));
            if supports_vision {
                theme::badge(ui, "VISION", ACCENT_GREEN);
            }
            if let Some(cat) = &catalog {
                if !cat.architecture.is_empty() {
                    theme::badge(ui, &cat.architecture, ACCENT_BLUE);
                }
                theme::badge(
                    ui,
                    cat.mode_label(),
                    if cat.use_engine_defaults {
                        theme::ACCENT_SLATE
                    } else {
                        ACCENT_AMBER
                    },
                );
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Path:").small().color(TEXT_MUTED));
            if ui.small_button("Copy").clicked() {
                copy_text = Some((slug.clone(), path_info.primary_path.clone()));
            }
            if let Some(dir) = path_info.parent_dir() {
                if ui.small_button("Open Dir").clicked() {
                    open_dir = Some(dir);
                }
            }
            ui.label(
                RichText::new(&path_info.primary_path)
                    .small()
                    .monospace()
                    .color(theme::source_color(&path_info)),
            );
        });

        ui.add_space(4.0);

        // Sub-tab bar + engine selector
        let engines = app.snapshot.engines_for_model(&slug);
        if app
            .mod_selected_engine
            .as_ref()
            .map(|e| !engines.contains(e))
            .unwrap_or(true)
        {
            app.mod_selected_engine = engines
                .iter()
                .find(|e| e.as_str() == "llamacpp")
                .or_else(|| engines.first())
                .cloned();
            app.mod_raw_cache_key = None;
        }
        let active_engine = app
            .mod_selected_engine
            .clone()
            .unwrap_or_else(|| "llamacpp".into());

        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut app.mod_detail_tab, ModelDetailTab::RunConfig, "Run Config");
            ui.selectable_value(&mut app.mod_detail_tab, ModelDetailTab::Paths, "Paths & Notes");
            ui.selectable_value(
                &mut app.mod_detail_tab,
                ModelDetailTab::RawConfig,
                "Raw (JSON / TOML)",
            );
            ui.selectable_value(&mut app.mod_detail_tab, ModelDetailTab::SuiteRuns, "Suite Runs");

            if !engines.is_empty()
                && matches!(
                    app.mod_detail_tab,
                    ModelDetailTab::RunConfig | ModelDetailTab::RawConfig
                )
            {
                ui.separator();
                ui.label(RichText::new("Engine:").small().color(TEXT_MUTED));
                for eng in &engines {
                    if ui
                        .selectable_label(
                            active_engine == *eng,
                            RichText::new(eng).color(theme::engine_color(eng)),
                        )
                        .clicked()
                    {
                        app.mod_selected_engine = Some(eng.clone());
                        app.mod_raw_cache_key = None;
                    }
                }
            }
        });
        ui.separator();

        let run_cfg = app.snapshot.run_config(&slug, &active_engine).cloned();

        egui::ScrollArea::vertical()
            .id_salt("model_detail_scroll")
            .max_height(360.0)
            .show(ui, |ui| match app.mod_detail_tab {
                ModelDetailTab::RunConfig => show_run_config_tab(
                    app,
                    ui,
                    &slug,
                    &active_engine,
                    catalog.as_ref(),
                    run_cfg.as_ref(),
                    &path_info,
                    &mut copy_text,
                ),
                ModelDetailTab::Paths => show_paths_tab(
                    app,
                    ui,
                    catalog.as_ref(),
                    run_cfg.as_ref(),
                    &path_info,
                    &mut copy_text,
                    &mut open_dir,
                ),
                ModelDetailTab::RawConfig => show_raw_config_tab(
                    app,
                    ui,
                    &slug,
                    &active_engine,
                    run_cfg.as_ref(),
                    &mut copy_text,
                    &mut open_dir,
                ),
                ModelDetailTab::SuiteRuns => show_suite_runs_tab(app, ui, &slug),
            });
    });

    if let Some((lbl, txt)) = copy_text {
        ui.ctx().copy_text(txt);
        app.status_banner = format!("Copied {}", lbl);
    }
    if let Some(dir) = open_dir {
        if let Err(e) = open_in_file_manager(&dir) {
            app.status_banner = format!("Failed to open {}: {}", dir.display(), e);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn show_run_config_tab(
    app: &DashboardApp,
    ui: &mut egui::Ui,
    slug: &str,
    engine: &str,
    catalog: Option<&CatalogModelInfo>,
    run_cfg: Option<&ModelRunConfig>,
    path_info: &ModelPathInfo,
    copy_out: &mut Option<(String, String)>,
) {
    if let Some(rc) = run_cfg {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(rc.short_summary())
                    .small()
                    .strong()
                    .monospace()
                    .color(ACCENT_CYAN),
            );
            if rc.recipe_variant_count > 1 {
                let ctxs: Vec<String> = rc.observed_ctx_sizes.iter().map(|c| c.to_string()).collect();
                theme::badge(
                    ui,
                    &format!(
                        "{} recipe variants (showing latest · ctx: {})",
                        rc.recipe_variant_count,
                        ctxs.join(", ")
                    ),
                    ACCENT_AMBER,
                );
            }
        });
        ui.add_space(6.0);
    } else {
        ui.label(
            RichText::new(format!(
                "No recorded trial recipe for `{}` on `{}` in SQLite (showing catalog settings below).",
                slug, engine
            ))
            .small()
            .color(TEXT_MUTED),
        );
        ui.add_space(6.0);
    }

    // 3-column structured config grid
    ui.columns(3, |cols| {
        // Column 1: Sampling & Catalog
        theme::code_frame().show(&mut cols[0], |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(RichText::new("Sampling & Catalog").small().strong().color(ACCENT_BLUE));
            ui.add_space(4.0);
            egui::Grid::new("cfg_sampling_grid")
                .num_columns(2)
                .spacing([10.0, 3.0])
                .show(ui, |ui| {
                    if let Some(c) = catalog {
                        kv(ui, "mode", c.mode_label());
                        kv_opt_f32(ui, "temperature", c.temperature);
                        kv_opt_f32(ui, "top_p", c.top_p);
                        kv_opt(ui, "top_k", c.top_k);
                        kv_opt_f32(ui, "min_p", c.min_p);
                        kv_opt_f32(ui, "repeat_penalty", c.repeat_penalty);
                        kv_opt_f32(ui, "presence_penalty", c.presence_penalty);
                        kv_opt(ui, "catalog ctx", c.ctx_size);
                        kv(ui, "catalog KV", c.kv_cache_type.as_deref().unwrap_or("-"));
                        kv(
                            ui,
                            "fallback_no_draft",
                            if c.llama_fallback_no_draft { "true" } else { "false" },
                        );
                    }
                    if let Some(rc) = run_cfg {
                        kv(ui, "config_name", &rc.config_name);
                        kv(ui, "model_id", &rc.recorded_model_id);
                        let harnesses_s = if rc.harnesses.is_empty() {
                            "-".to_string()
                        } else {
                            rc.harnesses.join(", ")
                        };
                        kv(ui, "harnesses", &harnesses_s);
                        kv(
                            ui,
                            "trials",
                            &format!("{}/{} succeeded", rc.succeeded_count, rc.trial_count),
                        );
                    }
                });
        });

        // Column 2: Engine Recipe
        theme::code_frame().show(&mut cols[1], |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(
                RichText::new(format!("Engine Recipe ({})", engine))
                    .small()
                    .strong()
                    .color(theme::engine_color(engine)),
            );
            ui.add_space(4.0);
            match run_cfg.and_then(|r| r.recipe.as_ref()) {
                Some(EngineRecipe::LlamaCpp(r)) => {
                    egui::Grid::new("cfg_llama_grid")
                        .num_columns(2)
                        .spacing([10.0, 3.0])
                        .show(ui, |ui| {
                            let ctx_str = if let Some(cat_ctx) = catalog.and_then(|c| c.ctx_size) {
                                if cat_ctx != r.ctx_size {
                                    format!("{} (catalog: {})", r.ctx_size, cat_ctx)
                                } else {
                                    r.ctx_size.to_string()
                                }
                            } else {
                                r.ctx_size.to_string()
                            };
                            kv(ui, "ctx_size", &ctx_str);
                            kv(ui, "n_gpu_layers", &r.n_gpu_layers.to_string());
                            kv(ui, "batch / ubatch", &format!("{} / {}", r.batch_size, r.ubatch_size));
                            kv(ui, "flash_attn", &r.flash_attn);
                            kv(
                                ui,
                                "KV cache (K / V)",
                                &format!(
                                    "{} / {}",
                                    r.cache_type_k.as_deref().unwrap_or("def"),
                                    r.cache_type_v.as_deref().unwrap_or("def")
                                ),
                            );
                            kv(ui, "load_mode", r.load_mode.as_deref().unwrap_or("auto"));
                            kv(ui, "split_mode", r.split_mode.as_deref().unwrap_or("-"));
                            if let Some(ts) = r.tensor_split.as_deref() {
                                kv(ui, "tensor_split", ts);
                            }
                            if r.threads.is_some() || r.threads_batch.is_some() {
                                kv(
                                    ui,
                                    "threads / batch",
                                    &format!(
                                        "{} / {}",
                                        r.threads.map(|v| v.to_string()).unwrap_or_else(|| "auto".into()),
                                        r.threads_batch
                                            .map(|v| v.to_string())
                                            .unwrap_or_else(|| "auto".into())
                                    ),
                                );
                            }
                            kv(ui, "jinja / no_warmup", &format!("{} / {}", r.jinja, r.no_warmup));
                            kv(
                                ui,
                                "mmproj",
                                if r.mmproj_path.is_some() { "attached" } else { "none" },
                            );
                            kv(
                                ui,
                                "draft model",
                                r.spec_draft_model
                                    .as_ref()
                                    .and_then(|p| p.file_name())
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("none"),
                            );
                        });
                    if !r.extra_args.is_empty() {
                        ui.add_space(4.0);
                        ui.label(RichText::new("extra_args:").small().color(TEXT_MUTED));
                        ui.label(
                            RichText::new(r.extra_args.join(" "))
                                .small()
                                .monospace()
                                .color(ACCENT_GREEN),
                        );
                    }
                }
                Some(EngineRecipe::Ollama(r)) => {
                    egui::Grid::new("cfg_ollama_grid")
                        .num_columns(2)
                        .spacing([10.0, 3.0])
                        .show(ui, |ui| {
                            kv_opt(ui, "num_ctx", r.num_ctx);
                            kv_opt(ui, "num_gpu", r.num_gpu);
                            kv_opt(ui, "num_thread", r.num_thread);
                            kv_opt(ui, "main_gpu", r.main_gpu);
                            kv(ui, "keep_alive", &r.keep_alive);
                            kv(
                                ui,
                                "isolated_server",
                                if r.spawn_isolated_server { "true" } else { "false" },
                            );
                            kv(
                                ui,
                                "flush_after_model",
                                if r.flush_after_model { "true" } else { "false" },
                            );
                            kv(ui, "base_url", &r.base_url);
                            let mdir = r
                                .models_dir
                                .as_ref()
                                .map(|p| {
                                    let s = p.to_string_lossy();
                                    if s.contains(".tmp-ollama") {
                                        "ephemeral (.tmp-ollama)".to_string()
                                    } else {
                                        s.into_owned()
                                    }
                                })
                                .unwrap_or_else(|| "default Ollama store".into());
                            kv(ui, "models_dir", &mdir);
                        });
                    if let Some(dirs) = catalog
                        .map(|c| &c.ollama_modelfile_directives)
                        .filter(|d| !d.is_empty())
                    {
                        ui.add_space(4.0);
                        ui.label(RichText::new("Modelfile directives:").small().color(TEXT_MUTED));
                        ui.label(
                            RichText::new(dirs.join("\n"))
                                .small()
                                .monospace()
                                .color(ACCENT_GREEN),
                        );
                    }
                }
                Some(EngineRecipe::Vllm(r)) => {
                    ui.label(RichText::new(format!("vLLM model: {}", r.model)).small().monospace());
                }
                Some(EngineRecipe::Mlx(r)) => {
                    ui.label(RichText::new(format!("MLX model: {}", r.model)).small().monospace());
                }
                None => {
                    if let Some(c) = catalog {
                        if engine == "llamacpp" && !c.llama_extra_args.is_empty() {
                            ui.label(RichText::new("catalog llama_extra_args:").small().color(TEXT_MUTED));
                            ui.label(RichText::new(c.llama_extra_args.join(" ")).small().monospace());
                        } else if engine == "ollama" && !c.ollama_modelfile_directives.is_empty() {
                            ui.label(RichText::new("catalog Modelfile directives:").small().color(TEXT_MUTED));
                            ui.label(
                                RichText::new(c.ollama_modelfile_directives.join("\n"))
                                    .small()
                                    .monospace(),
                            );
                        } else {
                            ui.label(RichText::new("No recorded recipe.").small().color(TEXT_MUTED));
                        }
                    } else {
                        ui.label(RichText::new("No recorded recipe.").small().color(TEXT_MUTED));
                    }
                }
            }
        });

        // Column 3: GPU Config & Run Environment
        theme::code_frame().show(&mut cols[2], |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(RichText::new("GPU Config & Run Env").small().strong().color(ACCENT_AMBER));
            ui.add_space(4.0);
            egui::Grid::new("cfg_gpu_grid")
                .num_columns(2)
                .spacing([10.0, 3.0])
                .show(ui, |ui| {
                    if let Some(g) = run_cfg.and_then(|r| r.gpu_config.as_ref()) {
                        kv(ui, "profile", if g.profile_name.is_empty() { "-" } else { &g.profile_name });
                        kv(ui, "mode", g.mode.as_str());
                        let ids: Vec<String> = g.gpu_indices.iter().map(|i| i.to_string()).collect();
                        let ids_s = if ids.is_empty() {
                            "-".to_string()
                        } else {
                            format!("[{}]", ids.join(", "))
                        };
                        kv(ui, "gpu_indices", &ids_s);
                        kv_opt(ui, "main_gpu", g.main_gpu);
                        kv(ui, "split_mode", g.split_mode.as_deref().unwrap_or("-"));
                        if let Some(ts) = g.tensor_split.as_deref() {
                            kv(ui, "tensor_split", ts);
                        }
                        if let Some(sp) = g.sched_spread {
                            kv(ui, "sched_spread", if sp { "true" } else { "false" });
                        }
                        if let Some(ov) = g.gpu_overhead_mib {
                            kv(ui, "overhead", &format!("{} MiB", ov));
                        }
                        if let Some(fa) = g.flash_attention {
                            kv(ui, "flash_attn", if fa { "true" } else { "false" });
                        }
                        if let Some(kvt) = g.kv_cache_type.as_deref() {
                            kv(ui, "kv_cache_type", kvt);
                        }
                        kv_opt(ui, "num_parallel", g.num_parallel);
                        for (k, v) in &g.extra_env {
                            kv(ui, k, v);
                        }
                    } else {
                        kv(ui, "gpu_config", "none recorded");
                    }
                    let env = &app.snapshot.run_env;
                    if !env.gpu_power_limit_w.is_empty() {
                        kv(ui, "power_limit", &format!("{} W", env.gpu_power_limit_w));
                    }
                    if let Some(cd) = env.cooldown_ms {
                        kv(ui, "cooldown", &format!("{} ms", cd));
                    }
                    if let Some(to) = env.project_timeout_secs {
                        kv(ui, "agent_timeout", &format!("{} s", to));
                    }
                });
        });
    });

    // Reproduce command / snippet
    if let Some(rc) = run_cfg {
        ui.add_space(6.0);
        let cmd = rc.render_reproduce_command(catalog, Some(path_info));
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Reproduce Command / Snippet")
                    .small()
                    .strong()
                    .color(TEXT_MUTED),
            );
            if ui.small_button("Copy Command").clicked() {
                *copy_out = Some((format!("{} ({}) command", slug, engine), cmd.clone()));
            }
        });
        theme::code_frame().show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            let mut ro = cmd.as_str();
            ui.add(
                egui::TextEdit::multiline(&mut ro)
                    .font(egui::TextStyle::Monospace)
                    .desired_rows(if cmd.contains('\n') { 5 } else { 2 })
                    .desired_width(f32::INFINITY)
                    .frame(false),
            );
        });
    }
}

fn show_paths_tab(
    app: &DashboardApp,
    ui: &mut egui::Ui,
    catalog: Option<&CatalogModelInfo>,
    run_cfg: Option<&ModelRunConfig>,
    path_info: &ModelPathInfo,
    copy_out: &mut Option<(String, String)>,
    open_out: &mut Option<PathBuf>,
) {
    egui::Grid::new("model_path_detail_grid")
        .num_columns(3)
        .spacing([10.0, 5.0])
        .show(ui, |ui| {
            path_detail_row(
                ui,
                "Model File",
                &path_info.primary_path,
                path_info.parent_dir(),
                copy_out,
                open_out,
            );
            if let Some(mm) = &path_info.mmproj_path {
                let dir = if mm.starts_with('$') {
                    None
                } else {
                    std::path::Path::new(mm).parent().map(PathBuf::from)
                };
                path_detail_row(ui, "mmproj", mm, dir, copy_out, open_out);
            }
            if let Some(dr) = &path_info.draft_path {
                let dir = if dr.starts_with('$') {
                    None
                } else {
                    std::path::Path::new(dr).parent().map(PathBuf::from)
                };
                path_detail_row(ui, "Draft Model", dr, dir, copy_out, open_out);
            }
            if let Some(rel) = &path_info.rel_path {
                ui.label(RichText::new("Relative").small().color(TEXT_MUTED));
                ui.label("");
                ui.label(RichText::new(rel).small().monospace().color(TEXT_MUTED));
                ui.end_row();
            }
            if let Some(toml_rel) = run_cfg.and_then(|r| r.config_toml_rel.as_deref()) {
                let abs = app.snapshot.run_dir.join(toml_rel);
                path_detail_row(
                    ui,
                    "Config TOML",
                    &abs.to_string_lossy(),
                    Some(abs.clone()),
                    copy_out,
                    open_out,
                );
            }
        });

    if let Some(cat) = catalog {
        ui.add_space(6.0);
        let engines = if cat.engines.is_empty() {
            "-".to_string()
        } else {
            cat.engines.join(", ")
        };
        ui.label(
            RichText::new(format!(
                "Engines: {}  |  Sampling: {}",
                engines,
                cat.sampling_summary()
            ))
            .small()
            .color(ACCENT_CYAN),
        );
        if !cat.readme_notes.trim().is_empty() {
            ui.add_space(4.0);
            ui.label(RichText::new("README / Run Notes:").small().strong());
            ui.label(RichText::new(&cat.readme_notes).small().color(TEXT_MUTED));
        }
    }
}

fn show_raw_config_tab(
    app: &mut DashboardApp,
    ui: &mut egui::Ui,
    slug: &str,
    engine: &str,
    run_cfg: Option<&ModelRunConfig>,
    copy_out: &mut Option<(String, String)>,
    open_out: &mut Option<PathBuf>,
) {
    let toml_rel = run_cfg.and_then(|r| r.config_toml_rel.clone());
    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(&mut app.mod_raw_kind, RawConfigKind::RecipeJson, "recipe_json");
        ui.selectable_value(
            &mut app.mod_raw_kind,
            RawConfigKind::GpuConfigJson,
            "gpu_config_json",
        );
        if toml_rel.is_some() {
            ui.selectable_value(&mut app.mod_raw_kind, RawConfigKind::ConfigToml, "config.toml");
        } else if app.mod_raw_kind == RawConfigKind::ConfigToml {
            app.mod_raw_kind = RawConfigKind::RecipeJson;
        }
        ui.separator();
        if ui.small_button("Copy Raw").clicked() {
            *copy_out = Some((
                format!("raw {:?} for {}", app.mod_raw_kind, slug),
                app.mod_raw_cache_content.clone(),
            ));
        }
        if let Some(rel) = &toml_rel {
            if ui.small_button("Open TOML").clicked() {
                *open_out = Some(app.snapshot.run_dir.join(rel));
            }
        }
    });
    ui.add_space(4.0);

    let key = (slug.to_string(), engine.to_string(), app.mod_raw_kind);
    if app.mod_raw_cache_key.as_ref() != Some(&key) {
        let content = match app.mod_raw_kind {
            RawConfigKind::RecipeJson => run_cfg
                .map(ModelRunConfig::pretty_recipe_json)
                .unwrap_or_else(|| "(no recorded recipe_json)".into()),
            RawConfigKind::GpuConfigJson => run_cfg
                .map(ModelRunConfig::pretty_gpu_config_json)
                .unwrap_or_else(|| "(no recorded gpu_config_json)".into()),
            RawConfigKind::ConfigToml => {
                if let Some(rel) = &toml_rel {
                    read_text_file_capped(&app.snapshot.run_dir.join(rel), 256 * 1024)
                        .unwrap_or_else(|e| format!("(failed reading {}: {})", rel, e))
                } else {
                    "(no TOML file found)".into()
                }
            }
        };
        app.mod_raw_cache_content = content;
        app.mod_raw_cache_key = Some(key);
    }

    theme::code_frame().show(ui, |ui| {
        egui::ScrollArea::both()
            .id_salt("model_raw_cfg_scroll")
            .max_height(260.0)
            .show(ui, |ui| {
                let mut ro = app.mod_raw_cache_content.as_str();
                ui.add(
                    egui::TextEdit::multiline(&mut ro)
                        .font(egui::TextStyle::Monospace)
                        .desired_width(f32::INFINITY)
                        .frame(false),
                );
            });
    });
}

fn show_suite_runs_tab(app: &DashboardApp, ui: &mut egui::Ui, slug: &str) {
    let jobs: Vec<_> = app
        .snapshot
        .jobs
        .iter()
        .filter(|j| j.model_slug == slug)
        .collect();
    if jobs.is_empty() {
        ui.label(
            RichText::new("No suite jobs recorded for this model yet.")
                .small()
                .color(TEXT_MUTED),
        );
        return;
    }
    ui.push_id("model_suite_runs_table", |ui| {
        TableBuilder::new(ui)
            .striped(true)
            .resizable(true)
            .min_scrolled_height(140.0)
            .cell_layout(egui::Layout::left_to_right(egui::Align::Center))
            .column(Column::initial(72.0))
            .column(Column::initial(64.0))
            .column(Column::initial(80.0))
            .column(Column::initial(70.0))
            .column(Column::initial(72.0))
            .column(Column::initial(70.0))
            .column(Column::initial(76.0))
            .column(Column::initial(76.0))
            .column(Column::initial(58.0))
            .column(Column::initial(62.0))
            .column(Column::initial(62.0))
            .column(Column::remainder())
            .header(22.0, |mut h| {
                for lbl in [
                    "Engine",
                    "Suite",
                    "Status",
                    "Dec t/s",
                    "Pre t/s",
                    "TTFT",
                    "Cold Load",
                    "VRAM",
                    "tok/J",
                    "Wall",
                    "Trials",
                    "Note / Error",
                ] {
                    h.col(|ui| {
                        ui.strong(lbl);
                    });
                }
            })
            .body(|body| {
                body.rows(20.0, jobs.len(), |mut row| {
                    let j = jobs[row.index()];
                    row.col(|ui| {
                        ui.label(RichText::new(&j.engine).small().color(theme::engine_color(&j.engine)));
                    });
                    row.col(|ui| {
                        ui.label(RichText::new(&j.suite).small());
                    });
                    row.col(|ui| {
                        ui.label(
                            RichText::new(&j.status)
                                .small()
                                .strong()
                                .color(theme::status_color(&j.status)),
                        );
                    });
                    row.col(|ui| {
                        ui.label(RichText::new(theme::fmt_tps(j.decode_tps)).small().monospace());
                    });
                    row.col(|ui| {
                        ui.label(RichText::new(theme::fmt_tps(j.prefill_tps)).small().monospace());
                    });
                    row.col(|ui| {
                        ui.label(RichText::new(theme::fmt_ms(j.ttft_ms)).small().monospace());
                    });
                    row.col(|ui| {
                        ui.label(RichText::new(theme::fmt_ms(j.cold_load_ms)).small().monospace());
                    });
                    row.col(|ui| {
                        ui.label(RichText::new(theme::fmt_vram_mib(j.peak_vram_mib)).small().monospace());
                    });
                    row.col(|ui| {
                        let s = j.tok_per_joule.map(|v| format!("{:.2}", v)).unwrap_or_else(|| "-".into());
                        ui.label(RichText::new(s).small().monospace());
                    });
                    row.col(|ui| {
                        ui.label(RichText::new(theme::fmt_duration(j.wall_s)).small().monospace());
                    });
                    row.col(|ui| {
                        ui.label(
                            RichText::new(format!("{}/{}", j.trials_succeeded, j.trials_attempted))
                                .small()
                                .monospace(),
                        );
                    });
                    row.col(|ui| {
                        ui.add(
                            egui::Label::new(
                                RichText::new(if j.error_message.is_empty() {
                                    "-"
                                } else {
                                    j.error_message.as_str()
                                })
                                .small()
                                .color(TEXT_MUTED),
                            )
                            .truncate(),
                        );
                    });
                });
            });
    });
}

fn make_config_chip(cat: Option<&CatalogModelInfo>, cfg: Option<&ModelRunConfig>) -> String {
    let ctx = cfg
        .and_then(ModelRunConfig::ctx_size)
        .or_else(|| cat.and_then(|c| c.ctx_size));
    let ctx_s = match ctx {
        Some(c) if c >= 1024 && c % 1024 == 0 => format!("{}k", c / 1024),
        Some(c) => c.to_string(),
        None => "-".into(),
    };
    let kv = cfg
        .map(ModelRunConfig::kv_cache_label)
        .or_else(|| cat.and_then(|c| c.kv_cache_type.clone()))
        .unwrap_or_else(|| "def".into());
    let mode = cat
        .map(|c| if c.use_engine_defaults { "def" } else { "cust" })
        .unwrap_or("-");
    format!("{} · {} · {}", ctx_s, kv, mode)
}

fn kv(ui: &mut egui::Ui, label: &str, value: &str) {
    ui.label(RichText::new(label).small().color(TEXT_MUTED));
    ui.label(RichText::new(value).small().monospace());
    ui.end_row();
}

fn kv_opt<T: std::fmt::Display>(ui: &mut egui::Ui, label: &str, value: Option<T>) {
    let s = value.map(|v| v.to_string()).unwrap_or_else(|| "-".into());
    kv(ui, label, &s);
}

fn kv_opt_f32(ui: &mut egui::Ui, label: &str, value: Option<f32>) {
    let s = value
        .map(|v| {
            let raw = format!("{:.3}", v);
            let t = raw.trim_end_matches('0');
            if let Some(st) = t.strip_suffix('.') {
                format!("{}.0", st)
            } else {
                t.to_string()
            }
        })
        .unwrap_or_else(|| "-".into());
    kv(ui, label, &s);
}

fn path_detail_row(
    ui: &mut egui::Ui,
    label: &str,
    path: &str,
    open_target: Option<PathBuf>,
    copy_out: &mut Option<(String, String)>,
    open_out: &mut Option<PathBuf>,
) {
    ui.label(RichText::new(label).small().color(TEXT_MUTED));
    ui.horizontal(|ui| {
        if ui.small_button("Copy").clicked() {
            *copy_out = Some((label.to_string(), path.to_string()));
        }
        if let Some(target) = open_target {
            if ui.small_button("Open").clicked() {
                *open_out = Some(target);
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
