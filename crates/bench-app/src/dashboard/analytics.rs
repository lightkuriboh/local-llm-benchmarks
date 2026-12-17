use crate::dashboard::theme::{
    self, ACCENT_AMBER, ACCENT_BLUE, ACCENT_CYAN, ACCENT_GREEN, ACCENT_RED, TEXT_MUTED,
};
use crate::dashboard::DashboardApp;
use bench_core::SuiteJobRecord;
use eframe::egui::{self, RichText};
use egui_extras::{Column, TableBuilder};
use egui_plot::{Bar, BarChart, Legend, Plot, PlotPoints, Points};
use std::collections::{BTreeSet, HashMap};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AnalyticsMetric {
    #[default]
    DecodeTps,
    PrefillTps,
    TtftMs,
    ColdLoadMs,
    PeakVramMib,
    TokPerJoule,
}

impl AnalyticsMetric {
    pub fn label(self) -> &'static str {
        match self {
            Self::DecodeTps => "Decode tok/s",
            Self::PrefillTps => "Prefill tok/s",
            Self::TtftMs => "TTFT (ms)",
            Self::ColdLoadMs => "Cold Load (ms)",
            Self::PeakVramMib => "Peak VRAM (MiB)",
            Self::TokPerJoule => "Efficiency (tok/J)",
        }
    }

    pub fn value(self, j: &SuiteJobRecord) -> f64 {
        match self {
            Self::DecodeTps => j.decode_tps,
            Self::PrefillTps => j.prefill_tps,
            Self::TtftMs => j.ttft_ms,
            Self::ColdLoadMs => j.cold_load_ms,
            Self::PeakVramMib => j.peak_vram_mib,
            Self::TokPerJoule => j.tok_per_joule.unwrap_or(0.0),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScatterYAxis {
    #[default]
    IfScore,
    PeakVramGib,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AnalyticsSortCol {
    Order,
    Model,
    Engine,
    Suite,
    Status,
    #[default]
    Decode,
    Prefill,
    Ttft,
    ColdLoad,
    Vram,
    TokPerJ,
    Wall,
}

pub fn show(app: &mut DashboardApp, ui: &mut egui::Ui) {
    let snap = &app.snapshot;

    // Collect distinct filter choices
    let mut tiers: BTreeSet<String> = BTreeSet::new();
    let mut engines: BTreeSet<String> = BTreeSet::new();
    let mut suites: BTreeSet<String> = BTreeSet::new();
    let mut statuses: BTreeSet<String> = BTreeSet::new();
    for j in &snap.jobs {
        tiers.insert(j.tier.clone());
        engines.insert(j.engine.clone());
        suites.insert(j.suite.clone());
        statuses.insert(j.status.clone());
    }

    // Filter bar
    theme::card_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Filters:").strong());

            egui::ComboBox::from_id_salt("an_suite")
                .selected_text(format!("Suite: {}", app.an_filter_suite))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut app.an_filter_suite, "all".into(), "All suites");
                    for s in &suites {
                        ui.selectable_value(&mut app.an_filter_suite, s.clone(), s);
                    }
                });

            egui::ComboBox::from_id_salt("an_engine")
                .selected_text(format!("Engine: {}", app.an_filter_engine))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut app.an_filter_engine, "all".into(), "All engines");
                    for e in &engines {
                        ui.selectable_value(&mut app.an_filter_engine, e.clone(), e);
                    }
                });

            egui::ComboBox::from_id_salt("an_tier")
                .selected_text(if app.an_filter_tier == "all" {
                    "Tier: all".to_string()
                } else {
                    format!("Tier: {}", theme::tier_label(&app.an_filter_tier))
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut app.an_filter_tier, "all".into(), "All tiers");
                    for t in &tiers {
                        ui.selectable_value(
                            &mut app.an_filter_tier,
                            t.clone(),
                            theme::tier_label(t),
                        );
                    }
                });

            egui::ComboBox::from_id_salt("an_status")
                .selected_text(format!("Status: {}", app.an_filter_status))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut app.an_filter_status, "all".into(), "All statuses");
                    for st in &statuses {
                        ui.selectable_value(&mut app.an_filter_status, st.clone(), st);
                    }
                });

            ui.add(
                egui::TextEdit::singleline(&mut app.an_search)
                    .hint_text("Search model...")
                    .desired_width(180.0),
            );
        });
    });

    let search_lc = app.an_search.trim().to_ascii_lowercase();
    let mut rows: Vec<&SuiteJobRecord> = snap
        .jobs
        .iter()
        .filter(|j| {
            (app.an_filter_suite == "all" || j.suite == app.an_filter_suite)
                && (app.an_filter_engine == "all" || j.engine == app.an_filter_engine)
                && (app.an_filter_tier == "all" || j.tier == app.an_filter_tier)
                && (app.an_filter_status == "all" || j.status == app.an_filter_status)
                && (search_lc.is_empty()
                    || j.model_slug.to_ascii_lowercase().contains(&search_lc)
                    || j.display_name.to_ascii_lowercase().contains(&search_lc))
        })
        .collect();

    sort_jobs(&mut rows, app.an_sort_col, app.an_sort_desc);

    ui.add_space(8.0);

    let mut copied_path: Option<(String, String)> = None;
    let mut inspect_cfg: Option<(String, String)> = None;

    egui::ScrollArea::vertical()
        .id_salt("analytics_scroll")
        .show(ui, |ui| {
            // Charts side by side
            ui.columns(2, |cols| {
                // Left: Bar Chart
                theme::card_frame().show(&mut cols[0], |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.strong("Metric Bar Chart");
                        ui.separator();
                        for m in [
                            AnalyticsMetric::DecodeTps,
                            AnalyticsMetric::PrefillTps,
                            AnalyticsMetric::TtftMs,
                            AnalyticsMetric::ColdLoadMs,
                            AnalyticsMetric::PeakVramMib,
                            AnalyticsMetric::TokPerJoule,
                        ] {
                            ui.selectable_value(&mut app.an_metric, m, m.label());
                        }
                    });
                    ui.add_space(4.0);

                    let mut chart_rows: Vec<&SuiteJobRecord> = rows
                        .iter()
                        .copied()
                        .filter(|j| app.an_metric.value(j) > 0.0)
                        .collect();
                    chart_rows.sort_by(|a, b| {
                        app.an_metric
                            .value(b)
                            .total_cmp(&app.an_metric.value(a))
                    });
                    chart_rows.truncate(28);

                    let mut llama_bars = Vec::new();
                    let mut ollama_bars = Vec::new();
                    let mut other_bars = Vec::new();
                    for (i, j) in chart_rows.iter().enumerate() {
                        let b = Bar::new(i as f64, app.an_metric.value(j)).name(format!(
                            "{} [{} · {}]",
                            j.model_slug, j.engine, j.suite
                        ));
                        match j.engine.as_str() {
                            "llamacpp" => llama_bars.push(b),
                            "ollama" => ollama_bars.push(b),
                            _ => other_bars.push(b),
                        }
                    }

                    Plot::new("analytics_bar_plot")
                        .height(250.0)
                        .legend(Legend::default())
                        .y_axis_label(app.an_metric.label())
                        .x_axis_label("Top ranked filtered jobs (max 28)")
                        .show(ui, |plot_ui| {
                            if !llama_bars.is_empty() {
                                plot_ui.bar_chart(
                                    BarChart::new(llama_bars)
                                        .width(0.72)
                                        .color(theme::engine_color("llamacpp"))
                                        .name("llama.cpp"),
                                );
                            }
                            if !ollama_bars.is_empty() {
                                plot_ui.bar_chart(
                                    BarChart::new(ollama_bars)
                                        .width(0.72)
                                        .color(theme::engine_color("ollama"))
                                        .name("Ollama"),
                                );
                            }
                            if !other_bars.is_empty() {
                                plot_ui.bar_chart(
                                    BarChart::new(other_bars)
                                        .width(0.72)
                                        .color(ACCENT_BLUE)
                                        .name("Other"),
                                );
                            }
                        });
                });

                // Right: Pareto Scatter Plot
                theme::card_frame().show(&mut cols[1], |ui| {
                    ui.horizontal(|ui| {
                        ui.strong("Trade-off Scatter Plot");
                        ui.separator();
                        ui.selectable_value(
                            &mut app.an_scatter_y,
                            ScatterYAxis::IfScore,
                            "Decode vs IF /30",
                        );
                        ui.selectable_value(
                            &mut app.an_scatter_y,
                            ScatterYAxis::PeakVramGib,
                            "Decode vs VRAM (GiB)",
                        );
                    });
                    ui.add_space(4.0);

                    let y_label = match app.an_scatter_y {
                        ScatterYAxis::IfScore => "IF Score (/30)",
                        ScatterYAxis::PeakVramGib => "Peak VRAM (GiB)",
                    };

                    let if_map: HashMap<(&str, &str), (u32, u32)> = snap
                        .if_summaries
                        .iter()
                        .map(|s| ((s.model_slug.as_str(), s.engine.as_str()), (s.total_passed, s.total_prompts)))
                        .collect();

                    Plot::new("analytics_scatter_plot")
                        .height(250.0)
                        .legend(Legend::default())
                        .x_axis_label("Decode tok/s")
                        .y_axis_label(y_label)
                        .show(ui, |plot_ui| match app.an_scatter_y {
                            ScatterYAxis::IfScore => {
                                let mut seen = std::collections::HashSet::new();
                                for j in &rows {
                                    if j.decode_tps <= 0.0 {
                                        continue;
                                    }
                                    if let Some(&(passed, total)) =
                                        if_map.get(&(j.model_slug.as_str(), j.engine.as_str()))
                                    {
                                        if !seen.insert((&j.model_slug, &j.engine)) {
                                            continue;
                                        }
                                        let color = theme::engine_color(&j.engine);
                                        plot_ui.points(
                                            Points::new(PlotPoints::from(vec![[
                                                j.decode_tps,
                                                passed as f64,
                                            ]]))
                                            .radius(5.0_f32)
                                            .color(color)
                                            .name(format!(
                                                "{} [{}] ({}/{})",
                                                j.model_slug, j.engine, passed, total
                                            )),
                                        );
                                    }
                                }
                            }
                            ScatterYAxis::PeakVramGib => {
                                for j in &rows {
                                    if j.decode_tps <= 0.0 || j.peak_vram_mib <= 0.0 {
                                        continue;
                                    }
                                    let color = theme::engine_color(&j.engine);
                                    plot_ui.points(
                                        Points::new(PlotPoints::from(vec![[
                                            j.decode_tps,
                                            j.peak_vram_mib / 1024.0,
                                        ]]))
                                        .radius(4.5_f32)
                                        .color(color)
                                        .name(format!(
                                            "{} [{} · {}]",
                                            j.model_slug, j.engine, j.suite
                                        )),
                                    );
                                }
                            }
                        });
                });
            });

            ui.add_space(10.0);

            // Sortable Table
            theme::card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.strong(format!("Job Leaderboard ({} rows)", rows.len()));
                    ui.label(
                        RichText::new("Click any column header to sort. Hover failed status for details.")
                            .small()
                            .color(TEXT_MUTED),
                    );
                });
                ui.add_space(4.0);

                ui.push_id("analytics_jobs_table", |ui| {
                    egui::ScrollArea::horizontal()
                        .id_salt("analytics_table_hscroll")
                        .show(ui, |ui| {
                            TableBuilder::new(ui)
                                .striped(true)
                                .resizable(true)
                                .min_scrolled_height(320.0)
                                .cell_layout(egui::Layout::left_to_right(egui::Align::Center))
                                .column(Column::initial(36.0))
                                .column(Column::initial(225.0))
                                .column(Column::initial(72.0))
                                .column(Column::initial(64.0))
                                .column(Column::initial(84.0))
                                .column(Column::initial(76.0))
                                .column(Column::initial(78.0))
                                .column(Column::initial(74.0))
                                .column(Column::initial(82.0))
                                .column(Column::initial(82.0))
                                .column(Column::initial(64.0))
                                .column(Column::initial(86.0))
                                .column(Column::initial(68.0))
                                .column(Column::initial(118.0))
                                .column(Column::initial(48.0))
                                .column(Column::remainder().at_least(240.0))
                                .header(24.0, |mut h| {
                                    sort_hdr(&mut h, "#", AnalyticsSortCol::Order, &mut app.an_sort_col, &mut app.an_sort_desc);
                                    sort_hdr(&mut h, "Model", AnalyticsSortCol::Model, &mut app.an_sort_col, &mut app.an_sort_desc);
                                    sort_hdr(&mut h, "Engine", AnalyticsSortCol::Engine, &mut app.an_sort_col, &mut app.an_sort_desc);
                                    sort_hdr(&mut h, "Suite", AnalyticsSortCol::Suite, &mut app.an_sort_col, &mut app.an_sort_desc);
                                    sort_hdr(&mut h, "Status", AnalyticsSortCol::Status, &mut app.an_sort_col, &mut app.an_sort_desc);
                                    sort_hdr(&mut h, "Dec t/s", AnalyticsSortCol::Decode, &mut app.an_sort_col, &mut app.an_sort_desc);
                                    sort_hdr(&mut h, "Pre t/s", AnalyticsSortCol::Prefill, &mut app.an_sort_col, &mut app.an_sort_desc);
                                    sort_hdr(&mut h, "TTFT", AnalyticsSortCol::Ttft, &mut app.an_sort_col, &mut app.an_sort_desc);
                                    sort_hdr(&mut h, "Cold Load", AnalyticsSortCol::ColdLoad, &mut app.an_sort_col, &mut app.an_sort_desc);
                                    sort_hdr(&mut h, "Peak VRAM", AnalyticsSortCol::Vram, &mut app.an_sort_col, &mut app.an_sort_desc);
                                    sort_hdr(&mut h, "tok/J", AnalyticsSortCol::TokPerJ, &mut app.an_sort_col, &mut app.an_sort_desc);
                                    h.col(|ui| {
                                        ui.strong("Other ΔVRAM");
                                    });
                                    sort_hdr(&mut h, "Wall", AnalyticsSortCol::Wall, &mut app.an_sort_col, &mut app.an_sort_desc);
                                    h.col(|ui| {
                                        ui.strong("Tier");
                                    });
                                    h.col(|ui| {
                                        ui.strong("Cfg");
                                    });
                                    h.col(|ui| {
                                        ui.strong("Model File Path");
                                    });
                                })
                                .body(|body| {
                                    body.rows(22.0, rows.len(), |mut row| {
                                        let idx = row.index();
                                        let j = rows[idx];
                                        row.col(|ui| {
                                            ui.label(
                                                RichText::new(format!("{}", idx + 1))
                                                    .small()
                                                    .color(TEXT_MUTED),
                                            );
                                        });
                                        row.col(|ui| {
                                            let mut lbl = j.model_slug.clone();
                                            if j.fallback_no_draft {
                                                lbl.push_str(" *");
                                            }
                                            let r = ui.label(RichText::new(lbl).small());
                                            let mut tip = snap
                                                .model_path_info(&j.model_slug)
                                                .map(theme::model_path_tooltip)
                                                .unwrap_or_default();
                                            if let Some(rc) = snap.run_config(&j.model_slug, &j.engine) {
                                                if !tip.is_empty() {
                                                    tip.push('\n');
                                                }
                                                tip.push_str(&format!("Config: {}", rc.short_summary()));
                                            }
                                            if j.fallback_no_draft {
                                                if !tip.is_empty() {
                                                    tip.push('\n');
                                                }
                                                tip.push_str("Fell back to no-draft mode");
                                            }
                                            if !tip.is_empty() {
                                                r.on_hover_text(tip);
                                            }
                                        });
                                        row.col(|ui| {
                                            ui.label(
                                                RichText::new(&j.engine)
                                                    .small()
                                                    .color(theme::engine_color(&j.engine)),
                                            );
                                        });
                                        row.col(|ui| {
                                            ui.label(RichText::new(&j.suite).small());
                                        });
                                        row.col(|ui| {
                                            let resp = ui.label(
                                                RichText::new(&j.status)
                                                    .small()
                                                    .strong()
                                                    .color(theme::status_color(&j.status)),
                                            );
                                            if !j.error_message.is_empty() {
                                                resp.on_hover_text(&j.error_message);
                                            }
                                        });
                                        row.col(|ui| {
                                            ui.label(
                                                RichText::new(theme::fmt_tps(j.decode_tps))
                                                    .small()
                                                    .monospace()
                                                    .color(if j.decode_tps > 0.0 {
                                                        ACCENT_GREEN
                                                    } else {
                                                        TEXT_MUTED
                                                    }),
                                            );
                                        });
                                        row.col(|ui| {
                                            ui.label(
                                                RichText::new(theme::fmt_tps(j.prefill_tps))
                                                    .small()
                                                    .monospace(),
                                            );
                                        });
                                        row.col(|ui| {
                                            ui.label(
                                                RichText::new(theme::fmt_ms(j.ttft_ms))
                                                    .small()
                                                    .monospace(),
                                            );
                                        });
                                        row.col(|ui| {
                                            ui.label(
                                                RichText::new(theme::fmt_ms(j.cold_load_ms))
                                                    .small()
                                                    .monospace(),
                                            );
                                        });
                                        row.col(|ui| {
                                            ui.label(
                                                RichText::new(theme::fmt_vram_mib(j.peak_vram_mib))
                                                    .small()
                                                    .monospace(),
                                            );
                                        });
                                        row.col(|ui| {
                                            let s = j
                                                .tok_per_joule
                                                .map(|v| format!("{:.2}", v))
                                                .unwrap_or_else(|| "-".into());
                                            ui.label(RichText::new(s).small().monospace());
                                        });
                                        row.col(|ui| match j.non_sel_vram_delta {
                                            Some(d) => {
                                                let col = if d <= 5.0 {
                                                    ACCENT_CYAN
                                                } else if d <= 250.0 {
                                                    ACCENT_AMBER
                                                } else {
                                                    ACCENT_RED
                                                };
                                                ui.label(
                                                    RichText::new(format!("{:.1} MiB", d))
                                                        .small()
                                                        .monospace()
                                                        .color(col),
                                                );
                                            }
                                            None => {
                                                ui.label(
                                                    RichText::new("-").small().color(TEXT_MUTED),
                                                );
                                            }
                                        });
                                        row.col(|ui| {
                                            ui.label(
                                                RichText::new(theme::fmt_duration(j.wall_s))
                                                    .small()
                                                    .monospace(),
                                            );
                                        });
                                        row.col(|ui| {
                                            ui.label(
                                                RichText::new(theme::tier_label(&j.tier))
                                                    .small()
                                                    .color(TEXT_MUTED),
                                            );
                                        });
                                        row.col(|ui| {
                                            if ui.small_button("View").clicked() {
                                                inspect_cfg = Some((j.model_slug.clone(), j.engine.clone()));
                                            }
                                        });
                                        row.col(|ui| {
                                            let pinfo = snap.model_path_info(&j.model_slug);
                                            let ptxt = pinfo
                                                .map(|p| p.primary_path.as_str())
                                                .unwrap_or("-");
                                            let col = if pinfo.map(|p| p.is_ollama_only).unwrap_or(false) {
                                                theme::ACCENT_PURPLE
                                            } else {
                                                TEXT_MUTED
                                            };
                                            let resp = ui.add(
                                                egui::Label::new(
                                                    RichText::new(ptxt)
                                                        .small()
                                                        .monospace()
                                                        .color(col),
                                                )
                                                .truncate()
                                                .sense(egui::Sense::click()),
                                            );
                                            if resp.clicked() && ptxt != "-" {
                                                copied_path = Some((j.model_slug.clone(), ptxt.to_string()));
                                            }
                                            if let Some(info) = pinfo {
                                                resp.on_hover_text(format!(
                                                    "{}\n(click to copy)",
                                                    theme::model_path_tooltip(info)
                                                ));
                                            }
                                        });
                                    });
                                });
                        });
                });
            });
        });

    if let Some((slug, path)) = copied_path {
        ui.ctx().copy_text(path);
        app.status_banner = format!("Copied model path for {}", slug);
    }
    if let Some((slug, eng)) = inspect_cfg {
        app.open_model_config(slug, Some(eng));
    }
}

fn sort_hdr(
    header: &mut egui_extras::TableRow<'_, '_>,
    label: &str,
    col: AnalyticsSortCol,
    active: &mut AnalyticsSortCol,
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
                *desc = !matches!(
                    col,
                    AnalyticsSortCol::Order
                        | AnalyticsSortCol::Model
                        | AnalyticsSortCol::Engine
                        | AnalyticsSortCol::Suite
                        | AnalyticsSortCol::Status
                );
            }
        }
    });
}

pub(crate) fn sort_jobs(rows: &mut [&SuiteJobRecord], col: AnalyticsSortCol, desc: bool) {
    rows.sort_by(|a, b| {
        let ord = match col {
            AnalyticsSortCol::Order => a
                .sort_order
                .cmp(&b.sort_order)
                .then_with(|| a.model_slug.cmp(&b.model_slug)),
            AnalyticsSortCol::Model => a.model_slug.cmp(&b.model_slug),
            AnalyticsSortCol::Engine => a.engine.cmp(&b.engine),
            AnalyticsSortCol::Suite => a.suite.cmp(&b.suite),
            AnalyticsSortCol::Status => a.status.cmp(&b.status),
            AnalyticsSortCol::Decode => a.decode_tps.total_cmp(&b.decode_tps),
            AnalyticsSortCol::Prefill => a.prefill_tps.total_cmp(&b.prefill_tps),
            AnalyticsSortCol::Ttft => a.ttft_ms.total_cmp(&b.ttft_ms),
            AnalyticsSortCol::ColdLoad => a.cold_load_ms.total_cmp(&b.cold_load_ms),
            AnalyticsSortCol::Vram => a.peak_vram_mib.total_cmp(&b.peak_vram_mib),
            AnalyticsSortCol::TokPerJ => a
                .tok_per_joule
                .unwrap_or(-1.0)
                .total_cmp(&b.tok_per_joule.unwrap_or(-1.0)),
            AnalyticsSortCol::Wall => a.wall_s.total_cmp(&b.wall_s),
        };
        if desc { ord.reverse() } else { ord }
    });
}
