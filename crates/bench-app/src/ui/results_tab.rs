use crate::ui::{ActiveTab, BenchDesktopApp, ChartMetric};
use bench_core::{open_in_file_manager, TrialStatus};
use eframe::egui;
use egui_extras::{Column, TableBuilder};
use egui_plot::{Bar, BarChart, Legend, Line, Plot, PlotPoints};

pub fn show(app: &mut BenchDesktopApp, ui: &mut egui::Ui) {
    // Top bar: Run selector & exports
    ui.horizontal(|ui| {
        ui.heading("Benchmark Results & Analytics");
        ui.separator();

        let selected_label = app
            .selected_run_id
            .as_deref()
            .and_then(|rid| app.runs.iter().find(|r| r.id == rid))
            .map(|r| format!("{} — {} ({})", r.id, r.name, r.status))
            .unwrap_or_else(|| "Select a run...".into());

        let mut pick_run: Option<String> = None;
        egui::ComboBox::from_id_salt("run_picker")
            .selected_text(selected_label)
            .width(380.0)
            .show_ui(ui, |ui| {
                for r in &app.runs {
                    let lbl = format!("{} — {} ({})", r.id, r.name, r.status);
                    if ui
                        .selectable_label(app.selected_run_id.as_deref() == Some(&r.id), lbl)
                        .clicked()
                    {
                        pick_run = Some(r.id.clone());
                    }
                }
            });
        if let Some(rid) = pick_run {
            app.select_run(&rid);
        }

        if ui.button("🔄 Reload").clicked() {
            app.refresh_runs();
        }

        if let Some(rid) = app.selected_run_id.clone() {
            if ui.button("📄 Export CSV").clicked() {
                let p = app.data_dir.join(format!("export_{}.csv", rid));
                match app.store.export_run_csv(&rid, &p) {
                    Ok(_) => app.export_feedback = format!("Saved CSV: {}", p.display()),
                    Err(e) => app.export_feedback = format!("CSV export failed: {}", e),
                }
            }
            if ui.button("📦 Export JSON").clicked() {
                let p = app.data_dir.join(format!("export_{}.json", rid));
                match app.store.export_run_json(&rid, &p) {
                    Ok(_) => app.export_feedback = format!("Saved JSON: {}", p.display()),
                    Err(e) => app.export_feedback = format!("JSON export failed: {}", e),
                }
            }
            if let Some(run) = app.runs.iter().find(|r| r.id == rid) {
                if ui.button("📂 Open Run Folder").clicked() {
                    if let Err(e) = open_in_file_manager(&run.output_root_dir) {
                        tracing::warn!("Failed opening run folder: {}", e);
                        app.export_feedback = format!("Open folder failed: {}", e);
                    }
                }
            }
        }
    });

    if !app.export_feedback.is_empty() {
        ui.label(
            egui::RichText::new(&app.export_feedback)
                .small()
                .color(egui::Color32::from_rgb(129, 212, 250)),
        );
    }

    if app.selected_run_trials.is_empty() {
        ui.add_space(20.0);
        if app.runs.is_empty() {
            ui.label(
                "No benchmark runs recorded yet. Go to Benchmark Runner to execute your first suite!",
            );
        } else {
            ui.label("Selected run has no trials recorded (it may have been cancelled or failed early).");
        }
        return;
    }

    egui::ScrollArea::vertical().show(ui, |ui| {
        // 1. AGGREGATED SUITE LEADERBOARD
        ui.add_space(6.0);
        ui.strong("Aggregated Across Prompts (Model × Config × Harness)");
        egui::Frame::group(ui.style()).show(ui, |ui| {
            TableBuilder::new(ui)
                .striped(true)
                .resizable(true)
                .cell_layout(egui::Layout::left_to_right(egui::Align::Center))
                .column(Column::initial(75.0))
                .column(Column::initial(180.0))
                .column(Column::initial(140.0))
                .column(Column::initial(80.0))
                .column(Column::initial(55.0))
                .column(Column::initial(85.0))
                .column(Column::initial(85.0))
                .column(Column::initial(75.0))
                .column(Column::initial(75.0))
                .column(Column::initial(75.0))
                .column(Column::initial(75.0))
                .column(Column::initial(75.0))
                .column(Column::initial(80.0))
                .column(Column::remainder())
                .header(22.0, |mut h| {
                    for col in [
                        "Engine",
                        "Model",
                        "Config / GPU",
                        "Harness",
                        "Pass%",
                        "W.Decode t/s",
                        "W.Prefill t/s",
                        "E2E t/s",
                        "TTFT mean",
                        "Cold Load",
                        "ITL p95",
                        "Peak VRAM",
                        "Energy J",
                        "Tok / J",
                    ] {
                        h.col(|ui| {
                            ui.strong(col);
                        });
                    }
                })
                .body(|mut body| {
                    for a in &app.selected_run_agg {
                        body.row(20.0, |mut row| {
                            row.col(|ui| {
                                ui.label(a.engine.as_str());
                            });
                            row.col(|ui| {
                                ui.label(&a.model_id);
                            });
                            row.col(|ui| {
                                ui.label(&a.config_name);
                            });
                            row.col(|ui| {
                                ui.label(&a.harness_name);
                            });
                            row.col(|ui| {
                                ui.label(format!("{:.0}%", a.success_rate_pct));
                            });
                            row.col(|ui| {
                                ui.label(
                                    egui::RichText::new(format!("{:.1}", a.weighted_decode_tps))
                                        .strong()
                                        .color(egui::Color32::from_rgb(129, 199, 132)),
                                );
                            });
                            row.col(|ui| {
                                ui.label(format!("{:.1}", a.weighted_prefill_tps));
                            });
                            row.col(|ui| {
                                ui.label(format!("{:.1}", a.weighted_e2e_tps));
                            });
                            row.col(|ui| {
                                ui.label(format!("{:.0} ms", a.mean_ttft_ms));
                            });
                            row.col(|ui| {
                                ui.label(if a.cold_load_duration_ms > 0.0 {
                                    format!("{:.0} ms", a.cold_load_duration_ms)
                                } else {
                                    "-".into()
                                });
                            });
                            row.col(|ui| {
                                ui.label(format!("{:.1} ms", a.mean_itl_p95_ms));
                            });
                            row.col(|ui| {
                                ui.label(format!("{:.0} MiB", a.peak_vram_mib));
                            });
                            row.col(|ui| {
                                ui.label(
                                    a.total_energy_joules
                                        .map(|j| format!("{:.1}", j))
                                        .unwrap_or_else(|| "-".into()),
                                );
                            });
                            row.col(|ui| {
                                ui.label(
                                    a.agg_tokens_per_joule
                                        .map(|v| format!("{:.2}", v))
                                        .unwrap_or_else(|| "-".into()),
                                );
                            });
                        });
                    }
                });
        });

        // 2. INTERACTIVE COMPARISON CHARTS
        ui.add_space(10.0);
        ui.columns(2, |cols| {
            // Left chart: Aggregated metric bar chart
            egui::Frame::group(cols[0].style()).show(&mut cols[0], |ui| {
                ui.horizontal(|ui| {
                    ui.strong("Model × Config Comparison");
                    ui.selectable_value(&mut app.chart_metric, ChartMetric::DecodeTps, "Decode t/s");
                    ui.selectable_value(
                        &mut app.chart_metric,
                        ChartMetric::PrefillTps,
                        "Prefill t/s",
                    );
                    ui.selectable_value(&mut app.chart_metric, ChartMetric::TtftMs, "TTFT ms");
                    ui.selectable_value(
                        &mut app.chart_metric,
                        ChartMetric::TokensPerJoule,
                        "Tok/J",
                    );
                    ui.selectable_value(
                        &mut app.chart_metric,
                        ChartMetric::PeakVramMib,
                        "VRAM MiB",
                    );
                });

                let bars: Vec<Bar> = app
                    .selected_run_agg
                    .iter()
                    .enumerate()
                    .map(|(idx, a)| {
                        let val = match app.chart_metric {
                            ChartMetric::DecodeTps => a.weighted_decode_tps,
                            ChartMetric::PrefillTps => a.weighted_prefill_tps,
                            ChartMetric::TtftMs => a.mean_ttft_ms,
                            ChartMetric::TokensPerJoule => a.agg_tokens_per_joule.unwrap_or(0.0),
                            ChartMetric::PeakVramMib => a.peak_vram_mib,
                        };
                        Bar::new(idx as f64, val).name(format!(
                            "{} [{}] ({} / {})",
                            a.model_id, a.config_name, a.engine, a.harness_name
                        ))
                    })
                    .collect();

                let chart = BarChart::new(bars).width(0.6).color(egui::Color32::from_rgb(66, 165, 245));
                Plot::new("agg_bar_plot")
                    .height(230.0)
                    .legend(Legend::default())
                    .show(ui, |plot_ui| {
                        plot_ui.bar_chart(chart);
                    });
            });

            // Right chart: Selected Trial Hardware Telemetry Timeline
            egui::Frame::group(cols[1].style()).show(&mut cols[1], |ui| {
                ui.strong("Per-Trial Hardware Telemetry Timeline (VRAM / GPU% / Power)");
                if app.selected_trial_samples.is_empty() {
                    ui.label("Select a trial row below to inspect its hardware telemetry curve.");
                } else {
                    let gpu_util_pts: PlotPoints = app
                        .selected_trial_samples
                        .iter()
                        .map(|s| {
                            let max_u = s
                                .gpus
                                .iter()
                                .map(|g| g.gpu_util_pct as f64)
                                .fold(0.0_f64, f64::max);
                            [s.elapsed_ms / 1000.0, max_u]
                        })
                        .collect();
                    let has_power_data = app
                        .selected_trial_samples
                        .iter()
                        .any(|s| s.gpus.iter().any(|g| g.power_watts.is_some()));
                    let power_pts: PlotPoints = if has_power_data {
                        app.selected_trial_samples
                            .iter()
                            .map(|s| {
                                let w: f64 = s
                                    .gpus
                                    .iter()
                                    .filter_map(|g| g.power_watts.map(|v| v as f64))
                                    .sum();
                                [s.elapsed_ms / 1000.0, w]
                            })
                            .collect()
                    } else {
                        PlotPoints::default()
                    };
                    let vram_gb_pts: PlotPoints = app
                        .selected_trial_samples
                        .iter()
                        .map(|s| {
                            let v: f64 = s.gpus.iter().map(|g| g.vram_used_mib).sum();
                            [s.elapsed_ms / 1000.0, v / 1024.0]
                        })
                        .collect();

                    Plot::new("trial_telemetry_plot")
                        .height(230.0)
                        .legend(Legend::default())
                        .x_axis_label("Elapsed (s)")
                        .show(ui, |plot_ui| {
                            plot_ui.line(
                                Line::new(gpu_util_pts)
                                    .name("Peak GPU Util (%)")
                                    .color(egui::Color32::from_rgb(102, 187, 106)),
                            );
                            if has_power_data {
                                plot_ui.line(
                                    Line::new(power_pts)
                                        .name("Total GPU Power (W)")
                                        .color(egui::Color32::from_rgb(255, 167, 38)),
                                );
                            }
                            plot_ui.line(
                                Line::new(vram_gb_pts)
                                    .name("Total VRAM (GiB)")
                                    .color(egui::Color32::from_rgb(66, 165, 245)),
                            );
                        });
                }
            });
        });

        // 3. PER-PROMPT TRIAL MATRIX TABLE
        ui.add_space(10.0);
        ui.strong("Per-Prompt Trial Breakdown (Model × Config × Harness × Prompt)");
        let mut inspect_target: Option<String> = None;
        let mut plot_target: Option<String> = None;
        let mut open_dir_err: Option<String> = None;

        egui::Frame::group(ui.style()).show(ui, |ui| {
            TableBuilder::new(ui)
                .striped(true)
                .resizable(true)
                .cell_layout(egui::Layout::left_to_right(egui::Align::Center))
                .column(Column::initial(150.0))
                .column(Column::initial(85.0))
                .column(Column::initial(80.0))
                .column(Column::initial(135.0))
                .column(Column::initial(65.0))
                .column(Column::initial(75.0))
                .column(Column::initial(75.0))
                .column(Column::initial(70.0))
                .column(Column::initial(70.0))
                .column(Column::initial(90.0))
                .column(Column::initial(80.0))
                .column(Column::remainder())
                .header(22.0, |mut h| {
                    for col in [
                        "Model",
                        "Config",
                        "Harness",
                        "Prompt",
                        "Status",
                        "Decode t/s",
                        "Prefill t/s",
                        "TTFT ms",
                        "ITL p95",
                        "Tokens (P+C)",
                        "VRAM MiB",
                        "Actions",
                    ] {
                        h.col(|ui| {
                            ui.strong(col);
                        });
                    }
                })
                .body(|mut body| {
                    for t in &app.selected_run_trials {
                        body.row(22.0, |mut row| {
                            row.col(|ui| {
                                ui.label(format!("{} ({})", t.model_id, t.engine));
                            });
                            row.col(|ui| {
                                ui.label(&t.config_name);
                            });
                            row.col(|ui| {
                                ui.label(&t.harness_name);
                            });
                            row.col(|ui| {
                                let label = if t.is_warmup {
                                    format!("{} [W]", t.prompt_title)
                                } else if t.iteration > 1 {
                                    format!("{} (#{})", t.prompt_title, t.iteration)
                                } else {
                                    t.prompt_title.clone()
                                };
                                ui.label(label);
                            });
                            row.col(|ui| {
                                let color = match t.status {
                                    TrialStatus::Succeeded => egui::Color32::from_rgb(102, 187, 106),
                                    TrialStatus::Failed => egui::Color32::from_rgb(239, 83, 80),
                                    _ => egui::Color32::from_rgb(255, 202, 40),
                                };
                                ui.label(egui::RichText::new(format!("{:?}", t.status)).color(color));
                            });
                            row.col(|ui| {
                                ui.label(format!("{:.1}", t.metrics.decode_tps));
                            });
                            row.col(|ui| {
                                ui.label(format!("{:.1}", t.metrics.prefill_tps));
                            });
                            row.col(|ui| {
                                ui.label(format!("{:.0}", t.metrics.ttft_ms));
                            });
                            row.col(|ui| {
                                ui.label(format!("{:.1}", t.metrics.itl_p95_ms));
                            });
                            row.col(|ui| {
                                ui.label(format!(
                                    "{}+{}",
                                    t.metrics.prompt_tokens, t.metrics.completion_tokens
                                ));
                            });
                            row.col(|ui| {
                                ui.label(format!("{:.0}", t.telemetry.total_vram_peak_mib));
                            });
                            row.col(|ui| {
                                if ui.small_button("📈 Telemetry").clicked() {
                                    plot_target = Some(t.id.clone());
                                }
                                if ui.small_button("🔍 Inspect").clicked() {
                                    inspect_target = Some(t.id.clone());
                                }
                                if ui.small_button("📂").on_hover_text("Open output folder").clicked() {
                                    if let Err(e) = open_in_file_manager(&t.output_dir) {
                                        tracing::warn!("Failed opening trial folder: {}", e);
                                        open_dir_err = Some(format!("Open folder failed: {}", e));
                                    }
                                }
                            });
                        });
                    }
                });
        });

        if let Some(err) = open_dir_err {
            app.export_feedback = err;
        }
        if let Some(tid) = plot_target {
            app.select_trial_for_plot(&tid);
        }
        if let Some(tid) = inspect_target {
            app.inspector_trial_id = Some(tid);
            app.inspector_selected_ws_file = None;
            app.invalidate_inspector_cache();
            app.active_tab = ActiveTab::Inspector;
        }
    });
}
