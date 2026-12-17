use crate::dashboard::theme::{
    self, ACCENT_AMBER, ACCENT_BLUE, ACCENT_CYAN, ACCENT_GREEN, ACCENT_PURPLE, ACCENT_RED,
    TEXT_MUTED,
};
use crate::dashboard::DashboardApp;
use eframe::egui::{self, RichText};
use egui_plot::{Legend, Line, Plot, PlotPoints};

pub fn show(app: &mut DashboardApp, ui: &mut egui::Ui) {
    egui::ScrollArea::vertical()
        .id_salt("hardware_scroll")
        .show(ui, |ui| {
            // 1. Live Host & GPU Cards
            theme::card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.strong(format!(
                        "Live Hardware Telemetry ({})",
                        app.env_snapshot.telemetry_backend
                    ));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!(
                                "{} {} ({}) · {} ({} threads) · {:.1} GiB RAM",
                                app.env_snapshot.os_name,
                                app.env_snapshot.os_version,
                                app.env_snapshot.arch,
                                app.env_snapshot.cpu_brand,
                                app.env_snapshot.cpu_cores_logical,
                                app.env_snapshot.ram_total_mib / 1024.0
                            ))
                            .small()
                            .color(TEXT_MUTED),
                        );
                    });
                });

                if let Some(latest) = app.live_hw_history.back() {
                    ui.add_space(6.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new(format!("CPU: {:.1}%", latest.cpu_util_pct)).small().monospace());
                        ui.add(
                            egui::ProgressBar::new((latest.cpu_util_pct / 100.0).clamp(0.0, 1.0))
                                .desired_width(160.0)
                                .desired_height(12.0)
                                .fill(ACCENT_PURPLE),
                        );
                        ui.separator();
                        let ram_frac = if latest.ram_total_mib > 0.0 {
                            (latest.ram_used_mib / latest.ram_total_mib) as f32
                        } else {
                            0.0
                        };
                        ui.label(
                            RichText::new(format!(
                                "RAM: {:.1} / {:.1} GiB  (Swap: {:.0} MiB)",
                                latest.ram_used_mib / 1024.0,
                                latest.ram_total_mib / 1024.0,
                                latest.swap_used_mib
                            ))
                            .small()
                            .monospace(),
                        );
                        ui.add(
                            egui::ProgressBar::new(ram_frac.clamp(0.0, 1.0))
                                .desired_width(160.0)
                                .desired_height(12.0)
                                .fill(ACCENT_BLUE),
                        );
                    });

                    for g in &latest.gpus {
                        ui.add_space(6.0);
                        ui.separator();
                        ui.horizontal_wrapped(|ui| {
                            ui.strong(format!("GPU {}: {}", g.index, g.name));
                            if let Some(w) = g.power_watts {
                                theme::badge(ui, &format!("{:.1} W", w), ACCENT_AMBER);
                            }
                            if let Some(t) = g.temp_celsius {
                                let col = if t >= 82.0 {
                                    ACCENT_RED
                                } else if t >= 70.0 {
                                    ACCENT_AMBER
                                } else {
                                    ACCENT_GREEN
                                };
                                theme::badge(ui, &format!("{:.0} C", t), col);
                            }
                            if let Some(clk) = g.gpu_clock_mhz {
                                theme::badge(ui, &format!("{} MHz", clk), ACCENT_CYAN);
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            let vf = if g.vram_total_mib > 0.0 {
                                (g.vram_used_mib / g.vram_total_mib) as f32
                            } else {
                                0.0
                            };
                            ui.label(
                                RichText::new(format!(
                                    "VRAM {:.0}/{:.0} MiB ({:.0}%)",
                                    g.vram_used_mib,
                                    g.vram_total_mib,
                                    vf * 100.0
                                ))
                                .small()
                                .monospace(),
                            );
                            ui.add(
                                egui::ProgressBar::new(vf.clamp(0.0, 1.0))
                                    .desired_width(180.0)
                                    .desired_height(11.0)
                                    .fill(theme::gpu_series_color(g.index as usize)),
                            );
                            ui.separator();
                            ui.label(RichText::new(format!("SM {:.0}%", g.gpu_util_pct)).small().monospace());
                            ui.add(
                                egui::ProgressBar::new((g.gpu_util_pct / 100.0).clamp(0.0, 1.0))
                                    .desired_width(110.0)
                                    .desired_height(11.0)
                                    .fill(ACCENT_GREEN),
                            );
                            ui.separator();
                            ui.label(RichText::new(format!("Mem {:.0}%", g.mem_util_pct)).small().monospace());
                            ui.add(
                                egui::ProgressBar::new((g.mem_util_pct / 100.0).clamp(0.0, 1.0))
                                    .desired_width(110.0)
                                    .desired_height(11.0)
                                    .fill(ACCENT_CYAN),
                            );
                        });
                    }
                } else {
                    ui.label(RichText::new("Waiting for 1 Hz hardware sample...").color(TEXT_MUTED));
                }
            });

            ui.add_space(10.0);

            // 1b. GPU Power Limits control
            theme::card_frame().show(ui, |ui| {
                crate::dashboard::setup::show_power_limits_body(app, ui, "hw_pwr");
            });

            ui.add_space(10.0);

            // 2. Live 120s scrolling charts (per GPU power + VRAM + util + CPU)
            theme::card_frame().show(ui, |ui| {
                ui.strong("Real-Time Rolling Telemetry (Last 120s, 1 Hz)");
                ui.add_space(4.0);

                let gpu_count = app
                    .live_hw_history
                    .back()
                    .map(|s| s.gpus.len())
                    .unwrap_or(0);

                Plot::new("dash_live_hw_plot")
                    .height(220.0)
                    .legend(Legend::default())
                    .x_axis_label("Samples (1 Hz)")
                    .show(ui, |plot_ui| {
                        let cpu_pts: PlotPoints = app
                            .live_hw_history
                            .iter()
                            .enumerate()
                            .map(|(i, s)| [i as f64, s.cpu_util_pct as f64])
                            .collect();
                        plot_ui.line(Line::new(cpu_pts).name("CPU %").color(ACCENT_PURPLE));

                        for gi in 0..gpu_count {
                            let col = theme::gpu_series_color(gi);
                            let vram_pts: PlotPoints = app
                                .live_hw_history
                                .iter()
                                .enumerate()
                                .filter_map(|(i, s)| {
                                    s.gpus.get(gi).map(|g| [i as f64, g.vram_used_mib / 1024.0])
                                })
                                .collect();
                            plot_ui.line(
                                Line::new(vram_pts)
                                    .name(format!("GPU {} VRAM (GiB)", gi))
                                    .color(col),
                            );

                            let has_pwr = app
                                .live_hw_history
                                .iter()
                                .any(|s| s.gpus.get(gi).and_then(|g| g.power_watts).is_some());
                            if has_pwr {
                                let pwr_pts: PlotPoints = app
                                    .live_hw_history
                                    .iter()
                                    .enumerate()
                                    .filter_map(|(i, s)| {
                                        s.gpus
                                            .get(gi)
                                            .and_then(|g| g.power_watts)
                                            .map(|w| [i as f64, w as f64])
                                    })
                                    .collect();
                                plot_ui.line(
                                    Line::new(pwr_pts)
                                        .name(format!("GPU {} Power (W)", gi))
                                        .style(egui_plot::LineStyle::dashed_dense())
                                        .color(col),
                                );
                            }
                        }
                    });
            });

            ui.add_space(10.0);

            // 3. Historical Trial Telemetry Replay
            theme::card_frame().show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.strong(format!(
                        "Historical Trial Telemetry Replay ({} trials)",
                        app.snapshot.trial_index.len()
                    ));
                    ui.separator();
                    ui.add(
                        egui::TextEdit::singleline(&mut app.hw_trial_search)
                            .hint_text("Filter by model / prompt...")
                            .desired_width(220.0),
                    );
                    if app.hw_replay_loading {
                        ui.spinner();
                    }
                });
                ui.add_space(6.0);

                let q = app.hw_trial_search.trim().to_ascii_lowercase();
                let mut pick_trial: Option<String> = None;

                let selected_lbl = app
                    .hw_selected_trial_id
                    .as_deref()
                    .and_then(|id| app.snapshot.trial_index.iter().find(|t| t.id == id))
                    .map(|t| {
                        format!(
                            "{} [{} · {}] — {} ({:.1} t/s, {})",
                            t.model_id, t.engine, t.harness_name, t.prompt_id, t.decode_tps, t.status
                        )
                    })
                    .unwrap_or_else(|| "Select a recorded trial to replay telemetry...".into());

                egui::ComboBox::from_id_salt("hw_trial_picker")
                    .selected_text(selected_lbl)
                    .width(640.0)
                    .show_ui(ui, |ui| {
                        let mut shown = 0_usize;
                        for t in &app.snapshot.trial_index {
                            if !q.is_empty()
                                && !t.model_id.to_ascii_lowercase().contains(&q)
                                && !t.prompt_id.to_ascii_lowercase().contains(&q)
                                && !t.engine.to_ascii_lowercase().contains(&q)
                            {
                                continue;
                            }
                            let lbl = format!(
                                "{} | {} [{} · {}] | {} | {:.1} t/s | {}",
                                theme::fmt_iso_short(&t.started_at),
                                t.model_id,
                                t.engine,
                                t.harness_name,
                                t.prompt_id,
                                t.decode_tps,
                                t.status
                            );
                            let is_sel = app.hw_selected_trial_id.as_deref() == Some(&t.id);
                            if ui.selectable_label(is_sel, RichText::new(lbl).small()).clicked() {
                                pick_trial = Some(t.id.clone());
                            }
                            shown += 1;
                            if shown >= 200 {
                                ui.label(
                                    RichText::new("Showing first 200 matches — refine filter above.")
                                        .small()
                                        .color(TEXT_MUTED),
                                );
                                break;
                            }
                        }
                    });

                if let Some(tid) = pick_trial {
                    app.select_trial_replay(tid);
                }

                ui.add_space(6.0);

                if app.hw_replay_samples.is_empty() {
                    let msg = if app.hw_selected_trial_id.is_some() && !app.hw_replay_loading {
                        "Selected trial has 0 recorded telemetry samples."
                    } else {
                        "Pick a trial above to inspect its recorded GPU power, temperature, VRAM, and SM utilization."
                    };
                    ui.label(RichText::new(msg).small().color(TEXT_MUTED));
                } else {
                    let power_pts: PlotPoints = app
                        .hw_replay_samples
                        .iter()
                        .map(|s| {
                            let w: f64 = s
                                .gpus
                                .iter()
                                .filter_map(|g| g.power_watts.map(|v| v as f64))
                                .sum();
                            [s.elapsed_ms / 1000.0, w]
                        })
                        .collect();
                    let temp_pts: PlotPoints = app
                        .hw_replay_samples
                        .iter()
                        .filter_map(|s| {
                            let max_t = s
                                .gpus
                                .iter()
                                .filter_map(|g| g.temp_celsius.map(|v| v as f64))
                                .fold(f64::NEG_INFINITY, f64::max);
                            if max_t.is_finite() {
                                Some([s.elapsed_ms / 1000.0, max_t])
                            } else {
                                None
                            }
                        })
                        .collect();
                    let vram_pts: PlotPoints = app
                        .hw_replay_samples
                        .iter()
                        .map(|s| {
                            let v: f64 = s.gpus.iter().map(|g| g.vram_used_mib).sum();
                            [s.elapsed_ms / 1000.0, v / 1024.0]
                        })
                        .collect();
                    let util_pts: PlotPoints = app
                        .hw_replay_samples
                        .iter()
                        .map(|s| {
                            let u = s
                                .gpus
                                .iter()
                                .map(|g| g.gpu_util_pct as f64)
                                .fold(0.0_f64, f64::max);
                            [s.elapsed_ms / 1000.0, u]
                        })
                        .collect();

                    Plot::new("dash_replay_hw_plot")
                        .height(230.0)
                        .legend(Legend::default())
                        .x_axis_label("Elapsed (s)")
                        .show(ui, |plot_ui| {
                            plot_ui.line(Line::new(power_pts).name("Total GPU Power (W)").color(ACCENT_AMBER));
                            plot_ui.line(Line::new(temp_pts).name("Peak GPU Temp (C)").color(ACCENT_RED));
                            plot_ui.line(Line::new(vram_pts).name("Total VRAM (GiB)").color(ACCENT_CYAN));
                            plot_ui.line(Line::new(util_pts).name("Peak SM Util (%)").color(ACCENT_GREEN));
                        });
                }
            });
        });
}
