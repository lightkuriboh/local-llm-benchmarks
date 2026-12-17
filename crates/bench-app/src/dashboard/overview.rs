use crate::dashboard::theme::{
    self, ACCENT_AMBER, ACCENT_BLUE, ACCENT_CYAN, ACCENT_GREEN, ACCENT_PURPLE, ACCENT_RED,
    ACCENT_SLATE, TEXT_MUTED,
};
use crate::dashboard::DashboardApp;
use eframe::egui::{self, RichText};
use std::collections::BTreeMap;

pub fn show(app: &mut DashboardApp, ui: &mut egui::Ui) {
    let snap = &app.snapshot;
    let mut save_run_ann: Option<(u8, String, String)> = None;
    let total_recorded = snap.jobs.len();
    let total_planned = snap
        .meta
        .as_ref()
        .map(|m| m.total_planned_jobs as usize)
        .unwrap_or(total_recorded)
        .max(total_recorded);

    let mut succeeded = 0_usize;
    let mut partial = 0_usize;
    let mut failed = 0_usize;
    let mut skipped = 0_usize;
    let mut total_wall_s = 0.0_f64;
    for j in &snap.jobs {
        total_wall_s += j.wall_s;
        match j.status.as_str() {
            "succeeded" => succeeded += 1,
            "partial" => partial += 1,
            "failed" => failed += 1,
            "skipped" => skipped += 1,
            _ => {}
        }
    }

    let top_if = snap
        .if_summaries
        .iter()
        .max_by(|a, b| {
            a.total_passed
                .cmp(&b.total_passed)
                .then_with(|| a.decode_tps.total_cmp(&b.decode_tps))
        });

    let fastest_job = snap
        .jobs
        .iter()
        .filter(|j| j.status == "succeeded" && j.decode_tps > 0.0)
        .max_by(|a, b| a.decode_tps.total_cmp(&b.decode_tps));

    let verify_pass = snap
        .coding
        .iter()
        .filter(|c| c.verify_script_ok == Some(true))
        .count();
    let html_js_ok = snap
        .coding
        .iter()
        .filter(|c| c.has_html && c.js_syntax_ok == Some(true))
        .count();

    egui::ScrollArea::vertical()
        .id_salt("overview_scroll")
        .show(ui, |ui| {
            // 1. KPI strip
            ui.columns(5, |cols| {
                let pct = if total_planned > 0 {
                    (total_recorded as f64) * 100.0 / (total_planned as f64)
                } else {
                    0.0
                };
                theme::kpi_card(
                    &mut cols[0],
                    "SUITE PROGRESS",
                    &format!("{}/{} ({:.0}%)", total_recorded, total_planned, pct),
                    &format!(
                        "{} ok · {} part · {} fail · {} skip",
                        succeeded, partial, failed, skipped
                    ),
                    if total_planned > 0 && total_recorded >= total_planned {
                        ACCENT_GREEN
                    } else {
                        ACCENT_CYAN
                    },
                );

                if let Some(best) = top_if {
                    theme::kpi_card(
                        &mut cols[1],
                        "TOP IF SCORE (EN/VI)",
                        &format!("{}/{}", best.total_passed, best.total_prompts),
                        &format!("{} [{}]", best.model_slug, best.engine),
                        ACCENT_GREEN,
                    );
                } else {
                    theme::kpi_card(
                        &mut cols[1],
                        "TOP IF SCORE (EN/VI)",
                        "-",
                        "No IF evals synced",
                        TEXT_MUTED,
                    );
                }

                if let Some(fast) = fastest_job {
                    theme::kpi_card(
                        &mut cols[2],
                        "FASTEST DECODE",
                        &format!("{:.1} t/s", fast.decode_tps),
                        &format!("{} [{} · {}]", fast.model_slug, fast.engine, fast.suite),
                        ACCENT_BLUE,
                    );
                } else {
                    theme::kpi_card(
                        &mut cols[2],
                        "FASTEST DECODE",
                        "-",
                        "No completed jobs yet",
                        TEXT_MUTED,
                    );
                }

                theme::kpi_card(
                    &mut cols[3],
                    "CODING VERIFICATIONS",
                    &format!("{} VERIFY / {} JS_OK", verify_pass, html_js_ok),
                    &format!("{} total agent builds", snap.coding.len()),
                    if verify_pass > 0 {
                        ACCENT_PURPLE
                    } else {
                        TEXT_MUTED
                    },
                );

                if let Some(latest) = app.live_hw_history.back() {
                    let hottest = latest
                        .gpus
                        .iter()
                        .max_by(|a, b| {
                            a.vram_used_mib
                                .total_cmp(&b.vram_used_mib)
                                .then_with(|| a.gpu_util_pct.total_cmp(&b.gpu_util_pct))
                        });
                    if let Some(g) = hottest {
                        let pwr = g
                            .power_watts
                            .map(|w| format!("{:.0}W", w))
                            .unwrap_or_else(|| "-".into());
                        let temp = g
                            .temp_celsius
                            .map(|t| format!("{:.0}C", t))
                            .unwrap_or_else(|| "-".into());
                        theme::kpi_card(
                            &mut cols[4],
                            &format!("LIVE GPU {}", g.index),
                            &format!("{} · {} · {:.0}%", pwr, temp, g.gpu_util_pct),
                            &format!(
                                "VRAM {:.1}/{:.1} GiB",
                                g.vram_used_mib / 1024.0,
                                g.vram_total_mib / 1024.0
                            ),
                            if g.gpu_util_pct > 25.0 {
                                ACCENT_AMBER
                            } else {
                                ACCENT_GREEN
                            },
                        );
                    } else {
                        theme::kpi_card(
                            &mut cols[4],
                            "LIVE HOST CPU",
                            &format!("{:.0}%", latest.cpu_util_pct),
                            &format!(
                                "RAM {:.1}/{:.1} GiB",
                                latest.ram_used_mib / 1024.0,
                                latest.ram_total_mib / 1024.0
                            ),
                            ACCENT_BLUE,
                        );
                    }
                } else {
                    theme::kpi_card(
                        &mut cols[4],
                        "LIVE TELEMETRY",
                        "Polling...",
                        "Waiting for 1 Hz sample",
                        TEXT_MUTED,
                    );
                }
            });

            ui.add_space(10.0);

            // 2. Overall & per-tier progress breakdown
            theme::card_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.strong("Run Progress & Tier Breakdown");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!(
                                "Cumulative job wall time: {}  |  Trials in SQLite: {}",
                                theme::fmt_duration(total_wall_s),
                                snap.trial_index.len()
                            ))
                            .small()
                            .color(TEXT_MUTED),
                        );
                    });
                });
                ui.add_space(6.0);
                let frac = if total_planned > 0 {
                    (total_recorded as f32 / total_planned as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                ui.add(
                    egui::ProgressBar::new(frac)
                        .desired_height(18.0)
                        .text(format!(
                            "{} / {} jobs recorded ({:.1}%)",
                            total_recorded,
                            total_planned,
                            frac * 100.0
                        ))
                        .fill(if total_planned > 0 && total_recorded >= total_planned {
                            ACCENT_GREEN
                        } else {
                            ACCENT_BLUE
                        }),
                );

                // Count per-tier stats
                #[derive(Default)]
                struct TierCounts {
                    ok: usize,
                    part: usize,
                    fail: usize,
                    skip: usize,
                    planned: usize,
                }
                let mut tier_counts: BTreeMap<(usize, String), TierCounts> = BTreeMap::new();
                if let Some(meta) = &snap.meta {
                    for m in &meta.catalog {
                        let suites_per_engine = if m.supports_vision { 5 } else { 4 };
                        let planned = m.engines.len() * suites_per_engine;
                        let key = (theme::tier_rank(&m.tier), m.tier.clone());
                        tier_counts.entry(key).or_default().planned += planned;
                    }
                }
                for j in &snap.jobs {
                    let key = (theme::tier_rank(&j.tier), j.tier.clone());
                    let entry = tier_counts.entry(key).or_default();
                    match j.status.as_str() {
                        "succeeded" => entry.ok += 1,
                        "partial" => entry.part += 1,
                        "failed" => entry.fail += 1,
                        "skipped" => entry.skip += 1,
                        _ => {}
                    }
                }

                if !tier_counts.is_empty() {
                    ui.add_space(8.0);
                    egui::Grid::new("tier_progress_grid")
                        .num_columns(3)
                        .spacing([12.0, 6.0])
                        .striped(false)
                        .show(ui, |ui| {
                            for ((_, tier), tc) in tier_counts {
                                let TierCounts {
                                    ok,
                                    part,
                                    fail,
                                    skip,
                                    planned,
                                } = tc;
                                let done = ok + part + fail + skip;
                                let denom = planned.max(done).max(1);
                                let f = (done as f32 / denom as f32).clamp(0.0, 1.0);
                                ui.label(
                                    RichText::new(theme::tier_label(&tier))
                                        .strong()
                                        .small(),
                                );
                                ui.add(
                                    egui::ProgressBar::new(f)
                                        .desired_width(280.0)
                                        .desired_height(13.0)
                                        .fill(if done >= denom && fail == 0 {
                                            ACCENT_GREEN
                                        } else if fail > 0 && done >= denom {
                                            ACCENT_AMBER
                                        } else {
                                            ACCENT_CYAN
                                        }),
                                );
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(format!("{}/{}", done, denom))
                                            .small()
                                            .monospace(),
                                    );
                                    if ok > 0 {
                                        ui.label(
                                            RichText::new(format!("{} ok", ok))
                                                .small()
                                                .color(ACCENT_GREEN),
                                        );
                                    }
                                    if part > 0 {
                                        ui.label(
                                            RichText::new(format!("{} part", part))
                                                .small()
                                                .color(ACCENT_AMBER),
                                        );
                                    }
                                    if fail > 0 {
                                        ui.label(
                                            RichText::new(format!("{} fail", fail))
                                                .small()
                                                .color(ACCENT_RED),
                                        );
                                    }
                                    if skip > 0 {
                                        ui.label(
                                            RichText::new(format!("{} skip", skip))
                                                .small()
                                                .color(ACCENT_SLATE),
                                        );
                                    }
                                });
                                ui.end_row();
                            }
                        });
                }
            });

            ui.add_space(10.0);

            // 3. Split: Live master.log tail (left) + GPU isolation / metadata / CLI helpers (right)
            ui.columns(2, |cols| {
                // Left: Live log tail
                theme::card_frame().show(&mut cols[0], |ui| {
                    ui.horizontal(|ui| {
                        ui.strong("Live Log Tail (master.log)");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.checkbox(&mut app.overview_log_autoscroll, "Auto-scroll");
                            ui.add(
                                egui::TextEdit::singleline(&mut app.overview_log_filter)
                                    .hint_text("Filter log...")
                                    .desired_width(140.0),
                            );
                        });
                    });
                    ui.add_space(4.0);
                    let filter_lc = app.overview_log_filter.trim().to_ascii_lowercase();
                    theme::code_frame().show(ui, |ui| {
                        egui::ScrollArea::vertical()
                            .id_salt("master_log_scroll")
                            .max_height(330.0)
                            .stick_to_bottom(app.overview_log_autoscroll)
                            .show(ui, |ui| {
                                ui.set_min_width(ui.available_width());
                                if snap.log_tail.is_empty() {
                                    ui.label(
                                        RichText::new(
                                            "No master.log found for this run (or run has no log entries yet).",
                                        )
                                        .small()
                                        .color(TEXT_MUTED),
                                    );
                                } else {
                                    let mut shown = 0_usize;
                                    for line in &snap.log_tail {
                                        if !filter_lc.is_empty()
                                            && !line.to_ascii_lowercase().contains(&filter_lc)
                                        {
                                            continue;
                                        }
                                        shown += 1;
                                        let color = if line.contains("FAIL")
                                            || line.contains("ERROR")
                                            || line.contains("failed")
                                        {
                                            ACCENT_RED
                                        } else if line.contains("WARN")
                                            || line.contains("fallback")
                                            || line.contains("partial")
                                        {
                                            ACCENT_AMBER
                                        } else if line.contains("succeeded")
                                            || line.contains("VERIFY_PASS")
                                        {
                                            ACCENT_GREEN
                                        } else {
                                            theme::TEXT_PRIMARY
                                        };
                                        ui.label(
                                            RichText::new(line)
                                                .monospace()
                                                .size(11.0)
                                                .color(color),
                                        );
                                    }
                                    if shown == 0 {
                                        ui.label(
                                            RichText::new("No log lines match the current filter.")
                                                .small()
                                                .color(TEXT_MUTED),
                                        );
                                    }
                                }
                            });
                    });
                });

                // Right: Live GPU strip + Run metadata + CLI command reference
                cols[1].vertical(|ui| {
                    theme::card_frame().show(ui, |ui| {
                        ui.strong("Live GPU Isolation Strip");
                        ui.add_space(4.0);
                        if let Some(latest) = app.live_hw_history.back() {
                            if latest.gpus.is_empty() {
                                ui.label(
                                    RichText::new("No discrete GPUs reported by telemetry backend.")
                                        .small()
                                        .color(TEXT_MUTED),
                                );
                            } else {
                                for g in &latest.gpus {
                                    let frac = if g.vram_total_mib > 0.0 {
                                        (g.vram_used_mib / g.vram_total_mib) as f32
                                    } else {
                                        0.0
                                    };
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(format!("GPU {}: {}", g.index, g.name))
                                                .small()
                                                .strong(),
                                        );
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                let meta = format!(
                                                    "{} · {} · SM {:.0}%",
                                                    g.power_watts
                                                        .map(|w| format!("{:.0}W", w))
                                                        .unwrap_or_else(|| "-".into()),
                                                    g.temp_celsius
                                                        .map(|t| format!("{:.0}C", t))
                                                        .unwrap_or_else(|| "-".into()),
                                                    g.gpu_util_pct
                                                );
                                                ui.label(RichText::new(meta).small().monospace());
                                            },
                                        );
                                    });
                                    ui.add(
                                        egui::ProgressBar::new(frac.clamp(0.0, 1.0))
                                            .desired_height(10.0)
                                            .text(format!(
                                                "{:.0} / {:.0} MiB ({:.0}%)",
                                                g.vram_used_mib,
                                                g.vram_total_mib,
                                                frac * 100.0
                                            ))
                                            .fill(if frac > 0.85 {
                                                ACCENT_AMBER
                                            } else {
                                                theme::gpu_series_color(g.index as usize)
                                            }),
                                    );
                                    ui.add_space(4.0);
                                }
                            }
                        } else {
                            ui.label(RichText::new("Waiting for telemetry sample...").small());
                        }
                    });

                    ui.add_space(8.0);

                    if let Some(meta) = &snap.meta {
                        theme::card_frame().show(ui, |ui| {
                            ui.strong("Run Environment Metadata");
                            ui.add_space(4.0);
                            egui::Grid::new("run_env_grid")
                                .num_columns(2)
                                .spacing([12.0, 3.0])
                                .show(ui, |ui| {
                                    meta_row(ui, "Target GPU", &meta.target_gpu_name);
                                    if !snap.run_env.gpu_power_limit_w.is_empty() {
                                        meta_row(
                                            ui,
                                            "Power Limit",
                                            &format!("{} W", snap.run_env.gpu_power_limit_w),
                                        );
                                    }
                                    meta_row(ui, "llama-server", &meta.llama_server_version);
                                    meta_row(ui, "Ollama", &meta.ollama_version);
                                    if !snap.run_env.node_version.is_empty() {
                                        meta_row(ui, "Node.js", &snap.run_env.node_version);
                                    }
                                    if snap.run_env.cooldown_ms.is_some()
                                        || snap.run_env.project_timeout_secs.is_some()
                                    {
                                        meta_row(
                                            ui,
                                            "Cooldown / Timeout",
                                            &format!(
                                                "{} ms / {} s",
                                                snap.run_env.cooldown_ms.unwrap_or(0),
                                                snap.run_env.project_timeout_secs.unwrap_or(0)
                                            ),
                                        );
                                    }
                                    meta_row(
                                        ui,
                                        "Catalog models",
                                        &format!(
                                            "{} runnable, {} excluded",
                                            meta.catalog.len(),
                                            meta.incompatible.len()
                                        ),
                                    );
                                    meta_row(ui, "Created", &theme::fmt_iso_short(&meta.created_at));
                                    meta_row(ui, "Updated", &theme::fmt_iso_short(&meta.updated_at));
                                });
                            if !snap.run_id.is_empty() {
                                ui.separator();
                                let existing = snap.annotations.get("run");
                                let cur_stars = existing.map(|a| a.stars).unwrap_or(0);
                                let cur_tags = existing.map(|a| a.tags.clone()).unwrap_or_default();
                                let stored_note = existing.map(|a| a.note.clone()).unwrap_or_default();
                                let buf_id = format!("{}|run", snap.run_id);
                                let (note_draft, dirty) = app
                                    .inspector
                                    .inline_note_buffers
                                    .entry(buf_id)
                                    .or_insert_with(|| (stored_note.clone(), false));
                                if !*dirty && *note_draft != stored_note {
                                    *note_draft = stored_note;
                                }
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(RichText::new("Run Rating:").small().strong().color(TEXT_MUTED));
                                    if let Some(new_s) = theme::star_rating_widget(ui, cur_stars, true, true) {
                                        save_run_ann = Some((new_s, note_draft.clone(), cur_tags.clone()));
                                    }
                                    ui.label(
                                        RichText::new(format!("({} item(s) annotated)", snap.annotations.len()))
                                            .small()
                                            .color(TEXT_MUTED),
                                    );
                                });
                                ui.horizontal(|ui| {
                                    let resp = ui.add(
                                        egui::TextEdit::singleline(note_draft)
                                            .hint_text("Run-level inspection note...")
                                            .desired_width((ui.available_width() - 80.0).max(120.0)),
                                    );
                                    if resp.changed() {
                                        *dirty = true;
                                    }
                                    let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                                    if enter || ui.add_enabled(*dirty, egui::Button::new("Save Note").small()).clicked() {
                                        save_run_ann = Some((cur_stars, note_draft.clone(), cur_tags));
                                    }
                                });
                            }
                        });
                        ui.add_space(8.0);
                    }

                    // CLI Trigger Commands (read-only monitoring-first helper)
                    theme::card_frame().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.strong("CLI Reference Commands");
                            ui.label(
                                RichText::new("(or launch directly from Run Setup)")
                                    .small()
                                    .color(TEXT_MUTED),
                            );
                        });
                        ui.add_space(4.0);
                        let run_id = if snap.run_id.is_empty() {
                            "<run-id>"
                        } else {
                            snap.run_id.as_str()
                        };
                        let cmds = [
                            ("Sync DB", "llm-bench sync --data-dir ./benchmark-outputs".to_string()),
                            (
                                "Resume",
                                format!(
                                    "python3 scripts/run_offline_rtx3090_suite.py --run-id {}",
                                    run_id
                                ),
                            ),
                            (
                                "Status",
                                "systemctl --user status llm-bench-rtx3090.service --no-pager"
                                    .to_string(),
                            ),
                            (
                                "Follow log",
                                format!("tail -f benchmark-outputs/runs/{}/master.log", run_id),
                            ),
                        ];
                        for (label, cmd) in cmds {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!("{:<10}", label))
                                        .small()
                                        .color(TEXT_MUTED)
                                        .monospace(),
                                );
                                if ui.small_button("Copy").clicked() {
                                    ui.ctx().copy_text(cmd.clone());
                                    app.status_banner = format!("Copied {} command to clipboard", label);
                                }
                                ui.label(RichText::new(&cmd).small().monospace());
                            });
                        }
                    });
                });
            });

            // 4. Collapsible incompatible / excluded models audit
            if let Some(meta) = &snap.meta {
                if !meta.incompatible.is_empty() {
                    ui.add_space(10.0);
                    theme::card_frame().show(ui, |ui| {
                        egui::CollapsingHeader::new(format!(
                            "Incompatible / Excluded Models ({})",
                            meta.incompatible.len()
                        ))
                        .id_salt("incompat_models_hdr")
                        .default_open(false)
                        .show(ui, |ui| {
                            for item in &meta.incompatible {
                                ui.add_space(4.0);
                                ui.horizontal_wrapped(|ui| {
                                    theme::badge(ui, "EXCLUDED", ACCENT_SLATE);
                                    ui.strong(&item.folder_or_name);
                                });
                                ui.label(RichText::new(&item.reason).small().color(TEXT_MUTED));
                                if !item.remediation.is_empty() {
                                    ui.label(
                                        RichText::new(format!("Fix: {}", item.remediation))
                                            .small()
                                            .color(ACCENT_AMBER),
                                    );
                                }
                                ui.separator();
                            }
                        });
                    });
                }
            }
        });

    if let Some((stars, note, tags)) = save_run_ann {
        app.save_result_annotation("run", "run", stars, &note, &tags);
    }
}

fn meta_row(ui: &mut egui::Ui, label: &str, value: &str) {
    ui.label(RichText::new(label).small().color(TEXT_MUTED));
    let shown = if value.is_empty() { "-" } else { value };
    ui.label(RichText::new(shown).small());
    ui.end_row();
}
