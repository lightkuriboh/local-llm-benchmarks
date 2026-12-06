use crate::ui::{BenchDesktopApp, InspectorFileTab};
use bench_core::open_in_file_manager;
use eframe::egui;
use std::fs;

pub fn show(app: &mut BenchDesktopApp, ui: &mut egui::Ui) {
    ui.heading("Output Folder & Artifact Inspector");
    ui.label(
        egui::RichText::new(
            "Every model × config × harness × prompt trial is saved into its own isolated folder with workspace files, prompt, response, metrics, and proxy traces.",
        )
        .small()
        .weak(),
    );
    ui.add_space(6.0);

    ui.columns(3, |cols| {
        // Left column: Trial selector list
        egui::Frame::group(cols[0].style()).show(&mut cols[0], |ui| {
            ui.strong("Trials in Selected Run");
            egui::ScrollArea::vertical()
                .id_salt("inspector_trials")
                .show(ui, |ui| {
                    for t in &app.selected_run_trials {
                        let sel = app.inspector_trial_id.as_deref() == Some(&t.id);
                        let lbl = format!(
                            "{} [{}]\n{} · {:.1} t/s",
                            t.model_id, t.config_name, t.prompt_title, t.metrics.decode_tps
                        );
                        if ui.selectable_label(sel, lbl).clicked() {
                            app.inspector_trial_id = Some(t.id.clone());
                            app.inspector_selected_ws_file = None;
                        }
                    }
                });
        });

        // Right 2 columns combined via nested area — use col[1] for overview + col[2] for viewer
        let trial_opt = app
            .inspector_trial_id
            .as_deref()
            .and_then(|tid| app.selected_run_trials.iter().find(|t| t.id == tid))
            .cloned();

        if let Some(trial) = trial_opt {
            // Middle column: Folder metadata + workspace files
            egui::Frame::group(cols[1].style()).show(&mut cols[1], |ui| {
                ui.strong(format!(
                    "{} ({}) via {}",
                    trial.model_id, trial.config_name, trial.harness_name
                ));
                ui.label(format!("Prompt: {}", trial.prompt_title));
                ui.add_space(4.0);

                ui.label(egui::RichText::new("Output Folder:").strong());
                ui.label(
                    egui::RichText::new(trial.output_dir.display().to_string())
                        .monospace()
                        .small(),
                );
                ui.horizontal(|ui| {
                    if ui.button("📂 Open Output Folder").clicked() {
                        let _ = open_in_file_manager(&trial.output_dir);
                    }
                    if ui.button("📁 Open Workspace").clicked() {
                        let _ = open_in_file_manager(&trial.workspace_dir);
                    }
                });

                ui.separator();
                ui.strong("Metrics Snapshot");
                ui.label(format!(
                    "Decode: {:.1} tok/s | Prefill: {:.1} tok/s | E2E: {:.1} tok/s",
                    trial.metrics.decode_tps, trial.metrics.prefill_tps, trial.metrics.e2e_tps
                ));
                ui.label(format!(
                    "TTFT: {:.0} ms | Load: {:.0} ms | ITL p50/p95/p99: {:.1}/{:.1}/{:.1} ms",
                    trial.metrics.ttft_ms,
                    trial.metrics.load_duration_ms,
                    trial.metrics.itl_p50_ms,
                    trial.metrics.itl_p95_ms,
                    trial.metrics.itl_p99_ms
                ));
                ui.label(format!(
                    "Tokens: {} prompt ({} cached) + {} completion [{:?}]",
                    trial.metrics.prompt_tokens,
                    trial.metrics.cached_prompt_tokens,
                    trial.metrics.completion_tokens,
                    trial.metrics.token_count_source
                ));
                ui.label(format!(
                    "Peak VRAM: {:.0} MiB (Δ {:.0} MiB) | Energy: {} | Tok/J: {}",
                    trial.telemetry.total_vram_peak_mib,
                    trial.telemetry.total_vram_delta_mib,
                    trial
                        .telemetry
                        .total_energy_joules
                        .map(|j| format!("{:.1} J", j))
                        .unwrap_or_else(|| "-".into()),
                    trial
                        .metrics
                        .tokens_per_joule
                        .map(|v| format!("{:.2}", v))
                        .unwrap_or_else(|| "-".into()),
                ));

                ui.separator();
                ui.strong(format!(
                    "Created Workspace Files ({})",
                    trial.files_created.len()
                ));
                if trial.files_created.is_empty() {
                    ui.label(
                        egui::RichText::new("No files written directly into workspace/ (see response.md).")
                            .small()
                            .weak(),
                    );
                } else {
                    for f in &trial.files_created {
                        let sel = app.inspector_selected_ws_file.as_deref() == Some(f.as_str());
                        if ui.selectable_label(sel, f).clicked() {
                            app.inspector_selected_ws_file = Some(f.clone());
                            app.inspector_tab = InspectorFileTab::WorkspaceFiles;
                        }
                    }
                }
            });

            // Right column: Artifact viewer
            egui::Frame::group(cols[2].style()).show(&mut cols[2], |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.selectable_value(
                        &mut app.inspector_tab,
                        InspectorFileTab::Response,
                        "response.md",
                    );
                    ui.selectable_value(
                        &mut app.inspector_tab,
                        InspectorFileTab::Prompt,
                        "prompt.md",
                    );
                    ui.selectable_value(
                        &mut app.inspector_tab,
                        InspectorFileTab::Metadata,
                        "metadata.json",
                    );
                    ui.selectable_value(
                        &mut app.inspector_tab,
                        InspectorFileTab::ProxyTrace,
                        "proxy_trace.jsonl",
                    );
                    ui.selectable_value(
                        &mut app.inspector_tab,
                        InspectorFileTab::HarnessLog,
                        "harness.log",
                    );
                    ui.selectable_value(
                        &mut app.inspector_tab,
                        InspectorFileTab::WorkspaceFiles,
                        "workspace file",
                    );
                });
                ui.separator();

                let content = match app.inspector_tab {
                    InspectorFileTab::Response => {
                        fs::read_to_string(trial.output_dir.join("response.md"))
                            .unwrap_or_else(|_| "(response.md not found)".into())
                    }
                    InspectorFileTab::Prompt => {
                        fs::read_to_string(trial.output_dir.join("prompt.md"))
                            .unwrap_or_else(|_| "(prompt.md not found)".into())
                    }
                    InspectorFileTab::Metadata => {
                        fs::read_to_string(trial.output_dir.join("metadata.json"))
                            .unwrap_or_else(|_| "(metadata.json not found)".into())
                    }
                    InspectorFileTab::ProxyTrace => {
                        fs::read_to_string(trial.output_dir.join("proxy_trace.jsonl"))
                            .unwrap_or_else(|_| "(No proxy trace — trial ran in Direct mode)".into())
                    }
                    InspectorFileTab::HarnessLog => {
                        fs::read_to_string(trial.output_dir.join("harness.log"))
                            .unwrap_or_else(|_| "(No external harness log for this trial)".into())
                    }
                    InspectorFileTab::WorkspaceFiles => {
                        if let Some(rel) = &app.inspector_selected_ws_file {
                            fs::read_to_string(trial.workspace_dir.join(rel))
                                .unwrap_or_else(|_| format!("Cannot read {}", rel))
                        } else {
                            "Select a created file from the middle pane to inspect it.".into()
                        }
                    }
                };

                egui::ScrollArea::vertical()
                    .id_salt("inspector_content_scroll")
                    .show(ui, |ui| {
                        let mut view_str = content;
                        ui.add(
                            egui::TextEdit::multiline(&mut view_str)
                                .desired_width(f32::INFINITY)
                                .code_editor(),
                        );
                    });
            });
        } else {
            cols[1].label("Select a trial on the left to inspect its output folder and files.");
        }
    });
}
