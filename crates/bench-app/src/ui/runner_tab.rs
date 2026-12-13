use crate::presets::builtin_trial_prompt_suite;
use crate::ui::BenchDesktopApp;
use bench_core::{LlamaCppRecipe, ModelTarget, PromptItem};
use eframe::egui;
use std::sync::atomic::Ordering;

pub fn show(app: &mut BenchDesktopApp, ui: &mut egui::Ui) {
    ui.columns(2, |cols| {
        // LEFT COLUMN: Models, Recipes, Harnesses & Run Controls
        egui::ScrollArea::vertical()
            .id_salt("runner_left")
            .show(&mut cols[0], |ui| {
                ui.heading("1. Select Models & Engine Recipes (Sequential)");
                ui.horizontal(|ui| {
                    ui.label("Ollama URL:");
                    ui.text_edit_singleline(&mut app.ollama_url);
                    if ui.button("🔄 Refresh").clicked() {
                        app.trigger_model_discovery();
                    }
                });
                ui.label(egui::RichText::new(&app.discovery_status).small().weak());

                ui.add_space(6.0);
                let mut quick_add_llama: Option<(String, String)> = None;

                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.strong("Ollama Models (P0)");
                    if app.discovered_models.is_empty() {
                        ui.label("No Ollama models discovered yet.");
                    } else {
                        egui::ScrollArea::vertical()
                            .id_salt("ollama_model_list")
                            .max_height(190.0)
                            .show(ui, |ui| {
                                for m in &app.discovered_models {
                                    ui.horizontal(|ui| {
                                        let mut checked =
                                            app.selected_ollama_models.contains(&m.model_id);
                                        let label = format!(
                                            "{} ({:.1} GB{})",
                                            m.model_id,
                                            (m.size_bytes as f64) / 1e9,
                                            m.quantization
                                                .as_deref()
                                                .map(|q| format!(", {}", q))
                                                .unwrap_or_default()
                                        );
                                        if ui.checkbox(&mut checked, label).changed() {
                                            if checked {
                                                app.selected_ollama_models
                                                    .insert(m.model_id.clone());
                                            } else {
                                                app.selected_ollama_models.remove(&m.model_id);
                                            }
                                        }
                                        if m.gguf_path.is_some()
                                            && ui
                                                .small_button("+ llama.cpp")
                                                .on_hover_text(
                                                    "Create a llama.cpp recipe using this Ollama model's GGUF blob",
                                                )
                                                .clicked()
                                        {
                                            quick_add_llama = Some((
                                                m.model_id.clone(),
                                                format!("ollama://{}", m.model_id),
                                            ));
                                        }
                                    });
                                }
                            });
                    }
                });

                if let Some((model_id, source)) = quick_add_llama {
                    let recipe = LlamaCppRecipe {
                        model_source: source,
                        ..Default::default()
                    };
                    let target = ModelTarget::llamacpp(&model_id, "fa-on-f16kv", recipe);
                    match app.store.save_config("model_target", &target.id, &target) {
                        Ok(_) => {
                            app.selected_recipe_ids.insert(target.id.clone());
                            app.saved_targets = app.store.load_saved_targets().unwrap_or_default();
                        }
                        Err(e) => {
                            tracing::warn!("Failed saving quick llama.cpp recipe: {}", e);
                            app.active_banner = format!("Failed saving llama.cpp recipe: {}", e);
                        }
                    }
                }

                ui.add_space(6.0);
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.strong("Saved Custom Recipes (llama.cpp P0 / vLLM P1 / MLX P1 macOS)");
                    if app.saved_targets.is_empty() {
                        ui.label(
                            egui::RichText::new(
                                "No custom recipes saved yet. Click '+ llama.cpp' above or configure one in the Recipes tab.",
                            )
                            .small()
                            .weak(),
                        );
                    } else {
                        for t in &app.saved_targets {
                            let supported = t.recipe.kind().is_supported_on_current_os();
                            let mut checked = app.selected_recipe_ids.contains(&t.id);
                            let label = format!(
                                "[{}] {} ({}){}",
                                t.recipe.kind().as_str(),
                                t.model_id,
                                t.config_name,
                                if supported { "" } else { " [macOS only]" }
                            );
                            ui.add_enabled_ui(supported, |ui| {
                                if ui.checkbox(&mut checked, label).changed() {
                                    if checked {
                                        app.selected_recipe_ids.insert(t.id.clone());
                                    } else {
                                        app.selected_recipe_ids.remove(&t.id);
                                    }
                                }
                            });
                        }
                    }
                });

                ui.add_space(8.0);
                ui.heading("2. GPU Selection & Isolation Matrix");
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.label(
                        egui::RichText::new(
                            "Select one or more GPU profiles to benchmark sequentially with strict per-process isolation (unchecked = engine default).",
                        )
                        .small()
                        .weak(),
                    );
                    for profile in &app.available_gpu_profiles {
                        let mut checked = app.selected_gpu_profiles.contains(&profile.profile_name);
                        let desc = format!(
                            "{} ({:?}, gpus={:?}, split={}, kv={})",
                            profile.profile_name,
                            profile.mode,
                            profile.gpu_indices,
                            profile.split_mode.as_deref().unwrap_or("auto"),
                            profile.kv_cache_type.as_deref().unwrap_or("default"),
                        );
                        if ui.checkbox(&mut checked, desc).changed() {
                            if checked {
                                app.selected_gpu_profiles.insert(profile.profile_name.clone());
                            } else {
                                app.selected_gpu_profiles.remove(&profile.profile_name);
                            }
                        }
                    }
                    ui.horizontal(|ui| {
                        ui.label("Custom tuning spec:");
                        ui.add(
                            egui::TextEdit::singleline(&mut app.custom_gpu_spec)
                                .hint_text("e.g. 0,1;split=layer;spread=true;kv=q8_0;name=dual-q8"),
                        );
                    });
                });

                ui.add_space(8.0);
                ui.heading("3. Select Harness(es)");
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    for av in &app.harness_availability {
                        ui.horizontal(|ui| {
                            let mut checked = app.selected_harnesses.contains(&av.name);
                            let badge = if av.available { "●" } else { "○" };
                            let color = if av.available {
                                egui::Color32::from_rgb(102, 187, 106)
                            } else {
                                egui::Color32::GRAY
                            };
                            ui.label(egui::RichText::new(badge).color(color));
                            if ui
                                .checkbox(
                                    &mut checked,
                                    format!("[{}] {}", av.priority, av.name),
                                )
                                .changed()
                            {
                                if checked {
                                    app.selected_harnesses.insert(av.name.clone());
                                } else if app.selected_harnesses.len() > 1 {
                                    app.selected_harnesses.remove(&av.name);
                                }
                            }
                            if !av.available {
                                ui.label(egui::RichText::new("(not on PATH)").small().weak());
                            }
                        });
                    }
                });

                ui.add_space(8.0);
                ui.heading("4. Execution & Sampling Parameters");
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    egui::Grid::new("sampling_grid")
                        .num_columns(4)
                        .spacing([10.0, 6.0])
                        .show(ui, |ui| {
                            ui.label("Run Name:");
                            ui.text_edit_singleline(&mut app.run_name);
                            ui.label("Max Tokens:");
                            ui.add(egui::DragValue::new(&mut app.sampling.max_tokens).range(16..=32768));
                            ui.end_row();

                            ui.label("Temperature:");
                            ui.add(
                                egui::DragValue::new(&mut app.sampling.temperature)
                                    .speed(0.05)
                                    .range(0.0..=2.0),
                            );
                            ui.label("Iterations:");
                            ui.add(egui::DragValue::new(&mut app.iterations).range(1..=10));
                            ui.end_row();

                            ui.label("Warmup Runs:");
                            ui.add(egui::DragValue::new(&mut app.warmup_runs).range(0..=3));
                            ui.label("Cooldown (ms):");
                            ui.add(egui::DragValue::new(&mut app.cooldown_ms).range(0..=10000));
                            ui.end_row();
                        });

                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        let start_btn = egui::Button::new(
                            egui::RichText::new("▶ Start Sequential Benchmark")
                                .strong()
                                .size(15.0),
                        )
                        .fill(egui::Color32::from_rgb(33, 150, 243));

                        if ui.add_enabled(!app.is_running, start_btn).clicked() {
                            app.start_benchmark();
                        }
                        if app.is_running
                            && ui
                                .button(
                                    egui::RichText::new("⏹ Cancel")
                                        .color(egui::Color32::from_rgb(239, 83, 80)),
                                )
                                .clicked()
                        {
                            app.cancel_flag.store(true, Ordering::Relaxed);
                        }
                    });
                });
            });

        // RIGHT COLUMN: Prompt Suite, Isolation System Prompt & Live Console
        egui::ScrollArea::vertical()
            .id_salt("runner_right")
            .show(&mut cols[1], |ui| {
                ui.horizontal(|ui| {
                    ui.heading("4. Prompts & Isolation System Prompt");
                    if ui.small_button("Load Built-in Trial Suite").clicked() {
                        app.suite = builtin_trial_prompt_suite();
                    }
                    if ui.small_button("+ Add Prompt").clicked() {
                        let next_num = app
                            .suite
                            .prompts
                            .iter()
                            .filter_map(|p| p.id.strip_prefix("prompt_")?.parse::<usize>().ok())
                            .max()
                            .unwrap_or(app.suite.prompts.len())
                            + 1;
                        app.suite.prompts.push(PromptItem {
                            id: format!("prompt_{}", next_num),
                            title: format!("Custom Prompt {}", next_num),
                            category: "custom".into(),
                            prompt: String::new(),
                            system_prompt_override: None,
                            seed_dir: None,
                            max_tokens_override: None,
                            images: Vec::new(),
                        });
                    }
                });

                egui::CollapsingHeader::new("System Prompt Template (Workspace Isolation)")
                    .default_open(false)
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new(
                                "Placeholders: {{workspace_dir}}, {{output_dir}}, {{model}}, {{config}}, {{prompt_id}}, {{run_id}}",
                            )
                            .small()
                            .weak(),
                        );
                        ui.add(
                            egui::TextEdit::multiline(&mut app.suite.system_prompt_template)
                                .desired_rows(5)
                                .desired_width(f32::INFINITY)
                                .code_editor(),
                        );
                    });

                ui.add_space(6.0);
                let mut remove_idx: Option<usize> = None;
                for (i, p) in app.suite.prompts.iter_mut().enumerate() {
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(format!("#{}", i + 1));
                            ui.add(egui::TextEdit::singleline(&mut p.title).desired_width(220.0));
                            ui.label("ID:");
                            ui.add(egui::TextEdit::singleline(&mut p.id).desired_width(130.0));
                            if ui.small_button("🗑").clicked() {
                                remove_idx = Some(i);
                            }
                        });
                        ui.add(
                            egui::TextEdit::multiline(&mut p.prompt)
                                .desired_rows(3)
                                .desired_width(f32::INFINITY),
                        );
                    });
                }
                if let Some(idx) = remove_idx {
                    app.suite.prompts.remove(idx);
                }

                ui.add_space(8.0);
                ui.heading("5. Live Progress & Streaming Output");
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.label(egui::RichText::new(&app.active_banner).strong());
                    if app.progress_total > 0 {
                        let frac = (app.progress_step as f32) / (app.progress_total as f32);
                        ui.add(
                            egui::ProgressBar::new(frac)
                                .text(format!("{}/{}", app.progress_step, app.progress_total)),
                        );
                    }

                    ui.add_space(4.0);
                    ui.strong("Live Stream:");
                    egui::ScrollArea::vertical()
                        .id_salt("live_stream_scroll")
                        .max_height(140.0)
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            ui.add(
                                egui::TextEdit::multiline(&mut app.live_stream_buf.as_str())
                                    .desired_width(f32::INFINITY)
                                    .code_editor(),
                            );
                        });

                    ui.add_space(4.0);
                    ui.strong("Execution Log:");
                    egui::ScrollArea::vertical()
                        .id_salt("event_log_scroll")
                        .max_height(120.0)
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            for line in &app.event_log {
                                ui.label(egui::RichText::new(line).monospace().small());
                            }
                        });
                });
            });
    });
}
