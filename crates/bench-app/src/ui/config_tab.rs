use crate::ui::BenchDesktopApp;
use bench_core::{McpServerConfig, ModelTarget};
use bench_engines::llamacpp::build_llama_server_args;
use eframe::egui;
use std::collections::BTreeMap;
use std::path::Path;

pub fn show(app: &mut BenchDesktopApp, ui: &mut egui::Ui) {
    egui::ScrollArea::vertical().show(ui, |ui| {
        ui.columns(2, |cols| {
            // LEFT: llama.cpp Recipe Builder
            egui::Frame::group(cols[0].style()).show(&mut cols[0], |ui| {
                ui.heading("llama.cpp Recipe Builder (P0)");
                ui.label(
                    egui::RichText::new(format!(
                        "Detected llama-server: {}",
                        app.llama_server_path
                            .as_ref()
                            .map(|p| p.display().to_string())
                            .unwrap_or_else(|| "NOT FOUND".into())
                    ))
                    .small()
                    .color(if app.llama_server_path.is_some() {
                        egui::Color32::from_rgb(102, 187, 106)
                    } else {
                        egui::Color32::from_rgb(239, 83, 80)
                    }),
                );

                ui.add_space(6.0);
                egui::Grid::new("llama_recipe_grid")
                    .num_columns(2)
                    .spacing([10.0, 6.0])
                    .show(ui, |ui| {
                        ui.label("Config Name:");
                        ui.text_edit_singleline(&mut app.draft_llama_name);
                        ui.end_row();

                        ui.label("Model Label:");
                        ui.text_edit_singleline(&mut app.draft_llama_model_label);
                        ui.end_row();

                        ui.label("GGUF / ollama:// source:");
                        ui.text_edit_singleline(&mut app.draft_llama.model_source);
                        ui.end_row();

                        ui.label("GPU Layers (-ngl):");
                        ui.add(egui::DragValue::new(&mut app.draft_llama.n_gpu_layers).range(0..=999));
                        ui.end_row();

                        ui.label("Context Size (-c):");
                        ui.add(
                            egui::DragValue::new(&mut app.draft_llama.ctx_size)
                                .range(512..=131072),
                        );
                        ui.end_row();

                        ui.label("Batch / uBatch (-b / -ub):");
                        ui.horizontal(|ui| {
                            ui.add(egui::DragValue::new(&mut app.draft_llama.batch_size));
                            ui.add(egui::DragValue::new(&mut app.draft_llama.ubatch_size));
                        });
                        ui.end_row();

                        ui.label("Flash Attention (-fa):");
                        egui::ComboBox::from_id_salt("fa_combo")
                            .selected_text(&app.draft_llama.flash_attn)
                            .show_ui(ui, |ui| {
                                for v in ["on", "off", "auto"] {
                                    ui.selectable_value(
                                        &mut app.draft_llama.flash_attn,
                                        v.to_string(),
                                        v,
                                    );
                                }
                            });
                        ui.end_row();

                        ui.label("KV Cache K / V (-ctk/-ctv):");
                        ui.horizontal(|ui| {
                            let ctk = app
                                .draft_llama
                                .cache_type_k
                                .get_or_insert_with(|| "f16".into());
                            ui.add(egui::TextEdit::singleline(ctk).desired_width(80.0));
                            let ctv = app
                                .draft_llama
                                .cache_type_v
                                .get_or_insert_with(|| "f16".into());
                            ui.add(egui::TextEdit::singleline(ctv).desired_width(80.0));
                        });
                        ui.end_row();

                        ui.label("Tensor Split (-ts):");
                        let ts = app.draft_llama.tensor_split.get_or_insert_with(String::new);
                        ui.add(
                            egui::TextEdit::singleline(ts)
                                .hint_text("e.g. 0.4,0.6 for multi-GPU"),
                        );
                        ui.end_row();

                        ui.label("Jinja / No-Warmup:");
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut app.draft_llama.jinja, "--jinja");
                            ui.checkbox(&mut app.draft_llama.no_warmup, "--no-warmup");
                        });
                        ui.end_row();
                    });

                let preview = build_llama_server_args(
                    &app.draft_llama,
                    Path::new(&app.draft_llama.model_source),
                    8080,
                )
                .join(" ");
                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(format!("CLI Preview: llama-server {}", preview))
                        .monospace()
                        .small()
                        .weak(),
                );

                ui.add_space(6.0);
                if ui.button("💾 Save llama.cpp Recipe").clicked() {
                    let mut clean_recipe = app.draft_llama.clone();
                    if clean_recipe
                        .tensor_split
                        .as_deref()
                        .map(|s| s.trim().is_empty())
                        .unwrap_or(false)
                    {
                        clean_recipe.tensor_split = None;
                    }
                    let target = ModelTarget::llamacpp(
                        &app.draft_llama_model_label,
                        &app.draft_llama_name,
                        clean_recipe,
                    );
                    match app.store.save_config("model_target", &target.id, &target) {
                        Ok(_) => {
                            app.saved_targets = app.store.load_saved_targets().unwrap_or_default();
                            app.selected_recipe_ids.insert(target.id.clone());
                            app.config_feedback = format!("Saved recipe '{}'", target.id);
                        }
                        Err(e) => app.config_feedback = format!("Save failed: {}", e),
                    }
                }

                if !app.config_feedback.is_empty() {
                    ui.label(
                        egui::RichText::new(&app.config_feedback)
                            .small()
                            .color(egui::Color32::from_rgb(129, 212, 250)),
                    );
                }

                ui.separator();
                ui.strong("Saved Engine Recipes");
                let mut delete_target_id: Option<String> = None;
                for t in &app.saved_targets {
                    ui.horizontal(|ui| {
                        ui.label(format!(
                            "[{}] {} ({})",
                            t.recipe.kind().as_str(),
                            t.model_id,
                            t.config_name
                        ));
                        if ui.small_button("🗑").clicked() {
                            delete_target_id = Some(t.id.clone());
                        }
                    });
                }
                if let Some(id) = delete_target_id {
                    match app.store.delete_config("model_target", &id) {
                        Ok(_) => {
                            app.selected_recipe_ids.remove(&id);
                            app.saved_targets = app.store.load_saved_targets().unwrap_or_default();
                            app.config_feedback = format!("Deleted recipe '{}'", id);
                        }
                        Err(e) => {
                            tracing::warn!("Failed deleting recipe '{}': {}", id, e);
                            app.config_feedback = format!("Delete failed: {}", e);
                        }
                    }
                }
            });

            // RIGHT: Harnesses & MCP Capability
            egui::Frame::group(cols[1].style()).show(&mut cols[1], |ui| {
                ui.heading("Agentic Harnesses (Configurable)");
                ui.label(
                    egui::RichText::new(
                        "External harnesses automatically route through bench-proxy (127.0.0.1) so TTFT, prefill, decode tok/s, ITL, and multi-turn tokens are captured identically.",
                    )
                    .small()
                    .weak(),
                );
                if !app.zed_acp_agents.is_empty() {
                    ui.label(
                        egui::RichText::new(format!(
                            "Discovered Zed External ACP Agents: {}",
                            app.zed_acp_agents.join(", ")
                        ))
                        .small()
                        .color(egui::Color32::from_rgb(129, 199, 132)),
                    );
                }
                ui.add_space(4.0);
                for h in &app.harnesses {
                    ui.collapsing(format!("{} — {}", h.name, h.kind.display_name()), |ui| {
                        ui.label(egui::RichText::new(&h.notes).small());
                        if let Some(bin) = &h.binary {
                            ui.label(
                                egui::RichText::new(format!(
                                    "Command: {} {}",
                                    bin,
                                    h.args_template.join(" ")
                                ))
                                .monospace()
                                .small(),
                            );
                        }
                    });
                }

                ui.separator();
                ui.heading("MCP (Model Context Protocol)");
                ui.strong("1. Use llm-bench as an MCP Server (stdio JSON-RPC 2.0)");
                ui.label(
                    egui::RichText::new(
                        "Add this to Zed, OpenCode, Claude Code, Goose, or Antigravity MCP config:",
                    )
                    .small()
                    .weak(),
                );
                let mut snippet_view = app.mcp_snippet_text.as_str();
                ui.add(
                    egui::TextEdit::multiline(&mut snippet_view)
                        .desired_rows(7)
                        .desired_width(f32::INFINITY)
                        .code_editor(),
                );

                ui.add_space(6.0);
                ui.strong("2. External MCP Servers (for Tool-Use Benchmarks & Harness Injection)");
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut app.draft_mcp_name)
                            .hint_text("name")
                            .desired_width(90.0),
                    );
                    ui.add(
                        egui::TextEdit::singleline(&mut app.draft_mcp_cmd)
                            .hint_text("command (e.g. npx)")
                            .desired_width(130.0),
                    );
                    ui.add(
                        egui::TextEdit::singleline(&mut app.draft_mcp_args)
                            .hint_text("args (space-separated)")
                            .desired_width(170.0),
                    );
                    if ui.button("+ Add").clicked()
                        && !app.draft_mcp_name.trim().is_empty()
                        && !app.draft_mcp_cmd.trim().is_empty()
                    {
                        let cfg = McpServerConfig {
                            name: app.draft_mcp_name.trim().to_string(),
                            command: app.draft_mcp_cmd.trim().to_string(),
                            args: app
                                .draft_mcp_args
                                .split_whitespace()
                                .map(String::from)
                                .collect(),
                            env: BTreeMap::new(),
                            enabled: true,
                        };
                        match app.store.save_config("mcp_server", &cfg.name, &cfg) {
                            Ok(_) => {
                                app.mcp_servers =
                                    app.store.load_saved_mcp_servers().unwrap_or_default();
                                app.config_feedback = format!("Added MCP server '{}'", cfg.name);
                                app.draft_mcp_name.clear();
                                app.draft_mcp_cmd.clear();
                                app.draft_mcp_args.clear();
                            }
                            Err(e) => {
                                tracing::warn!("Failed saving MCP server '{}': {}", cfg.name, e);
                                app.config_feedback = format!("Save MCP server failed: {}", e);
                            }
                        }
                    }
                });

                let mut del_mcp: Option<String> = None;
                for srv in &mut app.mcp_servers {
                    ui.horizontal(|ui| {
                        if ui
                            .checkbox(
                                &mut srv.enabled,
                                format!("{} ({} {})", srv.name, srv.command, srv.args.join(" ")),
                            )
                            .changed()
                        {
                            if let Err(e) = app.store.save_config("mcp_server", &srv.name, srv) {
                                tracing::warn!("Failed updating MCP server '{}': {}", srv.name, e);
                                app.config_feedback = format!("Update MCP server failed: {}", e);
                            }
                        }
                        if ui.small_button("🗑").clicked() {
                            del_mcp = Some(srv.name.clone());
                        }
                    });
                }
                if let Some(name) = del_mcp {
                    match app.store.delete_config("mcp_server", &name) {
                        Ok(_) => {
                            app.mcp_servers =
                                app.store.load_saved_mcp_servers().unwrap_or_default();
                            app.config_feedback = format!("Deleted MCP server '{}'", name);
                        }
                        Err(e) => {
                            tracing::warn!("Failed deleting MCP server '{}': {}", name, e);
                            app.config_feedback = format!("Delete MCP server failed: {}", e);
                        }
                    }
                }
            });
        });
    });
}
