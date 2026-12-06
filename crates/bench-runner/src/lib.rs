pub mod mcp_backend;

use anyhow::Result;
use bench_core::{
    aggregate_trials, compute_trial_metrics, prepare_trial_workspace, render_system_prompt,
    scan_workspace_manifest, sha256_hex, AggregatedMetrics, BenchmarkPlan, BenchmarkRun,
    BenchmarkStore, EngineKind, HarnessConfig, HarnessKind, McpServerConfig, ModelTarget,
    PromptItem, RawTurnCapture, TrialResult, TrialStatus,
};
use bench_engines::{ActiveEngineSession, ChatMessage};
use bench_harness::{run_external_harness, HarnessRunContext};
use bench_mcp::McpClient;
use bench_proxy::TelemetryProxy;
use bench_telemetry::HardwareMonitor;
use chrono::Utc;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use uuid::Uuid;

pub use mcp_backend::RunnerMcpBackend;

#[derive(Debug, Clone)]
pub enum RunnerEvent {
    RunStarted {
        run_id: String,
        total_steps: usize,
    },
    Status {
        message: String,
    },
    TrialStarted {
        step_index: usize,
        total_steps: usize,
        model_id: String,
        config_name: String,
        harness_name: String,
        prompt_title: String,
        is_warmup: bool,
    },
    StreamDelta {
        text: String,
    },
    TrialCompleted {
        trial: TrialResult,
    },
    RunFinished {
        run_id: String,
        status: String,
    },
}

#[derive(Debug, Clone)]
pub struct CompletedRunReport {
    pub run: BenchmarkRun,
    pub trials: Vec<TrialResult>,
    pub aggregated: Vec<AggregatedMetrics>,
}

pub struct BenchmarkRunner {
    store: BenchmarkStore,
    monitor: Arc<HardwareMonitor>,
    data_dir: PathBuf,
}

impl BenchmarkRunner {
    pub fn new(store: BenchmarkStore, monitor: Arc<HardwareMonitor>, data_dir: PathBuf) -> Self {
        Self {
            store,
            monitor,
            data_dir,
        }
    }

    pub fn store(&self) -> &BenchmarkStore {
        &self.store
    }

    pub fn monitor(&self) -> &Arc<HardwareMonitor> {
        &self.monitor
    }

    pub fn data_dir(&self) -> &PathBuf {
        &self.data_dir
    }

    /// Execute a full `BenchmarkPlan` strictly sequentially across every `ModelTarget`,
    /// guaranteeing clean VRAM teardown between models.
    pub async fn execute_plan(
        &self,
        plan: &BenchmarkPlan,
        cancel: Arc<AtomicBool>,
        events: Option<mpsc::UnboundedSender<RunnerEvent>>,
    ) -> Result<CompletedRunReport> {
        let emit = |ev: RunnerEvent| {
            if let Some(tx) = &events {
                let _ = tx.send(ev);
            }
        };

        let run_id = format!(
            "{}_{}",
            Utc::now().format("%Y%m%d_%H%M%S"),
            &Uuid::new_v4().to_string()[..6]
        );
        let runs_root = self.data_dir.join("runs");
        let run_dir = runs_root.join(&run_id);
        fs::create_dir_all(&run_dir)?;

        let env_snap = self.monitor.environment_snapshot();
        let sys_hash = sha256_hex(&plan.suite.system_prompt_template);

        let run = BenchmarkRun {
            id: run_id.clone(),
            name: plan.run_name.clone(),
            suite_name: plan.suite.name.clone(),
            created_at: Utc::now(),
            finished_at: None,
            status: "running".to_string(),
            system_prompt_hash: sys_hash,
            output_root_dir: run_dir.clone(),
            environment: env_snap,
            notes: plan.notes.clone(),
        };
        self.store.insert_run(&run)?;

        let harnesses: Vec<HarnessConfig> = if plan.harnesses.is_empty() {
            vec![HarnessConfig::direct()]
        } else {
            plan.harnesses.clone()
        };
        let iters = plan.iterations.max(1);
        let total_steps = plan.targets.len()
            * harnesses.len()
            * (plan.warmup_runs as usize + plan.suite.prompts.len() * (iters as usize));

        emit(RunnerEvent::RunStarted {
            run_id: run_id.clone(),
            total_steps,
        });

        let mut step_index = 0_usize;
        let mut all_trials = Vec::new();
        let mut was_cancelled = false;

        // STRICT SEQUENTIAL LOOP OVER MODEL TARGETS
        for target in &plan.targets {
            if cancel.load(Ordering::Relaxed) {
                was_cancelled = true;
                break;
            }

            emit(RunnerEvent::Status {
                message: format!(
                    "Preparing engine {} -> {} ({})...",
                    target.recipe.kind(),
                    target.model_id,
                    target.config_name
                ),
            });

            let session = match ActiveEngineSession::prepare(target).await {
                Ok(s) => s,
                Err(err) => {
                    // Record failed trials for this target so errors are visible in UI & DB
                    emit(RunnerEvent::Status {
                        message: format!(
                            "Failed preparing {} ({}): {}",
                            target.model_id, target.config_name, err
                        ),
                    });
                    for harness in &harnesses {
                        for (p_idx, prompt) in plan.suite.prompts.iter().enumerate() {
                            step_index += 1;
                            let trial = self.record_failed_trial(
                                &run_id,
                                &runs_root,
                                target,
                                harness,
                                p_idx,
                                prompt,
                                1,
                                false,
                                format!("Engine prepare failed: {}", err),
                            )?;
                            emit(RunnerEvent::TrialCompleted {
                                trial: trial.clone(),
                            });
                            all_trials.push(trial);
                        }
                    }
                    continue;
                }
            };

            // Attach local intercepting telemetry proxy if any non-direct harness is selected
            let needs_proxy = harnesses.iter().any(|h| h.kind != HarnessKind::Direct);
            let proxy = if needs_proxy {
                Some(
                    TelemetryProxy::start(
                        session.base_url(),
                        target.recipe.kind() == EngineKind::LlamaCpp,
                        None,
                    )
                    .await?,
                )
            } else {
                None
            };

            let mut first_trial_for_target = true;

            for harness in &harnesses {
                if cancel.load(Ordering::Relaxed) {
                    was_cancelled = true;
                    break;
                }

                // Optional warmup runs (excluded from aggregate metrics)
                for w_idx in 0..plan.warmup_runs {
                    if cancel.load(Ordering::Relaxed) {
                        was_cancelled = true;
                        break;
                    }
                    step_index += 1;
                    let warmup_prompt = PromptItem {
                        id: format!("warmup_{}", w_idx + 1),
                        title: format!("Warmup #{}", w_idx + 1),
                        category: "warmup".to_string(),
                        prompt: "Respond with the single word: READY".to_string(),
                        system_prompt_override: Some("You are warming up. Reply READY.".into()),
                        seed_dir: None,
                        max_tokens_override: Some(16),
                    };
                    emit(RunnerEvent::TrialStarted {
                        step_index,
                        total_steps,
                        model_id: target.model_id.clone(),
                        config_name: target.config_name.clone(),
                        harness_name: harness.name.clone(),
                        prompt_title: warmup_prompt.title.clone(),
                        is_warmup: true,
                    });

                    let trial = self
                        .execute_single_trial(
                            &run_id,
                            &runs_root,
                            &session,
                            proxy.as_ref(),
                            target,
                            harness,
                            &plan.suite.system_prompt_template,
                            &plan.suite.skill_files,
                            &plan.mcp_servers,
                            0,
                            &warmup_prompt,
                            w_idx + 1,
                            true,
                            first_trial_for_target,
                            plan.telemetry_interval_ms,
                            &events,
                        )
                        .await?;
                    first_trial_for_target = false;
                    emit(RunnerEvent::TrialCompleted {
                        trial: trial.clone(),
                    });
                    all_trials.push(trial);
                }

                // Measured prompt list
                for (p_idx, prompt) in plan.suite.prompts.iter().enumerate() {
                    for iter in 1..=iters {
                        if cancel.load(Ordering::Relaxed) {
                            was_cancelled = true;
                            break;
                        }
                        step_index += 1;
                        emit(RunnerEvent::TrialStarted {
                            step_index,
                            total_steps,
                            model_id: target.model_id.clone(),
                            config_name: target.config_name.clone(),
                            harness_name: harness.name.clone(),
                            prompt_title: prompt.title.clone(),
                            is_warmup: false,
                        });

                        let trial = self
                            .execute_single_trial(
                                &run_id,
                                &runs_root,
                                &session,
                                proxy.as_ref(),
                                target,
                                harness,
                                &plan.suite.system_prompt_template,
                                &plan.suite.skill_files,
                                &plan.mcp_servers,
                                p_idx,
                                prompt,
                                iter,
                                false,
                                first_trial_for_target,
                                plan.telemetry_interval_ms,
                                &events,
                            )
                            .await?;
                        first_trial_for_target = false;
                        emit(RunnerEvent::TrialCompleted {
                            trial: trial.clone(),
                        });
                        all_trials.push(trial);
                    }
                    if was_cancelled {
                        break;
                    }
                }
            }

            if let Some(p) = proxy {
                p.shutdown().await;
            }

            emit(RunnerEvent::Status {
                message: format!(
                    "Unloading {} ({}) and flushing VRAM...",
                    target.model_id, target.config_name
                ),
            });
            let _ = session.teardown().await;

            if plan.cooldown_ms > 0 && !was_cancelled {
                tokio::time::sleep(Duration::from_millis(plan.cooldown_ms)).await;
            }
        }

        let final_status = if was_cancelled {
            "cancelled".to_string()
        } else {
            "completed".to_string()
        };
        self.store.finish_run(&run_id, &final_status)?;

        let aggregated = aggregate_trials(&all_trials);
        let summary_path = run_dir.join("run_summary.json");
        let _ = fs::write(
            &summary_path,
            serde_json::to_string_pretty(&json!({
                "run_id": run_id,
                "name": plan.run_name,
                "status": final_status,
                "aggregated": aggregated,
                "trial_count": all_trials.len(),
            }))?,
        );

        emit(RunnerEvent::RunFinished {
            run_id: run_id.clone(),
            status: final_status.clone(),
        });

        let mut finished_run = run;
        finished_run.status = final_status;
        finished_run.finished_at = Some(Utc::now());

        Ok(CompletedRunReport {
            run: finished_run,
            trials: all_trials,
            aggregated,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_single_trial(
        &self,
        run_id: &str,
        runs_root: &PathBuf,
        session: &ActiveEngineSession,
        proxy: Option<&TelemetryProxy>,
        target: &ModelTarget,
        harness: &HarnessConfig,
        suite_sys_prompt: &str,
        skill_files: &[PathBuf],
        mcp_servers: &[McpServerConfig],
        prompt_idx: usize,
        prompt: &PromptItem,
        iteration: u32,
        is_warmup: bool,
        attach_startup_load: bool,
        telemetry_interval_ms: u64,
        events: &Option<mpsc::UnboundedSender<RunnerEvent>>,
    ) -> Result<TrialResult> {
        let trial_id = Uuid::new_v4().to_string();
        let started_at = Utc::now();

        let (output_dir, workspace_dir, before_hashes) = prepare_trial_workspace(
            runs_root,
            run_id,
            target.recipe.kind().as_str(),
            &target.model_id,
            &target.config_name,
            &harness.name,
            prompt_idx,
            &prompt.id,
            iteration,
            prompt.seed_dir.as_deref(),
        )?;

        let sys_template = prompt
            .system_prompt_override
            .as_deref()
            .unwrap_or(suite_sys_prompt);
        let (rendered_sys_prompt, _hash) = render_system_prompt(
            sys_template,
            skill_files,
            run_id,
            &target.model_id,
            &target.config_name,
            &prompt.id,
            &output_dir,
            &workspace_dir,
        )?;

        // Save exact prompt artifact before running
        let prompt_md = format!(
            "# System Prompt\n\n{}\n\n---\n\n# User Prompt ({})\n\n{}\n",
            rendered_sys_prompt, prompt.title, prompt.prompt
        );
        let _ = fs::write(output_dir.join("prompt.md"), &prompt_md);

        let tel_handle = self.monitor.start_trial_recorder(telemetry_interval_ms);
        let t_wall_start = Instant::now();

        let mut turns: Vec<RawTurnCapture> = Vec::new();
        let mut mcp_tool_duration_ms = 0.0_f64;
        let mut final_response = String::new();
        let mut status = TrialStatus::Succeeded;
        let mut error_message: Option<String> = None;

        if harness.kind == HarnessKind::Direct {
            // Optional direct MCP client tool-calling loop
            let enabled_mcp: Vec<McpServerConfig> = mcp_servers
                .iter()
                .filter(|s| s.enabled)
                .cloned()
                .collect();

            match self
                .run_direct_with_optional_mcp(
                    session,
                    target,
                    &rendered_sys_prompt,
                    &prompt.prompt,
                    prompt.max_tokens_override,
                    &enabled_mcp,
                    events,
                )
                .await
            {
                Ok((direct_turns, resp, mcp_ms)) => {
                    turns = direct_turns;
                    final_response = resp;
                    mcp_tool_duration_ms = mcp_ms;
                }
                Err(e) => {
                    status = TrialStatus::Failed;
                    error_message = Some(e.to_string());
                }
            }
        } else {
            let proxy_ref = proxy.expect("TelemetryProxy must be active for external harnesses");
            let trace_path = output_dir.join("proxy_trace.jsonl");
            proxy_ref.reset_trial(Some(trace_path));

            let hctx = HarnessRunContext {
                workspace_dir: workspace_dir.clone(),
                output_dir: output_dir.clone(),
                proxy_base_url: proxy_ref.base_url(),
                proxy_openai_url: proxy_ref.openai_base_url(),
                proxy_ollama_url: proxy_ref.ollama_base_url(),
                model_id: session.model_name().to_string(),
                prompt: prompt.prompt.clone(),
                system_prompt: rendered_sys_prompt.clone(),
                mcp_servers: mcp_servers.to_vec(),
            };

            match run_external_harness(harness, &hctx).await {
                Ok(out) => {
                    turns = proxy_ref.captured_turns();
                    let proxy_text = proxy_ref.last_response_text();
                    final_response = if !out.extracted_response.trim().is_empty() {
                        out.extracted_response
                    } else {
                        proxy_text
                    };
                    if out.exit_code != 0 {
                        status = TrialStatus::Failed;
                        error_message = Some(format!(
                            "Harness '{}' exited with code {}: {}",
                            harness.name,
                            out.exit_code,
                            out.stderr.chars().take(400).collect::<String>()
                        ));
                    }
                }
                Err(e) => {
                    turns = proxy_ref.captured_turns();
                    let msg = e.to_string();
                    status = if msg.contains("timed out") {
                        TrialStatus::Timeout
                    } else {
                        TrialStatus::Failed
                    };
                    error_message = Some(msg);
                }
            }
        }

        let trial_wall_ms = t_wall_start.elapsed().as_secs_f64() * 1000.0;
        let (samples, telemetry_summary) = tel_handle.stop().await;

        // If llama-server / vLLM / MLX measured dedicated startup load time, attribute to first trial
        if attach_startup_load {
            if let Some(load_ms) = session.startup_load_ms() {
                if let Some(first) = turns.first_mut() {
                    if first.load_duration_ms.is_none() {
                        first.load_duration_ms = Some(load_ms);
                    }
                }
            }
        }

        let metrics = compute_trial_metrics(
            &turns,
            trial_wall_ms,
            mcp_tool_duration_ms,
            &telemetry_summary,
        );
        let manifest = scan_workspace_manifest(&output_dir, &workspace_dir, &before_hashes)?;

        // Write isolated output artifacts
        let _ = fs::write(output_dir.join("response.md"), &final_response);
        let _ = fs::write(
            output_dir.join("telemetry.json"),
            serde_json::to_string_pretty(&samples)?,
        );

        let response_preview: String = final_response.chars().take(400).collect();
        let recipe_json = serde_json::to_string(&target.recipe).unwrap_or_else(|_| "{}".into());

        let trial = TrialResult {
            id: trial_id,
            run_id: run_id.to_string(),
            engine: target.recipe.kind(),
            model_id: target.model_id.clone(),
            config_name: target.config_name.clone(),
            harness_name: harness.name.clone(),
            prompt_id: prompt.id.clone(),
            prompt_title: prompt.title.clone(),
            iteration,
            is_warmup,
            status,
            error_message,
            started_at,
            finished_at: Utc::now(),
            metrics,
            telemetry: telemetry_summary,
            output_dir: output_dir.clone(),
            workspace_dir,
            files_created: manifest.files_created,
            output_bytes_written: manifest.total_bytes_written,
            response_preview,
            recipe_json,
        };

        let _ = fs::write(
            output_dir.join("metadata.json"),
            serde_json::to_string_pretty(&trial)?,
        );
        self.store.insert_trial(&trial, &samples)?;
        Ok(trial)
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_direct_with_optional_mcp(
        &self,
        session: &ActiveEngineSession,
        target: &ModelTarget,
        system_prompt: &str,
        user_prompt: &str,
        max_tokens_override: Option<u32>,
        enabled_mcp: &[McpServerConfig],
        events: &Option<mpsc::UnboundedSender<RunnerEvent>>,
    ) -> Result<(Vec<RawTurnCapture>, String, f64)> {
        // Connect to any enabled MCP servers to collect tool schemas
        let mut mcp_clients: Vec<McpClient> = Vec::new();
        let mut tool_to_client: HashMap<String, usize> = HashMap::new();
        let mut tool_schemas: Vec<Value> = Vec::new();

        for cfg in enabled_mcp {
            if let Ok(mut client) = McpClient::connect(cfg).await {
                if let Ok(descs) = client.list_tools().await {
                    let client_idx = mcp_clients.len();
                    for d in descs {
                        tool_to_client.insert(d.name.clone(), client_idx);
                        tool_schemas.push(d.to_openai_tool());
                    }
                    mcp_clients.push(client);
                } else {
                    client.close().await;
                }
            }
        }

        let mut messages = vec![
            ChatMessage {
                role: "system".to_string(),
                content: system_prompt.to_string(),
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: "user".to_string(),
                content: user_prompt.to_string(),
                tool_call_id: None,
                tool_calls: None,
            },
        ];

        let mut turns = Vec::new();
        let mut final_text = String::new();
        let mut total_mcp_ms = 0.0_f64;
        let max_turns = if tool_schemas.is_empty() { 1 } else { 6 };

        for _turn_idx in 0..max_turns {
            let ev_tx = events.clone();
            let output = session
                .stream_chat(
                    &messages,
                    &target.sampling,
                    &tool_schemas,
                    max_tokens_override,
                    move |delta| {
                        if let Some(tx) = &ev_tx {
                            let _ = tx.send(RunnerEvent::StreamDelta {
                                text: delta.to_string(),
                            });
                        }
                    },
                )
                .await?;

            turns.push(output.turn);
            if !output.content.is_empty() {
                final_text = output.content.clone();
            }

            if output.tool_calls.is_empty() || mcp_clients.is_empty() {
                break;
            }

            messages.push(ChatMessage {
                role: "assistant".to_string(),
                content: output.content,
                tool_call_id: None,
                tool_calls: Some(output.tool_calls.clone()),
            });

            for tc in output.tool_calls {
                let t_tool = Instant::now();
                let tool_result = if let Some(&c_idx) = tool_to_client.get(&tc.name) {
                    mcp_clients[c_idx]
                        .call_tool(&tc.name, tc.arguments)
                        .await
                        .unwrap_or_else(|e| format!("MCP tool error: {}", e))
                } else {
                    format!("Unknown tool '{}'", tc.name)
                };
                total_mcp_ms += t_tool.elapsed().as_secs_f64() * 1000.0;

                messages.push(ChatMessage {
                    role: "tool".to_string(),
                    content: tool_result,
                    tool_call_id: Some(tc.id),
                    tool_calls: None,
                });
            }
        }

        for client in mcp_clients {
            client.close().await;
        }

        Ok((turns, final_text, total_mcp_ms))
    }

    #[allow(clippy::too_many_arguments)]
    fn record_failed_trial(
        &self,
        run_id: &str,
        runs_root: &PathBuf,
        target: &ModelTarget,
        harness: &HarnessConfig,
        prompt_idx: usize,
        prompt: &PromptItem,
        iteration: u32,
        is_warmup: bool,
        err_msg: String,
    ) -> Result<TrialResult> {
        let (output_dir, workspace_dir, _) = prepare_trial_workspace(
            runs_root,
            run_id,
            target.recipe.kind().as_str(),
            &target.model_id,
            &target.config_name,
            &harness.name,
            prompt_idx,
            &prompt.id,
            iteration,
            None,
        )?;
        let now = Utc::now();
        let trial = TrialResult {
            id: Uuid::new_v4().to_string(),
            run_id: run_id.to_string(),
            engine: target.recipe.kind(),
            model_id: target.model_id.clone(),
            config_name: target.config_name.clone(),
            harness_name: harness.name.clone(),
            prompt_id: prompt.id.clone(),
            prompt_title: prompt.title.clone(),
            iteration,
            is_warmup,
            status: TrialStatus::Failed,
            error_message: Some(err_msg),
            started_at: now,
            finished_at: now,
            metrics: Default::default(),
            telemetry: Default::default(),
            output_dir: output_dir.clone(),
            workspace_dir,
            files_created: Vec::new(),
            output_bytes_written: 0,
            response_preview: String::new(),
            recipe_json: serde_json::to_string(&target.recipe).unwrap_or_else(|_| "{}".into()),
        };
        let _ = fs::write(
            output_dir.join("metadata.json"),
            serde_json::to_string_pretty(&trial)?,
        );
        self.store.insert_trial(&trial, &[])?;
        Ok(trial)
    }
}
