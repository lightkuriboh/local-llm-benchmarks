pub mod mcp_backend;

use anyhow::Result;
use bench_core::{
    aggregate_trials, apply_gpu_isolation_audit, checkpoint_step_key, compute_trial_metrics,
    prepare_trial_workspace_with_layout, render_markdown_summary, render_system_prompt,
    scan_workspace_manifest, sha256_hex, write_reproducibility_manifest, AggregatedMetrics,
    BenchmarkPlan, BenchmarkRun, BenchmarkStore, EngineKind, EngineRecipe, GpuSnapshot,
    HarnessConfig, HarnessKind, McpServerConfig, ModelTarget, PromptItem, RawTurnCapture,
    RunCheckpoint, TrialResult, TrialStatus, WorkspaceLayout,
};
use bench_engines::{ActiveEngineSession, ChatMessage};
use bench_harness::{run_external_harness, HarnessRunContext};
use bench_mcp::McpClient;
use bench_proxy::TelemetryProxy;
use bench_telemetry::HardwareMonitor;
use chrono::Utc;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use uuid::Uuid;

pub use mcp_backend::RunnerMcpBackend;

async fn wait_for_cancel(cancel: &AtomicBool) {
    while !cancel.load(Ordering::Relaxed) {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// Reusable pool of connected stdio MCP servers for Direct-mode trials.
/// Connecting once *outside* trial wall-clock timers and telemetry prevents MCP cold-start
/// overhead (e.g. `npx` launch latency) from distorting `e2e_duration_ms` and GPU energy.
struct DirectMcpPool {
    clients: Vec<McpClient>,
    tool_to_client: HashMap<String, usize>,
    tool_schemas: Vec<Value>,
}

impl DirectMcpPool {
    async fn connect(
        enabled_mcp: &[McpServerConfig],
        events: &Option<mpsc::UnboundedSender<RunnerEvent>>,
    ) -> Self {
        let mut clients = Vec::new();
        let mut tool_to_client = HashMap::new();
        let mut tool_schemas = Vec::new();

        for cfg in enabled_mcp.iter().filter(|s| s.enabled) {
            match McpClient::connect(cfg).await {
                Ok(mut client) => match client.list_tools().await {
                    Ok(descs) => {
                        let client_idx = clients.len();
                        tracing::info!(
                            mcp_server = %cfg.name,
                            tool_count = descs.len(),
                            "Connected MCP server for direct benchmark trials"
                        );
                        for d in descs {
                            tool_to_client.insert(d.name.clone(), client_idx);
                            tool_schemas.push(d.to_openai_tool());
                        }
                        clients.push(client);
                    }
                    Err(e) => {
                        tracing::warn!(
                            mcp_server = %cfg.name,
                            "MCP server list_tools failed: {}",
                            e
                        );
                        if let Some(tx) = events {
                            let _ = tx.send(RunnerEvent::Status {
                                message: format!(
                                    "Warning: MCP server '{}' tools/list failed: {}",
                                    cfg.name, e
                                ),
                            });
                        }
                        client.close().await;
                    }
                },
                Err(e) => {
                    tracing::warn!(
                        mcp_server = %cfg.name,
                        "Failed connecting MCP server: {}",
                        e
                    );
                    if let Some(tx) = events {
                        let _ = tx.send(RunnerEvent::Status {
                            message: format!(
                                "Warning: Failed connecting MCP server '{}': {}",
                                cfg.name, e
                            ),
                        });
                    }
                }
            }
        }

        Self {
            clients,
            tool_to_client,
            tool_schemas,
        }
    }

    async fn close_all(self) {
        for client in self.clients {
            client.close().await;
        }
    }
}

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
        trial: Box<TrialResult>,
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

        let run_id = plan
            .run_id_override
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| {
                format!(
                    "{}_{}",
                    Utc::now().format("%Y%m%d_%H%M%S"),
                    &Uuid::new_v4().to_string()[..6]
                )
            });
        let runs_root = self.data_dir.join("runs");
        let run_dir = runs_root.join(&run_id);
        tokio::fs::create_dir_all(&run_dir).await?;

        if let Err(e) = write_reproducibility_manifest(&run_dir, &run_id, plan) {
            tracing::warn!(
                run_id = %run_id,
                "Failed writing reproducibility_manifest.json: {}",
                e
            );
        }

        let mon_env = Arc::clone(&self.monitor);
        let env_snap = tokio::task::spawn_blocking(move || mon_env.environment_snapshot()).await?;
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
        {
            let store = self.store.clone();
            let run_insert = run.clone();
            tokio::task::spawn_blocking(move || store.insert_run(&run_insert)).await??;
        }
        tracing::info!(
            run_id = %run_id,
            run_name = %plan.run_name,
            targets = plan.targets.len(),
            prompts = plan.suite.prompts.len(),
            "Benchmark run started"
        );

        let body_res = self
            .execute_plan_body(
                &run_id,
                &runs_root,
                &run_dir,
                &run.environment.gpus,
                plan,
                cancel,
                &events,
            )
            .await;

        match body_res {
            Ok((final_status, all_trials)) => {
                {
                    let store = self.store.clone();
                    let rid = run_id.clone();
                    let st = final_status.clone();
                    tokio::task::spawn_blocking(move || store.finish_run(&rid, &st)).await??;
                }

                let aggregated = aggregate_trials(&all_trials);
                let summary_path = run_dir.join("run_summary.json");
                let summary_json = serde_json::to_string_pretty(&json!({
                    "run_id": run_id,
                    "name": plan.run_name,
                    "status": final_status,
                    "aggregated": aggregated,
                    "trial_count": all_trials.len(),
                }))?;
                if let Err(e) = tokio::fs::write(&summary_path, summary_json).await {
                    tracing::warn!(
                        run_id = %run_id,
                        "Failed writing run_summary.json to {}: {}",
                        summary_path.display(),
                        e
                    );
                }

                let summary_md = render_markdown_summary(
                    &run_id,
                    &plan.run_name,
                    &final_status,
                    &aggregated,
                    &all_trials,
                );
                if let Err(e) = tokio::fs::write(run_dir.join("summary.md"), summary_md).await {
                    tracing::warn!(run_id = %run_id, "Failed writing summary.md: {}", e);
                }

                tracing::info!(
                    run_id = %run_id,
                    status = %final_status,
                    trials = all_trials.len(),
                    "Benchmark run finished"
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
            Err(err) => {
                tracing::error!(run_id = %run_id, "Benchmark run failed with error: {}", err);
                let store = self.store.clone();
                let rid = run_id.clone();
                let _ = tokio::task::spawn_blocking(move || store.finish_run(&rid, "failed")).await;
                Err(err)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_plan_body(
        &self,
        run_id: &str,
        runs_root: &Path,
        run_dir: &Path,
        detected_gpus: &[GpuSnapshot],
        plan: &BenchmarkPlan,
        cancel: Arc<AtomicBool>,
        events: &Option<mpsc::UnboundedSender<RunnerEvent>>,
    ) -> Result<(String, Vec<TrialResult>)> {
        let emit = |ev: RunnerEvent| {
            if let Some(tx) = events {
                let _ = tx.send(ev);
            }
        };

        let harnesses: Vec<HarnessConfig> = if plan.harnesses.is_empty() {
            vec![HarnessConfig::direct()]
        } else {
            plan.harnesses.clone()
        };
        let iters = plan.iterations.max(1);
        let total_measured_steps =
            plan.targets.len() * harnesses.len() * plan.suite.prompts.len() * (iters as usize);
        let total_steps = plan.targets.len()
            * harnesses.len()
            * (plan.warmup_runs as usize + plan.suite.prompts.len() * (iters as usize));

        let mut checkpoint = if plan.resume_from_checkpoint {
            match RunCheckpoint::load_if_exists(run_dir)? {
                Some(mut existing) => {
                    existing.total_planned_steps = total_measured_steps;
                    let (ok, fail, to, sk) = existing.counts();
                    tracing::info!(
                        run_id = %run_id,
                        ok,
                        fail,
                        timeout = to,
                        skipped = sk,
                        "Loaded existing progress checkpoint for resume"
                    );
                    emit(RunnerEvent::Status {
                        message: format!(
                            "Resuming run '{}' from checkpoint (ok={}, fail={}, timeout={}, skipped={})",
                            run_id, ok, fail, to, sk
                        ),
                    });
                    existing
                }
                None => RunCheckpoint::new(run_id, &plan.run_name, total_measured_steps),
            }
        } else {
            RunCheckpoint::new(run_id, &plan.run_name, total_measured_steps)
        };
        let _ = checkpoint.save_atomic(run_dir);

        let mut all_trials: Vec<TrialResult> = if plan.resume_from_checkpoint {
            let store = self.store.clone();
            let rid = run_id.to_string();
            tokio::task::spawn_blocking(move || store.get_trials_for_run(&rid))
                .await
                .ok()
                .and_then(|r| r.ok())
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        let persist_progress = |cp: &mut RunCheckpoint, trials: &[TrialResult], trial: &TrialResult| {
            if let Err(e) = cp.record_trial(run_dir, trial) {
                tracing::warn!(run_id = %run_id, "Failed updating progress checkpoint: {}", e);
            }
            let agg = aggregate_trials(trials);
            let md = render_markdown_summary(run_id, &plan.run_name, "running", &agg, trials);
            let _ = std::fs::write(run_dir.join("summary.md"), md);
            if let Ok(sum_json) = serde_json::to_string_pretty(&json!({
                "run_id": run_id,
                "name": plan.run_name,
                "status": "running",
                "aggregated": agg,
                "trial_count": trials.len(),
            })) {
                let _ = std::fs::write(run_dir.join("run_summary.json"), sum_json);
            }
        };

        emit(RunnerEvent::RunStarted {
            run_id: run_id.to_string(),
            total_steps,
        });

        let mut step_index = 0_usize;
        let mut was_cancelled = false;

        // STRICT SEQUENTIAL LOOP OVER MODEL TARGETS
        for raw_target in &plan.targets {
            if cancel.load(Ordering::Relaxed) {
                was_cancelled = true;
                break;
            }

            // If resuming and every measured step for this target is already done, skip loading/importing it!
            if plan.resume_from_checkpoint {
                let mut any_remaining = false;
                'check_rem: for harness in &harnesses {
                    for prompt in &plan.suite.prompts {
                        for iter in 1..=iters {
                            let key = checkpoint_step_key(
                                raw_target.recipe.kind().as_str(),
                                &raw_target.model_id,
                                &raw_target.config_name,
                                &harness.name,
                                &prompt.id,
                                iter,
                            );
                            if !checkpoint.should_skip(&key, plan.retry_failed_on_resume) {
                                any_remaining = true;
                                break 'check_rem;
                            }
                        }
                    }
                }
                if !any_remaining {
                    step_index += harnesses.len()
                        * (plan.warmup_runs as usize + plan.suite.prompts.len() * (iters as usize));
                    tracing::info!(
                        run_id = %run_id,
                        engine = %raw_target.recipe.kind(),
                        model = %raw_target.model_id,
                        config = %raw_target.config_name,
                        "Skipping target — all steps already completed in checkpoint"
                    );
                    emit(RunnerEvent::Status {
                        message: format!(
                            "Skipping {} {} ({}) — already completed in checkpoint",
                            raw_target.recipe.kind(),
                            raw_target.model_id,
                            raw_target.config_name
                        ),
                    });
                    continue;
                }
            }

            // Resolve NVML GPU UUIDs automatically for index-based GPU configs so CUDA device
            // ordering matches NVML indices deterministically.
            let mut target_resolved = raw_target.clone();
            if let Some(cfg) = target_resolved.gpu_config.as_mut() {
                cfg.resolve_uuids(detected_gpus);
            }
            match &mut target_resolved.recipe {
                EngineRecipe::Ollama(r) => {
                    if let Some(cfg) = r.gpu_config.as_mut() {
                        cfg.resolve_uuids(detected_gpus);
                    }
                }
                EngineRecipe::LlamaCpp(r) => {
                    if let Some(cfg) = r.gpu_config.as_mut() {
                        cfg.resolve_uuids(detected_gpus);
                    }
                }
                EngineRecipe::Vllm(r) => {
                    if let Some(cfg) = r.gpu_config.as_mut() {
                        cfg.resolve_uuids(detected_gpus);
                    }
                }
                EngineRecipe::Mlx(_) => {}
            }
            let target = &target_resolved;

            tracing::info!(
                run_id = %run_id,
                engine = %target.recipe.kind(),
                model = %target.model_id,
                config = %target.config_name,
                "Preparing engine session"
            );
            emit(RunnerEvent::Status {
                message: format!(
                    "Preparing engine {} -> {} ({})...",
                    target.recipe.kind(),
                    target.model_id,
                    target.config_name
                ),
            });

            let prepare_res = tokio::select! {
                res = ActiveEngineSession::prepare(target) => Some(res),
                _ = wait_for_cancel(&cancel) => None,
            };
            let Some(prepare_res) = prepare_res else {
                tracing::info!(run_id = %run_id, "Cancelled during engine preparation");
                was_cancelled = true;
                break;
            };

            let session = match prepare_res {
                Ok(s) => s,
                Err(err) => {
                    tracing::error!(
                        run_id = %run_id,
                        model = %target.model_id,
                        config = %target.config_name,
                        "Engine prepare failed: {}",
                        err
                    );
                    emit(RunnerEvent::Status {
                        message: format!(
                            "Failed preparing {} ({}): {}",
                            target.model_id, target.config_name, err
                        ),
                    });
                    for harness in &harnesses {
                        step_index += plan.warmup_runs as usize;
                        for (p_idx, prompt) in plan.suite.prompts.iter().enumerate() {
                            for iter in 1..=iters {
                                step_index += 1;
                                let step_key = checkpoint_step_key(
                                    target.recipe.kind().as_str(),
                                    &target.model_id,
                                    &target.config_name,
                                    &harness.name,
                                    &prompt.id,
                                    iter,
                                );
                                if plan.resume_from_checkpoint
                                    && checkpoint
                                        .should_skip(&step_key, plan.retry_failed_on_resume)
                                {
                                    continue;
                                }
                                let trial = self
                                    .record_terminal_trial(
                                        run_id,
                                        runs_root,
                                        plan.workspace_layout,
                                        target,
                                        harness,
                                        p_idx,
                                        prompt,
                                        iter,
                                        false,
                                        TrialStatus::Failed,
                                        format!("Engine prepare failed: {}", err),
                                    )
                                    .await?;
                                emit(RunnerEvent::TrialCompleted {
                                    trial: Box::new(trial.clone()),
                                });
                                all_trials.push(trial.clone());
                                persist_progress(&mut checkpoint, &all_trials, &trial);
                            }
                        }
                    }
                    continue;
                }
            };

            // Attach local intercepting telemetry proxy if any non-direct harness is selected
            let needs_proxy = harnesses.iter().any(|h| h.kind != HarnessKind::Direct);
            let proxy = if needs_proxy {
                match TelemetryProxy::start(
                    session.base_url(),
                    target.recipe.kind() == EngineKind::LlamaCpp,
                    None,
                )
                .await
                {
                    Ok(p) => Some(p),
                    Err(e) => {
                        if let Err(te) = session.teardown().await {
                            tracing::warn!("Session teardown error after proxy start fail: {}", te);
                        }
                        return Err(e);
                    }
                }
            } else {
                None
            };

            let mut first_trial_for_target = true;
            let mut target_err: Option<anyhow::Error> = None;

            'harness_loop: for harness in &harnesses {
                if cancel.load(Ordering::Relaxed) {
                    was_cancelled = true;
                    break;
                }

                // Connect Direct-mode MCP servers once per harness outside trial timing & telemetry
                let mut mcp_pool = if harness.kind == HarnessKind::Direct {
                    Some(DirectMcpPool::connect(&plan.mcp_servers, events).await)
                } else {
                    None
                };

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
                        images: Vec::new(),
                        ..Default::default()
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

                    match self
                        .execute_single_trial(
                            run_id,
                            runs_root,
                            plan.workspace_layout,
                            &session,
                            proxy.as_ref(),
                            mcp_pool.as_mut(),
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
                            &cancel,
                            events,
                        )
                        .await
                    {
                        Ok(trial) => {
                            first_trial_for_target = false;
                            let trial_cancelled = trial.status == TrialStatus::Cancelled;
                            emit(RunnerEvent::TrialCompleted {
                                trial: Box::new(trial.clone()),
                            });
                            all_trials.push(trial);
                            if trial_cancelled {
                                was_cancelled = true;
                                break;
                            }
                        }
                        Err(e) => {
                            target_err = Some(e);
                            break;
                        }
                    }
                }

                // Measured prompt list
                if !was_cancelled && target_err.is_none() {
                    'prompt_loop: for (p_idx, prompt) in plan.suite.prompts.iter().enumerate() {
                        for iter in 1..=iters {
                            if cancel.load(Ordering::Relaxed) {
                                was_cancelled = true;
                                break 'prompt_loop;
                            }
                            step_index += 1;
                            let step_key = checkpoint_step_key(
                                target.recipe.kind().as_str(),
                                &target.model_id,
                                &target.config_name,
                                &harness.name,
                                &prompt.id,
                                iter,
                            );
                            if plan.resume_from_checkpoint
                                && checkpoint.should_skip(&step_key, plan.retry_failed_on_resume)
                            {
                                tracing::info!(
                                    run_id = %run_id,
                                    step = %step_key,
                                    "Skipping already-completed step from checkpoint"
                                );
                                continue;
                            }
                            if !prompt.images.is_empty() && target.supports_vision == Some(false) {
                                let trial = self
                                    .record_terminal_trial(
                                        run_id,
                                        runs_root,
                                        plan.workspace_layout,
                                        target,
                                        harness,
                                        p_idx,
                                        prompt,
                                        iter,
                                        false,
                                        TrialStatus::Skipped,
                                        "Skipped vision prompt: model is configured text-only (supports_vision=false)".into(),
                                    )
                                    .await?;
                                emit(RunnerEvent::TrialCompleted {
                                    trial: Box::new(trial.clone()),
                                });
                                all_trials.push(trial.clone());
                                persist_progress(&mut checkpoint, &all_trials, &trial);
                                continue;
                            }
                            emit(RunnerEvent::TrialStarted {
                                step_index,
                                total_steps,
                                model_id: target.model_id.clone(),
                                config_name: target.config_name.clone(),
                                harness_name: harness.name.clone(),
                                prompt_title: prompt.title.clone(),
                                is_warmup: false,
                            });

                            match self
                                .execute_single_trial(
                                    run_id,
                                    runs_root,
                                    plan.workspace_layout,
                                    &session,
                                    proxy.as_ref(),
                                    mcp_pool.as_mut(),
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
                                    &cancel,
                                    events,
                                )
                                .await
                            {
                                Ok(trial) => {
                                    first_trial_for_target = false;
                                    let trial_cancelled = trial.status == TrialStatus::Cancelled;
                                    emit(RunnerEvent::TrialCompleted {
                                        trial: Box::new(trial.clone()),
                                    });
                                    all_trials.push(trial.clone());
                                    persist_progress(&mut checkpoint, &all_trials, &trial);
                                    if trial_cancelled {
                                        was_cancelled = true;
                                        break 'prompt_loop;
                                    }
                                }
                                Err(e) => {
                                    target_err = Some(e);
                                    break 'prompt_loop;
                                }
                            }
                        }
                    }
                }

                if let Some(pool) = mcp_pool {
                    pool.close_all().await;
                }
                if target_err.is_some() || was_cancelled {
                    break 'harness_loop;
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
            if let Err(e) = session.teardown().await {
                tracing::warn!(
                    run_id = %run_id,
                    model = %target.model_id,
                    "Engine teardown reported error: {}",
                    e
                );
            }

            if let Some(err) = target_err {
                return Err(err);
            }

            if plan.cooldown_ms > 0 && !was_cancelled {
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_millis(plan.cooldown_ms)) => {}
                    _ = wait_for_cancel(&cancel) => {
                        was_cancelled = true;
                        break;
                    }
                }
            }
        }

        let final_status = if was_cancelled {
            "cancelled".to_string()
        } else {
            "completed".to_string()
        };
        Ok((final_status, all_trials))
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_single_trial(
        &self,
        run_id: &str,
        runs_root: &Path,
        layout: WorkspaceLayout,
        session: &ActiveEngineSession,
        proxy: Option<&TelemetryProxy>,
        mcp_pool: Option<&mut DirectMcpPool>,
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
        cancel: &AtomicBool,
        events: &Option<mpsc::UnboundedSender<RunnerEvent>>,
    ) -> Result<TrialResult> {
        let trial_id = Uuid::new_v4().to_string();
        let started_at = Utc::now();

        let (output_dir, workspace_dir, before_hashes) = {
            let runs_root_owned = runs_root.to_path_buf();
            let run_id_s = run_id.to_string();
            let engine_s = target.recipe.kind().as_str().to_string();
            let model_s = target.model_id.clone();
            let cfg_s = target.config_name.clone();
            let harness_s = harness.name.clone();
            let prompt_id_s = prompt.id.clone();
            let seed_owned = prompt.seed_dir.clone();
            tokio::task::spawn_blocking(move || {
                prepare_trial_workspace_with_layout(
                    &runs_root_owned,
                    &run_id_s,
                    &engine_s,
                    &model_s,
                    &cfg_s,
                    &harness_s,
                    prompt_idx,
                    &prompt_id_s,
                    iteration,
                    seed_owned.as_deref(),
                    layout,
                )
            })
            .await??
        };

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

        // Save exact prompt artifact before running (strip local directory paths from image names)
        let images_section = if prompt.images.is_empty() {
            String::new()
        } else {
            let names: Vec<String> = prompt
                .images
                .iter()
                .map(|p| {
                    p.file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| "image".to_string())
                })
                .collect();
            format!("\n\n**Attached Images**: {}\n", names.join(", "))
        };
        let prompt_md = format!(
            "# System Prompt\n\n{}\n\n---\n\n# User Prompt ({})\n\n{}{}\n",
            rendered_sys_prompt, prompt.title, prompt.prompt, images_section
        );
        if let Err(e) = tokio::fs::write(output_dir.join("prompt.md"), &prompt_md).await {
            tracing::warn!(trial_id = %trial_id, "Failed writing prompt.md: {}", e);
        }

        let tel_handle = self.monitor.start_trial_recorder(telemetry_interval_ms).await;
        let t_wall_start = Instant::now();

        let mut turns: Vec<RawTurnCapture> = Vec::new();
        let mut mcp_tool_duration_ms = 0.0_f64;
        let mut final_response = String::new();
        let mut status = TrialStatus::Succeeded;
        let mut error_message: Option<String> = None;

        if harness.kind == HarnessKind::Direct {
            let direct_fut = self.run_direct_with_mcp_pool(
                session,
                target,
                &rendered_sys_prompt,
                &prompt.prompt,
                &prompt.images,
                prompt.max_tokens_override,
                mcp_pool,
                events,
            );
            let outcome = tokio::select! {
                res = direct_fut => Some(res),
                _ = wait_for_cancel(cancel) => None,
            };
            match outcome {
                None => {
                    status = TrialStatus::Cancelled;
                    error_message = Some("Cancelled by user".to_string());
                }
                Some(Ok((direct_turns, resp, mcp_ms))) => {
                    turns = direct_turns;
                    final_response = resp;
                    mcp_tool_duration_ms = mcp_ms;
                }
                Some(Err(e)) => {
                    tracing::warn!(
                        trial_id = %trial_id,
                        model = %target.model_id,
                        prompt = %prompt.id,
                        "Direct trial failed: {}",
                        e
                    );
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

            let outcome = tokio::select! {
                res = run_external_harness(harness, &hctx) => Some(res),
                _ = wait_for_cancel(cancel) => None,
            };

            // Deterministically wait for in-flight proxy SSE/NDJSON finalizers before reading turns
            proxy_ref.drain_in_flight(Duration::from_secs(5)).await;
            turns = proxy_ref.captured_turns();
            let proxy_text = proxy_ref.last_response_text();

            match outcome {
                None => {
                    status = TrialStatus::Cancelled;
                    error_message = Some("Cancelled by user".to_string());
                    final_response = proxy_text;
                }
                Some(Ok(out)) => {
                    final_response = if !out.extracted_response.trim().is_empty() {
                        out.extracted_response
                    } else {
                        proxy_text
                    };
                    if out.exit_code != 0 {
                        tracing::warn!(
                            trial_id = %trial_id,
                            harness = %harness.name,
                            exit_code = out.exit_code,
                            "External harness exited non-zero"
                        );
                        status = TrialStatus::Failed;
                        error_message = Some(format!(
                            "Harness '{}' exited with code {}: {}",
                            harness.name,
                            out.exit_code,
                            out.stderr.chars().take(400).collect::<String>()
                        ));
                    }
                }
                Some(Err(e)) => {
                    final_response = proxy_text;
                    let msg = e.to_string();
                    tracing::warn!(
                        trial_id = %trial_id,
                        harness = %harness.name,
                        "External harness error: {}",
                        msg
                    );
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

        // Attribute dedicated server startup time and preloaded model weight load time to
        // the first trial of each engine session. Mark `load_excluded_from_ttft = true` when
        // model load occurred before request start so fallback prefill math stays exact.
        if attach_startup_load {
            if let Some(first) = turns.first_mut() {
                if first.server_startup_ms.is_none() {
                    first.server_startup_ms = session.server_startup_ms();
                }
                if let Some(load_ms) = session.startup_load_ms() {
                    if first.load_duration_ms.is_none() {
                        first.load_duration_ms = Some(load_ms);
                        first.load_excluded_from_ttft = true;
                    }
                }
            }
        }

        let mut metrics = compute_trial_metrics(
            &turns,
            trial_wall_ms,
            mcp_tool_duration_ms,
            &telemetry_summary,
        );
        apply_gpu_isolation_audit(&mut metrics, &telemetry_summary, target.effective_gpu_config());
        let manifest = {
            let out_clone = output_dir.clone();
            let ws_clone = workspace_dir.clone();
            tokio::task::spawn_blocking(move || {
                scan_workspace_manifest(&out_clone, &ws_clone, &before_hashes)
            })
            .await??
        };

        // Write isolated output artifacts
        if let Err(e) = tokio::fs::write(output_dir.join("response.md"), &final_response).await {
            tracing::warn!(trial_id = %trial_id, "Failed writing response.md: {}", e);
        }
        let samples_json = serde_json::to_string_pretty(&samples)?;
        if let Err(e) = tokio::fs::write(output_dir.join("telemetry.json"), samples_json).await {
            tracing::warn!(trial_id = %trial_id, "Failed writing telemetry.json: {}", e);
        }

        let response_preview: String = final_response.chars().take(400).collect();
        let recipe_json = serde_json::to_string(&target.recipe).unwrap_or_else(|_| "{}".into());

        let trial = TrialResult {
            id: trial_id.clone(),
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
            gpu_config: target.effective_gpu_config().cloned(),
        };

        let meta_json = serde_json::to_string_pretty(&trial)?;
        if let Err(e) = tokio::fs::write(output_dir.join("metadata.json"), meta_json).await {
            tracing::warn!(trial_id = %trial_id, "Failed writing metadata.json: {}", e);
        }

        {
            let store = self.store.clone();
            let trial_db = trial.clone();
            tokio::task::spawn_blocking(move || store.insert_trial(&trial_db, &samples)).await??;
        }

        tracing::info!(
            trial_id = %trial.id,
            model = %trial.model_id,
            harness = %trial.harness_name,
            prompt = %trial.prompt_id,
            status = ?trial.status,
            decode_tps = format_args!("{:.1}", trial.metrics.decode_tps),
            prefill_tps = format_args!("{:.1}", trial.metrics.prefill_tps),
            ttft_ms = format_args!("{:.0}", trial.metrics.ttft_ms),
            "Trial completed"
        );
        Ok(trial)
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_direct_with_mcp_pool(
        &self,
        session: &ActiveEngineSession,
        target: &ModelTarget,
        system_prompt: &str,
        user_prompt: &str,
        images: &[PathBuf],
        max_tokens_override: Option<u32>,
        mut mcp_pool: Option<&mut DirectMcpPool>,
        events: &Option<mpsc::UnboundedSender<RunnerEvent>>,
    ) -> Result<(Vec<RawTurnCapture>, String, f64)> {
        let tool_schemas: Vec<Value> = mcp_pool
            .as_ref()
            .map(|p| p.tool_schemas.clone())
            .unwrap_or_default();

        let mut messages = vec![
            ChatMessage {
                role: "system".to_string(),
                content: system_prompt.to_string(),
                tool_call_id: None,
                tool_calls: None,
                images: Vec::new(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: user_prompt.to_string(),
                tool_call_id: None,
                tool_calls: None,
                images: images.to_vec(),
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

            let has_clients = mcp_pool
                .as_ref()
                .map(|p| !p.clients.is_empty())
                .unwrap_or(false);
            if output.tool_calls.is_empty() || !has_clients {
                break;
            }

            messages.push(ChatMessage {
                role: "assistant".to_string(),
                content: output.content,
                tool_call_id: None,
                tool_calls: Some(output.tool_calls.clone()),
                images: Vec::new(),
            });

            if let Some(pool) = mcp_pool.as_deref_mut() {
                for tc in output.tool_calls {
                    let t_tool = Instant::now();
                    let tool_result = if let Some(&c_idx) = pool.tool_to_client.get(&tc.name) {
                        pool.clients[c_idx]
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
                        images: Vec::new(),
                    });
                }
            }
        }

        Ok((turns, final_text, total_mcp_ms))
    }

    #[allow(clippy::too_many_arguments)]
    async fn record_terminal_trial(
        &self,
        run_id: &str,
        runs_root: &Path,
        layout: WorkspaceLayout,
        target: &ModelTarget,
        harness: &HarnessConfig,
        prompt_idx: usize,
        prompt: &PromptItem,
        iteration: u32,
        is_warmup: bool,
        status: TrialStatus,
        reason_msg: String,
    ) -> Result<TrialResult> {
        let (output_dir, workspace_dir, _) = {
            let runs_root_owned = runs_root.to_path_buf();
            let run_id_s = run_id.to_string();
            let engine_s = target.recipe.kind().as_str().to_string();
            let model_s = target.model_id.clone();
            let cfg_s = target.config_name.clone();
            let harness_s = harness.name.clone();
            let prompt_id_s = prompt.id.clone();
            tokio::task::spawn_blocking(move || {
                prepare_trial_workspace_with_layout(
                    &runs_root_owned,
                    &run_id_s,
                    &engine_s,
                    &model_s,
                    &cfg_s,
                    &harness_s,
                    prompt_idx,
                    &prompt_id_s,
                    iteration,
                    None,
                    layout,
                )
            })
            .await??
        };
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
            status,
            error_message: Some(reason_msg),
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
            gpu_config: target.effective_gpu_config().cloned(),
        };
        let meta_json = serde_json::to_string_pretty(&trial)?;
        if let Err(e) = tokio::fs::write(output_dir.join("metadata.json"), meta_json).await {
            tracing::warn!("Failed writing failed-trial metadata.json: {}", e);
        }
        {
            let store = self.store.clone();
            let trial_db = trial.clone();
            tokio::task::spawn_blocking(move || store.insert_trial(&trial_db, &[])).await??;
        }
        Ok(trial)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::{get, post};
    use axum::Router;
    use bench_core::{EngineRecipe, OllamaRecipe, PromptSuite, DEFAULT_SYSTEM_PROMPT};
    use bench_mcp::McpBenchmarkBackend;
    use std::collections::BTreeMap;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::AtomicUsize;
    use tokio::net::TcpListener;

    async fn spawn_mock_ollama() -> String {
        let call_counter = Arc::new(AtomicUsize::new(0));
        let cc = Arc::clone(&call_counter);

        let app = Router::new()
            .route("/api/version", get(|| async { r#"{"version":"0.40-test"}"# }))
            .route(
                "/api/tags",
                get(|| async { r#"{"models":[{"name":"mock:0.5b","size":1000}]}"# }),
            )
            .route("/api/generate", post(|| async { r#"{"done":true}"# }))
            .route("/api/ps", get(|| async { r#"{"models":[]}"# }))
            .route(
                "/api/chat",
                post(move |body: String| {
                    let cc = Arc::clone(&cc);
                    async move {
                        let n = cc.fetch_add(1, Ordering::SeqCst);
                        // If tools were supplied and this is the first turn, emit a tool call!
                        if body.contains("\"tools\"") && !body.contains("\"role\":\"tool\"") {
                            return concat!(
                                "{\"message\":{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"function\":{\"name\":\"add\",\"arguments\":{\"a\":2,\"b\":3}}}]},\"done\":false}\n",
                                "{\"done\":true,\"done_reason\":\"tool_calls\",\"prompt_eval_count\":20,\"prompt_eval_duration\":5000000,\"eval_count\":8,\"eval_duration\":20000000}\n"
                            ).to_string();
                        }
                        format!(
                            "{{\"message\":{{\"role\":\"assistant\",\"content\":\"reply-{}\"}},\"done\":false}}\n{{\"done\":true,\"done_reason\":\"stop\",\"load_duration\":1000000,\"prompt_eval_count\":30,\"prompt_eval_duration\":5000000,\"eval_count\":12,\"eval_duration\":40000000}}\n",
                            n
                        )
                    }
                }),
            )
            .route(
                "/v1/chat/completions",
                post(|| async {
                    (
                        [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                        "data: {\"choices\":[{\"delta\":{\"content\":\"proxy-reply\"},\"finish_reason\":\"stop\"}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":15,\"completion_tokens\":5}}\n\ndata: [DONE]\n\n",
                    )
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        url
    }

    #[tokio::test]
    async fn test_runner_sequential_warmup_mcp_external_harness_and_errors() {
        let base_url = spawn_mock_ollama().await;
        let tmp = std::env::temp_dir().join(format!("llm_bench_run_{}", Uuid::new_v4()));
        let store = BenchmarkStore::open(tmp.join("test.db")).unwrap();
        let monitor = Arc::new(HardwareMonitor::new());
        let runner = BenchmarkRunner::new(store.clone(), Arc::clone(&monitor), tmp.clone());
        assert_eq!(runner.data_dir(), &tmp);

        // Create mock stdio MCP server
        let mcp_script = tmp.join("mock_mcp.py");
        fs::create_dir_all(&tmp).unwrap();
        fs::write(
            &mcp_script,
            r#"#!/usr/bin/env python3
import sys, json
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    m = msg["method"]
    i = msg["id"]
    if m == "initialize":
        print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"protocolVersion":"2024-11-05","capabilities":{}}}), flush=True)
    elif m == "tools/list":
        print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"tools":[{"name":"add","description":"add","inputSchema":{"type":"object"}}]}}), flush=True)
    elif m == "tools/call":
        print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"content":[{"type":"text","text":"5"}]}}), flush=True)
"#,
        )
        .unwrap();
        fs::set_permissions(&mcp_script, fs::Permissions::from_mode(0o755)).unwrap();

        // Create mock external harness script that calls bench-proxy and writes a file in workspace
        let h_script = tmp.join("mock_harness.sh");
        fs::write(
            &h_script,
            "#!/bin/sh\necho 'generated' > out.txt\ncurl -s --noproxy '*' -X POST \"$OPENAI_BASE_URL/chat/completions\" -H 'Content-Type: application/json' -d '{\"model\":\"mock:0.5b\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}' >/dev/null\necho 'harness-done'\n",
        )
        .unwrap();
        fs::set_permissions(&h_script, fs::Permissions::from_mode(0o755)).unwrap();

        let mut good_target = ModelTarget::ollama("mock:0.5b", "cfg1");
        good_target.recipe = EngineRecipe::Ollama(OllamaRecipe {
            base_url: base_url.clone(),
            ..Default::default()
        });
        let mut bad_target = ModelTarget::ollama("bad:0.5b", "unreachable");
        bad_target.recipe = EngineRecipe::Ollama(OllamaRecipe {
            base_url: "http://127.0.0.1:1".into(),
            ..Default::default()
        });

        let custom_harness = HarnessConfig {
            name: "mock-sh".into(),
            kind: HarnessKind::Custom,
            binary: Some(h_script.to_string_lossy().to_string()),
            args_template: vec![],
            env: BTreeMap::from([("OPENAI_BASE_URL".into(), "{{proxy_openai_url}}".into())]),
            timeout_secs: 20,
            inject_mcp_servers: false,
            notes: String::new(),
        };

        let plan = BenchmarkPlan {
            run_name: "e2e-unit-run".into(),
            suite: PromptSuite {
                id: "s1".into(),
                name: "S1".into(),
                description: String::new(),
                system_prompt_template: DEFAULT_SYSTEM_PROMPT.into(),
                skill_files: vec![],
                prompts: vec![PromptItem {
                    id: "p1".into(),
                    title: "Prompt 1".into(),
                    category: "test".into(),
                    prompt: "Compute 2+3".into(),
                    system_prompt_override: None,
                    seed_dir: None,
                    max_tokens_override: Some(32),
                    images: Vec::new(),
                    ..Default::default()
                }],
            },
            targets: vec![good_target, bad_target],
            harnesses: vec![HarnessConfig::direct(), custom_harness],
            mcp_servers: vec![McpServerConfig {
                name: "math".into(),
                command: mcp_script.to_string_lossy().to_string(),
                args: vec![],
                env: BTreeMap::new(),
                enabled: true,
            }],
            iterations: 1,
            warmup_runs: 1,
            cooldown_ms: 10,
            telemetry_interval_ms: 100,
            notes: "unit".into(),
            run_id_override: None,
            workspace_layout: WorkspaceLayout::Hierarchical,
            resume_from_checkpoint: false,
            retry_failed_on_resume: false,
        };

        let (tx, mut rx) = mpsc::unbounded_channel();
        let report = runner
            .execute_plan(&plan, Arc::new(AtomicBool::new(false)), Some(tx))
            .await
            .unwrap();
        assert_eq!(report.run.status, "completed");

        // Verify Direct MCP multi-turn trial + external harness trial + failed prepare trials
        let direct_measured = report
            .trials
            .iter()
            .find(|t| t.harness_name == "direct" && !t.is_warmup && t.model_id == "mock:0.5b")
            .unwrap();
        assert_eq!(direct_measured.status, TrialStatus::Succeeded);
        assert_eq!(direct_measured.metrics.llm_turns, 2);
        assert_eq!(direct_measured.metrics.tool_calls_count, 1);

        let harness_measured = report
            .trials
            .iter()
            .find(|t| t.harness_name == "mock-sh" && !t.is_warmup && t.model_id == "mock:0.5b")
            .unwrap();
        assert_eq!(harness_measured.status, TrialStatus::Succeeded);
        assert_eq!(harness_measured.files_created, vec!["out.txt".to_string()]);
        assert_eq!(harness_measured.metrics.prompt_tokens, 15);

        let failed_trials: Vec<_> = report
            .trials
            .iter()
            .filter(|t| t.model_id == "bad:0.5b")
            .collect();
        assert_eq!(failed_trials.len(), 2);
        assert!(failed_trials.iter().all(|t| t.status == TrialStatus::Failed));

        // Drain runner events
        let mut got_finished = false;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, RunnerEvent::RunFinished { .. }) {
                got_finished = true;
            }
        }
        assert!(got_finished);

        // Test RunnerMcpBackend across all 13 MCP methods
        let mcp_backend = RunnerMcpBackend::new(Arc::new(runner), base_url.clone());
        assert!(mcp_backend.list_models(None).await.is_ok());
        assert!(mcp_backend.get_hardware_status().await.is_ok());
        assert!(mcp_backend.list_recipes().await.is_ok());
        assert!(mcp_backend.list_harnesses().await.is_ok());
        assert!(mcp_backend.list_runs(10).await.is_ok());
        assert!(mcp_backend.get_run_metrics(&report.run.id, true).await.is_ok());
        let compact = mcp_backend.get_run_metrics(&report.run.id, false).await.unwrap();
        assert!(compact.get("trials").is_none());
        assert!(mcp_backend.list_suites().await.is_ok());
        assert!(mcp_backend
            .annotate_result(json!({
                "run_id": report.run.id,
                "target_key": "run",
                "stars": 5,
                "note": "MCP annotated",
                "tags": "unit"
            }))
            .await
            .is_ok());
        let anns = mcp_backend.list_annotations(&report.run.id, Some(4)).await.unwrap();
        assert_eq!(anns["count"], 1);
        let tmp_ds = std::env::temp_dir().join(format!("mcp_ds_{}.jsonl", std::process::id()));
        std::fs::write(&tmp_ds, "{\"id\":\"m1\",\"prompt\":\"hi\"}\n").unwrap();
        let imp = mcp_backend
            .import_dataset(json!({"file": tmp_ds.to_string_lossy(), "save": true}))
            .await
            .unwrap();
        assert_eq!(imp["prompt_count"], 1);
        assert_eq!(imp["saved_to_sqlite"], true);
        let _ = std::fs::remove_file(&tmp_ds);
        assert!(mcp_backend
            .compare_runs(vec![report.run.id.clone()])
            .await
            .is_ok());
        assert!(mcp_backend
            .inspect_output(&direct_measured.id, true)
            .await
            .is_ok());
        let mcp_run = mcp_backend
            .run_benchmark(json!({
                "run_name": "mcp-unit",
                "engine": "ollama",
                "models": ["mock:0.5b"],
                "prompts": ["hello"],
                "max_tokens": 16
            }))
            .await
            .unwrap();
        assert_eq!(mcp_run["status"], "completed");

        // Regression: MCP backend rejects unknown engine and unknown harness instead of silent fallback
        assert!(mcp_backend
            .run_benchmark(json!({
                "engine": "typo_engine",
                "models": ["mock:0.5b"],
                "prompts": ["hello"]
            }))
            .await
            .is_err());
        assert!(mcp_backend
            .run_benchmark(json!({
                "engine": "ollama",
                "harness": "nonexistent-harness",
                "models": ["mock:0.5b"],
                "prompts": ["hello"]
            }))
            .await
            .is_err());

        // Test cancellation path
        let cancel_runner = BenchmarkRunner::new(store.clone(), monitor.clone(), tmp.clone());
        let cancel_flag = Arc::new(AtomicBool::new(true));
        let cancelled = cancel_runner
            .execute_plan(&plan, cancel_flag, None)
            .await
            .unwrap();
        assert_eq!(cancelled.run.status, "cancelled");

        // Test checkpoint resume + vision skip on text-only model + reproducibility manifest + summary.md
        let mut text_only_target = ModelTarget::ollama("mock:0.5b", "rtx3090");
        if let EngineRecipe::Ollama(ref mut r) = text_only_target.recipe {
            r.base_url = base_url.clone();
            r.flush_after_model = false;
        }
        text_only_target.supports_vision = Some(false);

        let resume_plan = BenchmarkPlan {
            run_name: "resume-e2e".into(),
            suite: PromptSuite {
                id: "s-resume".into(),
                name: "Resume Suite".into(),
                description: String::new(),
                system_prompt_template: DEFAULT_SYSTEM_PROMPT.into(),
                skill_files: vec![],
                prompts: vec![
                    PromptItem {
                        id: "p_text".into(),
                        title: "Text Prompt".into(),
                        category: "text".into(),
                        prompt: "Hello".into(),
                        system_prompt_override: None,
                        seed_dir: None,
                        max_tokens_override: Some(16),
                        images: Vec::new(),
                        ..Default::default()
                    },
                    PromptItem {
                        id: "p_vision".into(),
                        title: "Vision Prompt".into(),
                        category: "vision".into(),
                        prompt: "Describe photo".into(),
                        system_prompt_override: None,
                        seed_dir: None,
                        max_tokens_override: Some(16),
                        images: vec![tmp.join("nonexistent.jpg")],
                        ..Default::default()
                    },
                ],
            },
            targets: vec![text_only_target],
            harnesses: vec![HarnessConfig::direct()],
            mcp_servers: Vec::new(),
            iterations: 1,
            warmup_runs: 0,
            cooldown_ms: 0,
            telemetry_interval_ms: 100,
            notes: "resume-test".into(),
            run_id_override: Some("fixed_resume_run".into()),
            workspace_layout: WorkspaceLayout::Hierarchical,
            resume_from_checkpoint: true,
            retry_failed_on_resume: false,
        };
        let resume_runner = BenchmarkRunner::new(store, monitor, tmp.clone());
        let first_pass = resume_runner
            .execute_plan(&resume_plan, Arc::new(AtomicBool::new(false)), None)
            .await
            .unwrap();
        assert_eq!(first_pass.run.id, "fixed_resume_run");
        assert!(first_pass
            .trials
            .iter()
            .any(|t| t.prompt_id == "p_text" && t.status == TrialStatus::Succeeded));
        assert!(first_pass
            .trials
            .iter()
            .any(|t| t.prompt_id == "p_vision" && t.status == TrialStatus::Skipped));
        let run_dir = tmp.join("runs/fixed_resume_run");
        assert!(run_dir.join("progress.json").is_file());
        assert!(run_dir.join("progress.jsonl").is_file());
        assert!(run_dir.join("reproducibility_manifest.json").is_file());
        assert!(run_dir.join("summary.md").is_file());

        // Second pass with resume_from_checkpoint=true must skip all completed steps and preserve prior trials
        let second_pass = resume_runner
            .execute_plan(&resume_plan, Arc::new(AtomicBool::new(false)), None)
            .await
            .unwrap();
        assert_eq!(second_pass.run.status, "completed");
        assert_eq!(second_pass.trials.len(), 2);

        let _ = fs::remove_dir_all(&tmp);
    }
}

