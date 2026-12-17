use crate::BenchmarkRunner;
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use bench_core::{
    aggregate_trials, canonical_annotation_key, default_gpu_configs_for_hardware,
    export_suite_toml, import_dataset_file, resolve_result_dir, tuning_gpu_configs_for_hardware,
    EngineRecipe, GpuRunConfig, LlamaCppRecipe, MlxRecipe, ModelTarget, PromptItem, PromptSuite,
    SamplingParams, VllmRecipe, DEFAULT_SYSTEM_PROMPT,
};
use bench_engines::ollama::discover_ollama_models;
use bench_harness::{
    default_harness_presets, detect_harness_availability, discover_zed_external_agents,
    find_harness_preset,
};
use bench_mcp::McpBenchmarkBackend;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

const MAX_INSPECT_FILE_BYTES: usize = 512 * 1024;

async fn read_capped_text(path: &Path) -> Option<String> {
    let text = tokio::fs::read_to_string(path).await.ok()?;
    if text.len() <= MAX_INSPECT_FILE_BYTES {
        return Some(text);
    }
    let mut end = MAX_INSPECT_FILE_BYTES;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    Some(format!(
        "{}\n\n... [truncated to {} bytes out of {} total]",
        &text[..end],
        end,
        text.len()
    ))
}

pub struct RunnerMcpBackend {
    runner: Arc<BenchmarkRunner>,
    ollama_url: String,
}

impl RunnerMcpBackend {
    pub fn new(runner: Arc<BenchmarkRunner>, ollama_url: impl Into<String>) -> Self {
        Self {
            runner,
            ollama_url: ollama_url.into(),
        }
    }
}

#[async_trait]
impl McpBenchmarkBackend for RunnerMcpBackend {
    async fn list_models(&self, engine_filter: Option<String>) -> Result<Value> {
        let filter = engine_filter.unwrap_or_else(|| "all".to_string());
        let mut ollama_models = Vec::new();
        if filter == "all" || filter == "ollama" || filter == "llamacpp" {
            match discover_ollama_models(&self.ollama_url).await {
                Ok(list) => ollama_models = list,
                Err(e) => tracing::debug!("MCP list_models Ollama discovery failed: {}", e),
            }
        }
        let store = self.runner.store().clone();
        let saved_targets = tokio::task::spawn_blocking(move || store.load_saved_targets())
            .await?
            .unwrap_or_default();
        Ok(json!({
            "ollama_discovered": ollama_models,
            "saved_recipes": saved_targets,
        }))
    }

    async fn get_hardware_status(&self) -> Result<Value> {
        let monitor = Arc::clone(self.runner.monitor());
        let (env, sample) = tokio::task::spawn_blocking(move || {
            let env = monitor.environment_snapshot();
            let sample = monitor.sample(0.0);
            (env, sample)
        })
        .await?;
        Ok(json!({
            "environment": env,
            "live_sample": sample,
        }))
    }

    async fn list_recipes(&self) -> Result<Value> {
        let store = self.runner.store().clone();
        let saved = tokio::task::spawn_blocking(move || store.load_saved_targets())
            .await?
            .unwrap_or_default();
        Ok(json!({ "recipes": saved }))
    }

    async fn list_harnesses(&self) -> Result<Value> {
        let mut presets = default_harness_presets();
        let store = self.runner.store().clone();
        let saved = tokio::task::spawn_blocking(move || store.load_saved_harnesses())
            .await?
            .unwrap_or_default();
        for s in saved {
            if let Some(slot) = presets.iter_mut().find(|p| p.name == s.name) {
                *slot = s;
            } else {
                presets.push(s);
            }
        }
        let availability = detect_harness_availability(&presets);
        let zed_agents = discover_zed_external_agents();
        Ok(json!({
            "harnesses": availability,
            "zed_external_agents": zed_agents,
        }))
    }

    async fn run_benchmark(&self, args: Value) -> Result<Value> {
        let engine = args
            .get("engine")
            .and_then(|v| v.as_str())
            .unwrap_or("ollama");
        let models: Vec<String> = args
            .get("models")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        let prompts_raw: Vec<String> = args
            .get("prompts")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();

        let suite_id = args
            .get("suite_id")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);
        let run_id_override = args
            .get("run_id")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);
        let mmproj_path = args
            .get("mmproj")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from);
        let ctx_size = args
            .get("ctx_size")
            .and_then(|v| v.as_u64())
            .map(|n| n.max(256) as u32);

        if models.is_empty() || (prompts_raw.is_empty() && suite_id.is_none()) {
            return Err(anyhow!(
                "`models` must be non-empty, and either `prompts` or `suite_id` must be provided"
            ));
        }

        let max_tokens = args
            .get("max_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(256) as u32;
        let temperature = args
            .get("temperature")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32;
        let system_prompt = args
            .get("system_prompt")
            .and_then(|v| v.as_str())
            .unwrap_or(DEFAULT_SYSTEM_PROMPT)
            .to_string();
        let harness_name = args
            .get("harness")
            .and_then(|v| v.as_str())
            .unwrap_or("direct");
        let run_name = args
            .get("run_name")
            .and_then(|v| v.as_str())
            .unwrap_or("mcp-triggered-run")
            .to_string();

        let sampling = SamplingParams {
            temperature,
            max_tokens,
            ..Default::default()
        };

        let engine_norm = engine.trim().to_ascii_lowercase();
        let gpu_preset = args.get("gpu_preset").and_then(|v| v.as_str());
        let gpu_specs: Vec<String> = args
            .get("gpu_configs")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();

        let monitor_for_gpu = Arc::clone(self.runner.monitor());
        let detected_gpus =
            tokio::task::spawn_blocking(move || monitor_for_gpu.environment_snapshot().gpus)
                .await?;

        let mut gpu_configs: Vec<Option<GpuRunConfig>> = Vec::new();
        if let Some(preset) = gpu_preset {
            match preset.trim().to_ascii_lowercase().as_str() {
                "default" => {
                    for cfg in default_gpu_configs_for_hardware(&detected_gpus) {
                        gpu_configs.push(Some(cfg));
                    }
                }
                "tuning" => {
                    for cfg in tuning_gpu_configs_for_hardware(&detected_gpus) {
                        gpu_configs.push(Some(cfg));
                    }
                }
                other => {
                    return Err(anyhow!(
                        "Unknown gpu_preset '{}'. Expected 'default' or 'tuning'",
                        other
                    ));
                }
            }
        }
        for spec in &gpu_specs {
            let cfg = GpuRunConfig::parse_spec(spec, &detected_gpus)
                .map_err(|e| anyhow!("Invalid gpu_config '{}': {}", spec, e))?;
            gpu_configs.push(Some(cfg));
        }
        if gpu_configs.is_empty() {
            gpu_configs.push(None);
        }

        let mut targets = Vec::new();
        for m in models {
            for gpu_opt in &gpu_configs {
                let mut t = match engine_norm.as_str() {
                    "ollama" => {
                        let mut t = ModelTarget::ollama(&m, "default");
                        if let EngineRecipe::Ollama(ref mut r) = t.recipe {
                            r.base_url = self.ollama_url.clone();
                            if let Some(c) = ctx_size {
                                r.num_ctx = Some(c);
                            }
                            if let Some(ref mm) = mmproj_path {
                                r.import_mmproj_path = Some(mm.clone());
                            }
                        }
                        t
                    }
                    "llamacpp" | "llama.cpp" => {
                        let model_source = if m.ends_with(".gguf")
                            || m.starts_with("ollama://")
                            || Path::new(&m).is_absolute()
                        {
                            m.clone()
                        } else {
                            format!("ollama://{}", m)
                        };
                        let mut recipe = LlamaCppRecipe {
                            model_source,
                            ..Default::default()
                        };
                        if let Some(c) = ctx_size {
                            recipe.ctx_size = c;
                        }
                        if let Some(ref mm) = mmproj_path {
                            recipe.mmproj_path = Some(mm.clone());
                        }
                        ModelTarget::llamacpp(m.clone(), "mcp-llamacpp", recipe)
                    }
                    "vllm" => {
                        let recipe = VllmRecipe {
                            model: m.clone(),
                            ..Default::default()
                        };
                        ModelTarget {
                            id: format!("vllm:{}:mcp-vllm", m),
                            config_name: "mcp-vllm".into(),
                            model_id: m.clone(),
                            recipe: EngineRecipe::Vllm(recipe),
                            sampling: sampling.clone(),
                            gpu_config: None,
                            supports_vision: None,
                            notes: None,
                        }
                    }
                    "mlx" => {
                        let recipe = MlxRecipe {
                            model: m.clone(),
                            ..Default::default()
                        };
                        ModelTarget {
                            id: format!("mlx:{}:mcp-mlx", m),
                            config_name: "mcp-mlx".into(),
                            model_id: m.clone(),
                            recipe: EngineRecipe::Mlx(recipe),
                            sampling: sampling.clone(),
                            gpu_config: None,
                            supports_vision: None,
                            notes: None,
                        }
                    }
                    other => {
                        return Err(anyhow!(
                            "Unknown engine '{}'. Expected one of: ollama, llamacpp, vllm, mlx",
                            other
                        ));
                    }
                };
                t.sampling = sampling.clone();
                if let Some(gpu_cfg) = gpu_opt {
                    t = t.with_gpu_config(gpu_cfg.clone());
                }
                targets.push(t);
            }
        }

        let images: Vec<std::path::PathBuf> = args
            .get("images")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(std::path::PathBuf::from))
                    .collect()
            })
            .unwrap_or_default();

        let prompts: Vec<PromptItem> = prompts_raw
            .into_iter()
            .enumerate()
            .map(|(i, p)| PromptItem {
                id: format!("p{}", i + 1),
                title: format!("Prompt {}", i + 1),
                category: "mcp".to_string(),
                prompt: p,
                system_prompt_override: None,
                seed_dir: None,
                max_tokens_override: None,
                images: images.clone(),
                ..Default::default()
            })
            .collect();

        let store = self.runner.store().clone();
        let (saved_harnesses, saved_mcp, saved_suites) = tokio::task::spawn_blocking(move || {
            (
                store.load_saved_harnesses().unwrap_or_default(),
                store.load_saved_mcp_servers().unwrap_or_default(),
                store.load_saved_suites().unwrap_or_default(),
            )
        })
        .await?;

        let suite = if let Some(sid) = suite_id {
            saved_suites
                .into_iter()
                .find(|s| s.id == sid)
                .ok_or_else(|| anyhow!("Saved suite '{}' not found in SQLite", sid))?
        } else {
            PromptSuite {
                id: "mcp-suite".into(),
                name: "MCP Suite".into(),
                description: "Triggered via MCP run_benchmark tool".into(),
                system_prompt_template: system_prompt,
                skill_files: Vec::new(),
                prompts,
            }
        };

        let mut all_harnesses = default_harness_presets();
        for s in saved_harnesses {
            if let Some(slot) = all_harnesses.iter_mut().find(|p| p.name == s.name) {
                *slot = s;
            } else {
                all_harnesses.push(s);
            }
        }
        let harness = find_harness_preset(&all_harnesses, harness_name).ok_or_else(|| {
            let names: Vec<&str> = all_harnesses.iter().map(|h| h.name.as_str()).collect();
            anyhow!(
                "Unknown harness '{}'. Available harnesses: {}",
                harness_name,
                names.join(", ")
            )
        })?;

        let plan = bench_core::BenchmarkPlan {
            run_name,
            suite,
            targets,
            harnesses: vec![harness],
            mcp_servers: saved_mcp,
            iterations: 1,
            warmup_runs: 0,
            cooldown_ms: 500,
            telemetry_interval_ms: 250,
            notes: "MCP invocation".into(),
            run_id_override,
            workspace_layout: bench_core::WorkspaceLayout::Hierarchical,
            resume_from_checkpoint: false,
            retry_failed_on_resume: false,
        };

        let cancel = Arc::new(AtomicBool::new(false));
        let report = self.runner.execute_plan(&plan, cancel, None).await?;
        Ok(json!({
            "run_id": report.run.id,
            "status": report.run.status,
            "output_root_dir": report.run.output_root_dir,
            "aggregated": report.aggregated,
            "trials": report.trials,
        }))
    }

    async fn list_runs(&self, limit: usize) -> Result<Value> {
        let store = self.runner.store().clone();
        let runs = tokio::task::spawn_blocking(move || store.list_runs(limit)).await??;
        Ok(json!({ "runs": runs }))
    }

    async fn get_run_metrics(&self, run_id: &str, include_trials: bool) -> Result<Value> {
        let store = self.runner.store().clone();
        let rid = run_id.to_string();
        let (trials, suite_jobs, coding_count, if_summaries, annotations_count) =
            tokio::task::spawn_blocking(move || -> Result<_> {
                let trials = store.get_trials_for_run(&rid)?;
                let suite_jobs = store.get_suite_jobs(&rid).unwrap_or_default();
                let coding_count = store
                    .get_coding_verifications(&rid)
                    .map(|v| v.len())
                    .unwrap_or(0);
                let if_summaries = store.get_if_eval_summaries(&rid).unwrap_or_default();
                let annotations_count = store
                    .list_result_annotations(&rid, None)
                    .map(|v| v.len())
                    .unwrap_or(0);
                Ok((
                    trials,
                    suite_jobs,
                    coding_count,
                    if_summaries,
                    annotations_count,
                ))
            })
            .await??;
        let trial_count = trials.len();
        let aggregated = aggregate_trials(&trials);
        let mut obj = json!({
            "run_id": run_id,
            "trial_count": trial_count,
            "suite_job_count": suite_jobs.len(),
            "coding_count": coding_count,
            "annotations_count": annotations_count,
            "aggregated": aggregated,
            "suite_jobs": suite_jobs,
            "if_eval_summaries": if_summaries,
        });
        if include_trials {
            obj["trials"] = serde_json::to_value(&trials)?;
        }
        Ok(obj)
    }

    async fn compare_runs(&self, run_ids: Vec<String>) -> Result<Value> {
        let store = self.runner.store().clone();
        let combined = tokio::task::spawn_blocking(move || -> Result<Vec<Value>> {
            let mut out = Vec::with_capacity(run_ids.len());
            for rid in run_ids {
                let trials = store.get_trials_for_run(&rid)?;
                let agg = aggregate_trials(&trials);
                out.push(json!({
                    "run_id": rid,
                    "aggregated": agg,
                }));
            }
            Ok(out)
        })
        .await??;
        Ok(json!({ "comparisons": combined }))
    }

    async fn inspect_output(&self, trial_id: &str, include_response: bool) -> Result<Value> {
        let store = self.runner.store().clone();
        let tid = trial_id.to_string();
        let data_dir = self.runner.data_dir().clone();
        let (trial, annotation, ann_key) = tokio::task::spawn_blocking(move || -> Result<_> {
            let trial = store
                .get_trial_by_id(&tid)?
                .ok_or_else(|| anyhow!("Trial '{}' not found", tid))?;
            let run_dir = data_dir.join("runs").join(&trial.run_id);
            let raw_out = trial.output_dir.to_string_lossy().into_owned();
            let key = canonical_annotation_key(&trial.run_id, &run_dir, &raw_out);
            let ann = store
                .list_result_annotations_map(&trial.run_id)
                .ok()
                .and_then(|mut m| m.remove(&key));
            Ok((trial, ann, key))
        })
        .await??;

        let run_dir = self.runner.data_dir().join("runs").join(&trial.run_id);
        let resolved_dir = resolve_result_dir(
            &trial.run_id,
            &run_dir,
            &trial.output_dir.to_string_lossy(),
        );
        let response_text = if include_response {
            read_capped_text(&resolved_dir.join("response.md")).await
        } else {
            None
        };
        let prompt_text = read_capped_text(&resolved_dir.join("prompt.md")).await;
        let proxy_trace = read_capped_text(&resolved_dir.join("proxy_trace.jsonl")).await;

        Ok(json!({
            "trial_id": trial.id,
            "run_id": trial.run_id,
            "annotation_key": ann_key,
            "annotation": annotation,
            "model_id": trial.model_id,
            "config_name": trial.config_name,
            "harness_name": trial.harness_name,
            "output_dir": resolved_dir,
            "workspace_dir": trial.workspace_dir,
            "files_created": trial.files_created,
            "metrics": trial.metrics,
            "telemetry": trial.telemetry,
            "prompt_md": prompt_text,
            "response_md": response_text,
            "proxy_trace_jsonl": proxy_trace,
        }))
    }

    async fn list_suites(&self) -> Result<Value> {
        let store = self.runner.store().clone();
        let suites = tokio::task::spawn_blocking(move || store.load_saved_suites())
            .await?
            .unwrap_or_default();
        let summary: Vec<Value> = suites
            .into_iter()
            .map(|s| {
                let agentic_count = s.prompts.iter().filter(|p| p.is_agentic).count();
                json!({
                    "id": s.id,
                    "name": s.name,
                    "description": s.description,
                    "prompt_count": s.prompts.len(),
                    "agentic_count": agentic_count,
                })
            })
            .collect();
        Ok(json!({ "suites": summary }))
    }

    async fn import_dataset(&self, args: Value) -> Result<Value> {
        let file = args
            .get("file")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow!("Missing required argument `file`"))?
            .to_string();
        let name = args
            .get("name")
            .and_then(|v| v.as_str())
            .map(String::from);
        let save = args.get("save").and_then(|v| v.as_bool()).unwrap_or(false);
        let out_toml = args
            .get("out_toml")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from);
        let store = self.runner.store().clone();
        let res = tokio::task::spawn_blocking(move || -> Result<Value> {
            let suite = import_dataset_file(Path::new(&file), name.as_deref())?;
            if save {
                store.save_config("prompt_suite", &suite.id, &suite)?;
            }
            if let Some(ref out) = out_toml {
                export_suite_toml(&suite, out)?;
            }
            Ok(json!({
                "id": suite.id,
                "name": suite.name,
                "prompt_count": suite.prompts.len(),
                "agentic_count": suite.prompts.iter().filter(|p| p.is_agentic).count(),
                "saved_to_sqlite": save,
                "out_toml": out_toml,
            }))
        })
        .await??;
        Ok(res)
    }

    async fn annotate_result(&self, args: Value) -> Result<Value> {
        let run_id = args
            .get("run_id")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow!("Missing required argument `run_id`"))?
            .to_string();
        let target_key = args
            .get("target_key")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("Missing required argument `target_key`"))?
            .to_string();
        let stars = args
            .get("stars")
            .and_then(|v| v.as_u64())
            .map(|n| n.min(5) as u8);
        let note = args.get("note").and_then(|v| v.as_str()).map(String::from);
        let tags = args.get("tags").and_then(|v| v.as_str()).map(String::from);
        let kind = args.get("kind").and_then(|v| v.as_str()).map(String::from);
        let store = self.runner.store().clone();
        let data_dir = self.runner.data_dir().clone();
        let res = tokio::task::spawn_blocking(move || -> Result<Value> {
            let run_dir = data_dir.join("runs").join(&run_id);
            let key = canonical_annotation_key(&run_id, &run_dir, &target_key);
            let existing = store.list_result_annotations_map(&run_id)?.remove(&key);
            let final_stars = stars
                .or_else(|| existing.as_ref().map(|a| a.stars))
                .unwrap_or(0);
            let final_note = note
                .or_else(|| existing.as_ref().map(|a| a.note.clone()))
                .unwrap_or_default();
            let final_tags = tags
                .or_else(|| existing.as_ref().map(|a| a.tags.clone()))
                .unwrap_or_default();
            let final_kind = kind
                .or_else(|| existing.as_ref().map(|a| a.target_kind.clone()))
                .unwrap_or_else(|| if key == "run" { "run".into() } else { "trial".into() });
            let saved = store.upsert_result_annotation(
                &run_id,
                &key,
                &final_kind,
                final_stars,
                &final_note,
                &final_tags,
            )?;
            Ok(json!({
                "run_id": run_id,
                "target_key": key,
                "cleared": saved.is_none(),
                "annotation": saved,
            }))
        })
        .await??;
        Ok(res)
    }

    async fn list_annotations(&self, run_id: &str, min_stars: Option<u8>) -> Result<Value> {
        let store = self.runner.store().clone();
        let rid = run_id.to_string();
        let rows = tokio::task::spawn_blocking(move || {
            store.list_result_annotations(&rid, min_stars)
        })
        .await??;
        Ok(json!({
            "run_id": run_id,
            "count": rows.len(),
            "annotations": rows,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bench_core::BenchmarkStore;
    use bench_telemetry::HardwareMonitor;

    #[tokio::test]
    async fn test_read_capped_text_and_mcp_validation_branches() {
        let tmp = std::env::temp_dir().join(format!(
            "llm_bench_mcp_be_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp).unwrap();

        assert_eq!(read_capped_text(&tmp.join("missing.txt")).await, None);
        let small = tmp.join("small.txt");
        std::fs::write(&small, "hello").unwrap();
        assert_eq!(read_capped_text(&small).await.as_deref(), Some("hello"));

        let big = tmp.join("big.txt");
        let chunk = "é🚀"; // 2 + 4 = 6 bytes, exercises char boundary back-off
        let content = chunk.repeat((MAX_INSPECT_FILE_BYTES / chunk.len()) + 100);
        std::fs::write(&big, &content).unwrap();
        let capped = read_capped_text(&big).await.unwrap();
        assert!(capped.contains("[truncated to "));

        let store = BenchmarkStore::open(tmp.join("bench.db")).unwrap();
        let suite = bench_core::starter_prompt_suite("saved-s", "Saved");
        store.save_config("prompt_suite", &suite.id, &suite).unwrap();
        let monitor = Arc::new(HardwareMonitor::new());
        let runner = Arc::new(BenchmarkRunner::new(store, monitor, tmp.clone()));
        let be = RunnerMcpBackend::new(runner, "http://127.0.0.1:9");

        // Missing models / prompts
        assert!(be.run_benchmark(json!({"models": [], "prompts": ["hi"]})).await.is_err());
        assert!(be.run_benchmark(json!({"models": ["m"]})).await.is_err());
        // Bad gpu_preset & gpu_configs
        assert!(be
            .run_benchmark(json!({"models": ["m"], "prompts": ["hi"], "gpu_preset": "nope"}))
            .await
            .is_err());
        assert!(be
            .run_benchmark(json!({"models": ["m"], "prompts": ["hi"], "gpu_configs": ["bad_spec"]}))
            .await
            .is_err());
        // Unknown suite_id
        assert!(be
            .run_benchmark(json!({"models": ["m"], "suite_id": "missing-suite"}))
            .await
            .is_err());
        // Exercise llamacpp/vllm/mlx/gpu_preset/suite_id/ctx_size/mmproj/images/run_id target builders
        for payload in [
            json!({
                "engine": "ollama",
                "models": ["m"],
                "suite_id": "saved-s",
                "run_id": "custom-r",
                "ctx_size": 2048,
                "mmproj": "/tmp/mm.gguf",
                "gpu_preset": "default",
                "harness": "no_such_h"
            }),
            json!({
                "engine": "llamacpp",
                "models": ["demo:1b", "/tmp/a.gguf"],
                "prompts": ["hi"],
                "images": ["/tmp/i.png"],
                "ctx_size": 1024,
                "mmproj": "/tmp/mm.gguf",
                "gpu_preset": "tuning",
                "harness": "no_such_h"
            }),
            json!({"engine": "vllm", "models": ["org/m"], "prompts": ["hi"], "harness": "no_such_h"}),
            json!({"engine": "mlx", "models": ["mlx/m"], "prompts": ["hi"], "harness": "no_such_h"}),
        ] {
            let err = be.run_benchmark(payload).await.unwrap_err();
            assert!(err.to_string().contains("Unknown harness"), "got: {}", err);
        }

        // import_dataset & annotate_result validation + out_toml
        assert!(be.import_dataset(json!({})).await.is_err());
        let csv_p = tmp.join("in.csv");
        let toml_out = tmp.join("out.toml");
        std::fs::write(&csv_p, "id,prompt\np1,hello\n").unwrap();
        let imp = be
            .import_dataset(json!({
                "file": csv_p.to_string_lossy(),
                "name": "Named",
                "save": false,
                "out_toml": toml_out.to_string_lossy()
            }))
            .await
            .unwrap();
        assert_eq!(imp["saved_to_sqlite"], false);
        assert!(toml_out.is_file());
        assert!(be.annotate_result(json!({})).await.is_err());
        assert!(be.annotate_result(json!({"run_id": "r1"})).await.is_err());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
