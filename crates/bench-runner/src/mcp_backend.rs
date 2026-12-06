use crate::BenchmarkRunner;
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use bench_core::{
    aggregate_trials, LlamaCppRecipe, ModelTarget, PromptItem, PromptSuite, SamplingParams,
    DEFAULT_SYSTEM_PROMPT,
};
use bench_engines::ollama::discover_ollama_models;
use bench_harness::{default_harness_presets, detect_harness_availability, discover_zed_external_agents};
use bench_mcp::McpBenchmarkBackend;
use serde_json::{json, Value};
use std::fs;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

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
            ollama_models = discover_ollama_models(&self.ollama_url)
                .await
                .unwrap_or_default();
        }
        let saved_targets = self.runner.store().load_saved_targets().unwrap_or_default();
        Ok(json!({
            "ollama_discovered": ollama_models,
            "saved_recipes": saved_targets,
        }))
    }

    async fn get_hardware_status(&self) -> Result<Value> {
        let env = self.runner.monitor().environment_snapshot();
        let sample = self.runner.monitor().sample(0.0);
        Ok(json!({
            "environment": env,
            "live_sample": sample,
        }))
    }

    async fn list_recipes(&self) -> Result<Value> {
        let saved = self.runner.store().load_saved_targets().unwrap_or_default();
        Ok(json!({ "recipes": saved }))
    }

    async fn list_harnesses(&self) -> Result<Value> {
        let mut presets = default_harness_presets();
        let saved = self.runner.store().load_saved_harnesses().unwrap_or_default();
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

        if models.is_empty() || prompts_raw.is_empty() {
            return Err(anyhow!("`models` and `prompts` must be non-empty arrays"));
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

        let mut targets = Vec::new();
        for m in models {
            let mut t = if engine == "llamacpp" {
                let mut recipe = LlamaCppRecipe::default();
                recipe.model_source = if m.ends_with(".gguf") || m.starts_with('/') {
                    m.clone()
                } else {
                    format!("ollama://{}", m)
                };
                ModelTarget::llamacpp(m, "mcp-llamacpp", recipe)
            } else {
                let mut t = ModelTarget::ollama(m, "default");
                if let bench_core::EngineRecipe::Ollama(ref mut r) = t.recipe {
                    r.base_url = self.ollama_url.clone();
                }
                t
            };
            t.sampling = sampling.clone();
            targets.push(t);
        }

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
            })
            .collect();

        let harness = default_harness_presets()
            .into_iter()
            .find(|h| h.name == harness_name)
            .unwrap_or_else(bench_core::HarnessConfig::direct);

        let plan = bench_core::BenchmarkPlan {
            run_name,
            suite: PromptSuite {
                id: "mcp-suite".into(),
                name: "MCP Suite".into(),
                description: "Triggered via MCP run_benchmark tool".into(),
                system_prompt_template: system_prompt,
                skill_files: Vec::new(),
                prompts,
            },
            targets,
            harnesses: vec![harness],
            mcp_servers: Vec::new(),
            iterations: 1,
            warmup_runs: 0,
            cooldown_ms: 500,
            telemetry_interval_ms: 250,
            notes: "MCP invocation".into(),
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
        let runs = self.runner.store().list_runs(limit)?;
        Ok(json!({ "runs": runs }))
    }

    async fn get_run_metrics(&self, run_id: &str) -> Result<Value> {
        let trials = self.runner.store().get_trials_for_run(run_id)?;
        let aggregated = aggregate_trials(&trials);
        Ok(json!({
            "run_id": run_id,
            "aggregated": aggregated,
            "trials": trials,
        }))
    }

    async fn compare_runs(&self, run_ids: Vec<String>) -> Result<Value> {
        let mut combined = Vec::new();
        for rid in run_ids {
            let trials = self.runner.store().get_trials_for_run(&rid)?;
            let agg = aggregate_trials(&trials);
            combined.push(json!({
                "run_id": rid,
                "aggregated": agg,
            }));
        }
        Ok(json!({ "comparisons": combined }))
    }

    async fn inspect_output(&self, trial_id: &str, include_response: bool) -> Result<Value> {
        let trial = self
            .runner
            .store()
            .get_trial_by_id(trial_id)?
            .ok_or_else(|| anyhow!("Trial '{}' not found", trial_id))?;
        let response_text = if include_response {
            fs::read_to_string(trial.output_dir.join("response.md")).ok()
        } else {
            None
        };
        let prompt_text = fs::read_to_string(trial.output_dir.join("prompt.md")).ok();
        let proxy_trace = fs::read_to_string(trial.output_dir.join("proxy_trace.jsonl")).ok();

        Ok(json!({
            "trial_id": trial.id,
            "model_id": trial.model_id,
            "config_name": trial.config_name,
            "harness_name": trial.harness_name,
            "output_dir": trial.output_dir,
            "workspace_dir": trial.workspace_dir,
            "files_created": trial.files_created,
            "metrics": trial.metrics,
            "telemetry": trial.telemetry,
            "prompt_md": prompt_text,
            "response_md": response_text,
            "proxy_trace_jsonl": proxy_trace,
        }))
    }
}
