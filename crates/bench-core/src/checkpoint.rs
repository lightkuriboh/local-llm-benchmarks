use crate::models::{AggregatedMetrics, BenchmarkPlan, TrialResult, TrialStatus};
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Build a deterministic unique checkpoint key for a measured trial step.
pub fn checkpoint_step_key(
    engine: &str,
    model_id: &str,
    config_name: &str,
    harness_name: &str,
    prompt_id: &str,
    iteration: u32,
) -> String {
    format!(
        "{}|{}|{}|{}|{}|iter{}",
        engine, model_id, config_name, harness_name, prompt_id, iteration
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepProgressEntry {
    pub key: String,
    pub engine: String,
    pub model_id: String,
    pub config_name: String,
    pub harness_name: String,
    pub prompt_id: String,
    pub iteration: u32,
    pub status: TrialStatus,
    pub decode_tps: f64,
    pub prefill_tps: f64,
    pub ttft_ms: f64,
    pub load_duration_ms: f64,
    pub vram_peak_mib: f64,
    pub files_created: Vec<String>,
    pub output_dir: PathBuf,
    pub workspace_dir: PathBuf,
    pub error_message: Option<String>,
    pub updated_at: DateTime<Utc>,
}

impl StepProgressEntry {
    pub fn from_trial(trial: &TrialResult) -> Self {
        let key = checkpoint_step_key(
            trial.engine.as_str(),
            &trial.model_id,
            &trial.config_name,
            &trial.harness_name,
            &trial.prompt_id,
            trial.iteration,
        );
        Self {
            key,
            engine: trial.engine.as_str().to_string(),
            model_id: trial.model_id.clone(),
            config_name: trial.config_name.clone(),
            harness_name: trial.harness_name.clone(),
            prompt_id: trial.prompt_id.clone(),
            iteration: trial.iteration,
            status: trial.status,
            decode_tps: trial.metrics.decode_tps,
            prefill_tps: trial.metrics.prefill_tps,
            ttft_ms: trial.metrics.ttft_ms,
            load_duration_ms: trial.metrics.load_duration_ms,
            vram_peak_mib: trial.telemetry.total_vram_peak_mib,
            files_created: trial.files_created.clone(),
            output_dir: trial.output_dir.clone(),
            workspace_dir: trial.workspace_dir.clone(),
            error_message: trial.error_message.clone(),
            updated_at: Utc::now(),
        }
    }
}

/// Persistent, crash-safe checkpoint written atomically to `<run_dir>/progress.json`
/// alongside an append-only audit stream at `<run_dir>/progress.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunCheckpoint {
    pub run_id: String,
    pub run_name: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub total_planned_steps: usize,
    pub steps: BTreeMap<String, StepProgressEntry>,
}

impl RunCheckpoint {
    pub fn new(run_id: impl Into<String>, run_name: impl Into<String>, total_steps: usize) -> Self {
        let now = Utc::now();
        Self {
            run_id: run_id.into(),
            run_name: run_name.into(),
            created_at: now,
            updated_at: now,
            total_planned_steps: total_steps,
            steps: BTreeMap::new(),
        }
    }

    pub fn load_if_exists(run_dir: &Path) -> Result<Option<Self>> {
        let path = run_dir.join("progress.json");
        if !path.is_file() {
            return Ok(None);
        }
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("Failed reading checkpoint {}", path.display()))?;
        let parsed: Self = serde_json::from_str(&raw)
            .with_context(|| format!("Failed parsing checkpoint JSON {}", path.display()))?;
        Ok(Some(parsed))
    }

    /// Returns true if this step already reached a terminal state that should be skipped on resume.
    /// `Succeeded` and `Skipped` are always skipped; `Failed`/`Timeout` are skipped unless
    /// `retry_failed` is enabled.
    pub fn should_skip(&self, key: &str, retry_failed: bool) -> bool {
        match self.steps.get(key).map(|e| e.status) {
            Some(TrialStatus::Succeeded | TrialStatus::Skipped) => true,
            Some(TrialStatus::Failed | TrialStatus::Timeout) => !retry_failed,
            Some(TrialStatus::Cancelled) | None => false,
        }
    }

    pub fn record_trial(&mut self, run_dir: &Path, trial: &TrialResult) -> Result<()> {
        if trial.is_warmup {
            return Ok(());
        }
        let entry = StepProgressEntry::from_trial(trial);
        self.steps.insert(entry.key.clone(), entry.clone());
        self.updated_at = Utc::now();
        self.save_atomic(run_dir)?;
        append_progress_jsonl(run_dir, &entry)?;
        Ok(())
    }

    pub fn save_atomic(&self, run_dir: &Path) -> Result<()> {
        fs::create_dir_all(run_dir)?;
        let target = run_dir.join("progress.json");
        let tmp = run_dir.join("progress.json.tmp");
        let body = serde_json::to_string_pretty(self)?;
        fs::write(&tmp, body)
            .with_context(|| format!("Failed writing temporary checkpoint {}", tmp.display()))?;
        fs::rename(&tmp, &target).with_context(|| {
            format!(
                "Failed atomically replacing checkpoint {}",
                target.display()
            )
        })?;
        Ok(())
    }

    pub fn counts(&self) -> (usize, usize, usize, usize) {
        let mut ok = 0;
        let mut fail = 0;
        let mut timeout = 0;
        let mut skipped = 0;
        for e in self.steps.values() {
            match e.status {
                TrialStatus::Succeeded => ok += 1,
                TrialStatus::Failed => fail += 1,
                TrialStatus::Timeout => timeout += 1,
                TrialStatus::Skipped => skipped += 1,
                TrialStatus::Cancelled => {}
            }
        }
        (ok, fail, timeout, skipped)
    }
}

fn append_progress_jsonl(run_dir: &Path, entry: &StepProgressEntry) -> Result<()> {
    let path = run_dir.join("progress.jsonl");
    let mut f = OpenOptions::new().create(true).append(true).open(&path)?;
    let line = serde_json::to_string(entry)?;
    writeln!(f, "{}", line)?;
    Ok(())
}

/// Persist the full reproducibility manifest (all prompts, model recipes, sampling parameters,
/// GPU isolation configs, harnesses, and run parameters) to `<run_dir>/reproducibility_manifest.json`.
pub fn write_reproducibility_manifest(
    run_dir: &Path,
    run_id: &str,
    plan: &BenchmarkPlan,
) -> Result<PathBuf> {
    fs::create_dir_all(run_dir)?;
    let path = run_dir.join("reproducibility_manifest.json");
    let payload = serde_json::json!({
        "run_id": run_id,
        "generated_at": Utc::now(),
        "plan": plan,
    });
    let tmp = run_dir.join("reproducibility_manifest.json.tmp");
    fs::write(&tmp, serde_json::to_string_pretty(&payload)?)?;
    fs::rename(&tmp, &path)?;
    Ok(path)
}

/// Render an incrementally updated Markdown summary table for `<run_dir>/summary.md`.
pub fn render_markdown_summary(
    run_id: &str,
    run_name: &str,
    status: &str,
    aggregated: &[AggregatedMetrics],
    trials: &[TrialResult],
) -> String {
    let mut md = String::new();
    md.push_str(&format!("# Benchmark Summary: {} (`{}`)\n\n", run_name, run_id));
    md.push_str(&format!(
        "- **Status**: `{}`\n- **Updated**: `{}`\n- **Measured Trials Recorded**: {}\n\n",
        status,
        Utc::now().format("%Y-%m-%d %H:%M:%S UTC"),
        trials.iter().filter(|t| !t.is_warmup).count()
    ));

    md.push_str("## Aggregated Performance Leaderboard\n\n");
    md.push_str(
        "| Engine | Model | Config | Harness | Pass | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Cold Load (ms) | Peak VRAM (MiB) | Efficiency (tok/J) | Non-Sel GPU ΔVRAM (MiB) |\n",
    );
    md.push_str(
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for a in aggregated {
        let load = if a.cold_load_duration_ms > 0.0 {
            format!("{:.0}", a.cold_load_duration_ms)
        } else {
            "-".to_string()
        };
        let eff = a
            .agg_tokens_per_joule
            .map(|v| format!("{:.2}", v))
            .unwrap_or_else(|| "-".to_string());
        let iso = a
            .non_selected_gpu_max_vram_delta_mib
            .map(|v| format!("{:.1}", v))
            .unwrap_or_else(|| "-".to_string());
        md.push_str(&format!(
            "| {} | `{}` | `{}` | `{}` | {}/{} | {:.1} | {:.1} | {:.0} | {} | {:.0} | {} | {} |\n",
            a.engine.as_str(),
            a.model_id,
            a.config_name,
            a.harness_name,
            a.trials_succeeded,
            a.trials_attempted,
            a.weighted_decode_tps,
            a.weighted_prefill_tps,
            a.mean_ttft_ms,
            load,
            a.peak_vram_mib,
            eff,
            iso
        ));
    }

    md.push_str("\n## Per-Trial Execution Log\n\n");
    md.push_str(
        "| Engine | Model | Harness | Prompt | Status | Decode (tok/s) | Prefill (tok/s) | Tokens (in+out) | Wall (s) | Files Created | Error |\n",
    );
    md.push_str(
        "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |\n",
    );
    for t in trials.iter().filter(|t| !t.is_warmup) {
        let files = if t.files_created.is_empty() {
            "-".to_string()
        } else {
            t.files_created.join(", ")
        };
        let err = t
            .error_message
            .as_deref()
            .map(|s| {
                let clean = s.replace('\n', " ").replace('|', "/");
                clean.chars().take(100).collect::<String>()
            })
            .unwrap_or_else(|| "-".to_string());
        md.push_str(&format!(
            "| {} | `{}` | `{}` | `{}` | {:?} | {:.1} | {:.1} | {}+{} | {:.1} | {} | {} |\n",
            t.engine.as_str(),
            t.model_id,
            t.harness_name,
            t.prompt_id,
            t.status,
            t.metrics.decode_tps,
            t.metrics.prefill_tps,
            t.metrics.prompt_tokens,
            t.metrics.completion_tokens,
            t.metrics.e2e_duration_ms / 1000.0,
            files,
            err
        ));
    }

    md
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{EngineKind, TelemetrySummary, TrialMetrics};

    fn dummy_trial(prompt_id: &str, status: TrialStatus) -> TrialResult {
        TrialResult {
            id: "t1".into(),
            run_id: "run_cp".into(),
            engine: EngineKind::LlamaCpp,
            model_id: "demo-model".into(),
            config_name: "rtx3090".into(),
            harness_name: "direct".into(),
            prompt_id: prompt_id.into(),
            prompt_title: prompt_id.into(),
            iteration: 1,
            is_warmup: false,
            status,
            error_message: if status == TrialStatus::Failed {
                Some("boom".into())
            } else {
                None
            },
            started_at: Utc::now(),
            finished_at: Utc::now(),
            metrics: TrialMetrics {
                decode_tps: 88.5,
                prefill_tps: 1200.0,
                ttft_ms: 42.0,
                ..Default::default()
            },
            telemetry: TelemetrySummary::default(),
            output_dir: PathBuf::from("out"),
            workspace_dir: PathBuf::from("out/workspace"),
            files_created: vec!["index.html".into()],
            output_bytes_written: 1234,
            response_preview: "ok".into(),
            recipe_json: "{}".into(),
            gpu_config: None,
        }
    }

    #[test]
    fn test_checkpoint_roundtrip_skip_rules_and_markdown() {
        let tmp = std::env::temp_dir().join(format!("llm_bench_cp_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();

        let mut cp = RunCheckpoint::new("run_cp", "Checkpoint Test", 3);
        let t_ok = dummy_trial("p1", TrialStatus::Succeeded);
        let t_fail = dummy_trial("p2", TrialStatus::Failed);
        let t_skip = dummy_trial("p3", TrialStatus::Skipped);

        cp.record_trial(&tmp, &t_ok).unwrap();
        cp.record_trial(&tmp, &t_fail).unwrap();
        cp.record_trial(&tmp, &t_skip).unwrap();

        let loaded = RunCheckpoint::load_if_exists(&tmp).unwrap().unwrap();
        assert_eq!(loaded.counts(), (1, 1, 0, 1));

        let k1 = checkpoint_step_key("llamacpp", "demo-model", "rtx3090", "direct", "p1", 1);
        let k2 = checkpoint_step_key("llamacpp", "demo-model", "rtx3090", "direct", "p2", 1);
        let k3 = checkpoint_step_key("llamacpp", "demo-model", "rtx3090", "direct", "p3", 1);
        let k4 = checkpoint_step_key("llamacpp", "demo-model", "rtx3090", "direct", "p4", 1);

        assert!(loaded.should_skip(&k1, false));
        assert!(loaded.should_skip(&k1, true));
        assert!(loaded.should_skip(&k2, false));
        assert!(!loaded.should_skip(&k2, true));
        assert!(loaded.should_skip(&k3, true));
        assert!(!loaded.should_skip(&k4, false));

        // JSONL audit log has 3 lines
        let jsonl = fs::read_to_string(tmp.join("progress.jsonl")).unwrap();
        assert_eq!(jsonl.lines().count(), 3);

        let md = render_markdown_summary("run_cp", "Checkpoint Test", "running", &[], &[t_ok, t_fail]);
        assert!(md.contains("Checkpoint Test"));
        assert!(md.contains("demo-model"));
        assert!(md.contains("index.html"));

        let _ = fs::remove_dir_all(&tmp);
    }
}
