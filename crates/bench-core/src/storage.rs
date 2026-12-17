use crate::models::{
    BenchmarkRun, EngineKind, GpuRunConfig, HardwareEnvironment, HarnessConfig, McpServerConfig,
    ModelTarget, PromptSuite, TelemetrySample, TelemetrySummary, TrialMetrics, TrialResult,
    TrialStatus,
};
use anyhow::{anyhow, Context, Result};
use chrono::{DateTime, Utc};
use rusqlite::{params, Connection, OptionalExtension};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

type RawRunRow = (
    String,
    String,
    String,
    String,
    Option<String>,
    String,
    String,
    String,
    String,
    String,
);

type RawTrialRow = (
    String,
    String,
    String,
    String,
    String,
    String,
    String,
    String,
    u32,
    i32,
    String,
    Option<String>,
    String,
    String,
    String,
    String,
    String,
    String,
    String,
    i64,
    String,
    String,
    String,
);

#[derive(Clone)]
pub struct BenchmarkStore {
    conn: Arc<Mutex<Connection>>,
    db_path: PathBuf,
}

impl BenchmarkStore {
    pub fn open(db_path: impl AsRef<Path>) -> Result<Self> {
        let db_path = db_path.as_ref().to_path_buf();
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(&db_path)
            .with_context(|| format!("Failed to open SQLite DB at {}", db_path.display()))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;",
        )?;

        let store = Self {
            conn: Arc::new(Mutex::new(conn)),
            db_path,
        };
        store.migrate()?;
        tracing::debug!("Opened SQLite benchmark store at {}", store.db_path.display());
        Ok(store)
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    pub(crate) fn lock_conn(&self) -> Result<MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|e| anyhow!("SQLite connection mutex poisoned: {}", e))
    }

    fn migrate(&self) -> Result<()> {
        let conn = self.lock_conn()?;
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS benchmark_runs (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                suite_name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                finished_at TEXT,
                status TEXT NOT NULL,
                system_prompt_hash TEXT NOT NULL,
                output_root_dir TEXT NOT NULL,
                environment_json TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS trial_results (
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES benchmark_runs(id) ON DELETE CASCADE,
                engine TEXT NOT NULL,
                model_id TEXT NOT NULL,
                config_name TEXT NOT NULL,
                harness_name TEXT NOT NULL,
                prompt_id TEXT NOT NULL,
                prompt_title TEXT NOT NULL,
                iteration INTEGER NOT NULL,
                is_warmup INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                error_message TEXT,
                started_at TEXT NOT NULL,
                finished_at TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                telemetry_json TEXT NOT NULL,
                output_dir TEXT NOT NULL,
                workspace_dir TEXT NOT NULL,
                files_created_json TEXT NOT NULL,
                output_bytes_written INTEGER NOT NULL DEFAULT 0,
                response_preview TEXT NOT NULL DEFAULT '',
                recipe_json TEXT NOT NULL DEFAULT '{}',
                gpu_config_json TEXT NOT NULL DEFAULT ''
            );

            CREATE INDEX IF NOT EXISTS idx_trials_run_id ON trial_results(run_id);
            CREATE INDEX IF NOT EXISTS idx_trials_model ON trial_results(model_id, config_name);

            CREATE TABLE IF NOT EXISTS telemetry_samples (
                id INTEGER PRIMARY KEY,
                trial_id TEXT NOT NULL REFERENCES trial_results(id) ON DELETE CASCADE,
                elapsed_ms REAL NOT NULL,
                sample_json TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_telemetry_trial ON telemetry_samples(trial_id);

            CREATE TABLE IF NOT EXISTS saved_configs (
                kind TEXT NOT NULL,
                name TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (kind, name)
            );

            CREATE TABLE IF NOT EXISTS suite_runs_meta (
                run_id TEXT PRIMARY KEY,
                total_planned_jobs INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL DEFAULT '',
                target_gpu_name TEXT NOT NULL DEFAULT '',
                llama_server_version TEXT NOT NULL DEFAULT '',
                ollama_version TEXT NOT NULL DEFAULT '',
                catalog_json TEXT NOT NULL DEFAULT '[]',
                incompatible_json TEXT NOT NULL DEFAULT '[]',
                synced_at TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS suite_jobs (
                run_id TEXT NOT NULL,
                job_key TEXT NOT NULL,
                model_slug TEXT NOT NULL,
                display_name TEXT NOT NULL DEFAULT '',
                tier TEXT NOT NULL DEFAULT 'unknown',
                sort_order INTEGER NOT NULL DEFAULT 9999,
                engine TEXT NOT NULL,
                suite TEXT NOT NULL,
                status TEXT NOT NULL,
                wall_s REAL NOT NULL DEFAULT 0.0,
                decode_tps REAL NOT NULL DEFAULT 0.0,
                prefill_tps REAL NOT NULL DEFAULT 0.0,
                ttft_ms REAL NOT NULL DEFAULT 0.0,
                cold_load_ms REAL NOT NULL DEFAULT 0.0,
                peak_vram_mib REAL NOT NULL DEFAULT 0.0,
                tok_per_joule REAL,
                non_sel_vram_delta REAL,
                trials_succeeded INTEGER NOT NULL DEFAULT 0,
                trials_attempted INTEGER NOT NULL DEFAULT 0,
                fallback_no_draft INTEGER NOT NULL DEFAULT 0,
                error_message TEXT NOT NULL DEFAULT '',
                finished_at TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (run_id, job_key)
            );

            CREATE INDEX IF NOT EXISTS idx_suite_jobs_suite ON suite_jobs(run_id, suite);
            CREATE INDEX IF NOT EXISTS idx_suite_jobs_model ON suite_jobs(run_id, model_slug, engine);

            CREATE TABLE IF NOT EXISTS coding_verifications (
                run_id TEXT NOT NULL,
                job_key TEXT NOT NULL,
                harness TEXT NOT NULL,
                model_slug TEXT NOT NULL,
                tier TEXT NOT NULL DEFAULT 'unknown',
                sort_order INTEGER NOT NULL DEFAULT 9999,
                engine TEXT NOT NULL,
                suite TEXT NOT NULL,
                status TEXT NOT NULL,
                wall_s REAL NOT NULL DEFAULT 0.0,
                decode_tps REAL NOT NULL DEFAULT 0.0,
                prefill_tps REAL NOT NULL DEFAULT 0.0,
                file_count INTEGER NOT NULL DEFAULT 0,
                has_html INTEGER NOT NULL DEFAULT 0,
                js_syntax_ok INTEGER,
                verify_script_ok INTEGER,
                verify_summary TEXT NOT NULL DEFAULT '',
                rel_workspace TEXT NOT NULL DEFAULT '',
                files_json TEXT NOT NULL DEFAULT '[]',
                PRIMARY KEY (run_id, job_key, harness)
            );

            CREATE INDEX IF NOT EXISTS idx_coding_run_suite ON coding_verifications(run_id, suite);

            CREATE TABLE IF NOT EXISTS if_eval_summaries (
                run_id TEXT NOT NULL,
                model_slug TEXT NOT NULL,
                engine TEXT NOT NULL,
                tier TEXT NOT NULL DEFAULT 'unknown',
                sort_order INTEGER NOT NULL DEFAULT 9999,
                model_slug_fs TEXT NOT NULL DEFAULT '',
                total_passed INTEGER NOT NULL DEFAULT 0,
                total_prompts INTEGER NOT NULL DEFAULT 0,
                en_passed INTEGER NOT NULL DEFAULT 0,
                en_total INTEGER NOT NULL DEFAULT 0,
                vi_passed INTEGER NOT NULL DEFAULT 0,
                vi_total INTEGER NOT NULL DEFAULT 0,
                pass_rate_pct REAL NOT NULL DEFAULT 0.0,
                thinking_exhausted_count INTEGER NOT NULL DEFAULT 0,
                finished_only_passed INTEGER NOT NULL DEFAULT 0,
                finished_only_total INTEGER NOT NULL DEFAULT 0,
                decode_tps REAL NOT NULL DEFAULT 0.0,
                rel_qa_md TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (run_id, model_slug, engine)
            );

            CREATE TABLE IF NOT EXISTS if_eval_items (
                run_id TEXT NOT NULL,
                model_slug TEXT NOT NULL,
                engine TEXT NOT NULL,
                prompt_id TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '',
                language TEXT NOT NULL DEFAULT 'en',
                passed INTEGER NOT NULL DEFAULT 0,
                summary TEXT NOT NULL DEFAULT '',
                checks_json TEXT NOT NULL DEFAULT '[]',
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                reasoning_tokens_est INTEGER NOT NULL DEFAULT 0,
                stop_reason TEXT NOT NULL DEFAULT '',
                response_chars INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (run_id, model_slug, engine, prompt_id)
            );

            CREATE INDEX IF NOT EXISTS idx_if_items_lookup ON if_eval_items(run_id, model_slug, engine);

            CREATE TABLE IF NOT EXISTS result_annotations (
                run_id TEXT NOT NULL,
                target_key TEXT NOT NULL,
                target_kind TEXT NOT NULL DEFAULT 'trial',
                stars INTEGER NOT NULL DEFAULT 0,
                note TEXT NOT NULL DEFAULT '',
                tags TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (run_id, target_key)
            );

            CREATE INDEX IF NOT EXISTS idx_annotations_run ON result_annotations(run_id);
            ",
        )?;
        // Backwards-compatible additive migration for existing SQLite databases
        let has_gpu_col = {
            let mut stmt = conn.prepare("PRAGMA table_info(trial_results)")?;
            let cols: Vec<String> = stmt
                .query_map([], |r| r.get::<_, String>(1))?
                .filter_map(|r| r.ok())
                .collect();
            cols.iter().any(|c| c == "gpu_config_json")
        };
        if !has_gpu_col {
            conn.execute(
                "ALTER TABLE trial_results ADD COLUMN gpu_config_json TEXT NOT NULL DEFAULT ''",
                [],
            )?;
            tracing::info!("Migrated SQLite trial_results table with gpu_config_json column");
        }
        Ok(())
    }

    pub fn insert_run(&self, run: &BenchmarkRun) -> Result<()> {
        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT INTO benchmark_runs
             (id, name, suite_name, created_at, finished_at, status, system_prompt_hash, output_root_dir, environment_json, notes)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
             ON CONFLICT(id) DO UPDATE SET
               status = excluded.status,
               finished_at = excluded.finished_at,
               notes = excluded.notes",
            params![
                run.id,
                run.name,
                run.suite_name,
                run.created_at.to_rfc3339(),
                run.finished_at.map(|t| t.to_rfc3339()),
                run.status,
                run.system_prompt_hash,
                run.output_root_dir.to_string_lossy().to_string(),
                serde_json::to_string(&run.environment)?,
                run.notes,
            ],
        )?;
        // Backwards-compatible additive migration for existing SQLite databases
        let has_gpu_col = {
            let mut stmt = conn.prepare("PRAGMA table_info(trial_results)")?;
            let cols: Vec<String> = stmt
                .query_map([], |r| r.get::<_, String>(1))?
                .filter_map(|r| r.ok())
                .collect();
            cols.iter().any(|c| c == "gpu_config_json")
        };
        if !has_gpu_col {
            conn.execute(
                "ALTER TABLE trial_results ADD COLUMN gpu_config_json TEXT NOT NULL DEFAULT ''",
                [],
            )?;
            tracing::info!("Migrated SQLite trial_results table with gpu_config_json column");
        }
        Ok(())
    }

    pub fn finish_run(&self, run_id: &str, status: &str) -> Result<()> {
        let conn = self.lock_conn()?;
        conn.execute(
            "UPDATE benchmark_runs SET finished_at = ?1, status = ?2 WHERE id = ?3",
            params![Utc::now().to_rfc3339(), status, run_id],
        )?;
        // Backwards-compatible additive migration for existing SQLite databases
        let has_gpu_col = {
            let mut stmt = conn.prepare("PRAGMA table_info(trial_results)")?;
            let cols: Vec<String> = stmt
                .query_map([], |r| r.get::<_, String>(1))?
                .filter_map(|r| r.ok())
                .collect();
            cols.iter().any(|c| c == "gpu_config_json")
        };
        if !has_gpu_col {
            conn.execute(
                "ALTER TABLE trial_results ADD COLUMN gpu_config_json TEXT NOT NULL DEFAULT ''",
                [],
            )?;
            tracing::info!("Migrated SQLite trial_results table with gpu_config_json column");
        }
        Ok(())
    }

    pub fn insert_trial(&self, trial: &TrialResult, samples: &[TelemetrySample]) -> Result<()> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction()?;
        let gpu_config_json = match &trial.gpu_config {
            Some(cfg) => serde_json::to_string(cfg)?,
            None => String::new(),
        };
        tx.execute(
            "INSERT INTO trial_results
             (id, run_id, engine, model_id, config_name, harness_name, prompt_id, prompt_title,
              iteration, is_warmup, status, error_message, started_at, finished_at,
              metrics_json, telemetry_json, output_dir, workspace_dir, files_created_json,
              output_bytes_written, response_preview, recipe_json, gpu_config_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23)",
            params![
                trial.id,
                trial.run_id,
                trial.engine.as_str(),
                trial.model_id,
                trial.config_name,
                trial.harness_name,
                trial.prompt_id,
                trial.prompt_title,
                trial.iteration,
                if trial.is_warmup { 1 } else { 0 },
                serde_json::to_string(&trial.status)?,
                trial.error_message,
                trial.started_at.to_rfc3339(),
                trial.finished_at.to_rfc3339(),
                serde_json::to_string(&trial.metrics)?,
                serde_json::to_string(&trial.telemetry)?,
                trial.output_dir.to_string_lossy().to_string(),
                trial.workspace_dir.to_string_lossy().to_string(),
                serde_json::to_string(&trial.files_created)?,
                trial.output_bytes_written as i64,
                trial.response_preview,
                trial.recipe_json,
                gpu_config_json,
            ],
        )?;

        {
            let mut stmt = tx.prepare(
                "INSERT INTO telemetry_samples (trial_id, elapsed_ms, sample_json) VALUES (?1, ?2, ?3)",
            )?;
            for sample in samples {
                stmt.execute(params![
                    trial.id,
                    sample.elapsed_ms,
                    serde_json::to_string(sample)?
                ])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    fn parse_run_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<RawRunRow> {
        Ok((
            row.get(0)?,
            row.get(1)?,
            row.get(2)?,
            row.get(3)?,
            row.get(4)?,
            row.get(5)?,
            row.get(6)?,
            row.get(7)?,
            row.get(8)?,
            row.get(9)?,
        ))
    }

    fn hydrate_run(raw: RawRunRow) -> Result<BenchmarkRun> {
        let (id, name, suite_name, created_s, finished_s, status, hash, out_dir, env_j, notes) =
            raw;
        let created_at = match DateTime::parse_from_rfc3339(&created_s) {
            Ok(d) => d.with_timezone(&Utc),
            Err(e) => {
                tracing::warn!("Run '{}' has invalid created_at '{}': {}", id, created_s, e);
                Utc::now()
            }
        };
        let finished_at = finished_s.and_then(|s| match DateTime::parse_from_rfc3339(&s) {
            Ok(d) => Some(d.with_timezone(&Utc)),
            Err(e) => {
                tracing::warn!("Run '{}' has invalid finished_at '{}': {}", id, s, e);
                None
            }
        });
        let environment: HardwareEnvironment = serde_json::from_str(&env_j)
            .with_context(|| format!("Failed deserializing environment_json for run '{}'", id))?;
        Ok(BenchmarkRun {
            id,
            name,
            suite_name,
            created_at,
            finished_at,
            status,
            system_prompt_hash: hash,
            output_root_dir: PathBuf::from(out_dir),
            environment,
            notes,
        })
    }

    pub fn get_run(&self, run_id: &str) -> Result<Option<BenchmarkRun>> {
        let conn = self.lock_conn()?;
        let raw = conn
            .query_row(
                "SELECT id, name, suite_name, created_at, finished_at, status, system_prompt_hash,
                        output_root_dir, environment_json, notes
                 FROM benchmark_runs
                 WHERE id = ?1",
                params![run_id],
                Self::parse_run_row,
            )
            .optional()?;
        raw.map(Self::hydrate_run).transpose()
    }

    pub fn list_runs(&self, limit: usize) -> Result<Vec<BenchmarkRun>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT id, name, suite_name, created_at, finished_at, status, system_prompt_hash,
                    output_root_dir, environment_json, notes
             FROM benchmark_runs
             ORDER BY created_at DESC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit.min(i64::MAX as usize) as i64], Self::parse_run_row)?;

        let mut runs = Vec::new();
        for r in rows {
            runs.push(Self::hydrate_run(r?)?);
        }
        Ok(runs)
    }

    fn parse_trial_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<RawTrialRow> {
        Ok((
            row.get(0)?,
            row.get(1)?,
            row.get(2)?,
            row.get(3)?,
            row.get(4)?,
            row.get(5)?,
            row.get(6)?,
            row.get(7)?,
            row.get(8)?,
            row.get(9)?,
            row.get(10)?,
            row.get(11)?,
            row.get(12)?,
            row.get(13)?,
            row.get(14)?,
            row.get(15)?,
            row.get(16)?,
            row.get(17)?,
            row.get(18)?,
            row.get(19)?,
            row.get(20)?,
            row.get(21)?,
            row.get(22)?,
        ))
    }

    fn hydrate_trial(raw: RawTrialRow) -> Result<TrialResult> {
        let (
            id,
            run_id,
            engine_s,
            model_id,
            config_name,
            harness_name,
            prompt_id,
            prompt_title,
            iteration,
            is_warmup,
            status_s,
            error_message,
            started_s,
            finished_s,
            metrics_j,
            telemetry_j,
            output_dir,
            workspace_dir,
            files_j,
            output_bytes,
            response_preview,
            recipe_json,
            gpu_config_json,
        ) = raw;

        let engine = match engine_s.as_str() {
            "ollama" => EngineKind::Ollama,
            "llamacpp" => EngineKind::LlamaCpp,
            "vllm" => EngineKind::Vllm,
            "mlx" => EngineKind::Mlx,
            other => {
                tracing::warn!(
                    "Trial '{}' has unknown engine '{}'; defaulting to ollama",
                    id,
                    other
                );
                EngineKind::Ollama
            }
        };
        let status: TrialStatus = match serde_json::from_str(&status_s) {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!(
                    "Trial '{}' has invalid status '{}': {}; defaulting to Failed",
                    id,
                    status_s,
                    e
                );
                TrialStatus::Failed
            }
        };
        let metrics: TrialMetrics = serde_json::from_str(&metrics_j)
            .with_context(|| format!("Failed deserializing metrics_json for trial '{}'", id))?;
        let telemetry: TelemetrySummary = serde_json::from_str(&telemetry_j)
            .with_context(|| format!("Failed deserializing telemetry_json for trial '{}'", id))?;
        let files_created: Vec<String> = match serde_json::from_str(&files_j) {
            Ok(f) => f,
            Err(e) => {
                tracing::warn!(
                    "Trial '{}' has invalid files_created_json: {}",
                    id,
                    e
                );
                Vec::new()
            }
        };
        let started_at = match DateTime::parse_from_rfc3339(&started_s) {
            Ok(d) => d.with_timezone(&Utc),
            Err(e) => {
                tracing::warn!("Trial '{}' has invalid started_at '{}': {}", id, started_s, e);
                Utc::now()
            }
        };
        let finished_at = match DateTime::parse_from_rfc3339(&finished_s) {
            Ok(d) => d.with_timezone(&Utc),
            Err(e) => {
                tracing::warn!(
                    "Trial '{}' has invalid finished_at '{}': {}",
                    id,
                    finished_s,
                    e
                );
                Utc::now()
            }
        };

        let gpu_config: Option<GpuRunConfig> = if gpu_config_json.trim().is_empty() {
            None
        } else {
            match serde_json::from_str::<GpuRunConfig>(&gpu_config_json) {
                Ok(c) => Some(c),
                Err(e) => {
                    tracing::warn!("Trial '{}' has invalid gpu_config_json: {}", id, e);
                    None
                }
            }
        };

        Ok(TrialResult {
            id,
            run_id,
            engine,
            model_id,
            config_name,
            harness_name,
            prompt_id,
            prompt_title,
            iteration,
            is_warmup: is_warmup != 0,
            status,
            error_message,
            started_at,
            finished_at,
            metrics,
            telemetry,
            output_dir: PathBuf::from(output_dir),
            workspace_dir: PathBuf::from(workspace_dir),
            files_created,
            output_bytes_written: output_bytes.max(0) as u64,
            response_preview,
            recipe_json,
            gpu_config,
        })
    }

    pub fn get_trials_for_run(&self, run_id: &str) -> Result<Vec<TrialResult>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT id, run_id, engine, model_id, config_name, harness_name, prompt_id, prompt_title,
                    iteration, is_warmup, status, error_message, started_at, finished_at,
                    metrics_json, telemetry_json, output_dir, workspace_dir, files_created_json,
                    output_bytes_written, response_preview, recipe_json, gpu_config_json
             FROM trial_results
             WHERE run_id = ?1
             ORDER BY started_at ASC",
        )?;
        let rows = stmt.query_map(params![run_id], Self::parse_trial_row)?;

        let mut results = Vec::new();
        for r in rows {
            results.push(Self::hydrate_trial(r?)?);
        }
        Ok(results)
    }

    pub fn get_trial_by_id(&self, trial_id: &str) -> Result<Option<TrialResult>> {
        let conn = self.lock_conn()?;
        let raw = conn
            .query_row(
                "SELECT id, run_id, engine, model_id, config_name, harness_name, prompt_id, prompt_title,
                        iteration, is_warmup, status, error_message, started_at, finished_at,
                        metrics_json, telemetry_json, output_dir, workspace_dir, files_created_json,
                        output_bytes_written, response_preview, recipe_json, gpu_config_json
                 FROM trial_results
                 WHERE id = ?1",
                params![trial_id],
                Self::parse_trial_row,
            )
            .optional()?;
        raw.map(Self::hydrate_trial).transpose()
    }

    pub fn get_telemetry_samples(&self, trial_id: &str) -> Result<Vec<TelemetrySample>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT sample_json FROM telemetry_samples WHERE trial_id = ?1 ORDER BY elapsed_ms ASC",
        )?;
        let rows = stmt.query_map(params![trial_id], |row| row.get::<_, String>(0))?;
        let mut out = Vec::new();
        for r in rows {
            let json = r?;
            match serde_json::from_str::<TelemetrySample>(&json) {
                Ok(sample) => out.push(sample),
                Err(e) => {
                    tracing::warn!(
                        "Dropped corrupt telemetry sample JSON for trial '{}': {}",
                        trial_id,
                        e
                    );
                }
            }
        }
        Ok(out)
    }

    pub fn delete_run(&self, run_id: &str) -> Result<()> {
        let conn = self.lock_conn()?;
        conn.execute("DELETE FROM benchmark_runs WHERE id = ?1", params![run_id])?;
        Ok(())
    }

    // --- Saved user configs (recipes, harnesses, prompt suites, MCP servers) ---

    pub fn save_config<T: serde::Serialize>(&self, kind: &str, name: &str, value: &T) -> Result<()> {
        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT INTO saved_configs (kind, name, payload_json, updated_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(kind, name) DO UPDATE SET payload_json = excluded.payload_json, updated_at = excluded.updated_at",
            params![kind, name, serde_json::to_string(value)?, Utc::now().to_rfc3339()],
        )?;
        // Backwards-compatible additive migration for existing SQLite databases
        let has_gpu_col = {
            let mut stmt = conn.prepare("PRAGMA table_info(trial_results)")?;
            let cols: Vec<String> = stmt
                .query_map([], |r| r.get::<_, String>(1))?
                .filter_map(|r| r.ok())
                .collect();
            cols.iter().any(|c| c == "gpu_config_json")
        };
        if !has_gpu_col {
            conn.execute(
                "ALTER TABLE trial_results ADD COLUMN gpu_config_json TEXT NOT NULL DEFAULT ''",
                [],
            )?;
            tracing::info!("Migrated SQLite trial_results table with gpu_config_json column");
        }
        Ok(())
    }

    pub fn load_configs<T: serde::de::DeserializeOwned>(&self, kind: &str) -> Result<Vec<T>> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT name, payload_json FROM saved_configs WHERE kind = ?1 ORDER BY name ASC",
        )?;
        let rows = stmt.query_map(params![kind], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?;
        let mut out = Vec::new();
        for r in rows {
            let (name, payload) = r?;
            match serde_json::from_str::<T>(&payload) {
                Ok(item) => out.push(item),
                Err(e) => {
                    tracing::warn!(
                        "Failed to deserialize saved config kind='{}' name='{}': {}",
                        kind,
                        name,
                        e
                    );
                }
            }
        }
        Ok(out)
    }

    pub fn delete_config(&self, kind: &str, name: &str) -> Result<()> {
        let conn = self.lock_conn()?;
        conn.execute(
            "DELETE FROM saved_configs WHERE kind = ?1 AND name = ?2",
            params![kind, name],
        )?;
        // Backwards-compatible additive migration for existing SQLite databases
        let has_gpu_col = {
            let mut stmt = conn.prepare("PRAGMA table_info(trial_results)")?;
            let cols: Vec<String> = stmt
                .query_map([], |r| r.get::<_, String>(1))?
                .filter_map(|r| r.ok())
                .collect();
            cols.iter().any(|c| c == "gpu_config_json")
        };
        if !has_gpu_col {
            conn.execute(
                "ALTER TABLE trial_results ADD COLUMN gpu_config_json TEXT NOT NULL DEFAULT ''",
                [],
            )?;
            tracing::info!("Migrated SQLite trial_results table with gpu_config_json column");
        }
        Ok(())
    }

    pub fn load_saved_targets(&self) -> Result<Vec<ModelTarget>> {
        self.load_configs("model_target")
    }

    pub fn load_saved_harnesses(&self) -> Result<Vec<HarnessConfig>> {
        self.load_configs("harness")
    }

    pub fn load_saved_suites(&self) -> Result<Vec<PromptSuite>> {
        self.load_configs("prompt_suite")
    }

    pub fn load_saved_mcp_servers(&self) -> Result<Vec<McpServerConfig>> {
        self.load_configs("mcp_server")
    }

    /// Export all trials for a run into a flat CSV file for spreadsheets/pandas analysis.
    pub fn export_run_csv(&self, run_id: &str, path: impl AsRef<Path>) -> Result<()> {
        let trials = self.get_trials_for_run(run_id)?;
        let mut wtr = csv::Writer::from_path(path)?;
        wtr.write_record([
            "trial_id",
            "run_id",
            "engine",
            "model_id",
            "config_name",
            "gpu_profile",
            "selected_gpus",
            "harness_name",
            "prompt_id",
            "iteration",
            "is_warmup",
            "status",
            "decode_tps",
            "prefill_tps",
            "gross_prefill_tps",
            "e2e_tps",
            "ttft_ms",
            "load_ms",
            "server_startup_ms",
            "prefill_ms",
            "decode_ms",
            "e2e_ms",
            "tpot_ms",
            "itl_p50_ms",
            "itl_p95_ms",
            "itl_p99_ms",
            "prompt_tokens",
            "cached_prompt_tokens",
            "completion_tokens",
            "token_source",
            "llm_turns",
            "peak_vram_mib",
            "vram_delta_mib",
            "non_selected_gpu_vram_delta_mib",
            "non_selected_gpu_util_pct",
            "cpu_mean_pct",
            "energy_joules",
            "tokens_per_joule",
            "tokens_per_watt",
            "files_created",
            "output_dir",
        ])?;

        for t in trials {
            let gpu_profile = t
                .gpu_config
                .as_ref()
                .map(|c| c.profile_name.clone())
                .unwrap_or_else(|| "auto".to_string());
            let selected_gpus = t
                .gpu_config
                .as_ref()
                .map(|c| {
                    c.gpu_indices
                        .iter()
                        .map(|i| i.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                })
                .unwrap_or_default();
            wtr.write_record(&[
                t.id,
                t.run_id,
                t.engine.as_str().to_string(),
                t.model_id,
                t.config_name,
                gpu_profile,
                selected_gpus,
                t.harness_name,
                t.prompt_id,
                t.iteration.to_string(),
                t.is_warmup.to_string(),
                format!("{:?}", t.status),
                format!("{:.2}", t.metrics.decode_tps),
                format!("{:.2}", t.metrics.prefill_tps),
                format!("{:.2}", t.metrics.gross_prefill_tps),
                format!("{:.2}", t.metrics.e2e_tps),
                format!("{:.2}", t.metrics.ttft_ms),
                format!("{:.2}", t.metrics.load_duration_ms),
                format!("{:.2}", t.metrics.server_startup_ms),
                format!("{:.2}", t.metrics.prefill_duration_ms),
                format!("{:.2}", t.metrics.decode_duration_ms),
                format!("{:.2}", t.metrics.e2e_duration_ms),
                format!("{:.2}", t.metrics.tpot_ms),
                format!("{:.2}", t.metrics.itl_p50_ms),
                format!("{:.2}", t.metrics.itl_p95_ms),
                format!("{:.2}", t.metrics.itl_p99_ms),
                t.metrics.prompt_tokens.to_string(),
                t.metrics.cached_prompt_tokens.to_string(),
                t.metrics.completion_tokens.to_string(),
                format!("{:?}", t.metrics.token_count_source),
                t.metrics.llm_turns.to_string(),
                format!("{:.1}", t.telemetry.total_vram_peak_mib),
                format!("{:.1}", t.telemetry.total_vram_delta_mib),
                t.metrics
                    .non_selected_gpu_max_vram_delta_mib
                    .map(|v| format!("{:.1}", v))
                    .unwrap_or_default(),
                t.metrics
                    .non_selected_gpu_max_util_pct
                    .map(|v| format!("{:.1}", v))
                    .unwrap_or_default(),
                format!("{:.1}", t.telemetry.cpu_util_mean_pct),
                t.telemetry
                    .total_energy_joules
                    .map(|v| format!("{:.2}", v))
                    .unwrap_or_default(),
                t.metrics
                    .tokens_per_joule
                    .map(|v| format!("{:.3}", v))
                    .unwrap_or_default(),
                t.metrics
                    .tokens_per_watt
                    .map(|v| format!("{:.3}", v))
                    .unwrap_or_default(),
                t.files_created.len().to_string(),
                t.output_dir.to_string_lossy().to_string(),
            ])?;
        }
        wtr.flush()?;
        Ok(())
    }

    pub fn export_run_json(&self, run_id: &str, path: impl AsRef<Path>) -> Result<()> {
        let run = self.get_run(run_id)?;
        let trials = self.get_trials_for_run(run_id)?;
        let aggregated = crate::metrics::aggregate_trials(&trials);
        let payload = serde_json::json!({
            "run": run,
            "aggregated": aggregated,
            "trials": trials,
        });
        std::fs::write(path, serde_json::to_string_pretty(&payload)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{GpuSnapshot, TelemetrySample};

    #[test]
    fn test_sqlite_store_roundtrip_and_export() {
        let tmp = std::env::temp_dir().join(format!("llm_bench_db_{}", uuid::Uuid::new_v4()));
        let store = BenchmarkStore::open(tmp.join("test.db")).unwrap();

        let run = BenchmarkRun {
            id: "run_test_1".into(),
            name: "Unit Test Run".into(),
            suite_name: "Suite".into(),
            created_at: Utc::now(),
            finished_at: None,
            status: "running".into(),
            system_prompt_hash: "abc123".into(),
            output_root_dir: tmp.join("runs/run_test_1"),
            environment: HardwareEnvironment {
                os_name: "Linux".into(),
                os_version: "Ubuntu 24.04".into(),
                kernel_version: "7.0".into(),
                arch: "x86_64".into(),
                cpu_brand: "Test CPU".into(),
                cpu_cores_logical: 8,
                ram_total_mib: 32768.0,
                gpus: Vec::new(),
                telemetry_backend: "test".into(),
            },
            notes: "test".into(),
        };
        store.insert_run(&run).unwrap();

        let trial = TrialResult {
            id: "trial_1".into(),
            run_id: "run_test_1".into(),
            engine: EngineKind::Ollama,
            model_id: "qwen2.5-coder:0.5b-q8".into(),
            config_name: "default".into(),
            harness_name: "direct".into(),
            prompt_id: "p1".into(),
            prompt_title: "Prompt 1".into(),
            iteration: 1,
            is_warmup: false,
            status: TrialStatus::Succeeded,
            error_message: None,
            started_at: Utc::now(),
            finished_at: Utc::now(),
            metrics: TrialMetrics {
                decode_tps: 300.0,
                prefill_tps: 5000.0,
                ttft_ms: 42.0,
                prompt_tokens: 100,
                completion_tokens: 150,
                decode_duration_ms: 500.0,
                prefill_duration_ms: 20.0,
                e2e_duration_ms: 550.0,
                ..Default::default()
            },
            telemetry: TelemetrySummary::default(),
            output_dir: tmp.join("runs/run_test_1/t1"),
            workspace_dir: tmp.join("runs/run_test_1/t1/workspace"),
            files_created: vec!["main.rs".into()],
            output_bytes_written: 128,
            response_preview: "ok".into(),
            recipe_json: "{}".into(),
            gpu_config: None,
        };
        let samples = vec![TelemetrySample {
            timestamp_ms: 1000,
            elapsed_ms: 0.0,
            cpu_util_pct: 12.0,
            ram_used_mib: 8192.0,
            ram_total_mib: 32768.0,
            swap_used_mib: 0.0,
            gpus: vec![GpuSnapshot {
                index: 0,
                uuid: Some("GPU-test-0".into()),
                pci_bus_id: Some("0000:01:00.0".into()),
                name: "RTX 3090".into(),
                vendor: "NVIDIA".into(),
                vram_used_mib: 2048.0,
                vram_total_mib: 24576.0,
                gpu_util_pct: 80.0,
                mem_util_pct: 70.0,
                power_watts: Some(180.0),
                temp_celsius: Some(61.0),
                gpu_clock_mhz: Some(1800),
                mem_clock_mhz: Some(9500),
            }],
        }];
        store.insert_trial(&trial, &samples).unwrap();
        store.finish_run("run_test_1", "completed").unwrap();

        let runs = store.list_runs(10).unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].status, "completed");

        let loaded_trials = store.get_trials_for_run("run_test_1").unwrap();
        assert_eq!(loaded_trials.len(), 1);
        assert_eq!(loaded_trials[0].files_created, vec!["main.rs".to_string()]);

        let loaded_samples = store.get_telemetry_samples("trial_1").unwrap();
        assert_eq!(loaded_samples.len(), 1);

        let csv_path = tmp.join("out.csv");
        let json_path = tmp.join("out.json");
        store.export_run_csv("run_test_1", &csv_path).unwrap();
        store.export_run_json("run_test_1", &json_path).unwrap();
        assert!(std::fs::read_to_string(&csv_path).unwrap().contains("qwen2.5-coder:0.5b-q8"));
        assert!(std::fs::read_to_string(&json_path).unwrap().contains("weighted_decode_tps"));

        // get_trial_by_id (hit + miss), saved_configs CRUD, delete_run cascade
        assert!(store.db_path().ends_with("test.db"));
        assert!(store.get_trial_by_id("trial_1").unwrap().is_some());
        assert!(store.get_trial_by_id("nonexistent").unwrap().is_none());

        let target = ModelTarget::ollama("phi4:mini", "default");
        store.save_config("model_target", &target.id, &target).unwrap();
        store.save_config("model_target", &target.id, &target).unwrap(); // upsert
        assert_eq!(store.load_saved_targets().unwrap().len(), 1);
        store.delete_config("model_target", &target.id).unwrap();
        assert!(store.load_saved_targets().unwrap().is_empty());

        let h = HarnessConfig::direct();
        store.save_config("harness", &h.name, &h).unwrap();
        assert_eq!(store.load_saved_harnesses().unwrap().len(), 1);

        let suite = PromptSuite {
            id: "s1".into(),
            name: "S1".into(),
            description: "d".into(),
            system_prompt_template: "sys".into(),
            skill_files: vec![],
            prompts: vec![],
        };
        store.save_config("prompt_suite", &suite.id, &suite).unwrap();
        assert_eq!(store.load_saved_suites().unwrap().len(), 1);

        let mcp = McpServerConfig {
            name: "fs".into(),
            command: "npx".into(),
            args: vec![],
            env: Default::default(),
            enabled: true,
        };
        store.save_config("mcp_server", &mcp.name, &mcp).unwrap();
        assert_eq!(store.load_saved_mcp_servers().unwrap().len(), 1);

        store.delete_run("run_test_1").unwrap();
        assert!(store.list_runs(10).unwrap().is_empty());
        assert!(store.get_trials_for_run("run_test_1").unwrap().is_empty());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_gpu_config_persistence_and_legacy_db_migration() {
        use crate::models::{GpuRunConfig, GpuSelectionMode};

        let tmp = std::env::temp_dir().join(format!("llm_bench_mig_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let db_path = tmp.join("legacy.db");

        // Create legacy schema WITHOUT `gpu_config_json`
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "CREATE TABLE benchmark_runs (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, suite_name TEXT NOT NULL,
                    created_at TEXT NOT NULL, finished_at TEXT, status TEXT NOT NULL,
                    system_prompt_hash TEXT NOT NULL, output_root_dir TEXT NOT NULL,
                    environment_json TEXT NOT NULL, notes TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE trial_results (
                    id TEXT PRIMARY KEY, run_id TEXT NOT NULL, engine TEXT NOT NULL,
                    model_id TEXT NOT NULL, config_name TEXT NOT NULL, harness_name TEXT NOT NULL,
                    prompt_id TEXT NOT NULL, prompt_title TEXT NOT NULL, iteration INTEGER NOT NULL,
                    is_warmup INTEGER NOT NULL, status TEXT NOT NULL, error_message TEXT,
                    started_at TEXT NOT NULL, finished_at TEXT NOT NULL, metrics_json TEXT NOT NULL,
                    telemetry_json TEXT NOT NULL, output_dir TEXT NOT NULL, workspace_dir TEXT NOT NULL,
                    files_created_json TEXT NOT NULL, output_bytes_written INTEGER NOT NULL,
                    response_preview TEXT NOT NULL, recipe_json TEXT NOT NULL DEFAULT '{}'
                );",
            )
            .unwrap();
        }

        // Opening via BenchmarkStore must add `gpu_config_json` seamlessly
        let store = BenchmarkStore::open(&db_path).unwrap();
        let run = BenchmarkRun {
            id: "run_mig".into(),
            name: "Migration Run".into(),
            suite_name: "S".into(),
            created_at: Utc::now(),
            finished_at: None,
            status: "running".into(),
            system_prompt_hash: "abc".into(),
            output_root_dir: tmp.clone(),
            environment: HardwareEnvironment {
                os_name: "Linux".into(),
                os_version: "Test".into(),
                kernel_version: "6.0".into(),
                arch: "x86_64".into(),
                cpu_brand: "Test CPU".into(),
                cpu_cores_logical: 8,
                ram_total_mib: 32768.0,
                gpus: vec![],
                telemetry_backend: "test".into(),
            },
            notes: String::new(),
        };
        store.insert_run(&run).unwrap();

        let gcfg = GpuRunConfig {
            profile_name: "gpu1-rtx3090".into(),
            mode: GpuSelectionMode::Single,
            gpu_indices: vec![1],
            gpu_uuids: vec!["GPU-3090-TEST".into()],
            ..Default::default()
        };
        let trial = TrialResult {
            id: "trial_mig".into(),
            run_id: "run_mig".into(),
            engine: EngineKind::Ollama,
            model_id: "gemma4:e2b".into(),
            config_name: "gpu1-rtx3090".into(),
            harness_name: "direct".into(),
            prompt_id: "p1".into(),
            prompt_title: "P1".into(),
            iteration: 1,
            is_warmup: false,
            status: TrialStatus::Succeeded,
            error_message: None,
            started_at: Utc::now(),
            finished_at: Utc::now(),
            metrics: TrialMetrics {
                server_startup_ms: 510.0,
                load_duration_ms: 1200.0,
                non_selected_gpu_max_vram_delta_mib: Some(0.0),
                non_selected_gpu_max_util_pct: Some(0.0),
                ..Default::default()
            },
            telemetry: TelemetrySummary::default(),
            output_dir: tmp.clone(),
            workspace_dir: tmp.clone(),
            files_created: Vec::new(),
            output_bytes_written: 0,
            response_preview: "ok".into(),
            recipe_json: "{}".into(),
            gpu_config: Some(gcfg.clone()),
        };
        store.insert_trial(&trial, &[]).unwrap();

        let loaded = store.get_trial_by_id("trial_mig").unwrap().unwrap();
        assert_eq!(loaded.gpu_config.as_ref().unwrap().profile_name, "gpu1-rtx3090");
        assert_eq!(loaded.gpu_config.as_ref().unwrap().gpu_indices, vec![1]);

        let csv_path = tmp.join("mig.csv");
        store.export_run_csv("run_mig", &csv_path).unwrap();
        let csv_text = std::fs::read_to_string(&csv_path).unwrap();
        assert!(csv_text.contains("gpu_profile,selected_gpus"));
        assert!(csv_text.contains("gpu1-rtx3090"));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}

