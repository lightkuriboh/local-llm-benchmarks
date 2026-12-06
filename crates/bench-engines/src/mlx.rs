use crate::{loopback_http_client, pick_ephemeral_port};
use anyhow::{anyhow, Context, Result};
use bench_core::MlxRecipe;
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::process::{Child, Command};

/// P1 macOS-only MLX (`mlx_lm.server`) session scaffold.
/// Full Apple Silicon Unified Memory telemetry integration is tracked in docs/PLATFORM_MACOS.md.
pub struct MlxSession {
    child: Option<Child>,
    base_url: String,
    model_name: String,
    startup_load_ms: Option<f64>,
}

impl MlxSession {
    pub async fn start(recipe: &MlxRecipe, model_label: &str) -> Result<Self> {
        let model_name = if recipe.model.trim().is_empty() {
            model_label.to_string()
        } else {
            recipe.model.clone()
        };

        if let Some(existing_url) = &recipe.base_url {
            if !existing_url.trim().is_empty() {
                return Ok(Self {
                    child: None,
                    base_url: existing_url.trim_end_matches('/').to_string(),
                    model_name,
                    startup_load_ms: None,
                });
            }
        }

        let bin = recipe
            .python_or_binary
            .clone()
            .unwrap_or_else(|| std::path::PathBuf::from("mlx_lm.server"));
        let port = if recipe.port == 0 {
            pick_ephemeral_port()?
        } else {
            recipe.port
        };
        let base_url = format!("http://127.0.0.1:{}", port);

        let mut args = vec![
            "--model".to_string(),
            model_name.clone(),
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            port.to_string(),
        ];
        if let Some(adapter) = &recipe.adapter_path {
            args.push("--adapter-path".to_string());
            args.push(adapter.to_string_lossy().to_string());
        }
        if let Some(bits) = recipe.kv_bits {
            args.push("--kv-bits".to_string());
            args.push(bits.to_string());
        }
        if let Some(gs) = recipe.kv_group_size {
            args.push("--kv-group-size".to_string());
            args.push(gs.to_string());
        }
        if let Some(max_kv) = recipe.max_kv_size {
            args.push("--max-kv-size".to_string());
            args.push(max_kv.to_string());
        }
        args.extend(recipe.extra_args.clone());

        let t_start = Instant::now();
        let mut child = Command::new(&bin)
            .args(&args)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("Failed to spawn MLX server `{}`", bin.display()))?;

        let client = loopback_http_client(5)?;
        let models_url = format!("{}/v1/models", base_url);
        let deadline = Instant::now() + Duration::from_secs(180);
        loop {
            if let Some(st) = child.try_wait()? {
                return Err(anyhow!("mlx_lm.server exited prematurely: {}", st));
            }
            if let Ok(resp) = client.get(&models_url).send().await {
                if resp.status().is_success() {
                    break;
                }
            }
            if Instant::now() >= deadline {
                let _ = child.kill().await;
                return Err(anyhow!("Timed out waiting for mlx_lm.server at {}", models_url));
            }
            tokio::time::sleep(Duration::from_millis(300)).await;
        }

        Ok(Self {
            child: Some(child),
            base_url,
            model_name,
            startup_load_ms: Some(t_start.elapsed().as_secs_f64() * 1000.0),
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn startup_load_ms(&self) -> Option<f64> {
        self.startup_load_ms
    }

    pub async fn shutdown(&mut self) -> Result<()> {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill().await;
            let _ = c.wait().await;
        }
        Ok(())
    }
}

impl Drop for MlxSession {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.start_kill();
        }
    }
}
