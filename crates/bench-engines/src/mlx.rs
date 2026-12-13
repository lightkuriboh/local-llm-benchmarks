use crate::{
    configure_process_group, format_stderr_tail, pick_ephemeral_port, shared_loopback_client,
    spawn_stderr_ring, start_kill_process_group, terminate_child_process_group,
};
use anyhow::{anyhow, Context, Result};
use bench_core::MlxRecipe;
use std::collections::VecDeque;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::process::{Child, Command};

/// P1 macOS-only MLX (`mlx_lm.server`) session scaffold.
/// Full Apple Silicon Unified Memory telemetry integration is tracked in docs/PLATFORM_MACOS.md.
pub struct MlxSession {
    child: Option<Child>,
    base_url: String,
    model_name: String,
    startup_load_ms: Option<f64>,
    stderr_lines: Arc<Mutex<VecDeque<String>>>,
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
                let base_url = existing_url.trim_end_matches('/').to_string();
                let client = shared_loopback_client()?;
                let resp = client
                    .get(format!("{}/v1/models", base_url))
                    .timeout(Duration::from_secs(10))
                    .send()
                    .await
                    .with_context(|| format!("Cannot reach MLX server at {}", base_url))?;
                if !resp.status().is_success() {
                    return Err(anyhow!("MLX health check failed: HTTP {}", resp.status()));
                }
                tracing::info!("Connected to existing MLX server at {}", base_url);
                return Ok(Self {
                    child: None,
                    base_url,
                    model_name,
                    startup_load_ms: None,
                    stderr_lines: Arc::new(Mutex::new(VecDeque::new())),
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

        tracing::info!("Spawning MLX server: {} {}", bin.display(), args.join(" "));
        let t_start = Instant::now();
        let mut cmd = Command::new(&bin);
        cmd.args(&args)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        configure_process_group(&mut cmd);

        let mut child = cmd
            .spawn()
            .with_context(|| format!("Failed to spawn MLX server `{}`", bin.display()))?;

        let stderr_lines = if let Some(stderr) = child.stderr.take() {
            spawn_stderr_ring(stderr, "mlx")
        } else {
            Arc::new(Mutex::new(VecDeque::new()))
        };

        let client = shared_loopback_client()?;
        let models_url = format!("{}/v1/models", base_url);
        let deadline = Instant::now() + Duration::from_secs(180);
        loop {
            if let Some(st) = child.try_wait()? {
                let tail = format_stderr_tail(&stderr_lines);
                return Err(anyhow!(
                    "mlx_lm.server exited prematurely ({}).\nStderr tail:\n{}",
                    st,
                    tail
                ));
            }
            if let Ok(resp) = client
                .get(&models_url)
                .timeout(Duration::from_secs(5))
                .send()
                .await
            {
                if resp.status().is_success() {
                    break;
                }
            }
            if Instant::now() >= deadline {
                terminate_child_process_group(&mut child, "mlx").await;
                let tail = format_stderr_tail(&stderr_lines);
                return Err(anyhow!(
                    "Timed out waiting for mlx_lm.server at {}.\nStderr tail:\n{}",
                    models_url,
                    tail
                ));
            }
            tokio::time::sleep(Duration::from_millis(300)).await;
        }

        let startup_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        tracing::info!("MLX server ready on {} in {:.0} ms", base_url, startup_ms);

        Ok(Self {
            child: Some(child),
            base_url,
            model_name,
            startup_load_ms: Some(startup_ms),
            stderr_lines,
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

    pub fn stderr_tail(&self) -> String {
        format_stderr_tail(&self.stderr_lines)
    }

    pub async fn shutdown(&mut self) -> Result<()> {
        if let Some(mut c) = self.child.take() {
            terminate_child_process_group(&mut c, "mlx").await;
        }
        Ok(())
    }
}

impl Drop for MlxSession {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            start_kill_process_group(&mut c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[tokio::test]
    async fn test_mlx_spawn_lifecycle_and_premature_exit() {
        let tmp = std::env::temp_dir().join(format!("llm_bench_mlx_{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let mock_mlx_tmp = tmp.join("mock_mlx.py.tmp");
        let mock_mlx = tmp.join("mock_mlx.py");
        std::fs::write(
            &mock_mlx_tmp,
            r#"#!/usr/bin/env python3
import sys, http.server
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"data":[]}')
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
"#,
        )
        .unwrap();
        std::fs::set_permissions(&mock_mlx_tmp, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::rename(&mock_mlx_tmp, &mock_mlx).unwrap();

        let recipe = MlxRecipe {
            base_url: None,
            python_or_binary: Some(mock_mlx),
            model: "mlx-community/Qwen2.5-0.5B".into(),
            adapter_path: Some(tmp.join("adapter")),
            kv_bits: Some(8),
            kv_group_size: Some(64),
            max_kv_size: Some(4096),
            extra_args: vec!["--trust-remote-code".into()],
            port: 0,
        };
        let mut sess = MlxSession::start(&recipe, "fallback").await.unwrap();
        assert!(sess.base_url().starts_with("http://127.0.0.1:"));
        assert_eq!(sess.model_name(), "mlx-community/Qwen2.5-0.5B");
        assert!(sess.startup_load_ms().is_some());
        sess.shutdown().await.unwrap();

        let crash = tmp.join("crash.sh");
        std::fs::write(&crash, "#!/bin/sh\nexit 1\n").unwrap();
        std::fs::set_permissions(&crash, std::fs::Permissions::from_mode(0o755)).unwrap();
        let bad = MlxRecipe {
            python_or_binary: Some(crash),
            ..Default::default()
        };
        assert!(MlxSession::start(&bad, "m").await.is_err());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}

