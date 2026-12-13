use crate::{
    configure_process_group, format_stderr_tail, pick_ephemeral_port, shared_loopback_client,
    spawn_stderr_ring, start_kill_process_group, terminate_child_process_group,
};
use anyhow::{anyhow, Context, Result};
use bench_core::VllmRecipe;
use std::collections::VecDeque;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::process::{Child, Command};

/// P1 vLLM inference session (connect to running vLLM server or spawn `vllm serve`).
pub struct VllmSession {
    child: Option<Child>,
    base_url: String,
    model_name: String,
    startup_load_ms: Option<f64>,
    stderr_lines: Arc<Mutex<VecDeque<String>>>,
}

impl VllmSession {
    pub async fn start(recipe: &VllmRecipe, model_label: &str) -> Result<Self> {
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
                    .with_context(|| format!("Cannot reach vLLM server at {}", base_url))?;
                if !resp.status().is_success() {
                    return Err(anyhow!("vLLM health check failed: HTTP {}", resp.status()));
                }
                tracing::info!("Connected to existing vLLM server at {}", base_url);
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
            .binary_path
            .clone()
            .unwrap_or_else(|| std::path::PathBuf::from("vllm"));
        let port = if recipe.port == 0 {
            pick_ephemeral_port()?
        } else {
            recipe.port
        };
        let base_url = format!("http://127.0.0.1:{}", port);

        let mut args = vec![
            "serve".to_string(),
            model_name.clone(),
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            port.to_string(),
            "--tensor-parallel-size".to_string(),
            recipe.tensor_parallel_size.to_string(),
            "--gpu-memory-utilization".to_string(),
            format!("{:.2}", recipe.gpu_memory_utilization),
        ];
        if let Some(max_len) = recipe.max_model_len {
            args.push("--max-model-len".to_string());
            args.push(max_len.to_string());
        }
        if let Some(q) = &recipe.quantization {
            if !q.trim().is_empty() {
                args.push("--quantization".to_string());
                args.push(q.clone());
            }
        }
        if let Some(kv) = &recipe.kv_cache_dtype {
            if !kv.trim().is_empty() {
                args.push("--kv-cache-dtype".to_string());
                args.push(kv.clone());
            }
        }
        if recipe.enable_prefix_caching {
            args.push("--enable-prefix-caching".to_string());
        }
        args.extend(recipe.extra_args.clone());

        tracing::info!("Spawning vLLM: {} {}", bin.display(), args.join(" "));
        let t_start = Instant::now();
        let mut cmd = Command::new(&bin);
        cmd.args(&args)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(gpu_cfg) = &recipe.gpu_config {
            for (k, v) in gpu_cfg.isolation_env(false) {
                cmd.env(k, v);
            }
        }
        configure_process_group(&mut cmd);

        let mut child = cmd.spawn().with_context(|| {
            format!(
                "Failed to launch vLLM (`{}`). Install vLLM or set vllm.base_url to an existing server.",
                bin.display()
            )
        })?;

        let stderr_lines = if let Some(stderr) = child.stderr.take() {
            spawn_stderr_ring(stderr, "vllm")
        } else {
            Arc::new(Mutex::new(VecDeque::new()))
        };

        let client = shared_loopback_client()?;
        let health_url = format!("{}/health", base_url);
        let deadline = Instant::now() + Duration::from_secs(300);
        loop {
            if let Some(st) = child.try_wait()? {
                let tail = format_stderr_tail(&stderr_lines);
                return Err(anyhow!(
                    "vLLM process exited prematurely ({}).\nStderr tail:\n{}",
                    st,
                    tail
                ));
            }
            if let Ok(resp) = client
                .get(&health_url)
                .timeout(Duration::from_secs(5))
                .send()
                .await
            {
                if resp.status().is_success() {
                    break;
                }
            }
            if Instant::now() >= deadline {
                terminate_child_process_group(&mut child, "vllm").await;
                let tail = format_stderr_tail(&stderr_lines);
                return Err(anyhow!(
                    "Timed out waiting for vLLM /health at {}.\nStderr tail:\n{}",
                    health_url,
                    tail
                ));
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }

        let startup_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        tracing::info!("vLLM ready on {} in {:.0} ms", base_url, startup_ms);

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
            terminate_child_process_group(&mut c, "vllm").await;
        }
        Ok(())
    }
}

impl Drop for VllmSession {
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
    async fn test_vllm_spawn_lifecycle_and_premature_exit() {
        let tmp = std::env::temp_dir().join(format!("llm_bench_vllm_{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let mock_vllm_tmp = tmp.join("mock_vllm.py.tmp");
        let mock_vllm = tmp.join("mock_vllm.py");
        std::fs::write(
            &mock_vllm_tmp,
            r#"#!/usr/bin/env python3
import sys, http.server
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'ok')
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
"#,
        )
        .unwrap();
        std::fs::set_permissions(&mock_vllm_tmp, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::rename(&mock_vllm_tmp, &mock_vllm).unwrap();

        let recipe = VllmRecipe {
            base_url: None,
            binary_path: Some(mock_vllm),
            model: "Qwen/Qwen2.5-0.5B".into(),
            tensor_parallel_size: 1,
            gpu_memory_utilization: 0.85,
            max_model_len: Some(4096),
            quantization: Some("awq".into()),
            kv_cache_dtype: Some("fp8".into()),
            enable_prefix_caching: true,
            extra_args: vec!["--disable-log-requests".into()],
            port: 0,
            gpu_config: None,
        };
        let mut sess = VllmSession::start(&recipe, "fallback").await.unwrap();
        assert!(sess.base_url().starts_with("http://127.0.0.1:"));
        assert_eq!(sess.model_name(), "Qwen/Qwen2.5-0.5B");
        assert!(sess.startup_load_ms().is_some());
        sess.shutdown().await.unwrap();

        let crash = tmp.join("crash.sh");
        std::fs::write(&crash, "#!/bin/sh\nexit 2\n").unwrap();
        std::fs::set_permissions(&crash, std::fs::Permissions::from_mode(0o755)).unwrap();
        let bad = VllmRecipe {
            binary_path: Some(crash),
            ..Default::default()
        };
        assert!(VllmSession::start(&bad, "m").await.is_err());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}

