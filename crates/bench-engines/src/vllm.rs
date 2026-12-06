use crate::{loopback_http_client, pick_ephemeral_port};
use anyhow::{anyhow, Context, Result};
use bench_core::VllmRecipe;
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::process::{Child, Command};

/// P1 vLLM inference session (connect to running vLLM server or spawn `vllm serve`).
pub struct VllmSession {
    child: Option<Child>,
    base_url: String,
    model_name: String,
    startup_load_ms: Option<f64>,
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
                let client = loopback_http_client(10)?;
                let resp = client
                    .get(format!("{}/v1/models", base_url))
                    .send()
                    .await
                    .with_context(|| format!("Cannot reach vLLM server at {}", base_url))?;
                if !resp.status().is_success() {
                    return Err(anyhow!("vLLM health check failed: HTTP {}", resp.status()));
                }
                return Ok(Self {
                    child: None,
                    base_url,
                    model_name,
                    startup_load_ms: None,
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

        let t_start = Instant::now();
        let mut child = Command::new(&bin)
            .args(&args)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| {
                format!(
                    "Failed to launch vLLM (`{}`). Install vLLM or set vllm.base_url to an existing server.",
                    bin.display()
                )
            })?;

        let client = loopback_http_client(5)?;
        let health_url = format!("{}/health", base_url);
        let deadline = Instant::now() + Duration::from_secs(300);
        loop {
            if let Some(st) = child.try_wait()? {
                return Err(anyhow!("vLLM process exited prematurely: {}", st));
            }
            if let Ok(resp) = client.get(&health_url).send().await {
                if resp.status().is_success() {
                    break;
                }
            }
            if Instant::now() >= deadline {
                let _ = child.kill().await;
                return Err(anyhow!("Timed out waiting for vLLM /health at {}", health_url));
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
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

impl Drop for VllmSession {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.start_kill();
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

