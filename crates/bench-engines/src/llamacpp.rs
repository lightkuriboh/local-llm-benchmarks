use crate::ollama::resolve_ollama_gguf_blob;
use crate::{loopback_http_client, pick_ephemeral_port};
use anyhow::{anyhow, Context, Result};
use bench_core::LlamaCppRecipe;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};

pub struct LlamaCppSession {
    child: Option<Child>,
    base_url: String,
    model_name: String,
    startup_load_ms: f64,
}

impl LlamaCppSession {
    pub async fn start(recipe: &LlamaCppRecipe, model_label: &str) -> Result<Self> {
        let binary = find_llama_server_binary(recipe.binary_path.as_deref()).ok_or_else(|| {
            anyhow!(
                "Could not find `llama-server` binary. Set recipe.binary_path, LLAMA_CPP_HOME, \
                 or add llama-server to PATH."
            )
        })?;

        let model_path = resolve_model_path(&recipe.model_source)?;
        let port = if recipe.port == 0 {
            pick_ephemeral_port()?
        } else {
            recipe.port
        };
        let base_url = format!("http://127.0.0.1:{}", port);

        let args = build_llama_server_args(recipe, &model_path, port);
        tracing::info!(
            "Spawning llama-server: {} {}",
            binary.display(),
            args.join(" ")
        );

        let mut cmd = Command::new(&binary);
        cmd.args(&args)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        // Preserve & augment LD_LIBRARY_PATH on Linux so libggml-cuda.so / libllama.so always load
        #[cfg(target_os = "linux")]
        if let Some(bin_dir) = binary.parent() {
            let existing = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
            let combined = if existing.is_empty() {
                bin_dir.display().to_string()
            } else {
                format!("{}:{}", bin_dir.display(), existing)
            };
            cmd.env("LD_LIBRARY_PATH", combined);
        }

        let t_start = Instant::now();
        let mut child = cmd
            .spawn()
            .with_context(|| format!("Failed to spawn llama-server at {}", binary.display()))?;

        // Drain stderr asynchronously into a bounded ring buffer so the child never blocks on pipe fill
        let stderr_lines = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        if let Some(stderr) = child.stderr.take() {
            let buf_ref = std::sync::Arc::clone(&stderr_lines);
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let mut guard = buf_ref.lock().unwrap();
                    if guard.len() >= 80 {
                        guard.remove(0);
                    }
                    guard.push(line);
                }
            });
        }

        // Poll /health until HTTP 200 (or process crash / 120s timeout)
        let client = loopback_http_client(5)?;
        let health_url = format!("{}/health", base_url);
        let deadline = Instant::now() + Duration::from_secs(120);

        loop {
            if let Some(status) = child.try_wait()? {
                let tail = stderr_lines.lock().unwrap().join("\n");
                return Err(anyhow!(
                    "llama-server exited prematurely ({}) while loading {}.\nStderr tail:\n{}",
                    status,
                    model_path.display(),
                    tail
                ));
            }

            if let Ok(resp) = client.get(&health_url).send().await {
                if resp.status().is_success() {
                    break;
                }
            }

            if Instant::now() >= deadline {
                let _ = child.kill().await;
                let tail = stderr_lines.lock().unwrap().join("\n");
                return Err(anyhow!(
                    "Timed out waiting for llama-server /health at {}.\nStderr tail:\n{}",
                    health_url,
                    tail
                ));
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }

        let startup_load_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        tracing::info!(
            "llama-server ready on {} in {:.0} ms",
            base_url,
            startup_load_ms
        );

        Ok(Self {
            child: Some(child),
            base_url,
            model_name: model_label.to_string(),
            startup_load_ms,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn startup_load_ms(&self) -> f64 {
        self.startup_load_ms
    }

    pub async fn shutdown(&mut self) -> Result<()> {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
        Ok(())
    }
}

impl Drop for LlamaCppSession {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.start_kill();
        }
    }
}

pub fn build_llama_server_args(
    recipe: &LlamaCppRecipe,
    model_path: &Path,
    port: u16,
) -> Vec<String> {
    let mut args = vec![
        "-m".to_string(),
        model_path.to_string_lossy().to_string(),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port.to_string(),
        "-ngl".to_string(),
        recipe.n_gpu_layers.to_string(),
        "-c".to_string(),
        recipe.ctx_size.to_string(),
        "-b".to_string(),
        recipe.batch_size.to_string(),
        "-ub".to_string(),
        recipe.ubatch_size.to_string(),
        "-fa".to_string(),
        recipe.flash_attn.clone(),
        "--metrics".to_string(),
        "--slots".to_string(),
    ];

    if let Some(ctk) = &recipe.cache_type_k {
        if !ctk.trim().is_empty() {
            args.push("-ctk".to_string());
            args.push(ctk.clone());
        }
    }
    if let Some(ctv) = &recipe.cache_type_v {
        if !ctv.trim().is_empty() {
            args.push("-ctv".to_string());
            args.push(ctv.clone());
        }
    }
    if let Some(sm) = &recipe.split_mode {
        if !sm.trim().is_empty() {
            args.push("--split-mode".to_string());
            args.push(sm.clone());
        }
    }
    if let Some(ts) = &recipe.tensor_split {
        if !ts.trim().is_empty() {
            args.push("-ts".to_string());
            args.push(ts.clone());
        }
    }
    if let Some(t) = recipe.threads {
        args.push("-t".to_string());
        args.push(t.to_string());
    }
    if let Some(tb) = recipe.threads_batch {
        args.push("-tb".to_string());
        args.push(tb.to_string());
    }
    if let Some(lm) = &recipe.load_mode {
        if !lm.trim().is_empty() {
            args.push("--load-mode".to_string());
            args.push(lm.clone());
        }
    }
    if recipe.jinja {
        args.push("--jinja".to_string());
    } else {
        args.push("--no-jinja".to_string());
    }
    if recipe.no_warmup {
        args.push("--no-warmup".to_string());
    }
    if let Some(draft) = &recipe.spec_draft_model {
        args.push("-md".to_string());
        args.push(draft.to_string_lossy().to_string());
    }
    for extra in &recipe.extra_args {
        if !extra.trim().is_empty() {
            args.push(extra.clone());
        }
    }
    args
}

pub fn resolve_model_path(source: &str) -> Result<PathBuf> {
    let trimmed = source.trim();
    if trimmed.is_empty() {
        return Err(anyhow!(
            "llama.cpp recipe model_source is empty (provide a .gguf path or ollama://<model:tag>)"
        ));
    }
    if trimmed.starts_with("ollama://") {
        return resolve_ollama_gguf_blob(trimmed).ok_or_else(|| {
            anyhow!(
                "Could not resolve Ollama GGUF blob for '{}'. Verify the model is pulled in Ollama.",
                trimmed
            )
        });
    }
    let path = PathBuf::from(trimmed);
    if path.exists() {
        return Ok(path);
    }
    // Convenience fallback: try resolving bare Ollama tag if path didn't exist directly
    if let Some(blob) = resolve_ollama_gguf_blob(trimmed) {
        return Ok(blob);
    }
    Err(anyhow!("GGUF model file not found: {}", trimmed))
}

pub fn find_llama_server_binary(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.exists() {
            return Some(p.to_path_buf());
        }
    }

    let exe_name = if cfg!(target_os = "windows") {
        "llama-server.exe"
    } else {
        "llama-server"
    };

    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let cand = dir.join(exe_name);
            if cand.exists() {
                return Some(cand);
            }
        }
    }

    let mut extra_dirs = Vec::new();
    for env_var in ["LLAMA_CPP_HOME", "LLAMA_CPP_ROOT"] {
        if let Ok(root) = std::env::var(env_var) {
            let r = PathBuf::from(root);
            extra_dirs.push(r.join("bin"));
            extra_dirs.push(r.join("build/bin"));
            extra_dirs.push(r);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let h = PathBuf::from(home);
        extra_dirs.push(h.join(".llama.cpp/bin"));
        extra_dirs.push(h.join(".llama.cpp/build/bin"));
    }
    extra_dirs.push(PathBuf::from("/opt/homebrew/bin"));
    extra_dirs.push(PathBuf::from("/usr/local/bin"));

    for dir in extra_dirs {
        let cand = dir.join(exe_name);
        if cand.exists() {
            return Some(cand);
        }
    }
    None
}
