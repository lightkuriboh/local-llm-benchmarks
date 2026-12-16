use crate::ollama::{resolve_ollama_gguf_blob, resolve_ollama_mmproj_blob};
use crate::{
    configure_process_group, format_stderr_tail, pick_ephemeral_port, shared_loopback_client,
    spawn_stderr_ring, start_kill_process_group, terminate_child_process_group,
};
use anyhow::{anyhow, Context, Result};
use bench_core::LlamaCppRecipe;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::process::{Child, Command};

pub struct LlamaCppSession {
    child: Option<Child>,
    base_url: String,
    model_name: String,
    startup_load_ms: f64,
    stderr_lines: Arc<Mutex<VecDeque<String>>>,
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
        let mut effective_recipe = recipe.clone();
        if effective_recipe.mmproj_path.is_none() {
            if let Some(mmproj) = resolve_ollama_mmproj_blob(&recipe.model_source) {
                tracing::info!(
                    "Auto-resolved Ollama vision projector (--mmproj) for '{}'",
                    recipe.model_source
                );
                effective_recipe.mmproj_path = Some(mmproj);
            }
        }
        let port = if effective_recipe.port == 0 {
            pick_ephemeral_port()?
        } else {
            effective_recipe.port
        };
        let base_url = format!("http://127.0.0.1:{}", port);

        let args = build_llama_server_args(&effective_recipe, &model_path, port);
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
        if let Some(gpu_cfg) = &recipe.gpu_config {
            for (k, v) in gpu_cfg.isolation_env(false) {
                cmd.env(k, v);
            }
        }
        configure_process_group(&mut cmd);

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
        // and mid-run crashes retain diagnostic stderr context.
        let stderr_lines = if let Some(stderr) = child.stderr.take() {
            spawn_stderr_ring(stderr, "llama-server")
        } else {
            Arc::new(Mutex::new(VecDeque::new()))
        };

        // Poll /health until HTTP 200 (or process crash / 480s timeout for large cold/external-HDD models)
        let client = shared_loopback_client()?;
        let health_url = format!("{}/health", base_url);
        let deadline = Instant::now() + Duration::from_secs(480);

        loop {
            if let Some(status) = child.try_wait()? {
                let tail = format_stderr_tail(&stderr_lines);
                return Err(anyhow!(
                    "llama-server exited prematurely ({}) while loading {}.\nStderr tail:\n{}",
                    status,
                    model_path.display(),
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
                terminate_child_process_group(&mut child, "llama-server").await;
                let tail = format_stderr_tail(&stderr_lines);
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
            stderr_lines,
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

    pub fn stderr_tail(&self) -> String {
        format_stderr_tail(&self.stderr_lines)
    }

    pub async fn shutdown(&mut self) -> Result<()> {
        if let Some(mut child) = self.child.take() {
            terminate_child_process_group(&mut child, "llama-server").await;
        }
        Ok(())
    }
}

impl Drop for LlamaCppSession {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            start_kill_process_group(&mut child);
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
    if let Some(mg) = recipe.main_gpu {
        args.push("--main-gpu".to_string());
        args.push(mg.to_string());
    }
    if let Some(mmproj) = &recipe.mmproj_path {
        args.push("--mmproj".to_string());
        args.push(mmproj.to_string_lossy().to_string());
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
    if path.is_file() {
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
        if p.is_file() {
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
            if cand.is_file() {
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
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_llama_server_args_all_options() {
        let recipe = LlamaCppRecipe {
            binary_path: None,
            model_source: "/models/test.gguf".into(),
            n_gpu_layers: 40,
            ctx_size: 8192,
            batch_size: 1024,
            ubatch_size: 256,
            flash_attn: "on".into(),
            cache_type_k: Some("q8_0".into()),
            cache_type_v: Some("q4_0".into()),
            split_mode: Some("layer".into()),
            tensor_split: Some("0.4,0.6".into()),
            threads: Some(8),
            threads_batch: Some(12),
            load_mode: Some("mmap".into()),
            jinja: false,
            no_warmup: false,
            spec_draft_model: Some(PathBuf::from("/models/draft.gguf")),
            mmproj_path: Some(PathBuf::from("/models/mmproj.gguf")),
            main_gpu: Some(1),
            extra_args: vec!["--mlock".into(), "".into()],
            port: 9001,
            gpu_config: None,
        };
        let args = build_llama_server_args(&recipe, Path::new("/models/test.gguf"), 9001);
        let joined = args.join(" ");
        assert!(joined.contains("-m /models/test.gguf"));
        assert!(joined.contains("--port 9001"));
        assert!(joined.contains("-ngl 40"));
        assert!(joined.contains("-c 8192"));
        assert!(joined.contains("-ctk q8_0"));
        assert!(joined.contains("-ctv q4_0"));
        assert!(joined.contains("--main-gpu 1"));
        assert!(joined.contains("--mmproj /models/mmproj.gguf"));
        assert!(joined.contains("--split-mode layer"));
        assert!(joined.contains("-ts 0.4,0.6"));
        assert!(joined.contains("-t 8"));
        assert!(joined.contains("-tb 12"));
        assert!(joined.contains("--load-mode mmap"));
        assert!(joined.contains("--no-jinja"));
        assert!(!joined.contains("--no-warmup"));
        assert!(joined.contains("-md /models/draft.gguf"));
        assert!(joined.contains("--mlock"));
    }

    #[test]
    fn test_resolve_model_path_and_find_binary() {
        assert!(resolve_model_path("").is_err());
        assert!(resolve_model_path("/nonexistent/path/model.gguf").is_err());
        assert!(resolve_model_path("ollama://nonexistent_model_xyz:latest").is_err());

        let tmp = std::env::temp_dir().join(format!("llm_bench_gguf_{}.gguf", std::process::id()));
        std::fs::write(&tmp, b"GGUF").unwrap();
        assert_eq!(resolve_model_path(&tmp.to_string_lossy()).unwrap(), tmp);
        assert_eq!(find_llama_server_binary(Some(&tmp)).unwrap(), tmp);
        let _ = std::fs::remove_file(&tmp);
    }

    #[tokio::test]
    async fn test_llama_cpp_session_lifecycle_and_premature_exit() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = std::env::temp_dir().join(format!("llm_bench_ls_{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let gguf = tmp.join("dummy.gguf");
        std::fs::write(&gguf, b"GGUF").unwrap();

        // 1. Mock llama-server script serving /health and /v1/chat/completions
        let server_py_tmp = tmp.join("mock_llama_server.py.tmp");
        let server_py = tmp.join("mock_llama_server.py");
        std::fs::write(
            &server_py_tmp,
            r#"#!/usr/bin/env python3
import sys, http.server
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"status":"ok"}')
    def do_POST(self):
        l = int(self.headers.get("Content-Length", 0)); self.rfile.read(l)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(b'data: {"choices":[{"delta":{"content":"llama-ok"},"finish_reason":"stop"}]}\n\ndata: {"choices":[],"timings":{"prompt_n":10,"cache_n":0,"prompt_ms":5.0,"predicted_n":2,"predicted_ms":10.0}}\n\ndata: [DONE]\n\n')
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
"#,
        )
        .unwrap();
        std::fs::set_permissions(&server_py_tmp, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::rename(&server_py_tmp, &server_py).unwrap();

        let recipe = LlamaCppRecipe {
            binary_path: Some(server_py.clone()),
            model_source: gguf.to_string_lossy().to_string(),
            port: 0,
            ..Default::default()
        };
        let mut sess = LlamaCppSession::start(&recipe, "dummy-model").await.unwrap();
        assert!(sess.base_url().starts_with("http://127.0.0.1:"));
        assert_eq!(sess.model_name(), "dummy-model");
        assert!(sess.startup_load_ms() >= 0.0);

        // Exercise ActiveEngineSession::LlamaCpp end-to-end
        let target = bench_core::ModelTarget::llamacpp("dummy-model", "cfg", recipe.clone());
        let active = crate::ActiveEngineSession::prepare(&target).await.unwrap();
        assert_eq!(active.api_style(), crate::ApiStyle::OpenAiCompatible);
        assert!(active.startup_load_ms().is_some());
        let out = active
            .stream_chat(
                &[crate::ChatMessage {
                    role: "user".into(),
                    content: "hi".into(),
                    tool_call_id: None,
                    tool_calls: None,
                    images: Vec::new(),
                }],
                &bench_core::SamplingParams::default(),
                &[],
                None,
                |_| {},
            )
            .await
            .unwrap();
        assert_eq!(out.content, "llama-ok");
        active.teardown().await.unwrap();
        sess.shutdown().await.unwrap();

        // 2. Premature exit error path
        let crash_sh = tmp.join("crash.sh");
        std::fs::write(&crash_sh, "#!/bin/sh\necho 'fatal oom' >&2\nexit 1\n").unwrap();
        std::fs::set_permissions(&crash_sh, std::fs::Permissions::from_mode(0o755)).unwrap();
        let bad_recipe = LlamaCppRecipe {
            binary_path: Some(crash_sh),
            model_source: gguf.to_string_lossy().to_string(),
            ..Default::default()
        };
        let err = LlamaCppSession::start(&bad_recipe, "crash").await.err().unwrap();
        assert!(err.to_string().contains("exited prematurely"));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}

