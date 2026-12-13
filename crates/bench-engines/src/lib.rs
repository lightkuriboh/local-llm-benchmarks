pub mod llamacpp;
pub mod mlx;
pub mod ollama;
pub mod openai;
pub mod vllm;

use anyhow::{bail, Result};
use bench_core::{EngineRecipe, ModelTarget, RawTurnCapture, SamplingParams};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::VecDeque;
use std::net::TcpListener;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, ChildStderr, Command};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApiStyle {
    Ollama,
    OpenAiCompatible,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallRequest>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallRequest {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionOutput {
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCallRequest>,
    pub turn: RawTurnCapture,
}

static SHARED_LOOPBACK_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();

/// Return a shared, keep-alive pooled HTTP client that bypasses proxies for loopback servers.
/// Callers should attach per-request `.timeout(Duration::from_secs(...))` as needed.
pub fn shared_loopback_client() -> Result<reqwest::Client> {
    if let Some(c) = SHARED_LOOPBACK_CLIENT.get() {
        return Ok(c.clone());
    }
    let client = reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_secs(10))
        .pool_idle_timeout(Duration::from_secs(90))
        .build()?;
    let _ = SHARED_LOOPBACK_CLIENT.set(client.clone());
    Ok(client)
}

/// Build an HTTP client that bypasses environment proxies for loopback local inference servers.
pub fn loopback_http_client(timeout_secs: u64) -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(timeout_secs))
        .build()?)
}

/// Put a spawned server child in its own Unix process group so shutdown cleanly tears down
/// multi-process workers (e.g. vLLM CUDA/multiproc workers) without leaking VRAM.
pub(crate) fn configure_process_group(cmd: &mut Command) {
    #[cfg(unix)]
    unsafe {
        cmd.pre_exec(|| {
            if libc::setpgid(0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    #[cfg(not(unix))]
    let _ = cmd;
}

/// Gracefully terminate a child and its entire process group (SIGTERM -> short grace -> SIGKILL).
pub(crate) async fn terminate_child_process_group(child: &mut Child, label: &str) {
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        let pgid = -(pid as libc::pid_t);
        unsafe {
            libc::kill(pgid, libc::SIGTERM);
        }
        if tokio::time::timeout(Duration::from_millis(1500), child.wait())
            .await
            .is_ok()
        {
            return;
        }
        tracing::debug!(
            "{} (pgid {}) did not exit on SIGTERM; escalating to SIGKILL",
            label,
            pid
        );
        unsafe {
            libc::kill(pgid, libc::SIGKILL);
        }
    }
    #[cfg(not(unix))]
    let _ = label;

    let _ = child.kill().await;
    let _ = child.wait().await;
}

/// Best-effort synchronous process-group kill used inside `Drop`.
pub(crate) fn start_kill_process_group(child: &mut Child) {
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        let pgid = -(pid as libc::pid_t);
        unsafe {
            libc::kill(pgid, libc::SIGKILL);
        }
    }
    let _ = child.start_kill();
}

/// Drain child stderr asynchronously into a bounded 80-line ring buffer while emitting `tracing::debug!`.
pub(crate) fn spawn_stderr_ring(
    stderr: ChildStderr,
    label: &'static str,
) -> Arc<Mutex<VecDeque<String>>> {
    let ring = Arc::new(Mutex::new(VecDeque::<String>::with_capacity(80)));
    let ring_bg = Arc::clone(&ring);
    tokio::spawn(async move {
        let mut lines = BufReader::new(stderr).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            tracing::debug!(engine = label, "stderr: {}", line);
            let mut guard = ring_bg.lock().unwrap_or_else(|e| e.into_inner());
            if guard.len() >= 80 {
                guard.pop_front();
            }
            guard.push_back(line);
        }
    });
    ring
}

pub(crate) fn format_stderr_tail(ring: &Arc<Mutex<VecDeque<String>>>) -> String {
    let guard = ring.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = String::new();
    for (i, line) in guard.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        out.push_str(line);
    }
    out
}

/// Reserve an unused ephemeral TCP port on 127.0.0.1.
pub fn pick_ephemeral_port() -> Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

/// Active prepared engine session for a single `ModelTarget`.
/// Guarantees deterministic sequential teardown (process kill / Ollama VRAM flush).
pub enum ActiveEngineSession {
    Ollama {
        base_url: String,
        model_id: String,
        recipe: bench_core::OllamaRecipe,
    },
    LlamaCpp(llamacpp::LlamaCppSession),
    Vllm(vllm::VllmSession),
    Mlx(mlx::MlxSession),
}

impl ActiveEngineSession {
    pub async fn prepare(target: &ModelTarget) -> Result<Self> {
        match &target.recipe {
            EngineRecipe::Ollama(recipe) => {
                ollama::check_ollama_health(&recipe.base_url).await?;
                Ok(Self::Ollama {
                    base_url: recipe.base_url.trim_end_matches('/').to_string(),
                    model_id: target.model_id.clone(),
                    recipe: recipe.clone(),
                })
            }
            EngineRecipe::LlamaCpp(recipe) => {
                let session = llamacpp::LlamaCppSession::start(recipe, &target.model_id).await?;
                Ok(Self::LlamaCpp(session))
            }
            EngineRecipe::Vllm(recipe) => {
                let session = vllm::VllmSession::start(recipe, &target.model_id).await?;
                Ok(Self::Vllm(session))
            }
            EngineRecipe::Mlx(recipe) => {
                if !cfg!(target_os = "macos") {
                    bail!(
                        "MLX engine is supported on macOS (Apple Silicon) only (P1). \
                         See docs/PLATFORM_MACOS.md for details."
                    );
                }
                let session = mlx::MlxSession::start(recipe, &target.model_id).await?;
                Ok(Self::Mlx(session))
            }
        }
    }

    pub fn base_url(&self) -> &str {
        match self {
            Self::Ollama { base_url, .. } => base_url,
            Self::LlamaCpp(s) => s.base_url(),
            Self::Vllm(s) => s.base_url(),
            Self::Mlx(s) => s.base_url(),
        }
    }

    pub fn api_style(&self) -> ApiStyle {
        match self {
            Self::Ollama { .. } => ApiStyle::Ollama,
            Self::LlamaCpp(_) | Self::Vllm(_) | Self::Mlx(_) => ApiStyle::OpenAiCompatible,
        }
    }

    pub fn model_name(&self) -> &str {
        match self {
            Self::Ollama { model_id, .. } => model_id,
            Self::LlamaCpp(s) => s.model_name(),
            Self::Vllm(s) => s.model_name(),
            Self::Mlx(s) => s.model_name(),
        }
    }

    /// Measured startup/load time if the engine spawned a dedicated server (llama.cpp / vLLM / MLX).
    pub fn startup_load_ms(&self) -> Option<f64> {
        match self {
            Self::Ollama { .. } => None,
            Self::LlamaCpp(s) => Some(s.startup_load_ms()),
            Self::Vllm(s) => s.startup_load_ms(),
            Self::Mlx(s) => s.startup_load_ms(),
        }
    }

    /// Execute a single direct streaming chat request against this prepared engine.
    pub async fn stream_chat<F>(
        &self,
        messages: &[ChatMessage],
        sampling: &SamplingParams,
        tools: &[Value],
        max_tokens_override: Option<u32>,
        on_delta: F,
    ) -> Result<ChatCompletionOutput>
    where
        F: FnMut(&str) + Send,
    {
        match self {
            Self::Ollama {
                base_url,
                model_id,
                recipe,
            } => {
                ollama::stream_ollama_chat(
                    base_url,
                    model_id,
                    recipe,
                    messages,
                    sampling,
                    tools,
                    max_tokens_override,
                    on_delta,
                )
                .await
            }
            Self::LlamaCpp(s) => {
                openai::stream_openai_chat(
                    s.base_url(),
                    s.model_name(),
                    messages,
                    sampling,
                    tools,
                    max_tokens_override,
                    true,
                    on_delta,
                )
                .await
            }
            Self::Vllm(s) => {
                openai::stream_openai_chat(
                    s.base_url(),
                    s.model_name(),
                    messages,
                    sampling,
                    tools,
                    max_tokens_override,
                    false,
                    on_delta,
                )
                .await
            }
            Self::Mlx(s) => {
                openai::stream_openai_chat(
                    s.base_url(),
                    s.model_name(),
                    messages,
                    sampling,
                    tools,
                    max_tokens_override,
                    false,
                    on_delta,
                )
                .await
            }
        }
    }

    /// Cleanly release VRAM / stop server before moving to the next sequential model target.
    pub async fn teardown(self) -> Result<()> {
        match self {
            Self::Ollama {
                base_url,
                model_id,
                recipe,
            } => {
                if recipe.flush_after_model {
                    if let Err(e) = ollama::flush_ollama_model(&base_url, &model_id).await {
                        tracing::warn!("Failed flushing Ollama model '{}': {}", model_id, e);
                    }
                }
                Ok(())
            }
            Self::LlamaCpp(mut s) => s.shutdown().await,
            Self::Vllm(mut s) => s.shutdown().await,
            Self::Mlx(mut s) => s.shutdown().await,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::{get, post};
    use axum::Router;
    use bench_core::{MlxRecipe, OllamaRecipe, VllmRecipe};
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn test_active_session_ollama_vllm_and_mlx_guard() {
        // Mock server supporting both Ollama and OpenAI/vLLM endpoints
        let app = Router::new()
            .route("/api/version", get(|| async { r#"{"version":"0.40"}"# }))
            .route("/api/generate", post(|| async { r#"{"done":true}"# }))
            .route("/api/ps", get(|| async { r#"{"models":[]}"# }))
            .route(
                "/api/chat",
                post(|| async {
                    "{\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},\"done\":false}\n{\"done\":true,\"prompt_eval_count\":5,\"eval_count\":1,\"eval_duration\":10000000}\n"
                }),
            )
            .route("/v1/models", get(|| async { r#"{"data":[]}"# }))
            .route(
                "/v1/chat/completions",
                post(|| async {
                    (
                        [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                        "data: {\"choices\":[{\"delta\":{\"content\":\"vllm-ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2}}\n\ndata: [DONE]\n\n",
                    )
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // 1. Ollama ActiveEngineSession
        let mut t_ollama = ModelTarget::ollama("tiny", "cfg");
        t_ollama.recipe = EngineRecipe::Ollama(OllamaRecipe {
            base_url: base.clone(),
            ..Default::default()
        });
        let sess = ActiveEngineSession::prepare(&t_ollama).await.unwrap();
        assert_eq!(sess.api_style(), ApiStyle::Ollama);
        assert_eq!(sess.model_name(), "tiny");
        assert_eq!(sess.base_url(), base);
        assert_eq!(sess.startup_load_ms(), None);
        let out = sess
            .stream_chat(
                &[ChatMessage {
                    role: "user".into(),
                    content: "hi".into(),
                    tool_call_id: None,
                    tool_calls: None,
                }],
                &SamplingParams::default(),
                &[],
                None,
                |_| {},
            )
            .await
            .unwrap();
        assert_eq!(out.content, "ok");
        sess.teardown().await.unwrap();

        // 2. vLLM ActiveEngineSession via existing base_url
        let t_vllm = ModelTarget {
            id: "vllm:m:c".into(),
            config_name: "c".into(),
            model_id: "m".into(),
            recipe: EngineRecipe::Vllm(VllmRecipe {
                base_url: Some(base.clone()),
                model: "m".into(),
                ..Default::default()
            }),
            sampling: SamplingParams::default(),
        };
        let vsess = ActiveEngineSession::prepare(&t_vllm).await.unwrap();
        assert_eq!(vsess.api_style(), ApiStyle::OpenAiCompatible);
        assert_eq!(vsess.model_name(), "m");
        assert_eq!(vsess.startup_load_ms(), None);
        let vout = vsess
            .stream_chat(
                &[ChatMessage {
                    role: "user".into(),
                    content: "hi".into(),
                    tool_call_id: None,
                    tool_calls: None,
                }],
                &SamplingParams::default(),
                &[],
                None,
                |_| {},
            )
            .await
            .unwrap();
        assert_eq!(vout.content, "vllm-ok");
        vsess.teardown().await.unwrap();

        // 3. MLX platform guard on non-macOS
        #[cfg(not(target_os = "macos"))]
        {
            let t_mlx = ModelTarget {
                id: "mlx:m:c".into(),
                config_name: "c".into(),
                model_id: "m".into(),
                recipe: EngineRecipe::Mlx(MlxRecipe {
                    base_url: Some(base.clone()),
                    model: "m".into(),
                    ..Default::default()
                }),
                sampling: SamplingParams::default(),
            };
            assert!(ActiveEngineSession::prepare(&t_mlx).await.is_err());
        }

        // 4. MlxSession direct connector with base_url
        let mut ms = mlx::MlxSession::start(
            &MlxRecipe {
                base_url: Some(base.clone()),
                model: "mlx-m".into(),
                ..Default::default()
            },
            "mlx-m",
        )
        .await
        .unwrap();
        assert_eq!(ms.base_url(), base);
        assert_eq!(ms.model_name(), "mlx-m");
        assert_eq!(ms.startup_load_ms(), None);
        ms.shutdown().await.unwrap();

        assert!(pick_ephemeral_port().unwrap() > 0);
    }
}

