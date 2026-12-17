pub mod llamacpp;
pub mod mlx;
pub mod ollama;
pub mod openai;
pub mod vllm;

use anyhow::{bail, Result};
use bench_core::{EngineRecipe, GpuSelectionMode, ModelTarget, RawTurnCapture, SamplingParams};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::VecDeque;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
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
    /// Optional local image paths for multimodal/vision inference (base64-encoded at request time).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<PathBuf>,
}

/// Pure-Rust standard RFC 4648 base64 encoder (avoids extra crate dependency).
pub fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let (chunks, rem) = input.as_chunks::<3>();
    for c in chunks {
        let n = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(TABLE[(n & 0x3f) as usize] as char);
    }
    if rem.len() == 1 {
        let n = (rem[0] as u32) << 16;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem.len() == 2 {
        let n = ((rem[0] as u32) << 16) | ((rem[1] as u32) << 8);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push('=');
    }
    out
}

/// Infer MIME type from image file extension for OpenAI `data:<mime>;base64,...` URLs.
pub fn image_mime_type(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("png") => "image/png",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        Some("bmp") => "image/bmp",
        _ => "application/octet-stream",
    }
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
        if tokio::time::timeout(Duration::from_millis(5000), child.wait())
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
        recipe: Box<bench_core::OllamaRecipe>,
        session: Option<ollama::OllamaSession>,
        server_startup_ms: Option<f64>,
    },
    LlamaCpp(llamacpp::LlamaCppSession),
    Vllm(vllm::VllmSession),
    Mlx(mlx::MlxSession),
}

impl ActiveEngineSession {
    pub async fn prepare(target: &ModelTarget) -> Result<Self> {
        let target_gpu = target.effective_gpu_config().cloned();
        match &target.recipe {
            EngineRecipe::Ollama(recipe) => {
                let mut effective = recipe.clone();
                if effective.gpu_config.is_none() {
                    effective.gpu_config = target_gpu;
                }
                if let Some(ref gpu_cfg) = effective.gpu_config {
                    if gpu_cfg.mode == GpuSelectionMode::CpuOnly {
                        effective.num_gpu = Some(0);
                    }
                    // When OLLAMA_SCHED_SPREAD=1 is requested on multi-GPU, omit options.main_gpu
                    // so Ollama's scheduler distributes layers across all visible GPUs instead of
                    // pinning a single-fit model to one device.
                    if effective.main_gpu.is_none() && gpu_cfg.sched_spread != Some(true) {
                        effective.main_gpu = gpu_cfg.local_main_gpu();
                    }
                }
                let should_spawn = effective.spawn_isolated_server
                    || effective.import_gguf_path.is_some()
                    || effective
                        .gpu_config
                        .as_ref()
                        .map(|g| g.requires_isolated_env())
                        .unwrap_or(false);
                if should_spawn {
                    let sess = ollama::OllamaSession::start(&effective, &target.model_id).await?;
                    let base_url = sess.base_url().to_string();
                    let server_startup_ms = Some(sess.server_startup_ms());
                    Ok(Self::Ollama {
                        base_url,
                        model_id: target.model_id.clone(),
                        recipe: Box::new(effective),
                        session: Some(sess),
                        server_startup_ms,
                    })
                } else {
                    ollama::check_ollama_health(&effective.base_url).await?;
                    Ok(Self::Ollama {
                        base_url: effective.base_url.trim_end_matches('/').to_string(),
                        model_id: target.model_id.clone(),
                        recipe: Box::new(effective),
                        session: None,
                        server_startup_ms: None,
                    })
                }
            }
            EngineRecipe::LlamaCpp(recipe) => {
                let mut effective = recipe.clone();
                if effective.gpu_config.is_none() {
                    effective.gpu_config = target_gpu;
                }
                if let Some(ref gpu_cfg) = effective.gpu_config {
                    if gpu_cfg.mode == GpuSelectionMode::CpuOnly {
                        effective.n_gpu_layers = 0;
                    }
                    if effective.main_gpu.is_none() {
                        effective.main_gpu = gpu_cfg.local_main_gpu();
                    }
                    if effective.split_mode.is_none() {
                        effective.split_mode = gpu_cfg.split_mode.clone();
                    }
                    if effective.tensor_split.is_none() {
                        effective.tensor_split = gpu_cfg.tensor_split.clone();
                    }
                    if let Some(fa) = gpu_cfg.flash_attention {
                        effective.flash_attn = if fa { "on" } else { "off" }.to_string();
                    }
                    if let Some(ref kv) = gpu_cfg.kv_cache_type {
                        if effective.cache_type_k.is_none() {
                            effective.cache_type_k = Some(kv.clone());
                        }
                        if effective.cache_type_v.is_none() {
                            effective.cache_type_v = Some(kv.clone());
                        }
                    }
                }
                let session = llamacpp::LlamaCppSession::start(&effective, &target.model_id).await?;
                Ok(Self::LlamaCpp(session))
            }
            EngineRecipe::Vllm(recipe) => {
                let mut effective = recipe.clone();
                if effective.gpu_config.is_none() {
                    effective.gpu_config = target_gpu;
                }
                let session = vllm::VllmSession::start(&effective, &target.model_id).await?;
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

    /// Measured model weight startup/load time if the engine spawned a dedicated server that
    /// preloads weights before reporting healthy (llama.cpp / vLLM / MLX).
    /// Note: For isolated Ollama servers, server boot time is reported by `server_startup_ms()`
    /// while model weight load time is captured natively via Ollama's `load_duration`.
    pub fn startup_load_ms(&self) -> Option<f64> {
        match self {
            Self::Ollama { .. } => None,
            Self::LlamaCpp(s) => Some(s.startup_load_ms()),
            Self::Vllm(s) => s.startup_load_ms(),
            Self::Mlx(s) => s.startup_load_ms(),
        }
    }

    /// Measured process boot + GPU discovery time for isolated spawned servers (including isolated
    /// `ollama serve`, `llama-server`, `vllm serve`, and `mlx_lm.server`).
    pub fn server_startup_ms(&self) -> Option<f64> {
        match self {
            Self::Ollama {
                server_startup_ms, ..
            } => *server_startup_ms,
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
                session,
                ..
            } => {
                let res = ollama::stream_ollama_chat(
                    base_url,
                    model_id,
                    recipe,
                    messages,
                    sampling,
                    tools,
                    max_tokens_override,
                    on_delta,
                )
                .await;
                match res {
                    Ok(v) => Ok(v),
                    Err(e) => {
                        if let Some(s) = session {
                            let tail = s.stderr_tail();
                            if !tail.trim().is_empty() {
                                return Err(anyhow::anyhow!(
                                    "{}\nIsolated ollama stderr tail:\n{}",
                                    e,
                                    tail
                                ));
                            }
                        }
                        Err(e)
                    }
                }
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
                session,
                ..
            } => {
                if let Some(mut s) = session {
                    // Terminating the isolated process group immediately releases all GPU contexts & VRAM.
                    s.shutdown().await?;
                } else if recipe.flush_after_model {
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
                    images: Vec::new(),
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
            gpu_config: None,
            supports_vision: None,
            notes: None,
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
                    images: Vec::new(),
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
                gpu_config: None,
                supports_vision: None,
                notes: None,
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

    #[test]
    fn test_base64_and_image_mime_type() {
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
        assert_eq!(image_mime_type(Path::new("photo.JPG")), "image/jpeg");
        assert_eq!(image_mime_type(Path::new("chart.png")), "image/png");
        assert_eq!(image_mime_type(Path::new("anim.webp")), "image/webp");
        assert_eq!(image_mime_type(Path::new("raw.bin")), "application/octet-stream");
    }

    #[tokio::test]
    async fn test_llamacpp_gpu_config_prepare_error_and_process_helpers() {
        use bench_core::{GpuRunConfig, LlamaCppRecipe};
        assert!(loopback_http_client(5).is_ok());

        let mut target = ModelTarget::llamacpp(
            "missing:1b",
            "cpu-q8",
            LlamaCppRecipe {
                model_source: "/nonexistent/model.gguf".into(),
                ..Default::default()
            },
        );
        target.gpu_config = Some(GpuRunConfig {
            profile_name: "cpu-q8".into(),
            mode: GpuSelectionMode::CpuOnly,
            gpu_indices: vec![],
            gpu_uuids: vec![],
            main_gpu: Some(0),
            split_mode: Some("layer".into()),
            tensor_split: Some("1,1".into()),
            flash_attention: Some(false),
            kv_cache_type: Some("q8_0".into()),
            ..Default::default()
        });
        assert!(ActiveEngineSession::prepare(&target).await.is_err());

        #[cfg(unix)]
        {
            let mut cmd = Command::new("sleep");
            cmd.arg("10");
            configure_process_group(&mut cmd);
            let mut child = cmd.spawn().unwrap();
            start_kill_process_group(&mut child);
            let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
        }
    }
}

