pub mod llamacpp;
pub mod mlx;
pub mod ollama;
pub mod openai;
pub mod vllm;

use anyhow::{bail, Result};
use bench_core::{EngineRecipe, ModelTarget, RawTurnCapture, SamplingParams};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::net::TcpListener;
use std::time::Duration;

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

/// Build an HTTP client that bypasses environment proxies for loopback local inference servers.
pub fn loopback_http_client(timeout_secs: u64) -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(timeout_secs))
        .build()?)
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
                    let _ = ollama::flush_ollama_model(&base_url, &model_id).await;
                }
                Ok(())
            }
            Self::LlamaCpp(mut s) => s.shutdown().await,
            Self::Vllm(mut s) => s.shutdown().await,
            Self::Mlx(mut s) => s.shutdown().await,
        }
    }
}
