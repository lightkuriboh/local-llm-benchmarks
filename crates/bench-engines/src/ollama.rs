use crate::{shared_loopback_client, ChatCompletionOutput, ChatMessage, ToolCallRequest};
use anyhow::{anyhow, Context, Result};
use bench_core::{DiscoveredModel, EngineKind, OllamaRecipe, RawTurnCapture, SamplingParams};
use futures::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Debug, Deserialize)]
struct OllamaTagsResponse {
    models: Vec<OllamaTagEntry>,
}

#[derive(Debug, Deserialize)]
struct OllamaTagEntry {
    name: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    details: Option<OllamaModelDetails>,
}

#[derive(Debug, Deserialize)]
struct OllamaModelDetails {
    family: Option<String>,
    parameter_size: Option<String>,
    quantization_level: Option<String>,
}

pub async fn check_ollama_health(base_url: &str) -> Result<String> {
    let client = shared_loopback_client()?;
    let url = format!("{}/api/version", base_url.trim_end_matches('/'));
    let resp = client
        .get(&url)
        .timeout(Duration::from_secs(10))
        .send()
        .await
        .with_context(|| format!("Cannot reach Ollama server at {}", base_url))?;
    if !resp.status().is_success() {
        return Err(anyhow!("Ollama health check failed: HTTP {}", resp.status()));
    }
    let val: Value = resp.json().await.unwrap_or_default();
    Ok(val
        .get("version")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string())
}

pub async fn discover_ollama_models(base_url: &str) -> Result<Vec<DiscoveredModel>> {
    let client = shared_loopback_client()?;
    let url = format!("{}/api/tags", base_url.trim_end_matches('/'));
    let resp = client
        .get(&url)
        .timeout(Duration::from_secs(15))
        .send()
        .await
        .with_context(|| format!("Failed querying Ollama models at {}", url))?;
    if !resp.status().is_success() {
        return Err(anyhow!("Ollama /api/tags failed: HTTP {}", resp.status()));
    }
    let tags: OllamaTagsResponse = resp.json().await?;
    let mut out = Vec::with_capacity(tags.models.len());
    for m in tags.models {
        let gguf_path = resolve_ollama_gguf_blob(&m.name);
        out.push(DiscoveredModel {
            engine: EngineKind::Ollama,
            model_id: m.name,
            size_bytes: m.size,
            family: m.details.as_ref().and_then(|d| d.family.clone()),
            parameter_size: m.details.as_ref().and_then(|d| d.parameter_size.clone()),
            quantization: m.details.as_ref().and_then(|d| d.quantization_level.clone()),
            gguf_path,
        });
    }
    Ok(out)
}

/// Resolve an Ollama model tag (e.g. `qwen2.5-coder:0.5b-q8`) to its underlying readable GGUF blob
/// path on disk so `llama-server` can benchmark the exact same quantized weights!
pub fn resolve_ollama_gguf_blob(model_tag: &str) -> Option<PathBuf> {
    let cleaned = model_tag.strip_prefix("ollama://").unwrap_or(model_tag);
    let (repo_part, tag_part) = match cleaned.split_once(':') {
        Some((r, t)) => (r, t),
        None => (cleaned, "latest"),
    };
    let (registry, namespace_repo) = if repo_part.matches('/').count() >= 2 {
        let mut parts = repo_part.splitn(2, '/');
        (parts.next().unwrap(), parts.next().unwrap().to_string())
    } else if repo_part.contains('/') {
        ("registry.ollama.ai", repo_part.to_string())
    } else {
        ("registry.ollama.ai", format!("library/{}", repo_part))
    };

    let mut candidate_roots: Vec<PathBuf> = Vec::new();
    if let Ok(env_dir) = std::env::var("OLLAMA_MODELS") {
        candidate_roots.push(PathBuf::from(env_dir));
    }
    if let Ok(home) = std::env::var("HOME") {
        candidate_roots.push(PathBuf::from(&home).join(".ollama/models"));
    }
    if let Ok(userprofile) = std::env::var("USERPROFILE") {
        candidate_roots.push(PathBuf::from(&userprofile).join(".ollama/models"));
    }
    candidate_roots.push(PathBuf::from("/usr/share/ollama/.ollama/models"));
    candidate_roots.push(PathBuf::from("/var/lib/ollama/.ollama/models"));

    for root in candidate_roots {
        let manifest_path = root
            .join("manifests")
            .join(registry)
            .join(&namespace_repo)
            .join(tag_part);
        if let Some(blob) = parse_ollama_manifest_gguf(&root, &manifest_path) {
            return Some(blob);
        }
    }
    None
}

fn parse_ollama_manifest_gguf(models_root: &Path, manifest_path: &Path) -> Option<PathBuf> {
    let text = std::fs::read_to_string(manifest_path).ok()?;
    let json: Value = serde_json::from_str(&text).ok()?;
    let layers = json.get("layers")?.as_array()?;
    for layer in layers {
        let media = layer.get("mediaType").and_then(|v| v.as_str()).unwrap_or("");
        if media == "application/vnd.ollama.image.model" {
            let digest = layer.get("digest")?.as_str()?;
            let blob_name = digest.replace(':', "-");
            let blob_path = models_root.join("blobs").join(blob_name);
            if blob_path.exists() {
                return Some(blob_path);
            }
        }
    }
    None
}

/// Normalize an Ollama model tag so unqualified names like `llama3` match `/api/ps`'s `llama3:latest`.
pub fn normalize_ollama_tag(model_id: &str) -> String {
    let trimmed = model_id.trim();
    if trimmed.contains(':') {
        trimmed.to_string()
    } else {
        format!("{}:latest", trimmed)
    }
}

/// Explicitly unload a model from Ollama VRAM (`keep_alive: 0`) so sequential runs stay isolated.
pub async fn flush_ollama_model(base_url: &str, model_id: &str) -> Result<()> {
    let client = shared_loopback_client()?;
    let url = format!("{}/api/generate", base_url.trim_end_matches('/'));
    match client
        .post(&url)
        .timeout(Duration::from_secs(30))
        .json(&json!({
            "model": model_id,
            "prompt": "",
            "keep_alive": 0
        }))
        .send()
        .await
    {
        Ok(resp) if !resp.status().is_success() => {
            tracing::warn!(
                "Ollama flush request for '{}' returned HTTP {}",
                model_id,
                resp.status()
            );
        }
        Err(e) => {
            tracing::warn!("Ollama flush request for '{}' failed: {}", model_id, e);
        }
        Ok(_) => {}
    }

    let expected_norm = normalize_ollama_tag(model_id);
    // Poll /api/ps up to 8s (32 x 250ms) for unload confirmation
    let ps_url = format!("{}/api/ps", base_url.trim_end_matches('/'));
    let mut unloaded = false;
    for _ in 0..32 {
        tokio::time::sleep(Duration::from_millis(250)).await;
        if let Ok(resp) = client
            .get(&ps_url)
            .timeout(Duration::from_secs(5))
            .send()
            .await
        {
            if let Ok(v) = resp.json::<Value>().await {
                let still_loaded = v
                    .get("models")
                    .and_then(|m| m.as_array())
                    .map(|arr| {
                        arr.iter().any(|item| {
                            item.get("name")
                                .and_then(|n| n.as_str())
                                .map(|n| normalize_ollama_tag(n) == expected_norm)
                                .unwrap_or(false)
                        })
                    })
                    .unwrap_or(false);
                if !still_loaded {
                    unloaded = true;
                    break;
                }
            }
        }
    }
    if !unloaded {
        tracing::warn!(
            "Timed out waiting for Ollama model '{}' to unload from /api/ps after 8s",
            model_id
        );
    } else {
        tracing::debug!("Confirmed Ollama model '{}' unloaded from VRAM", model_id);
    }
    Ok(())
}

/// Stream a chat completion directly from Ollama `/api/chat`, capturing exact engine timings
/// (`load_duration`, `prompt_eval_duration`, `eval_duration`, token counts) AND client-side TTFT/ITL.
#[allow(clippy::too_many_arguments)]
pub async fn stream_ollama_chat<F>(
    base_url: &str,
    model_id: &str,
    recipe: &OllamaRecipe,
    messages: &[ChatMessage],
    sampling: &SamplingParams,
    tools: &[Value],
    max_tokens_override: Option<u32>,
    mut on_delta: F,
) -> Result<ChatCompletionOutput>
where
    F: FnMut(&str) + Send,
{
    let client = shared_loopback_client()?;
    let url = format!("{}/api/chat", base_url.trim_end_matches('/'));

    let mut ollama_messages = Vec::with_capacity(messages.len());
    let mut prompt_chars = 0_usize;
    for m in messages {
        prompt_chars += m.content.len();
        let mut obj = json!({
            "role": m.role,
            "content": m.content,
        });
        if let Some(tcs) = &m.tool_calls {
            let formatted: Vec<Value> = tcs
                .iter()
                .map(|tc| {
                    json!({
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments
                        }
                    })
                })
                .collect();
            obj["tool_calls"] = Value::Array(formatted);
        }
        ollama_messages.push(obj);
    }

    let mut options = serde_json::Map::new();
    options.insert("temperature".to_string(), json!(sampling.temperature));
    options.insert("top_p".to_string(), json!(sampling.top_p));
    options.insert(
        "num_predict".to_string(),
        json!(max_tokens_override.unwrap_or(sampling.max_tokens) as i64),
    );
    if let Some(seed) = sampling.seed {
        options.insert("seed".to_string(), json!(seed));
    }
    if let Some(rp) = sampling.repeat_penalty {
        options.insert("repeat_penalty".to_string(), json!(rp));
    }
    if let Some(ctx) = recipe.num_ctx {
        options.insert("num_ctx".to_string(), json!(ctx));
    }
    if let Some(ngpu) = recipe.num_gpu {
        options.insert("num_gpu".to_string(), json!(ngpu));
    }
    if let Some(nt) = recipe.num_thread {
        options.insert("num_thread".to_string(), json!(nt));
    }

    let mut body = json!({
        "model": model_id,
        "messages": ollama_messages,
        "stream": true,
        "keep_alive": recipe.keep_alive,
        "options": Value::Object(options),
    });
    if !tools.is_empty() {
        body["tools"] = Value::Array(tools.to_vec());
    }

    let t_start = Instant::now();
    let resp = client
        .post(&url)
        .timeout(Duration::from_secs(600))
        .json(&body)
        .send()
        .await
        .with_context(|| format!("Ollama request failed at {}", url))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return Err(anyhow!("Ollama /api/chat HTTP {}: {}", status, text));
    }

    let mut stream = resp.bytes_stream();
    let mut buffer = Vec::<u8>::new();
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::<ToolCallRequest>::new();

    let mut first_token_at: Option<Instant> = None;
    let mut last_token_at: Option<Instant> = None;
    let mut chunk_itl_ms = Vec::<f64>::new();

    let mut load_duration_ms = None;
    let mut engine_prefill_ms = None;
    let mut engine_decode_ms = None;
    let mut prompt_tokens = None;
    let mut completion_tokens = None;
    let mut stop_reason = None;

    let mut handle_line = |trimmed: &str| -> Result<bool> {
        if trimmed.is_empty() {
            return Ok(false);
        }
        let val = match serde_json::from_str::<Value>(trimmed) {
            Ok(v) => v,
            Err(e) => {
                tracing::debug!("Skipping malformed Ollama NDJSON frame: {}", e);
                return Ok(false);
            }
        };
        if let Some(err) = val.get("error").and_then(|e| e.as_str()) {
            return Err(anyhow!("Ollama stream error: {}", err));
        }

        let mut emitted_any = false;

        if let Some(msg) = val.get("message") {
            if let Some(think) = msg.get("thinking").and_then(|v| v.as_str()) {
                if !think.is_empty() {
                    reasoning.push_str(think);
                    emitted_any = true;
                }
            }
            if let Some(delta) = msg.get("content").and_then(|v| v.as_str()) {
                if !delta.is_empty() {
                    content.push_str(delta);
                    on_delta(delta);
                    emitted_any = true;
                }
            }
            if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    if let Some(func) = tc.get("function") {
                        let name = func
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("unknown")
                            .to_string();
                        let args = func.get("arguments").cloned().unwrap_or(json!({}));
                        let call_idx = tool_calls.len();
                        tool_calls.push(ToolCallRequest {
                            id: format!("ollama_call_{}", call_idx),
                            name,
                            arguments: args,
                        });
                        emitted_any = true;
                    }
                }
            }
        }

        if val.get("done").and_then(|d| d.as_bool()).unwrap_or(false) {
            load_duration_ms = val
                .get("load_duration")
                .and_then(|v| v.as_u64())
                .map(|ns| (ns as f64) / 1_000_000.0);
            engine_prefill_ms = val
                .get("prompt_eval_duration")
                .and_then(|v| v.as_u64())
                .map(|ns| (ns as f64) / 1_000_000.0);
            engine_decode_ms = val
                .get("eval_duration")
                .and_then(|v| v.as_u64())
                .map(|ns| (ns as f64) / 1_000_000.0);
            prompt_tokens = val.get("prompt_eval_count").and_then(|v| v.as_u64());
            completion_tokens = val.get("eval_count").and_then(|v| v.as_u64());
            stop_reason = val
                .get("done_reason")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
        }
        Ok(emitted_any)
    };

    while let Some(chunk_res) = stream.next().await {
        let bytes = chunk_res?;
        // Capture chunk arrival timestamp once per network read so OS-coalesced NDJSON frames
        // do not inject spurious ~0.001ms ITL samples.
        let chunk_now = Instant::now();
        buffer.extend_from_slice(&bytes);

        let mut consumed = 0_usize;
        let mut chunk_emitted = false;
        while let Some(rel_pos) = buffer[consumed..].iter().position(|&b| b == b'\n') {
            let line_end = consumed + rel_pos;
            let line_str = String::from_utf8_lossy(&buffer[consumed..line_end]);
            if handle_line(line_str.trim())? {
                chunk_emitted = true;
            }
            consumed = line_end + 1;
        }
        if consumed > 0 {
            buffer.drain(..consumed);
        }

        if chunk_emitted {
            if first_token_at.is_none() {
                first_token_at = Some(chunk_now);
            } else if let Some(prev) = last_token_at {
                chunk_itl_ms.push(chunk_now.duration_since(prev).as_secs_f64() * 1000.0);
            }
            last_token_at = Some(chunk_now);
        }
    }

    // Flush any trailing line not terminated with `\n` before EOF
    if !buffer.is_empty() {
        let now = Instant::now();
        let line_str = String::from_utf8_lossy(&buffer);
        if handle_line(line_str.trim())? {
            if first_token_at.is_none() {
                first_token_at = Some(now);
            } else if let Some(prev) = last_token_at {
                chunk_itl_ms.push(now.duration_since(prev).as_secs_f64() * 1000.0);
            }
            last_token_at = Some(now);
        }
    }

    let e2e_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let ttft_ms = first_token_at
        .map(|t| t.duration_since(t_start).as_secs_f64() * 1000.0)
        .unwrap_or(e2e_ms);
    let client_decode_ms = match (first_token_at, last_token_at) {
        (Some(f), Some(l)) => l.duration_since(f).as_secs_f64() * 1000.0,
        _ => 0.0,
    };

    // Only extract inline <think>...</think> blocks when native `message.thinking` was absent
    let content_chars = if reasoning.is_empty() {
        let (clean_content, inline_reasoning) = split_inline_think_tags(&content);
        if !inline_reasoning.is_empty() {
            reasoning = inline_reasoning;
            clean_content.len()
        } else {
            content.len()
        }
    } else {
        content.len()
    };

    if prompt_tokens.is_none() && engine_prefill_ms.is_some() {
        tracing::debug!(
            "Ollama omitted prompt_eval_count for '{}' (likely KV prefix cache hit)",
            model_id
        );
    }

    let turn = RawTurnCapture {
        load_duration_ms,
        load_excluded_from_ttft: false,
        ttft_ms,
        engine_prefill_ms,
        engine_decode_ms,
        client_decode_ms,
        e2e_ms,
        chunk_itl_ms,
        prompt_tokens,
        cached_prompt_tokens: 0,
        completion_tokens,
        reasoning_chars: reasoning.len(),
        content_chars,
        prompt_chars,
        stop_reason,
        tool_calls_count: tool_calls.len() as u32,
        from_proxy: false,
    };

    Ok(ChatCompletionOutput {
        content,
        reasoning,
        tool_calls,
        turn,
    })
}

/// Extract one or more `<think>...</think>` blocks (including unclosed trailing `<think>...`
/// when a reasoning model hits `max_tokens` mid-thought).
pub fn split_inline_think_tags(text: &str) -> (String, String) {
    let mut clean = String::new();
    let mut think_parts = Vec::new();
    let mut cursor = 0_usize;

    while let Some(rel_start) = text[cursor..].find("<think>") {
        let start = cursor + rel_start;
        clean.push_str(&text[cursor..start]);
        let after_open = start + "<think>".len();
        if let Some(rel_end) = text[after_open..].find("</think>") {
            let end = after_open + rel_end;
            let segment = text[after_open..end].trim();
            if !segment.is_empty() {
                think_parts.push(segment);
            }
            cursor = end + "</think>".len();
        } else {
            // Unclosed <think> block (model hit max_tokens while thinking)
            let segment = text[after_open..].trim();
            if !segment.is_empty() {
                think_parts.push(segment);
            }
            cursor = text.len();
            break;
        }
    }

    if cursor < text.len() {
        clean.push_str(&text[cursor..]);
    }
    if think_parts.is_empty() {
        (text.to_string(), String::new())
    } else {
        (clean.trim().to_string(), think_parts.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::{get, post};
    use axum::Router;
    use tokio::net::TcpListener;

    #[test]
    fn test_split_inline_think_tags_and_manifest_parser() {
        let (clean, think) = split_inline_think_tags("<think>step 1</think>final answer");
        assert_eq!(clean, "final answer");
        assert_eq!(think, "step 1");

        let (plain, no_think) = split_inline_think_tags("no tags here");
        assert_eq!(plain, "no tags here");
        assert!(no_think.is_empty());

        // Regression: unclosed <think> (hit max_tokens), stray leading </think>, multiple blocks
        let (unclosed_clean, unclosed_think) = split_inline_think_tags("<think>truncated chain");
        assert_eq!(unclosed_clean, "");
        assert_eq!(unclosed_think, "truncated chain");

        let (stray_clean, stray_think) =
            split_inline_think_tags("mention </think> first <think>real thought</think> answer");
        assert_eq!(stray_clean, "mention </think> first  answer");
        assert_eq!(stray_think, "real thought");

        let (multi_clean, multi_think) =
            split_inline_think_tags("<think>a</think>mid<think>b</think>end");
        assert_eq!(multi_clean, "midend");
        assert_eq!(multi_think, "a\nb");

        assert_eq!(normalize_ollama_tag("llama3"), "llama3:latest");
        assert_eq!(normalize_ollama_tag("qwen2.5:0.5b"), "qwen2.5:0.5b");

        // Test parse_ollama_manifest_gguf with temp OCI manifest + blob
        let tmp = std::env::temp_dir().join(format!("llm_bench_om_{}", std::process::id()));
        let blobs = tmp.join("blobs");
        let manifest_dir = tmp.join("manifests/registry.ollama.ai/library/tiny");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(&manifest_dir).unwrap();
        let blob_file = blobs.join("sha256-deadbeef");
        std::fs::write(&blob_file, b"GGUF").unwrap();
        let manifest_file = manifest_dir.join("q4");
        std::fs::write(
            &manifest_file,
            r#"{"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:deadbeef"}]}"#,
        )
        .unwrap();

        let parsed = parse_ollama_manifest_gguf(&tmp, &manifest_file).unwrap();
        assert_eq!(parsed, blob_file);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn test_mock_ollama_endpoints_and_streaming() {
        let app = Router::new()
            .route(
                "/api/version",
                get(|| async { r#"{"version":"0.40.0-mock"}"# }),
            )
            .route(
                "/api/tags",
                get(|| async {
                    r#"{"models":[{"name":"tiny:q8","size":512000000,"details":{"family":"qwen","parameter_size":"0.5B","quantization_level":"Q8_0"}}]}"#
                }),
            )
            .route("/api/generate", post(|| async { r#"{"done":true}"# }))
            .route("/api/ps", get(|| async { r#"{"models":[]}"# }))
            .route(
                "/api/chat",
                post(|| async {
                    concat!(
                        "{\"message\":{\"role\":\"assistant\",\"thinking\":\"hmm \",\"content\":\"\"},\"done\":false}\n",
                        "{\"message\":{\"role\":\"assistant\",\"content\":\"Hel\"},\"done\":false}\n",
                        "{\"message\":{\"role\":\"assistant\",\"content\":\"lo!\",\"tool_calls\":[{\"function\":{\"name\":\"calc\",\"arguments\":{\"x\":1}}}]},\"done\":false}\n",
                        "{\"done\":true,\"done_reason\":\"stop\",\"load_duration\":50000000,\"prompt_eval_count\":42,\"prompt_eval_duration\":10000000,\"eval_count\":12,\"eval_duration\":100000000}\n"
                    )
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        assert_eq!(check_ollama_health(&base).await.unwrap(), "0.40.0-mock");
        let models = discover_ollama_models(&base).await.unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].model_id, "tiny:q8");
        assert_eq!(models[0].quantization.as_deref(), Some("Q8_0"));

        let recipe = OllamaRecipe {
            base_url: base.clone(),
            num_gpu: Some(99),
            num_thread: Some(8),
            ..Default::default()
        };
        let sampling = SamplingParams {
            repeat_penalty: Some(1.1),
            ..Default::default()
        };

        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: "hi".into(),
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: "".into(),
                tool_call_id: None,
                tool_calls: Some(vec![ToolCallRequest {
                    id: "c1".into(),
                    name: "calc".into(),
                    arguments: json!({"x": 1}),
                }]),
            },
        ];

        let mut streamed = String::new();
        let out = stream_ollama_chat(
            &base,
            "tiny:q8",
            &recipe,
            &msgs,
            &sampling,
            &[json!({"type":"function","function":{"name":"calc"}})],
            Some(64),
            |d| streamed.push_str(d),
        )
        .await
        .unwrap();

        assert_eq!(streamed, "Hello!");
        assert_eq!(out.content, "Hello!");
        assert_eq!(out.reasoning, "hmm ");
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].name, "calc");
        assert_eq!(out.turn.prompt_tokens, Some(42));
        assert_eq!(out.turn.completion_tokens, Some(12));
        assert_eq!(out.turn.load_duration_ms, Some(50.0));
        assert_eq!(out.turn.engine_prefill_ms, Some(10.0));
        assert_eq!(out.turn.engine_decode_ms, Some(100.0));

        flush_ollama_model(&base, "tiny:q8").await.unwrap();
    }
}

