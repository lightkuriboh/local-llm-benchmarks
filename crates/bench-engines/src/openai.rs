use crate::ollama::split_inline_think_tags;
use crate::{
    encode_base64, image_mime_type, shared_loopback_client, ChatCompletionOutput, ChatMessage,
    ToolCallRequest,
};
use anyhow::{anyhow, Context, Result};
use bench_core::{RawTurnCapture, SamplingParams};
use futures::StreamExt;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

/// OpenAI-compatible streaming `/v1/chat/completions` client used by llama.cpp, vLLM, and MLX.
/// Captures native llama-server `timings` (exact prompt_ms, predicted_ms, cache_n) as well as
/// standard OpenAI `usage` and client-side TTFT / chunk-level ITL percentiles.
#[allow(clippy::too_many_arguments)]
pub async fn stream_openai_chat<F>(
    base_url: &str,
    model_id: &str,
    messages: &[ChatMessage],
    sampling: &SamplingParams,
    tools: &[Value],
    max_tokens_override: Option<u32>,
    is_llamacpp: bool,
    mut on_delta: F,
) -> Result<ChatCompletionOutput>
where
    F: FnMut(&str) + Send,
{
    let client = shared_loopback_client()?;
    let url = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));

    let mut prompt_chars = 0_usize;
    let mut oai_messages = Vec::with_capacity(messages.len());
    for m in messages {
        prompt_chars += m.content.len();
        let content_val = if m.images.is_empty() {
            Value::String(m.content.clone())
        } else {
            let mut parts = Vec::with_capacity(1 + m.images.len());
            if !m.content.is_empty() {
                parts.push(json!({ "type": "text", "text": m.content }));
            }
            for img_path in &m.images {
                let bytes = tokio::fs::read(img_path).await.with_context(|| {
                    format!("Failed reading prompt image '{}'", img_path.display())
                })?;
                let mime = image_mime_type(img_path);
                let data_url = format!("data:{};base64,{}", mime, encode_base64(&bytes));
                parts.push(json!({
                    "type": "image_url",
                    "image_url": { "url": data_url }
                }));
            }
            Value::Array(parts)
        };
        let mut msg = json!({
            "role": m.role,
            "content": content_val,
        });
        if let Some(tc_id) = &m.tool_call_id {
            msg["tool_call_id"] = json!(tc_id);
        }
        if let Some(tcs) = &m.tool_calls {
            let formatted: Vec<Value> = tcs
                .iter()
                .map(|tc| {
                    json!({
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments.to_string(),
                        }
                    })
                })
                .collect();
            msg["tool_calls"] = Value::Array(formatted);
        }
        oai_messages.push(msg);
    }

    let mut body = json!({
        "model": model_id,
        "messages": oai_messages,
        "stream": true,
        "stream_options": { "include_usage": true },
        "temperature": sampling.temperature,
        "top_p": sampling.top_p,
        "max_tokens": max_tokens_override.unwrap_or(sampling.max_tokens),
    });
    if let Some(tk) = sampling.top_k {
        body["top_k"] = json!(tk);
    }
    if let Some(mp) = sampling.min_p {
        body["min_p"] = json!(mp);
    }
    if let Some(seed) = sampling.seed {
        body["seed"] = json!(seed);
    }
    if let Some(rp) = sampling.repeat_penalty {
        if is_llamacpp {
            body["repeat_penalty"] = json!(rp);
        } else {
            body["repetition_penalty"] = json!(rp);
        }
    }
    if let Some(pp) = sampling.presence_penalty {
        body["presence_penalty"] = json!(pp);
    }
    if is_llamacpp {
        // Ask llama-server to attach its exact server-side timings object to SSE chunks
        body["timings_per_token"] = json!(true);
    }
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
        .with_context(|| format!("OpenAI-compatible request failed at {}", url))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return Err(anyhow!("{} HTTP {}: {}", url, status, text));
    }

    let mut stream = resp.bytes_stream();
    let mut buffer = Vec::<u8>::new();
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut pending_tools: BTreeMap<usize, (String, String, String)> = BTreeMap::new();

    let mut first_token_at: Option<Instant> = None;
    let mut last_token_at: Option<Instant> = None;
    let mut chunk_itl_ms = Vec::<f64>::new();

    let mut engine_prefill_ms = None;
    let mut engine_decode_ms = None;
    let mut prompt_tokens = None;
    let mut cached_prompt_tokens = 0_u64;
    let mut completion_tokens = None;
    let mut stop_reason = None;

    let mut handle_line = |trimmed: &str| -> bool {
        if trimmed.is_empty() || !trimmed.starts_with("data:") {
            return false;
        }
        let payload = trimmed.trim_start_matches("data:").trim();
        if payload == "[DONE]" {
            return false;
        }
        let val = match serde_json::from_str::<Value>(payload) {
            Ok(v) => v,
            Err(e) => {
                tracing::debug!("Skipping malformed OpenAI SSE payload: {}", e);
                return false;
            }
        };

        let mut emitted_any = false;

        if let Some(choices) = val.get("choices").and_then(|c| c.as_array()) {
            if let Some(c0) = choices.first() {
                if let Some(fr) = c0.get("finish_reason").and_then(|v| v.as_str()) {
                    stop_reason = Some(fr.to_string());
                }
                if let Some(delta) = c0.get("delta") {
                    for key in ["reasoning_content", "reasoning"] {
                        if let Some(r) = delta.get(key).and_then(|v| v.as_str()) {
                            if !r.is_empty() {
                                reasoning.push_str(r);
                                emitted_any = true;
                                break;
                            }
                        }
                    }
                    if let Some(c) = delta.get("content").and_then(|v| v.as_str()) {
                        if !c.is_empty() {
                            content.push_str(c);
                            on_delta(c);
                            emitted_any = true;
                        }
                    }
                    if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                        for tc in tcs {
                            let idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0)
                                as usize;
                            let entry = pending_tools.entry(idx).or_insert_with(|| {
                                (format!("call_{}", idx), String::new(), String::new())
                            });
                            if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                                if !id.is_empty() {
                                    entry.0 = id.to_string();
                                }
                            }
                            if let Some(f) = tc.get("function") {
                                if let Some(name) = f.get("name").and_then(|v| v.as_str()) {
                                    entry.1.push_str(name);
                                }
                                if let Some(args) = f.get("arguments").and_then(|v| v.as_str()) {
                                    entry.2.push_str(args);
                                }
                            }
                            emitted_any = true;
                        }
                    }
                }
            }
        }

        // Parse standard OpenAI usage chunk
        if let Some(usage) = val.get("usage").and_then(|u| u.as_object()) {
            if let Some(pt) = usage.get("prompt_tokens").and_then(|v| v.as_u64()) {
                prompt_tokens = Some(pt);
            }
            if let Some(ct) = usage.get("completion_tokens").and_then(|v| v.as_u64()) {
                completion_tokens = Some(ct);
            }
            if let Some(cached) = usage
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(|v| v.as_u64())
            {
                cached_prompt_tokens = cached;
            }
        }

        // Parse llama.cpp native `timings` object (exact prefill/decode ms & cache_n!)
        if let Some(timings) = val.get("timings").and_then(|t| t.as_object()) {
            if let Some(p_ms) = timings.get("prompt_ms").and_then(|v| v.as_f64()) {
                engine_prefill_ms = Some(p_ms);
            }
            if let Some(d_ms) = timings.get("predicted_ms").and_then(|v| v.as_f64()) {
                engine_decode_ms = Some(d_ms);
            }
            if let Some(pn) = timings.get("prompt_n").and_then(|v| v.as_u64()) {
                let cn = timings
                    .get("cache_n")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                cached_prompt_tokens = cn;
                // llama.cpp `prompt_n` is uncached tokens evaluated; total prompt tokens is `prompt_n + cache_n`
                if prompt_tokens.is_none() {
                    prompt_tokens = Some(pn + cn);
                }
            }
            if let Some(dn) = timings.get("predicted_n").and_then(|v| v.as_u64()) {
                completion_tokens = Some(dn);
            }
        }
        emitted_any
    };

    while let Some(chunk_res) = stream.next().await {
        let bytes = chunk_res?;
        let chunk_now = Instant::now();
        buffer.extend_from_slice(&bytes);

        let mut consumed = 0_usize;
        let mut chunk_emitted = false;
        while let Some(rel_pos) = buffer[consumed..].iter().position(|&b| b == b'\n') {
            let line_end = consumed + rel_pos;
            let line_str = String::from_utf8_lossy(&buffer[consumed..line_end]);
            if handle_line(line_str.trim()) {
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

    // Flush any trailing line without trailing `\n` before EOF
    if !buffer.is_empty() {
        let now = Instant::now();
        let line_str = String::from_utf8_lossy(&buffer);
        if handle_line(line_str.trim()) {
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

    let tool_calls: Vec<ToolCallRequest> = pending_tools
        .into_values()
        .map(|(id, name, args_str)| {
            let trimmed_args = args_str.trim();
            let arguments = if trimmed_args.is_empty() {
                json!({})
            } else {
                serde_json::from_str(trimmed_args).unwrap_or(Value::String(args_str))
            };
            ToolCallRequest {
                id,
                name,
                arguments,
            }
        })
        .collect();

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

    let turn = RawTurnCapture {
        server_startup_ms: None,
        load_duration_ms: None,
        load_excluded_from_ttft: false,
        ttft_ms,
        engine_prefill_ms,
        engine_decode_ms,
        client_decode_ms,
        e2e_ms,
        chunk_itl_ms,
        prompt_tokens,
        cached_prompt_tokens,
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

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;
    use axum::routing::post;
    use axum::Router;
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn test_stream_openai_chat_sse_with_timings_reasoning_and_tools() {
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                let sse = concat!(
                    "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"plan \"}}]}\n\n",
                    "data: {\"choices\":[{\"delta\":{\"content\":\"Ans\"}}]}\n\n",
                    "data: {\"choices\":[{\"delta\":{\"content\":\"wer\",\"tool_calls\":[{\"index\":0,\"id\":\"tc_1\",\"function\":{\"name\":\"get_hw\",\"arguments\":\"{\\\"a\\\":\"}}]}}]}\n\n",
                    "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"1}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":30,\"prompt_tokens_details\":{\"cached_tokens\":20}},\"timings\":{\"prompt_n\":100,\"cache_n\":20,\"prompt_ms\":15.0,\"predicted_n\":30,\"predicted_ms\":150.0}}\n\n",
                    "data: [DONE]\n\n"
                );
                (
                    [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                    sse,
                )
            }),
        );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: "test".into(),
                tool_call_id: None,
                tool_calls: None,
                images: Vec::new(),
            },
            ChatMessage {
                role: "tool".into(),
                content: "ok".into(),
                tool_call_id: Some("tc_0".into()),
                tool_calls: None,
                images: Vec::new(),
            },
        ];
        let mut streamed = String::new();
        let out = stream_openai_chat(
            &base,
            "mock-model",
            &msgs,
            &SamplingParams::default(),
            &[json!({"type":"function","function":{"name":"get_hw"}})],
            Some(128),
            true,
            |d| streamed.push_str(d),
        )
        .await
        .unwrap();

        assert_eq!(streamed, "Answer");
        assert_eq!(out.reasoning, "plan ");
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].id, "tc_1");
        assert_eq!(out.tool_calls[0].name, "get_hw");
        assert_eq!(out.tool_calls[0].arguments, json!({"a": 1}));
        assert_eq!(out.turn.prompt_tokens, Some(120));
        assert_eq!(out.turn.cached_prompt_tokens, 20);
        assert_eq!(out.turn.completion_tokens, Some(30));
        assert_eq!(out.turn.engine_prefill_ms, Some(15.0));
        assert_eq!(out.turn.engine_decode_ms, Some(150.0));
        assert_eq!(out.turn.stop_reason.as_deref(), Some("tool_calls"));
    }

    #[tokio::test]
    async fn test_stream_openai_chat_http_error() {
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|| async { (StatusCode::INTERNAL_SERVER_ERROR, "boom") }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let err = stream_openai_chat(
            &base,
            "m",
            &[],
            &SamplingParams::default(),
            &[],
            None,
            false,
            |_| {},
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("500"));
    }

    #[tokio::test]
    async fn test_openai_regression_dedup_reasoning_empty_args_and_eof_flush() {
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                // Both reasoning_content & reasoning aliases in same chunk, empty tool args,
                // and final usage line WITHOUT trailing newline before EOF
                let sse = concat!(
                    "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think\",\"reasoning\":\"think\"}}]}\n",
                    "data: {\"choices\":[{\"delta\":{\"content\":\"ok\",\"tool_calls\":[{\"index\":0,\"id\":\"c0\",\"function\":{\"name\":\"noop\",\"arguments\":\"\"}}]},\"finish_reason\":\"tool_calls\"}]}\n",
                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":7}}"
                );
                ([(axum::http::header::CONTENT_TYPE, "text/event-stream")], sse)
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let out = stream_openai_chat(
            &base,
            "m",
            &[],
            &SamplingParams::default(),
            &[],
            None,
            false,
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(out.reasoning, "think"); // NOT "thinkthink"
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].arguments, json!({}));
        assert_eq!(out.turn.prompt_tokens, Some(11));
        assert_eq!(out.turn.completion_tokens, Some(7));
    }

    #[tokio::test]
    async fn test_stream_openai_chat_multimodal_data_url() {
        use std::sync::{Arc, Mutex};

        let captured = Arc::new(Mutex::new(String::new()));
        let cap_srv = Arc::clone(&captured);
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move |body: String| {
                let cap = Arc::clone(&cap_srv);
                async move {
                    *cap.lock().unwrap() = body;
                    (
                        [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                        "data: {\"choices\":[{\"delta\":{\"content\":\"seen\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
                    )
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let tmp = std::env::temp_dir().join(format!("llm_bench_oai_img_{}.png", std::process::id()));
        std::fs::write(&tmp, b"PNGDATA").unwrap();
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "What is shown?".into(),
            tool_call_id: None,
            tool_calls: None,
            images: vec![tmp.clone()],
        }];
        let out = stream_openai_chat(
            &base,
            "m",
            &msgs,
            &SamplingParams::default(),
            &[],
            None,
            false,
            |_| {},
        )
        .await
        .unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(out.content, "seen");
        let sent: Value = serde_json::from_str(&captured.lock().unwrap()).unwrap();
        let parts = sent["messages"][0]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(parts[1]["type"], "image_url");
        assert!(parts[1]["image_url"]["url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,"));

        // Sampling flags (llamacpp & non-llamacpp) + tool_calls formatting + missing image error
        let msgs_tc = vec![
            ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                tool_call_id: None,
                tool_calls: Some(vec![crate::ToolCallRequest {
                    id: "tc1".into(),
                    name: "echo".into(),
                    arguments: json!({"x": 1}),
                }]),
                images: vec![],
            },
            ChatMessage {
                role: "tool".into(),
                content: "ok".into(),
                tool_call_id: Some("tc1".into()),
                tool_calls: None,
                images: vec![],
            },
        ];
        let sampling = SamplingParams {
            temperature: 0.5,
            top_p: 0.9,
            top_k: Some(40),
            min_p: Some(0.05),
            seed: Some(7),
            repeat_penalty: Some(1.1),
            presence_penalty: Some(0.2),
            max_tokens: 32,
        };
        for is_lc in [true, false] {
            let _ = stream_openai_chat(&base, "m", &msgs_tc, &sampling, &[], None, is_lc, |_| {})
                .await
                .unwrap();
        }
        let sent2: Value = serde_json::from_str(&captured.lock().unwrap()).unwrap();
        assert_eq!(sent2["top_k"], 40);
        assert_eq!(sent2["repetition_penalty"], json!(1.1_f32));
        assert_eq!(sent2["messages"][0]["tool_calls"][0]["function"]["name"], "echo");

        let bad_img = vec![ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            tool_call_id: None,
            tool_calls: None,
            images: vec![std::path::PathBuf::from("/nonexistent/img.png")],
        }];
        assert!(stream_openai_chat(&base, "m", &bad_img, &sampling, &[], None, false, |_| {})
            .await
            .is_err());
    }
}

