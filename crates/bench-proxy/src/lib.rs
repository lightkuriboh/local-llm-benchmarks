use anyhow::Result;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Router;
use bench_core::RawTurnCapture;
use bytes::Bytes;
use chrono::Utc;
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProxyTraceRecord {
    pub timestamp: String,
    pub path: String,
    pub status: u16,
    pub ttft_ms: f64,
    pub e2e_ms: f64,
    pub engine_prefill_ms: Option<f64>,
    pub engine_decode_ms: Option<f64>,
    pub load_duration_ms: Option<f64>,
    pub prompt_tokens: Option<u64>,
    pub cached_prompt_tokens: u64,
    pub completion_tokens: Option<u64>,
    pub stop_reason: Option<String>,
    pub tool_calls_count: u32,
}

#[derive(Clone)]
struct ProxyState {
    upstream_base: String,
    upstream_is_llamacpp: bool,
    client: reqwest::Client,
    turns: Arc<Mutex<Vec<RawTurnCapture>>>,
    trace_file: Arc<Mutex<Option<PathBuf>>>,
    last_response_text: Arc<Mutex<String>>,
}

/// Ephemeral loopback reverse proxy that sits between any external agentic harness
/// (OpenCode, Zed, Kilo, Cline, Aider, Goose, etc.) and the local inference engine.
/// Forwards every byte immediately while extracting exact engine & streaming metrics.
pub struct TelemetryProxy {
    port: u16,
    state: ProxyState,
    shutdown_tx: Option<oneshot::Sender<()>>,
    task: tokio::task::JoinHandle<()>,
}

impl TelemetryProxy {
    pub async fn start(
        upstream_base: impl Into<String>,
        upstream_is_llamacpp: bool,
        trace_file: Option<PathBuf>,
    ) -> Result<Self> {
        let client = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(600))
            .build()?;

        let state = ProxyState {
            upstream_base: upstream_base.into().trim_end_matches('/').to_string(),
            upstream_is_llamacpp,
            client,
            turns: Arc::new(Mutex::new(Vec::new())),
            trace_file: Arc::new(Mutex::new(trace_file)),
            last_response_text: Arc::new(Mutex::new(String::new())),
        };

        let app = Router::new()
            .fallback(proxy_handler)
            .with_state(state.clone());

        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let port = listener.local_addr()?.port();
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

        let task = tokio::spawn(async move {
            let server = axum::serve(listener, app).with_graceful_shutdown(async {
                let _ = shutdown_rx.await;
            });
            if let Err(e) = server.await {
                tracing::warn!("Telemetry proxy terminated with error: {}", e);
            }
        });

        tracing::debug!("Started local telemetry proxy on http://127.0.0.1:{}", port);
        Ok(Self {
            port,
            state,
            shutdown_tx: Some(shutdown_tx),
            task,
        })
    }

    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    pub fn openai_base_url(&self) -> String {
        format!("http://127.0.0.1:{}/v1", self.port)
    }

    pub fn ollama_base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    pub fn reset_trial(&self, trace_file: Option<PathBuf>) {
        self.state.turns.lock().unwrap().clear();
        *self.state.trace_file.lock().unwrap() = trace_file;
        self.state.last_response_text.lock().unwrap().clear();
    }

    pub fn captured_turns(&self) -> Vec<RawTurnCapture> {
        self.state.turns.lock().unwrap().clone()
    }

    pub fn last_response_text(&self) -> String {
        self.state.last_response_text.lock().unwrap().clone()
    }

    pub async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        let _ = self.task.await;
    }
}

async fn proxy_handler(State(state): State<ProxyState>, req: Request) -> Response {
    let method = req.method().clone();
    let uri = req.uri().clone();
    let path_and_query = uri
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or("/")
        .to_string();
    let path = uri.path().to_string();
    let headers = req.headers().clone();

    let body_bytes = match axum::body::to_bytes(req.into_body(), 32 * 1024 * 1024).await {
        Ok(b) => b,
        Err(e) => {
            return (StatusCode::BAD_REQUEST, format!("Failed reading request body: {}", e))
                .into_response();
        }
    };

    let is_inference_path = path.ends_with("/chat/completions")
        || path.ends_with("/completions")
        || path == "/api/chat"
        || path == "/api/generate";

    // Optionally augment streaming OpenAI request to guarantee exact usage & llama.cpp timings
    let (forward_body, prompt_chars) = if is_inference_path && !body_bytes.is_empty() {
        augment_inference_body(&body_bytes, &path, state.upstream_is_llamacpp)
    } else {
        (body_bytes, 0)
    };

    let upstream_url = format!("{}{}", state.upstream_base, path_and_query);
    let mut upstream_req = state
        .client
        .request(method, &upstream_url)
        .body(forward_body);

    for (name, val) in headers.iter() {
        let lower = name.as_str().to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "host" | "content-length" | "transfer-encoding" | "connection" | "accept-encoding"
        ) {
            continue;
        }
        upstream_req = upstream_req.header(name, val);
    }

    let t_start = Instant::now();
    let upstream_resp = match upstream_req.send().await {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                format!("Upstream {} unreachable: {}", upstream_url, e),
            )
                .into_response();
        }
    };

    let status = upstream_resp.status();
    let mut resp_headers = HeaderMap::new();
    for (name, val) in upstream_resp.headers().iter() {
        let lower = name.as_str().to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "transfer-encoding" | "connection" | "content-length"
        ) {
            continue;
        }
        resp_headers.insert(name.clone(), val.clone());
    }

    if !is_inference_path {
        let bytes = upstream_resp.bytes().await.unwrap_or_default();
        let mut resp = (status, bytes).into_response();
        *resp.headers_mut() = resp_headers;
        return resp;
    }

    let is_ollama_api = path == "/api/chat" || path == "/api/generate";
    let content_type = upstream_resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    let is_streaming = content_type.contains("event-stream")
        || content_type.contains("ndjson")
        || is_ollama_api;

    if !is_streaming {
        let bytes = upstream_resp.bytes().await.unwrap_or_default();
        let e2e_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let mut parser = TurnParser::new(t_start, prompt_chars, is_ollama_api);
        if let Ok(val) = serde_json::from_slice::<Value>(&bytes) {
            parser.ingest_non_streaming(&val, e2e_ms);
        }
        let (turn, text) = parser.finalize();
        record_turn(&state, &path, status.as_u16(), turn, text);

        let mut resp = (status, bytes).into_response();
        *resp.headers_mut() = resp_headers;
        return resp;
    }

    // Streaming pass-through: forward each chunk immediately via mpsc channel while instrumenting!
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    let mut upstream_stream = upstream_resp.bytes_stream();
    let state_bg = state.clone();
    let status_u16 = status.as_u16();

    tokio::spawn(async move {
        let mut parser = TurnParser::new(t_start, prompt_chars, is_ollama_api);
        let mut line_buf = Vec::<u8>::new();

        while let Some(chunk_res) = upstream_stream.next().await {
            match chunk_res {
                Ok(chunk) => {
                    // Forward to harness immediately before parsing
                    if tx.send(Ok(chunk.clone())).await.is_err() {
                        break;
                    }
                    line_buf.extend_from_slice(&chunk);
                    while let Some(pos) = line_buf.iter().position(|&b| b == b'\n') {
                        let line: Vec<u8> = line_buf.drain(..=pos).collect();
                        let s = String::from_utf8_lossy(&line);
                        parser.ingest_stream_line(s.trim());
                    }
                }
                Err(e) => {
                    let _ = tx.send(Err(std::io::Error::other(e.to_string()))).await;
                    break;
                }
            }
        }
        if !line_buf.is_empty() {
            let s = String::from_utf8_lossy(&line_buf);
            parser.ingest_stream_line(s.trim());
        }

        let (turn, text) = parser.finalize();
        record_turn(&state_bg, &path, status_u16, turn, text);
    });

    let stream = futures::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    });
    let mut resp = Response::new(Body::from_stream(stream));
    *resp.status_mut() = status;
    *resp.headers_mut() = resp_headers;
    resp
}

fn augment_inference_body(
    body: &Bytes,
    path: &str,
    upstream_is_llamacpp: bool,
) -> (Bytes, usize) {
    let Ok(mut val) = serde_json::from_slice::<Value>(body) else {
        return (body.clone(), body.len());
    };
    let prompt_chars = val
        .get("messages")
        .map(|m| m.to_string().len())
        .or_else(|| val.get("prompt").and_then(|p| p.as_str()).map(|s| s.len()))
        .unwrap_or(body.len());

    if path.ends_with("/chat/completions") {
        let is_stream = val.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
        if is_stream && val.get("stream_options").is_none() {
            val["stream_options"] = json!({ "include_usage": true });
        }
        if upstream_is_llamacpp && val.get("timings_per_token").is_none() {
            val["timings_per_token"] = json!(true);
        }
        if let Ok(encoded) = serde_json::to_vec(&val) {
            return (Bytes::from(encoded), prompt_chars);
        }
    }
    (body.clone(), prompt_chars)
}

fn record_turn(
    state: &ProxyState,
    path: &str,
    status: u16,
    turn: RawTurnCapture,
    response_text: String,
) {
    if !response_text.is_empty() {
        *state.last_response_text.lock().unwrap() = response_text;
    }

    let trace = ProxyTraceRecord {
        timestamp: Utc::now().to_rfc3339(),
        path: path.to_string(),
        status,
        ttft_ms: turn.ttft_ms,
        e2e_ms: turn.e2e_ms,
        engine_prefill_ms: turn.engine_prefill_ms,
        engine_decode_ms: turn.engine_decode_ms,
        load_duration_ms: turn.load_duration_ms,
        prompt_tokens: turn.prompt_tokens,
        cached_prompt_tokens: turn.cached_prompt_tokens,
        completion_tokens: turn.completion_tokens,
        stop_reason: turn.stop_reason.clone(),
        tool_calls_count: turn.tool_calls_count,
    };

    if let Some(trace_path) = state.trace_file.lock().unwrap().as_ref() {
        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(trace_path) {
            if let Ok(line) = serde_json::to_string(&trace) {
                let _ = writeln!(file, "{}", line);
            }
        }
    }

    state.turns.lock().unwrap().push(turn);
}

struct TurnParser {
    t_start: Instant,
    is_ollama: bool,
    prompt_chars: usize,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
    chunk_itl_ms: Vec<f64>,
    content: String,
    reasoning: String,
    load_duration_ms: Option<f64>,
    engine_prefill_ms: Option<f64>,
    engine_decode_ms: Option<f64>,
    prompt_tokens: Option<u64>,
    cached_prompt_tokens: u64,
    completion_tokens: Option<u64>,
    stop_reason: Option<String>,
    tool_calls_count: u32,
}

impl TurnParser {
    fn new(t_start: Instant, prompt_chars: usize, is_ollama: bool) -> Self {
        Self {
            t_start,
            is_ollama,
            prompt_chars,
            first_token_at: None,
            last_token_at: None,
            chunk_itl_ms: Vec::new(),
            content: String::new(),
            reasoning: String::new(),
            load_duration_ms: None,
            engine_prefill_ms: None,
            engine_decode_ms: None,
            prompt_tokens: None,
            cached_prompt_tokens: 0,
            completion_tokens: None,
            stop_reason: None,
            tool_calls_count: 0,
        }
    }

    fn note_token_event(&mut self) {
        let now = Instant::now();
        if self.first_token_at.is_none() {
            self.first_token_at = Some(now);
        } else if let Some(prev) = self.last_token_at {
            self.chunk_itl_ms
                .push(now.duration_since(prev).as_secs_f64() * 1000.0);
        }
        self.last_token_at = Some(now);
    }

    fn ingest_stream_line(&mut self, line: &str) {
        if line.is_empty() {
            return;
        }
        let payload = if self.is_ollama {
            line
        } else if let Some(stripped) = line.strip_prefix("data:") {
            let s = stripped.trim();
            if s == "[DONE]" {
                return;
            }
            s
        } else {
            return;
        };

        let Ok(val) = serde_json::from_str::<Value>(payload) else {
            return;
        };

        if self.is_ollama {
            let mut emitted = false;
            if let Some(msg) = val.get("message") {
                if let Some(c) = msg.get("content").and_then(|v| v.as_str()) {
                    if !c.is_empty() {
                        self.content.push_str(c);
                        emitted = true;
                    }
                }
                if let Some(r) = msg.get("thinking").and_then(|v| v.as_str()) {
                    if !r.is_empty() {
                        self.reasoning.push_str(r);
                        emitted = true;
                    }
                }
                if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                    self.tool_calls_count += tcs.len() as u32;
                    emitted = true;
                }
            } else if let Some(r) = val.get("response").and_then(|v| v.as_str()) {
                if !r.is_empty() {
                    self.content.push_str(r);
                    emitted = true;
                }
            }
            if emitted {
                self.note_token_event();
            }
            if val.get("done").and_then(|v| v.as_bool()).unwrap_or(false) {
                self.load_duration_ms = val
                    .get("load_duration")
                    .and_then(|v| v.as_u64())
                    .map(|ns| (ns as f64) / 1_000_000.0);
                self.engine_prefill_ms = val
                    .get("prompt_eval_duration")
                    .and_then(|v| v.as_u64())
                    .map(|ns| (ns as f64) / 1_000_000.0);
                self.engine_decode_ms = val
                    .get("eval_duration")
                    .and_then(|v| v.as_u64())
                    .map(|ns| (ns as f64) / 1_000_000.0);
                self.prompt_tokens = val.get("prompt_eval_count").and_then(|v| v.as_u64());
                self.completion_tokens = val.get("eval_count").and_then(|v| v.as_u64());
                self.stop_reason = val
                    .get("done_reason")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
            }
            return;
        }

        // OpenAI / llama.cpp / vLLM / MLX SSE payload
        if let Some(c0) = val
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
        {
            if let Some(fr) = c0.get("finish_reason").and_then(|v| v.as_str()) {
                self.stop_reason = Some(fr.to_string());
            }
            if let Some(delta) = c0.get("delta") {
                let mut emitted = false;
                if let Some(c) = delta.get("content").and_then(|v| v.as_str()) {
                    if !c.is_empty() {
                        self.content.push_str(c);
                        emitted = true;
                    }
                }
                for key in ["reasoning_content", "reasoning"] {
                    if let Some(r) = delta.get(key).and_then(|v| v.as_str()) {
                        if !r.is_empty() {
                            self.reasoning.push_str(r);
                            emitted = true;
                        }
                    }
                }
                if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tcs {
                        if tc.get("function").and_then(|f| f.get("name")).is_some() {
                            self.tool_calls_count += 1;
                        }
                    }
                    emitted = true;
                }
                if emitted {
                    self.note_token_event();
                }
            }
        }
        self.ingest_usage_and_timings(&val);
    }

    fn ingest_non_streaming(&mut self, val: &Value, e2e_ms: f64) {
        if let Some(c0) = val
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
        {
            if let Some(msg) = c0.get("message") {
                if let Some(c) = msg.get("content").and_then(|v| v.as_str()) {
                    self.content.push_str(c);
                }
                if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                    self.tool_calls_count = tcs.len() as u32;
                }
            }
            if let Some(fr) = c0.get("finish_reason").and_then(|v| v.as_str()) {
                self.stop_reason = Some(fr.to_string());
            }
        }
        self.ingest_usage_and_timings(val);
        if self.engine_decode_ms.is_none() {
            self.engine_decode_ms = Some(e2e_ms);
        }
    }

    fn ingest_usage_and_timings(&mut self, val: &Value) {
        if let Some(usage) = val.get("usage").and_then(|u| u.as_object()) {
            if let Some(pt) = usage.get("prompt_tokens").and_then(|v| v.as_u64()) {
                self.prompt_tokens = Some(pt);
            }
            if let Some(ct) = usage.get("completion_tokens").and_then(|v| v.as_u64()) {
                self.completion_tokens = Some(ct);
            }
            if let Some(cached) = usage
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(|v| v.as_u64())
            {
                self.cached_prompt_tokens = cached;
            }
        }
        if let Some(timings) = val.get("timings").and_then(|t| t.as_object()) {
            if let Some(p_ms) = timings.get("prompt_ms").and_then(|v| v.as_f64()) {
                self.engine_prefill_ms = Some(p_ms);
            }
            if let Some(d_ms) = timings.get("predicted_ms").and_then(|v| v.as_f64()) {
                self.engine_decode_ms = Some(d_ms);
            }
            if let Some(pn) = timings.get("prompt_n").and_then(|v| v.as_u64()) {
                let cn = timings.get("cache_n").and_then(|v| v.as_u64()).unwrap_or(0);
                self.cached_prompt_tokens = cn;
                if self.prompt_tokens.is_none() {
                    self.prompt_tokens = Some(pn + cn);
                }
            }
            if let Some(dn) = timings.get("predicted_n").and_then(|v| v.as_u64()) {
                self.completion_tokens = Some(dn);
            }
        }
    }

    fn finalize(self) -> (RawTurnCapture, String) {
        let e2e_ms = self.t_start.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = self
            .first_token_at
            .map(|t| t.duration_since(self.t_start).as_secs_f64() * 1000.0)
            .unwrap_or(e2e_ms);
        let client_decode_ms = match (self.first_token_at, self.last_token_at) {
            (Some(f), Some(l)) => l.duration_since(f).as_secs_f64() * 1000.0,
            _ => 0.0,
        };
        let text = self.content.clone();
        let turn = RawTurnCapture {
            load_duration_ms: self.load_duration_ms,
            ttft_ms,
            engine_prefill_ms: self.engine_prefill_ms,
            engine_decode_ms: self.engine_decode_ms,
            client_decode_ms,
            e2e_ms,
            chunk_itl_ms: self.chunk_itl_ms,
            prompt_tokens: self.prompt_tokens,
            cached_prompt_tokens: self.cached_prompt_tokens,
            completion_tokens: self.completion_tokens,
            reasoning_chars: self.reasoning.len(),
            content_chars: self.content.len(),
            prompt_chars: self.prompt_chars,
            stop_reason: self.stop_reason,
            tool_calls_count: self.tool_calls_count,
            from_proxy: true,
        };
        (turn, text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::post;

    #[tokio::test]
    async fn test_telemetry_proxy_intercepts_sse_and_timings() {
        // Start a mock llama.cpp OpenAI-compatible SSE server
        let mock_app = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                let sse = concat!(
                    "data: {\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\n",
                    "data: {\"choices\":[{\"delta\":{\"content\":\"world!\"},\"finish_reason\":\"stop\"}]}\n\n",
                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":25},\"timings\":{\"prompt_n\":100,\"cache_n\":20,\"prompt_ms\":10.0,\"predicted_n\":25,\"predicted_ms\":100.0}}\n\n",
                    "data: [DONE]\n\n"
                );
                (
                    [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                    sse,
                )
            }),
        );

        let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_port = mock_listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let _ = axum::serve(mock_listener, mock_app).await;
        });

        let trace_path = std::env::temp_dir().join(format!(
            "llm_bench_proxy_trace_{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&trace_path);

        let proxy = TelemetryProxy::start(
            format!("http://127.0.0.1:{}", mock_port),
            true,
            Some(trace_path.clone()),
        )
        .await
        .unwrap();

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let resp = client
            .post(format!("{}/chat/completions", proxy.openai_base_url()))
            .json(&json!({
                "model": "test-model",
                "stream": true,
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .send()
            .await
            .unwrap();
        assert!(resp.status().is_success());
        let body = resp.text().await.unwrap();
        assert!(body.contains("Hello "));
        assert!(body.contains("world!"));

        // Brief yield so background stream finalizer flushes trace
        tokio::time::sleep(Duration::from_millis(50)).await;
        let turns = proxy.captured_turns();
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].prompt_tokens, Some(120));
        assert_eq!(turns[0].cached_prompt_tokens, 20);
        assert_eq!(turns[0].completion_tokens, Some(25));
        assert_eq!(turns[0].engine_prefill_ms, Some(10.0));
        assert_eq!(turns[0].engine_decode_ms, Some(100.0));
        assert!(proxy.last_response_text().contains("Hello world!"));
        assert!(std::fs::read_to_string(&trace_path)
            .unwrap()
            .contains("\"completion_tokens\":25"));

        proxy.shutdown().await;
        let _ = std::fs::remove_file(&trace_path);
    }

    #[tokio::test]
    async fn test_telemetry_proxy_ollama_ndjson_nonstreaming_and_passthrough() {
        use axum::routing::get;

        let mock_app = Router::new()
            .route("/v1/models", get(|| async { r#"{"data":[{"id":"m1"}]}"# }))
            .route(
                "/api/chat",
                post(|| async {
                    concat!(
                        "{\"message\":{\"role\":\"assistant\",\"thinking\":\"t\",\"content\":\"Hi \",\"tool_calls\":[{\"function\":{\"name\":\"f\"}}]},\"done\":false}\n",
                        "{\"done\":true,\"done_reason\":\"stop\",\"load_duration\":5000000,\"prompt_eval_count\":30,\"prompt_eval_duration\":2000000,\"eval_count\":10,\"eval_duration\":40000000}\n"
                    )
                }),
            )
            .route(
                "/api/generate",
                post(|| async {
                    concat!(
                        "{\"response\":\"gen-ok\",\"done\":false}\n",
                        "{\"done\":true,\"prompt_eval_count\":12,\"eval_count\":4}\n"
                    )
                }),
            )
            .route(
                "/v1/chat/completions",
                post(|| async {
                    (
                        [(axum::http::header::CONTENT_TYPE, "application/json")],
                        r#"{"choices":[{"message":{"role":"assistant","content":"non-stream","tool_calls":[{"id":"1"}]},"finish_reason":"stop"}],"usage":{"prompt_tokens":20,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":4}}}"#,
                    )
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });

        let proxy = TelemetryProxy::start(format!("http://127.0.0.1:{}", port), false, None)
            .await
            .unwrap();
        let client = reqwest::Client::builder().no_proxy().build().unwrap();

        // 1. Non-inference passthrough
        let m_resp = client
            .get(format!("{}/models", proxy.openai_base_url()))
            .send()
            .await
            .unwrap();
        assert!(m_resp.text().await.unwrap().contains("m1"));
        assert!(proxy.captured_turns().is_empty());

        // 2. Ollama /api/chat NDJSON
        let _ = client
            .post(format!("{}/api/chat", proxy.ollama_base_url()))
            .json(&json!({"model": "m1", "messages": [{"role": "user", "content": "hi"}]}))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(40)).await;
        let turns = proxy.captured_turns();
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].prompt_tokens, Some(30));
        assert_eq!(turns[0].completion_tokens, Some(10));
        assert_eq!(turns[0].load_duration_ms, Some(5.0));
        assert_eq!(turns[0].tool_calls_count, 1);

        // 3. Reset trial + Ollama /api/generate
        proxy.reset_trial(None);
        assert!(proxy.captured_turns().is_empty());
        let _ = client
            .post(format!("{}/api/generate", proxy.base_url()))
            .json(&json!({"model": "m1", "prompt": "go"}))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert_eq!(proxy.captured_turns().len(), 1);
        assert_eq!(proxy.last_response_text(), "gen-ok");

        // 4. Non-streaming OpenAI /v1/chat/completions
        proxy.reset_trial(None);
        let ns = client
            .post(format!("{}/chat/completions", proxy.openai_base_url()))
            .json(&json!({"model": "m1", "stream": false, "messages": [{"role": "user", "content": "hi"}]}))
            .send()
            .await
            .unwrap();
        assert!(ns.text().await.unwrap().contains("non-stream"));
        let ns_turns = proxy.captured_turns();
        assert_eq!(ns_turns.len(), 1);
        assert_eq!(ns_turns[0].prompt_tokens, Some(20));
        assert_eq!(ns_turns[0].cached_prompt_tokens, 4);
        assert_eq!(ns_turns[0].completion_tokens, Some(5));
        assert_eq!(ns_turns[0].tool_calls_count, 1);

        proxy.shutdown().await;
    }
}

