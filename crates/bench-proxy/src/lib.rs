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
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot, Notify};

fn lock_recover<'a, T>(m: &'a Mutex<T>, label: &str) -> MutexGuard<'a, T> {
    m.lock().unwrap_or_else(|e| {
        tracing::warn!("Proxy mutex '{}' was poisoned; recovering inner state", label);
        e.into_inner()
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InferenceProtocol {
    Ollama,
    OpenAiChat,
    OpenAiResponses,
    AnthropicMessages,
}

fn classify_inference_path(path: &str) -> Option<InferenceProtocol> {
    if path == "/api/chat" || path == "/api/generate" {
        Some(InferenceProtocol::Ollama)
    } else if path.ends_with("/chat/completions") || path.ends_with("/completions") {
        Some(InferenceProtocol::OpenAiChat)
    } else if path.ends_with("/responses") {
        Some(InferenceProtocol::OpenAiResponses)
    } else if path.ends_with("/messages") {
        Some(InferenceProtocol::AnthropicMessages)
    } else {
        None
    }
}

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
    trial_epoch: Arc<AtomicU64>,
    in_flight: Arc<AtomicUsize>,
    in_flight_notify: Arc<Notify>,
}

struct InFlightGuard {
    in_flight: Arc<AtomicUsize>,
    notify: Arc<Notify>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if self.in_flight.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.notify.notify_waiters();
        }
    }
}

impl ProxyState {
    fn enter_in_flight(&self) -> InFlightGuard {
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        InFlightGuard {
            in_flight: Arc::clone(&self.in_flight),
            notify: Arc::clone(&self.in_flight_notify),
        }
    }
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
            trial_epoch: Arc::new(AtomicU64::new(1)),
            in_flight: Arc::new(AtomicUsize::new(0)),
            in_flight_notify: Arc::new(Notify::new()),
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

    /// Advance the trial epoch so any lingering in-flight stream from a previous timed-out
    /// trial cannot contaminate the new trial's captured turns or trace file.
    pub fn reset_trial(&self, trace_file: Option<PathBuf>) {
        self.state.trial_epoch.fetch_add(1, Ordering::AcqRel);
        lock_recover(&self.state.turns, "turns").clear();
        *lock_recover(&self.state.trace_file, "trace_file") = trace_file;
        lock_recover(&self.state.last_response_text, "last_response_text").clear();
    }

    /// Wait until all in-flight streaming finalizers have flushed their turn records
    /// (up to `timeout`), eliminating races between harness exit and `captured_turns()`.
    pub async fn drain_in_flight(&self, timeout: Duration) {
        let wait_fut = async {
            loop {
                let notified = self.state.in_flight_notify.notified();
                if self.state.in_flight.load(Ordering::Acquire) == 0 {
                    return;
                }
                notified.await;
            }
        };
        if tokio::time::timeout(timeout, wait_fut).await.is_err() {
            let remaining = self.state.in_flight.load(Ordering::Acquire);
            if remaining > 0 {
                tracing::warn!(
                    "Timed out waiting for {} in-flight proxy stream(s) to finalize",
                    remaining
                );
            }
        }
    }

    pub fn captured_turns(&self) -> Vec<RawTurnCapture> {
        lock_recover(&self.state.turns, "turns").clone()
    }

    pub fn last_response_text(&self) -> String {
        lock_recover(&self.state.last_response_text, "last_response_text").clone()
    }

    pub async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        let _ = self.task.await;
    }
}

async fn proxy_handler(State(state): State<ProxyState>, req: Request) -> Response {
    let req_epoch = state.trial_epoch.load(Ordering::Acquire);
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
            tracing::warn!("Proxy failed reading client request body for {}: {}", path, e);
            return (StatusCode::BAD_REQUEST, format!("Failed reading request body: {}", e))
                .into_response();
        }
    };

    let protocol = classify_inference_path(&path);

    // Optionally augment streaming OpenAI request to guarantee exact usage & llama.cpp timings
    let (forward_body, prompt_chars) = if let Some(proto) = protocol {
        if !body_bytes.is_empty() {
            augment_inference_body(&body_bytes, proto, state.upstream_is_llamacpp)
        } else {
            (body_bytes, 0)
        }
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
            tracing::warn!("Proxy upstream {} unreachable: {}", upstream_url, e);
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
        resp_headers.append(name.clone(), val.clone());
    }

    let Some(protocol) = protocol else {
        let bytes = match upstream_resp.bytes().await {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!("Proxy failed reading passthrough body from {}: {}", upstream_url, e);
                Bytes::new()
            }
        };
        let mut resp = (status, bytes).into_response();
        *resp.headers_mut() = resp_headers;
        return resp;
    };

    // Never record HTTP 4xx/5xx error responses as valid benchmark turns
    if !status.is_success() {
        tracing::warn!(
            "Upstream {} returned HTTP {} for inference path {}; skipping turn capture",
            upstream_url,
            status,
            path
        );
        let bytes = match upstream_resp.bytes().await {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!("Proxy failed reading error body from {}: {}", upstream_url, e);
                Bytes::new()
            }
        };
        let mut resp = (status, bytes).into_response();
        *resp.headers_mut() = resp_headers;
        return resp;
    }

    let content_type = upstream_resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    let is_streaming = content_type.contains("event-stream")
        || content_type.contains("ndjson")
        || (protocol == InferenceProtocol::Ollama && !content_type.contains("application/json"));

    if !is_streaming {
        let _guard = state.enter_in_flight();
        let bytes = match upstream_resp.bytes().await {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!("Proxy failed reading non-streaming body from {}: {}", upstream_url, e);
                Bytes::new()
            }
        };
        let e2e_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let mut parser = TurnParser::new(t_start, prompt_chars, protocol);
        match serde_json::from_slice::<Value>(&bytes) {
            Ok(val) => parser.ingest_non_streaming(&val, e2e_ms),
            Err(e) => tracing::debug!("Non-streaming body from {} was not valid JSON: {}", path, e),
        }
        let (turn, text) = parser.finalize();
        record_turn(&state, req_epoch, &path, status.as_u16(), turn, text).await;

        let mut resp = (status, bytes).into_response();
        *resp.headers_mut() = resp_headers;
        return resp;
    }

    // Streaming pass-through: forward each chunk immediately via mpsc channel while instrumenting!
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    let mut upstream_stream = upstream_resp.bytes_stream();
    let state_bg = state.clone();
    let status_u16 = status.as_u16();
    let guard = state.enter_in_flight();

    tokio::spawn(async move {
        let _guard = guard;
        let mut parser = TurnParser::new(t_start, prompt_chars, protocol);
        let mut line_buf = Vec::<u8>::new();

        while let Some(chunk_res) = upstream_stream.next().await {
            match chunk_res {
                Ok(chunk) => {
                    let chunk_now = Instant::now();
                    // Forward to harness immediately before parsing
                    let client_closed = tx.send(Ok(chunk.clone())).await.is_err();
                    line_buf.extend_from_slice(&chunk);

                    let mut consumed = 0_usize;
                    let mut chunk_emitted = false;
                    while let Some(rel_pos) = line_buf[consumed..].iter().position(|&b| b == b'\n') {
                        let line_end = consumed + rel_pos;
                        let s = String::from_utf8_lossy(&line_buf[consumed..line_end]);
                        if parser.ingest_stream_line(s.trim()) {
                            chunk_emitted = true;
                        }
                        consumed = line_end + 1;
                    }
                    if consumed > 0 {
                        line_buf.drain(..consumed);
                    }
                    if chunk_emitted {
                        parser.note_token_event(chunk_now);
                    }
                    if client_closed {
                        break;
                    }
                }
                Err(e) => {
                    tracing::warn!("Upstream stream error on {}: {}", path, e);
                    let _ = tx.send(Err(std::io::Error::other(e.to_string()))).await;
                    break;
                }
            }
        }
        if !line_buf.is_empty() {
            let now = Instant::now();
            let s = String::from_utf8_lossy(&line_buf);
            if parser.ingest_stream_line(s.trim()) {
                parser.note_token_event(now);
            }
        }

        let (turn, text) = parser.finalize();
        record_turn(&state_bg, req_epoch, &path, status_u16, turn, text).await;
    });

    let stream = futures::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    });
    let mut resp = Response::new(Body::from_stream(stream));
    *resp.status_mut() = status;
    *resp.headers_mut() = resp_headers;
    resp
}

fn extract_prompt_text_chars(val: &Value) -> Option<usize> {
    let mut total = 0_usize;
    let mut found = false;

    if let Some(sys) = val.get("system") {
        if let Some(s) = sys.as_str() {
            total += s.len();
            found = true;
        } else if let Some(arr) = sys.as_array() {
            for item in arr {
                if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                    total += t.len();
                    found = true;
                }
            }
        }
    }

    if let Some(msgs) = val.get("messages").and_then(|m| m.as_array()) {
        for m in msgs {
            if let Some(c) = m.get("content") {
                if let Some(s) = c.as_str() {
                    total += s.len();
                    found = true;
                } else if let Some(parts) = c.as_array() {
                    for p in parts {
                        if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                            total += t.len();
                            found = true;
                        }
                    }
                }
            }
        }
    }

    if let Some(input) = val.get("input") {
        if let Some(s) = input.as_str() {
            total += s.len();
            found = true;
        } else if let Some(arr) = input.as_array() {
            for item in arr {
                if let Some(c) = item.get("content").and_then(|v| v.as_str()) {
                    total += c.len();
                    found = true;
                }
            }
        }
    }

    if let Some(p) = val.get("prompt").and_then(|p| p.as_str()) {
        total += p.len();
        found = true;
    }

    if found {
        Some(total)
    } else {
        None
    }
}

fn augment_inference_body(
    body: &Bytes,
    protocol: InferenceProtocol,
    upstream_is_llamacpp: bool,
) -> (Bytes, usize) {
    let Ok(mut val) = serde_json::from_slice::<Value>(body) else {
        return (body.clone(), body.len());
    };
    let prompt_chars = extract_prompt_text_chars(&val).unwrap_or(body.len());

    if protocol == InferenceProtocol::OpenAiChat {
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

async fn record_turn(
    state: &ProxyState,
    req_epoch: u64,
    path: &str,
    status: u16,
    turn: RawTurnCapture,
    response_text: String,
) {
    if state.trial_epoch.load(Ordering::Acquire) != req_epoch {
        tracing::debug!(
            "Discarding proxy turn on {} from stale trial epoch {}",
            path,
            req_epoch
        );
        return;
    }

    if !response_text.is_empty() {
        *lock_recover(&state.last_response_text, "last_response_text") = response_text;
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

    let trace_path_opt = lock_recover(&state.trace_file, "trace_file").clone();
    lock_recover(&state.turns, "turns").push(turn);

    if let Some(trace_path) = trace_path_opt {
        match serde_json::to_string(&trace) {
            Ok(mut line) => {
                line.push('\n');
                match tokio::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&trace_path)
                    .await
                {
                    Ok(mut file) => {
                        if let Err(e) = file.write_all(line.as_bytes()).await {
                            tracing::warn!(
                                "Failed writing proxy trace to {}: {}",
                                trace_path.display(),
                                e
                            );
                        } else if let Err(e) = file.flush().await {
                            tracing::warn!(
                                "Failed flushing proxy trace to {}: {}",
                                trace_path.display(),
                                e
                            );
                        }
                    }
                    Err(e) => {
                        tracing::warn!(
                            "Failed opening proxy trace file {}: {}",
                            trace_path.display(),
                            e
                        );
                    }
                }
            }
            Err(e) => tracing::warn!("Failed serializing proxy trace record: {}", e),
        }
    }
}

struct TurnParser {
    t_start: Instant,
    protocol: InferenceProtocol,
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
    seen_openai_tool_indices: BTreeSet<usize>,
}

impl TurnParser {
    fn new(t_start: Instant, prompt_chars: usize, protocol: InferenceProtocol) -> Self {
        Self {
            t_start,
            protocol,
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
            seen_openai_tool_indices: BTreeSet::new(),
        }
    }

    fn note_token_event(&mut self, now: Instant) {
        if self.first_token_at.is_none() {
            self.first_token_at = Some(now);
        } else if let Some(prev) = self.last_token_at {
            self.chunk_itl_ms
                .push(now.duration_since(prev).as_secs_f64() * 1000.0);
        }
        self.last_token_at = Some(now);
    }

    /// Parse a single SSE/NDJSON line. Returns `true` if the line emitted any token/tool delta.
    fn ingest_stream_line(&mut self, line: &str) -> bool {
        if line.is_empty() {
            return false;
        }
        let payload = if self.protocol == InferenceProtocol::Ollama {
            line
        } else if let Some(stripped) = line.strip_prefix("data:") {
            let s = stripped.trim();
            if s == "[DONE]" {
                return false;
            }
            s
        } else {
            return false;
        };

        let val = match serde_json::from_str::<Value>(payload) {
            Ok(v) => v,
            Err(e) => {
                tracing::debug!("Proxy skipped malformed stream JSON line: {}", e);
                return false;
            }
        };

        match self.protocol {
            InferenceProtocol::Ollama => self.ingest_ollama_frame(&val),
            InferenceProtocol::OpenAiChat => self.ingest_openai_chat_frame(&val),
            InferenceProtocol::OpenAiResponses => self.ingest_openai_responses_frame(&val),
            InferenceProtocol::AnthropicMessages => self.ingest_anthropic_frame(&val),
        }
    }

    fn ingest_ollama_frame(&mut self, val: &Value) -> bool {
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
                if !tcs.is_empty() {
                    self.tool_calls_count += tcs.len() as u32;
                    emitted = true;
                }
            }
        } else if let Some(r) = val.get("response").and_then(|v| v.as_str()) {
            if !r.is_empty() {
                self.content.push_str(r);
                emitted = true;
            }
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
        emitted
    }

    fn ingest_openai_chat_frame(&mut self, val: &Value) -> bool {
        let mut emitted = false;
        if let Some(c0) = val
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
        {
            if let Some(fr) = c0.get("finish_reason").and_then(|v| v.as_str()) {
                self.stop_reason = Some(fr.to_string());
            }
            if let Some(delta) = c0.get("delta") {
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
                            break;
                        }
                    }
                }
                if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tcs {
                        if let Some(idx) = tc.get("index").and_then(|v| v.as_u64()) {
                            if self.seen_openai_tool_indices.insert(idx as usize) {
                                self.tool_calls_count += 1;
                            }
                        } else if tc
                            .get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(|n| n.as_str())
                            .map(|s| !s.is_empty())
                            .unwrap_or(false)
                        {
                            self.tool_calls_count += 1;
                        }
                    }
                    if !tcs.is_empty() {
                        emitted = true;
                    }
                }
            } else if let Some(text) = c0.get("text").and_then(|v| v.as_str()) {
                // Legacy `/v1/completions` SSE chunk
                if !text.is_empty() {
                    self.content.push_str(text);
                    emitted = true;
                }
            }
        }
        self.ingest_usage_and_timings(val);
        emitted
    }

    fn ingest_openai_responses_frame(&mut self, val: &Value) -> bool {
        let mut emitted = false;
        let ev_type = val.get("type").and_then(|v| v.as_str()).unwrap_or("");
        match ev_type {
            "response.output_text.delta" => {
                if let Some(d) = val.get("delta").and_then(|v| v.as_str()) {
                    if !d.is_empty() {
                        self.content.push_str(d);
                        emitted = true;
                    }
                }
            }
            "response.reasoning.delta" | "response.reasoning_summary_text.delta" => {
                if let Some(d) = val.get("delta").and_then(|v| v.as_str()) {
                    if !d.is_empty() {
                        self.reasoning.push_str(d);
                        emitted = true;
                    }
                }
            }
            "response.output_item.added" => {
                if val
                    .pointer("/item/type")
                    .and_then(|v| v.as_str())
                    == Some("function_call")
                {
                    self.tool_calls_count += 1;
                    emitted = true;
                }
            }
            "response.function_call_arguments.delta" => {
                emitted = true;
            }
            "response.completed" | "response.incomplete" => {
                if let Some(resp) = val.get("response") {
                    if let Some(st) = resp.get("status").and_then(|v| v.as_str()) {
                        self.stop_reason = Some(st.to_string());
                    }
                    self.ingest_responses_usage(resp);
                }
            }
            _ => {}
        }
        emitted
    }

    fn ingest_responses_usage(&mut self, resp: &Value) {
        if let Some(usage) = resp.get("usage").and_then(|u| u.as_object()) {
            if let Some(pt) = usage.get("input_tokens").and_then(|v| v.as_u64()) {
                self.prompt_tokens = Some(pt);
            }
            if let Some(ct) = usage.get("output_tokens").and_then(|v| v.as_u64()) {
                self.completion_tokens = Some(ct);
            }
            if let Some(cached) = usage
                .get("input_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(|v| v.as_u64())
            {
                self.cached_prompt_tokens = cached;
            }
        }
    }

    fn ingest_anthropic_frame(&mut self, val: &Value) -> bool {
        let mut emitted = false;
        let ev_type = val.get("type").and_then(|v| v.as_str()).unwrap_or("");
        match ev_type {
            "message_start" => {
                if let Some(usage) = val.pointer("/message/usage").and_then(|u| u.as_object()) {
                    let input = usage.get("input_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                    let cache_read = usage
                        .get("cache_read_input_tokens")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    let cache_create = usage
                        .get("cache_creation_input_tokens")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    if input > 0 || cache_read > 0 || cache_create > 0 {
                        self.prompt_tokens = Some(input + cache_read + cache_create);
                        self.cached_prompt_tokens = cache_read;
                    }
                    if let Some(out) = usage.get("output_tokens").and_then(|v| v.as_u64()) {
                        if out > 0 {
                            self.completion_tokens = Some(out);
                        }
                    }
                }
            }
            "content_block_start" => {
                if val
                    .pointer("/content_block/type")
                    .and_then(|v| v.as_str())
                    == Some("tool_use")
                {
                    self.tool_calls_count += 1;
                    emitted = true;
                }
            }
            "content_block_delta" => {
                if let Some(delta) = val.get("delta") {
                    match delta.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                        "text_delta" => {
                            if let Some(t) = delta.get("text").and_then(|v| v.as_str()) {
                                if !t.is_empty() {
                                    self.content.push_str(t);
                                    emitted = true;
                                }
                            }
                        }
                        "thinking_delta" => {
                            if let Some(t) = delta.get("thinking").and_then(|v| v.as_str()) {
                                if !t.is_empty() {
                                    self.reasoning.push_str(t);
                                    emitted = true;
                                }
                            }
                        }
                        "input_json_delta" => {
                            emitted = true;
                        }
                        _ => {}
                    }
                }
            }
            "message_delta" => {
                if let Some(sr) = val.pointer("/delta/stop_reason").and_then(|v| v.as_str()) {
                    self.stop_reason = Some(sr.to_string());
                }
                if let Some(out) = val.pointer("/usage/output_tokens").and_then(|v| v.as_u64()) {
                    self.completion_tokens = Some(out);
                }
            }
            _ => {}
        }
        emitted
    }

    fn ingest_non_streaming(&mut self, val: &Value, e2e_ms: f64) {
        match self.protocol {
            InferenceProtocol::Ollama => {
                self.ingest_ollama_frame(val);
            }
            InferenceProtocol::AnthropicMessages => {
                if let Some(blocks) = val.get("content").and_then(|c| c.as_array()) {
                    for b in blocks {
                        match b.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                            "text" => {
                                if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                    self.content.push_str(t);
                                }
                            }
                            "thinking" => {
                                if let Some(t) = b.get("thinking").and_then(|v| v.as_str()) {
                                    self.reasoning.push_str(t);
                                }
                            }
                            "tool_use" => {
                                self.tool_calls_count += 1;
                            }
                            _ => {}
                        }
                    }
                }
                if let Some(sr) = val.get("stop_reason").and_then(|v| v.as_str()) {
                    self.stop_reason = Some(sr.to_string());
                }
                if let Some(usage) = val.get("usage").and_then(|u| u.as_object()) {
                    let input = usage.get("input_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                    let cache_read = usage
                        .get("cache_read_input_tokens")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    let cache_create = usage
                        .get("cache_creation_input_tokens")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    if input > 0 || cache_read > 0 || cache_create > 0 {
                        self.prompt_tokens = Some(input + cache_read + cache_create);
                        self.cached_prompt_tokens = cache_read;
                    }
                    if let Some(out) = usage.get("output_tokens").and_then(|v| v.as_u64()) {
                        self.completion_tokens = Some(out);
                    }
                }
            }
            InferenceProtocol::OpenAiResponses => {
                if let Some(outputs) = val.get("output").and_then(|o| o.as_array()) {
                    for item in outputs {
                        match item.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                            "function_call" => self.tool_calls_count += 1,
                            "message" => {
                                if let Some(parts) = item.get("content").and_then(|c| c.as_array())
                                {
                                    for p in parts {
                                        if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                                            self.content.push_str(t);
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if let Some(st) = val.get("status").and_then(|v| v.as_str()) {
                    self.stop_reason = Some(st.to_string());
                }
                self.ingest_responses_usage(val);
            }
            InferenceProtocol::OpenAiChat => {
                if let Some(c0) = val
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                {
                    if let Some(msg) = c0.get("message") {
                        if let Some(c) = msg.get("content").and_then(|v| v.as_str()) {
                            self.content.push_str(c);
                        }
                        for key in ["reasoning_content", "reasoning"] {
                            if let Some(r) = msg.get(key).and_then(|v| v.as_str()) {
                                if !r.is_empty() {
                                    self.reasoning.push_str(r);
                                    break;
                                }
                            }
                        }
                        if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                            self.tool_calls_count = tcs.len() as u32;
                        }
                    } else if let Some(text) = c0.get("text").and_then(|v| v.as_str()) {
                        self.content.push_str(text);
                    }
                    if let Some(fr) = c0.get("finish_reason").and_then(|v| v.as_str()) {
                        self.stop_reason = Some(fr.to_string());
                    }
                }
                self.ingest_usage_and_timings(val);
            }
        }

        // For non-streaming responses without engine-split prefill/decode timings, attribute wall
        // time to decode and zero prefill so `prefill_ms + decode_ms` never double-counts `e2e_ms`.
        if self.engine_decode_ms.is_none() {
            if self.engine_prefill_ms.is_none() {
                self.engine_prefill_ms = Some(0.0);
            }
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
            server_startup_ms: None,
            load_duration_ms: self.load_duration_ms,
            load_excluded_from_ttft: false,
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

        // Wait deterministically for background stream finalizer to flush trace (no sleep race!)
        proxy.drain_in_flight(Duration::from_secs(2)).await;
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
        proxy.drain_in_flight(Duration::from_secs(2)).await;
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
        proxy.drain_in_flight(Duration::from_secs(2)).await;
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
        assert_eq!(ns_turns[0].engine_prefill_ms, Some(0.0));

        proxy.shutdown().await;
    }

    #[tokio::test]
    async fn test_proxy_anthropic_responses_4xx_skip_and_tool_call_dedup() {
        let mock_app = Router::new()
            .route(
                "/v1/messages",
                post(|| async {
                    let sse = concat!(
                        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":80,\"cache_read_input_tokens\":20,\"output_tokens\":0}}}\n\n",
                        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_1\",\"name\":\"read\"}}\n\n",
                        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"plan\"}}\n\n",
                        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"text_delta\",\"text\":\"done\"}}\n\n",
                        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":14}}\n\n"
                    );
                    ([(axum::http::header::CONTENT_TYPE, "text/event-stream")], sse)
                }),
            )
            .route(
                "/v1/responses",
                post(|| async {
                    let sse = concat!(
                        "data: {\"type\":\"response.output_item.added\",\"item\":{\"type\":\"function_call\"}}\n\n",
                        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"resp-ok\"}\n\n",
                        "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":40,\"output_tokens\":9,\"input_tokens_details\":{\"cached_tokens\":10}}}}\n\n"
                    );
                    ([(axum::http::header::CONTENT_TYPE, "text/event-stream")], sse)
                }),
            )
            .route(
                "/v1/chat/completions",
                post(|body: String| async move {
                    if body.contains("FAIL_ME") {
                        return (StatusCode::INTERNAL_SERVER_ERROR, "upstream error").into_response();
                    }
                    // Multi-chunk streamed tool_calls with empty name on arg chunks must count as 1 tool call
                    let sse = concat!(
                        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c0\",\"function\":{\"name\":\"ls\",\"arguments\":\"{\"}}]}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"\",\"arguments\":\"\\\"a\\\":1\"}}]}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"\",\"arguments\":\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
                        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":15,\"completion_tokens\":6}}\n\n",
                        "data: [DONE]\n\n"
                    );
                    ([(axum::http::header::CONTENT_TYPE, "text/event-stream")], sse).into_response()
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

        // 1. Anthropic /v1/messages SSE
        let r1 = client
            .post(format!("{}/v1/messages", proxy.base_url()))
            .json(&json!({"model":"claude","messages":[{"role":"user","content":"hi"}]}))
            .send()
            .await
            .unwrap();
        assert!(r1.status().is_success());
        let _ = r1.text().await.unwrap();
        proxy.drain_in_flight(Duration::from_secs(2)).await;
        let t1 = proxy.captured_turns();
        assert_eq!(t1.len(), 1);
        assert_eq!(t1[0].prompt_tokens, Some(100)); // 80 + 20 cache_read
        assert_eq!(t1[0].cached_prompt_tokens, 20);
        assert_eq!(t1[0].completion_tokens, Some(14));
        assert_eq!(t1[0].tool_calls_count, 1);
        assert_eq!(t1[0].stop_reason.as_deref(), Some("end_turn"));

        // 2. OpenAI /v1/responses SSE
        proxy.reset_trial(None);
        let r2 = client
            .post(format!("{}/responses", proxy.openai_base_url()))
            .json(&json!({"model":"codex","input":"hi"}))
            .send()
            .await
            .unwrap();
        assert!(r2.status().is_success());
        let _ = r2.text().await.unwrap();
        proxy.drain_in_flight(Duration::from_secs(2)).await;
        let t2 = proxy.captured_turns();
        assert_eq!(t2.len(), 1);
        assert_eq!(t2[0].prompt_tokens, Some(40));
        assert_eq!(t2[0].cached_prompt_tokens, 10);
        assert_eq!(t2[0].completion_tokens, Some(9));
        assert_eq!(t2[0].tool_calls_count, 1);

        // 3. HTTP 500 error must NOT be recorded as a turn
        proxy.reset_trial(None);
        let r3 = client
            .post(format!("{}/chat/completions", proxy.openai_base_url()))
            .json(&json!({"model":"m","stream":true,"messages":[{"role":"user","content":"FAIL_ME"}]}))
            .send()
            .await
            .unwrap();
        assert_eq!(r3.status(), StatusCode::INTERNAL_SERVER_ERROR);
        proxy.drain_in_flight(Duration::from_secs(2)).await;
        assert!(proxy.captured_turns().is_empty());

        // 4. Multi-chunk OpenAI tool_calls counted once (by index)
        let r4 = client
            .post(format!("{}/chat/completions", proxy.openai_base_url()))
            .json(&json!({"model":"m","stream":true,"messages":[{"role":"user","content":"ok"}]}))
            .send()
            .await
            .unwrap();
        let _ = r4.text().await.unwrap();
        proxy.drain_in_flight(Duration::from_secs(2)).await;
        let t4 = proxy.captured_turns();
        assert_eq!(t4.len(), 1);
        assert_eq!(t4[0].tool_calls_count, 1);

        proxy.shutdown().await;
    }

    #[test]
    fn test_turn_parser_non_streaming_and_prompt_chars() {
        assert_eq!(extract_prompt_text_chars(&json!({})), None);
        assert_eq!(extract_prompt_text_chars(&json!({"system": "abc"})), Some(3));
        assert_eq!(
            extract_prompt_text_chars(&json!({
                "system": [{"type": "text", "text": "ab"}],
                "messages": [{"role": "user", "content": [{"type": "text", "text": "cde"}]}],
                "input": [{"role": "user", "content": "fg"}],
                "prompt": "hij"
            })),
            Some(10)
        );
        assert_eq!(extract_prompt_text_chars(&json!({"input": "hello"})), Some(5));

        let now = Instant::now();
        // Anthropic non-streaming
        let mut p_anth = TurnParser::new(now, 10, InferenceProtocol::AnthropicMessages);
        p_anth.ingest_non_streaming(
            &json!({
                "content": [
                    {"type": "thinking", "thinking": "hmm"},
                    {"type": "text", "text": "ans"},
                    {"type": "tool_use", "id": "t1", "name": "ls", "input": {}},
                    {"type": "other"}
                ],
                "stop_reason": "tool_use",
                "usage": {
                    "input_tokens": 10,
                    "cache_read_input_tokens": 5,
                    "cache_creation_input_tokens": 2,
                    "output_tokens": 7
                }
            }),
            50.0,
        );
        assert_eq!(p_anth.content, "ans");
        assert_eq!(p_anth.reasoning, "hmm");
        assert_eq!(p_anth.tool_calls_count, 1);
        assert_eq!(p_anth.prompt_tokens, Some(17));
        assert_eq!(p_anth.cached_prompt_tokens, 5);
        assert_eq!(p_anth.completion_tokens, Some(7));
        assert_eq!(p_anth.stop_reason.as_deref(), Some("tool_use"));
        assert!(p_anth.ingest_anthropic_frame(&json!({
            "type": "content_block_delta",
            "delta": {"type": "thinking_delta", "thinking": "more"}
        })));
        assert!(p_anth.ingest_anthropic_frame(&json!({
            "type": "content_block_delta",
            "delta": {"type": "input_json_delta", "partial_json": "{}"}
        })));
        assert!(!p_anth.ingest_anthropic_frame(&json!({"type": "ping"})));

        // OpenAI Responses non-streaming & streaming edge frames
        let mut p_resp = TurnParser::new(now, 10, InferenceProtocol::OpenAiResponses);
        p_resp.ingest_non_streaming(
            &json!({
                "output": [
                    {"type": "function_call", "name": "run"},
                    {"type": "message", "content": [{"type": "output_text", "text": "done"}]},
                    {"type": "other"}
                ],
                "status": "completed",
                "usage": {"input_tokens": 12, "output_tokens": 4}
            }),
            25.0,
        );
        assert_eq!(p_resp.tool_calls_count, 1);
        assert_eq!(p_resp.content, "done");
        assert_eq!(p_resp.stop_reason.as_deref(), Some("completed"));
        assert!(p_resp.ingest_openai_responses_frame(&json!({
            "type": "response.reasoning.delta",
            "delta": "step"
        })));
        assert!(p_resp.ingest_openai_responses_frame(&json!({
            "type": "response.function_call_arguments.delta",
            "delta": "{"
        })));
        assert!(!p_resp.ingest_openai_responses_frame(&json!({"type": "unknown"})));

        // OpenAI Chat non-streaming & streaming edge frames
        let mut p_chat = TurnParser::new(now, 10, InferenceProtocol::OpenAiChat);
        p_chat.ingest_non_streaming(
            &json!({
                "choices": [{
                    "message": {
                        "content": "hi",
                        "reasoning_content": "plan",
                        "tool_calls": [{"id": "1", "function": {"name": "f"}}]
                    },
                    "finish_reason": "tool_calls"
                }]
            }),
            30.0,
        );
        assert_eq!(p_chat.content, "hi");
        assert_eq!(p_chat.reasoning, "plan");
        assert_eq!(p_chat.tool_calls_count, 1);
        assert_eq!(p_chat.stop_reason.as_deref(), Some("tool_calls"));
        assert!(p_chat.ingest_openai_chat_frame(&json!({
            "choices": [{"delta": {"reasoning_content": "r", "tool_calls": [{"function": {"name": "g"}}]}}]
        })));
        assert!(p_chat.ingest_openai_chat_frame(&json!({
            "choices": [{"text": "legacy"}]
        })));
        let mut p_legacy = TurnParser::new(now, 10, InferenceProtocol::OpenAiChat);
        p_legacy.ingest_non_streaming(&json!({"choices": [{"text": "old"}]}), 10.0);
        assert_eq!(p_legacy.content, "old");

        // Ollama non-streaming branch
        let mut p_ol = TurnParser::new(now, 10, InferenceProtocol::Ollama);
        p_ol.ingest_non_streaming(&json!({"message": {"content": "yo"}, "done": true}), 10.0);
        assert_eq!(p_ol.content, "yo");
    }
}

