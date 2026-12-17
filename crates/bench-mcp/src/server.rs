use anyhow::Result;
use async_trait::async_trait;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Instant;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::Mutex;
use tokio::task::JoinSet;

#[async_trait]
pub trait McpBenchmarkBackend: Send + Sync {
    async fn list_models(&self, engine_filter: Option<String>) -> Result<Value>;
    async fn get_hardware_status(&self) -> Result<Value>;
    async fn list_recipes(&self) -> Result<Value>;
    async fn list_harnesses(&self) -> Result<Value>;
    async fn run_benchmark(&self, args: Value) -> Result<Value>;
    async fn list_runs(&self, limit: usize) -> Result<Value>;
    async fn get_run_metrics(&self, run_id: &str, include_trials: bool) -> Result<Value>;
    async fn compare_runs(&self, run_ids: Vec<String>) -> Result<Value>;
    async fn inspect_output(&self, trial_id: &str, include_response: bool) -> Result<Value>;
    async fn list_suites(&self) -> Result<Value>;
    async fn import_dataset(&self, args: Value) -> Result<Value>;
    async fn annotate_result(&self, args: Value) -> Result<Value>;
    async fn list_annotations(&self, run_id: &str, min_stars: Option<u8>) -> Result<Value>;
}

/// Run the built-in MCP Server over stdin/stdout (newline-delimited JSON-RPC 2.0).
/// Dispatches requests concurrently so lightweight RPCs (`ping`, `get_hardware_status`,
/// `list_runs`) remain responsive while long-running `run_benchmark` calls execute.
pub async fn run_stdio_mcp_server(backend: Arc<dyn McpBenchmarkBackend>) -> Result<()> {
    run_mcp_io(backend, BufReader::new(tokio::io::stdin()), tokio::io::stdout()).await
}

pub(crate) async fn run_mcp_io<R, W>(
    backend: Arc<dyn McpBenchmarkBackend>,
    reader: R,
    writer: W,
) -> Result<()>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin + Send + 'static,
{
    tracing::info!("Starting built-in llm-bench MCP stdio JSON-RPC 2.0 server");
    let stdout = Arc::new(Mutex::new(writer));
    let mut lines = reader.lines();
    let mut tasks = JoinSet::new();

    while let Some(line) = lines.next_line().await? {
        // Reap finished background RPC handlers so JoinSet stays bounded
        while tasks.try_join_next().is_some() {}

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!("MCP JSON-RPC parse error: {}", e);
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {}", e) }
                });
                write_json_line(&stdout, &err_resp).await?;
                continue;
            }
        };

        let id = req.get("id").cloned();
        let method = req
            .get("method")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let params = req.get("params").cloned().unwrap_or(json!({}));

        // Notifications have no id and expect no response
        if id.is_none() || method.starts_with("notifications/") {
            tracing::debug!(method = %method, "Received MCP notification");
            continue;
        }

        let req_id = id.unwrap();
        let backend_ref = Arc::clone(&backend);
        let stdout_ref = Arc::clone(&stdout);
        tasks.spawn(async move {
            let t0 = Instant::now();
            tracing::debug!(method = %method, "Handling MCP request");
            let response = handle_rpc_request(backend_ref.as_ref(), req_id, &method, params).await;
            tracing::debug!(
                method = %method,
                elapsed_ms = t0.elapsed().as_millis() as u64,
                "Completed MCP request"
            );
            if let Err(e) = write_json_line(&stdout_ref, &response).await {
                tracing::error!(method = %method, "Failed writing MCP JSON-RPC response: {}", e);
            }
        });
    }

    // Wait for any in-flight RPC responses before exiting on stdin EOF
    while tasks.join_next().await.is_some() {}
    tracing::info!("MCP stdio server shutting down (stdin closed)");
    Ok(())
}

async fn write_json_line<W: AsyncWrite + Unpin>(
    stdout: &Arc<Mutex<W>>,
    val: &Value,
) -> Result<()> {
    let mut s = serde_json::to_string(val)?;
    s.push('\n');
    let mut guard = stdout.lock().await;
    guard.write_all(s.as_bytes()).await?;
    guard.flush().await?;
    Ok(())
}

async fn handle_rpc_request(
    backend: &dyn McpBenchmarkBackend,
    id: Value,
    method: &str,
    params: Value,
) -> Value {
    match method {
        "initialize" => {
            let client_ver = params
                .get("protocolVersion")
                .and_then(|v| v.as_str())
                .unwrap_or("2024-11-05");
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": client_ver,
                    "capabilities": {
                        "tools": { "listChanged": false },
                        "resources": { "subscribe": false, "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "llm-bench-mcp",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }
            })
        }
        "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
        "tools/list" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": { "tools": tool_definitions() }
        }),
        "tools/call" => {
            let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or(json!({}));
            match dispatch_tool_call(backend, name, args).await {
                Ok(val) => json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": [{
                            "type": "text",
                            "text": serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string())
                        }],
                        "isError": false
                    }
                }),
                Err(e) => {
                    tracing::warn!(tool = name, "MCP tool call failed: {}", e);
                    json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{ "type": "text", "text": format!("Error: {}", e) }],
                            "isError": true
                        }
                    })
                }
            }
        }
        "resources/list" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "resources": [
                    {
                        "uri": "bench://hardware",
                        "name": "Live Hardware Telemetry",
                        "description": "Current multi-GPU VRAM, utilization, power, temperature, and host CPU/RAM snapshot.",
                        "mimeType": "application/json"
                    },
                    {
                        "uri": "bench://runs",
                        "name": "Stored Benchmark Runs",
                        "description": "Recent sequential benchmark runs persisted in SQLite.",
                        "mimeType": "application/json"
                    },
                    {
                        "uri": "bench://recipes",
                        "name": "Configured Engine Recipes",
                        "description": "Saved Ollama, llama.cpp, vLLM, and MLX recipes.",
                        "mimeType": "application/json"
                    },
                    {
                        "uri": "bench://suites",
                        "name": "Saved Task Suites & Datasets",
                        "description": "Saved prompt suites and imported datasets stored in SQLite.",
                        "mimeType": "application/json"
                    }
                ]
            }
        }),
        "resources/read" => {
            let uri = params.get("uri").and_then(|v| v.as_str()).unwrap_or("");
            let res = match uri {
                "bench://hardware" => backend.get_hardware_status().await,
                "bench://runs" => backend.list_runs(25).await,
                "bench://recipes" => backend.list_recipes().await,
                "bench://suites" => backend.list_suites().await,
                other => Err(anyhow::anyhow!("Unknown resource URI: {}", other)),
            };
            match res {
                Ok(val) => json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "contents": [{
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": serde_json::to_string_pretty(&val).unwrap_or_default()
                        }]
                    }
                }),
                Err(e) => json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32002, "message": e.to_string() }
                }),
            }
        }
        other => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32601, "message": format!("Method not found: {}", other) }
        }),
    }
}

async fn dispatch_tool_call(
    backend: &dyn McpBenchmarkBackend,
    name: &str,
    args: Value,
) -> Result<Value> {
    match name {
        "list_models" => {
            let filter = args
                .get("engine")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            backend.list_models(filter).await
        }
        "get_hardware_status" => backend.get_hardware_status().await,
        "list_recipes" => backend.list_recipes().await,
        "list_harnesses" => backend.list_harnesses().await,
        "run_benchmark" => backend.run_benchmark(args).await,
        "list_runs" => {
            let limit = args
                .get("limit")
                .and_then(|v| v.as_u64())
                .unwrap_or(20)
                .clamp(1, 500) as usize;
            backend.list_runs(limit).await
        }
        "get_run_metrics" => {
            let run_id = args
                .get("run_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("Missing required argument `run_id`"))?;
            let include_trials = args
                .get("include_trials")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            backend.get_run_metrics(run_id, include_trials).await
        }
        "compare_runs" => {
            let run_ids: Vec<String> = args
                .get("run_ids")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            backend.compare_runs(run_ids).await
        }
        "inspect_output" => {
            let trial_id = args
                .get("trial_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("Missing required argument `trial_id`"))?;
            let include_response = args
                .get("include_response")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            backend.inspect_output(trial_id, include_response).await
        }
        "list_suites" => backend.list_suites().await,
        "import_dataset" => backend.import_dataset(args).await,
        "annotate_result" => backend.annotate_result(args).await,
        "list_annotations" => {
            let run_id = args
                .get("run_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("Missing required argument `run_id`"))?;
            let min_stars = args
                .get("min_stars")
                .and_then(|v| v.as_u64())
                .map(|n| n.min(5) as u8);
            backend.list_annotations(run_id, min_stars).await
        }
        other => Err(anyhow::anyhow!("Unknown MCP tool '{}'", other)),
    }
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "list_models",
            "description": "Discover local Ollama models (with resolved GGUF blob paths) and saved engine model recipes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "engine": { "type": "string", "enum": ["all", "ollama", "llamacpp", "vllm", "mlx"] }
                }
            }
        },
        {
            "name": "get_hardware_status",
            "description": "Sample live multi-GPU VRAM, compute/memory utilization, power draw, temperature, clocks, and host CPU/RAM/swap.",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "list_recipes",
            "description": "List saved Ollama, llama.cpp, vLLM, and MLX recipes.",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "list_harnesses",
            "description": "List configured agentic harnesses (Direct, OpenCode, Zed ACP, Zed Workspace, Aider, Kilo, Cline, Goose, etc.) and local install status.",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "run_benchmark",
            "description": "Run prompts sequentially against one or more Ollama or llama.cpp models, store full telemetry & isolated outputs in SQLite, and return per-trial + aggregated metrics.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_name": { "type": "string" },
                    "engine": { "type": "string", "enum": ["ollama", "llamacpp", "vllm", "mlx"], "default": "ollama" },
                    "models": { "type": "array", "items": { "type": "string" }, "description": "Model IDs (Ollama tags or GGUF paths / ollama://<tag>)" },
                    "prompts": { "type": "array", "items": { "type": "string" }, "description": "One or more prompts to run sequentially (required unless `suite_id` is given)" },
                    "suite_id": { "type": "string", "description": "Optional ID of a saved prompt suite / dataset in SQLite" },
                    "run_id": { "type": "string", "description": "Optional deterministic run ID" },
                    "mmproj": { "type": "string", "description": "Optional mmproj GGUF path for multimodal models (llama.cpp / Ollama import)" },
                    "ctx_size": { "type": "integer", "description": "Optional context length override (e.g. 8192, 32768)" },
                    "harness": { "type": "string", "default": "direct" },
                    "system_prompt": { "type": "string" },
                    "max_tokens": { "type": "integer", "default": 256 },
                    "temperature": { "type": "number", "default": 0.0 },
                    "gpu_preset": { "type": "string", "enum": ["default", "tuning"], "description": "Auto-generate hardware-tuned single/multi-GPU configuration matrix" },
                    "gpu_configs": { "type": "array", "items": { "type": "string" }, "description": "Fine-grained GPU specs (e.g. '0', '1', '0,1;split=layer;spread=true;kv=q8_0', 'cpu')" },
                    "images": { "type": "array", "items": { "type": "string" }, "description": "Optional image file paths to attach for multimodal prompts" }
                },
                "required": ["models"]
            }
        },
        {
            "name": "list_runs",
            "description": "List historical benchmark runs stored in SQLite.",
            "inputSchema": {
                "type": "object",
                "properties": { "limit": { "type": "integer", "default": 20 } }
            }
        },
        {
            "name": "get_run_metrics",
            "description": "Retrieve aggregated leaderboard, suite jobs, IF summaries, and (optionally) full per-prompt trial rows for a run_id. Set `include_trials: false` for large runs.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": { "type": "string" },
                    "include_trials": { "type": "boolean", "default": true }
                },
                "required": ["run_id"]
            }
        },
        {
            "name": "compare_runs",
            "description": "Compare aggregated metrics across multiple benchmark run IDs.",
            "inputSchema": {
                "type": "object",
                "properties": { "run_ids": { "type": "array", "items": { "type": "string" } } },
                "required": ["run_ids"]
            }
        },
        {
            "name": "inspect_output",
            "description": "Inspect a trial's isolated output folder, created workspace files, saved response.md, and user annotation (stars/note/tags).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "trial_id": { "type": "string" },
                    "include_response": { "type": "boolean", "default": true }
                },
                "required": ["trial_id"]
            }
        },
        {
            "name": "list_suites",
            "description": "List saved prompt suites and imported datasets stored in SQLite (with prompt & agentic counts).",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "import_dataset",
            "description": "Import a dataset file (.toml, .toml.template, .jsonl, .json, .csv, .tsv) into a PromptSuite, optionally saving to SQLite or writing a TOML file.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "file": { "type": "string", "description": "Path to dataset file" },
                    "name": { "type": "string", "description": "Optional suite name override" },
                    "save": { "type": "boolean", "default": false, "description": "Save into SQLite saved_configs" },
                    "out_toml": { "type": "string", "description": "Optional output TOML file path" }
                },
                "required": ["file"]
            }
        },
        {
            "name": "annotate_result",
            "description": "Save or clear a 0-5 star rating, note, and comma-separated tags for a run ('run') or result folder path/key in SQLite.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": { "type": "string" },
                    "target_key": { "type": "string", "description": "'run', relative 'models/...', or full path inside the run directory" },
                    "stars": { "type": "integer", "minimum": 0, "maximum": 5 },
                    "note": { "type": "string" },
                    "tags": { "type": "string", "description": "Comma-separated tags" },
                    "kind": { "type": "string", "enum": ["run", "trial", "coding"] }
                },
                "required": ["run_id", "target_key"]
            }
        },
        {
            "name": "list_annotations",
            "description": "List inspection star ratings, notes, and tags stored for a benchmark run.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": { "type": "string" },
                    "min_stars": { "type": "integer", "minimum": 0, "maximum": 5 }
                },
                "required": ["run_id"]
            }
        }
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBackend;

    #[async_trait]
    impl McpBenchmarkBackend for MockBackend {
        async fn list_models(&self, engine_filter: Option<String>) -> Result<Value> {
            Ok(json!({ "filter": engine_filter.unwrap_or_else(|| "all".into()) }))
        }
        async fn get_hardware_status(&self) -> Result<Value> {
            Ok(json!({ "gpus": 2 }))
        }
        async fn list_recipes(&self) -> Result<Value> {
            Ok(json!({ "recipes": [] }))
        }
        async fn list_harnesses(&self) -> Result<Value> {
            Ok(json!({ "harnesses": ["direct"] }))
        }
        async fn run_benchmark(&self, args: Value) -> Result<Value> {
            Ok(json!({ "ran": args }))
        }
        async fn list_runs(&self, limit: usize) -> Result<Value> {
            Ok(json!({ "limit": limit }))
        }
        async fn get_run_metrics(&self, run_id: &str, include_trials: bool) -> Result<Value> {
            Ok(json!({ "run_id": run_id, "include_trials": include_trials }))
        }
        async fn compare_runs(&self, run_ids: Vec<String>) -> Result<Value> {
            Ok(json!({ "compared": run_ids }))
        }
        async fn inspect_output(&self, trial_id: &str, include_response: bool) -> Result<Value> {
            Ok(json!({ "trial_id": trial_id, "include_response": include_response }))
        }
        async fn list_suites(&self) -> Result<Value> {
            Ok(json!({ "suites": [] }))
        }
        async fn import_dataset(&self, args: Value) -> Result<Value> {
            Ok(json!({ "imported": args }))
        }
        async fn annotate_result(&self, args: Value) -> Result<Value> {
            Ok(json!({ "annotated": args }))
        }
        async fn list_annotations(&self, run_id: &str, min_stars: Option<u8>) -> Result<Value> {
            Ok(json!({ "run_id": run_id, "min_stars": min_stars }))
        }
    }

    #[tokio::test]
    async fn test_mcp_server_all_methods_tools_resources_and_errors() {
        let b = MockBackend;

        let init = handle_rpc_request(
            &b,
            json!(1),
            "initialize",
            json!({"protocolVersion": "2025-03-26"}),
        )
        .await;
        assert_eq!(init["result"]["protocolVersion"], "2025-03-26");

        let ping = handle_rpc_request(&b, json!(2), "ping", json!({})).await;
        assert!(ping["result"].is_object());

        let tools = handle_rpc_request(&b, json!(3), "tools/list", json!({})).await;
        assert_eq!(tools["result"]["tools"].as_array().unwrap().len(), 13);

        let tool_cases = [
            ("list_models", json!({"engine": "ollama"})),
            ("get_hardware_status", json!({})),
            ("list_recipes", json!({})),
            ("list_harnesses", json!({})),
            ("run_benchmark", json!({"models": ["m"], "prompts": ["p"]})),
            ("list_runs", json!({"limit": 5})),
            ("get_run_metrics", json!({"run_id": "r1", "include_trials": false})),
            ("compare_runs", json!({"run_ids": ["r1", "r2"]})),
            ("inspect_output", json!({"trial_id": "t1", "include_response": false})),
            ("list_suites", json!({})),
            ("import_dataset", json!({"file": "a.jsonl", "save": false})),
            ("annotate_result", json!({"run_id": "r1", "target_key": "run", "stars": 5})),
            ("list_annotations", json!({"run_id": "r1", "min_stars": 3})),
        ];
        for (name, args) in tool_cases {
            let r = handle_rpc_request(
                &b,
                json!(10),
                "tools/call",
                json!({"name": name, "arguments": args}),
            )
            .await;
            assert_eq!(r["result"]["isError"], false, "tool {} failed", name);
        }

        // Error tool cases
        let bad_tool = handle_rpc_request(
            &b,
            json!(11),
            "tools/call",
            json!({"name": "no_such_tool", "arguments": {}}),
        )
        .await;
        assert_eq!(bad_tool["result"]["isError"], true);

        let missing_arg = handle_rpc_request(
            &b,
            json!(12),
            "tools/call",
            json!({"name": "get_run_metrics", "arguments": {}}),
        )
        .await;
        assert_eq!(missing_arg["result"]["isError"], true);

        // Resources list & read
        let rlist = handle_rpc_request(&b, json!(20), "resources/list", json!({})).await;
        assert_eq!(rlist["result"]["resources"].as_array().unwrap().len(), 4);
        for uri in ["bench://hardware", "bench://runs", "bench://recipes", "bench://suites"] {
            let rr = handle_rpc_request(&b, json!(21), "resources/read", json!({"uri": uri})).await;
            assert_eq!(rr["result"]["contents"][0]["uri"], uri);
        }
        let bad_res = handle_rpc_request(
            &b,
            json!(22),
            "resources/read",
            json!({"uri": "bench://unknown"}),
        )
        .await;
        assert!(bad_res.get("error").is_some());

        // Unknown RPC method
        let unk = handle_rpc_request(&b, json!(99), "foo/bar", json!({})).await;
        assert_eq!(unk["error"]["code"], -32601);
    }

    #[tokio::test]
    async fn test_run_mcp_io_framing_parse_error_and_notifications() {
        let input = concat!(
            "\n",
            "   \n",
            "{not valid json\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\",\"params\":{}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\",\"params\":{}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\",\"params\":{}}\n",
        );
        let (client_end, server_write) = tokio::io::duplex(64 * 1024);
        let backend: Arc<dyn McpBenchmarkBackend> = Arc::new(MockBackend);
        run_mcp_io(backend, BufReader::new(input.as_bytes()), server_write)
            .await
            .unwrap();
        let mut out_lines = Vec::new();
        let mut rdr = BufReader::new(client_end).lines();
        while let Some(line) = rdr.next_line().await.unwrap() {
            out_lines.push(serde_json::from_str::<Value>(&line).unwrap());
        }
        assert_eq!(out_lines.len(), 3);
        assert!(out_lines.iter().any(|v| v["error"]["code"] == -32700));
        assert!(out_lines.iter().any(|v| v["id"] == 1 && v["result"].is_object()));
        assert!(out_lines
            .iter()
            .any(|v| v["id"] == 2 && v["result"]["tools"].as_array().unwrap().len() == 13));
    }
}

