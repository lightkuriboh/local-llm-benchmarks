use anyhow::{anyhow, Context, Result};
use bench_core::McpServerConfig;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::process::Stdio;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolDescriptor {
    pub server_name: String,
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

impl McpToolDescriptor {
    /// Convert MCP tool definition into OpenAI/Ollama function-calling `tools` JSON schema.
    pub fn to_openai_tool(&self) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            }
        })
    }
}

/// Pure-Rust stdio JSON-RPC 2.0 MCP client for connecting to external tool servers
/// during direct tool-calling benchmark trials.
pub struct McpClient {
    server_name: String,
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    stderr_ring: Arc<Mutex<VecDeque<String>>>,
    next_id: AtomicI64,
}

impl McpClient {
    pub async fn connect(cfg: &McpServerConfig) -> Result<Self> {
        tracing::info!(
            "Connecting to MCP server '{}' ({} {:?})",
            cfg.name,
            cfg.command,
            cfg.args
        );
        let mut cmd = Command::new(&cfg.command);
        cmd.args(&cfg.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        for (k, v) in &cfg.env {
            cmd.env(k, v);
        }
        let mut child = cmd
            .spawn()
            .with_context(|| format!("Failed spawning MCP server '{}' ({})", cfg.name, cfg.command))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow!("MCP server stdin unavailable"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("MCP server stdout unavailable"))?;

        let stderr_ring = Arc::new(Mutex::new(VecDeque::<String>::with_capacity(40)));
        if let Some(stderr) = child.stderr.take() {
            let ring_bg = Arc::clone(&stderr_ring);
            let name_bg = cfg.name.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    tracing::debug!(mcp_server = %name_bg, "stderr: {}", line);
                    let mut guard = ring_bg.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.len() >= 40 {
                        guard.pop_front();
                    }
                    guard.push_back(line);
                }
            });
        }

        let mut client = Self {
            server_name: cfg.name.clone(),
            child,
            stdin: Some(stdin),
            stdout: BufReader::new(stdout),
            stderr_ring,
            next_id: AtomicI64::new(1),
        };

        let _init = client
            .request(
                "initialize",
                json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {
                        "name": "llm-bench",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
            )
            .await?;

        client
            .notify("notifications/initialized", json!({}))
            .await?;

        tracing::debug!("MCP server '{}' initialized successfully", cfg.name);
        Ok(client)
    }

    fn stderr_tail(&self) -> String {
        let guard = self.stderr_ring.lock().unwrap_or_else(|e| e.into_inner());
        guard.iter().cloned().collect::<Vec<_>>().join("\n")
    }

    pub async fn list_tools(&mut self) -> Result<Vec<McpToolDescriptor>> {
        let res = self.request("tools/list", json!({})).await?;
        let tools = res
            .get("tools")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let mut out = Vec::with_capacity(tools.len());
        for t in tools {
            let name = t
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if name.is_empty() {
                continue;
            }
            let description = t
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let input_schema = t
                .get("inputSchema")
                .cloned()
                .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
            out.push(McpToolDescriptor {
                server_name: self.server_name.clone(),
                name,
                description,
                input_schema,
            });
        }
        Ok(out)
    }

    pub async fn call_tool(&mut self, name: &str, arguments: Value) -> Result<String> {
        tracing::debug!(mcp_server = %self.server_name, tool = name, "Calling MCP tool");
        let res = self
            .request(
                "tools/call",
                json!({
                    "name": name,
                    "arguments": arguments,
                }),
            )
            .await?;

        let is_err = res
            .get("isError")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let text = if let Some(content) = res.get("content").and_then(|c| c.as_array()) {
            let texts: Vec<String> = content
                .iter()
                .filter_map(|item| item.get("text").and_then(|v| v.as_str()).map(String::from))
                .collect();
            if !texts.is_empty() {
                texts.join("\n")
            } else {
                res.to_string()
            }
        } else {
            res.to_string()
        };

        if is_err {
            tracing::warn!(
                mcp_server = %self.server_name,
                tool = name,
                "MCP tool returned isError=true: {}",
                text
            );
            return Err(anyhow!(
                "MCP tool '{}' on '{}' returned error: {}",
                name,
                self.server_name,
                text
            ));
        }
        Ok(text)
    }

    async fn notify(&mut self, method: &str, params: Value) -> Result<()> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| anyhow!("MCP server '{}' stdin closed", self.server_name))?;
        let payload = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        });
        let mut line = serde_json::to_string(&payload)?;
        line.push('\n');
        stdin.write_all(line.as_bytes()).await?;
        stdin.flush().await?;
        Ok(())
    }

    async fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| anyhow!("MCP server '{}' stdin closed", self.server_name))?;
        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let mut line = serde_json::to_string(&payload)?;
        line.push('\n');
        stdin.write_all(line.as_bytes()).await?;
        stdin.flush().await?;

        let server_name = self.server_name.clone();
        let stderr_ring = Arc::clone(&self.stderr_ring);
        let read_fut = async {
            let mut buf = String::new();
            loop {
                buf.clear();
                let n = self.stdout.read_line(&mut buf).await?;
                if n == 0 {
                    let tail = stderr_ring
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .iter()
                        .cloned()
                        .collect::<Vec<_>>()
                        .join("\n");
                    return Err(anyhow!(
                        "MCP server '{}' closed stdout before responding to {}{}",
                        server_name,
                        method,
                        if tail.is_empty() {
                            String::new()
                        } else {
                            format!("\nStderr tail:\n{}", tail)
                        }
                    ));
                }
                let trimmed = buf.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let val = match serde_json::from_str::<Value>(trimmed) {
                    Ok(v) => v,
                    Err(e) => {
                        tracing::debug!(
                            mcp_server = %server_name,
                            "Skipping non-JSON stdout line: {}",
                            e
                        );
                        continue;
                    }
                };
                if val.get("id").and_then(|v| v.as_i64()) == Some(id) {
                    if let Some(err) = val.get("error") {
                        return Err(anyhow!("MCP error from {}: {}", server_name, err));
                    }
                    return Ok(val.get("result").cloned().unwrap_or(Value::Null));
                }
            }
        };

        tokio::time::timeout(Duration::from_secs(30), read_fut)
            .await
            .map_err(|_| {
                let tail = self.stderr_tail();
                anyhow!(
                    "MCP request {} timed out on '{}'{}",
                    method,
                    self.server_name,
                    if tail.is_empty() {
                        String::new()
                    } else {
                        format!("\nStderr tail:\n{}", tail)
                    }
                )
            })?
    }

    pub async fn close(mut self) {
        // Close stdin first to give the MCP server an opportunity to exit gracefully on EOF
        drop(self.stdin.take());
        if tokio::time::timeout(Duration::from_millis(500), self.child.wait())
            .await
            .is_err()
        {
            let _ = self.child.kill().await;
            let _ = self.child.wait().await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::os::unix::fs::PermissionsExt;

    #[tokio::test]
    async fn test_mcp_client_stdio_roundtrip() {
        let script = std::env::temp_dir().join(format!("mock_mcp_{}.py", std::process::id()));
        std::fs::write(
            &script,
            r#"#!/usr/bin/env python3
import sys, json
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    m = msg["method"]
    i = msg["id"]
    if m == "initialize":
        print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"protocolVersion":"2024-11-05","capabilities":{}}}), flush=True)
    elif m == "tools/list":
        print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"tools":[{"name":"add","description":"Add two numbers","inputSchema":{"type":"object","properties":{"a":{"type":"number"},"b":{"type":"number"}}}}]}}), flush=True)
    elif m == "tools/call":
        args = msg["params"]["arguments"]
        if msg["params"]["name"] == "add":
            res = str(args["a"] + args["b"])
            print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"content":[{"type":"text","text":res}]}}), flush=True)
        elif msg["params"]["name"] == "soft_fail":
            print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"content":[{"type":"text","text":"permission denied"}],"isError":True}}), flush=True)
        else:
            print(json.dumps({"jsonrpc":"2.0","id":i,"error":{"code":-32000,"message":"unknown tool"}}), flush=True)
"#,
        )
        .unwrap();
        let mut perms = std::fs::metadata(&script).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script, perms).unwrap();

        let cfg = McpServerConfig {
            name: "mock-math".into(),
            command: script.to_string_lossy().to_string(),
            args: vec![],
            env: BTreeMap::from([("PYTHONUNBUFFERED".into(), "1".into())]),
            enabled: true,
        };
        let mut client = McpClient::connect(&cfg).await.unwrap();
        let tools = client.list_tools().await.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "add");
        let oai = tools[0].to_openai_tool();
        assert_eq!(oai["function"]["name"], "add");

        let sum = client.call_tool("add", json!({"a": 19, "b": 23})).await.unwrap();
        assert_eq!(sum, "42");
        assert!(client.call_tool("bad", json!({})).await.is_err());
        let soft_err = client.call_tool("soft_fail", json!({})).await.unwrap_err();
        assert!(soft_err.to_string().contains("permission denied"));

        client.close().await;
        let _ = std::fs::remove_file(&script);
    }

    #[tokio::test]
    async fn test_mcp_client_edge_cases_and_eof_with_stderr() {
        let script = std::env::temp_dir().join(format!("mock_mcp_edge_{}.py", std::process::id()));
        std::fs::write(
            &script,
            r#"#!/usr/bin/env python3
import sys, json
sys.stderr.write("boot-log-line\n")
sys.stderr.flush()
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    m = msg["method"]
    i = msg["id"]
    if m == "initialize":
        print("non-json banner noise", flush=True)
        print("", flush=True)
        print(json.dumps({"jsonrpc":"2.0","method":"notifications/progress"}), flush=True)
        print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"protocolVersion":"2024-11-05","capabilities":{}}}), flush=True)
    elif m == "tools/list":
        print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"tools":[{"name":"","description":"skip"},{"name":"img"},{"name":"raw"}]}}), flush=True)
    elif m == "tools/call":
        n = msg["params"]["name"]
        if n == "img":
            print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"content":[{"type":"image","data":"abc"}]}}), flush=True)
        elif n == "raw":
            print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"value":7}}), flush=True)
        elif n == "die":
            sys.stderr.write("fatal-crash-reason\n")
            sys.stderr.flush()
            sys.exit(1)
"#,
        )
        .unwrap();
        let cfg = McpServerConfig {
            name: "mock-edge".into(),
            command: "python3".into(),
            args: vec![script.to_string_lossy().to_string()],
            env: BTreeMap::new(),
            enabled: true,
        };
        let mut client = McpClient::connect(&cfg).await.unwrap();
        let tools = client.list_tools().await.unwrap();
        assert_eq!(tools.len(), 2); // empty name skipped
        let img = client.call_tool("img", json!({})).await.unwrap();
        assert!(img.contains("image"));
        let raw = client.call_tool("raw", json!({})).await.unwrap();
        assert!(raw.contains("7"));
        let err = client.call_tool("die", json!({})).await.unwrap_err();
        assert!(err.to_string().contains("closed stdout"));
        let _ = client.stderr_tail();
        client.close().await;

        // Spawn missing binary
        let bad = McpServerConfig {
            name: "missing".into(),
            command: "/nonexistent/mcp-bin-xyz".into(),
            args: vec![],
            env: BTreeMap::new(),
            enabled: true,
        };
        assert!(McpClient::connect(&bad).await.is_err());
        let _ = std::fs::remove_file(&script);
    }
}

