use anyhow::{anyhow, Context, Result};
use bench_core::McpServerConfig;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::process::Stdio;
use std::sync::atomic::{AtomicI64, Ordering};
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
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: AtomicI64,
}

impl McpClient {
    pub async fn connect(cfg: &McpServerConfig) -> Result<Self> {
        let mut cmd = Command::new(&cfg.command);
        cmd.args(&cfg.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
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

        let mut client = Self {
            server_name: cfg.name.clone(),
            child,
            stdin,
            stdout: BufReader::new(stdout),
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

        Ok(client)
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
        let res = self
            .request(
                "tools/call",
                json!({
                    "name": name,
                    "arguments": arguments,
                }),
            )
            .await?;

        if let Some(content) = res.get("content").and_then(|c| c.as_array()) {
            let texts: Vec<String> = content
                .iter()
                .filter_map(|item| item.get("text").and_then(|v| v.as_str()).map(String::from))
                .collect();
            if !texts.is_empty() {
                return Ok(texts.join("\n"));
            }
        }
        Ok(res.to_string())
    }

    async fn notify(&mut self, method: &str, params: Value) -> Result<()> {
        let payload = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        });
        let mut line = serde_json::to_string(&payload)?;
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await?;
        Ok(())
    }

    async fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let mut line = serde_json::to_string(&payload)?;
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await?;

        let read_fut = async {
            let mut buf = String::new();
            loop {
                buf.clear();
                let n = self.stdout.read_line(&mut buf).await?;
                if n == 0 {
                    return Err(anyhow!(
                        "MCP server '{}' closed stdout before responding to {}",
                        self.server_name,
                        method
                    ));
                }
                let trimmed = buf.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                    continue;
                };
                if val.get("id").and_then(|v| v.as_i64()) == Some(id) {
                    if let Some(err) = val.get("error") {
                        return Err(anyhow!("MCP error from {}: {}", self.server_name, err));
                    }
                    return Ok(val.get("result").cloned().unwrap_or(Value::Null));
                }
            }
        };

        tokio::time::timeout(Duration::from_secs(30), read_fut)
            .await
            .map_err(|_| anyhow!("MCP request {} timed out on '{}'", method, self.server_name))?
    }

    pub async fn close(mut self) {
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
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

        client.close().await;
        let _ = std::fs::remove_file(&script);
    }
}

