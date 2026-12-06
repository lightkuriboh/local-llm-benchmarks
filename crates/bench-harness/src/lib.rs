use anyhow::{anyhow, Context, Result};
use bench_core::{HarnessConfig, HarnessKind, McpServerConfig};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;

#[derive(Debug, Clone)]
pub struct HarnessRunContext {
    pub workspace_dir: PathBuf,
    pub output_dir: PathBuf,
    pub proxy_base_url: String,
    pub proxy_openai_url: String,
    pub proxy_ollama_url: String,
    pub model_id: String,
    pub prompt: String,
    pub system_prompt: String,
    pub mcp_servers: Vec<McpServerConfig>,
}

#[derive(Debug, Clone)]
pub struct HarnessExecutionOutput {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub extracted_response: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarnessAvailability {
    pub name: String,
    pub kind: HarnessKind,
    pub binary: Option<String>,
    pub detected_path: Option<PathBuf>,
    pub available: bool,
    pub priority: String,
}

/// Curated built-in harness presets:
/// - P0: Direct, OpenCode, Zed ACP, Zed Workspace
/// - P1: Aider, Kilo, Cline, Goose, Codex, Claude Code
pub fn default_harness_presets() -> Vec<HarnessConfig> {
    vec![
        HarnessConfig::direct(),
        HarnessConfig {
            name: "opencode".to_string(),
            kind: HarnessKind::OpenCode,
            binary: Some("opencode".to_string()),
            args_template: vec![
                "-c".into(),
                "{{workspace}}".into(),
                "-p".into(),
                "{{prompt}}".into(),
                "-f".into(),
                "json".into(),
                "-q".into(),
            ],
            env: BTreeMap::from([
                ("OPENAI_API_BASE".into(), "{{proxy_openai_url}}".into()),
                ("OPENAI_BASE_URL".into(), "{{proxy_openai_url}}".into()),
                ("OPENAI_API_KEY".into(), "llm-bench-local".into()),
                ("OLLAMA_HOST".into(), "{{proxy_ollama_url}}".into()),
            ]),
            timeout_secs: 300,
            inject_mcp_servers: true,
            notes: "P0: OpenCode CLI headless mode with isolated .opencode.json + bench-proxy telemetry."
                .into(),
        },
        HarnessConfig {
            name: "zed-acp".to_string(),
            kind: HarnessKind::ZedAcp,
            binary: Some("opencode".to_string()),
            args_template: vec!["acp".into()],
            env: BTreeMap::from([
                ("OPENAI_BASE_URL".into(), "{{proxy_openai_url}}".into()),
                ("OPENAI_API_KEY".into(), "llm-bench-local".into()),
                ("OLLAMA_HOST".into(), "{{proxy_ollama_url}}".into()),
            ]),
            timeout_secs: 300,
            inject_mcp_servers: true,
            notes: "P0: Headless Zed Agent Client Protocol (ACP) stdio JSON-RPC runner. Swap binary to any Zed external agent (opencode, kilo, goose, corust-agent, mistral-vibe)."
                .into(),
        },
        HarnessConfig {
            name: "zed-workspace".to_string(),
            kind: HarnessKind::ZedWorkspace,
            binary: Some("zed".to_string()),
            args_template: vec!["--new".into(), "--wait".into(), "{{workspace}}".into()],
            env: BTreeMap::from([("OLLAMA_HOST".into(), "{{proxy_ollama_url}}".into())]),
            timeout_secs: 900,
            inject_mcp_servers: true,
            notes: "P0: Opens Zed in isolated workspace with generated .zed/settings.json pointed at bench-proxy."
                .into(),
        },
        HarnessConfig {
            name: "aider".to_string(),
            kind: HarnessKind::Aider,
            binary: Some("aider".to_string()),
            args_template: vec![
                "--model".into(),
                "openai/{{model}}".into(),
                "--openai-api-base".into(),
                "{{proxy_openai_url}}".into(),
                "--openai-api-key".into(),
                "llm-bench-local".into(),
                "--yes-always".into(),
                "--no-auto-commits".into(),
                "--no-git".into(),
                "--message".into(),
                "{{prompt}}".into(),
            ],
            env: BTreeMap::new(),
            timeout_secs: 300,
            inject_mcp_servers: false,
            notes: "P1 Recommended: Deterministic headless coding agent with clean exit codes and file edits."
                .into(),
        },
        HarnessConfig {
            name: "kilo".to_string(),
            kind: HarnessKind::Kilo,
            binary: Some("kilocode".to_string()),
            args_template: vec!["--auto".into(), "{{prompt}}".into()],
            env: BTreeMap::from([
                ("OPENAI_BASE_URL".into(), "{{proxy_openai_url}}".into()),
                ("OPENAI_API_KEY".into(), "llm-bench-local".into()),
                ("OLLAMA_HOST".into(), "{{proxy_ollama_url}}".into()),
            ]),
            timeout_secs: 300,
            inject_mcp_servers: true,
            notes: "P1: Kilo Code CLI (also runnable via Zed ACP registry).".into(),
        },
        HarnessConfig {
            name: "cline".to_string(),
            kind: HarnessKind::Cline,
            binary: Some("cline".to_string()),
            args_template: vec!["task".into(), "{{prompt}}".into()],
            env: BTreeMap::from([
                ("OPENAI_BASE_URL".into(), "{{proxy_openai_url}}".into()),
                ("OPENAI_API_KEY".into(), "llm-bench-local".into()),
            ]),
            timeout_secs: 300,
            inject_mcp_servers: true,
            notes: "P1: Cline CLI Plan/Act coding harness routed via bench-proxy.".into(),
        },
        HarnessConfig {
            name: "goose".to_string(),
            kind: HarnessKind::Goose,
            binary: Some("goose".to_string()),
            args_template: vec!["run".into(), "--text".into(), "{{prompt}}".into()],
            env: BTreeMap::from([
                ("GOOSE_PROVIDER".into(), "openai".into()),
                ("GOOSE_MODEL".into(), "{{model}}".into()),
                ("OPENAI_HOST".into(), "{{proxy_url}}".into()),
                ("OPENAI_API_KEY".into(), "llm-bench-local".into()),
            ]),
            timeout_secs: 300,
            inject_mcp_servers: true,
            notes: "P1: Block's Rust MCP-native coding agent (great for local LLM + MCP evals)."
                .into(),
        },
        HarnessConfig {
            name: "codex".to_string(),
            kind: HarnessKind::Codex,
            binary: Some("codex".to_string()),
            args_template: vec![
                "exec".into(),
                "--model".into(),
                "{{model}}".into(),
                "{{prompt}}".into(),
            ],
            env: BTreeMap::from([
                ("OPENAI_BASE_URL".into(), "{{proxy_openai_url}}".into()),
                ("OPENAI_API_KEY".into(), "llm-bench-local".into()),
            ]),
            timeout_secs: 300,
            inject_mcp_servers: true,
            notes: "P1: Codex CLI pointed at local bench-proxy OpenAI endpoint.".into(),
        },
        HarnessConfig {
            name: "claude-code".to_string(),
            kind: HarnessKind::ClaudeCode,
            binary: Some("claude".to_string()),
            args_template: vec![
                "-p".into(),
                "{{prompt}}".into(),
                "--output-format".into(),
                "json".into(),
            ],
            env: BTreeMap::from([
                ("ANTHROPIC_BASE_URL".into(), "{{proxy_url}}".into()),
                ("ANTHROPIC_AUTH_TOKEN".into(), "llm-bench-local".into()),
            ]),
            timeout_secs: 300,
            inject_mcp_servers: true,
            notes: "P1: Claude Code CLI (requires Anthropic-compatible upstream or Ollama v0.14+ Anthropic API)."
                .into(),
        },
    ]
}

/// Probe which harnesses are installed on the local machine.
pub fn detect_harness_availability(configs: &[HarnessConfig]) -> Vec<HarnessAvailability> {
    configs
        .iter()
        .map(|h| {
            let priority = match h.kind {
                HarnessKind::Direct
                | HarnessKind::OpenCode
                | HarnessKind::ZedAcp
                | HarnessKind::ZedWorkspace => "P0",
                _ => "P1",
            }
            .to_string();

            if h.kind == HarnessKind::Direct {
                return HarnessAvailability {
                    name: h.name.clone(),
                    kind: h.kind,
                    binary: None,
                    detected_path: None,
                    available: true,
                    priority,
                };
            }
            let detected = h.binary.as_deref().and_then(find_binary_on_path);
            HarnessAvailability {
                name: h.name.clone(),
                kind: h.kind,
                binary: h.binary.clone(),
                available: detected.is_some(),
                detected_path: detected,
                priority,
            }
        })
        .collect()
}

/// List external ACP agents found in Zed's local registry (`~/.local/share/zed/external_agents/registry`).
pub fn discover_zed_external_agents() -> Vec<String> {
    let mut found = Vec::new();
    let Ok(home) = std::env::var("HOME") else {
        return found;
    };
    let reg_dir = PathBuf::from(home).join(".local/share/zed/external_agents/registry");
    if let Ok(entries) = fs::read_dir(reg_dir) {
        for e in entries.filter_map(|x| x.ok()) {
            if e.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                let name = e.file_name().to_string_lossy().to_string();
                if name != "icons" && name != "npx" {
                    found.push(name);
                }
            }
        }
    }
    found.sort();
    found
}

pub fn find_binary_on_path(bin: &str) -> Option<PathBuf> {
    let p = Path::new(bin);
    if p.is_absolute() && p.exists() {
        return Some(p.to_path_buf());
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let cand = dir.join(bin);
            if cand.exists() {
                return Some(cand);
            }
            #[cfg(target_os = "windows")]
            {
                let cand_exe = dir.join(format!("{}.exe", bin));
                if cand_exe.exists() {
                    return Some(cand_exe);
                }
            }
        }
    }
    // Common user-local bin locations on Linux/macOS
    if let Ok(home) = std::env::var("HOME") {
        for rel in [".local/bin", ".opencode/bin", ".cargo/bin"] {
            let cand = PathBuf::from(&home).join(rel).join(bin);
            if cand.exists() {
                return Some(cand);
            }
        }
    }
    None
}

/// Execute a configured external agentic harness inside the isolated workspace,
/// injecting harness-specific config pointing at `bench-proxy`.
pub async fn run_external_harness(
    config: &HarnessConfig,
    ctx: &HarnessRunContext,
) -> Result<HarnessExecutionOutput> {
    // Write prompt & system prompt files inside output_dir for harnesses that prefer file inputs
    let prompt_file = ctx.output_dir.join("user_prompt.txt");
    let sys_prompt_file = ctx.output_dir.join("system_prompt.txt");
    fs::write(&prompt_file, &ctx.prompt)?;
    fs::write(&sys_prompt_file, &ctx.system_prompt)?;

    // Generate harness-specific isolated config files inside workspace_dir
    match config.kind {
        HarnessKind::OpenCode => write_opencode_isolated_config(config, ctx)?,
        HarnessKind::ZedWorkspace => write_zed_isolated_config(config, ctx)?,
        HarnessKind::ZedAcp => {
            return run_zed_acp_stdio(config, ctx).await;
        }
        _ => {}
    }

    let bin_name = config
        .binary
        .as_deref()
        .ok_or_else(|| anyhow!("Harness '{}' has no binary configured", config.name))?;
    let bin_path = find_binary_on_path(bin_name).ok_or_else(|| {
        anyhow!(
            "Harness binary '{}' not found on PATH for harness '{}'",
            bin_name,
            config.name
        )
    })?;

    let args: Vec<String> = config
        .args_template
        .iter()
        .map(|a| substitute_placeholders(a, ctx, &prompt_file, &sys_prompt_file))
        .collect();

    let mut cmd = Command::new(&bin_path);
    cmd.args(&args)
        .current_dir(&ctx.workspace_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    // Prevent corporate/sandbox HTTP_PROXY from breaking harness -> 127.0.0.1 bench-proxy
    cmd.env("NO_PROXY", "127.0.0.1,localhost")
        .env("no_proxy", "127.0.0.1,localhost");

    for (k, v) in &config.env {
        cmd.env(
            k,
            substitute_placeholders(v, ctx, &prompt_file, &sys_prompt_file),
        );
    }

    tracing::info!(
        "Launching harness '{}' ({} {:?}) in {}",
        config.name,
        bin_path.display(),
        args,
        ctx.workspace_dir.display()
    );

    let child = cmd
        .spawn()
        .with_context(|| format!("Failed spawning harness '{}'", bin_path.display()))?;

    let timeout = Duration::from_secs(config.timeout_secs.max(10));
    let output = tokio::time::timeout(timeout, child.wait_with_output())
        .await
        .map_err(|_| {
            anyhow!(
                "Harness '{}' timed out after {}s",
                config.name,
                config.timeout_secs
            )
        })??;

    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    let exit_code = output.status.code().unwrap_or(-1);

    // Save full harness log to output_dir/harness.log
    let log_text = format!(
        "=== COMMAND ===\n{} {}\n=== EXIT CODE: {} ===\n\n=== STDOUT ===\n{}\n\n=== STDERR ===\n{}\n",
        bin_path.display(),
        args.join(" "),
        exit_code,
        stdout,
        stderr
    );
    let _ = fs::write(ctx.output_dir.join("harness.log"), &log_text);

    let extracted_response = extract_harness_response(config.kind, &stdout);
    Ok(HarnessExecutionOutput {
        exit_code,
        stdout,
        stderr,
        extracted_response,
    })
}

/// Write an isolated `.opencode.json` inside `workspace_dir` configuring OpenCode to use our
/// local telemetry proxy + enabled MCP servers.
fn write_opencode_isolated_config(config: &HarnessConfig, ctx: &HarnessRunContext) -> Result<()> {
    let mut mcp_map = serde_json::Map::new();
    if config.inject_mcp_servers {
        for srv in ctx.mcp_servers.iter().filter(|s| s.enabled) {
            mcp_map.insert(
                srv.name.clone(),
                json!({
                    "type": "stdio",
                    "command": srv.command,
                    "args": srv.args,
                    "env": srv.env,
                }),
            );
        }
    }

    let opencode_cfg = json!({
        "providers": {
            "openai": {
                "apiKey": "llm-bench-local",
                "baseURL": ctx.proxy_openai_url,
                "disabled": false
            }
        },
        "agents": {
            "coder": {
                "model": ctx.model_id,
                "maxTokens": 4096
            }
        },
        "mcpServers": mcp_map,
        "autoCompact": true
    });

    fs::write(
        ctx.workspace_dir.join(".opencode.json"),
        serde_json::to_string_pretty(&opencode_cfg)?,
    )?;
    Ok(())
}

/// Write `.zed/settings.json` and `BENCHMARK_PROMPT.md` inside `workspace_dir` so Zed opens
/// pre-configured to route language model requests through `bench-proxy`.
fn write_zed_isolated_config(config: &HarnessConfig, ctx: &HarnessRunContext) -> Result<()> {
    let zed_dir = ctx.workspace_dir.join(".zed");
    fs::create_dir_all(&zed_dir)?;

    let mut context_servers = serde_json::Map::new();
    if config.inject_mcp_servers {
        for srv in ctx.mcp_servers.iter().filter(|s| s.enabled) {
            context_servers.insert(
                srv.name.clone(),
                json!({
                    "command": {
                        "path": srv.command,
                        "args": srv.args,
                        "env": srv.env,
                    }
                }),
            );
        }
    }

    let zed_settings = json!({
        "language_models": {
            "ollama": {
                "api_url": ctx.proxy_ollama_url
            },
            "openai_compatible": {
                "llm-bench-proxy": {
                    "api_url": ctx.proxy_openai_url,
                    "available_models": [
                        {
                            "name": ctx.model_id,
                            "max_tokens": 32768
                        }
                    ]
                }
            }
        },
        "context_servers": context_servers
    });

    fs::write(
        zed_dir.join("settings.json"),
        serde_json::to_string_pretty(&zed_settings)?,
    )?;

    let prompt_md = format!(
        "# Benchmark Prompt\n\n**Model**: `{}`\n**Proxy URL**: `{}`\n\n## System Instructions\n{}\n\n## Task Prompt\n{}\n",
        ctx.model_id, ctx.proxy_openai_url, ctx.system_prompt, ctx.prompt
    );
    fs::write(ctx.workspace_dir.join("BENCHMARK_PROMPT.md"), prompt_md)?;
    Ok(())
}

/// Headless Agent Client Protocol (ACP) JSON-RPC 2.0 over stdio runner (Zed's external agent protocol).
async fn run_zed_acp_stdio(
    config: &HarnessConfig,
    ctx: &HarnessRunContext,
) -> Result<HarnessExecutionOutput> {
    let bin_name = config
        .binary
        .as_deref()
        .ok_or_else(|| anyhow!("Zed ACP harness requires an ACP agent binary"))?;
    let bin_path = find_binary_on_path(bin_name)
        .ok_or_else(|| anyhow!("ACP agent binary '{}' not found", bin_name))?;

    let prompt_file = ctx.output_dir.join("user_prompt.txt");
    let sys_prompt_file = ctx.output_dir.join("system_prompt.txt");
    let args: Vec<String> = config
        .args_template
        .iter()
        .map(|a| substitute_placeholders(a, ctx, &prompt_file, &sys_prompt_file))
        .collect();

    let mut cmd = Command::new(&bin_path);
    cmd.args(&args)
        .current_dir(&ctx.workspace_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .env("NO_PROXY", "127.0.0.1,localhost")
        .env("no_proxy", "127.0.0.1,localhost");

    for (k, v) in &config.env {
        cmd.env(
            k,
            substitute_placeholders(v, ctx, &prompt_file, &sys_prompt_file),
        );
    }

    let mut child = cmd.spawn()?;
    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout).lines();

    let mut transcript = String::new();
    let mut collected_text = String::new();

    async fn send_rpc(stdin: &mut tokio::process::ChildStdin, msg: Value) -> Result<()> {
        let mut s = serde_json::to_string(&msg)?;
        s.push('\n');
        stdin.write_all(s.as_bytes()).await?;
        stdin.flush().await?;
        Ok(())
    }

    // 1. ACP initialize
    send_rpc(
        &mut stdin,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": 1,
                "clientCapabilities": {}
            }
        }),
    )
    .await?;

    // 2. Wait for initialize response, then create session & prompt
    let timeout = Duration::from_secs(config.timeout_secs.max(15));
    let mut session_id = String::new();
    let mut sent_session_new = false;
    let mut sent_prompt = false;

    let run_loop = async {
        while let Ok(Some(line)) = reader.next_line().await {
            transcript.push_str(&line);
            transcript.push('\n');
            let Ok(val) = serde_json::from_str::<Value>(&line) else {
                continue;
            };

            let id = val.get("id").and_then(|v| v.as_i64());
            if id == Some(1) && !sent_session_new {
                sent_session_new = true;
                let mcp_list: Vec<Value> = if config.inject_mcp_servers {
                    ctx.mcp_servers
                        .iter()
                        .filter(|s| s.enabled)
                        .map(|s| {
                            json!({
                                "name": s.name,
                                "command": s.command,
                                "args": s.args,
                                "env": s.env.iter().map(|(k, v)| json!({"name": k, "value": v})).collect::<Vec<_>>(),
                            })
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                send_rpc(
                    &mut stdin,
                    json!({
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "session/new",
                        "params": {
                            "cwd": ctx.workspace_dir.to_string_lossy(),
                            "mcpServers": mcp_list
                        }
                    }),
                )
                .await?;
            } else if id == Some(2) && !sent_prompt {
                sent_prompt = true;
                session_id = val
                    .get("result")
                    .and_then(|r| r.get("sessionId"))
                    .and_then(|s| s.as_str())
                    .unwrap_or("default")
                    .to_string();
                let combined_prompt = format!("{}\n\n{}", ctx.system_prompt, ctx.prompt);
                send_rpc(
                    &mut stdin,
                    json!({
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "session/prompt",
                        "params": {
                            "sessionId": session_id,
                            "prompt": [{ "type": "text", "text": combined_prompt }]
                        }
                    }),
                )
                .await?;
            } else if id == Some(3) {
                break;
            } else if val.get("method").and_then(|m| m.as_str()) == Some("session/update") {
                if let Some(txt) = val
                    .pointer("/params/update/content/text")
                    .and_then(|v| v.as_str())
                {
                    collected_text.push_str(txt);
                }
            }
        }
        Ok::<(), anyhow::Error>(())
    };

    let _ = tokio::time::timeout(timeout, run_loop).await;
    drop(stdin);
    let _ = child.kill().await;
    let _ = child.wait().await;

    let _ = fs::write(ctx.output_dir.join("harness.log"), &transcript);
    Ok(HarnessExecutionOutput {
        exit_code: 0,
        stdout: transcript,
        stderr: String::new(),
        extracted_response: collected_text,
    })
}

fn substitute_placeholders(
    template: &str,
    ctx: &HarnessRunContext,
    prompt_file: &Path,
    sys_prompt_file: &Path,
) -> String {
    template
        .replace("{{proxy_url}}", &ctx.proxy_base_url)
        .replace("{{proxy_openai_url}}", &ctx.proxy_openai_url)
        .replace("{{proxy_ollama_url}}", &ctx.proxy_ollama_url)
        .replace("{{model}}", &ctx.model_id)
        .replace("{{workspace}}", &ctx.workspace_dir.display().to_string())
        .replace("{{output_dir}}", &ctx.output_dir.display().to_string())
        .replace("{{prompt}}", &ctx.prompt)
        .replace("{{prompt_file}}", &prompt_file.display().to_string())
        .replace("{{system_prompt}}", &ctx.system_prompt)
        .replace(
            "{{system_prompt_file}}",
            &sys_prompt_file.display().to_string(),
        )
}

fn extract_harness_response(kind: HarnessKind, stdout: &str) -> String {
    if matches!(kind, HarnessKind::OpenCode | HarnessKind::ClaudeCode) {
        if let Ok(val) = serde_json::from_str::<Value>(stdout.trim()) {
            for ptr in ["/response", "/result", "/content", "/message"] {
                if let Some(s) = val.pointer(ptr).and_then(|v| v.as_str()) {
                    return s.to_string();
                }
            }
        }
    }
    stdout.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn make_exec_script(path: &Path, body: &str) {
        fs::write(path, body).unwrap();
        let mut perms = fs::metadata(path).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(path, perms).unwrap();
    }

    #[test]
    fn test_presets_availability_placeholders_and_extract() {
        let presets = default_harness_presets();
        assert!(presets.len() >= 10);
        let avail = detect_harness_availability(&presets);
        assert!(avail.iter().any(|a| a.name == "direct" && a.available));
        let _ = discover_zed_external_agents();
        assert!(find_binary_on_path("sh").is_some());

        let ctx = HarnessRunContext {
            workspace_dir: PathBuf::from("/tmp/ws"),
            output_dir: PathBuf::from("/tmp/out"),
            proxy_base_url: "http://127.0.0.1:9000".into(),
            proxy_openai_url: "http://127.0.0.1:9000/v1".into(),
            proxy_ollama_url: "http://127.0.0.1:9000".into(),
            model_id: "qwen:0.5b".into(),
            prompt: "hello".into(),
            system_prompt: "sys".into(),
            mcp_servers: Vec::new(),
        };
        let sub = substitute_placeholders(
            "{{proxy_url}}|{{proxy_openai_url}}|{{proxy_ollama_url}}|{{model}}|{{workspace}}|{{output_dir}}|{{prompt}}|{{prompt_file}}|{{system_prompt}}|{{system_prompt_file}}",
            &ctx,
            Path::new("/tmp/p.txt"),
            Path::new("/tmp/s.txt"),
        );
        assert!(sub.contains("http://127.0.0.1:9000/v1"));
        assert!(sub.contains("qwen:0.5b"));
        assert!(sub.contains("/tmp/p.txt"));

        assert_eq!(
            extract_harness_response(HarnessKind::OpenCode, r#"{"response":"done!"}"#),
            "done!"
        );
        assert_eq!(
            extract_harness_response(HarnessKind::ClaudeCode, r#"{"result":"ok"}"#),
            "ok"
        );
        assert_eq!(
            extract_harness_response(HarnessKind::Aider, "plain text"),
            "plain text"
        );
    }

    #[tokio::test]
    async fn test_run_external_harness_opencode_zed_workspace_and_acp() {
        let tmp = std::env::temp_dir().join(format!("llm_bench_h_{}", std::process::id()));
        let ws = tmp.join("workspace");
        let out = tmp.join("output");
        fs::create_dir_all(&ws).unwrap();
        fs::create_dir_all(&out).unwrap();

        let mcp = vec![McpServerConfig {
            name: "demo".into(),
            command: "echo".into(),
            args: vec!["ok".into()],
            env: BTreeMap::from([("K".into(), "V".into())]),
            enabled: true,
        }];
        let ctx = HarnessRunContext {
            workspace_dir: ws.clone(),
            output_dir: out.clone(),
            proxy_base_url: "http://127.0.0.1:9999".into(),
            proxy_openai_url: "http://127.0.0.1:9999/v1".into(),
            proxy_ollama_url: "http://127.0.0.1:9999".into(),
            model_id: "tiny:q8".into(),
            prompt: "create file".into(),
            system_prompt: "be concise".into(),
            mcp_servers: mcp,
        };

        // 1. OpenCode mock script
        let oc_script = tmp.join("mock_opencode.sh");
        make_exec_script(
            &oc_script,
            "#!/bin/sh\necho '{\"response\":\"opencode-answer\"}'\n",
        );
        let oc_cfg = HarnessConfig {
            name: "opencode-test".into(),
            kind: HarnessKind::OpenCode,
            binary: Some(oc_script.to_string_lossy().to_string()),
            args_template: vec!["-c".into(), "{{workspace}}".into()],
            env: BTreeMap::from([("TEST_MODEL".into(), "{{model}}".into())]),
            timeout_secs: 15,
            inject_mcp_servers: true,
            notes: String::new(),
        };
        let res = run_external_harness(&oc_cfg, &ctx).await.unwrap();
        assert_eq!(res.exit_code, 0);
        assert_eq!(res.extracted_response, "opencode-answer");
        assert!(ws.join(".opencode.json").exists());
        assert!(out.join("harness.log").exists());

        // 2. ZedWorkspace mock script
        let zw_script = tmp.join("mock_zed.sh");
        make_exec_script(&zw_script, "#!/bin/sh\necho 'zed-closed'\n");
        let zw_cfg = HarnessConfig {
            name: "zed-ws-test".into(),
            kind: HarnessKind::ZedWorkspace,
            binary: Some(zw_script.to_string_lossy().to_string()),
            args_template: vec!["{{workspace}}".into()],
            env: BTreeMap::new(),
            timeout_secs: 15,
            inject_mcp_servers: true,
            notes: String::new(),
        };
        let zres = run_external_harness(&zw_cfg, &ctx).await.unwrap();
        assert_eq!(zres.exit_code, 0);
        assert!(ws.join(".zed/settings.json").exists());
        assert!(ws.join("BENCHMARK_PROMPT.md").exists());

        // 3. Zed ACP stdio JSON-RPC mock script
        let acp_script = tmp.join("mock_acp.py");
        make_exec_script(
            &acp_script,
            r#"#!/usr/bin/env python3
import sys, json
for line in sys.stdin:
    msg = json.loads(line)
    m = msg.get("method")
    i = msg.get("id")
    if m == "initialize":
        print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"protocolVersion":1}}), flush=True)
    elif m == "session/new":
        print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"sessionId":"s1"}}), flush=True)
    elif m == "session/prompt":
        print(json.dumps({"jsonrpc":"2.0","method":"session/update","params":{"update":{"content":{"text":"acp-hello"}}}}), flush=True)
        print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"stopReason":"end_turn"}}), flush=True)
        break
"#,
        );
        let acp_cfg = HarnessConfig {
            name: "zed-acp-test".into(),
            kind: HarnessKind::ZedAcp,
            binary: Some(acp_script.to_string_lossy().to_string()),
            args_template: vec![],
            env: BTreeMap::from([("OPENAI_BASE_URL".into(), "{{proxy_openai_url}}".into())]),
            timeout_secs: 15,
            inject_mcp_servers: true,
            notes: String::new(),
        };
        let ares = run_external_harness(&acp_cfg, &ctx).await.unwrap();
        assert_eq!(ares.exit_code, 0);
        assert_eq!(ares.extracted_response, "acp-hello");

        // 4. Missing binary error
        let bad_cfg = HarnessConfig {
            name: "bad".into(),
            kind: HarnessKind::Custom,
            binary: Some("definitely_nonexistent_bin_xyz".into()),
            args_template: vec![],
            env: BTreeMap::new(),
            timeout_secs: 10,
            inject_mcp_servers: false,
            notes: String::new(),
        };
        assert!(run_external_harness(&bad_cfg, &ctx).await.is_err());

        let _ = fs::remove_dir_all(&tmp);
    }
}

