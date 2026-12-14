use anyhow::{anyhow, Context, Result};
use bench_core::{replace_placeholders_single_pass, HarnessConfig, HarnessKind, McpServerConfig};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};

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
                "run".into(),
                "--pure".into(),
                "--auto".into(),
                "--dir".into(),
                "{{workspace}}".into(),
                "--format".into(),
                "json".into(),
                "--model".into(),
                "local/{{model}}".into(),
                "{{combined_prompt}}".into(),
            ],
            env: BTreeMap::from([
                ("OPENCODE_CONFIG".into(), "{{workspace}}/opencode.json".into()),
                ("OPENCODE_DISABLE_AUTOCOMPACT".into(), "1".into()),
                ("OPENCODE_DISABLE_AUTOUPDATE".into(), "1".into()),
                ("OPENCODE_DISABLE_MODELS_FETCH".into(), "1".into()),
                ("OPENCODE_DISABLE_LSP_DOWNLOAD".into(), "1".into()),
                ("OPENCODE_DISABLE_DEFAULT_PLUGINS".into(), "1".into()),
                ("OPENCODE_DISABLE_SHARE".into(), "1".into()),
                ("OPENCODE_DISABLE_CLAUDE_CODE".into(), "1".into()),
                ("OPENCODE_DISABLE_EXTERNAL_SKILLS".into(), "1".into()),
                ("OPENAI_API_BASE".into(), "{{proxy_openai_url}}".into()),
                ("OPENAI_BASE_URL".into(), "{{proxy_openai_url}}".into()),
                ("OPENAI_API_KEY".into(), "llm-bench-local".into()),
                ("OLLAMA_HOST".into(), "{{proxy_ollama_url}}".into()),
                ("LLM_BENCH_SYSTEM_PROMPT_FILE".into(), "{{system_prompt_file}}".into()),
            ]),
            timeout_secs: 300,
            inject_mcp_servers: true,
            notes: "P0: OpenCode CLI headless mode (`opencode run --pure --auto --format json`) with isolated opencode.json + bench-proxy telemetry."
                .into(),
        },
        HarnessConfig {
            name: "zed-acp".to_string(),
            kind: HarnessKind::ZedAcp,
            binary: Some("opencode".to_string()),
            args_template: vec![
                "acp".into(),
                "--pure".into(),
                "--cwd".into(),
                "{{workspace}}".into(),
            ],
            env: BTreeMap::from([
                ("OPENCODE_CONFIG".into(), "{{workspace}}/opencode.json".into()),
                ("OPENCODE_DISABLE_AUTOCOMPACT".into(), "1".into()),
                ("OPENCODE_DISABLE_AUTOUPDATE".into(), "1".into()),
                ("OPENCODE_DISABLE_MODELS_FETCH".into(), "1".into()),
                ("OPENCODE_DISABLE_LSP_DOWNLOAD".into(), "1".into()),
                ("OPENCODE_DISABLE_DEFAULT_PLUGINS".into(), "1".into()),
                ("OPENCODE_DISABLE_SHARE".into(), "1".into()),
                ("OPENCODE_DISABLE_CLAUDE_CODE".into(), "1".into()),
                ("OPENCODE_DISABLE_EXTERNAL_SKILLS".into(), "1".into()),
                ("OPENAI_BASE_URL".into(), "{{proxy_openai_url}}".into()),
                ("OPENAI_API_KEY".into(), "llm-bench-local".into()),
                ("OLLAMA_HOST".into(), "{{proxy_ollama_url}}".into()),
                ("LLM_BENCH_SYSTEM_PROMPT_FILE".into(), "{{system_prompt_file}}".into()),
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
            env: BTreeMap::from([
                ("OLLAMA_HOST".into(), "{{proxy_ollama_url}}".into()),
                ("LLM_BENCH_SYSTEM_PROMPT_FILE".into(), "{{system_prompt_file}}".into()),
            ]),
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
                "{{combined_prompt}}".into(),
            ],
            env: BTreeMap::from([(
                "LLM_BENCH_SYSTEM_PROMPT_FILE".into(),
                "{{system_prompt_file}}".into(),
            )]),
            timeout_secs: 300,
            inject_mcp_servers: false,
            notes: "P1 Recommended: Deterministic headless coding agent with clean exit codes and file edits."
                .into(),
        },
        HarnessConfig {
            name: "kilo".to_string(),
            kind: HarnessKind::Kilo,
            binary: Some("kilocode".to_string()),
            args_template: vec!["--auto".into(), "{{combined_prompt}}".into()],
            env: BTreeMap::from([
                ("OPENAI_BASE_URL".into(), "{{proxy_openai_url}}".into()),
                ("OPENAI_API_KEY".into(), "llm-bench-local".into()),
                ("OLLAMA_HOST".into(), "{{proxy_ollama_url}}".into()),
                ("LLM_BENCH_SYSTEM_PROMPT_FILE".into(), "{{system_prompt_file}}".into()),
            ]),
            timeout_secs: 300,
            inject_mcp_servers: true,
            notes: "P1: Kilo Code CLI (also runnable via Zed ACP registry).".into(),
        },
        HarnessConfig {
            name: "cline".to_string(),
            kind: HarnessKind::Cline,
            binary: Some("cline".to_string()),
            args_template: vec!["task".into(), "{{combined_prompt}}".into()],
            env: BTreeMap::from([
                ("OPENAI_BASE_URL".into(), "{{proxy_openai_url}}".into()),
                ("OPENAI_API_KEY".into(), "llm-bench-local".into()),
                ("LLM_BENCH_SYSTEM_PROMPT_FILE".into(), "{{system_prompt_file}}".into()),
            ]),
            timeout_secs: 300,
            inject_mcp_servers: true,
            notes: "P1: Cline CLI Plan/Act coding harness routed via bench-proxy.".into(),
        },
        HarnessConfig {
            name: "goose".to_string(),
            kind: HarnessKind::Goose,
            binary: Some("goose".to_string()),
            args_template: vec!["run".into(), "--text".into(), "{{combined_prompt}}".into()],
            env: BTreeMap::from([
                ("GOOSE_PROVIDER".into(), "openai".into()),
                ("GOOSE_MODEL".into(), "{{model}}".into()),
                ("OPENAI_HOST".into(), "{{proxy_url}}".into()),
                ("OPENAI_API_KEY".into(), "llm-bench-local".into()),
                ("LLM_BENCH_SYSTEM_PROMPT_FILE".into(), "{{system_prompt_file}}".into()),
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
                "{{combined_prompt}}".into(),
            ],
            env: BTreeMap::from([
                ("OPENAI_BASE_URL".into(), "{{proxy_openai_url}}".into()),
                ("OPENAI_API_KEY".into(), "llm-bench-local".into()),
                ("LLM_BENCH_SYSTEM_PROMPT_FILE".into(), "{{system_prompt_file}}".into()),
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
                "--append-system-prompt".into(),
                "{{system_prompt}}".into(),
                "--output-format".into(),
                "json".into(),
            ],
            env: BTreeMap::from([
                ("ANTHROPIC_BASE_URL".into(), "{{proxy_url}}".into()),
                ("ANTHROPIC_AUTH_TOKEN".into(), "llm-bench-local".into()),
                ("LLM_BENCH_SYSTEM_PROMPT_FILE".into(), "{{system_prompt_file}}".into()),
            ]),
            timeout_secs: 300,
            inject_mcp_servers: true,
            notes: "P1: Claude Code CLI (requires Anthropic-compatible upstream or Ollama v0.14+ Anthropic API)."
                .into(),
        },
    ]
}

/// Resolve a harness name against a list of presets, accepting both hyphenated preset names
/// (`zed-acp`, `claude-code`) and snake_case `HarnessKind::as_str()` names (`zed_acp`, `claude_code`).
pub fn find_harness_preset(presets: &[HarnessConfig], query: &str) -> Option<HarnessConfig> {
    let norm = query.trim().to_ascii_lowercase().replace('_', "-");
    presets
        .iter()
        .find(|h| {
            h.name.to_ascii_lowercase().replace('_', "-") == norm
                || h.kind.as_str().replace('_', "-") == norm
        })
        .cloned()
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
            let detected = h
                .binary
                .as_deref()
                .and_then(|b| resolve_harness_binary(h.kind, b));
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

/// Find the newest installed executable for an agent in Zed's external agents registry
/// (`~/.local/share/zed/external_agents/registry/<agent_name>/v_*/<agent_name>`).
pub fn find_zed_external_agent_binary(agent_name: &str) -> Option<PathBuf> {
    let home = std::env::var("HOME").ok()?;
    let agent_dir = PathBuf::from(home)
        .join(".local/share/zed/external_agents/registry")
        .join(agent_name);
    let entries = fs::read_dir(&agent_dir).ok()?;
    let mut versions: Vec<(String, PathBuf)> = entries
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .map(|e| (e.file_name().to_string_lossy().to_string(), e.path()))
        .collect();
    // Sort version directories descending so newest installed binary wins
    versions.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, dir) in versions {
        let cand = dir.join(agent_name);
        if is_executable_file(&cand) {
            return Some(cand);
        }
        #[cfg(target_os = "windows")]
        {
            let cand_exe = dir.join(format!("{}.exe", agent_name));
            if is_executable_file(&cand_exe) {
                return Some(cand_exe);
            }
        }
    }
    None
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Resolve the executable path for a harness.
/// For `ZedAcp` (and `OpenCode` when a newer Zed-managed v1.x binary is installed alongside a
/// legacy `~/.opencode/bin` install), prefers Zed's external agents registry unless an explicit
/// absolute path was given.
pub fn resolve_harness_binary(kind: HarnessKind, bin: &str) -> Option<PathBuf> {
    let p = Path::new(bin);
    if p.is_absolute() && is_executable_file(p) {
        return Some(p.to_path_buf());
    }
    if kind == HarnessKind::ZedAcp {
        if let Some(zed_bin) = find_zed_external_agent_binary(bin) {
            return Some(zed_bin);
        }
    }
    if kind == HarnessKind::OpenCode && bin == "opencode" {
        if let Some(zed_bin) = find_zed_external_agent_binary("opencode") {
            return Some(zed_bin);
        }
    }
    find_binary_on_path(bin)
}

pub fn find_binary_on_path(bin: &str) -> Option<PathBuf> {
    let p = Path::new(bin);
    if p.is_absolute() && is_executable_file(p) {
        return Some(p.to_path_buf());
    }
    let check_dir = |dir: &Path| -> Option<PathBuf> {
        let cand = dir.join(bin);
        if is_executable_file(&cand) {
            return Some(cand);
        }
        #[cfg(target_os = "windows")]
        {
            let exts = std::env::var("PATHEXT")
                .unwrap_or_else(|_| ".EXE;.CMD;.BAT;.COM".to_string());
            for ext in exts.split(';') {
                let e = ext.trim();
                if e.is_empty() {
                    continue;
                }
                let cand_ext = dir.join(format!("{}{}", bin, e.to_ascii_lowercase()));
                if is_executable_file(&cand_ext) {
                    return Some(cand_ext);
                }
            }
        }
        None
    };

    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            if let Some(found) = check_dir(&dir) {
                return Some(found);
            }
        }
    }
    // Common user-local bin locations on Linux/macOS (prefer modern Zed registry binaries over legacy .opencode/bin)
    if let Ok(home) = std::env::var("HOME") {
        for rel in [".local/bin", ".cargo/bin"] {
            if let Some(found) = check_dir(&PathBuf::from(&home).join(rel)) {
                return Some(found);
            }
        }
    }
    if let Some(found) = find_zed_external_agent_binary(bin) {
        return Some(found);
    }
    if let Ok(home) = std::env::var("HOME") {
        if let Some(found) = check_dir(&PathBuf::from(&home).join(".opencode/bin")) {
            return Some(found);
        }
    }
    None
}

fn configure_process_group(cmd: &mut Command) {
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

async fn terminate_process_group(child: &mut Child, label: &str) {
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        let pgid = -(pid as libc::pid_t);
        unsafe {
            libc::kill(pgid, libc::SIGTERM);
        }
        if tokio::time::timeout(Duration::from_millis(1000), child.wait())
            .await
            .is_ok()
        {
            return;
        }
        tracing::debug!(
            "Harness '{}' (pgid {}) ignored SIGTERM; escalating to SIGKILL",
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

fn merged_no_proxy_value() -> String {
    let existing = std::env::var("NO_PROXY")
        .or_else(|_| std::env::var("no_proxy"))
        .unwrap_or_default();
    if existing.trim().is_empty() {
        "127.0.0.1,localhost".to_string()
    } else if existing.contains("127.0.0.1") && existing.contains("localhost") {
        existing
    } else {
        format!("{},127.0.0.1,localhost", existing.trim_end_matches(','))
    }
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
    tokio::fs::write(&prompt_file, &ctx.prompt).await?;
    tokio::fs::write(&sys_prompt_file, &ctx.system_prompt).await?;

    // Generate harness-specific isolated config files inside workspace_dir
    match config.kind {
        HarnessKind::OpenCode => write_opencode_isolated_config(config, ctx)?,
        HarnessKind::ZedWorkspace => write_zed_isolated_config(config, ctx)?,
        HarnessKind::ZedAcp => {
            if config
                .binary
                .as_deref()
                .map(|b| b.contains("opencode"))
                .unwrap_or(false)
            {
                write_opencode_isolated_config(config, ctx)?;
            }
            return run_zed_acp_stdio(config, ctx).await;
        }
        _ => {}
    }

    let bin_name = config
        .binary
        .as_deref()
        .ok_or_else(|| anyhow!("Harness '{}' has no binary configured", config.name))?;
    let bin_path = resolve_harness_binary(config.kind, bin_name).ok_or_else(|| {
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
        .env("PWD", &ctx.workspace_dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    configure_process_group(&mut cmd);

    // Prevent corporate/sandbox HTTP_PROXY from breaking harness -> 127.0.0.1 bench-proxy
    let no_proxy = merged_no_proxy_value();
    cmd.env("NO_PROXY", &no_proxy)
        .env("no_proxy", &no_proxy)
        .env_remove("HTTP_PROXY")
        .env_remove("HTTPS_PROXY")
        .env_remove("http_proxy")
        .env_remove("https_proxy")
        .env_remove("ALL_PROXY")
        .env_remove("all_proxy");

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

    let mut child = cmd
        .spawn()
        .with_context(|| format!("Failed spawning harness '{}'", bin_path.display()))?;

    let stdout_task = child.stdout.take().map(|mut out| {
        tokio::spawn(async move {
            let mut buf = Vec::new();
            let _ = out.read_to_end(&mut buf).await;
            buf
        })
    });
    let stderr_task = child.stderr.take().map(|mut err| {
        tokio::spawn(async move {
            let mut buf = Vec::new();
            let _ = err.read_to_end(&mut buf).await;
            buf
        })
    });

    let effective_timeout_secs = config.timeout_secs.max(10);
    let timeout = Duration::from_secs(effective_timeout_secs);

    let status = match tokio::time::timeout(timeout, child.wait()).await {
        Ok(res) => res?,
        Err(_) => {
            tracing::warn!(
                "Harness '{}' timed out after {}s; terminating process group",
                config.name,
                effective_timeout_secs
            );
            terminate_process_group(&mut child, &config.name).await;
            let stdout_bytes = match stdout_task {
                Some(t) => tokio::time::timeout(Duration::from_secs(2), t)
                    .await
                    .ok()
                    .and_then(|r| r.ok())
                    .unwrap_or_default(),
                None => Vec::new(),
            };
            let stderr_bytes = match stderr_task {
                Some(t) => tokio::time::timeout(Duration::from_secs(2), t)
                    .await
                    .ok()
                    .and_then(|r| r.ok())
                    .unwrap_or_default(),
                None => Vec::new(),
            };
            let log_text = format!(
                "=== COMMAND (TIMED OUT after {}s) ===\n{} {}\n\n=== STDOUT ===\n{}\n\n=== STDERR ===\n{}\n",
                effective_timeout_secs,
                bin_path.display(),
                args.join(" "),
                String::from_utf8_lossy(&stdout_bytes),
                String::from_utf8_lossy(&stderr_bytes),
            );
            if let Err(e) = tokio::fs::write(ctx.output_dir.join("harness.log"), &log_text).await {
                tracing::warn!("Failed writing timed-out harness.log: {}", e);
            }
            return Err(anyhow!(
                "Harness '{}' timed out after {}s",
                config.name,
                effective_timeout_secs
            ));
        }
    };

    let stdout_bytes = match stdout_task {
        Some(t) => t.await.unwrap_or_default(),
        None => Vec::new(),
    };
    let stderr_bytes = match stderr_task {
        Some(t) => t.await.unwrap_or_default(),
        None => Vec::new(),
    };

    let stdout = String::from_utf8_lossy(&stdout_bytes).to_string();
    let stderr = String::from_utf8_lossy(&stderr_bytes).to_string();
    let exit_code = status.code().unwrap_or(-1);

    // Save full harness log to output_dir/harness.log
    let log_text = format!(
        "=== COMMAND ===\n{} {}\n=== EXIT CODE: {} ===\n\n=== STDOUT ===\n{}\n\n=== STDERR ===\n{}\n",
        bin_path.display(),
        args.join(" "),
        exit_code,
        stdout,
        stderr
    );
    if let Err(e) = tokio::fs::write(ctx.output_dir.join("harness.log"), &log_text).await {
        tracing::warn!(
            "Failed writing harness.log in {}: {}",
            ctx.output_dir.display(),
            e
        );
    }

    let extracted_response = extract_harness_response(config.kind, &stdout);
    Ok(HarnessExecutionOutput {
        exit_code,
        stdout,
        stderr,
        extracted_response,
    })
}

/// Write isolated OpenCode configs inside `workspace_dir` configuring both modern OpenCode v1.x
/// (`opencode.json`) and legacy OpenCode v0.0.x (`.opencode.json`) to route through `bench-proxy`.
fn write_opencode_isolated_config(config: &HarnessConfig, ctx: &HarnessRunContext) -> Result<()> {
    let mut legacy_mcp_map = serde_json::Map::new();
    let mut v1_mcp_map = serde_json::Map::new();
    if config.inject_mcp_servers {
        for srv in ctx.mcp_servers.iter().filter(|s| s.enabled) {
            legacy_mcp_map.insert(
                srv.name.clone(),
                json!({
                    "type": "stdio",
                    "command": srv.command,
                    "args": srv.args,
                    "env": srv.env,
                }),
            );
            let mut cmd_vec = vec![srv.command.clone()];
            cmd_vec.extend(srv.args.clone());
            v1_mcp_map.insert(
                srv.name.clone(),
                json!({
                    "type": "local",
                    "command": cmd_vec,
                    "environment": srv.env,
                }),
            );
        }
    }

    // Modern OpenCode v1.x schema (`opencode.json`)
    let mut v1_cfg = json!({
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "local": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Local Bench Proxy",
                "options": {
                    "baseURL": ctx.proxy_openai_url,
                    "apiKey": "llm-bench-local"
                },
                "models": {
                    &ctx.model_id: {
                        "name": &ctx.model_id,
                        "limit": {
                            "context": 32768,
                            "output": 8192
                        }
                    }
                }
            }
        },
        "model": format!("local/{}", ctx.model_id),
        "small_model": format!("local/{}", ctx.model_id),
        "permission": "allow"
    });
    if !v1_mcp_map.is_empty() {
        v1_cfg["mcp"] = Value::Object(v1_mcp_map);
    }
    fs::write(
        ctx.workspace_dir.join("opencode.json"),
        serde_json::to_string_pretty(&v1_cfg)?,
    )?;

    // Legacy OpenCode v0.0.x schema (`.opencode.json`)
    let legacy_cfg = json!({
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
        "mcpServers": legacy_mcp_map,
        "autoCompact": true
    });

    fs::write(
        ctx.workspace_dir.join(".opencode.json"),
        serde_json::to_string_pretty(&legacy_cfg)?,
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
    let bin_path = resolve_harness_binary(config.kind, bin_name)
        .ok_or_else(|| anyhow!("ACP agent binary '{}' not found", bin_name))?;

    let prompt_file = ctx.output_dir.join("user_prompt.txt");
    let sys_prompt_file = ctx.output_dir.join("system_prompt.txt");
    let args: Vec<String> = config
        .args_template
        .iter()
        .map(|a| substitute_placeholders(a, ctx, &prompt_file, &sys_prompt_file))
        .collect();

    let mut cmd = Command::new(&bin_path);
    let no_proxy = merged_no_proxy_value();
    cmd.args(&args)
        .current_dir(&ctx.workspace_dir)
        .env("PWD", &ctx.workspace_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .env("NO_PROXY", &no_proxy)
        .env("no_proxy", &no_proxy)
        .env_remove("HTTP_PROXY")
        .env_remove("HTTPS_PROXY")
        .env_remove("http_proxy")
        .env_remove("https_proxy")
        .env_remove("ALL_PROXY")
        .env_remove("all_proxy");
    configure_process_group(&mut cmd);

    for (k, v) in &config.env {
        cmd.env(
            k,
            substitute_placeholders(v, ctx, &prompt_file, &sys_prompt_file),
        );
    }

    tracing::info!(
        "Launching Zed ACP harness '{}' ({} {:?}) in {}",
        config.name,
        bin_path.display(),
        args,
        ctx.workspace_dir.display()
    );

    let mut child = cmd
        .spawn()
        .with_context(|| format!("Failed spawning ACP agent '{}'", bin_path.display()))?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| anyhow!("ACP agent stdin unavailable"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("ACP agent stdout unavailable"))?;

    // Drain stderr asynchronously into a bounded ring buffer so verbose ACP agents NEVER deadlock on a 64 KiB pipe!
    let stderr_ring = Arc::new(Mutex::new(VecDeque::<String>::with_capacity(200)));
    let stderr_task = child.stderr.take().map(|stderr| {
        let ring_bg = Arc::clone(&stderr_ring);
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                tracing::debug!(harness = "zed-acp", "stderr: {}", line);
                let mut guard = ring_bg.lock().unwrap_or_else(|e| e.into_inner());
                if guard.len() >= 200 {
                    guard.pop_front();
                }
                guard.push_back(line);
            }
        })
    });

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
    let effective_timeout_secs = config.timeout_secs.max(15);
    let timeout = Duration::from_secs(effective_timeout_secs);
    let mut session_id = String::new();
    let mut sent_session_new = false;
    let mut sent_prompt = false;
    let mut completed_prompt = false;

    let run_loop = async {
        while let Some(line) = reader.next_line().await? {
            transcript.push_str(&line);
            transcript.push('\n');
            let val = match serde_json::from_str::<Value>(&line) {
                Ok(v) => v,
                Err(e) => {
                    tracing::debug!("Zed ACP skipped non-JSON stdout line: {}", e);
                    continue;
                }
            };

            let id = val.get("id").and_then(|v| v.as_i64());
            if let Some(err_obj) = val.get("error") {
                if matches!(id, Some(1) | Some(2) | Some(3)) {
                    return Err(anyhow!(
                        "ACP JSON-RPC error for request id={:?}: {}",
                        id,
                        err_obj
                    ));
                }
            }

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
                completed_prompt = true;
                break;
            } else if val.get("method").and_then(|m| m.as_str()) == Some("session/request_permission")
            {
                // Auto-approve tool permissions inside the isolated benchmark workspace so headless ACP runs don't stall
                if let Some(req_id) = val.get("id").cloned() {
                    let chosen_option = val
                        .pointer("/params/options")
                        .and_then(|o| o.as_array())
                        .and_then(|opts| {
                            opts.iter()
                                .find(|o| {
                                    matches!(
                                        o.get("kind").and_then(|k| k.as_str()),
                                        Some("allow_always" | "allow_once")
                                    )
                                })
                                .or_else(|| opts.first())
                                .and_then(|o| o.get("optionId").and_then(|s| s.as_str()))
                        })
                        .unwrap_or("allow");
                    send_rpc(
                        &mut stdin,
                        json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "outcome": {
                                    "outcome": "selected",
                                    "optionId": chosen_option
                                }
                            }
                        }),
                    )
                    .await?;
                }
            } else if val.get("method").and_then(|m| m.as_str()) == Some("session/update") {
                let update_kind = val
                    .pointer("/params/update/sessionUpdate")
                    .and_then(|v| v.as_str());
                // Skip thought-only chunks so extracted_response captures visible assistant output
                if update_kind != Some("agent_thought_chunk") {
                    if let Some(txt) = val
                        .pointer("/params/update/content/text")
                        .and_then(|v| v.as_str())
                    {
                        collected_text.push_str(txt);
                    }
                }
            }
        }
        Ok::<(), anyhow::Error>(())
    };

    let loop_outcome = tokio::time::timeout(timeout, run_loop).await;
    drop(stdin);

    let child_exit = if completed_prompt {
        terminate_process_group(&mut child, &config.name).await;
        Some(0)
    } else {
        // If stdout hit EOF early, observe the child's actual exit code before killing leftovers
        let status = match tokio::time::timeout(Duration::from_millis(500), child.wait()).await {
            Ok(Ok(st)) => st.code(),
            _ => {
                terminate_process_group(&mut child, &config.name).await;
                None
            }
        };
        status
    };

    if let Some(t) = stderr_task {
        let _ = tokio::time::timeout(Duration::from_millis(500), t).await;
    }
    let stderr_text = {
        let guard = stderr_ring.lock().unwrap_or_else(|e| e.into_inner());
        guard.iter().cloned().collect::<Vec<_>>().join("\n")
    };

    let full_log = format!(
        "=== ACP COMMAND ===\n{} {}\n\n=== STDOUT TRANSCRIPT ===\n{}\n\n=== STDERR ===\n{}\n",
        bin_path.display(),
        args.join(" "),
        transcript,
        stderr_text
    );
    if let Err(e) = tokio::fs::write(ctx.output_dir.join("harness.log"), &full_log).await {
        tracing::warn!("Failed writing ACP harness.log: {}", e);
    }

    match loop_outcome {
        Err(_) => {
            return Err(anyhow!(
                "Harness '{}' (Zed ACP) timed out after {}s",
                config.name,
                effective_timeout_secs
            ));
        }
        Ok(Err(e)) => {
            return Err(anyhow!(
                "Harness '{}' (Zed ACP) failed: {}{}",
                config.name,
                e,
                if stderr_text.is_empty() {
                    String::new()
                } else {
                    format!("\nStderr:\n{}", stderr_text)
                }
            ));
        }
        Ok(Ok(())) => {}
    }

    if !completed_prompt {
        let code = child_exit.unwrap_or(-1);
        return Err(anyhow!(
            "Harness '{}' (Zed ACP) exited before completing session/prompt (exit code {}){}",
            config.name,
            code,
            if stderr_text.is_empty() {
                String::new()
            } else {
                format!("\nStderr:\n{}", stderr_text)
            }
        ));
    }

    Ok(HarnessExecutionOutput {
        exit_code: 0,
        stdout: transcript,
        stderr: stderr_text,
        extracted_response: collected_text,
    })
}

fn substitute_placeholders(
    template: &str,
    ctx: &HarnessRunContext,
    prompt_file: &Path,
    sys_prompt_file: &Path,
) -> String {
    let workspace_s = ctx.workspace_dir.display().to_string();
    let output_dir_s = ctx.output_dir.display().to_string();
    let prompt_file_s = prompt_file.display().to_string();
    let sys_prompt_file_s = sys_prompt_file.display().to_string();
    let combined_prompt = if ctx.system_prompt.trim().is_empty() {
        ctx.prompt.clone()
    } else {
        format!("{}\n\n{}", ctx.system_prompt, ctx.prompt)
    };
    replace_placeholders_single_pass(
        template,
        &[
            ("{{proxy_url}}", &ctx.proxy_base_url),
            ("{{proxy_openai_url}}", &ctx.proxy_openai_url),
            ("{{proxy_ollama_url}}", &ctx.proxy_ollama_url),
            ("{{model}}", &ctx.model_id),
            ("{{workspace}}", &workspace_s),
            ("{{output_dir}}", &output_dir_s),
            ("{{prompt}}", &ctx.prompt),
            ("{{combined_prompt}}", &combined_prompt),
            ("{{prompt_file}}", &prompt_file_s),
            ("{{system_prompt}}", &ctx.system_prompt),
            ("{{system_prompt_file}}", &sys_prompt_file_s),
        ],
    )
}

fn extract_json_response_field(val: &Value) -> Option<String> {
    for ptr in ["/response", "/result", "/content", "/message", "/text"] {
        if let Some(s) = val.pointer(ptr).and_then(|v| v.as_str()) {
            if !s.is_empty() {
                return Some(s.to_string());
            }
        }
    }
    None
}

fn extract_harness_response(kind: HarnessKind, stdout: &str) -> String {
    if matches!(kind, HarnessKind::OpenCode | HarnessKind::ClaudeCode) {
        let trimmed = stdout.trim();
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            if let Some(s) = extract_json_response_field(&val) {
                return s;
            }
        }
        // OpenCode v1.x `--format json` emits NDJSON events with `{"type":"text","part":{"text":"..."}}`
        if kind == HarnessKind::OpenCode {
            let mut text_parts = Vec::new();
            for line in trimmed.lines() {
                let l = line.trim();
                if l.starts_with('{') {
                    if let Ok(val) = serde_json::from_str::<Value>(l) {
                        if val.get("type").and_then(|v| v.as_str()) == Some("text") {
                            if let Some(t) = val.pointer("/part/text").and_then(|v| v.as_str()) {
                                if !t.is_empty() {
                                    text_parts.push(t.to_string());
                                }
                            }
                        }
                    }
                }
            }
            if !text_parts.is_empty() {
                return text_parts.join("\n");
            }
        }
        // Fallback for NDJSON / log-prefixed JSON output: scan lines in reverse for the final JSON record
        for line in trimmed.lines().rev() {
            let l = line.trim();
            if l.starts_with('{') {
                if let Ok(val) = serde_json::from_str::<Value>(l) {
                    if let Some(s) = extract_json_response_field(&val) {
                        return s;
                    }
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

        // 1. OpenCode mock script (also asserts `PWD` env matches isolated workspace_dir!)
        let oc_script = tmp.join("mock_opencode.sh");
        make_exec_script(
            &oc_script,
            "#!/bin/sh\nif [ \"$PWD\" != \"$(pwd)\" ]; then echo 'PWD mismatch' >&2; exit 2; fi\necho '{\"response\":\"opencode-answer\"}'\n",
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

    #[tokio::test]
    async fn test_regression_acp_large_stderr_no_deadlock_and_error_propagation() {
        let tmp = std::env::temp_dir().join(format!("llm_bench_acp_reg_{}", std::process::id()));
        let ws = tmp.join("ws");
        let out = tmp.join("out");
        fs::create_dir_all(&ws).unwrap();
        fs::create_dir_all(&out).unwrap();

        let ctx = HarnessRunContext {
            workspace_dir: ws.clone(),
            output_dir: out.clone(),
            proxy_base_url: "http://127.0.0.1:9999".into(),
            proxy_openai_url: "http://127.0.0.1:9999/v1".into(),
            proxy_ollama_url: "http://127.0.0.1:9999".into(),
            model_id: "tiny:q8".into(),
            prompt: "Explain {{system_prompt}}".into(),
            system_prompt: "SYS_SECRET".into(),
            mcp_servers: Vec::new(),
        };

        // 1. Harness preset lookup matches both hyphenated and snake_case names
        let presets = default_harness_presets();
        assert_eq!(find_harness_preset(&presets, "zed_acp").unwrap().name, "zed-acp");
        assert_eq!(find_harness_preset(&presets, "claude_code").unwrap().name, "claude-code");

        // 2. NDJSON extraction fallback
        let ndjson = "debug line\n{\"type\":\"step\"}\n{\"result\":\"final-ndjson\"}\n";
        assert_eq!(
            extract_harness_response(HarnessKind::ClaudeCode, ndjson),
            "final-ndjson"
        );

        // 3. ACP agent writing >100 KiB to stderr must NOT deadlock on 64 KiB pipe
        let noisy_acp = tmp.join("noisy_acp.py");
        make_exec_script(
            &noisy_acp,
            r#"#!/usr/bin/env python3
import sys, json
# Write >100 KiB to stderr before responding (exceeds Linux 64 KiB pipe buffer)
for n in range(1500):
    sys.stderr.write(f"log-line-{n:04d}-" + ("x" * 70) + "\n")
sys.stderr.flush()
for line in sys.stdin:
    msg = json.loads(line)
    m, i = msg.get("method"), msg.get("id")
    if m == "initialize":
        print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"protocolVersion":1}}), flush=True)
    elif m == "session/new":
        print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"sessionId":"s1"}}), flush=True)
    elif m == "session/prompt":
        print(json.dumps({"jsonrpc":"2.0","method":"session/update","params":{"update":{"content":{"text":"noisy-ok"}}}}), flush=True)
        print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"stopReason":"end_turn"}}), flush=True)
        break
"#,
        );
        let noisy_cfg = HarnessConfig {
            name: "zed-acp-noisy".into(),
            kind: HarnessKind::ZedAcp,
            binary: Some(noisy_acp.to_string_lossy().to_string()),
            args_template: vec![],
            env: BTreeMap::new(),
            timeout_secs: 15,
            inject_mcp_servers: false,
            notes: String::new(),
        };
        let res = run_external_harness(&noisy_cfg, &ctx).await.unwrap();
        assert_eq!(res.exit_code, 0);
        assert_eq!(res.extracted_response, "noisy-ok");
        assert!(!res.stderr.is_empty());

        // 4. ACP JSON-RPC error must return Err (NOT fake exit_code 0)
        let err_acp = tmp.join("err_acp.py");
        make_exec_script(
            &err_acp,
            r#"#!/usr/bin/env python3
import sys, json
for line in sys.stdin:
    msg = json.loads(line)
    print(json.dumps({"jsonrpc":"2.0","id":msg.get("id"),"error":{"code":-32000,"message":"boom"}}), flush=True)
    break
"#,
        );
        let err_cfg = HarnessConfig {
            name: "zed-acp-err".into(),
            kind: HarnessKind::ZedAcp,
            binary: Some(err_acp.to_string_lossy().to_string()),
            args_template: vec![],
            env: BTreeMap::new(),
            timeout_secs: 15,
            inject_mcp_servers: false,
            notes: String::new(),
        };
        assert!(run_external_harness(&err_cfg, &ctx).await.is_err());

        // 5. Premature ACP crash must return Err (NOT fake exit_code 0)
        let crash_acp = tmp.join("crash_acp.sh");
        make_exec_script(&crash_acp, "#!/bin/sh\necho 'fatal' >&2\nexit 1\n");
        let crash_cfg = HarnessConfig {
            name: "zed-acp-crash".into(),
            kind: HarnessKind::ZedAcp,
            binary: Some(crash_acp.to_string_lossy().to_string()),
            args_template: vec![],
            env: BTreeMap::new(),
            timeout_secs: 15,
            inject_mcp_servers: false,
            notes: String::new(),
        };
        assert!(run_external_harness(&crash_cfg, &ctx).await.is_err());

        // 6. OpenCode v1.x NDJSON response extraction & `opencode.json` schema + ACP permission approval
        let v1_ndjson = "{\"type\":\"step_start\"}\n{\"type\":\"text\",\"part\":{\"text\":\"hello v1\"}}\n{\"type\":\"step_finish\"}\n";
        assert_eq!(
            extract_harness_response(HarnessKind::OpenCode, v1_ndjson),
            "hello v1"
        );
        let perm_acp = tmp.join("perm_acp.py");
        make_exec_script(
            &perm_acp,
            r#"#!/usr/bin/env python3
import sys, json
for line in sys.stdin:
    msg = json.loads(line)
    m, i = msg.get("method"), msg.get("id")
    if m == "initialize":
        print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"protocolVersion":1}}), flush=True)
    elif m == "session/new":
        print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"sessionId":"s1"}}), flush=True)
    elif m == "session/prompt":
        print(json.dumps({"jsonrpc":"2.0","id":99,"method":"session/request_permission","params":{"options":[{"optionId":"allow-once","kind":"allow_once"}]}}), flush=True)
        perm_reply = json.loads(sys.stdin.readline())
        assert perm_reply["result"]["outcome"]["optionId"] == "allow-once"
        print(json.dumps({"jsonrpc":"2.0","method":"session/update","params":{"update":{"sessionUpdate":"agent_thought_chunk","content":{"text":"secret-thought"}}}}), flush=True)
        print(json.dumps({"jsonrpc":"2.0","method":"session/update","params":{"update":{"sessionUpdate":"agent_message_chunk","content":{"text":"approved-ok"}}}}), flush=True)
        print(json.dumps({"jsonrpc":"2.0","id":i,"result":{"stopReason":"end_turn"}}), flush=True)
        break
"#,
        );
        let perm_cfg = HarnessConfig {
            name: "zed-acp-perm".into(),
            kind: HarnessKind::ZedAcp,
            binary: Some(perm_acp.to_string_lossy().to_string()),
            args_template: vec![],
            env: BTreeMap::new(),
            timeout_secs: 15,
            inject_mcp_servers: false,
            notes: String::new(),
        };
        let pres = run_external_harness(&perm_cfg, &ctx).await.unwrap();
        assert_eq!(pres.exit_code, 0);
        assert_eq!(pres.extracted_response, "approved-ok");

        let _ = fs::remove_dir_all(&tmp);
    }
}

