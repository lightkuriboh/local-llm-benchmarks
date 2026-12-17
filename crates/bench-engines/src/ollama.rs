use crate::{
    configure_process_group, encode_base64, format_stderr_tail, pick_ephemeral_port,
    shared_loopback_client, spawn_stderr_ring, start_kill_process_group,
    terminate_child_process_group, ChatCompletionOutput, ChatMessage, ToolCallRequest,
};
use anyhow::{anyhow, Context, Result};
use bench_core::{DiscoveredModel, EngineKind, OllamaRecipe, RawTurnCapture, SamplingParams};
use futures::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::process::{Child, Command};

static EPHEMERAL_OLLAMA_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Build the Modelfile contents used when temporarily importing a local GGUF (and optional mmproj)
/// into an isolated ephemeral Ollama model store.
pub fn build_temporary_modelfile(
    gguf_path: &Path,
    mmproj_path: Option<&Path>,
    directives: &[String],
) -> String {
    let mut lines = Vec::new();
    lines.push(format!("FROM {}", gguf_path.display()));
    if let Some(mm) = mmproj_path {
        lines.push(format!("FROM {}", mm.display()));
    }
    for d in directives {
        let trimmed = d.trim();
        if !trimmed.is_empty() {
            lines.push(trimmed.to_string());
        }
    }
    lines.join("\n") + "\n"
}

/// Isolated ephemeral `ollama serve` session bound to a dedicated loopback port with strict
/// GPU visibility & runtime environment controls (`CUDA_VISIBLE_DEVICES`, `OLLAMA_VULKAN=0`,
/// `OLLAMA_SCHED_SPREAD`, `OLLAMA_FLASH_ATTENTION`, `OLLAMA_KV_CACHE_TYPE`, etc.).
/// When `recipe.import_gguf_path` is set, also manages an isolated temporary `OLLAMA_MODELS` store
/// and deletes it on shutdown/drop to reclaim 100% of temporary disk space.
pub struct OllamaSession {
    child: Option<Child>,
    base_url: String,
    model_name: String,
    server_startup_ms: f64,
    stderr_lines: Arc<Mutex<VecDeque<String>>>,
    temp_models_dir: Option<PathBuf>,
    delete_temp_dir: bool,
}

impl OllamaSession {
    pub async fn start(recipe: &OllamaRecipe, model_label: &str) -> Result<Self> {
        let binary = find_ollama_binary(recipe.binary_path.as_deref()).ok_or_else(|| {
            anyhow!(
                "Could not find `ollama` binary for isolated GPU run. Set recipe.binary_path or add ollama to PATH."
            )
        })?;

        // If importing a local GGUF, allocate a dedicated writable temporary OLLAMA_MODELS directory
        // so the system Ollama registry is never mutated and disk space is reclaimed on teardown.
        let mut temp_models_dir: Option<PathBuf> = None;
        let delete_temp_dir = recipe.delete_imported_after_run || recipe.import_gguf_path.is_some();
        if let Some(ref gguf) = recipe.import_gguf_path {
            if !gguf.is_file() {
                return Err(anyhow!(
                    "Ollama import_gguf_path does not exist or is not a file: {}",
                    gguf.display()
                ));
            }
            if let Some(ref mm) = recipe.import_mmproj_path {
                if !mm.is_file() {
                    return Err(anyhow!(
                        "Ollama import_mmproj_path does not exist or is not a file: {}",
                        mm.display()
                    ));
                }
            }
            let base_parent = recipe
                .models_dir
                .clone()
                .unwrap_or_else(std::env::temp_dir);
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_millis())
                .unwrap_or(0);
            let seq = EPHEMERAL_OLLAMA_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = base_parent.join(format!(
                "llm_bench_ollama_tmp_{}_{}_{}",
                std::process::id(),
                ts,
                seq
            ));
            std::fs::create_dir_all(&dir).with_context(|| {
                format!(
                    "Failed creating temporary OLLAMA_MODELS dir {}",
                    dir.display()
                )
            })?;
            temp_models_dir = Some(dir);
        }

        let port = pick_ephemeral_port()?;
        let host_addr = format!("127.0.0.1:{}", port);
        let base_url = format!("http://{}", host_addr);

        let mut cmd = Command::new(&binary);
        cmd.arg("serve")
            .env("OLLAMA_HOST", &host_addr)
            .env("OLLAMA_NO_CLOUD", "1")
            .env("NO_PROXY", "127.0.0.1,localhost")
            .env_remove("HTTP_PROXY")
            .env_remove("HTTPS_PROXY")
            .env_remove("http_proxy")
            .env_remove("https_proxy")
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        if let Some(ref tmp_dir) = temp_models_dir {
            cmd.env("OLLAMA_MODELS", tmp_dir);
        } else if let Some(models_dir) = find_ollama_models_dir(recipe.models_dir.as_deref()) {
            cmd.env("OLLAMA_MODELS", &models_dir);
        }
        if let Some(ctx) = recipe.num_ctx {
            // Ensures OpenAI-compatible clients (external harnesses via /v1/chat/completions)
            // honor the configured context window just like direct /api/chat calls.
            cmd.env("OLLAMA_CONTEXT_LENGTH", ctx.to_string());
        }

        if let Some(gpu_cfg) = &recipe.gpu_config {
            let env_map = gpu_cfg.isolation_env(true);
            let env_keys: Vec<&str> = env_map.iter().map(|(k, _)| k.as_str()).collect();
            tracing::info!(
                "Spawning isolated ollama serve on {} (profile='{}', mode={:?}, env_keys={:?})",
                host_addr,
                gpu_cfg.profile_name,
                gpu_cfg.mode,
                env_keys
            );
            for (k, v) in env_map {
                cmd.env(k, v);
            }
        } else {
            // Default isolated spawn still disables slow iGPU Vulkan probing when CUDA is expected
            cmd.env("OLLAMA_VULKAN", "0");
            tracing::info!("Spawning isolated ollama serve on {}", host_addr);
        }

        configure_process_group(&mut cmd);

        let t_start = Instant::now();
        let mut child = cmd
            .spawn()
            .with_context(|| format!("Failed to spawn isolated ollama serve at {}", binary.display()))?;

        let stderr_lines = if let Some(stderr) = child.stderr.take() {
            spawn_stderr_ring(stderr, "ollama-serve")
        } else {
            Arc::new(Mutex::new(VecDeque::new()))
        };

        let client = shared_loopback_client()?;
        let version_url = format!("{}/api/version", base_url);
        let deadline = Instant::now() + Duration::from_secs(45);
        loop {
            if let Some(status) = child.try_wait()? {
                if let Some(ref d) = temp_models_dir {
                    let _ = std::fs::remove_dir_all(d);
                }
                let tail = format_stderr_tail(&stderr_lines);
                return Err(anyhow!(
                    "Isolated ollama serve exited prematurely ({}).\nStderr tail:\n{}",
                    status,
                    tail
                ));
            }
            if let Ok(resp) = client
                .get(&version_url)
                .timeout(Duration::from_secs(3))
                .send()
                .await
            {
                if resp.status().is_success() {
                    break;
                }
            }
            if Instant::now() >= deadline {
                terminate_child_process_group(&mut child, "ollama-serve").await;
                if let Some(ref d) = temp_models_dir {
                    let _ = std::fs::remove_dir_all(d);
                }
                let tail = format_stderr_tail(&stderr_lines);
                return Err(anyhow!(
                    "Timed out waiting for isolated ollama serve at {}.\nStderr tail:\n{}",
                    version_url,
                    tail
                ));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }

        // Perform temporary GGUF import against the ephemeral isolated server if requested.
        if let (Some(ref gguf), Some(ref tmp_dir)) = (&recipe.import_gguf_path, &temp_models_dir) {
            let modelfile_path = tmp_dir.join("Modelfile");
            let modelfile_body = build_temporary_modelfile(
                gguf,
                recipe.import_mmproj_path.as_deref(),
                &recipe.import_modelfile_directives,
            );
            tokio::fs::write(&modelfile_path, &modelfile_body).await?;
            tracing::info!(
                "Temporarily importing local GGUF into isolated Ollama store as '{}' from {}",
                model_label,
                gguf.display()
            );
            let mut create_cmd = Command::new(&binary);
            create_cmd
                .arg("create")
                .arg(model_label)
                .arg("-f")
                .arg(&modelfile_path)
                .env("OLLAMA_HOST", &host_addr)
                .env("NO_PROXY", "127.0.0.1,localhost")
                .env_remove("HTTP_PROXY")
                .env_remove("HTTPS_PROXY")
                .env_remove("http_proxy")
                .env_remove("https_proxy")
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            let out = create_cmd.output().await.with_context(|| {
                format!(
                    "Failed running `ollama create {}` for {}",
                    model_label,
                    gguf.display()
                )
            })?;
            if !out.status.success() {
                terminate_child_process_group(&mut child, "ollama-serve").await;
                let _ = std::fs::remove_dir_all(tmp_dir);
                let stderr_s = String::from_utf8_lossy(&out.stderr);
                let stdout_s = String::from_utf8_lossy(&out.stdout);
                return Err(anyhow!(
                    "Temporary Ollama GGUF import failed for '{}' ({}): {}{}",
                    model_label,
                    out.status,
                    stderr_s.trim(),
                    if stdout_s.trim().is_empty() {
                        String::new()
                    } else {
                        format!(" | {}", stdout_s.trim())
                    }
                ));
            }
            tracing::info!(
                "Temporary Ollama import of '{}' succeeded in {:.1}s",
                model_label,
                t_start.elapsed().as_secs_f64()
            );
        }

        let server_startup_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        tracing::info!(
            "Isolated ollama serve ready on {} in {:.0} ms",
            base_url,
            server_startup_ms
        );

        Ok(Self {
            child: Some(child),
            base_url,
            model_name: model_label.to_string(),
            server_startup_ms,
            stderr_lines,
            temp_models_dir,
            delete_temp_dir,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn server_startup_ms(&self) -> f64 {
        self.server_startup_ms
    }

    pub fn stderr_tail(&self) -> String {
        format_stderr_tail(&self.stderr_lines)
    }

    pub async fn shutdown(&mut self) -> Result<()> {
        if let Some(mut child) = self.child.take() {
            terminate_child_process_group(&mut child, "ollama-serve").await;
        }
        if self.delete_temp_dir {
            if let Some(dir) = self.temp_models_dir.take() {
                tracing::info!(
                    "Removing temporary imported Ollama store {} to free disk space",
                    dir.display()
                );
                let _ = tokio::fs::remove_dir_all(&dir).await;
            }
        }
        Ok(())
    }
}

impl Drop for OllamaSession {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            start_kill_process_group(&mut child);
        }
        if self.delete_temp_dir {
            if let Some(dir) = self.temp_models_dir.take() {
                let _ = std::fs::remove_dir_all(&dir);
            }
        }
    }
}

pub fn find_ollama_binary(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Some(p.to_path_buf());
        }
    }
    let exe_name = if cfg!(target_os = "windows") {
        "ollama.exe"
    } else {
        "ollama"
    };
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let cand = dir.join(exe_name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    for dir in ["/usr/local/bin", "/usr/bin", "/opt/homebrew/bin"] {
        let cand = Path::new(dir).join(exe_name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn dir_has_ollama_blobs(dir: &Path) -> bool {
    let blobs = dir.join("blobs");
    std::fs::read_dir(blobs)
        .ok()
        .and_then(|mut it| it.next())
        .is_some()
}

/// Auto-discover the directory containing pulled Ollama blobs/manifests (`OLLAMA_MODELS`,
/// user store if populated, or system daemon store `/usr/share/ollama/.ollama/models`).
pub fn find_ollama_models_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.is_dir() {
            return Some(p.to_path_buf());
        }
    }
    if let Ok(env_dir) = std::env::var("OLLAMA_MODELS") {
        let p = PathBuf::from(env_dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    let mut candidates = Vec::new();
    if let Ok(home) = std::env::var("HOME") {
        candidates.push(PathBuf::from(&home).join(".ollama/models"));
    }
    if let Ok(up) = std::env::var("USERPROFILE") {
        candidates.push(PathBuf::from(&up).join(".ollama/models"));
    }
    candidates.push(PathBuf::from("/usr/share/ollama/.ollama/models"));
    candidates.push(PathBuf::from("/var/lib/ollama/.ollama/models"));

    // Prefer the first candidate that actually holds model blobs (avoids empty ~/.ollama/models shadowing system models)
    for cand in &candidates {
        if dir_has_ollama_blobs(cand) {
            return Some(cand.clone());
        }
    }
    candidates.into_iter().find(|c| c.is_dir())
}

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
/// Supports both legacy `manifests/registry.ollama.ai/...` and Ollama v0.40+ `manifests-v2/ollama.com/...`.
pub fn resolve_ollama_gguf_blob(model_tag: &str) -> Option<PathBuf> {
    resolve_ollama_layer_blob(model_tag, "application/vnd.ollama.image.model")
}

/// Resolve an Ollama multimodal model's vision projector (`mmproj`) blob when present.
pub fn resolve_ollama_mmproj_blob(model_tag: &str) -> Option<PathBuf> {
    resolve_ollama_layer_blob(model_tag, "application/vnd.ollama.image.projector")
}

fn resolve_ollama_layer_blob(model_tag: &str, media_type: &str) -> Option<PathBuf> {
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
    let v2_registry = if registry == "registry.ollama.ai" {
        "ollama.com"
    } else {
        registry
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
        let v1_path = root
            .join("manifests")
            .join(registry)
            .join(&namespace_repo)
            .join(tag_part);
        if let Some(blob) = parse_ollama_manifest_layer(&root, &v1_path, media_type) {
            return Some(blob);
        }
        let v2_path = root
            .join("manifests-v2")
            .join(v2_registry)
            .join(&namespace_repo)
            .join(tag_part);
        if let Some(blob) = parse_ollama_manifest_layer(&root, &v2_path, media_type) {
            return Some(blob);
        }
    }
    None
}

fn parse_ollama_manifest_layer(
    models_root: &Path,
    manifest_path: &Path,
    expected_media_type: &str,
) -> Option<PathBuf> {
    let text = std::fs::read_to_string(manifest_path).ok()?;
    let json: Value = serde_json::from_str(&text).ok()?;
    let layers = json.get("layers")?.as_array()?;
    for layer in layers {
        let media = layer.get("mediaType").and_then(|v| v.as_str()).unwrap_or("");
        if media == expected_media_type {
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

#[cfg(test)]
fn parse_ollama_manifest_gguf(models_root: &Path, manifest_path: &Path) -> Option<PathBuf> {
    parse_ollama_manifest_layer(
        models_root,
        manifest_path,
        "application/vnd.ollama.image.model",
    )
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
        if !m.images.is_empty() {
            let mut encoded = Vec::with_capacity(m.images.len());
            for img_path in &m.images {
                let bytes = tokio::fs::read(img_path).await.with_context(|| {
                    format!("Failed reading prompt image '{}'", img_path.display())
                })?;
                encoded.push(Value::String(encode_base64(&bytes)));
            }
            obj["images"] = Value::Array(encoded);
        }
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
    if let Some(tk) = sampling.top_k {
        options.insert("top_k".to_string(), json!(tk));
    }
    if let Some(mp) = sampling.min_p {
        options.insert("min_p".to_string(), json!(mp));
    }
    if let Some(seed) = sampling.seed {
        options.insert("seed".to_string(), json!(seed));
    }
    if let Some(rp) = sampling.repeat_penalty {
        options.insert("repeat_penalty".to_string(), json!(rp));
    }
    if let Some(pp) = sampling.presence_penalty {
        options.insert("presence_penalty".to_string(), json!(pp));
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
    if let Some(mg) = recipe.main_gpu {
        options.insert("main_gpu".to_string(), json!(mg));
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
        server_startup_ms: None,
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
                images: Vec::new(),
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
                images: Vec::new(),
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

    #[tokio::test]
    async fn test_isolated_ollama_session_env_and_multimodal_payload() {
        use bench_core::{GpuRunConfig, GpuSelectionMode};
        use std::os::unix::fs::PermissionsExt;

        let tmp = std::env::temp_dir().join(format!("llm_bench_iso_ollama_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // Create a dummy JPEG image and a mock `ollama` executable that records its env vars & POST body
        let img_path = tmp.join("sample.jpg");
        std::fs::write(&img_path, b"\xFF\xD8\xFF\xE0mockjpeg").unwrap();
        let env_dump = tmp.join("captured_env.json");
        let body_dump = tmp.join("captured_body.json");

        let mock_bin_tmp = tmp.join("mock_ollama.py.tmp");
        let mock_bin = tmp.join("mock_ollama.py");
        let script = format!(
            r#"#!/usr/bin/env python3
import os, sys, json, http.server
host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
port = int(host.split(":")[-1])
with open({env_dump:?}, "w") as f:
    json.dump({{k: os.environ.get(k) for k in ["CUDA_VISIBLE_DEVICES","CUDA_DEVICE_ORDER","OLLAMA_VULKAN","OLLAMA_SCHED_SPREAD","OLLAMA_FLASH_ATTENTION","OLLAMA_KV_CACHE_TYPE"]}}, f)
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{{"version":"0.40-iso"}}')
    def do_POST(self):
        l = int(self.headers.get("Content-Length", 0))
        data = self.rfile.read(l).decode("utf-8")
        with open({body_dump:?}, "w") as f:
            f.write(data)
        self.send_response(200); self.end_headers()
        self.wfile.write(b'{{"message":{{"role":"assistant","content":"vision-ok"}},"done":false}}\n{{"done":true,"load_duration":25000000,"prompt_eval_count":15,"prompt_eval_duration":5000000,"eval_count":3,"eval_duration":15000000}}\n')
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
"#,
            env_dump = env_dump.to_string_lossy(),
            body_dump = body_dump.to_string_lossy(),
        );
        std::fs::write(&mock_bin_tmp, script).unwrap();
        std::fs::set_permissions(&mock_bin_tmp, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::rename(&mock_bin_tmp, &mock_bin).unwrap();

        let gpu_cfg = GpuRunConfig {
            profile_name: "gpu1-iso".into(),
            mode: GpuSelectionMode::Single,
            gpu_indices: vec![1],
            gpu_uuids: vec!["GPU-MOCK-1".into()],
            main_gpu: Some(0),
            sched_spread: Some(false),
            flash_attention: Some(true),
            kv_cache_type: Some("q8_0".into()),
            ..Default::default()
        };
        let recipe = OllamaRecipe {
            binary_path: Some(mock_bin),
            spawn_isolated_server: true,
            gpu_config: Some(gpu_cfg),
            ..Default::default()
        };
        let mut target = bench_core::ModelTarget::ollama("gemma4:e2b", "gpu1-iso");
        target.recipe = bench_core::EngineRecipe::Ollama(recipe);

        let session = crate::ActiveEngineSession::prepare(&target).await.unwrap();
        assert!(session.server_startup_ms().is_some());
        let out = session
            .stream_chat(
                &[ChatMessage {
                    role: "user".into(),
                    content: "Describe this image".into(),
                    tool_call_id: None,
                    tool_calls: None,
                    images: vec![img_path.clone()],
                }],
                &SamplingParams::default(),
                &[],
                None,
                |_| {},
            )
            .await
            .unwrap();
        assert_eq!(out.content, "vision-ok");
        session.teardown().await.unwrap();

        let env_val: Value =
            serde_json::from_str(&std::fs::read_to_string(&env_dump).unwrap()).unwrap();
        assert_eq!(env_val["CUDA_VISIBLE_DEVICES"], "GPU-MOCK-1");
        assert_eq!(env_val["CUDA_DEVICE_ORDER"], "PCI_BUS_ID");
        assert_eq!(env_val["OLLAMA_VULKAN"], "0");
        assert_eq!(env_val["OLLAMA_SCHED_SPREAD"], "0");
        assert_eq!(env_val["OLLAMA_KV_CACHE_TYPE"], "q8_0");

        let body_val: Value =
            serde_json::from_str(&std::fs::read_to_string(&body_dump).unwrap()).unwrap();
        let imgs = body_val["messages"][0]["images"].as_array().unwrap();
        assert_eq!(imgs.len(), 1);
        assert_eq!(imgs[0].as_str().unwrap(), encode_base64(b"\xFF\xD8\xFF\xE0mockjpeg"));

        // Also test manifests-v2 model + projector resolution
        let blobs = tmp.join("blobs");
        let v2_dir = tmp.join("manifests-v2/ollama.com/library/gemma4");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(&v2_dir).unwrap();
        let model_blob = blobs.join("sha256-m1");
        let proj_blob = blobs.join("sha256-p1");
        std::fs::write(&model_blob, b"GGUF").unwrap();
        std::fs::write(&proj_blob, b"MMPROJ").unwrap();
        let mfile = v2_dir.join("e2b");
        std::fs::write(
            &mfile,
            r#"{"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:m1"},{"mediaType":"application/vnd.ollama.image.projector","digest":"sha256:p1"}]}"#,
        )
        .unwrap();
        assert_eq!(
            parse_ollama_manifest_layer(&tmp, &mfile, "application/vnd.ollama.image.model").unwrap(),
            model_blob
        );
        assert_eq!(
            parse_ollama_manifest_layer(&tmp, &mfile, "application/vnd.ollama.image.projector")
                .unwrap(),
            proj_blob
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_build_temporary_modelfile_with_mmproj_and_directives() {
        let mf = build_temporary_modelfile(
            Path::new("/models/qwen4.gguf"),
            Some(Path::new("/models/mmproj.gguf")),
            &[
                "RENDERER qwen4".into(),
                "  ".into(),
                "PARAMETER top_k 20".into(),
            ],
        );
        assert_eq!(
            mf,
            "FROM /models/qwen4.gguf\nFROM /models/mmproj.gguf\nRENDERER qwen4\nPARAMETER top_k 20\n"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_ephemeral_ollama_import_and_cleanup_on_teardown() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = std::env::temp_dir().join(format!(
            "llm_bench_ollama_import_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let fake_gguf = tmp.join("demo.gguf");
        let fake_mmproj = tmp.join("mmproj.gguf");
        std::fs::write(&fake_gguf, b"GGUF").unwrap();
        std::fs::write(&fake_mmproj, b"CLIP").unwrap();

        let create_dump = tmp.join("create_args.txt");
        let store_path_dump = tmp.join("store_path.txt");
        let mock_bin = tmp.join("mock_ollama_import.sh");
        let script = format!(
            r#"#!/usr/bin/env python3
import sys, os, http.server, socketserver
if len(sys.argv) >= 2 and sys.argv[1] == "create":
    with open("{create_dump}", "w") as f:
        f.write(" ".join(sys.argv[1:]) + "\n")
        mf_idx = sys.argv.index("-f") + 1
        f.write(open(sys.argv[mf_idx]).read())
    sys.exit(0)
host, port = os.environ["OLLAMA_HOST"].split(":")
with open("{store_path_dump}", "w") as f:
    f.write(os.environ.get("OLLAMA_MODELS", ""))
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(b'{{"version":"0.40-mock"}}')
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        _ = self.rfile.read(n)
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(b'{{"message":{{"role":"assistant","content":"imported-ok"}},"done":true,"prompt_eval_count":5,"prompt_eval_duration":1000000,"eval_count":3,"eval_duration":2000000}}\n')
socketserver.TCPServer.allow_reuse_address = True
with socketserver.TCPServer((host, int(port)), H) as httpd:
    httpd.serve_forever()
"#,
            create_dump = create_dump.display(),
            store_path_dump = store_path_dump.display(),
        );
        std::fs::write(&mock_bin, script).unwrap();
        let mut perms = std::fs::metadata(&mock_bin).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&mock_bin, perms).unwrap();

        let recipe = OllamaRecipe {
            binary_path: Some(mock_bin),
            models_dir: Some(tmp.clone()),
            import_gguf_path: Some(fake_gguf),
            import_mmproj_path: Some(fake_mmproj),
            import_modelfile_directives: vec!["PARAMETER top_k 20".into()],
            delete_imported_after_run: true,
            ..Default::default()
        };
        let mut target = bench_core::ModelTarget::ollama("tmp-imported:latest", "rtx3090");
        target.recipe = bench_core::EngineRecipe::Ollama(recipe);

        let session = crate::ActiveEngineSession::prepare(&target).await.unwrap();
        let temp_store = PathBuf::from(std::fs::read_to_string(&store_path_dump).unwrap());
        assert!(temp_store.is_dir(), "temp OLLAMA_MODELS dir must exist while running");

        let create_log = std::fs::read_to_string(&create_dump).unwrap();
        assert!(create_log.contains("create tmp-imported:latest"));
        assert!(create_log.contains("FROM "));
        assert!(create_log.contains("PARAMETER top_k 20"));

        session.teardown().await.unwrap();
        assert!(
            !temp_store.exists(),
            "temp OLLAMA_MODELS dir must be deleted on teardown to reclaim disk space"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn test_ollama_modelfile_and_start_error_paths() {
        let mf = build_temporary_modelfile(
            Path::new("/m/a.gguf"),
            Some(Path::new("/m/mm.gguf")),
            &["  PARAMETER temp 0.2 ".into(), "   ".into()],
        );
        assert!(mf.contains("FROM /m/a.gguf\nFROM /m/mm.gguf\nPARAMETER temp 0.2\n"));

        let tmp = std::env::temp_dir().join(format!(
            "llm_bench_ollama_err_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        let fake_gguf = tmp.join("a.gguf");
        std::fs::write(&fake_gguf, b"GGUF").unwrap();
        let fake_bin = PathBuf::from("/bin/true");

        let r_missing_gguf = OllamaRecipe {
            binary_path: Some(fake_bin.clone()),
            import_gguf_path: Some(tmp.join("missing.gguf")),
            ..Default::default()
        };
        assert!(OllamaSession::start(&r_missing_gguf, "m").await.is_err());

        let r_missing_mm = OllamaRecipe {
            binary_path: Some(fake_bin),
            import_gguf_path: Some(fake_gguf),
            import_mmproj_path: Some(tmp.join("missing_mm.gguf")),
            ..Default::default()
        };
        assert!(OllamaSession::start(&r_missing_mm, "m").await.is_err());

        let _ = find_ollama_binary(Some(Path::new("/nonexistent/ollama")));
        assert_eq!(find_ollama_models_dir(Some(&tmp)), Some(tmp.clone()));
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

