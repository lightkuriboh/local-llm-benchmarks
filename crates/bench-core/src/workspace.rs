use crate::models::{WorkspaceLayout, WorkspaceManifest};
use anyhow::{Context, Result};
use directories::ProjectDirs;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;
use walkdir::{DirEntry, WalkDir};

/// Maximum file size hashed byte-for-byte in workspace snapshots (64 MiB).
/// Larger artifacts (compiled binaries, downloaded weights/datasets) use a metadata fingerprint.
const MAX_STREAM_HASH_BYTES: u64 = 64 * 1024 * 1024;

const IGNORED_WORKSPACE_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".venv",
    "__pycache__",
    ".zed",
];

const IGNORED_WORKSPACE_FILES: &[&str] = &[
    ".opencode.json",
    "opencode.json",
    "BENCHMARK_PROMPT.md",
    ".aider.chat.history.md",
    ".aider.input.history",
];

/// Resolve the default application data directory (Linux XDG, macOS Application Support, Windows LocalAppData).
pub fn default_data_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("LLM_BENCH_DATA_DIR") {
        if !custom.trim().is_empty() {
            return PathBuf::from(custom);
        }
    }
    if let Some(proj) = ProjectDirs::from("io", "local-llm-bench", "llm-bench") {
        return proj.data_local_dir().to_path_buf();
    }
    PathBuf::from("./.llm-bench-data")
}

/// Resolve the data directory for monitoring/dashboard tools:
/// explicit CLI flag -> `LLM_BENCH_DATA_DIR` -> local `./benchmark-outputs` (if present) -> XDG default.
pub fn resolve_dashboard_data_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    if let Ok(custom) = std::env::var("LLM_BENCH_DATA_DIR") {
        if !custom.trim().is_empty() {
            return PathBuf::from(custom);
        }
    }
    let local_out = PathBuf::from("./benchmark-outputs");
    if local_out.join("benchmarks.db").is_file() || local_out.join("runs").is_dir() {
        return local_out;
    }
    default_data_dir()
}

/// Sanitize a string into a cross-platform filesystem-safe slug (capped to stay safe on Windows MAX_PATH).
pub fn slugify(input: &str, max_len: usize) -> String {
    let mut out = String::with_capacity(input.len().min(max_len));
    let mut last_dash = false;
    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_dash = false;
        } else if !last_dash && !out.is_empty() {
            out.push('-');
            last_dash = true;
        }
        if out.len() >= max_len {
            break;
        }
    }
    out.trim_matches('-').to_string()
}

/// Sanitize a string into a cross-platform filesystem-safe slug, appending a deterministic
/// 6-char SHA-256 suffix whenever truncation would otherwise risk collisions (e.g. long model tags
/// differing only in quantization suffix).
pub fn slugify_unique(input: &str, max_len: usize) -> String {
    let full = slugify(input, usize::MAX);
    if full.len() <= max_len {
        return full;
    }
    let hash = sha256_hex(input);
    let suffix = &hash[..6];
    let prefix_budget = max_len.saturating_sub(7);
    let prefix = slugify(input, prefix_budget);
    tracing::debug!(
        "Truncated workspace slug '{}' to '{}-{}' to prevent directory collisions",
        input,
        prefix,
        suffix
    );
    if prefix.is_empty() {
        suffix.to_string()
    } else {
        format!("{}-{}", prefix, suffix)
    }
}

pub fn sha256_hex(content: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(content.as_bytes());
    hex::encode(hasher.finalize())
}

/// Single-pass `{{key}}` template renderer that avoids double-substituting placeholder tokens
/// inside replacement values.
pub fn replace_placeholders_single_pass(template: &str, replacements: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find("{{") {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 2..];
        if let Some(close) = after_open.find("}}") {
            let token = &rest[open..open + 2 + close + 2];
            if let Some((_, val)) = replacements.iter().find(|(k, _)| *k == token) {
                out.push_str(val);
            } else {
                out.push_str(token);
            }
            rest = &after_open[close + 2..];
        } else {
            out.push_str(&rest[open..]);
            return out;
        }
    }
    out.push_str(rest);
    out
}

/// Compose the base system prompt template with any attached skill markdown files,
/// then substitute template variables (`{{model}}`, `{{config}}`, `{{prompt_id}}`, `{{output_dir}}`, `{{workspace_dir}}`, `{{run_id}}`).
#[allow(clippy::too_many_arguments)]
pub fn render_system_prompt(
    template: &str,
    skill_files: &[PathBuf],
    run_id: &str,
    model: &str,
    config: &str,
    prompt_id: &str,
    output_dir: &Path,
    workspace_dir: &Path,
) -> Result<(String, String)> {
    let mut combined = template.to_string();
    for path in skill_files {
        if path.exists() {
            let content = fs::read_to_string(path)
                .with_context(|| format!("Failed reading skill file {}", path.display()))?;
            combined.push_str("\n\n---\n# Attached Skill: ");
            combined.push_str(
                path.file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("skill.md"),
            );
            combined.push('\n');
            combined.push_str(&content);
        } else {
            tracing::warn!(
                "Configured skill file does not exist and will be skipped: {}",
                path.display()
            );
        }
    }

    let output_dir_s = output_dir.display().to_string();
    let workspace_dir_s = workspace_dir.display().to_string();
    let rendered = replace_placeholders_single_pass(
        &combined,
        &[
            ("{{run_id}}", run_id),
            ("{{model}}", model),
            ("{{config}}", config),
            ("{{prompt_id}}", prompt_id),
            ("{{output_dir}}", &output_dir_s),
            ("{{workspace_dir}}", &workspace_dir_s),
        ],
    );

    let hash = sha256_hex(&rendered);
    Ok((rendered, hash))
}

/// Prepare an isolated directory pair `(output_dir, workspace_dir)` for a single trial
/// using the default hierarchical layout (`models/<model>/<engine>/<config>/<harness>/<task>/workspace`).
#[allow(clippy::too_many_arguments)]
pub fn prepare_trial_workspace(
    runs_root: &Path,
    run_id: &str,
    engine: &str,
    model_id: &str,
    config_name: &str,
    harness_name: &str,
    prompt_idx: usize,
    prompt_id: &str,
    iteration: u32,
    seed_dir: Option<&Path>,
) -> Result<(PathBuf, PathBuf, BTreeMap<String, String>)> {
    prepare_trial_workspace_with_layout(
        runs_root,
        run_id,
        engine,
        model_id,
        config_name,
        harness_name,
        prompt_idx,
        prompt_id,
        iteration,
        seed_dir,
        WorkspaceLayout::Hierarchical,
    )
}

/// Prepare an isolated directory pair `(output_dir, workspace_dir)` for a single trial
/// with an explicit `WorkspaceLayout` (`Hierarchical` or `LegacyFlat`), optionally copying a seed
/// workspace template and returning a pre-trial file hash snapshot.
#[allow(clippy::too_many_arguments)]
pub fn prepare_trial_workspace_with_layout(
    runs_root: &Path,
    run_id: &str,
    engine: &str,
    model_id: &str,
    config_name: &str,
    harness_name: &str,
    prompt_idx: usize,
    prompt_id: &str,
    iteration: u32,
    seed_dir: Option<&Path>,
    layout: WorkspaceLayout,
) -> Result<(PathBuf, PathBuf, BTreeMap<String, String>)> {
    let output_dir = match layout {
        WorkspaceLayout::Hierarchical => {
            let model_slug = slugify_unique(model_id, 48);
            let engine_slug = slugify_unique(engine, 16);
            let cfg_slug = slugify_unique(config_name, 32);
            let harness_slug = slugify_unique(harness_name, 20);
            let prompt_slug = if iteration > 1 {
                format!("{}_iter{}", slugify_unique(prompt_id, 40), iteration)
            } else {
                slugify_unique(prompt_id, 40)
            };
            runs_root
                .join(run_id)
                .join("models")
                .join(model_slug)
                .join(engine_slug)
                .join(cfg_slug)
                .join(harness_slug)
                .join(prompt_slug)
        }
        WorkspaceLayout::LegacyFlat => {
            let combo_slug = format!(
                "{}__{}__{}__{}",
                slugify_unique(engine, 12),
                slugify_unique(model_id, 28),
                slugify_unique(config_name, 20),
                slugify_unique(harness_name, 16),
            );
            let prompt_slug = if iteration > 1 {
                format!(
                    "{:02}_{}_iter{}",
                    prompt_idx + 1,
                    slugify_unique(prompt_id, 28),
                    iteration
                )
            } else {
                format!("{:02}_{}", prompt_idx + 1, slugify_unique(prompt_id, 28))
            };
            runs_root.join(run_id).join(combo_slug).join(prompt_slug)
        }
    };
    let workspace_dir = output_dir.join("workspace");
    fs::create_dir_all(&workspace_dir).with_context(|| {
        format!(
            "Failed to create trial workspace {}",
            workspace_dir.display()
        )
    })?;

    if let Some(seed) = seed_dir {
        if seed.exists() && seed.is_dir() {
            copy_dir_recursive(seed, &workspace_dir)?;
        } else {
            tracing::warn!(
                "Configured seed_dir does not exist or is not a directory, skipping: {}",
                seed.display()
            );
        }
    }

    let before_hashes = snapshot_workspace_hashes(&workspace_dir)?;
    Ok((output_dir, workspace_dir, before_hashes))
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<()> {
    for entry_res in WalkDir::new(src) {
        let entry = match entry_res {
            Ok(e) => e,
            Err(e) => {
                tracing::warn!("WalkDir error while copying seed dir {}: {}", src.display(), e);
                continue;
            }
        };
        let rel = entry.path().strip_prefix(src)?;
        if rel.as_os_str().is_empty() {
            continue;
        }
        let target = dst.join(rel);
        if entry.file_type().is_dir() {
            fs::create_dir_all(&target)?;
        } else if entry.file_type().is_file() {
            if let Some(p) = target.parent() {
                fs::create_dir_all(p)?;
            }
            fs::copy(entry.path(), &target)?;
        }
    }
    Ok(())
}

fn should_descend_workspace_entry(entry: &DirEntry, root: &Path) -> bool {
    if entry.path() == root {
        return true;
    }
    if entry.file_type().is_dir() {
        let name = entry.file_name().to_string_lossy();
        if IGNORED_WORKSPACE_DIRS.contains(&name.as_ref()) {
            return false;
        }
    }
    true
}

fn hash_file_streaming(path: &Path) -> std::io::Result<String> {
    let meta = fs::metadata(path)?;
    if meta.len() > MAX_STREAM_HASH_BYTES {
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        return Ok(format!("large:{}:{}", meta.len(), mtime));
    }
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0_u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

pub fn snapshot_workspace_hashes(workspace_dir: &Path) -> Result<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    if !workspace_dir.exists() {
        return Ok(map);
    }
    let walker = WalkDir::new(workspace_dir)
        .into_iter()
        .filter_entry(|e| should_descend_workspace_entry(e, workspace_dir));

    for entry_res in walker {
        let entry = match entry_res {
            Ok(e) => e,
            Err(e) => {
                tracing::warn!(
                    "WalkDir error while snapshotting workspace {}: {}",
                    workspace_dir.display(),
                    e
                );
                continue;
            }
        };
        if entry.file_type().is_file() {
            let rel = entry
                .path()
                .strip_prefix(workspace_dir)?
                .to_string_lossy()
                .replace('\\', "/");
            if IGNORED_WORKSPACE_FILES.contains(&rel.as_str()) {
                continue;
            }
            match hash_file_streaming(entry.path()) {
                Ok(digest) => {
                    map.insert(rel, digest);
                }
                Err(e) => {
                    tracing::warn!(
                        "Failed hashing workspace file {}: {}",
                        entry.path().display(),
                        e
                    );
                }
            }
        }
    }
    Ok(map)
}

/// Compare post-trial workspace contents against pre-trial hashes to record created/modified files.
pub fn scan_workspace_manifest(
    output_dir: &Path,
    workspace_dir: &Path,
    before_hashes: &BTreeMap<String, String>,
) -> Result<WorkspaceManifest> {
    let after = snapshot_workspace_hashes(workspace_dir)?;
    let mut files_created = Vec::new();
    let mut files_modified = Vec::new();
    let mut total_bytes_written = 0_u64;

    for (rel, hash) in &after {
        let full = workspace_dir.join(rel);
        let sz = fs::metadata(&full).map(|m| m.len()).unwrap_or(0);
        match before_hashes.get(rel) {
            None => {
                files_created.push(rel.clone());
                total_bytes_written += sz;
            }
            Some(old) if old != hash => {
                files_modified.push(rel.clone());
                total_bytes_written += sz;
            }
            _ => {}
        }
    }

    Ok(WorkspaceManifest {
        output_dir: output_dir.to_path_buf(),
        workspace_dir: workspace_dir.to_path_buf(),
        files_created,
        files_modified,
        total_bytes_written,
    })
}

/// Open a directory in the OS native file manager (Linux: xdg-open, macOS: open, Windows: explorer).
pub fn open_in_file_manager(path: &Path) -> Result<()> {
    #[cfg(target_os = "linux")]
    let mut child = std::process::Command::new("xdg-open").arg(path).spawn()?;
    #[cfg(target_os = "macos")]
    let mut child = std::process::Command::new("open").arg(path).spawn()?;
    #[cfg(target_os = "windows")]
    let mut child = std::process::Command::new("explorer").arg(path).spawn()?;

    #[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_workspace_isolation_and_manifest() {
        let tmp_root = std::env::temp_dir().join(format!(
            "llm_bench_ws_test_{}",
            uuid::Uuid::new_v4()
        ));
        let (out_dir, ws_dir, before) = prepare_trial_workspace(
            &tmp_root,
            "run_001",
            "ollama",
            "qwen2.5-coder:0.5b-q8",
            "default",
            "opencode",
            0,
            "rust_lru",
            1,
            None,
        )
        .unwrap();

        let (rendered, hash) = render_system_prompt(
            "Dir={{workspace_dir}} Model={{model}} Prompt={{prompt_id}}",
            &[],
            "run_001",
            "qwen2.5-coder:0.5b-q8",
            "default",
            "rust_lru",
            &out_dir,
            &ws_dir,
        )
        .unwrap();
        assert!(rendered.contains(&ws_dir.display().to_string()));
        assert!(rendered.contains("Model=qwen2.5-coder:0.5b-q8"));
        assert_eq!(hash.len(), 64);

        // Simulate agent writing a file inside isolated workspace
        fs::create_dir_all(ws_dir.join("src")).unwrap();
        fs::write(ws_dir.join("src/lru.rs"), "pub struct LruCache;").unwrap();
        // Hidden injected harness configs should be ignored in manifest
        fs::write(ws_dir.join(".opencode.json"), "{}").unwrap();

        let manifest = scan_workspace_manifest(&out_dir, &ws_dir, &before).unwrap();
        assert_eq!(manifest.files_created, vec!["src/lru.rs".to_string()]);
        assert!(manifest.total_bytes_written > 0);

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn test_slugify_seed_copy_skill_file_and_data_dir() {
        assert_eq!(slugify("Qwen2.5-Coder:0.5b/Q8_0!!", 20), "qwen2-5-coder-0-5b-q");
        assert_eq!(slugify("---hello___world---", 40), "hello-world");
        assert!(!default_data_dir().as_os_str().is_empty());

        let tmp = std::env::temp_dir().join(format!("llm_bench_seed_{}", uuid::Uuid::new_v4()));
        let seed = tmp.join("seed");
        fs::create_dir_all(seed.join("sub")).unwrap();
        fs::write(seed.join("sub/existing.txt"), "v1").unwrap();

        let skill = tmp.join("rust_skill.md");
        fs::write(&skill, "Use idiomatic Rust.").unwrap();

        let (out_dir, ws_dir, before) = prepare_trial_workspace(
            &tmp.join("runs"),
            "run2",
            "llamacpp",
            "model",
            "cfg",
            "direct",
            1,
            "task",
            2,
            Some(&seed),
        )
        .unwrap();
        assert!(out_dir.to_string_lossy().contains("iter2"));
        assert!(ws_dir.join("sub/existing.txt").exists());

        // Modify seeded file + add a new file
        fs::write(ws_dir.join("sub/existing.txt"), "v2-updated").unwrap();
        fs::write(ws_dir.join("new.txt"), "brand-new").unwrap();
        let manifest = scan_workspace_manifest(&out_dir, &ws_dir, &before).unwrap();
        assert_eq!(manifest.files_created, vec!["new.txt".to_string()]);
        assert_eq!(
            manifest.files_modified,
            vec!["sub/existing.txt".to_string()]
        );

        let (rendered, _) = render_system_prompt(
            "Run={{run_id}} Out={{output_dir}}",
            &[skill, tmp.join("missing.md")],
            "run2",
            "model",
            "cfg",
            "task",
            &out_dir,
            &ws_dir,
        )
        .unwrap();
        assert!(rendered.contains("Attached Skill: rust_skill.md"));
        assert!(rendered.contains("Use idiomatic Rust."));

        // Missing directory snapshot returns empty map
        assert!(snapshot_workspace_hashes(&tmp.join("does_not_exist"))
            .unwrap()
            .is_empty());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_regression_slug_disambiguation_single_pass_and_ignored_build_dirs() {
        // 1. Long model tags sharing a 28-char prefix must NOT collide
        let s_q4 = slugify_unique("qwen2.5-coder:32b-instruct-q4_K_M", 28);
        let s_q8 = slugify_unique("qwen2.5-coder:32b-instruct-q8_0", 28);
        assert_ne!(s_q4, s_q8);
        assert!(s_q4.len() <= 28);
        assert!(s_q8.len() <= 28);

        // 2. Single-pass placeholder substitution must NOT double-substitute tokens inside values
        let rendered = replace_placeholders_single_pass(
            "Prompt={{prompt}} Sys={{system_prompt}}",
            &[
                ("{{prompt}}", "Explain {{system_prompt}} placeholders"),
                ("{{system_prompt}}", "SECRET_SYS"),
            ],
        );
        assert_eq!(
            rendered,
            "Prompt=Explain {{system_prompt}} placeholders Sys=SECRET_SYS"
        );

        // 3. Build artifact directories (.git, target, node_modules) must be ignored during snapshot
        let tmp = std::env::temp_dir().join(format!("llm_bench_ign_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(tmp.join("target/debug")).unwrap();
        fs::create_dir_all(tmp.join("node_modules/pkg")).unwrap();
        fs::create_dir_all(tmp.join(".git/objects")).unwrap();
        fs::create_dir_all(tmp.join("src")).unwrap();
        fs::write(tmp.join("target/debug/big.bin"), b"binary").unwrap();
        fs::write(tmp.join("node_modules/pkg/index.js"), b"module").unwrap();
        fs::write(tmp.join(".git/objects/obj"), b"git").unwrap();
        fs::write(tmp.join("src/main.rs"), b"fn main() {}").unwrap();

        let hashes = snapshot_workspace_hashes(&tmp).unwrap();
        assert_eq!(hashes.len(), 1);
        assert!(hashes.contains_key("src/main.rs"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_hierarchical_and_legacy_flat_layouts() {
        let tmp = std::env::temp_dir().join(format!("llm_bench_layout_{}", uuid::Uuid::new_v4()));
        let (h_out, h_ws, _) = prepare_trial_workspace_with_layout(
            &tmp,
            "rtx3090_suite",
            "llamacpp",
            "gemma4-uncensored:26b-a4b-q4-mm",
            "rtx3090",
            "opencode",
            0,
            "solar_system_3d",
            1,
            None,
            WorkspaceLayout::Hierarchical,
        )
        .unwrap();
        let h_rel = h_out.strip_prefix(&tmp).unwrap().to_string_lossy().replace('\\', "/");
        assert_eq!(
            h_rel,
            "rtx3090_suite/models/gemma4-uncensored-26b-a4b-q4-mm/llamacpp/rtx3090/opencode/solar-system-3d"
        );
        assert_eq!(h_ws, h_out.join("workspace"));

        let (f_out, _, _) = prepare_trial_workspace_with_layout(
            &tmp,
            "rtx3090_suite",
            "llamacpp",
            "gemma4-uncensored:26b-a4b-q4-mm",
            "rtx3090",
            "opencode",
            0,
            "solar_system_3d",
            1,
            None,
            WorkspaceLayout::LegacyFlat,
        )
        .unwrap();
        let f_rel = f_out.strip_prefix(&tmp).unwrap().to_string_lossy().replace('\\', "/");
        assert!(f_rel.contains("__opencode/01_solar-system-3d"));
        assert_eq!(resolve_dashboard_data_dir(Some(&tmp)), tmp);
        assert_eq!(slugify("   !!!   ", 16), "");
        assert!(!resolve_dashboard_data_dir(None).as_os_str().is_empty());
        let _ = fs::remove_dir_all(&tmp);
    }
}

