use crate::models::WorkspaceManifest;
use anyhow::{Context, Result};
use directories::ProjectDirs;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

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

pub fn sha256_hex(content: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(content.as_bytes());
    hex::encode(hasher.finalize())
}

/// Compose the base system prompt template with any attached skill markdown files,
/// then substitute template variables (`{{model}}`, `{{config}}`, `{{prompt_id}}`, `{{output_dir}}`, `{{workspace_dir}}`, `{{run_id}}`).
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
        }
    }

    let rendered = combined
        .replace("{{run_id}}", run_id)
        .replace("{{model}}", model)
        .replace("{{config}}", config)
        .replace("{{prompt_id}}", prompt_id)
        .replace("{{output_dir}}", &output_dir.display().to_string())
        .replace("{{workspace_dir}}", &workspace_dir.display().to_string());

    let hash = sha256_hex(&rendered);
    Ok((rendered, hash))
}

/// Prepare an isolated directory pair `(output_dir, workspace_dir)` for a single trial,
/// optionally copying a seed workspace template and returning a pre-trial file hash snapshot.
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
    let combo_slug = format!(
        "{}__{}__{}__{}",
        slugify(engine, 12),
        slugify(model_id, 28),
        slugify(config_name, 20),
        slugify(harness_name, 16),
    );
    let prompt_slug = if iteration > 1 {
        format!(
            "{:02}_{}_iter{}",
            prompt_idx + 1,
            slugify(prompt_id, 28),
            iteration
        )
    } else {
        format!("{:02}_{}", prompt_idx + 1, slugify(prompt_id, 28))
    };

    let output_dir = runs_root.join(run_id).join(combo_slug).join(prompt_slug);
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
        }
    }

    let before_hashes = snapshot_workspace_hashes(&workspace_dir)?;
    Ok((output_dir, workspace_dir, before_hashes))
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<()> {
    for entry in WalkDir::new(src).into_iter().filter_map(|e| e.ok()) {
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

pub fn snapshot_workspace_hashes(workspace_dir: &Path) -> Result<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    if !workspace_dir.exists() {
        return Ok(map);
    }
    for entry in WalkDir::new(workspace_dir)
        .into_iter()
        .filter_map(|e| e.ok())
    {
        if entry.file_type().is_file() {
            let rel = entry
                .path()
                .strip_prefix(workspace_dir)?
                .to_string_lossy()
                .replace('\\', "/");
            // Ignore hidden harness config files we inject ourselves
            if rel.starts_with(".zed/") || rel == ".opencode.json" || rel == "BENCHMARK_PROMPT.md" {
                continue;
            }
            if let Ok(bytes) = fs::read(entry.path()) {
                let mut hasher = Sha256::new();
                hasher.update(&bytes);
                map.insert(rel, hex::encode(hasher.finalize()));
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
    {
        std::process::Command::new("xdg-open").arg(path).spawn()?;
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open").arg(path).spawn()?;
    }
    #[cfg(target_os = "windows")]
    {
        std::process::Command::new("explorer").arg(path).spawn()?;
    }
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
}

