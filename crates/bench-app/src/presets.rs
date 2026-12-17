use bench_core::{ModelPathRoots, PromptItem, PromptSuite, DEFAULT_SYSTEM_PROMPT};
use std::path::{Path, PathBuf};

/// A discovered benchmark task preset selectable from the GUI Run Setup tab.
#[derive(Debug, Clone)]
pub struct SuitePreset {
    pub id: String,
    pub label: String,
    pub category: String,
    pub source_label: String,
    pub source_path: Option<PathBuf>,
    pub suite: PromptSuite,
    pub is_vision_template: bool,
    pub missing_env_hint: Option<String>,
}

/// Locate the repository's `suites/` directory relative to `data_dir`, cwd, or the binary.
pub fn resolve_suites_dir(data_dir: &Path) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(parent) = data_dir.parent() {
        if !parent.as_os_str().is_empty() {
            candidates.push(parent.join("suites"));
        }
    }
    candidates.push(data_dir.join("suites"));
    candidates.push(PathBuf::from("suites"));
    if let Ok(exe) = std::env::current_exe() {
        // target/release/llm-bench-dashboard -> ../../suites
        if let Some(root) = exe.parent().and_then(|p| p.parent()).and_then(|p| p.parent()) {
            candidates.push(root.join("suites"));
        }
    }
    candidates.into_iter().find(|p| p.is_dir())
}

/// Load a `PromptSuite` from a `.toml` or `.toml.template` file (substituting `{{VISION_IMAGE_DIR}}`).
pub fn load_suite_file(
    path: &Path,
    vision_dir: Option<&str>,
) -> anyhow::Result<(PromptSuite, bool, Option<String>)> {
    let raw = std::fs::read_to_string(path)?;
    let is_vision_template = raw.contains("{{VISION_IMAGE_DIR}}");
    let (rendered, missing_hint) = if is_vision_template {
        match vision_dir.map(str::trim).filter(|s| !s.is_empty()) {
            Some(dir) => (raw.replace("{{VISION_IMAGE_DIR}}", dir), None),
            None => (
                raw,
                Some("Set VISION_IMAGE_DIR (below or in .local-bench-env) before running vision tasks.".into()),
            ),
        }
    } else {
        (raw, None)
    };
    let suite: PromptSuite = toml::from_str(&rendered)?;
    Ok((suite, is_vision_template, missing_hint))
}

/// Discover all predefined task suites: the 5 current `suites/rtx3090_*.toml` suites, any other
/// `.toml` suites in `suites/`, the built-in 3-prompt trial suite, and any saved suites from SQLite.
pub fn discover_preset_suites(
    data_dir: &Path,
    vision_dir_override: Option<&str>,
    saved_suites: &[PromptSuite],
) -> Vec<SuitePreset> {
    let roots = ModelPathRoots::discover(data_dir);
    let env_vision = roots
        .vision_image_dir
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned());
    let effective_vision = vision_dir_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or(env_vision.as_deref());

    let mut out = Vec::new();
    let mut seen_paths = std::collections::HashSet::new();

    if let Some(dir) = resolve_suites_dir(data_dir) {
        let curated = [
            ("rtx3090_text_long.toml", "Long-Form Text (3 prompts)", "text"),
            ("rtx3090_instruction_following.toml", "Instruction Following EN/VI (30 prompts)", "if_eval"),
            ("rtx3090_vision.toml.template", "Multimodal Vision (3 images)", "vision"),
            ("rtx3090_agent_solar_3d.toml", "Coding Agent: 3D Solar System", "agentic"),
            ("rtx3090_agent_circuit_lab.toml", "Coding Agent: 4-bit ALU Circuit Lab", "agentic"),
        ];
        for (fname, label, cat) in curated {
            let p = dir.join(fname);
            if p.is_file() {
                seen_paths.insert(p.clone());
                if let Ok((suite, is_vis, hint)) = load_suite_file(&p, effective_vision) {
                    out.push(SuitePreset {
                        id: format!("file:{}", fname),
                        label: label.to_string(),
                        category: cat.to_string(),
                        source_label: format!("suites/{}", fname),
                        source_path: Some(p),
                        suite,
                        is_vision_template: is_vis,
                        missing_env_hint: hint,
                    });
                }
            }
        }
        // Any additional custom .toml suites dropped into suites/
        if let Ok(entries) = std::fs::read_dir(&dir) {
            let mut extra: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && !seen_paths.contains(p)
                        && p.extension().and_then(|s| s.to_str()) == Some("toml")
                })
                .collect();
            extra.sort();
            for p in extra {
                if let Ok((suite, is_vis, hint)) = load_suite_file(&p, effective_vision) {
                    let fname = p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("custom.toml")
                        .to_string();
                    out.push(SuitePreset {
                        id: format!("file:{}", fname),
                        label: format!("{} ({} prompts)", suite.name, suite.prompts.len()),
                        category: "custom".into(),
                        source_label: format!("suites/{}", fname),
                        source_path: Some(p),
                        suite,
                        is_vision_template: is_vis,
                        missing_env_hint: hint,
                    });
                }
            }
        }
    }

    let builtin = builtin_trial_prompt_suite();
    out.push(SuitePreset {
        id: "builtin:trial".into(),
        label: format!("Quick Trial Suite ({} prompts)", builtin.prompts.len()),
        category: "builtin".into(),
        source_label: "built-in".into(),
        source_path: None,
        suite: builtin,
        is_vision_template: false,
        missing_env_hint: None,
    });

    for s in saved_suites {
        out.push(SuitePreset {
            id: format!("saved:{}", s.id),
            label: format!("Saved: {} ({} prompts)", s.name, s.prompts.len()),
            category: "saved".into(),
            source_label: "SQLite saved".into(),
            source_path: None,
            suite: s.clone(),
            is_vision_template: false,
            missing_env_hint: None,
        });
    }

    out
}

/// Suggested built-in trial prompts covering short latency, algorithmic coding,
/// structured JSON reasoning, and multi-step workspace instructions.
pub fn builtin_trial_prompt_suite() -> PromptSuite {
    PromptSuite {
        id: "builtin-coding-eval".to_string(),
        name: "Local LLM Coding & Reasoning Trial Suite".to_string(),
        description: "Balanced 3-prompt benchmark measuring prefill throughput, coding decode speed, and structured reasoning."
            .to_string(),
        system_prompt_template: DEFAULT_SYSTEM_PROMPT.to_string(),
        skill_files: Vec::new(),
        prompts: vec![
            PromptItem {
                id: "rust_lru_cache".to_string(),
                title: "Rust LRU Cache Implementation".to_string(),
                category: "coding".to_string(),
                prompt: "Write a concise, self-contained Rust implementation of a generic `LruCache<K, V>` with `get`, `put`, and `len` methods using standard library collections (no external crates), plus 2 unit tests. Label the code block with `// file: src/lru.rs`."
                    .to_string(),
                system_prompt_override: None,
                seed_dir: None,
                max_tokens_override: None,
                images: Vec::new(),
                ..Default::default()
            },
            PromptItem {
                id: "sql_perf_diagnosis".to_string(),
                title: "SQLite WAL & Indexing Analysis".to_string(),
                category: "reasoning".to_string(),
                prompt: "Explain in 5 concise bullet points why SQLite WAL mode paired with a composite index `(run_id, model_id)` improves write concurrency and aggregation query latency for a benchmark telemetry database, and provide the exact `CREATE INDEX` and `PRAGMA` statements."
                    .to_string(),
                system_prompt_override: None,
                seed_dir: None,
                max_tokens_override: None,
                images: Vec::new(),
                ..Default::default()
            },
            PromptItem {
                id: "json_metrics_schema".to_string(),
                title: "Structured JSON Bottleneck Diagnosis".to_string(),
                category: "structured_output".to_string(),
                prompt: "Given a local LLM run with `prefill_tps = 1850`, `decode_tps = 42`, `gpu_util_pct = 55`, `mem_util_pct = 94`, and `vram_used_mib = 15800 / 16384`, output ONLY a valid JSON object with keys `bottleneck`, `confidence`, `evidence` (array of 3 short strings), and `recommended_llamacpp_flags` (array of strings)."
                    .to_string(),
                system_prompt_override: None,
                seed_dir: None,
                max_tokens_override: None,
                images: Vec::new(),
                ..Default::default()
            },
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_builtin_trial_prompt_suite() {
        let s = builtin_trial_prompt_suite();
        assert_eq!(s.prompts.len(), 3);
        assert!(s.system_prompt_template.contains("{{workspace_dir}}"));
        assert!(s.prompts.iter().all(|p| !p.prompt.is_empty()));
    }

    #[test]
    fn test_discover_repo_preset_suites() {
        let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .unwrap()
            .to_path_buf();
        let data_dir = repo_root.join("benchmark-outputs");
        let presets = discover_preset_suites(&data_dir, Some("/tmp/fake_imgs"), &[]);
        // Expect all 5 curated suites + built-in trial suite
        assert!(presets.len() >= 6, "got {} presets", presets.len());
        let vis = presets
            .iter()
            .find(|p| p.id == "file:rtx3090_vision.toml.template")
            .expect("vision template preset");
        assert!(vis.is_vision_template);
        assert!(vis.missing_env_hint.is_none());
        assert_eq!(
            vis.suite.prompts[0].images[0],
            PathBuf::from("/tmp/fake_imgs/IMG_9088.jpg")
        );
        let if_preset = presets
            .iter()
            .find(|p| p.id == "file:rtx3090_instruction_following.toml")
            .expect("IF preset");
        assert_eq!(if_preset.suite.prompts.len(), 30);
    }
}

