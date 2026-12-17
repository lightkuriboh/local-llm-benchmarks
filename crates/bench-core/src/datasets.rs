use crate::models::{PromptItem, PromptSuite, DEFAULT_SYSTEM_PROMPT};
use anyhow::{anyhow, Context, Result};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Sanitize a free-form string into a safe slug (`[a-z0-9_-]`).
pub fn slugify_id(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_sep = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if (ch == '-' || ch == '_' || ch.is_whitespace() || ch == '.' || ch == '/')
            && !prev_sep
            && !out.is_empty()
        {
            out.push('-');
            prev_sep = true;
        }
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed
    }
}

/// Default isolated system prompt tailored for multi-step agentic coding tasks.
pub const DEFAULT_AGENTIC_SYSTEM_PROMPT: &str = "\
You are an autonomous software engineer working inside an isolated project directory ({{workspace_dir}}).
Rules:
1. Perform all file creation and edits strictly inside {{workspace_dir}}. Do not read or modify files outside this directory.
2. Build a complete, clean, self-contained, offline-runnable solution without asking follow-up questions.
3. Verify your code before concluding (e.g. run syntax checks or tests).";

/// Build a starter multi-step agentic coding `PromptItem`.
pub fn starter_agentic_prompt(id: &str, title: &str) -> PromptItem {
    let clean_title = if title.trim().is_empty() {
        "New Agentic Coding Task"
    } else {
        title.trim()
    };
    let clean_id = slugify_id(id, "agentic-task-01");
    PromptItem {
        id: clean_id,
        title: clean_title.to_string(),
        category: "agentic_project".to_string(),
        prompt: format!(
            "Build **{}** inside the current workspace directory.\n\n\
             Requirements:\n\
             1. Keep the project self-contained and cleanly modularized.\n\
             2. Include clear entry point files and zero external network/CDN dependencies.\n\
             3. Verify your implementation before finishing (syntax check and/or tests).\n",
            clean_title
        ),
        system_prompt_override: None,
        seed_dir: None,
        max_tokens_override: Some(8192),
        images: Vec::new(),
        is_agentic: true,
        verification_cmd: Some("ls -la".to_string()),
        tags: vec!["agentic".to_string()],
        expected_output: None,
        notes: String::new(),
        difficulty: Some("medium".to_string()),
        rating: 0,
    }
}

/// Build a starter `PromptSuite` containing one agentic coding task.
pub fn starter_agentic_suite(id: &str, name: &str) -> PromptSuite {
    let clean_name = if name.trim().is_empty() {
        "New Agentic Suite"
    } else {
        name.trim()
    };
    let clean_id = slugify_id(id, "agentic-suite");
    PromptSuite {
        id: clean_id,
        name: clean_name.to_string(),
        description: "Multi-step agentic coding/workspace benchmark suite.".to_string(),
        system_prompt_template: DEFAULT_AGENTIC_SYSTEM_PROMPT.to_string(),
        skill_files: Vec::new(),
        prompts: vec![starter_agentic_prompt("agent_task_01", clean_name)],
    }
}

/// Build a starter empty/single-prompt `PromptSuite`.
pub fn starter_prompt_suite(id: &str, name: &str) -> PromptSuite {
    let clean_name = if name.trim().is_empty() {
        "New Task Suite"
    } else {
        name.trim()
    };
    let clean_id = slugify_id(id, "custom-suite");
    PromptSuite {
        id: clean_id,
        name: clean_name.to_string(),
        description: "Custom benchmark prompt suite.".to_string(),
        system_prompt_template: DEFAULT_SYSTEM_PROMPT.to_string(),
        skill_files: Vec::new(),
        prompts: vec![PromptItem {
            id: "prompt_01".to_string(),
            title: "Prompt 1".to_string(),
            category: "general".to_string(),
            prompt: "Write a concise explanation of...".to_string(),
            ..Default::default()
        }],
    }
}

/// Import a dataset file (`.toml`, `.toml.template`, `.jsonl`, `.json`, or `.csv`) into a `PromptSuite`.
///
/// Accepts flexible column/field aliases (`prompt`/`input`/`question`/`instruction`, `title`/`name`,
/// `category`/`type`, `expected_output`/`expected`/`answer`/`target`, `system_prompt_override`/`system`,
/// `tags`, `notes`, `difficulty`, `rating`, `is_agentic`, `seed_dir`, `verification_cmd`, `images`).
pub fn import_dataset_file(path: &Path, name_override: Option<&str>) -> Result<PromptSuite> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("Failed to read dataset file {}", path.display()))?;
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("dataset");
    let lower_name = file_name.to_ascii_lowercase();
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("imported-dataset");
    let base_stem = stem.strip_suffix(".toml").unwrap_or(stem);
    let default_name = name_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(base_stem);
    let default_id = slugify_id(default_name, "imported-dataset");

    let mut suite = if lower_name.ends_with(".toml") || lower_name.ends_with(".toml.template") {
        let mut s: PromptSuite = toml::from_str(&raw)
            .with_context(|| format!("Failed to parse TOML suite {}", path.display()))?;
        if s.id.trim().is_empty() {
            s.id = default_id.clone();
        }
        if s.name.trim().is_empty() {
            s.name = default_name.to_string();
        }
        if let Some(ov) = name_override.map(str::trim).filter(|s| !s.is_empty()) {
            s.name = ov.to_string();
            s.id = slugify_id(ov, &s.id);
        }
        if s.system_prompt_template.trim().is_empty() {
            s.system_prompt_template = DEFAULT_SYSTEM_PROMPT.to_string();
        }
        s
    } else if lower_name.ends_with(".jsonl") || lower_name.ends_with(".ndjson") {
        let mut prompts = Vec::new();
        for (idx, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let val: Value = serde_json::from_str(trimmed).with_context(|| {
                format!("Invalid JSON on line {} of {}", idx + 1, path.display())
            })?;
            prompts.push(prompt_from_json_value(&val, prompts.len() + 1)?);
        }
        PromptSuite {
            id: default_id,
            name: default_name.to_string(),
            description: format!("Imported from JSONL ({} prompts).", prompts.len()),
            system_prompt_template: DEFAULT_SYSTEM_PROMPT.to_string(),
            skill_files: Vec::new(),
            prompts,
        }
    } else if lower_name.ends_with(".json") {
        let val: Value = serde_json::from_str(&raw)
            .with_context(|| format!("Failed to parse JSON dataset {}", path.display()))?;
        if let Some(arr) = val.as_array() {
            let mut prompts = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                prompts.push(prompt_from_json_value(item, idx + 1)?);
            }
            PromptSuite {
                id: default_id,
                name: default_name.to_string(),
                description: format!("Imported from JSON ({} prompts).", prompts.len()),
                system_prompt_template: DEFAULT_SYSTEM_PROMPT.to_string(),
                skill_files: Vec::new(),
                prompts,
            }
        } else if val.is_object() {
            if let Ok(mut s) = serde_json::from_value::<PromptSuite>(val.clone()) {
                if !s.prompts.is_empty() || val.get("prompts").is_some() {
                    if s.id.trim().is_empty() {
                        s.id = default_id.clone();
                    }
                    if s.name.trim().is_empty() {
                        s.name = default_name.to_string();
                    }
                    if let Some(ov) = name_override.map(str::trim).filter(|s| !s.is_empty()) {
                        s.name = ov.to_string();
                        s.id = slugify_id(ov, &s.id);
                    }
                    if s.system_prompt_template.trim().is_empty() {
                        s.system_prompt_template = DEFAULT_SYSTEM_PROMPT.to_string();
                    }
                    s
                } else {
                    return Err(anyhow!(
                        "JSON object in {} does not contain a `prompts` array or `prompt` field.",
                        path.display()
                    ));
                }
            } else if let Some(arr) = val.get("prompts").or_else(|| val.get("items")).or_else(|| val.get("data")).and_then(|v| v.as_array()) {
                let mut prompts = Vec::with_capacity(arr.len());
                for (idx, item) in arr.iter().enumerate() {
                    prompts.push(prompt_from_json_value(item, idx + 1)?);
                }
                let name = name_override
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .or_else(|| val.get("name").and_then(|v| v.as_str()))
                    .unwrap_or(default_name)
                    .to_string();
                let id = val
                    .get("id")
                    .and_then(|v| v.as_str())
                    .filter(|_| name_override.is_none())
                    .map(|s| slugify_id(s, &default_id))
                    .unwrap_or_else(|| slugify_id(&name, &default_id));
                let description = val
                    .get("description")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("Imported from JSON ({} prompts).", prompts.len()));
                let sys = val
                    .get("system_prompt_template")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or(DEFAULT_SYSTEM_PROMPT)
                    .to_string();
                PromptSuite {
                    id,
                    name,
                    description,
                    system_prompt_template: sys,
                    skill_files: Vec::new(),
                    prompts,
                }
            } else {
                // Single prompt JSON object fallback
                let item = prompt_from_json_value(&val, 1)?;
                PromptSuite {
                    id: default_id,
                    name: default_name.to_string(),
                    description: "Imported single prompt from JSON.".to_string(),
                    system_prompt_template: DEFAULT_SYSTEM_PROMPT.to_string(),
                    skill_files: Vec::new(),
                    prompts: vec![item],
                }
            }
        } else {
            return Err(anyhow!(
                "Unsupported JSON root in {}: expected object or array.",
                path.display()
            ));
        }
    } else if lower_name.ends_with(".csv") || lower_name.ends_with(".tsv") {
        let delimiter = if lower_name.ends_with(".tsv") { b'\t' } else { b',' };
        let mut rdr = csv::ReaderBuilder::new()
            .delimiter(delimiter)
            .flexible(true)
            .trim(csv::Trim::Headers)
            .from_reader(raw.as_bytes());
        let headers: Vec<String> = rdr
            .headers()
            .with_context(|| format!("Failed to read CSV headers from {}", path.display()))?
            .iter()
            .map(|h| h.trim().trim_start_matches('\u{feff}').to_ascii_lowercase())
            .collect();
        let mut prompts = Vec::new();
        for (idx, rec) in rdr.records().enumerate() {
            let rec = rec.with_context(|| {
                format!("Failed to parse CSV row {} in {}", idx + 2, path.display())
            })?;
            let mut map: HashMap<String, String> = HashMap::new();
            for (h, v) in headers.iter().zip(rec.iter()) {
                if !h.is_empty() {
                    map.insert(h.clone(), v.to_string());
                }
            }
            if map.values().all(|v| v.trim().is_empty()) {
                continue;
            }
            prompts.push(prompt_from_string_map(&map, prompts.len() + 1)?);
        }
        PromptSuite {
            id: default_id,
            name: default_name.to_string(),
            description: format!("Imported from CSV ({} prompts).", prompts.len()),
            system_prompt_template: DEFAULT_SYSTEM_PROMPT.to_string(),
            skill_files: Vec::new(),
            prompts,
        }
    } else {
        return Err(anyhow!(
            "Unsupported dataset extension for '{}'. Expected .toml, .toml.template, .jsonl, .json, .csv, or .tsv.",
            file_name
        ));
    };

    if suite.prompts.is_empty() {
        return Err(anyhow!("Imported dataset {} contained 0 prompts.", path.display()));
    }

    // Clamp ratings and ensure unique non-empty prompt IDs
    let mut used_ids = HashSet::new();
    for (idx, p) in suite.prompts.iter_mut().enumerate() {
        p.rating = p.rating.min(5);
        if p.id.trim().is_empty() {
            p.id = format!("item_{:03}", idx + 1);
        }
        if !used_ids.insert(p.id.clone()) {
            let base = p.id.clone();
            let mut n = 2usize;
            while !used_ids.insert(format!("{}_{}", base, n)) {
                n += 1;
            }
            p.id = format!("{}_{}", base, n);
        }
        if p.title.trim().is_empty() {
            p.title = p.id.clone();
        }
    }

    Ok(suite)
}

fn first_json_str<'a>(obj: &'a serde_json::Map<String, Value>, keys: &[&str]) -> Option<&'a str> {
    for k in keys {
        if let Some(v) = obj.get(*k) {
            if let Some(s) = v.as_str() {
                if !s.trim().is_empty() {
                    return Some(s);
                }
            }
        }
    }
    None
}

fn parse_tags_str(raw: &str) -> Vec<String> {
    raw.split([',', ';', '|'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

fn parse_bool_str(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "y" | "on"
    )
}

fn prompt_from_json_value(val: &Value, index_1: usize) -> Result<PromptItem> {
    let obj = val
        .as_object()
        .ok_or_else(|| anyhow!("Dataset item #{} must be a JSON object.", index_1))?;
    let prompt = first_json_str(obj, &["prompt", "input", "question", "instruction", "text"])
        .ok_or_else(|| {
            anyhow!(
                "Dataset item #{} is missing a prompt field (expected one of: prompt, input, question, instruction).",
                index_1
            )
        })?
        .to_string();
    let id = first_json_str(obj, &["id", "prompt_id", "key"])
        .map(str::to_string)
        .or_else(|| {
            obj.get("id")
                .and_then(|v| v.as_i64())
                .map(|n| format!("item_{:03}", n))
        })
        .unwrap_or_else(|| format!("item_{:03}", index_1));
    let title = first_json_str(obj, &["title", "name", "subject"])
        .map(str::to_string)
        .unwrap_or_else(|| id.clone());
    let category = first_json_str(obj, &["category", "type", "task", "domain", "language"])
        .unwrap_or("general")
        .to_string();
    let system_prompt_override =
        first_json_str(obj, &["system_prompt_override", "system", "system_prompt"])
            .map(str::to_string);
    let expected_output =
        first_json_str(obj, &["expected_output", "expected", "answer", "target", "reference"])
            .map(str::to_string);
    let notes = first_json_str(obj, &["notes", "note", "comment", "annotation"])
        .unwrap_or("")
        .to_string();
    let difficulty = first_json_str(obj, &["difficulty", "level"])
        .map(|s| s.trim().to_ascii_lowercase());
    let verification_cmd =
        first_json_str(obj, &["verification_cmd", "verify_cmd", "verify"]).map(str::to_string);
    let seed_dir = first_json_str(obj, &["seed_dir", "seed"]).map(PathBuf::from);
    let max_tokens_override = obj
        .get("max_tokens_override")
        .or_else(|| obj.get("max_tokens"))
        .and_then(|v| {
            v.as_u64()
                .map(|n| n as u32)
                .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u32>().ok()))
        });
    let rating = obj
        .get("rating")
        .or_else(|| obj.get("stars"))
        .and_then(|v| {
            v.as_u64()
                .map(|n| n.min(5) as u8)
                .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u8>().ok()).map(|n| n.min(5)))
        })
        .unwrap_or(0);
    let is_agentic = obj
        .get("is_agentic")
        .or_else(|| obj.get("agentic"))
        .map(|v| {
            v.as_bool()
                .unwrap_or_else(|| v.as_str().map(parse_bool_str).unwrap_or(false))
        })
        .unwrap_or(false)
        || verification_cmd.is_some()
        || seed_dir.is_some()
        || category.to_ascii_lowercase().contains("agentic");
    let tags = match obj.get("tags") {
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect(),
        Some(Value::String(s)) => parse_tags_str(s),
        _ => Vec::new(),
    };
    let images = match obj.get("images") {
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .collect(),
        Some(Value::String(s)) => parse_tags_str(s).into_iter().map(PathBuf::from).collect(),
        _ => Vec::new(),
    };

    Ok(PromptItem {
        id,
        title,
        category,
        prompt,
        system_prompt_override,
        seed_dir,
        max_tokens_override,
        images,
        is_agentic,
        verification_cmd,
        tags,
        expected_output,
        notes,
        difficulty,
        rating,
    })
}

fn first_map_str<'a>(map: &'a HashMap<String, String>, keys: &[&str]) -> Option<&'a str> {
    for k in keys {
        if let Some(v) = map.get(*k) {
            if !v.trim().is_empty() {
                return Some(v.as_str());
            }
        }
    }
    None
}

fn prompt_from_string_map(map: &HashMap<String, String>, index_1: usize) -> Result<PromptItem> {
    let prompt = first_map_str(map, &["prompt", "input", "question", "instruction", "text"])
        .ok_or_else(|| {
            anyhow!(
                "CSV row #{} is missing a prompt column (expected one of: prompt, input, question, instruction).",
                index_1
            )
        })?
        .to_string();
    let id = first_map_str(map, &["id", "prompt_id", "key"])
        .map(str::trim)
        .map(str::to_string)
        .unwrap_or_else(|| format!("item_{:03}", index_1));
    let title = first_map_str(map, &["title", "name", "subject"])
        .map(str::trim)
        .map(str::to_string)
        .unwrap_or_else(|| id.clone());
    let category = first_map_str(map, &["category", "type", "task", "domain", "language"])
        .map(str::trim)
        .unwrap_or("general")
        .to_string();
    let system_prompt_override =
        first_map_str(map, &["system_prompt_override", "system", "system_prompt"])
            .map(str::to_string);
    let expected_output =
        first_map_str(map, &["expected_output", "expected", "answer", "target", "reference"])
            .map(str::to_string);
    let notes = first_map_str(map, &["notes", "note", "comment", "annotation"])
        .unwrap_or("")
        .to_string();
    let difficulty = first_map_str(map, &["difficulty", "level"])
        .map(|s| s.trim().to_ascii_lowercase());
    let verification_cmd = first_map_str(map, &["verification_cmd", "verify_cmd", "verify"])
        .map(str::trim)
        .map(str::to_string);
    let seed_dir = first_map_str(map, &["seed_dir", "seed"])
        .map(str::trim)
        .map(PathBuf::from);
    let max_tokens_override = first_map_str(map, &["max_tokens_override", "max_tokens"])
        .and_then(|s| s.trim().parse::<u32>().ok());
    let rating = first_map_str(map, &["rating", "stars"])
        .and_then(|s| s.trim().parse::<u8>().ok())
        .map(|n| n.min(5))
        .unwrap_or(0);
    let is_agentic = first_map_str(map, &["is_agentic", "agentic"])
        .map(parse_bool_str)
        .unwrap_or(false)
        || verification_cmd.is_some()
        || seed_dir.is_some()
        || category.to_ascii_lowercase().contains("agentic");
    let tags = first_map_str(map, &["tags"])
        .map(parse_tags_str)
        .unwrap_or_default();
    let images = first_map_str(map, &["images"])
        .map(|s| parse_tags_str(s).into_iter().map(PathBuf::from).collect())
        .unwrap_or_default();

    Ok(PromptItem {
        id,
        title,
        category,
        prompt,
        system_prompt_override,
        seed_dir,
        max_tokens_override,
        images,
        is_agentic,
        verification_cmd,
        tags,
        expected_output,
        notes,
        difficulty,
        rating,
    })
}

/// Atomically write bytes to `path` via a sibling `.tmp` file and rename.
fn write_atomic(path: &Path, content: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp_name = format!(
        ".{}.tmp.{}",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("suite"),
        uuid::Uuid::new_v4()
    );
    let tmp_path = path.with_file_name(tmp_name);
    fs::write(&tmp_path, content)
        .with_context(|| format!("Failed to write temp file {}", tmp_path.display()))?;
    fs::rename(&tmp_path, path).with_context(|| {
        let _ = fs::remove_file(&tmp_path);
        format!("Failed to rename {} to {}", tmp_path.display(), path.display())
    })?;
    Ok(())
}

/// Atomically export a `PromptSuite` as pretty-printed TOML.
pub fn export_suite_toml(suite: &PromptSuite, path: &Path) -> Result<()> {
    let mut normalized = suite.clone();
    for p in &mut normalized.prompts {
        p.rating = p.rating.min(5);
    }
    let text = toml::to_string_pretty(&normalized).context("Failed to serialize PromptSuite to TOML")?;
    write_atomic(path, text.as_bytes())
}

/// Atomically export a `PromptSuite`'s prompts as newline-delimited JSON (JSONL).
pub fn export_suite_jsonl(suite: &PromptSuite, path: &Path) -> Result<()> {
    let mut buf = String::new();
    for p in &suite.prompts {
        let mut item = p.clone();
        item.rating = item.rating.min(5);
        buf.push_str(&serde_json::to_string(&item)?);
        buf.push('\n');
    }
    write_atomic(path, buf.as_bytes())
}

/// Merge multiple `PromptSuite`s into a single suite for multi-task benchmark launches.
///
/// - If a suite's `system_prompt_template` differs from the base template, each prompt without an
///   explicit `system_prompt_override` receives that suite's `system_prompt_template`.
/// - Duplicate prompt IDs across suites are disambiguated as `<suite_id>__<prompt_id>`.
pub fn merge_prompt_suites(
    suites: &[PromptSuite],
    combined_id: &str,
    combined_name: &str,
) -> PromptSuite {
    if suites.len() == 1 {
        return suites[0].clone();
    }
    let base_sys = suites
        .first()
        .map(|s| s.system_prompt_template.clone())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_string());

    let names: Vec<&str> = suites.iter().map(|s| s.name.as_str()).collect();
    let mut skill_files = Vec::new();
    let mut seen_skills = HashSet::new();
    let mut prompts = Vec::new();
    let mut used_ids = HashSet::new();

    for s in suites {
        for sf in &s.skill_files {
            if seen_skills.insert(sf.clone()) {
                skill_files.push(sf.clone());
            }
        }
        let differs_sys =
            !s.system_prompt_template.trim().is_empty() && s.system_prompt_template != base_sys;
        for p in &s.prompts {
            let mut item = p.clone();
            if differs_sys && item.system_prompt_override.is_none() {
                item.system_prompt_override = Some(s.system_prompt_template.clone());
            }
            if !used_ids.insert(item.id.clone()) {
                let candidate = format!("{}__{}", slugify_id(&s.id, "suite"), item.id);
                if used_ids.insert(candidate.clone()) {
                    item.id = candidate;
                } else {
                    let mut n = 2usize;
                    while !used_ids.insert(format!("{}_{}", candidate, n)) {
                        n += 1;
                    }
                    item.id = format!("{}_{}", candidate, n);
                }
            }
            prompts.push(item);
        }
    }

    PromptSuite {
        id: slugify_id(combined_id, "combined-suite"),
        name: if combined_name.trim().is_empty() {
            format!("Combined ({} suites)", suites.len())
        } else {
            combined_name.to_string()
        },
        description: format!("Merged suites: {}", names.join(", ")),
        system_prompt_template: base_sys,
        skill_files,
        prompts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("llm_bench_ds_{}_{}", tag, uuid::Uuid::new_v4()));
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn test_import_csv_jsonl_json_and_toml_roundtrip() {
        let dir = tmp_dir("formats");

        // CSV with flexible aliases
        let csv_path = dir.join("sample.csv");
        fs::write(
            &csv_path,
            "id,question,answer,tags,difficulty,stars,notes,is_agentic,verify_cmd\n\
             q1,\"What is 2+2?\",4,\"math;easy\",easy,5,\"classic check\",false,\n\
             q2,\"Build a CLI\",,rust|cli,hard,9,\"needs cargo\",true,\"cargo test\"\n",
        )
        .unwrap();
        let s_csv = import_dataset_file(&csv_path, None).unwrap();
        assert_eq!(s_csv.prompts.len(), 2);
        assert_eq!(s_csv.prompts[0].expected_output.as_deref(), Some("4"));
        assert_eq!(s_csv.prompts[0].tags, vec!["math", "easy"]);
        assert_eq!(s_csv.prompts[0].rating, 5);
        assert!(!s_csv.prompts[0].is_agentic);
        assert_eq!(s_csv.prompts[1].rating, 5); // clamped
        assert!(s_csv.prompts[1].is_agentic);
        assert_eq!(s_csv.prompts[1].verification_cmd.as_deref(), Some("cargo test"));

        // Export to JSONL and re-import
        let jsonl_path = dir.join("roundtrip.jsonl");
        export_suite_jsonl(&s_csv, &jsonl_path).unwrap();
        let s_jsonl = import_dataset_file(&jsonl_path, Some("My Annotated Set")).unwrap();
        assert_eq!(s_jsonl.id, "my-annotated-set");
        assert_eq!(s_jsonl.name, "My Annotated Set");
        assert_eq!(s_jsonl.prompts[0].notes, "classic check");
        assert_eq!(s_jsonl.prompts[1].tags, vec!["rust", "cli"]);

        // Export to TOML and re-import (annotation write-back roundtrip)
        let toml_path = dir.join("roundtrip.toml");
        export_suite_toml(&s_jsonl, &toml_path).unwrap();
        let s_toml = import_dataset_file(&toml_path, None).unwrap();
        assert_eq!(s_toml.prompts, s_jsonl.prompts);

        // JSON array with aliases
        let json_path = dir.join("arr.json");
        fs::write(
            &json_path,
            r#"[{"instruction":"Say hi","target":"hi","tags":["greet"]}]"#,
        )
        .unwrap();
        let s_json = import_dataset_file(&json_path, None).unwrap();
        assert_eq!(s_json.prompts.len(), 1);
        assert_eq!(s_json.prompts[0].prompt, "Say hi");
        assert_eq!(s_json.prompts[0].expected_output.as_deref(), Some("hi"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_merge_prompt_suites_disambiguates_ids_and_system_prompts() {
        let mut s1 = starter_prompt_suite("alpha", "Alpha");
        s1.system_prompt_template = "SYS_A".into();
        s1.prompts[0].id = "p1".into();

        let mut s2 = starter_prompt_suite("beta", "Beta");
        s2.system_prompt_template = "SYS_B".into();
        s2.prompts[0].id = "p1".into();

        let merged = merge_prompt_suites(&[s1, s2], "alpha+beta", "Alpha + Beta");
        assert_eq!(merged.prompts.len(), 2);
        assert_eq!(merged.prompts[0].id, "p1");
        assert_eq!(merged.prompts[0].system_prompt_override, None);
        assert_eq!(merged.prompts[1].id, "beta__p1");
        assert_eq!(
            merged.prompts[1].system_prompt_override.as_deref(),
            Some("SYS_B")
        );
        assert_eq!(merged.system_prompt_template, "SYS_A");
    }

    #[test]
    fn test_starter_agentic_suite() {
        let s = starter_agentic_suite("my-lab", "Circuit Lab");
        assert_eq!(s.prompts.len(), 1);
        assert!(s.prompts[0].is_agentic);
        assert_eq!(s.prompts[0].max_tokens_override, Some(8192));
        assert!(s.system_prompt_template.contains("{{workspace_dir}}"));
    }

    #[test]
    fn test_datasets_json_variants_tsv_duplicates_and_errors() {
        let dir = tmp_dir("variants");

        assert_eq!(slugify_id("   !!!   ", "fb"), "fb");
        assert_eq!(starter_agentic_prompt("x", "  ").title, "New Agentic Coding Task");
        assert_eq!(starter_agentic_suite("x", "  ").name, "New Agentic Suite");
        assert_eq!(starter_prompt_suite("x", "  ").name, "New Task Suite");

        // TOML with empty id/name/system_prompt_template + name override
        let t_path = dir.join("minimal.toml");
        fs::write(
            &t_path,
            "id = \"\"\nname = \"\"\n[[prompts]]\nid = \"\"\ntitle = \"\"\nprompt = \"hi\"\n[[prompts]]\nid = \"item_001\"\ntitle = \"dup\"\nprompt = \"hi2\"\n",
        )
        .unwrap();
        let st = import_dataset_file(&t_path, Some("Overridden")).unwrap();
        assert_eq!(st.id, "overridden");
        assert!(!st.system_prompt_template.is_empty());
        assert_eq!(st.prompts[0].id, "item_001");
        assert_eq!(st.prompts[1].id, "item_001_2");

        // Full PromptSuite JSON with empty id/name/sys
        let ps_json = dir.join("suite.json");
        fs::write(
            &ps_json,
            r#"{"id":"","name":"","prompts":[{"id":"a","title":"A","prompt":"hello"}]}"#,
        )
        .unwrap();
        let sp = import_dataset_file(&ps_json, Some("Suite JSON")).unwrap();
        assert_eq!(sp.id, "suite-json");
        assert!(!sp.system_prompt_template.is_empty());

        // Wrapped JSON object with `items` alias (not matching PromptSuite directly due to missing id/name)
        let wrap_json = dir.join("wrap.json");
        fs::write(
            &wrap_json,
            r#"{"name":"Wrapped","items":[{"id":7,"question":"Q?","tags":"t1,t2","images":"a.png;b.png","max_tokens":"128","stars":"4","agentic":"yes"}]}"#,
        )
        .unwrap();
        let sw = import_dataset_file(&wrap_json, None).unwrap();
        assert_eq!(sw.name, "Wrapped");
        assert_eq!(sw.prompts[0].id, "item_007");
        assert_eq!(sw.prompts[0].tags, vec!["t1", "t2"]);
        assert_eq!(sw.prompts[0].images.len(), 2);
        assert_eq!(sw.prompts[0].max_tokens_override, Some(128));
        assert!(sw.prompts[0].is_agentic);

        // Single prompt JSON object fallback
        let single_json = dir.join("single.json");
        fs::write(
            &single_json,
            r#"{"input":"Single prompt","images":["x.jpg"],"tags":["solo"]}"#,
        )
        .unwrap();
        let ss = import_dataset_file(&single_json, None).unwrap();
        assert_eq!(ss.prompts.len(), 1);
        assert_eq!(ss.prompts[0].images.len(), 1);

        // TSV with blank row + images + max_tokens
        let tsv_path = dir.join("items.tsv");
        fs::write(
            &tsv_path,
            "prompt\timages\tmax_tokens\tsystem\tseed\n\t\t\t\t\nHello TSV\ta.png\t64\tSYS\t/tmp/seed\n",
        )
        .unwrap();
        let stsv = import_dataset_file(&tsv_path, None).unwrap();
        assert_eq!(stsv.prompts.len(), 1);
        assert!(stsv.prompts[0].is_agentic);
        assert_eq!(stsv.prompts[0].max_tokens_override, Some(64));

        // JSONL with blank line & invalid JSON
        let bad_jsonl = dir.join("bad.jsonl");
        fs::write(&bad_jsonl, "\n{bad\n").unwrap();
        assert!(import_dataset_file(&bad_jsonl, None).is_err());

        // Unsupported JSON root & empty object & unsupported ext & 0 prompts & missing prompt field
        let prim = dir.join("prim.json");
        fs::write(&prim, "42").unwrap();
        assert!(import_dataset_file(&prim, None).is_err());
        let empty_obj = dir.join("empty.json");
        fs::write(&empty_obj, r#"{"id":"x","name":"y"}"#).unwrap();
        assert!(import_dataset_file(&empty_obj, None).is_err());
        let no_prompt = dir.join("noprompt.json");
        fs::write(&no_prompt, r#"[{"id":"1"}]"#).unwrap();
        assert!(import_dataset_file(&no_prompt, None).is_err());
        let empty_arr = dir.join("empty_arr.json");
        fs::write(&empty_arr, "[]").unwrap();
        assert!(import_dataset_file(&empty_arr, None).is_err());
        let bad_ext = dir.join("foo.xml");
        fs::write(&bad_ext, "<x/>").unwrap();
        assert!(import_dataset_file(&bad_ext, None).is_err());

        // Merge single & triple duplicate + skill dedup + empty combined_name
        let mut a = starter_prompt_suite("s", "S");
        a.skill_files.push(PathBuf::from("sk.md"));
        let mut b = a.clone();
        b.prompts.push(a.prompts[0].clone());
        let single_m = merge_prompt_suites(&[a.clone()], "id", "Name");
        assert_eq!(single_m.prompts.len(), 1);
        let multi_m = merge_prompt_suites(&[a, b], "m", "  ");
        assert_eq!(multi_m.name, "Combined (2 suites)");
        assert_eq!(multi_m.skill_files.len(), 1);
        assert_eq!(multi_m.prompts.len(), 3);
        assert!(multi_m.prompts[2].id.ends_with("_2"));

        let _ = fs::remove_dir_all(&dir);
    }
}
