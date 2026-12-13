use bench_core::{PromptItem, PromptSuite, DEFAULT_SYSTEM_PROMPT};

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
}

