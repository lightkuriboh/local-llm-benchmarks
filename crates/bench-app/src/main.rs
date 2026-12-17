pub(crate) use bench_app::presets;
mod ui;

use anyhow::{anyhow, Result};
use bench_app::dashboard::{launch_dashboard, DashboardConfig};
use bench_core::{
    aggregate_trials, canonical_annotation_key, default_data_dir,
    default_gpu_configs_for_hardware, export_suite_toml, import_dataset_file,
    resolve_dashboard_data_dir, sync_all_runs_in_data_dir, sync_run_dir_to_store,
    tuning_gpu_configs_for_hardware, BenchmarkPlan, BenchmarkStore, EngineRecipe, GpuRunConfig,
    HarnessConfig, LlamaCppRecipe, ModelTarget, PromptItem, PromptSuite, SamplingParams,
    WorkspaceLayout, DEFAULT_SYSTEM_PROMPT,
};
use bench_engines::llamacpp::find_llama_server_binary;
use bench_engines::ollama::discover_ollama_models;
use bench_harness::{
    default_harness_presets, detect_harness_availability, discover_zed_external_agents,
    find_harness_preset,
};
use bench_mcp::run_stdio_mcp_server;
use bench_runner::{BenchmarkRunner, RunnerEvent, RunnerMcpBackend};
use bench_telemetry::HardwareMonitor;
use clap::{Args, Parser, Subcommand};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

#[derive(Parser, Debug)]
#[command(
    name = "llm-bench",
    version,
    about = "Cross-platform Rust Desktop & CLI Benchmark Suite for Local LLMs (Ollama, llama.cpp, vLLM, MLX) + Agentic Harnesses + MCP"
)]
struct Cli {
    /// Custom data directory (defaults to XDG data dir / LLM_BENCH_DATA_DIR)
    #[arg(long, global = true)]
    data_dir: Option<PathBuf>,

    /// Ollama server base URL
    #[arg(long, global = true, default_value = "http://127.0.0.1:11434")]
    ollama_url: String,

    /// Tracing log filter (e.g. "debug", "info", "warn", or RUST_LOG syntax)
    #[arg(long, global = true)]
    log_level: Option<String>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(serde::Deserialize, Debug)]
struct RecipesFile {
    targets: Vec<ModelTarget>,
}

#[derive(Args, Debug)]
struct RunArgs {
    #[arg(long, default_value = "cli-benchmark")]
    name: String,
    /// Engine: ollama | llamacpp | vllm | mlx
    #[arg(long, default_value = "ollama")]
    engine: String,
    /// Model IDs (repeatable). For llamacpp, pass a .gguf path or ollama://<tag>
    #[arg(long = "model", required_unless_present = "recipes_file")]
    models: Vec<String>,
    /// Optional TOML file containing `[[targets]]` matrix (including fine-grained GPU configs)
    #[arg(long)]
    recipes_file: Option<PathBuf>,
    /// Repeatable GPU config spec(s): e.g. `0`, `1`, `0,1`, `cpu`, `auto`,
    /// or tuned `0,1;split=layer;spread=true;kv=q8_0;fa=true;overhead=256;name=dual-q8`
    #[arg(long = "gpu-config")]
    gpu_configs: Vec<String>,
    /// Auto-expand hardware-tuned GPU profiles: `default` (each GPU isolated + multi-GPU) or `tuning`
    #[arg(long)]
    gpu_preset: Option<String>,
    /// Inline prompt(s) (repeatable). Uses built-in trial suite if omitted and --prompts-file unset.
    #[arg(long = "prompt")]
    prompts: Vec<String>,
    /// Optional image file path(s) to attach to inline CLI prompts (repeatable)
    #[arg(long = "image")]
    images: Vec<PathBuf>,
    /// Optional TOML PromptSuite file
    #[arg(long)]
    prompts_file: Option<PathBuf>,
    /// Harness name(s): direct, opencode, zed-acp, zed-workspace, aider, kilo, cline, goose...
    #[arg(long = "harness", default_value = "direct")]
    harnesses: Vec<String>,
    /// Optional override for external harness timeout in seconds
    #[arg(long)]
    harness_timeout_secs: Option<u64>,
    /// Optional custom system prompt template
    #[arg(long)]
    system_prompt: Option<String>,
    /// Recipe config name label
    #[arg(long, default_value = "default")]
    config_name: String,
    /// Optional Ollama `num_ctx` context window override
    #[arg(long)]
    num_ctx: Option<u32>,
    #[arg(long, default_value_t = 256)]
    max_tokens: u32,
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,
    #[arg(long)]
    top_p: Option<f32>,
    #[arg(long)]
    top_k: Option<u32>,
    #[arg(long)]
    min_p: Option<f32>,
    #[arg(long)]
    repeat_penalty: Option<f32>,
    #[arg(long)]
    presence_penalty: Option<f32>,
    #[arg(long, default_value_t = 1)]
    iterations: u32,
    #[arg(long, default_value_t = 0)]
    warmup: u32,
    #[arg(long, default_value_t = 500)]
    cooldown_ms: u64,
    /// Optional deterministic run directory ID (enables clean `--resume` across restarts)
    #[arg(long)]
    run_id: Option<String>,
    /// Resume an existing run using `<data_dir>/runs/<run_id>/progress.json`
    #[arg(long, default_value_t = false)]
    resume: bool,
    /// When used with `--resume`, also re-run steps that previously failed or timed out
    #[arg(long, default_value_t = false)]
    retry_failed: bool,
    /// Output directory organization: `hierarchical` (default) or `flat`
    #[arg(long, default_value = "hierarchical")]
    output_layout: String,
    /// llama.cpp specific flags
    #[arg(long, default_value_t = 99)]
    llama_ngl: i32,
    #[arg(long, default_value_t = 4096)]
    llama_ctx: u32,
    #[arg(long, default_value = "on")]
    llama_fa: String,
    #[arg(long)]
    llama_ctk: Option<String>,
    #[arg(long)]
    llama_ctv: Option<String>,
    #[arg(long)]
    llama_tensor_split: Option<String>,
    #[arg(long)]
    llama_mmproj: Option<PathBuf>,
    #[arg(long)]
    llama_draft: Option<PathBuf>,
    #[arg(long = "llama-extra-arg")]
    llama_extra_args: Vec<String>,
    /// Export results to CSV / JSON after completion
    #[arg(long)]
    export_csv: Option<PathBuf>,
    #[arg(long)]
    export_json: Option<PathBuf>,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Launch the native desktop monitoring dashboard (default when no subcommand is given)
    Dashboard {
        /// Initial benchmark run ID to display
        #[arg(long)]
        run_id: Option<String>,
        /// Auto-refresh interval in seconds
        #[arg(long, default_value_t = 5)]
        refresh_secs: u64,
        /// Exit cleanly after rendering N frames (for automated smoke testing)
        #[arg(long, hide = true)]
        exit_after_frames: Option<u32>,
    },
    /// Sync orchestrator JSON artifacts under <data_dir>/runs into SQLite
    Sync {
        /// Optional single run ID to sync (syncs all runs when omitted)
        #[arg(long)]
        run_id: Option<String>,
    },
    /// Print resolved model file paths for a stored run (/ollama/<tag> for Ollama-only models)
    ModelPaths {
        /// Optional run ID (defaults to the most populated / latest run)
        #[arg(long)]
        run_id: Option<String>,
    },
    /// Show detailed run configuration (paths, sampling, engine recipe, GPU config, reproduce command) for a model
    ShowConfig {
        /// Model slug or unambiguous substring
        model: String,
        /// Optional engine filter (e.g. llamacpp, ollama)
        #[arg(long)]
        engine: Option<String>,
        /// Optional run ID (defaults to the most populated / latest run)
        #[arg(long)]
        run_id: Option<String>,
        /// Emit raw pretty-printed JSON instead of formatted summary
        #[arg(long, default_value_t = false)]
        raw: bool,
    },
    /// Launch the legacy in-GUI runner workbench
    Gui,
    /// Discover local Ollama models, GGUF blobs, llama-server, and harnesses
    Models,
    /// Display live multi-GPU and host CPU/RAM/Swap hardware telemetry
    Hw,
    /// Run a sequential benchmark suite from the CLI
    Run(Box<RunArgs>),
    /// List stored benchmark runs in SQLite
    Runs {
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Inspect detailed metrics and output paths for a stored run
    Show {
        run_id: String,
    },
    /// Export a stored benchmark run to CSV and/or JSON
    Export {
        run_id: String,
        #[arg(long)]
        csv: Option<PathBuf>,
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// Rate (0-5 stars) and annotate a run or result folder in SQLite
    Annotate {
        /// Benchmark run ID
        run_id: String,
        /// Target key ("run", relative "models/...", or full path inside the run folder)
        target_key: String,
        /// Star rating (0..=5; 0 clears stars, and empty note+tags removes the annotation row)
        #[arg(long, value_parser = clap::value_parser!(u8).range(0..=5))]
        stars: Option<u8>,
        /// Inspection note text (preserves existing note when omitted)
        #[arg(long)]
        note: Option<String>,
        /// Comma-separated tags (preserves existing tags when omitted)
        #[arg(long)]
        tags: Option<String>,
        /// Target kind (trial, run, coding)
        #[arg(long)]
        kind: Option<String>,
    },
    /// List or export inspection ratings & notes for a benchmark run
    Annotations {
        /// Benchmark run ID
        run_id: String,
        /// Filter to annotations with at least N stars (1..=5)
        #[arg(long, value_parser = clap::value_parser!(u8).range(1..=5))]
        min_stars: Option<u8>,
        /// Export filtered annotations to CSV
        #[arg(long)]
        export_csv: Option<PathBuf>,
        /// Export filtered annotations to JSON
        #[arg(long)]
        export_json: Option<PathBuf>,
    },
    /// Import a dataset (.toml, .jsonl, .json, .csv, .tsv) into a PromptSuite
    ImportDataset {
        /// Input dataset file path
        file: PathBuf,
        /// Optional override for the imported suite name (and slugified ID)
        #[arg(long)]
        name: Option<String>,
        /// Save the imported suite into SQLite (visible in Tasks Studio & Run Setup)
        #[arg(long, default_value_t = false)]
        save: bool,
        /// Atomically write the imported suite to a TOML file
        #[arg(long)]
        out_toml: Option<PathBuf>,
    },
    /// Run built-in MCP (Model Context Protocol) JSON-RPC 2.0 server over stdio
    McpServe,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    // IMPORTANT: For MCP stdio server, logs MUST go to stderr so stdout stays pure JSON-RPC 2.0!
    let is_mcp = matches!(cli.command, Some(Commands::McpServe));
    let env_filter = if let Some(level) = cli.log_level.as_deref() {
        tracing_subscriber::EnvFilter::new(level)
    } else {
        tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
            if is_mcp {
                "warn".into()
            } else {
                "info,wgpu=warn,eframe=warn".into()
            }
        })
    };
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(env_filter)
        .init();

    let cmd = cli.command.unwrap_or(Commands::Dashboard {
        run_id: None,
        refresh_secs: 5,
        exit_after_frames: None,
    });
    let data_dir = match &cmd {
        Commands::Dashboard { .. }
        | Commands::Sync { .. }
        | Commands::ModelPaths { .. }
        | Commands::ShowConfig { .. }
        | Commands::Runs { .. }
        | Commands::Show { .. }
        | Commands::Annotate { .. }
        | Commands::Annotations { .. }
        | Commands::ImportDataset { .. }
        | Commands::McpServe => resolve_dashboard_data_dir(cli.data_dir.as_deref()),
        _ => cli.data_dir.unwrap_or_else(default_data_dir),
    };
    std::fs::create_dir_all(&data_dir)?;
    let store = BenchmarkStore::open(data_dir.join("benchmarks.db"))?;

    match cmd {
        Commands::Dashboard {
            run_id,
            refresh_secs,
            exit_after_frames,
        } => {
            let monitor = Arc::new(HardwareMonitor::new());
            let rt = Arc::new(tokio::runtime::Runtime::new()?);
            launch_dashboard(
                rt,
                store,
                monitor,
                DashboardConfig {
                    data_dir,
                    ollama_url: cli.ollama_url,
                    initial_run_id: run_id,
                    refresh_secs: refresh_secs.max(1),
                    exit_after_frames,
                },
            )
        }
        Commands::Gui => {
            let monitor = Arc::new(HardwareMonitor::new());
            let rt = Arc::new(tokio::runtime::Runtime::new()?);
            ui::launch_gui(rt, store, monitor, data_dir, cli.ollama_url)
        }
        other => {
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(run_cli_command(other, store, data_dir, cli.ollama_url))
        }
    }
}

async fn run_cli_command(
    cmd: Commands,
    store: BenchmarkStore,
    data_dir: PathBuf,
    ollama_url: String,
) -> Result<()> {
    match cmd {
        Commands::Dashboard { .. } | Commands::Gui => unreachable!(),
        Commands::Sync { run_id } => {
            let reports = if let Some(rid) = run_id {
                let run_dir = data_dir.join("runs").join(&rid);
                vec![sync_run_dir_to_store(&store, &run_dir)?]
            } else {
                sync_all_runs_in_data_dir(&store, &data_dir)?
            };
            println!("Database: {}", store.db_path().display());
            if reports.is_empty() {
                println!("No orchestrator runs with master_progress.json found under {}", data_dir.join("runs").display());
            } else {
                for r in reports {
                    if r.skipped_no_progress {
                        println!("  [skip] {} (no master_progress.json)", r.run_id);
                    } else {
                        println!(
                            "  [sync] {} — {} jobs, {} coding builds, {} IF summaries ({} prompt items)",
                            r.run_id,
                            r.jobs_upserted,
                            r.coding_upserted,
                            r.if_summaries_upserted,
                            r.if_items_upserted
                        );
                    }
                }
            }
        }
        Commands::Models => {
            println!("=== Local Inference Environment ===");
            println!(
                "llama-server: {}",
                find_llama_server_binary(None)
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "not found".to_string())
            );
            println!("Ollama URL:   {}", ollama_url);
            match discover_ollama_models(&ollama_url).await {
                Ok(models) => {
                    println!("\nDiscovered {} Ollama models:", models.len());
                    println!(
                        "{:<36} {:>9} {:<10} {:<10} GGUF BLOB",
                        "MODEL", "SIZE", "PARAMS", "QUANT"
                    );
                    for m in models {
                        let gb = (m.size_bytes as f64) / 1e9;
                        println!(
                            "{:<36} {:>7.2}GB {:<10} {:<10} {}",
                            m.model_id,
                            gb,
                            m.parameter_size.as_deref().unwrap_or("-"),
                            m.quantization.as_deref().unwrap_or("-"),
                            m.gguf_path
                                .as_ref()
                                .map(|p| p.display().to_string())
                                .unwrap_or_else(|| "-".into())
                        );
                    }
                }
                Err(e) => println!("Ollama discovery failed: {}", e),
            }

            println!("\n=== Configured Harnesses ===");
            let presets = default_harness_presets();
            for h in detect_harness_availability(&presets) {
                println!(
                    "  [{:<2}] {:<15} {:<10} {}",
                    h.priority,
                    h.name,
                    if h.available { "READY" } else { "missing" },
                    h.detected_path
                        .map(|p| p.display().to_string())
                        .unwrap_or_default()
                );
            }
            let zed_agents = discover_zed_external_agents();
            if !zed_agents.is_empty() {
                println!("Zed External ACP Agents: {}", zed_agents.join(", "));
            }
        }
        Commands::Hw => {
            let monitor = HardwareMonitor::new();
            let env = monitor.environment_snapshot();
            let sample = monitor.sample(0.0);
            println!("=== Hardware Telemetry ({}) ===", env.telemetry_backend);
            println!(
                "OS:   {} {} ({})",
                env.os_name, env.os_version, env.arch
            );
            println!(
                "CPU:  {} ({} logical cores) | Util: {:.1}%",
                env.cpu_brand, env.cpu_cores_logical, sample.cpu_util_pct
            );
            println!(
                "RAM:  {:.0} / {:.0} MiB | Swap: {:.0} MiB",
                sample.ram_used_mib, sample.ram_total_mib, sample.swap_used_mib
            );
            for g in &sample.gpus {
                println!(
                    "GPU {}: {} | VRAM {:.0}/{:.0} MiB | GPU {:.0}% | MEM {:.0}% | Power {} | Temp {} | Clk {} | PCI {} | UUID {}",
                    g.index,
                    g.name,
                    g.vram_used_mib,
                    g.vram_total_mib,
                    g.gpu_util_pct,
                    g.mem_util_pct,
                    g.power_watts
                        .map(|w| format!("{:.1}W", w))
                        .unwrap_or_else(|| "-".into()),
                    g.temp_celsius
                        .map(|t| format!("{:.0}C", t))
                        .unwrap_or_else(|| "-".into()),
                    g.gpu_clock_mhz
                        .map(|c| format!("{}MHz", c))
                        .unwrap_or_else(|| "-".into()),
                    g.pci_bus_id.as_deref().unwrap_or("-"),
                    g.uuid.as_deref().unwrap_or("-"),
                );
            }
            let default_profiles = default_gpu_configs_for_hardware(&sample.gpus);
            if !default_profiles.is_empty() {
                println!("\n=== Default Hardware-Tuned GPU Profiles (`--gpu-preset default`) ===");
                for p in &default_profiles {
                    println!(
                        "  - {:<28} mode={:?} gpus={:?} main_gpu={:?} split={:?} tensor_split={:?} spread={:?} kv={:?} overhead={:?}MiB",
                        p.profile_name,
                        p.mode,
                        p.gpu_indices,
                        p.main_gpu,
                        p.split_mode,
                        p.tensor_split,
                        p.sched_spread,
                        p.kv_cache_type,
                        p.gpu_overhead_mib,
                    );
                }
            }
        }
        Commands::Run(args) => {
            let RunArgs {
                name,
                engine,
                models,
                recipes_file,
                gpu_configs,
                gpu_preset,
                prompts,
                images,
                prompts_file,
                harnesses,
                harness_timeout_secs,
                system_prompt,
                config_name,
                num_ctx,
                max_tokens,
                temperature,
                top_p,
                top_k,
                min_p,
                repeat_penalty,
                presence_penalty,
                iterations,
                warmup,
                cooldown_ms,
                run_id,
                resume,
                retry_failed,
                output_layout,
                llama_ngl,
                llama_ctx,
                llama_fa,
                llama_ctk,
                llama_ctv,
                llama_tensor_split,
                llama_mmproj,
                llama_draft,
                llama_extra_args,
                export_csv,
                export_json,
            } = *args;
            let monitor = Arc::new(HardwareMonitor::new());
            let detected_gpus = monitor.environment_snapshot().gpus;

            let mut suite = if let Some(pf) = prompts_file {
                let raw = std::fs::read_to_string(&pf)?;
                toml::from_str::<PromptSuite>(&raw)?
            } else if prompts.is_empty() {
                presets::builtin_trial_prompt_suite()
            } else {
                PromptSuite {
                    id: "cli-prompts".into(),
                    name: "CLI Prompt List".into(),
                    description: "Prompts supplied via CLI flags".into(),
                    system_prompt_template: DEFAULT_SYSTEM_PROMPT.into(),
                    skill_files: Vec::new(),
                    prompts: prompts
                        .into_iter()
                        .enumerate()
                        .map(|(i, p)| PromptItem {
                            id: format!("prompt_{}", i + 1),
                            title: format!("Prompt {}", i + 1),
                            category: "cli".into(),
                            prompt: p,
                            system_prompt_override: None,
                            seed_dir: None,
                            max_tokens_override: None,
                            images: images.clone(),
                            ..Default::default()
                        })
                        .collect(),
                }
            };
            if let Some(sp) = system_prompt {
                suite.system_prompt_template = sp;
            }

            let sampling = SamplingParams {
                temperature,
                top_p: top_p.unwrap_or(1.0),
                top_k,
                min_p,
                max_tokens,
                repeat_penalty,
                presence_penalty,
                ..Default::default()
            };
            let workspace_layout = match output_layout.trim().to_ascii_lowercase().as_str() {
                "hierarchical" | "tree" => WorkspaceLayout::Hierarchical,
                "flat" | "legacy" | "legacy_flat" => WorkspaceLayout::LegacyFlat,
                other => {
                    return Err(anyhow!(
                        "Unknown --output-layout '{}'. Expected 'hierarchical' or 'flat'",
                        other
                    ));
                }
            };

            // Resolve requested GPU configurations (preset + explicit --gpu-config specs)
            let mut resolved_gpu_configs: Vec<GpuRunConfig> = Vec::new();
            if let Some(preset) = gpu_preset.as_deref() {
                match preset.trim().to_ascii_lowercase().as_str() {
                    "default" => {
                        resolved_gpu_configs
                            .extend(default_gpu_configs_for_hardware(&detected_gpus));
                    }
                    "tuning" => {
                        resolved_gpu_configs
                            .extend(tuning_gpu_configs_for_hardware(&detected_gpus));
                    }
                    other => {
                        return Err(anyhow!(
                            "Unknown --gpu-preset '{}'. Expected 'default' or 'tuning'",
                            other
                        ));
                    }
                }
            }
            for spec in &gpu_configs {
                let cfg = GpuRunConfig::parse_spec(spec, &detected_gpus)
                    .map_err(|e| anyhow!("Invalid --gpu-config '{}': {}", spec, e))?;
                resolved_gpu_configs.push(cfg);
            }

            let mut base_targets = Vec::new();
            if let Some(rf) = recipes_file {
                let raw = std::fs::read_to_string(&rf)?;
                let parsed: RecipesFile = toml::from_str(&raw)?;
                base_targets.extend(parsed.targets);
            }
            for m in models {
                let mut t = match engine.to_ascii_lowercase().as_str() {
                    "ollama" => {
                        let mut t = ModelTarget::ollama(&m, &config_name);
                        if let EngineRecipe::Ollama(ref mut r) = t.recipe {
                            r.base_url = ollama_url.clone();
                            if let Some(ctx) = num_ctx {
                                r.num_ctx = Some(ctx);
                            }
                        }
                        t
                    }
                    "llamacpp" | "llama.cpp" => {
                        let model_source = if m.ends_with(".gguf")
                            || m.starts_with("ollama://")
                            || Path::new(&m).is_absolute()
                        {
                            m.clone()
                        } else {
                            format!("ollama://{}", m)
                        };
                        let mut recipe = LlamaCppRecipe {
                            model_source,
                            mmproj_path: llama_mmproj.clone(),
                            spec_draft_model: llama_draft.clone(),
                            n_gpu_layers: llama_ngl,
                            ctx_size: llama_ctx,
                            flash_attn: llama_fa.clone(),
                            tensor_split: llama_tensor_split.clone(),
                            extra_args: llama_extra_args.clone(),
                            ..Default::default()
                        };
                        if llama_ctk.is_some() {
                            recipe.cache_type_k = llama_ctk.clone();
                        }
                        if llama_ctv.is_some() {
                            recipe.cache_type_v = llama_ctv.clone();
                        }
                        ModelTarget::llamacpp(&m, &config_name, recipe)
                    }
                    "vllm" => {
                        let recipe = bench_core::VllmRecipe {
                            model: m.clone(),
                            ..Default::default()
                        };
                        ModelTarget {
                            id: format!("vllm:{}:{}", m, config_name),
                            config_name: config_name.clone(),
                            model_id: m,
                            recipe: EngineRecipe::Vllm(recipe),
                            sampling: sampling.clone(),
                            gpu_config: None,
                            supports_vision: None,
                            notes: None,
                        }
                    }
                    "mlx" => {
                        let recipe = bench_core::MlxRecipe {
                            model: m.clone(),
                            ..Default::default()
                        };
                        ModelTarget {
                            id: format!("mlx:{}:{}", m, config_name),
                            config_name: config_name.clone(),
                            model_id: m,
                            recipe: EngineRecipe::Mlx(recipe),
                            sampling: sampling.clone(),
                            gpu_config: None,
                            supports_vision: None,
                            notes: None,
                        }
                    }
                    other => return Err(anyhow!("Unknown engine '{}'", other)),
                };
                t.sampling = sampling.clone();
                base_targets.push(t);
            }

            let targets: Vec<ModelTarget> = if resolved_gpu_configs.is_empty() {
                base_targets
            } else {
                let mut expanded = Vec::with_capacity(base_targets.len() * resolved_gpu_configs.len());
                for base in &base_targets {
                    for gcfg in &resolved_gpu_configs {
                        expanded.push(base.clone().with_gpu_config(gcfg.clone()));
                    }
                }
                expanded
            };

            let mut all_presets = default_harness_presets();
            for saved in store.load_saved_harnesses().unwrap_or_default() {
                if let Some(slot) = all_presets.iter_mut().find(|p| p.name == saved.name) {
                    *slot = saved;
                } else {
                    all_presets.push(saved);
                }
            }
            let mut chosen_harnesses: Vec<HarnessConfig> = Vec::with_capacity(harnesses.len());
            for hname in &harnesses {
                let mut matched = find_harness_preset(&all_presets, hname).ok_or_else(|| {
                    let available: Vec<&str> =
                        all_presets.iter().map(|h| h.name.as_str()).collect();
                    anyhow!(
                        "Unknown harness '{}'. Available harnesses: {}",
                        hname,
                        available.join(", ")
                    )
                })?;
                if let Some(t_secs) = harness_timeout_secs {
                    matched.timeout_secs = t_secs;
                }
                chosen_harnesses.push(matched);
            }

            let plan = BenchmarkPlan {
                run_name: name,
                suite,
                targets,
                harnesses: chosen_harnesses,
                mcp_servers: Vec::new(),
                iterations,
                warmup_runs: warmup,
                cooldown_ms,
                telemetry_interval_ms: 250,
                notes: "CLI execution".into(),
                run_id_override: run_id,
                workspace_layout,
                resume_from_checkpoint: resume,
                retry_failed_on_resume: retry_failed,
            };

            let runner = BenchmarkRunner::new(store.clone(), monitor, data_dir);
            let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
            let printer = tokio::spawn(async move {
                while let Some(ev) = ev_rx.recv().await {
                    match ev {
                        RunnerEvent::RunStarted {
                            run_id,
                            total_steps,
                        } => {
                            println!("Started run {} ({} steps)", run_id, total_steps);
                        }
                        RunnerEvent::Status { message } => println!("  [status] {}", message),
                        RunnerEvent::TrialStarted {
                            step_index,
                            total_steps,
                            model_id,
                            config_name,
                            harness_name,
                            prompt_title,
                            is_warmup,
                        } => {
                            println!(
                                "  [{}/{}] {} ({}) via {} -> {}{}",
                                step_index,
                                total_steps,
                                model_id,
                                config_name,
                                harness_name,
                                prompt_title,
                                if is_warmup { " [WARMUP]" } else { "" }
                            );
                        }
                        RunnerEvent::TrialCompleted { trial } => {
                            let load_str = if trial.metrics.load_duration_ms > 0.0 {
                                format!(" | load: {:.0}ms", trial.metrics.load_duration_ms)
                            } else {
                                String::new()
                            };
                            let srv_str = if trial.metrics.server_startup_ms > 0.0 {
                                format!(" | srv_boot: {:.0}ms", trial.metrics.server_startup_ms)
                            } else {
                                String::new()
                            };
                            let iso_str = match (
                                trial.metrics.non_selected_gpu_max_vram_delta_mib,
                                trial.metrics.non_selected_gpu_max_util_pct,
                            ) {
                                (Some(vd), Some(u)) => {
                                    format!(" | non-sel GPU ΔVRAM: {:.0}MiB, max util: {:.0}%", vd, u)
                                }
                                _ => String::new(),
                            };
                            println!(
                                "      -> {:?} | decode: {:.1} tok/s | prefill: {:.1} tok/s | TTFT: {:.0} ms | ITL p95: {:.1} ms | tokens: {}+{} | VRAM peak: {:.0} MiB | E: {}{}{}{}",
                                trial.status,
                                trial.metrics.decode_tps,
                                trial.metrics.prefill_tps,
                                trial.metrics.ttft_ms,
                                trial.metrics.itl_p95_ms,
                                trial.metrics.prompt_tokens,
                                trial.metrics.completion_tokens,
                                trial.telemetry.total_vram_peak_mib,
                                trial.telemetry.total_energy_joules.map(|j| format!("{:.1}J ({:.2} tok/J)", j, trial.metrics.tokens_per_joule.unwrap_or(0.0))).unwrap_or_else(|| "-".into()),
                                load_str,
                                srv_str,
                                iso_str,
                            );
                            if let Some(err) = &trial.error_message {
                                println!("      !! ERROR: {}", err);
                            }
                        }
                        _ => {}
                    }
                }
            });

            let cancel_flag = Arc::new(AtomicBool::new(false));
            let cancel_sig = Arc::clone(&cancel_flag);
            let sig_task = tokio::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    eprintln!("\nReceived Ctrl+C — cancelling benchmark and cleaning up VRAM...");
                    cancel_sig.store(true, Ordering::Relaxed);
                }
            });

            let report = runner
                .execute_plan(&plan, cancel_flag, Some(ev_tx))
                .await?;
            sig_task.abort();
            let _ = printer.await;

            println!("\n=== Aggregated Results (Run {}) ===", report.run.id);
            println!(
                "{:<8} {:<28} {:<26} {:<10} {:>9} {:>10} {:>8} {:>9} {:>9} {:>9} {:>7}",
                "ENGINE",
                "MODEL",
                "CONFIG",
                "HARNESS",
                "DEC t/s",
                "PRE t/s",
                "TTFT ms",
                "LOAD ms",
                "BOOT ms",
                "VRAM MiB",
                "tok/J"
            );
            for a in &report.aggregated {
                println!(
                    "{:<8} {:<28} {:<26} {:<10} {:>9.1} {:>10.1} {:>8.0} {:>9} {:>9} {:>9.0} {:>7}",
                    a.engine.as_str(),
                    a.model_id,
                    a.config_name,
                    a.harness_name,
                    a.weighted_decode_tps,
                    a.weighted_prefill_tps,
                    a.mean_ttft_ms,
                    if a.cold_load_duration_ms > 0.0 {
                        format!("{:.0}", a.cold_load_duration_ms)
                    } else {
                        "-".into()
                    },
                    if a.server_startup_ms > 0.0 {
                        format!("{:.0}", a.server_startup_ms)
                    } else {
                        "-".into()
                    },
                    a.peak_vram_mib,
                    a.agg_tokens_per_joule
                        .map(|v| format!("{:.2}", v))
                        .unwrap_or_else(|| "-".into()),
                );
                if let (Some(vd), Some(u)) = (
                    a.non_selected_gpu_max_vram_delta_mib,
                    a.non_selected_gpu_max_util_pct,
                ) {
                    println!(
                        "         [GPU isolation audit] selected={:?} | non-selected max ΔVRAM={:.1} MiB | non-selected max util={:.1}%",
                        a.selected_gpus, vd, u
                    );
                }
            }
            println!("Output root: {}", report.run.output_root_dir.display());
            println!("Database:    {}", store.db_path().display());

            if let Some(csv_p) = export_csv {
                store.export_run_csv(&report.run.id, &csv_p)?;
                println!("Exported CSV: {}", csv_p.display());
            }
            if let Some(json_p) = export_json {
                store.export_run_json(&report.run.id, &json_p)?;
                println!("Exported JSON: {}", json_p.display());
            }
        }
        Commands::Runs { limit } => {
            let runs = store.list_runs(limit)?;
            println!(
                "{:<24} {:<24} {:<12} {:<22} OUTPUT DIR",
                "RUN ID", "NAME", "STATUS", "CREATED"
            );
            for r in runs {
                println!(
                    "{:<24} {:<24} {:<12} {:<22} {}",
                    r.id,
                    r.name,
                    r.status,
                    r.created_at.format("%Y-%m-%d %H:%M:%S"),
                    r.output_root_dir.display()
                );
            }
        }
        Commands::Show { run_id } => {
            let trials = store.get_trials_for_run(&run_id)?;
            let agg = aggregate_trials(&trials);
            let meta = store.get_suite_run_meta(&run_id)?;
            let jobs = store.get_suite_jobs(&run_id)?;
            let catalog = meta.as_ref().map(|m| m.catalog.as_slice()).unwrap_or(&[]);
            let model_paths = store.resolve_run_model_paths(&data_dir, &run_id, catalog, &jobs)?;
            if !model_paths.is_empty() {
                println!("=== Model File Paths ({}) ===", model_paths.len());
                for (slug, info) in &model_paths {
                    println!(
                        "  {:<38} [{:<12}] {}",
                        slug,
                        info.source_label(),
                        info.primary_path
                    );
                }
                println!();
            }
            println!("=== Aggregated Leaderboard ({}) ===", run_id);
            for a in &agg {
                println!(
                    "  {} | {} ({}) via {} | gpus={:?} | decode {:.1} t/s | prefill {:.1} t/s | TTFT {:.0} ms | cold_load {} ms | srv_boot {} ms | VRAM {:.0} MiB | tok/J {:?} | {}/{} ok",
                    a.engine,
                    a.model_id,
                    a.config_name,
                    a.harness_name,
                    a.selected_gpus,
                    a.weighted_decode_tps,
                    a.weighted_prefill_tps,
                    a.mean_ttft_ms,
                    if a.cold_load_duration_ms > 0.0 {
                        format!("{:.0}", a.cold_load_duration_ms)
                    } else {
                        "-".into()
                    },
                    if a.server_startup_ms > 0.0 {
                        format!("{:.0}", a.server_startup_ms)
                    } else {
                        "-".into()
                    },
                    a.peak_vram_mib,
                    a.agg_tokens_per_joule,
                    a.trials_succeeded,
                    a.trials_attempted
                );
            }
            println!("\n=== Trials ({}) ===", trials.len());
            for t in &trials {
                println!(
                    "  {} | {} | {} | {:?} | dec {:.1} | pre {:.1} | ttft {:.0}ms | dir: {}",
                    t.model_id,
                    t.config_name,
                    t.prompt_id,
                    t.status,
                    t.metrics.decode_tps,
                    t.metrics.prefill_tps,
                    t.metrics.ttft_ms,
                    t.output_dir.display()
                );
            }
        }
        Commands::ModelPaths { run_id } => {
            let target_id = match run_id {
                Some(id) => id,
                None => {
                    let runs = store.list_run_entries()?;
                    runs.into_iter()
                        .max_by(|a, b| {
                            a.recorded_jobs
                                .cmp(&b.recorded_jobs)
                                .then_with(|| a.trial_count.cmp(&b.trial_count))
                                .then_with(|| a.created_at.cmp(&b.created_at))
                        })
                        .map(|r| r.run_id)
                        .ok_or_else(|| anyhow!("No stored benchmark runs found"))?
                }
            };
            let meta = store.get_suite_run_meta(&target_id)?;
            let jobs = store.get_suite_jobs(&target_id)?;
            let catalog = meta.as_ref().map(|m| m.catalog.as_slice()).unwrap_or(&[]);
            let paths = store.resolve_run_model_paths(&data_dir, &target_id, catalog, &jobs)?;
            println!("=== Model File Paths ({} — {} models) ===", target_id, paths.len());
            println!("{:<38} {:<13} PATH", "MODEL", "SOURCE");
            if let Some(m) = &meta {
                for cm in &m.catalog {
                    if let Some(info) = paths.get(&cm.slug) {
                        println!("{:<38} {:<13} {}", cm.slug, info.source_label(), info.primary_path);
                    }
                }
                for (slug, info) in &paths {
                    if !m.catalog.iter().any(|cm| &cm.slug == slug) {
                        println!("{:<38} {:<13} {}", slug, info.source_label(), info.primary_path);
                    }
                }
            } else {
                for (slug, info) in &paths {
                    println!("{:<38} {:<13} {}", slug, info.source_label(), info.primary_path);
                }
            }
        }
        Commands::ShowConfig {
            model,
            engine,
            run_id,
            raw,
        } => {
            let target_id = match run_id {
                Some(id) => id,
                None => {
                    let runs = store.list_run_entries()?;
                    runs.into_iter()
                        .max_by(|a, b| {
                            a.recorded_jobs
                                .cmp(&b.recorded_jobs)
                                .then_with(|| a.trial_count.cmp(&b.trial_count))
                                .then_with(|| a.created_at.cmp(&b.created_at))
                        })
                        .map(|r| r.run_id)
                        .ok_or_else(|| anyhow!("No stored benchmark runs found"))?
                }
            };
            let snap = store.load_dashboard_snapshot(&data_dir, &target_id, 0)?;
            let mut candidates: Vec<String> = snap.model_paths.keys().cloned().collect();
            if candidates.is_empty() {
                for (s, _) in snap.run_configs.keys() {
                    if !candidates.contains(s) {
                        candidates.push(s.clone());
                    }
                }
            }
            let slug = if candidates.iter().any(|c| c == &model) {
                model.clone()
            } else {
                let q = model.to_ascii_lowercase();
                let matches: Vec<String> = candidates
                    .into_iter()
                    .filter(|c| c.to_ascii_lowercase().contains(&q))
                    .collect();
                match matches.len() {
                    0 => return Err(anyhow!("No model matching '{}' in run '{}'", model, target_id)),
                    1 => matches[0].clone(),
                    _ => {
                        return Err(anyhow!(
                            "Ambiguous model '{}'; matches:\n  {}",
                            model,
                            matches.join("\n  ")
                        ));
                    }
                }
            };

            let catalog = snap.catalog_model(&slug);
            let pinfo = snap.model_path_info(&slug);
            let engines: Vec<String> = match engine {
                Some(e) => vec![e],
                None => snap.engines_for_model(&slug),
            };

            if raw {
                let configs: serde_json::Map<String, serde_json::Value> = engines
                    .iter()
                    .filter_map(|e| {
                        let rc = snap.run_config(&slug, e)?;
                        Some((e.clone(), serde_json::to_value(rc).ok()?))
                    })
                    .collect();
                let payload = serde_json::json!({
                    "run_id": target_id,
                    "model_slug": slug,
                    "paths": pinfo,
                    "catalog": catalog,
                    "run_configs": configs,
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                println!("=== Model Run Config: {} (run {}) ===", slug, target_id);
                if let Some(info) = pinfo {
                    println!("Source:      {}", info.source_label());
                    println!("Model File:  {}", info.primary_path);
                    if let Some(mm) = &info.mmproj_path {
                        println!("mmproj:      {}", mm);
                    }
                    if let Some(dr) = &info.draft_path {
                        println!("Draft Model: {}", dr);
                    }
                }
                if let Some(c) = catalog {
                    println!("Mode:        {}", c.mode_label());
                    println!("Arch/Quant:  {} / {}", c.architecture, c.quantization);
                    println!("Sampling:    {}", c.sampling_summary());
                    if let Some(ctx) = c.ctx_size {
                        println!(
                            "Catalog Ctx: {} (KV: {})",
                            ctx,
                            c.kv_cache_type.as_deref().unwrap_or("default")
                        );
                    }
                    if !c.readme_notes.trim().is_empty() {
                        println!("Notes:       {}", c.readme_notes);
                    }
                }
                for eng in &engines {
                    println!("\n--- Engine: {} ---", eng);
                    if let Some(rc) = snap.run_config(&slug, eng) {
                        println!("Summary:     {}", rc.short_summary());
                        println!("Model ID:    {}", rc.recorded_model_id);
                        println!("Harnesses:   {}", rc.harnesses.join(", "));
                        println!("Trials:      {}/{} succeeded", rc.succeeded_count, rc.trial_count);
                        if rc.recipe_variant_count > 1 {
                            println!(
                                "Variants:    {} (showing latest; ctx observed: {:?})",
                                rc.recipe_variant_count, rc.observed_ctx_sizes
                            );
                        }
                        if let Some(rel) = &rc.config_toml_rel {
                            println!("Config TOML: {}", snap.run_dir.join(rel).display());
                        }
                        println!(
                            "\nReproduce:\n{}",
                            rc.render_reproduce_command(catalog, pinfo)
                        );
                    } else {
                        println!("  (no recorded trial recipe for this engine)");
                    }
                }
            }
        }
        Commands::Export { run_id, csv, json } => {
            if let Some(p) = csv {
                store.export_run_csv(&run_id, &p)?;
                println!("Exported CSV to {}", p.display());
            }
            if let Some(p) = json {
                store.export_run_json(&run_id, &p)?;
                println!("Exported JSON to {}", p.display());
            }
        }
        Commands::Annotate {
            run_id,
            target_key,
            stars,
            note,
            tags,
            kind,
        } => {
            let run_dir = data_dir.join("runs").join(&run_id);
            let key = canonical_annotation_key(&run_id, &run_dir, &target_key);
            let existing = store
                .list_result_annotations_map(&run_id)?
                .remove(&key);
            let final_stars = stars
                .or_else(|| existing.as_ref().map(|a| a.stars))
                .unwrap_or(0);
            let final_note = note
                .or_else(|| existing.as_ref().map(|a| a.note.clone()))
                .unwrap_or_default();
            let final_tags = tags
                .or_else(|| existing.as_ref().map(|a| a.tags.clone()))
                .unwrap_or_default();
            let final_kind = kind
                .or_else(|| existing.as_ref().map(|a| a.target_kind.clone()))
                .unwrap_or_else(|| if key == "run" { "run".into() } else { "trial".into() });
            match store.upsert_result_annotation(
                &run_id,
                &key,
                &final_kind,
                final_stars,
                &final_note,
                &final_tags,
            )? {
                Some(ann) => {
                    let bar = format!(
                        "[{}{}] {}/5",
                        "*".repeat(ann.stars as usize),
                        "-".repeat(5 - ann.stars as usize),
                        ann.stars
                    );
                    println!(
                        "Saved annotation: run={} key={} kind={} stars={} tags={:?} note={:?}",
                        ann.run_id, ann.target_key, ann.target_kind, bar, ann.tags, ann.note
                    );
                }
                None => {
                    println!("Cleared empty annotation: run={} key={}", run_id, key);
                }
            }
        }
        Commands::Annotations {
            run_id,
            min_stars,
            export_csv,
            export_json,
        } => {
            if let Some(p) = &export_csv {
                let n = store.export_annotations_csv(&run_id, p, min_stars)?;
                println!("Exported {} annotation(s) to {}", n, p.display());
            }
            if let Some(p) = &export_json {
                let n = store.export_annotations_json(&run_id, p, min_stars)?;
                println!("Exported {} annotation(s) to {}", n, p.display());
            }
            let rows = store.list_result_annotations(&run_id, min_stars)?;
            if rows.is_empty() {
                println!("No annotations found for run '{}'.", run_id);
            } else {
                println!(
                    "Annotations for '{}' ({} row{}):",
                    run_id,
                    rows.len(),
                    if rows.len() == 1 { "" } else { "s" }
                );
                for r in rows {
                    let bar = format!(
                        "[{}{}] {}/5",
                        "*".repeat(r.stars as usize),
                        "-".repeat(5 - r.stars as usize),
                        r.stars
                    );
                    let tags_part = if r.tags.is_empty() {
                        String::new()
                    } else {
                        format!(" [{}]", r.tags)
                    };
                    println!(
                        "  {} ({:<6}) {}{} — {}",
                        bar, r.target_kind, r.target_key, tags_part, r.note
                    );
                }
            }
        }
        Commands::ImportDataset {
            file,
            name,
            save,
            out_toml,
        } => {
            let suite = import_dataset_file(&file, name.as_deref())?;
            let agentic_n = suite.prompts.iter().filter(|p| p.is_agentic).count();
            println!(
                "Imported dataset '{}' (id='{}'): {} prompt(s) ({} agentic)",
                suite.name,
                suite.id,
                suite.prompts.len(),
                agentic_n
            );
            if save {
                store.save_config("prompt_suite", &suite.id, &suite)?;
                println!(
                    "Saved suite '{}' to SQLite at {}",
                    suite.id,
                    store.db_path().display()
                );
            }
            if let Some(ref out) = out_toml {
                export_suite_toml(&suite, out)?;
                println!("Wrote TOML suite to {}", out.display());
            }
            if !save && out_toml.is_none() {
                println!("(Preview only — pass --save to store in SQLite and/or --out-toml <path>.)");
            }
        }
        Commands::McpServe => {
            let monitor = Arc::new(HardwareMonitor::new());
            let runner = Arc::new(BenchmarkRunner::new(store, monitor, data_dir));
            let backend = Arc::new(RunnerMcpBackend::new(runner, ollama_url));
            run_stdio_mcp_server(backend).await?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn spawn_mock_ollama() -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else { break };
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 16384];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let first = req.lines().next().unwrap_or("");
                    let (ctype, body) = if first.contains("GET /api/tags") {
                        ("application/json", r#"{"models":[{"name":"mock:0.5b","size":123,"details":{"parameter_size":"0.5B","quantization_level":"Q8_0"}}]}"#.to_string())
                    } else if first.contains("POST /api/chat") {
                        let line1 = r#"{"model":"mock:0.5b","message":{"role":"assistant","content":"Hello!"},"done":false}"#;
                        let line2 = r#"{"model":"mock:0.5b","message":{"role":"assistant","content":""},"done":true,"prompt_eval_count":5,"eval_count":2,"prompt_eval_duration":10000000,"eval_duration":20000000,"load_duration":5000000,"total_duration":35000000,"done_reason":"stop"}"#;
                        ("application/x-ndjson", format!("{}\n{}\n", line1, line2))
                    } else if first.contains("POST /api/show") {
                        ("application/json", r#"{"modelfile":"FROM mock"}"#.to_string())
                    } else {
                        ("application/json", "{}".to_string())
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        ctype, body.len(), body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                });
            }
        });
        format!("http://{}", addr)
    }

    #[tokio::test]
    async fn test_cli_subcommands_end_to_end() {
        let tmp = std::env::temp_dir().join(format!(
            "llm_bench_cli_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        let store = BenchmarkStore::open(tmp.join("benchmarks.db")).unwrap();
        let url = spawn_mock_ollama().await;

        // Parse & run Hw, Models, Sync (empty), Runs (empty)
        run_cli_command(Commands::Hw, store.clone(), tmp.clone(), url.clone()).await.unwrap();
        run_cli_command(Commands::Models, store.clone(), tmp.clone(), url.clone()).await.unwrap();
        run_cli_command(Commands::Sync { run_id: None }, store.clone(), tmp.clone(), url.clone()).await.unwrap();
        run_cli_command(Commands::Runs { limit: 10 }, store.clone(), tmp.clone(), url.clone()).await.unwrap();

        // ImportDataset (CSV -> save + out_toml + preview)
        let csv_in = tmp.join("ds.csv");
        std::fs::write(&csv_in, "id,prompt\np1,Say hi\n").unwrap();
        let out_toml = tmp.join("ds.toml");
        run_cli_command(
            Commands::ImportDataset {
                file: csv_in.clone(),
                name: Some("CLI DS".into()),
                save: true,
                out_toml: Some(out_toml.clone()),
            },
            store.clone(),
            tmp.clone(),
            url.clone(),
        )
        .await
        .unwrap();
        assert!(out_toml.is_file());
        run_cli_command(
            Commands::ImportDataset {
                file: out_toml.clone(),
                name: None,
                save: false,
                out_toml: None,
            },
            store.clone(),
            tmp.clone(),
            url.clone(),
        )
        .await
        .unwrap();

        // Run benchmark via CLI against mock Ollama (via Cli::try_parse_from)
        let export_csv = tmp.join("out.csv");
        let export_json = tmp.join("out.json");
        let parsed = Cli::try_parse_from([
            "llm-bench",
            "--data-dir",
            &tmp.to_string_lossy(),
            "--ollama-url",
            &url,
            "run",
            "--name",
            "cli-smoke",
            "--run-id",
            "cli-r1",
            "--engine",
            "ollama",
            "--model",
            "mock:0.5b",
            "--prompt",
            "Hello",
            "--max-tokens",
            "16",
            "--cooldown-ms",
            "0",
            "--export-csv",
            &export_csv.to_string_lossy(),
            "--export-json",
            &export_json.to_string_lossy(),
        ])
        .unwrap();
        run_cli_command(parsed.command.unwrap(), store.clone(), tmp.clone(), url.clone())
            .await
            .unwrap();
        assert!(export_csv.is_file() && export_json.is_file());

        // Runs, Show, Export, ModelPaths, ShowConfig (normal + raw), Sync (specific run_id)
        run_cli_command(Commands::Runs { limit: 10 }, store.clone(), tmp.clone(), url.clone()).await.unwrap();
        run_cli_command(Commands::Show { run_id: "cli-r1".into() }, store.clone(), tmp.clone(), url.clone()).await.unwrap();
        run_cli_command(
            Commands::Export {
                run_id: "cli-r1".into(),
                csv: Some(tmp.join("e2.csv")),
                json: Some(tmp.join("e2.json")),
            },
            store.clone(),
            tmp.clone(),
            url.clone(),
        )
        .await
        .unwrap();
        run_cli_command(Commands::ModelPaths { run_id: Some("cli-r1".into()) }, store.clone(), tmp.clone(), url.clone()).await.unwrap();
        run_cli_command(
            Commands::ShowConfig {
                model: "mock:0.5b".into(),
                engine: Some("ollama".into()),
                run_id: Some("cli-r1".into()),
                raw: false,
            },
            store.clone(),
            tmp.clone(),
            url.clone(),
        )
        .await
        .unwrap();
        run_cli_command(
            Commands::ShowConfig {
                model: "mock".into(),
                engine: None,
                run_id: Some("cli-r1".into()),
                raw: true,
            },
            store.clone(),
            tmp.clone(),
            url.clone(),
        )
        .await
        .unwrap();
        run_cli_command(Commands::Sync { run_id: Some("cli-r1".into()) }, store.clone(), tmp.clone(), url.clone()).await.unwrap();

        // Annotate + Annotations (list + export CSV/JSON) + clear
        let ann_csv = tmp.join("ann.csv");
        let ann_json = tmp.join("ann.json");
        run_cli_command(
            Commands::Annotate {
                run_id: "cli-r1".into(),
                target_key: "run".into(),
                stars: Some(5),
                note: Some("Great".into()),
                tags: Some("keeper".into()),
                kind: Some("run".into()),
            },
            store.clone(),
            tmp.clone(),
            url.clone(),
        )
        .await
        .unwrap();
        run_cli_command(
            Commands::Annotations {
                run_id: "cli-r1".into(),
                min_stars: Some(4),
                export_csv: Some(ann_csv.clone()),
                export_json: Some(ann_json.clone()),
            },
            store.clone(),
            tmp.clone(),
            url.clone(),
        )
        .await
        .unwrap();
        assert!(ann_csv.is_file() && ann_json.is_file());

        // Exercise --prompts-file, --output-layout flat, --gpu-preset default/bad, unknown layout, missing show-config
        let pf_parsed = Cli::try_parse_from([
            "llm-bench", "--data-dir", &tmp.to_string_lossy(), "--ollama-url", &url,
            "run", "--model", "mock:0.5b", "--prompts-file", &out_toml.to_string_lossy(),
            "--output-layout", "flat", "--run-id", "cli-r2", "--cooldown-ms", "0", "--num-ctx", "4096",
        ]).unwrap();
        run_cli_command(pf_parsed.command.unwrap(), store.clone(), tmp.clone(), url.clone()).await.unwrap();
        let bad_layout = Cli::try_parse_from(["llm-bench", "run", "--model", "m", "--output-layout", "nope"]).unwrap();
        assert!(run_cli_command(bad_layout.command.unwrap(), store.clone(), tmp.clone(), url.clone()).await.is_err());
        let bad_preset = Cli::try_parse_from(["llm-bench", "run", "--model", "m", "--gpu-preset", "nope"]).unwrap();
        assert!(run_cli_command(bad_preset.command.unwrap(), store.clone(), tmp.clone(), url.clone()).await.is_err());
        let bad_eng = Cli::try_parse_from(["llm-bench", "run", "--engine", "bogus", "--model", "m"]).unwrap();
        assert!(run_cli_command(bad_eng.command.unwrap(), store.clone(), tmp.clone(), url.clone()).await.is_err());
        let bad_h = Cli::try_parse_from(["llm-bench", "run", "--model", "m", "--harness", "no_such_h"]).unwrap();
        assert!(run_cli_command(bad_h.command.unwrap(), store.clone(), tmp.clone(), url.clone()).await.is_err());
        assert!(run_cli_command(Commands::Show { run_id: "missing-run".into() }, store.clone(), tmp.clone(), url.clone()).await.is_ok());
        assert!(run_cli_command(
            Commands::ShowConfig { model: "no_such_model".into(), engine: None, run_id: Some("cli-r1".into()), raw: false },
            store.clone(), tmp.clone(), url.clone(),
        ).await.is_err());
        let _ = run_cli_command(Commands::ModelPaths { run_id: None }, store.clone(), tmp.clone(), url.clone()).await;

        // Exercise recipes-file, llamacpp/vllm/mlx target builders, and gpu-preset/gpu-config expansion
        // (using an unknown harness so it terminates before spawning external engine processes)
        let recipes_toml = tmp.join("recipes.toml");
        #[derive(serde::Serialize)]
        struct Rf {
            targets: Vec<ModelTarget>,
        }
        let target_toml = toml::to_string(&Rf {
            targets: vec![ModelTarget::ollama("mock:0.5b", "c1")],
        })
        .unwrap();
        std::fs::write(&recipes_toml, target_toml).unwrap();
        for extra_args in [
            vec!["--recipes-file", recipes_toml.to_str().unwrap(), "--gpu-preset", "default", "--gpu-config", "auto"],
            vec!["--gpu-preset", "tuning", "--engine", "llamacpp", "--model", "demo:1b", "--llama-ctk", "q8_0", "--llama-ctv", "q8_0"],
            vec!["--engine", "llamacpp", "--model", "/nonexistent/model.gguf"],
            vec!["--engine", "vllm", "--model", "org/model"],
            vec!["--engine", "mlx", "--model", "mlx-community/model"],
        ] {
            let mut argv = vec!["llm-bench", "run", "--harness", "no_such_h"];
            argv.extend(extra_args);
            let p = Cli::try_parse_from(argv).unwrap();
            let err = run_cli_command(p.command.unwrap(), store.clone(), tmp.clone(), url.clone())
                .await
                .unwrap_err();
            assert!(err.to_string().contains("no_such_h") || err.to_string().contains("harness") || err.to_string().contains("Unknown"), "unexpected err: {}", err);
        }

        // Exercise ShowConfig with missing engine recipe, run_id: None auto-pick, catalog metadata & ambiguity
        let run_meta_dir = tmp.join("runs/cli-meta");
        std::fs::create_dir_all(&run_meta_dir).unwrap();
        std::fs::write(
            run_meta_dir.join("master_progress.json"),
            r#"{"run_id":"cli-meta","total_planned_jobs":0,"jobs":{}}"#,
        )
        .unwrap();
        std::fs::write(
            run_meta_dir.join("reproducibility_master.json"),
            r#"{
                "models": [
                    {
                        "slug": "cat-alpha",
                        "display_name": "Cat Alpha",
                        "source_kind": "local_gguf",
                        "gguf_rel_path": "dir/alpha.gguf",
                        "mmproj_rel_path": "dir/alpha-mm.gguf",
                        "draft_rel_path": "dir/alpha-draft.gguf",
                        "engines": ["llamacpp"],
                        "architecture": "qwen2",
                        "quantization": "Q4_K_M",
                        "ctx_size": 16384,
                        "kv_cache_type": "q8_0",
                        "readme_notes": "Use temp 0.6"
                    },
                    {
                        "slug": "cat-alpha-2",
                        "display_name": "Cat Alpha 2",
                        "source_kind": "ollama_existing",
                        "ollama_tag": "alpha:2",
                        "engines": ["ollama"]
                    }
                ]
            }"#,
        )
        .unwrap();
        run_cli_command(Commands::Sync { run_id: None }, store.clone(), tmp.clone(), url.clone()).await.unwrap();
        run_cli_command(Commands::ModelPaths { run_id: Some("cli-meta".into()) }, store.clone(), tmp.clone(), url.clone()).await.unwrap();
        run_cli_command(
            Commands::ShowConfig {
                model: "cat-alpha".into(),
                engine: None,
                run_id: Some("cli-meta".into()),
                raw: false,
            },
            store.clone(),
            tmp.clone(),
            url.clone(),
        )
        .await
        .unwrap();
        assert!(run_cli_command(
            Commands::ShowConfig {
                model: "cat-".into(),
                engine: None,
                run_id: Some("cli-meta".into()),
                raw: false,
            },
            store.clone(),
            tmp.clone(),
            url.clone(),
        )
        .await
        .is_err());
        let _ = run_cli_command(
            Commands::ShowConfig {
                model: "mock:0.5b".into(),
                engine: None,
                run_id: None,
                raw: false,
            },
            store.clone(),
            tmp.clone(),
            url.clone(),
        )
        .await;
        run_cli_command(
            Commands::ShowConfig {
                model: "mock:0.5b".into(),
                engine: Some("llamacpp".into()),
                run_id: Some("cli-r1".into()),
                raw: false,
            },
            store.clone(),
            tmp.clone(),
            url.clone(),
        )
        .await
        .unwrap();

        run_cli_command(
            Commands::Annotate {
                run_id: "cli-r1".into(),
                target_key: "run".into(),
                stars: Some(0),
                note: Some(String::new()),
                tags: Some(String::new()),
                kind: None,
            },
            store.clone(),
            tmp.clone(),
            url.clone(),
        )
        .await
        .unwrap();
        run_cli_command(
            Commands::Annotations {
                run_id: "cli-r1".into(),
                min_stars: None,
                export_csv: None,
                export_json: None,
            },
            store.clone(),
            tmp.clone(),
            url.clone(),
        )
        .await
        .unwrap();

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
