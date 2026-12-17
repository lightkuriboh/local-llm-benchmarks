use anyhow::Result;
use bench_app::dashboard::{launch_dashboard, DashboardConfig};
use bench_core::{resolve_dashboard_data_dir, BenchmarkStore};
use bench_telemetry::HardwareMonitor;
use clap::Parser;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Parser, Debug)]
#[command(
    name = "llm-bench-dashboard",
    version,
    about = "Native Rust desktop dashboard & benchmark runner for local LLMs (SQLite WAL backed; Linux Wayland/X11)"
)]
struct DashboardCli {
    /// Custom data directory (defaults to LLM_BENCH_DATA_DIR, ./benchmark-outputs if present, else XDG data dir)
    #[arg(long)]
    data_dir: Option<PathBuf>,

    /// Initial benchmark run ID to display
    #[arg(long)]
    run_id: Option<String>,

    /// Ollama server base URL (used for model discovery and Ollama runs in Run Setup)
    #[arg(long, default_value = "http://127.0.0.1:11434")]
    ollama_url: String,

    /// Auto-refresh interval in seconds when watching disk artifacts
    #[arg(long, default_value_t = 5)]
    refresh_secs: u64,

    /// Exit cleanly after rendering N frames (for automated smoke testing)
    #[arg(long, hide = true)]
    exit_after_frames: Option<u32>,

    /// Tracing log filter (e.g. "debug", "info", "warn", or RUST_LOG syntax)
    #[arg(long)]
    log_level: Option<String>,
}

fn main() -> Result<()> {
    let cli = DashboardCli::parse();

    let env_filter = if let Some(level) = cli.log_level.as_deref() {
        tracing_subscriber::EnvFilter::new(level)
    } else {
        tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| "info,wgpu=warn,eframe=warn".into())
    };
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(env_filter)
        .init();

    let data_dir = resolve_dashboard_data_dir(cli.data_dir.as_deref());
    std::fs::create_dir_all(&data_dir)?;
    let store = BenchmarkStore::open(data_dir.join("benchmarks.db"))?;
    let monitor = Arc::new(HardwareMonitor::new());
    let rt = Arc::new(tokio::runtime::Runtime::new()?);

    launch_dashboard(
        rt,
        store,
        monitor,
        DashboardConfig {
            data_dir,
            ollama_url: cli.ollama_url,
            initial_run_id: cli.run_id,
            refresh_secs: cli.refresh_secs.max(1),
            exit_after_frames: cli.exit_after_frames,
        },
    )
}
