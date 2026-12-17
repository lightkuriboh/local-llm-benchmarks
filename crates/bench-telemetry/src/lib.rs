#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "windows")]
mod windows;

use bench_core::{
    summarize_telemetry, GpuSnapshot, HardwareEnvironment, TelemetrySample, TelemetrySummary,
};
use chrono::Utc;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};
use sysinfo::{CpuRefreshKind, MemoryRefreshKind, RefreshKind, System};
use tokio::sync::watch;

fn new_lightweight_system() -> System {
    System::new_with_specifics(
        RefreshKind::new()
            .with_cpu(CpuRefreshKind::everything())
            .with_memory(MemoryRefreshKind::everything()),
    )
}

fn lock_recover<'a, T>(m: &'a Mutex<T>, label: &str) -> MutexGuard<'a, T> {
    m.lock().unwrap_or_else(|e| {
        tracing::warn!("Telemetry mutex '{}' was poisoned; recovering inner state", label);
        e.into_inner()
    })
}

pub trait GpuTelemetryBackend: Send + Sync {
    fn backend_name(&self) -> &'static str;
    fn sample_gpus(&self) -> Vec<GpuSnapshot>;
}

pub struct HardwareMonitor {
    sys: Mutex<System>,
    gpu_backend: Box<dyn GpuTelemetryBackend>,
}

impl HardwareMonitor {
    pub fn new() -> Self {
        let sys = new_lightweight_system();
        let gpu_backend = create_platform_gpu_backend();
        Self {
            sys: Mutex::new(sys),
            gpu_backend,
        }
    }

    pub fn backend_name(&self) -> &'static str {
        self.gpu_backend.backend_name()
    }

    pub fn query_gpu_power_limits(&self) -> Vec<GpuPowerLimits> {
        query_gpu_power_limits()
    }

    fn sample_with_sys(&self, sys: &mut System, elapsed_ms: f64) -> TelemetrySample {
        sys.refresh_cpu_usage();
        sys.refresh_memory();
        let cpu_util_pct = sys.global_cpu_usage();
        let ram_used_mib = (sys.used_memory() as f64) / (1024.0 * 1024.0);
        let ram_total_mib = (sys.total_memory() as f64) / (1024.0 * 1024.0);
        let swap_used_mib = (sys.used_swap() as f64) / (1024.0 * 1024.0);
        let gpus = self.gpu_backend.sample_gpus();

        TelemetrySample {
            timestamp_ms: Utc::now().timestamp_millis(),
            elapsed_ms,
            cpu_util_pct,
            ram_used_mib,
            ram_total_mib,
            swap_used_mib,
            gpus,
        }
    }

    pub fn sample(&self, elapsed_ms: f64) -> TelemetrySample {
        let (cpu_util_pct, ram_used_mib, ram_total_mib, swap_used_mib) = {
            let mut sys = lock_recover(&self.sys, "HardwareMonitor::sys");
            sys.refresh_cpu_usage();
            sys.refresh_memory();
            let cpu = sys.global_cpu_usage();
            let ram_used = (sys.used_memory() as f64) / (1024.0 * 1024.0);
            let ram_total = (sys.total_memory() as f64) / (1024.0 * 1024.0);
            let swap_used = (sys.used_swap() as f64) / (1024.0 * 1024.0);
            (cpu, ram_used, ram_total, swap_used)
        };

        let gpus = self.gpu_backend.sample_gpus();

        TelemetrySample {
            timestamp_ms: Utc::now().timestamp_millis(),
            elapsed_ms,
            cpu_util_pct,
            ram_used_mib,
            ram_total_mib,
            swap_used_mib,
            gpus,
        }
    }

    pub fn environment_snapshot(&self) -> HardwareEnvironment {
        let (cpu_brand, cpu_cores_logical, ram_total_mib) = {
            let mut sys = lock_recover(&self.sys, "HardwareMonitor::sys");
            sys.refresh_cpu_all();
            sys.refresh_memory();
            let brand = sys
                .cpus()
                .first()
                .map(|c| c.brand().trim().to_string())
                .unwrap_or_else(|| "Unknown CPU".to_string());
            let cores = sys.cpus().len();
            let ram = (sys.total_memory() as f64) / (1024.0 * 1024.0);
            (brand, cores, ram)
        };

        HardwareEnvironment {
            os_name: System::name().unwrap_or_else(|| std::env::consts::OS.to_string()),
            os_version: System::long_os_version().unwrap_or_else(|| "unknown".to_string()),
            kernel_version: System::kernel_version().unwrap_or_else(|| "unknown".to_string()),
            arch: std::env::consts::ARCH.to_string(),
            cpu_brand,
            cpu_cores_logical,
            ram_total_mib,
            gpus: self.gpu_backend.sample_gpus(),
            telemetry_backend: self.gpu_backend.backend_name().to_string(),
        }
    }

    /// Start async periodic sampling for the duration of a benchmark trial.
    /// Uses a dedicated lightweight `sysinfo::System` instance so concurrent GUI polling
    /// cannot disturb per-trial CPU utilization deltas.
    pub async fn start_trial_recorder(
        self: &Arc<Self>,
        interval_ms: u64,
    ) -> TrialTelemetryHandle {
        let trial_sys = Arc::new(Mutex::new(new_lightweight_system()));
        let mon_init = Arc::clone(self);
        let sys_init = Arc::clone(&trial_sys);
        let baseline = tokio::task::spawn_blocking(move || {
            let mut sys = lock_recover(&sys_init, "TrialTelemetry::sys");
            mon_init.sample_with_sys(&mut sys, 0.0)
        })
        .await
        .unwrap_or_else(|e| {
            tracing::warn!("Baseline telemetry spawn_blocking failed: {}", e);
            self.sample(0.0)
        });

        let samples = Arc::new(Mutex::new(vec![baseline.clone()]));
        let (stop_tx, mut stop_rx) = watch::channel(false);

        let monitor = Arc::clone(self);
        let samples_bg = Arc::clone(&samples);
        let sys_bg = Arc::clone(&trial_sys);
        let start = Instant::now();
        let period = Duration::from_millis(interval_ms.max(100));

        let task = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(period);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            ticker.tick().await; // consume immediate first tick (baseline already taken)
            loop {
                tokio::select! {
                    res = stop_rx.changed() => {
                        // Exit cleanly on BOTH explicit stop signal AND sender drop (prevents 100% CPU hot-loop)
                        if res.is_err() || *stop_rx.borrow() {
                            break;
                        }
                    }
                    _ = ticker.tick() => {
                        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                        let mon = Arc::clone(&monitor);
                        let sys_ref = Arc::clone(&sys_bg);
                        match tokio::task::spawn_blocking(move || {
                            let mut sys = lock_recover(&sys_ref, "TrialTelemetry::sys");
                            mon.sample_with_sys(&mut sys, elapsed)
                        }).await {
                            Ok(sample) => {
                                lock_recover(&samples_bg, "TrialTelemetry::samples").push(sample);
                            }
                            Err(e) => {
                                tracing::warn!("Periodic telemetry sample task failed: {}", e);
                            }
                        }
                    }
                }
            }
        });

        TrialTelemetryHandle {
            monitor: Arc::clone(self),
            trial_sys,
            start,
            baseline,
            samples,
            stop_tx,
            task: Some(task),
        }
    }
}

impl Default for HardwareMonitor {
    fn default() -> Self {
        Self::new()
    }
}

pub struct TrialTelemetryHandle {
    monitor: Arc<HardwareMonitor>,
    trial_sys: Arc<Mutex<System>>,
    start: Instant,
    baseline: TelemetrySample,
    samples: Arc<Mutex<Vec<TelemetrySample>>>,
    stop_tx: watch::Sender<bool>,
    task: Option<tokio::task::JoinHandle<()>>,
}

impl Drop for TrialTelemetryHandle {
    fn drop(&mut self) {
        let _ = self.stop_tx.send(true);
    }
}

impl TrialTelemetryHandle {
    pub async fn stop(mut self) -> (Vec<TelemetrySample>, TelemetrySummary) {
        let _ = self.stop_tx.send(true);
        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
        // Capture a final closing sample so short trials always have >= 2 samples for energy integration
        let final_elapsed = self.start.elapsed().as_secs_f64() * 1000.0;
        let mon = Arc::clone(&self.monitor);
        let sys_ref = Arc::clone(&self.trial_sys);
        match tokio::task::spawn_blocking(move || {
            let mut sys = lock_recover(&sys_ref, "TrialTelemetry::sys");
            mon.sample_with_sys(&mut sys, final_elapsed)
        })
        .await
        {
            Ok(final_sample) => {
                lock_recover(&self.samples, "TrialTelemetry::samples").push(final_sample);
            }
            Err(e) => {
                tracing::warn!("Final telemetry sample task failed: {}", e);
            }
        }
        let samples = std::mem::take(&mut *lock_recover(&self.samples, "TrialTelemetry::samples"));
        let summary = summarize_telemetry(&samples, Some(&self.baseline));
        (samples, summary)
    }
}

fn create_platform_gpu_backend() -> Box<dyn GpuTelemetryBackend> {
    #[cfg(target_os = "linux")]
    {
        linux::create_linux_gpu_backend()
    }
    #[cfg(target_os = "macos")]
    {
        macos::create_macos_gpu_backend()
    }
    #[cfg(target_os = "windows")]
    {
        windows::create_windows_gpu_backend()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        Box::new(NullGpuBackend)
    }
}

#[allow(dead_code)]
pub(crate) struct NullGpuBackend;

impl GpuTelemetryBackend for NullGpuBackend {
    fn backend_name(&self) -> &'static str {
        "none"
    }
    fn sample_gpus(&self) -> Vec<GpuSnapshot> {
        Vec::new()
    }
}

/// Power limit metadata queried for a single GPU (Watts).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuPowerLimits {
    pub index: u32,
    pub name: String,
    pub current_limit_w: Option<f32>,
    pub default_limit_w: Option<f32>,
    pub min_limit_w: Option<f32>,
    pub max_limit_w: Option<f32>,
    pub persistence_mode: Option<bool>,
    pub supported: bool,
}

impl GpuPowerLimits {
    pub fn sudo_command(&self, watts: u32) -> String {
        format!("sudo nvidia-smi -i {} -pl {}", self.index, watts)
    }
}

/// Parse `nvidia-smi --query-gpu=index,name,power.limit,power.default_limit,power.min_limit,power.max_limit,persistence_mode --format=csv,noheader,nounits`.
pub fn parse_nvidia_smi_power_limits_csv(csv: &str) -> Vec<GpuPowerLimits> {
    let mut out = Vec::new();
    for line in csv.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if parts.len() < 6 {
            continue;
        }
        let Ok(index) = parts[0].parse::<u32>() else {
            continue;
        };
        let parse_opt_f32 = |s: &str| -> Option<f32> {
            let cleaned = s.trim().trim_end_matches('W').trim();
            if cleaned.is_empty() || cleaned.eq_ignore_ascii_case("[N/A]") || cleaned.eq_ignore_ascii_case("N/A") {
                None
            } else {
                cleaned.parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0)
            }
        };
        let current_limit_w = parse_opt_f32(parts[2]);
        let default_limit_w = parse_opt_f32(parts[3]);
        let min_limit_w = parse_opt_f32(parts[4]);
        let max_limit_w = parse_opt_f32(parts[5]);
        let persistence_mode = parts.get(6).and_then(|s| match s.to_ascii_lowercase().as_str() {
            "enabled" => Some(true),
            "disabled" => Some(false),
            _ => None,
        });
        let supported = current_limit_w.is_some()
            && min_limit_w.is_some()
            && max_limit_w.is_some();
        out.push(GpuPowerLimits {
            index,
            name: parts[1].to_string(),
            current_limit_w,
            default_limit_w,
            min_limit_w,
            max_limit_w,
            persistence_mode,
            supported,
        });
    }
    out
}

/// Validate a requested wattage against a GPU's reported adjustable limits.
pub fn validate_power_limit_watts(limit: &GpuPowerLimits, watts: u32) -> anyhow::Result<()> {
    if !limit.supported {
        return Err(anyhow::anyhow!(
            "GPU {} ({}) does not allow runtime power-limit adjustment (firmware-locked / [N/A]).",
            limit.index,
            limit.name
        ));
    }
    let min_w = limit.min_limit_w.unwrap_or(1.0).ceil() as u32;
    let max_w = limit.max_limit_w.unwrap_or(1000.0).floor() as u32;
    if watts < min_w || watts > max_w {
        return Err(anyhow::anyhow!(
            "Requested {} W for GPU {} ({}) is outside allowed range {}–{} W.",
            watts,
            limit.index,
            limit.name,
            min_w,
            max_w
        ));
    }
    Ok(())
}

/// Query adjustable power limits for all NVIDIA GPUs on Linux via `nvidia-smi`.
pub fn query_gpu_power_limits() -> Vec<GpuPowerLimits> {
    #[cfg(target_os = "linux")]
    {
        let out = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=index,name,power.limit,power.default_limit,power.min_limit,power.max_limit,persistence_mode",
                "--format=csv,noheader,nounits",
            ])
            .output();
        if let Ok(o) = out {
            if o.status.success() {
                return parse_nvidia_smi_power_limits_csv(&String::from_utf8_lossy(&o.stdout));
            }
        }
        Vec::new()
    }
    #[cfg(not(target_os = "linux"))]
    {
        Vec::new()
    }
}

/// Apply a GPU power limit (in Watts) after validating bounds against the GPU's reported range.
/// On Linux, runs `nvidia-smi -i <idx> -pl <watts>` directly when root, or via `pkexec` (PolicyKit prompt).
pub fn set_gpu_power_limit(gpu_index: u32, watts: u32) -> anyhow::Result<String> {
    let limits = query_gpu_power_limits();
    let target = limits
        .iter()
        .find(|g| g.index == gpu_index)
        .ok_or_else(|| anyhow::anyhow!("GPU {} not found via nvidia-smi.", gpu_index))?;
    validate_power_limit_watts(target, watts)?;

    #[cfg(target_os = "linux")]
    {
        let idx_s = gpu_index.to_string();
        let w_s = watts.to_string();
        let is_root = unsafe { libc::geteuid() } == 0;
        let output = if is_root {
            std::process::Command::new("nvidia-smi")
                .args(["-i", &idx_s, "-pl", &w_s])
                .output()
        } else {
            std::process::Command::new("pkexec")
                .args(["nvidia-smi", "-i", &idx_s, "-pl", &w_s])
                .output()
        };
        match output {
            Ok(o) if o.status.success() => {
                let msg = String::from_utf8_lossy(&o.stdout).trim().to_string();
                if msg.is_empty() {
                    Ok(format!("Power limit for GPU {} set to {} W.", gpu_index, watts))
                } else {
                    Ok(msg)
                }
            }
            Ok(o) => {
                let err = String::from_utf8_lossy(&o.stderr).trim().to_string();
                let out = String::from_utf8_lossy(&o.stdout).trim().to_string();
                let detail = if !err.is_empty() { err } else { out };
                Err(anyhow::anyhow!(
                    "Failed setting GPU {} to {} W ({}). Fallback: {}",
                    gpu_index,
                    watts,
                    if detail.is_empty() { format!("exit {:?}", o.status.code()) } else { detail },
                    target.sudo_command(watts)
                ))
            }
            Err(e) => Err(anyhow::anyhow!(
                "Could not invoke privilege helper / nvidia-smi ({}). Run manually: {}",
                e,
                target.sudo_command(watts)
            )),
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err(anyhow::anyhow!(
            "Runtime GPU power-limit adjustment is currently only supported on Linux. Run: {}",
            target.sudo_command(watts)
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_nvidia_smi_power_limits_and_validation() {
        let csv = "\
0, NVIDIA GeForce RTX 3080 Ti Laptop GPU, [N/A], 80.00, 1.00, 100.00, Disabled
1, NVIDIA GeForce RTX 3090, 250.00, 350.00, 100.00, 400.00, Enabled
";
        let limits = parse_nvidia_smi_power_limits_csv(csv);
        assert_eq!(limits.len(), 2);

        assert!(!limits[0].supported);
        assert_eq!(limits[0].current_limit_w, None);
        assert_eq!(limits[0].persistence_mode, Some(false));
        assert!(validate_power_limit_watts(&limits[0], 60).is_err());

        assert!(limits[1].supported);
        assert_eq!(limits[1].current_limit_w, Some(250.0));
        assert_eq!(limits[1].default_limit_w, Some(350.0));
        assert_eq!(limits[1].min_limit_w, Some(100.0));
        assert_eq!(limits[1].max_limit_w, Some(400.0));
        assert_eq!(limits[1].persistence_mode, Some(true));
        assert!(validate_power_limit_watts(&limits[1], 250).is_ok());
        assert!(validate_power_limit_watts(&limits[1], 100).is_ok());
        assert!(validate_power_limit_watts(&limits[1], 400).is_ok());
        assert!(validate_power_limit_watts(&limits[1], 99).is_err());
        assert!(validate_power_limit_watts(&limits[1], 401).is_err());
        assert_eq!(limits[1].sudo_command(250), "sudo nvidia-smi -i 1 -pl 250");
        assert!(set_gpu_power_limit(999, 100).is_err());
    }

    #[tokio::test]
    async fn test_hardware_monitor_and_trial_recorder() {
        let mon = Arc::new(HardwareMonitor::default());
        assert!(!mon.backend_name().is_empty());

        let env = mon.environment_snapshot();
        assert!(env.cpu_cores_logical >= 1);
        assert!(env.ram_total_mib > 0.0);

        let sample = mon.sample(12.5);
        assert_eq!(sample.elapsed_ms, 12.5);
        assert!(sample.ram_total_mib > 0.0);

        let handle = mon.start_trial_recorder(100).await;
        tokio::time::sleep(Duration::from_millis(260)).await;
        let (samples, summary) = handle.stop().await;
        assert!(samples.len() >= 2);
        assert_eq!(summary.sample_count, samples.len());

        let null = NullGpuBackend;
        assert_eq!(null.backend_name(), "none");
        assert!(null.sample_gpus().is_empty());
    }

    #[tokio::test]
    async fn test_trial_telemetry_handle_drop_terminates_task() {
        let mon = Arc::new(HardwareMonitor::default());
        let mut handle = mon.start_trial_recorder(100).await;
        let bg_task = handle.task.take().expect("background task should exist");
        // Drop handle WITHOUT calling .stop() — background task must exit cleanly, not spin!
        drop(handle);
        let finished = tokio::time::timeout(Duration::from_secs(2), bg_task).await;
        assert!(finished.is_ok(), "Telemetry background task did not exit after handle drop");
    }
}

