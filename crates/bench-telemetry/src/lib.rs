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
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use sysinfo::System;
use tokio::sync::watch;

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
        let mut sys = System::new_all();
        sys.refresh_all();
        let gpu_backend = create_platform_gpu_backend();
        Self {
            sys: Mutex::new(sys),
            gpu_backend,
        }
    }

    pub fn backend_name(&self) -> &'static str {
        self.gpu_backend.backend_name()
    }

    pub fn sample(&self, elapsed_ms: f64) -> TelemetrySample {
        let (cpu_util_pct, ram_used_mib, ram_total_mib, swap_used_mib) = {
            let mut sys = self.sys.lock().unwrap();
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
            let mut sys = self.sys.lock().unwrap();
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
    pub fn start_trial_recorder(
        self: &Arc<Self>,
        interval_ms: u64,
    ) -> TrialTelemetryHandle {
        let baseline = self.sample(0.0);
        let samples = Arc::new(Mutex::new(vec![baseline.clone()]));
        let (stop_tx, mut stop_rx) = watch::channel(false);

        let monitor = Arc::clone(self);
        let samples_bg = Arc::clone(&samples);
        let start = Instant::now();
        let period = Duration::from_millis(interval_ms.max(100));

        let task = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(period);
            ticker.tick().await; // consume immediate first tick (baseline already taken)
            loop {
                tokio::select! {
                    _ = stop_rx.changed() => {
                        if *stop_rx.borrow() {
                            break;
                        }
                    }
                    _ = ticker.tick() => {
                        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                        let mon = Arc::clone(&monitor);
                        if let Ok(sample) = tokio::task::spawn_blocking(move || mon.sample(elapsed)).await {
                            samples_bg.lock().unwrap().push(sample);
                        }
                    }
                }
            }
        });

        TrialTelemetryHandle {
            monitor: Arc::clone(self),
            start,
            baseline,
            samples,
            stop_tx,
            task,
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
    start: Instant,
    baseline: TelemetrySample,
    samples: Arc<Mutex<Vec<TelemetrySample>>>,
    stop_tx: watch::Sender<bool>,
    task: tokio::task::JoinHandle<()>,
}

impl TrialTelemetryHandle {
    pub async fn stop(self) -> (Vec<TelemetrySample>, TelemetrySummary) {
        let _ = self.stop_tx.send(true);
        let _ = self.task.await;
        // Capture a final closing sample so short trials always have >= 2 samples for energy integration
        let final_elapsed = self.start.elapsed().as_secs_f64() * 1000.0;
        let mon = self.monitor;
        if let Ok(final_sample) =
            tokio::task::spawn_blocking(move || mon.sample(final_elapsed)).await
        {
            self.samples.lock().unwrap().push(final_sample);
        }
        let samples = self.samples.lock().unwrap().clone();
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

#[cfg(test)]
mod tests {
    use super::*;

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

        let handle = mon.start_trial_recorder(100);
        tokio::time::sleep(Duration::from_millis(260)).await;
        let (samples, summary) = handle.stop().await;
        assert!(samples.len() >= 2);
        assert_eq!(summary.sample_count, samples.len());

        let null = NullGpuBackend;
        assert_eq!(null.backend_name(), "none");
        assert!(null.sample_gpus().is_empty());
    }
}

