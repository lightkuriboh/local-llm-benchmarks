use crate::{GpuTelemetryBackend, NullGpuBackend};
use bench_core::GpuSnapshot;
use nvml_wrapper::enum_wrappers::device::{Clock, TemperatureSensor};
use nvml_wrapper::Nvml;
use std::fs;
use std::path::Path;
use std::process::Command;

pub fn create_linux_gpu_backend() -> Box<dyn GpuTelemetryBackend> {
    // 1. Primary: Native NVIDIA NVML via dynamic libnvidia-ml.so.1 (zero shell overhead, multi-GPU!)
    match Nvml::init() {
        Ok(nvml) => {
            if nvml.device_count().unwrap_or(0) > 0 {
                tracing::info!("Initialized Linux NVML GPU telemetry backend");
                return Box::new(NvmlBackend { nvml });
            }
        }
        Err(e) => {
            tracing::debug!("NVML init unavailable ({}), probing fallbacks", e);
        }
    }

    // 2. Fallback: nvidia-smi CSV probe
    if let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=index", "--format=csv,noheader"])
        .output()
    {
        if out.status.success() && !String::from_utf8_lossy(&out.stdout).trim().is_empty() {
            tracing::info!("Initialized Linux nvidia-smi fallback GPU telemetry backend");
            return Box::new(NvidiaSmiBackend);
        }
    }

    // 3. Secondary: AMD ROCm / amdgpu DRM sysfs
    let amd = AmdSysfsBackend;
    if !amd.sample_gpus().is_empty() {
        tracing::info!("Initialized Linux AMD DRM sysfs GPU telemetry backend");
        return Box::new(amd);
    }

    tracing::warn!("No supported Linux GPU telemetry backend found; running CPU/RAM only");
    Box::new(NullGpuBackend)
}

struct NvmlBackend {
    nvml: Nvml,
}

// Nvml in nvml-wrapper holds an FFI libloading handle that is thread-safe for read queries.
unsafe impl Send for NvmlBackend {}
unsafe impl Sync for NvmlBackend {}

impl GpuTelemetryBackend for NvmlBackend {
    fn backend_name(&self) -> &'static str {
        "linux-nvml"
    }

    fn sample_gpus(&self) -> Vec<GpuSnapshot> {
        let count = self.nvml.device_count().unwrap_or(0);
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count {
            let Ok(dev) = self.nvml.device_by_index(i) else {
                continue;
            };
            let name = dev.name().unwrap_or_else(|_| format!("NVIDIA GPU {}", i));
            let mem = dev.memory_info().ok();
            let util = dev.utilization_rates().ok();
            let power_mw = dev.power_usage().ok();
            let temp = dev.temperature(TemperatureSensor::Gpu).ok();
            let gpu_clk = dev.clock_info(Clock::Graphics).ok();
            let mem_clk = dev.clock_info(Clock::Memory).ok();

            out.push(GpuSnapshot {
                index: i,
                name,
                vendor: "NVIDIA".to_string(),
                vram_used_mib: mem
                    .as_ref()
                    .map(|m| (m.used as f64) / (1024.0 * 1024.0))
                    .unwrap_or(0.0),
                vram_total_mib: mem
                    .as_ref()
                    .map(|m| (m.total as f64) / (1024.0 * 1024.0))
                    .unwrap_or(0.0),
                gpu_util_pct: util.as_ref().map(|u| u.gpu as f32).unwrap_or(0.0),
                mem_util_pct: util.as_ref().map(|u| u.memory as f32).unwrap_or(0.0),
                power_watts: power_mw.map(|mw| (mw as f32) / 1000.0),
                temp_celsius: temp.map(|t| t as f32),
                gpu_clock_mhz: gpu_clk,
                mem_clock_mhz: mem_clk,
            });
        }
        out
    }
}

struct NvidiaSmiBackend;

impl GpuTelemetryBackend for NvidiaSmiBackend {
    fn backend_name(&self) -> &'static str {
        "linux-nvidia-smi"
    }

    fn sample_gpus(&self) -> Vec<GpuSnapshot> {
        let Ok(out) = Command::new("nvidia-smi")
            .args([
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw,temperature.gpu,clocks.gr,clocks.mem",
                "--format=csv,noheader,nounits",
            ])
            .output()
        else {
            return Vec::new();
        };
        if !out.status.success() {
            return Vec::new();
        }
        let text = String::from_utf8_lossy(&out.stdout);
        let mut gpus = Vec::new();
        for line in text.lines() {
            let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
            if parts.len() < 10 {
                continue;
            }
            gpus.push(GpuSnapshot {
                index: parts[0].parse().unwrap_or(0),
                name: parts[1].to_string(),
                vendor: "NVIDIA".to_string(),
                vram_used_mib: parts[2].parse().unwrap_or(0.0),
                vram_total_mib: parts[3].parse().unwrap_or(0.0),
                gpu_util_pct: parts[4].parse().unwrap_or(0.0),
                mem_util_pct: parts[5].parse().unwrap_or(0.0),
                power_watts: parts[6].parse().ok(),
                temp_celsius: parts[7].parse().ok(),
                gpu_clock_mhz: parts[8].parse().ok(),
                mem_clock_mhz: parts[9].parse().ok(),
            });
        }
        gpus
    }
}

struct AmdSysfsBackend;

impl GpuTelemetryBackend for AmdSysfsBackend {
    fn backend_name(&self) -> &'static str {
        "linux-amd-sysfs"
    }

    fn sample_gpus(&self) -> Vec<GpuSnapshot> {
        let mut gpus = Vec::new();
        let drm_dir = Path::new("/sys/class/drm");
        let Ok(entries) = fs::read_dir(drm_dir) else {
            return gpus;
        };
        let mut idx = 0_u32;
        for entry in entries.filter_map(|e| e.ok()) {
            let name = entry.file_name().to_string_lossy().to_string();
            if !name.starts_with("card") || name.contains('-') {
                continue;
            }
            let dev = entry.path().join("device");
            let vram_used_p = dev.join("mem_info_vram_used");
            let vram_total_p = dev.join("mem_info_vram_total");
            if !vram_used_p.exists() || !vram_total_p.exists() {
                continue;
            }
            let used: f64 = fs::read_to_string(&vram_used_p)
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .map(|b| (b as f64) / (1024.0 * 1024.0))
                .unwrap_or(0.0);
            let total: f64 = fs::read_to_string(&vram_total_p)
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .map(|b| (b as f64) / (1024.0 * 1024.0))
                .unwrap_or(0.0);
            let util: f32 = fs::read_to_string(dev.join("gpu_busy_percent"))
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(0.0);

            gpus.push(GpuSnapshot {
                index: idx,
                name: format!("AMD GPU ({})", name),
                vendor: "AMD".to_string(),
                vram_used_mib: used,
                vram_total_mib: total,
                gpu_util_pct: util,
                mem_util_pct: 0.0,
                power_watts: None,
                temp_celsius: None,
                gpu_clock_mhz: None,
                mem_clock_mhz: None,
            });
            idx += 1;
        }
        gpus
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_linux_backends_smoke() {
        let backend = create_linux_gpu_backend();
        assert!(!backend.backend_name().is_empty());
        let _ = backend.sample_gpus();

        let smi = NvidiaSmiBackend;
        assert_eq!(smi.backend_name(), "linux-nvidia-smi");
        let _ = smi.sample_gpus();

        let amd = AmdSysfsBackend;
        assert_eq!(amd.backend_name(), "linux-amd-sysfs");
        let _ = amd.sample_gpus();
    }
}

