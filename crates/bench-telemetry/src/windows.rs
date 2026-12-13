//! P3 Windows telemetry backend (NVML + planned DXGI/PDH fallback).
//! See docs/PLATFORM_WINDOWS.md for details.

use crate::{GpuTelemetryBackend, NullGpuBackend};
use bench_core::GpuSnapshot;
use nvml_wrapper::enum_wrappers::device::{Clock, TemperatureSensor};
use nvml_wrapper::Nvml;

pub fn create_windows_gpu_backend() -> Box<dyn GpuTelemetryBackend> {
    match Nvml::init() {
        Ok(nvml) => {
            if nvml.device_count().unwrap_or(0) > 0 {
                tracing::info!("Initialized Windows NVML GPU telemetry backend");
                return Box::new(WinNvmlBackend { nvml });
            }
        }
        Err(e) => {
            tracing::debug!("Windows NVML init unavailable ({})", e);
        }
    }
    tracing::warn!("No supported Windows GPU telemetry backend found; running CPU/RAM only");
    Box::new(NullGpuBackend)
}

struct WinNvmlBackend {
    nvml: Nvml,
}

unsafe impl Send for WinNvmlBackend {}
unsafe impl Sync for WinNvmlBackend {}

impl GpuTelemetryBackend for WinNvmlBackend {
    fn backend_name(&self) -> &'static str {
        "windows-nvml"
    }

    fn sample_gpus(&self) -> Vec<GpuSnapshot> {
        let count = self.nvml.device_count().unwrap_or(0);
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count {
            let Ok(dev) = self.nvml.device_by_index(i) else {
                continue;
            };
            let name = dev.name().unwrap_or_else(|_| format!("NVIDIA GPU {}", i));
            let uuid = dev.uuid().ok();
            let pci_bus_id = dev.pci_info().ok().map(|p| p.bus_id);
            let mem = dev.memory_info().ok();
            let util = dev.utilization_rates().ok();
            out.push(GpuSnapshot {
                index: i,
                name,
                vendor: "NVIDIA".to_string(),
                uuid,
                pci_bus_id,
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
                power_watts: dev.power_usage().ok().map(|mw| (mw as f32) / 1000.0),
                temp_celsius: dev
                    .temperature(TemperatureSensor::Gpu)
                    .ok()
                    .map(|t| t as f32),
                gpu_clock_mhz: dev.clock_info(Clock::Graphics).ok(),
                mem_clock_mhz: dev.clock_info(Clock::Memory).ok(),
            });
        }
        out
    }
}
