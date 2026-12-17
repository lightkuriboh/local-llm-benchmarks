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
        let count = match self.nvml.device_count() {
            Ok(c) => c,
            Err(e) => {
                tracing::debug!("NVML device_count failed: {}", e);
                return Vec::new();
            }
        };
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count {
            let dev = match self.nvml.device_by_index(i) {
                Ok(d) => d,
                Err(e) => {
                    tracing::debug!("NVML device_by_index({}) failed: {}", i, e);
                    continue;
                }
            };
            let name = dev.name().unwrap_or_else(|_| format!("NVIDIA GPU {}", i));
            let uuid = dev.uuid().ok();
            let pci_bus_id = dev.pci_info().ok().map(|p| p.bus_id);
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
        let out = match Command::new("nvidia-smi")
            .args([
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw,temperature.gpu,clocks.gr,clocks.mem,uuid,pci.bus_id",
                "--format=csv,noheader,nounits",
            ])
            .output()
        {
            Ok(o) => o,
            Err(e) => {
                tracing::debug!("nvidia-smi invocation failed: {}", e);
                return Vec::new();
            }
        };
        if !out.status.success() {
            tracing::debug!("nvidia-smi exited with status {}", out.status);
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
                uuid: parts.get(10).map(|s| s.to_string()).filter(|s| !s.is_empty()),
                pci_bus_id: parts.get(11).map(|s| s.to_string()).filter(|s| !s.is_empty()),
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
        scan_amd_drm_dir(Path::new("/sys/class/drm"))
    }
}

fn scan_amd_drm_dir(drm_dir: &Path) -> Vec<GpuSnapshot> {
    let mut gpus = Vec::new();
    let Ok(entries) = fs::read_dir(drm_dir) else {
        return gpus;
    };

        // Collect and sort numeric `card<N>` entries deterministically so multi-GPU indices never shuffle
        let mut cards: Vec<(u32, String, std::path::PathBuf)> = entries
            .filter_map(|e| e.ok())
            .filter_map(|entry| {
                let name = entry.file_name().to_string_lossy().to_string();
                let card_num = name.strip_prefix("card")?.parse::<u32>().ok()?;
                Some((card_num, name, entry.path()))
            })
            .collect();
        cards.sort_by_key(|(num, _, _)| *num);

        for (idx, (_, name, card_path)) in cards.into_iter().enumerate() {
            let dev = card_path.join("device");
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

            let (power_watts, temp_celsius) = read_amd_hwmon(&dev);
            let pci_bus_id = fs::read_link(&dev)
                .ok()
                .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string()));

            gpus.push(GpuSnapshot {
                index: idx as u32,
                name: format!("AMD GPU ({})", name),
                vendor: "AMD".to_string(),
                uuid: None,
                pci_bus_id,
                vram_used_mib: used,
                vram_total_mib: total,
                gpu_util_pct: util,
                mem_util_pct: 0.0,
                power_watts,
                temp_celsius,
                gpu_clock_mhz: None,
                mem_clock_mhz: None,
            });
        }
        gpus
}

fn read_amd_hwmon(device_dir: &Path) -> (Option<f32>, Option<f32>) {
    let hwmon_root = device_dir.join("hwmon");
    let Ok(entries) = fs::read_dir(&hwmon_root) else {
        return (None, None);
    };
    let mut power_w = None;
    let mut temp_c = None;
    for entry in entries.filter_map(|e| e.ok()) {
        let p = entry.path();
        if power_w.is_none() {
            // power1_average or power1_input are reported in microwatts
            for fname in ["power1_average", "power1_input"] {
                if let Some(uw) = fs::read_to_string(p.join(fname))
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok())
                {
                    power_w = Some((uw as f32) / 1_000_000.0);
                    break;
                }
            }
        }
        if temp_c.is_none() {
            // temp1_input is reported in millidegrees Celsius
            if let Some(mc) = fs::read_to_string(p.join("temp1_input"))
                .ok()
                .and_then(|s| s.trim().parse::<i64>().ok())
            {
                temp_c = Some((mc as f32) / 1000.0);
            }
        }
    }
    (power_w, temp_c)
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

    #[test]
    fn test_scan_amd_drm_dir_and_hwmon() {
        let tmp = std::env::temp_dir().join(format!(
            "llm_bench_amd_sysfs_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        assert!(scan_amd_drm_dir(&tmp.join("missing")).is_empty());
        assert_eq!(read_amd_hwmon(&tmp.join("missing")), (None, None));

        // card0: power1_average + temp1_input
        let c0_hw = tmp.join("card0/device/hwmon/hwmon0");
        fs::create_dir_all(&c0_hw).unwrap();
        fs::write(tmp.join("card0/device/mem_info_vram_used"), "1073741824\n").unwrap();
        fs::write(tmp.join("card0/device/mem_info_vram_total"), "8589934592\n").unwrap();
        fs::write(tmp.join("card0/device/gpu_busy_percent"), "42\n").unwrap();
        fs::write(c0_hw.join("power1_average"), "125500000\n").unwrap();
        fs::write(c0_hw.join("temp1_input"), "63000\n").unwrap();

        // card1: power1_input fallback, no temp
        let c1_hw = tmp.join("card1/device/hwmon/hwmon1");
        fs::create_dir_all(&c1_hw).unwrap();
        fs::write(tmp.join("card1/device/mem_info_vram_used"), "524288000\n").unwrap();
        fs::write(tmp.join("card1/device/mem_info_vram_total"), "4294967296\n").unwrap();
        fs::write(c1_hw.join("power1_input"), "75000000\n").unwrap();

        // card2: missing VRAM files (skipped); renderD128 ignored
        fs::create_dir_all(tmp.join("card2/device")).unwrap();
        fs::create_dir_all(tmp.join("renderD128")).unwrap();

        let gpus = scan_amd_drm_dir(&tmp);
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].index, 0);
        assert!((gpus[0].vram_used_mib - 1024.0).abs() < 0.01);
        assert!((gpus[0].vram_total_mib - 8192.0).abs() < 0.01);
        assert_eq!(gpus[0].gpu_util_pct, 42.0);
        assert!((gpus[0].power_watts.unwrap() - 125.5).abs() < 0.01);
        assert!((gpus[0].temp_celsius.unwrap() - 63.0).abs() < 0.01);
        assert!((gpus[1].power_watts.unwrap() - 75.0).abs() < 0.01);
        assert_eq!(gpus[1].temp_celsius, None);

        let _ = fs::remove_dir_all(&tmp);
    }
}

