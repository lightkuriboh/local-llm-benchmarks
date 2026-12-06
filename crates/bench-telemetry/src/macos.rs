//! P1 macOS telemetry backend stub.
//! See docs/PLATFORM_MACOS.md for Apple Silicon Unified Memory + IOReport implementation plan.

use crate::GpuTelemetryBackend;
use bench_core::GpuSnapshot;

pub fn create_macos_gpu_backend() -> Box<dyn GpuTelemetryBackend> {
    Box::new(MacOsPlannedBackend)
}

struct MacOsPlannedBackend;

impl GpuTelemetryBackend for MacOsPlannedBackend {
    fn backend_name(&self) -> &'static str {
        "macos-planned-ioreport"
    }

    fn sample_gpus(&self) -> Vec<GpuSnapshot> {
        Vec::new()
    }
}
