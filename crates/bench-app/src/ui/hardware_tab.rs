use crate::ui::BenchDesktopApp;
use eframe::egui;
use egui_plot::{Legend, Line, Plot, PlotPoints};

pub fn show(app: &mut BenchDesktopApp, ui: &mut egui::Ui) {
    ui.heading(format!(
        "Live Hardware Telemetry Monitor ({})",
        app.env_snapshot.telemetry_backend
    ));
    ui.label(
        egui::RichText::new(format!(
            "OS: {} {} ({}) | CPU: {} ({} threads) | RAM: {:.1} GiB",
            app.env_snapshot.os_name,
            app.env_snapshot.os_version,
            app.env_snapshot.arch,
            app.env_snapshot.cpu_brand,
            app.env_snapshot.cpu_cores_logical,
            app.env_snapshot.ram_total_mib / 1024.0
        ))
        .small()
        .weak(),
    );
    ui.add_space(8.0);

    if let Some(latest) = app.live_hw_history.back() {
        // Host CPU & RAM card
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.strong("Host System");
            ui.horizontal(|ui| {
                ui.label(format!("CPU Util: {:.1}%", latest.cpu_util_pct));
                ui.add(
                    egui::ProgressBar::new((latest.cpu_util_pct / 100.0).clamp(0.0, 1.0))
                        .desired_width(180.0),
                );
                ui.separator();
                let ram_frac = if latest.ram_total_mib > 0.0 {
                    (latest.ram_used_mib / latest.ram_total_mib) as f32
                } else {
                    0.0
                };
                ui.label(format!(
                    "RAM: {:.1} / {:.1} GiB (Swap: {:.0} MiB)",
                    latest.ram_used_mib / 1024.0,
                    latest.ram_total_mib / 1024.0,
                    latest.swap_used_mib
                ));
                ui.add(egui::ProgressBar::new(ram_frac.clamp(0.0, 1.0)).desired_width(180.0));
            });
        });

        ui.add_space(6.0);

        // Multi-GPU cards
        for gpu in &latest.gpus {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.strong(format!("GPU {}: {} ({})", gpu.index, gpu.name, gpu.vendor));
                    ui.separator();
                    if let Some(w) = gpu.power_watts {
                        ui.label(format!("⚡ {:.1} W", w));
                    }
                    if let Some(t) = gpu.temp_celsius {
                        ui.label(format!("🌡 {:.0} °C", t));
                    }
                    if let Some(c) = gpu.gpu_clock_mhz {
                        ui.label(format!("⏱ {} MHz", c));
                    }
                });
                ui.horizontal(|ui| {
                    let vram_frac = if gpu.vram_total_mib > 0.0 {
                        (gpu.vram_used_mib / gpu.vram_total_mib) as f32
                    } else {
                        0.0
                    };
                    ui.label(format!(
                        "VRAM: {:.0} / {:.0} MiB ({:.0}%)",
                        gpu.vram_used_mib,
                        gpu.vram_total_mib,
                        vram_frac * 100.0
                    ));
                    ui.add(egui::ProgressBar::new(vram_frac.clamp(0.0, 1.0)).desired_width(180.0));
                    ui.separator();
                    ui.label(format!("SM Util: {:.0}%", gpu.gpu_util_pct));
                    ui.add(
                        egui::ProgressBar::new((gpu.gpu_util_pct / 100.0).clamp(0.0, 1.0))
                            .desired_width(120.0),
                    );
                    ui.separator();
                    ui.label(format!("Mem Ctrl: {:.0}%", gpu.mem_util_pct));
                    ui.add(
                        egui::ProgressBar::new((gpu.mem_util_pct / 100.0).clamp(0.0, 1.0))
                            .desired_width(120.0),
                    );
                });
            });
        }
    }

    // Live scrolling plot (last 120 seconds)
    ui.add_space(10.0);
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.strong("Real-Time Multi-GPU & CPU Telemetry (Last 120s)");
        let cpu_pts: PlotPoints = app
            .live_hw_history
            .iter()
            .enumerate()
            .map(|(i, s)| [i as f64, s.cpu_util_pct as f64])
            .collect();
        let has_power_data = app
            .live_hw_history
            .iter()
            .any(|s| s.gpus.iter().any(|g| g.power_watts.is_some()));
        let total_power_pts: PlotPoints = if has_power_data {
            app.live_hw_history
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    let w: f64 = s
                        .gpus
                        .iter()
                        .filter_map(|g| g.power_watts.map(|v| v as f64))
                        .sum();
                    [i as f64, w]
                })
                .collect()
        } else {
            PlotPoints::default()
        };
        let total_vram_gb_pts: PlotPoints = app
            .live_hw_history
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let v: f64 = s.gpus.iter().map(|g| g.vram_used_mib).sum();
                [i as f64, v / 1024.0]
            })
            .collect();

        Plot::new("live_hw_plot")
            .height(280.0)
            .legend(Legend::default())
            .x_axis_label("Samples (1 Hz)")
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new(cpu_pts)
                        .name("Host CPU (%)")
                        .color(egui::Color32::from_rgb(171, 71, 188)),
                );
                if has_power_data {
                    plot_ui.line(
                        Line::new(total_power_pts)
                            .name("Total GPU Power (W)")
                            .color(egui::Color32::from_rgb(255, 167, 38)),
                    );
                }
                plot_ui.line(
                    Line::new(total_vram_gb_pts)
                        .name("Total GPU VRAM (GiB)")
                        .color(egui::Color32::from_rgb(66, 165, 245)),
                );
            });
    });
}
