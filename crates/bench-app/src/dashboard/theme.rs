use bench_core::ModelPathInfo;
use eframe::egui::{self, Color32, FontData, FontDefinitions, FontFamily, Margin, RichText, Rounding, Stroke};
use std::path::Path;

// Refined dark engineering slate palette
pub const BG_CANVAS: Color32 = Color32::from_rgb(15, 18, 24);
pub const BG_SIDEBAR: Color32 = Color32::from_rgb(12, 15, 20);
pub const BG_CARD: Color32 = Color32::from_rgb(22, 26, 35);
pub const BG_CARD_ALT: Color32 = Color32::from_rgb(27, 32, 43);
pub const BG_CODE: Color32 = Color32::from_rgb(11, 13, 18);
pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(44, 51, 66);

pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(232, 236, 244);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(148, 159, 179);

pub const ACCENT_BLUE: Color32 = Color32::from_rgb(79, 156, 249);
pub const ACCENT_CYAN: Color32 = Color32::from_rgb(56, 189, 248);
pub const ACCENT_GREEN: Color32 = Color32::from_rgb(74, 222, 128);
pub const ACCENT_AMBER: Color32 = Color32::from_rgb(251, 191, 36);
pub const ACCENT_RED: Color32 = Color32::from_rgb(248, 113, 113);
pub const ACCENT_PURPLE: Color32 = Color32::from_rgb(192, 132, 252);
pub const ACCENT_SLATE: Color32 = Color32::from_rgb(100, 116, 139);

pub fn apply_dashboard_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.panel_fill = BG_CANVAS;
    visuals.window_fill = BG_CARD;
    visuals.extreme_bg_color = BG_CODE;
    visuals.faint_bg_color = BG_CARD_ALT;
    visuals.window_rounding = Rounding::same(8.0);
    visuals.menu_rounding = Rounding::same(6.0);
    visuals.window_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.noninteractive.bg_fill = BG_CARD;
    visuals.widgets.noninteractive.weak_bg_fill = BG_CARD;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.noninteractive.rounding = Rounding::same(6.0);
    visuals.widgets.inactive.bg_fill = BG_CARD_ALT;
    visuals.widgets.inactive.weak_bg_fill = BG_CARD_ALT;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.inactive.rounding = Rounding::same(6.0);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(38, 46, 62);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(38, 46, 62);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, ACCENT_BLUE);
    visuals.widgets.hovered.rounding = Rounding::same(6.0);
    visuals.widgets.active.bg_fill = Color32::from_rgb(45, 62, 92);
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, ACCENT_CYAN);
    visuals.widgets.active.rounding = Rounding::same(6.0);
    visuals.selection.bg_fill = Color32::from_rgb(37, 99, 235);
    visuals.selection.stroke = Stroke::new(1.0_f32, Color32::WHITE);
    visuals.striped = true;
    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(10.0, 5.0);
    style.spacing.window_margin = Margin::same(10.0);
    ctx.set_style(style);
}

/// Register system Unicode fallback fonts (Noto Sans / DejaVu / Ubuntu / Liberation)
/// so Vietnamese diacritics and symbols render crisply without tofu boxes.
pub fn install_unicode_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();

    let proportional_candidates = [
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "C:\\Windows\\Fonts\\segoeui.ttf",
    ];

    let mono_candidates = [
        "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
        "/usr/share/fonts/noto/NotoSansMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "C:\\Windows\\Fonts\\consola.ttf",
    ];

    if let Some((name, bytes)) = load_first_font(&proportional_candidates) {
        fonts
            .font_data
            .insert(name.clone(), FontData::from_owned(bytes));
        if let Some(fam) = fonts.families.get_mut(&FontFamily::Proportional) {
            fam.push(name);
        }
    }

    if let Some((name, bytes)) = load_first_font(&mono_candidates) {
        fonts
            .font_data
            .insert(name.clone(), FontData::from_owned(bytes));
        if let Some(fam) = fonts.families.get_mut(&FontFamily::Monospace) {
            fam.push(name);
        }
    }

    ctx.set_fonts(fonts);
}

fn load_first_font(candidates: &[&str]) -> Option<(String, Vec<u8>)> {
    for path_str in candidates {
        let p = Path::new(path_str);
        if p.is_file() {
            if let Ok(bytes) = std::fs::read(p) {
                let name = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("system_fallback")
                    .to_string();
                tracing::debug!("Loaded Unicode fallback font: {}", path_str);
                return Some((name, bytes));
            }
        }
    }
    None
}

pub fn card_frame() -> egui::Frame {
    egui::Frame::none()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .rounding(Rounding::same(8.0))
        .inner_margin(Margin::same(12.0))
}

pub fn code_frame() -> egui::Frame {
    egui::Frame::none()
        .fill(BG_CODE)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .rounding(Rounding::same(6.0))
        .inner_margin(Margin::same(8.0))
}

pub fn status_color(status: &str) -> Color32 {
    match status.to_ascii_lowercase().as_str() {
        "succeeded" | "completed" | "ok" | "pass" => ACCENT_GREEN,
        "partial" | "running" | "in_progress" => ACCENT_AMBER,
        "failed" | "error" | "timeout" | "fail" => ACCENT_RED,
        "skipped" | "cancelled" => ACCENT_SLATE,
        _ => TEXT_MUTED,
    }
}

pub fn badge(ui: &mut egui::Ui, text: &str, color: Color32) {
    let fill = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 30);
    egui::Frame::none()
        .fill(fill)
        .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 120)))
        .rounding(Rounding::same(10.0))
        .inner_margin(Margin::symmetric(7.0, 2.0))
        .show(ui, |ui| {
            ui.label(RichText::new(text).small().strong().color(color));
        });
}

pub fn kpi_card(
    ui: &mut egui::Ui,
    label: &str,
    value: &str,
    subtitle: &str,
    accent: Color32,
) {
    card_frame().show(ui, |ui| {
        ui.set_min_width(160.0);
        ui.label(RichText::new(label).small().color(TEXT_MUTED));
        ui.add_space(2.0);
        ui.label(RichText::new(value).size(20.0).strong().color(accent));
        ui.add_space(1.0);
        ui.label(RichText::new(subtitle).small().color(TEXT_MUTED));
    });
}

pub fn tier_label(tier: &str) -> &str {
    match tier {
        "tier1_standard" => "Tier 1 · Standard",
        "tier2_default" => "Tier 2a · Default",
        "tier2_custom" => "Tier 2b · Custom",
        "tier3_ext_default" => "Tier 3a · Ext HDD Default",
        "tier3_ext_custom" => "Tier 3b · Ext HDD Custom",
        "gui_or_cli" => "GUI / CLI Run",
        "unknown" | "" => "Other / Unclassified",
        other => other,
    }
}

pub fn tier_rank(tier: &str) -> usize {
    match tier {
        "tier1_standard" => 0,
        "tier2_default" => 1,
        "tier2_custom" => 2,
        "tier3_ext_default" => 3,
        "tier3_ext_custom" => 4,
        _ => 9,
    }
}

pub fn engine_color(engine: &str) -> Color32 {
    match engine {
        "llamacpp" => ACCENT_CYAN,
        "ollama" => ACCENT_PURPLE,
        _ => ACCENT_BLUE,
    }
}

pub fn fmt_duration(secs: f64) -> String {
    if secs <= 0.0 || !secs.is_finite() {
        return "-".into();
    }
    let total = secs.round() as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{}h {}m", h, m)
    } else if m > 0 {
        format!("{}m {:02}s", m, s)
    } else {
        format!("{:.1}s", secs)
    }
}

pub fn fmt_tps(val: f64) -> String {
    if val > 0.0 && val.is_finite() {
        format!("{:.1}", val)
    } else {
        "-".into()
    }
}

pub fn fmt_ms(val: f64) -> String {
    if val > 0.0 && val.is_finite() {
        if val >= 1000.0 {
            format!("{:.2}s", val / 1000.0)
        } else {
            format!("{:.0} ms", val)
        }
    } else {
        "-".into()
    }
}

pub fn fmt_vram_mib(mib: f64) -> String {
    if mib > 0.0 && mib.is_finite() {
        format!("{:.0} MiB", mib)
    } else {
        "-".into()
    }
}

pub fn fmt_iso_short(ts: &str) -> String {
    if ts.len() >= 19 {
        ts[..19].replace('T', " ")
    } else if ts.is_empty() {
        "-".into()
    } else {
        ts.to_string()
    }
}

pub fn sort_indicator(active: bool, desc: bool) -> &'static str {
    if !active {
        ""
    } else if desc {
        " v"
    } else {
        " ^"
    }
}

pub fn gpu_series_color(idx: usize) -> Color32 {
    const PALETTE: [Color32; 6] = [
        ACCENT_CYAN,
        ACCENT_AMBER,
        ACCENT_GREEN,
        ACCENT_PURPLE,
        ACCENT_RED,
        ACCENT_BLUE,
    ];
    PALETTE[idx % PALETTE.len()]
}

pub fn source_color(info: &ModelPathInfo) -> Color32 {
    if info.is_ollama_only {
        ACCENT_PURPLE
    } else if info.source_kind == "ext_gguf" {
        ACCENT_AMBER
    } else {
        ACCENT_CYAN
    }
}

pub fn model_path_tooltip(info: &ModelPathInfo) -> String {
    let mut out = format!("Model ({}): {}", info.source_label(), info.primary_path);
    if let Some(mm) = info.mmproj_path.as_deref() {
        out.push_str(&format!("\nmmproj: {}", mm));
    }
    if let Some(dr) = info.draft_path.as_deref() {
        out.push_str(&format!("\ndraft: {}", dr));
    }
    out
}

/// Generate a crisp 64x64 RGBA window/taskbar icon matching `assets/icons/llm-bench-dashboard.svg`
/// (pure Rust SDF, zero external image decoding crates).
pub fn app_window_icon() -> egui::IconData {
    const N: u32 = 64;
    let scale = 256.0_f32 / (N as f32);
    let mut rgba = Vec::with_capacity((N * N * 4) as usize);

    let clamp01 = |v: f32| v.clamp(0.0, 1.0);
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let blend = |dst: [f32; 3], src: [f32; 3], a: f32| -> [f32; 3] {
        [
            lerp(dst[0], src[0], a),
            lerp(dst[1], src[1], a),
            lerp(dst[2], src[2], a),
        ]
    };
    let sd_rbox = |px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, r: f32| -> f32 {
        let dx = (px - cx).abs() - hx + r;
        let dy = (py - cy).abs() - hy + r;
        dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0) - r
    };

    let a_start = (172.0_f32 - 128.0).atan2(56.0 - 128.0);
    let a_end = (172.0_f32 - 128.0).atan2(200.0 - 128.0);
    let bolt = [
        (138.0_f32, 70.0_f32),
        (100.0, 126.0),
        (125.0, 126.0),
        (116.0, 162.0),
        (158.0, 108.0),
        (132.0, 108.0),
    ];
    let bars = [
        (86.0, 192.0, 8.0, 12.0, [56.0, 189.0, 248.0]),
        (112.0, 186.0, 8.0, 18.0, [79.0, 156.0, 249.0]),
        (138.0, 180.0, 8.0, 24.0, [74.0, 222.0, 128.0]),
        (164.0, 184.0, 8.0, 20.0, [251.0, 191.0, 36.0]),
    ];

    for y in 0..N {
        let py = (y as f32 + 0.5) * scale;
        for x in 0..N {
            let px = (x as f32 + 0.5) * scale;
            let db = sd_rbox(px, py, 128.0, 128.0, 116.0, 116.0, 52.0);
            let outer_a = clamp01(0.5 - (db - 3.0) / scale);
            if outer_a <= 0.0 {
                rgba.extend_from_slice(&[0, 0, 0, 0]);
                continue;
            }
            let tbg = clamp01((px + py) / 512.0);
            let mut col = [lerp(23.0, 11.0, tbg), lerp(29.0, 15.0, tbg), lerp(41.0, 23.0, tbg)];
            let border_a = clamp01(0.5 - (db.abs() - 3.5) / scale);
            col = blend(col, [51.0, 65.0, 85.0], border_a);

            // Gradient gauge arc
            let dx = px - 128.0;
            let dy = py - 128.0;
            let ang = dy.atan2(dx);
            let da = if ang > a_end && ang < a_start {
                let d1 = (px - (128.0 + 84.0 * a_start.cos())).hypot(py - (128.0 + 84.0 * a_start.sin()));
                let d2 = (px - (128.0 + 84.0 * a_end.cos())).hypot(py - (128.0 + 84.0 * a_end.sin()));
                d1.min(d2) - 8.5
            } else {
                (dx.hypot(dy) - 84.0).abs() - 8.5
            };
            if da < scale {
                let tx = clamp01((px - 44.0) / 168.0);
                let ac = if tx < 0.55 {
                    blend([56.0, 189.0, 248.0], [74.0, 222.0, 128.0], tx / 0.55)
                } else {
                    blend([74.0, 222.0, 128.0], [251.0, 191.0, 36.0], (tx - 0.55) / 0.45)
                };
                col = blend(col, ac, clamp01(0.5 - da / scale));
            }

            // Throughput bars
            for &(cx, cy, hx, hy, bc) in &bars {
                let dr = sd_rbox(px, py, cx, cy, hx, hy, 4.0);
                col = blend(col, bc, clamp01(0.5 - dr / scale));
            }

            // Center lightning bolt
            let mut inside = false;
            let mut d2 = f32::MAX;
            let mut j = bolt.len() - 1;
            for i in 0..bolt.len() {
                let (xi, yi) = bolt[i];
                let (xj, yj) = bolt[j];
                let (ex, ey) = (xj - xi, yj - yi);
                let (wx, wy) = (px - xi, py - yi);
                let t = clamp01((wx * ex + wy * ey) / (ex * ex + ey * ey).max(1e-6));
                let (bx, by) = (wx - ex * t, wy - ey * t);
                d2 = d2.min(bx * bx + by * by);
                if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi) {
                    inside = !inside;
                }
                j = i;
            }
            let dl = if inside { -d2.sqrt() } else { d2.sqrt() };
            if dl < scale {
                let ty = clamp01((py - 70.0) / 92.0);
                let bc = blend([253.0, 230.0, 138.0], [245.0, 158.0, 11.0], ty);
                col = blend(col, bc, clamp01(0.5 - dl / scale));
            }

            rgba.push(col[0].round() as u8);
            rgba.push(col[1].round() as u8);
            rgba.push(col[2].round() as u8);
            rgba.push((outer_a * 255.0).round() as u8);
        }
    }

    egui::IconData {
        rgba,
        width: N,
        height: N,
    }
}

/// Optional native Linux file/folder picker using `zenity` or `kdialog` (no extra crates).
pub fn pick_path_native(title: &str, directory: bool) -> Option<std::path::PathBuf> {
    #[cfg(target_os = "linux")]
    {
        let mut z = std::process::Command::new("zenity");
        z.args(["--file-selection", "--title", title]);
        if directory {
            z.arg("--directory");
        }
        if let Ok(out) = z.output() {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !s.is_empty() {
                    return Some(std::path::PathBuf::from(s));
                }
                return None;
            }
            return None;
        }
        let mut k = std::process::Command::new("kdialog");
        k.args([
            if directory {
                "--getexistingdirectory"
            } else {
                "--getopenfilename"
            },
            ".",
            "--title",
            title,
        ]);
        if let Ok(out) = k.output() {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !s.is_empty() {
                    return Some(std::path::PathBuf::from(s));
                }
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (title, directory);
        None
    }
}

/// Optional native Linux save-file dialog using `zenity` or `kdialog`.
pub fn pick_save_path_native(title: &str, default_name: &str) -> Option<std::path::PathBuf> {
    #[cfg(target_os = "linux")]
    {
        let mut z = std::process::Command::new("zenity");
        z.args([
            "--file-selection",
            "--save",
            "--confirm-overwrite",
            "--title",
            title,
            "--filename",
            default_name,
        ]);
        if let Ok(out) = z.output() {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !s.is_empty() {
                    return Some(std::path::PathBuf::from(s));
                }
            }
            return None;
        }
        let mut k = std::process::Command::new("kdialog");
        k.args(["--getsavefilename", default_name, "--title", title]);
        if let Ok(out) = k.output() {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !s.is_empty() {
                    return Some(std::path::PathBuf::from(s));
                }
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (title, default_name);
        None
    }
}

/// Paint a crisp concave 5-point vector star using 10 fan triangles + closed outline
/// (avoids missing Unicode star glyphs across Linux fonts).
fn paint_star(
    painter: &egui::Painter,
    center: egui::Pos2,
    outer_r: f32,
    filled: bool,
    fill_color: Color32,
    stroke_color: Color32,
) {
    let inner_r = outer_r * 0.42_f32;
    let mut pts = Vec::with_capacity(10);
    for i in 0..10 {
        let angle = -std::f32::consts::FRAC_PI_2 + (i as f32) * (std::f32::consts::PI / 5.0_f32);
        let r = if i % 2 == 0 { outer_r } else { inner_r };
        pts.push(egui::pos2(center.x + r * angle.cos(), center.y + r * angle.sin()));
    }
    if filled {
        for i in 0..10 {
            let next = (i + 1) % 10;
            painter.add(egui::Shape::convex_polygon(
                vec![center, pts[i], pts[next]],
                fill_color,
                Stroke::NONE,
            ));
        }
    }
    painter.add(egui::Shape::closed_line(pts, Stroke::new(1.1_f32, stroke_color)));
}

/// Interactive Lightroom-style 0..=5 vector star rating widget.
/// Clicking the currently selected star (or clicking the optional `0` button) resets the rating to 0.
/// Returns `Some(new_rating)` when changed.
pub fn star_rating_widget(
    ui: &mut egui::Ui,
    current: u8,
    compact: bool,
    show_clear: bool,
) -> Option<u8> {
    let current = current.min(5);
    let mut changed = None;
    let star_size = if compact { 14.0_f32 } else { 20.0_f32 };
    let gap = if compact { 2.0_f32 } else { 4.0_f32 };
    let outer_r = star_size * 0.44_f32;

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        let mut hovered_idx: Option<u8> = None;
        let mut rects_resps = Vec::with_capacity(5);
        for i in 1..=5u8 {
            let (rect, resp) =
                ui.allocate_exact_size(egui::vec2(star_size, star_size), egui::Sense::click());
            if resp.hovered() {
                hovered_idx = Some(i);
            }
            if resp.clicked() {
                changed = Some(if current == i { 0 } else { i });
            }
            rects_resps.push((i, rect, resp));
        }
        let display_val = hovered_idx.unwrap_or(current);
        let painter = ui.painter();
        for (i, rect, resp) in rects_resps {
            let is_filled = i <= display_val;
            let fill = if hovered_idx.is_some() && is_filled {
                Color32::from_rgb(253, 224, 71)
            } else {
                ACCENT_AMBER
            };
            let stroke = if is_filled {
                Color32::from_rgb(217, 119, 6)
            } else {
                Color32::from_rgb(82, 94, 116)
            };
            paint_star(painter, rect.center(), outer_r, is_filled, fill, stroke);
            let tip = if current == i {
                format!("{} / 5 stars (click again to clear)", i)
            } else {
                format!("Rate {} / 5 stars", i)
            };
            resp.on_hover_text(tip);
        }
        if show_clear && current > 0 {
            ui.add_space(2.0_f32);
            if ui
                .add(egui::Button::new(RichText::new("0").small().color(TEXT_MUTED)).small())
                .on_hover_text("Clear star rating")
                .clicked()
            {
                changed = Some(0);
            }
        }
    });
    changed
}

/// Compact read-only 5-star vector strip for tables and list rows.
pub fn star_rating_readonly(ui: &mut egui::Ui, stars: u8) {
    let stars = stars.min(5);
    let star_size = 11.0_f32;
    let gap = 1.5_f32;
    let total_w = star_size * 5.0_f32 + gap * 4.0_f32;
    let (rect, _resp) = ui.allocate_exact_size(egui::vec2(total_w, star_size + 2.0_f32), egui::Sense::hover());
    let painter = ui.painter();
    let outer_r = star_size * 0.44_f32;
    for i in 0..5u8 {
        let cx = rect.left() + (i as f32) * (star_size + gap) + star_size * 0.5_f32;
        let cy = rect.center().y;
        let filled = (i + 1) <= stars;
        let stroke = if filled {
            Color32::from_rgb(217, 119, 6)
        } else {
            Color32::from_rgb(66, 76, 94)
        };
        paint_star(painter, egui::pos2(cx, cy), outer_r, filled, ACCENT_AMBER, stroke);
    }
}

/// Format a `0..=5` rating as ASCII (for CLI output or plain-text tooltips).
#[allow(dead_code)]
pub fn format_stars_ascii(stars: u8) -> String {
    let s = stars.min(5) as usize;
    format!("[{}{}] {}/5", "*".repeat(s), "-".repeat(5 - s), s)
}
