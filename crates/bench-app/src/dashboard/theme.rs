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
