use crate::dashboard::theme::{
    self, ACCENT_AMBER, ACCENT_CYAN, ACCENT_GREEN, ACCENT_PURPLE, ACCENT_RED, TEXT_MUTED,
};
use crate::dashboard::DashboardApp;
use bench_core::{DashboardRunData, SuiteJobRecord};
use eframe::egui::{self, RichText};
use egui_extras::{Column, TableBuilder};
use egui_plot::{Bar, BarChart, Legend, Plot};
use std::collections::{BTreeMap, HashMap};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CompareMode {
    #[default]
    DefaultVsCustom,
    LlamaCppVsOllama,
}

#[derive(Debug, Clone)]
pub struct ComparisonPair {
    pub label: String,
    pub path_hint: String,
    pub decode_a: f64,
    pub decode_b: f64,
    pub vram_a: f64,
    pub vram_b: f64,
    pub if_a: Option<(u32, u32)>,
    pub if_b: Option<(u32, u32)>,
    pub coding_ok_a: usize,
    pub coding_ok_b: usize,
}

impl ComparisonPair {
    pub fn decode_delta_pct(&self) -> Option<f64> {
        if self.decode_a > 0.0 && self.decode_b > 0.0 {
            Some(((self.decode_b - self.decode_a) / self.decode_a) * 100.0)
        } else {
            None
        }
    }

    pub fn vram_delta_mib(&self) -> Option<f64> {
        if self.vram_a > 0.0 && self.vram_b > 0.0 {
            Some(self.vram_b - self.vram_a)
        } else {
            None
        }
    }

    pub fn if_delta(&self) -> Option<i32> {
        match (self.if_a, self.if_b) {
            (Some((a, _)), Some((b, _))) => Some(b as i32 - a as i32),
            _ => None,
        }
    }
}

/// Pair `*-default` and `*-custom` model variants on the same engine and suite.
pub fn build_default_vs_custom_pairs(
    snap: &DashboardRunData,
    engine_filter: &str,
    suite: &str,
) -> Vec<ComparisonPair> {
    let mut defaults: BTreeMap<(String, String), &SuiteJobRecord> = BTreeMap::new();
    let mut customs: BTreeMap<(String, String), &SuiteJobRecord> = BTreeMap::new();
    for j in &snap.jobs {
        if j.suite != suite || (engine_filter != "all" && j.engine != engine_filter) {
            continue;
        }
        if let Some(base) = j.model_slug.strip_suffix("-default") {
            defaults.insert((base.to_string(), j.engine.clone()), j);
        } else if let Some(base) = j.model_slug.strip_suffix("-custom") {
            customs.insert((base.to_string(), j.engine.clone()), j);
        }
    }

    let if_map: HashMap<(&str, &str), (u32, u32)> = snap
        .if_summaries
        .iter()
        .map(|s| ((s.model_slug.as_str(), s.engine.as_str()), (s.total_passed, s.total_prompts)))
        .collect();

    let coding_ok = count_coding_ok(snap);

    let mut pairs = Vec::new();
    for ((base, eng), ja) in &defaults {
        if let Some(jb) = customs.get(&(base.clone(), eng.clone())) {
            let label = if engine_filter == "all" {
                format!("{} [{}]", base, eng)
            } else {
                base.clone()
            };
            let mut hint = format!("A: {}", snap.model_path_display(&ja.model_slug));
            if let Some(info_b) = snap.model_path_info(&jb.model_slug) {
                if info_b.primary_path != snap.model_path_display(&ja.model_slug) {
                    hint.push_str(&format!("\nB: {}", info_b.primary_path));
                }
                if let Some(dr) = info_b.draft_path.as_deref() {
                    hint.push_str(&format!("\ndraft (B): {}", dr));
                }
            }
            pairs.push(ComparisonPair {
                label,
                path_hint: hint,
                decode_a: ja.decode_tps,
                decode_b: jb.decode_tps,
                vram_a: ja.peak_vram_mib,
                vram_b: jb.peak_vram_mib,
                if_a: if_map.get(&(ja.model_slug.as_str(), eng.as_str())).copied(),
                if_b: if_map.get(&(jb.model_slug.as_str(), eng.as_str())).copied(),
                coding_ok_a: *coding_ok.get(&(ja.model_slug.as_str(), eng.as_str())).unwrap_or(&0),
                coding_ok_b: *coding_ok.get(&(jb.model_slug.as_str(), eng.as_str())).unwrap_or(&0),
            });
        }
    }

    pairs.sort_by(|a, b| {
        b.decode_delta_pct()
            .unwrap_or(f64::NEG_INFINITY)
            .total_cmp(&a.decode_delta_pct().unwrap_or(f64::NEG_INFINITY))
    });
    pairs
}

/// Pair `llamacpp` (A) vs `ollama` (B) for identical model slugs on a given suite.
pub fn build_engine_ab_pairs(snap: &DashboardRunData, suite: &str) -> Vec<ComparisonPair> {
    let mut llama: BTreeMap<String, &SuiteJobRecord> = BTreeMap::new();
    let mut ollama: BTreeMap<String, &SuiteJobRecord> = BTreeMap::new();
    for j in &snap.jobs {
        if j.suite != suite {
            continue;
        }
        match j.engine.as_str() {
            "llamacpp" => {
                llama.insert(j.model_slug.clone(), j);
            }
            "ollama" => {
                ollama.insert(j.model_slug.clone(), j);
            }
            _ => {}
        }
    }

    let if_map: HashMap<(&str, &str), (u32, u32)> = snap
        .if_summaries
        .iter()
        .map(|s| ((s.model_slug.as_str(), s.engine.as_str()), (s.total_passed, s.total_prompts)))
        .collect();
    let coding_ok = count_coding_ok(snap);

    let mut pairs = Vec::new();
    for (slug, ja) in &llama {
        if let Some(jb) = ollama.get(slug) {
            if ja.decode_tps <= 0.0 && jb.decode_tps <= 0.0 {
                continue;
            }
            let path_hint = snap
                .model_path_info(slug)
                .map(theme::model_path_tooltip)
                .unwrap_or_default();
            pairs.push(ComparisonPair {
                label: slug.clone(),
                path_hint,
                decode_a: ja.decode_tps,
                decode_b: jb.decode_tps,
                vram_a: ja.peak_vram_mib,
                vram_b: jb.peak_vram_mib,
                if_a: if_map.get(&(slug.as_str(), "llamacpp")).copied(),
                if_b: if_map.get(&(slug.as_str(), "ollama")).copied(),
                coding_ok_a: *coding_ok.get(&(slug.as_str(), "llamacpp")).unwrap_or(&0),
                coding_ok_b: *coding_ok.get(&(slug.as_str(), "ollama")).unwrap_or(&0),
            });
        }
    }
    pairs.sort_by(|a, b| b.decode_a.total_cmp(&a.decode_a));
    pairs
}

fn count_coding_ok(snap: &DashboardRunData) -> HashMap<(&str, &str), usize> {
    let mut map = HashMap::new();
    for c in &snap.coding {
        if c.verify_script_ok == Some(true) || (c.has_html && c.js_syntax_ok == Some(true)) {
            *map.entry((c.model_slug.as_str(), c.engine.as_str()))
                .or_insert(0) += 1;
        }
    }
    map
}

pub fn show(app: &mut DashboardApp, ui: &mut egui::Ui) {
    theme::card_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.strong("A/B Comparisons");
            ui.separator();
            ui.selectable_value(
                &mut app.cmp_mode,
                CompareMode::DefaultVsCustom,
                "Default vs Custom README",
            );
            ui.selectable_value(
                &mut app.cmp_mode,
                CompareMode::LlamaCppVsOllama,
                "llama.cpp vs Ollama",
            );
            ui.separator();

            egui::ComboBox::from_id_salt("cmp_suite")
                .selected_text(format!("Suite: {}", app.cmp_suite))
                .show_ui(ui, |ui| {
                    for s in ["if_eval", "text", "vision", "solar3d", "circuit"] {
                        ui.selectable_value(&mut app.cmp_suite, s.to_string(), s);
                    }
                });

            if app.cmp_mode == CompareMode::DefaultVsCustom {
                egui::ComboBox::from_id_salt("cmp_engine")
                    .selected_text(format!("Engine: {}", app.cmp_engine))
                    .show_ui(ui, |ui| {
                        for e in ["llamacpp", "ollama", "all"] {
                            ui.selectable_value(&mut app.cmp_engine, e.to_string(), e);
                        }
                    });
            }
        });
    });

    let (label_a, label_b, color_a, color_b, pairs) = match app.cmp_mode {
        CompareMode::DefaultVsCustom => (
            "Default",
            "Custom README",
            ACCENT_AMBER,
            ACCENT_GREEN,
            build_default_vs_custom_pairs(&app.snapshot, &app.cmp_engine, &app.cmp_suite),
        ),
        CompareMode::LlamaCppVsOllama => (
            "llama.cpp",
            "Ollama",
            ACCENT_CYAN,
            ACCENT_PURPLE,
            build_engine_ab_pairs(&app.snapshot, &app.cmp_suite),
        ),
    };

    ui.add_space(8.0);

    if pairs.is_empty() {
        theme::card_frame().show(ui, |ui| {
            ui.label(
                RichText::new("No matching A/B pairs found for the selected mode/suite/engine.")
                    .color(TEXT_MUTED),
            );
        });
        return;
    }

    egui::ScrollArea::vertical()
        .id_salt("compare_scroll")
        .show(ui, |ui| {
            // Grouped bar chart
            theme::card_frame().show(ui, |ui| {
                ui.strong(format!(
                    "Decode Throughput: {} vs {} ({}, {} pairs)",
                    label_a,
                    label_b,
                    app.cmp_suite,
                    pairs.len()
                ));
                ui.add_space(4.0);

                let mut bars_a = Vec::with_capacity(pairs.len());
                let mut bars_b = Vec::with_capacity(pairs.len());
                for (i, p) in pairs.iter().enumerate() {
                    let x = (i as f64) * 1.4;
                    bars_a.push(Bar::new(x - 0.25, p.decode_a).name(format!("{} — {}", p.label, label_a)));
                    bars_b.push(Bar::new(x + 0.25, p.decode_b).name(format!("{} — {}", p.label, label_b)));
                }

                Plot::new("compare_grouped_plot")
                    .height(270.0)
                    .legend(Legend::default())
                    .y_axis_label("Decode tok/s")
                    .show(ui, |plot_ui| {
                        plot_ui.bar_chart(BarChart::new(bars_a).width(0.45).color(color_a).name(label_a));
                        plot_ui.bar_chart(BarChart::new(bars_b).width(0.45).color(color_b).name(label_b));
                    });
            });

            ui.add_space(10.0);

            // Delta table
            theme::card_frame().show(ui, |ui| {
                ui.push_id("compare_delta_table", |ui| {
                    TableBuilder::new(ui)
                        .striped(true)
                        .resizable(true)
                        .min_scrolled_height(220.0)
                        .cell_layout(egui::Layout::left_to_right(egui::Align::Center))
                        .column(Column::initial(250.0))
                        .column(Column::initial(92.0))
                        .column(Column::initial(96.0))
                        .column(Column::initial(84.0))
                        .column(Column::initial(94.0))
                        .column(Column::initial(118.0))
                        .column(Column::initial(64.0))
                        .column(Column::remainder())
                        .header(24.0, |mut h| {
                            h.col(|ui| {
                                ui.strong("Model");
                            });
                            h.col(|ui| {
                                ui.strong(format!("{} t/s", label_a));
                            });
                            h.col(|ui| {
                                ui.strong(format!("{} t/s", label_b));
                            });
                            h.col(|ui| {
                                ui.strong("Δ Speed %");
                            });
                            h.col(|ui| {
                                ui.strong("Δ VRAM");
                            });
                            h.col(|ui| {
                                ui.strong("IF Score (A→B)");
                            });
                            h.col(|ui| {
                                ui.strong("Δ IF");
                            });
                            h.col(|ui| {
                                ui.strong("Coding OK (A→B)");
                            });
                        })
                        .body(|body| {
                            body.rows(22.0, pairs.len(), |mut row| {
                                let p = &pairs[row.index()];
                                row.col(|ui| {
                                    let resp = ui.label(RichText::new(&p.label).small().strong());
                                    if !p.path_hint.is_empty() && p.path_hint != "A: -" {
                                        resp.on_hover_text(&p.path_hint);
                                    }
                                });
                                row.col(|ui| {
                                    ui.label(
                                        RichText::new(theme::fmt_tps(p.decode_a))
                                            .small()
                                            .monospace()
                                            .color(color_a),
                                    );
                                });
                                row.col(|ui| {
                                    ui.label(
                                        RichText::new(theme::fmt_tps(p.decode_b))
                                            .small()
                                            .monospace()
                                            .color(color_b),
                                    );
                                });
                                row.col(|ui| match p.decode_delta_pct() {
                                    Some(pct) => {
                                        let col = if pct > 2.0 {
                                            ACCENT_GREEN
                                        } else if pct < -2.0 {
                                            ACCENT_RED
                                        } else {
                                            TEXT_MUTED
                                        };
                                        ui.label(
                                            RichText::new(format!("{:+.1}%", pct))
                                                .small()
                                                .strong()
                                                .monospace()
                                                .color(col),
                                        );
                                    }
                                    None => {
                                        ui.label(RichText::new("-").small().color(TEXT_MUTED));
                                    }
                                });
                                row.col(|ui| match p.vram_delta_mib() {
                                    Some(dv) => {
                                        let col = if dv < -256.0 {
                                            ACCENT_GREEN
                                        } else if dv > 512.0 {
                                            ACCENT_AMBER
                                        } else {
                                            TEXT_MUTED
                                        };
                                        ui.label(
                                            RichText::new(format!("{:+.0} MiB", dv))
                                                .small()
                                                .monospace()
                                                .color(col),
                                        );
                                    }
                                    None => {
                                        ui.label(RichText::new("-").small().color(TEXT_MUTED));
                                    }
                                });
                                row.col(|ui| {
                                    let txt = match (p.if_a, p.if_b) {
                                        (Some((a, ta)), Some((b, tb))) => {
                                            format!("{}/{} -> {}/{}", a, ta, b, tb)
                                        }
                                        (Some((a, ta)), None) => format!("{}/{} -> -", a, ta),
                                        (None, Some((b, tb))) => format!("- -> {}/{}", b, tb),
                                        (None, None) => "-".into(),
                                    };
                                    ui.label(RichText::new(txt).small().monospace());
                                });
                                row.col(|ui| match p.if_delta() {
                                    Some(d) => {
                                        let col = if d > 0 {
                                            ACCENT_GREEN
                                        } else if d < 0 {
                                            ACCENT_RED
                                        } else {
                                            TEXT_MUTED
                                        };
                                        ui.label(
                                            RichText::new(format!("{:+}", d))
                                                .small()
                                                .strong()
                                                .monospace()
                                                .color(col),
                                        );
                                    }
                                    None => {
                                        ui.label(RichText::new("-").small().color(TEXT_MUTED));
                                    }
                                });
                                row.col(|ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "{} -> {}",
                                            p.coding_ok_a, p.coding_ok_b
                                        ))
                                        .small()
                                        .monospace(),
                                    );
                                });
                            });
                        });
                });
            });
        });
}
