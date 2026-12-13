use crate::models::{
    AggregatedMetrics, EngineKind, GpuRunConfig, GpuSelectionMode, GpuTelemetrySummary,
    TelemetrySample, TelemetrySummary, TokenCountSource, TrialMetrics, TrialResult, TrialStatus,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Raw timing & token capture from either direct streaming or the local intercepting proxy.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RawTurnCapture {
    pub load_duration_ms: Option<f64>,
    /// True when `load_duration_ms` was measured *outside* the HTTP request (e.g. dedicated
    /// `llama-server` / `vllm` / `mlx_lm.server` process startup) and therefore is NOT included
    /// inside `ttft_ms`. When false (e.g. Ollama in-request `load_duration`), fallback prefill
    /// subtracts `load_duration_ms` from `ttft_ms`.
    #[serde(default)]
    pub load_excluded_from_ttft: bool,
    /// Optional server startup readiness duration (ms) when an isolated engine server was booted.
    #[serde(default)]
    pub server_startup_ms: Option<f64>,
    pub ttft_ms: f64,
    pub engine_prefill_ms: Option<f64>,
    pub engine_decode_ms: Option<f64>,
    pub client_decode_ms: f64,
    pub e2e_ms: f64,
    pub chunk_itl_ms: Vec<f64>,
    pub prompt_tokens: Option<u64>,
    pub cached_prompt_tokens: u64,
    pub completion_tokens: Option<u64>,
    pub reasoning_chars: usize,
    pub content_chars: usize,
    pub prompt_chars: usize,
    pub stop_reason: Option<String>,
    pub tool_calls_count: u32,
    pub from_proxy: bool,
}

/// Deterministic heuristic token estimator used ONLY as an explicit fallback when
/// an engine omits usage counts. Tuned for English + source code BPE (~3.8 bytes/token).
pub fn estimate_tokens_from_chars(char_count: usize) -> u64 {
    if char_count == 0 {
        return 0;
    }
    ((char_count as f64) / 3.8).ceil() as u64
}

/// Compute linear-interpolated percentile (p in 0.0..=100.0) over a pre-sorted slice.
pub fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let clamped = p.clamp(0.0, 100.0);
    let rank = (clamped / 100.0) * ((sorted.len() - 1) as f64);
    let lower = rank.floor() as usize;
    let upper = rank.ceil() as usize;
    if lower == upper {
        sorted[lower]
    } else {
        let weight = rank - (lower as f64);
        sorted[lower] * (1.0 - weight) + sorted[upper] * weight
    }
}

/// Compute linear-interpolated percentile (p in 0.0..=100.0) over a slice.
pub fn percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    percentile_sorted(&sorted, p)
}

pub fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f64>() / (values.len() as f64)
}

pub fn stddev(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let m = mean(values);
    let var = values.iter().map(|v| (v - m).powi(2)).sum::<f64>() / ((values.len() - 1) as f64);
    var.sqrt()
}

/// Summarize raw time-series hardware samples into per-GPU & host summary statistics,
/// using trapezoidal integration over GPU power samples to compute energy in Joules.
pub fn summarize_telemetry(
    samples: &[TelemetrySample],
    baseline: Option<&TelemetrySample>,
) -> TelemetrySummary {
    if samples.is_empty() {
        return TelemetrySummary::default();
    }

    let base_ref = baseline.unwrap_or(&samples[0]);
    let cpu_vals: Vec<f64> = samples.iter().map(|s| s.cpu_util_pct as f64).collect();
    let ram_peak = samples
        .iter()
        .map(|s| s.ram_used_mib)
        .fold(0.0_f64, f64::max);
    let swap_peak = samples
        .iter()
        .map(|s| s.swap_used_mib)
        .fold(0.0_f64, f64::max);

    let mut gpu_indices: BTreeMap<u32, String> = BTreeMap::new();
    for s in samples {
        for g in &s.gpus {
            gpu_indices.entry(g.index).or_insert_with(|| g.name.clone());
        }
    }

    let mut gpu_summaries = Vec::new();
    let mut total_energy_j = 0.0_f64;
    let mut any_energy = false;
    let mut total_power_mean = 0.0_f64;
    let mut any_power = false;

    for (idx, name) in gpu_indices {
        let mut vram_vals = Vec::new();
        let mut util_vals = Vec::new();
        let mut mem_util_vals = Vec::new();
        let mut power_series: Vec<(f64, f64)> = Vec::new();
        let mut temp_peak: Option<f32> = None;
        let mut clock_vals = Vec::new();
        let mut vram_total = 0.0_f64;

        for s in samples {
            if let Some(g) = s.gpus.iter().find(|x| x.index == idx) {
                vram_total = vram_total.max(g.vram_total_mib);
                vram_vals.push(g.vram_used_mib);
                util_vals.push(g.gpu_util_pct as f64);
                mem_util_vals.push(g.mem_util_pct as f64);
                if let Some(w) = g.power_watts {
                    power_series.push((s.elapsed_ms / 1000.0, w as f64));
                }
                if let Some(t) = g.temp_celsius {
                    temp_peak = Some(temp_peak.map_or(t, |cur| cur.max(t)));
                }
                if let Some(clk) = g.gpu_clock_mhz {
                    clock_vals.push(clk as f64);
                }
            }
        }

        let base_vram = base_ref
            .gpus
            .iter()
            .find(|g| g.index == idx)
            .map(|g| g.vram_used_mib)
            .unwrap_or_else(|| vram_vals.first().copied().unwrap_or(0.0));
        let vram_peak = vram_vals.iter().copied().fold(0.0_f64, f64::max);
        let vram_mean = mean(&vram_vals);

        let (power_mean, power_peak, energy_j) = if !power_series.is_empty() {
            let watts: Vec<f64> = power_series.iter().map(|(_, w)| *w).collect();
            let pm = mean(&watts);
            let pp = watts.iter().copied().fold(0.0_f64, f64::max);
            let ej = trapezoidal_energy_joules(&power_series);
            any_power = true;
            total_power_mean += pm;
            if let Some(e) = ej {
                any_energy = true;
                total_energy_j += e;
            }
            (Some(pm as f32), Some(pp as f32), ej)
        } else {
            (None, None, None)
        };

        gpu_summaries.push(GpuTelemetrySummary {
            index: idx,
            name,
            vram_total_mib: vram_total,
            vram_baseline_mib: base_vram,
            vram_mean_mib: vram_mean,
            vram_peak_mib: vram_peak,
            vram_delta_mib: (vram_peak - base_vram).max(0.0),
            gpu_util_mean_pct: mean(&util_vals) as f32,
            gpu_util_peak_pct: util_vals.iter().copied().fold(0.0_f64, f64::max) as f32,
            mem_util_mean_pct: mean(&mem_util_vals) as f32,
            mem_util_peak_pct: mem_util_vals.iter().copied().fold(0.0_f64, f64::max) as f32,
            power_mean_watts: power_mean,
            power_peak_watts: power_peak,
            energy_joules: energy_j,
            temp_peak_celsius: temp_peak,
            gpu_clock_mean_mhz: if clock_vals.is_empty() {
                None
            } else {
                Some(mean(&clock_vals) as f32)
            },
        });
    }

    let total_vram_peak_mib = samples
        .iter()
        .map(|s| s.gpus.iter().map(|g| g.vram_used_mib).sum::<f64>())
        .fold(0.0_f64, f64::max);
    let base_total_vram: f64 = base_ref.gpus.iter().map(|g| g.vram_used_mib).sum();

    TelemetrySummary {
        sample_count: samples.len(),
        cpu_util_mean_pct: mean(&cpu_vals) as f32,
        cpu_util_peak_pct: cpu_vals.iter().copied().fold(0.0_f64, f64::max) as f32,
        ram_baseline_mib: base_ref.ram_used_mib,
        ram_peak_mib: ram_peak,
        ram_delta_mib: (ram_peak - base_ref.ram_used_mib).max(0.0),
        swap_peak_mib: swap_peak,
        total_vram_peak_mib,
        total_vram_delta_mib: (total_vram_peak_mib - base_total_vram).max(0.0),
        total_power_mean_watts: if any_power {
            Some(total_power_mean)
        } else {
            None
        },
        total_energy_joules: if any_energy {
            Some(total_energy_j)
        } else {
            None
        },
        gpus: gpu_summaries,
    }
}

/// Trapezoidal integral of `(time_seconds, power_watts)` -> Joules.
pub fn trapezoidal_energy_joules(points: &[(f64, f64)]) -> Option<f64> {
    if points.len() < 2 {
        return None;
    }
    let mut joules = 0.0_f64;
    for w in points.windows(2) {
        let dt = (w[1].0 - w[0].0).max(0.0);
        let avg_p = 0.5 * (w[0].1 + w[1].1);
        joules += avg_p * dt;
    }
    Some(joules)
}

/// Consolidate one or more LLM API turns (e.g., 1 turn for Direct or N turns for an agentic harness)
/// plus wall-clock trial duration and hardware telemetry into `TrialMetrics`.
pub fn compute_trial_metrics(
    turns: &[RawTurnCapture],
    trial_wall_ms: f64,
    mcp_tool_duration_ms: f64,
    telemetry: &TelemetrySummary,
) -> TrialMetrics {
    if turns.is_empty() {
        return TrialMetrics {
            e2e_duration_ms: trial_wall_ms,
            harness_overhead_ms: trial_wall_ms,
            mcp_tool_duration_ms,
            llm_turns: 0,
            ..Default::default()
        };
    }

    let mut load_ms = 0.0_f64;
    let mut server_startup_ms = 0.0_f64;
    let mut prefill_ms = 0.0_f64;
    let mut decode_ms = 0.0_f64;
    let mut llm_e2e_sum_ms = 0.0_f64;
    let mut all_itl = Vec::new();
    let mut prompt_tokens = 0_u64;
    let mut cached_prompt_tokens = 0_u64;
    let mut completion_tokens = 0_u64;
    let mut reasoning_chars = 0_usize;
    let mut tool_calls_count = 0_u32;
    let mut any_estimated = false;
    let mut any_proxy = false;
    let mut any_client_decode_fallback = false;
    let mut stop_reason = None;

    for t in turns {
        let l = t.load_duration_ms.unwrap_or(0.0);
        load_ms += l;
        if let Some(ss) = t.server_startup_ms {
            server_startup_ms = server_startup_ms.max(ss);
        }
        let p_ms = t.engine_prefill_ms.unwrap_or_else(|| {
            if t.load_excluded_from_ttft {
                t.ttft_ms.max(0.0)
            } else {
                (t.ttft_ms - l).max(0.0)
            }
        });
        prefill_ms += p_ms;
        let d_ms = match t.engine_decode_ms {
            Some(ms) => ms.max(0.0),
            None => {
                any_client_decode_fallback = true;
                t.client_decode_ms.max(0.0)
            }
        };
        decode_ms += d_ms;
        llm_e2e_sum_ms += t.e2e_ms;
        all_itl.extend_from_slice(&t.chunk_itl_ms);

        match t.prompt_tokens {
            Some(pt) => prompt_tokens += pt,
            None => {
                any_estimated = true;
                prompt_tokens += estimate_tokens_from_chars(t.prompt_chars);
            }
        }
        cached_prompt_tokens += t.cached_prompt_tokens;

        match t.completion_tokens {
            Some(ct) => completion_tokens += ct,
            None => {
                any_estimated = true;
                completion_tokens += estimate_tokens_from_chars(t.content_chars + t.reasoning_chars);
            }
        }
        reasoning_chars += t.reasoning_chars;
        tool_calls_count += t.tool_calls_count;
        if t.from_proxy {
            any_proxy = true;
        }
        if t.stop_reason.is_some() {
            stop_reason = t.stop_reason.clone();
        }
    }

    let ttft_ms = turns[0].ttft_ms;
    // Prefer wall-clock trial duration when available so parallel harness turns never inflate E2E time.
    let e2e_duration_ms = if trial_wall_ms > 0.0 {
        trial_wall_ms
    } else {
        llm_e2e_sum_ms
    };
    let harness_overhead_ms = (e2e_duration_ms - llm_e2e_sum_ms - mcp_tool_duration_ms).max(0.0);

    let uncached_prompt_tokens = prompt_tokens.saturating_sub(cached_prompt_tokens);
    // Do NOT fall back to total prompt_tokens when 100% of tokens were KV-cache hits
    // (uncached_prompt_tokens == 0); gross_prefill_tps captures cached-inclusive throughput.
    let prefill_tps = if prefill_ms > 0.0 && uncached_prompt_tokens > 0 {
        (uncached_prompt_tokens as f64) / (prefill_ms / 1000.0)
    } else {
        0.0
    };
    let gross_prefill_tps = if prefill_ms > 0.0 && prompt_tokens > 0 {
        (prompt_tokens as f64) / (prefill_ms / 1000.0)
    } else {
        0.0
    };
    let decode_tps = if decode_ms > 0.0 && completion_tokens > 0 {
        (completion_tokens as f64) / (decode_ms / 1000.0)
    } else {
        0.0
    };
    let e2e_tps = if e2e_duration_ms > 0.0 && completion_tokens > 0 {
        (completion_tokens as f64) / (e2e_duration_ms / 1000.0)
    } else {
        0.0
    };
    let tpot_ms = if completion_tokens > 0 {
        let denom = if any_client_decode_fallback {
            completion_tokens.saturating_sub(turns.len() as u64).max(1)
        } else {
            completion_tokens
        };
        decode_ms / (denom as f64)
    } else {
        0.0
    };

    all_itl.sort_by(|a, b| a.total_cmp(b));

    let kv_cache_hit_ratio = if prompt_tokens > 0 {
        (cached_prompt_tokens as f64) / (prompt_tokens as f64)
    } else {
        0.0
    };

    let token_count_source = if any_estimated {
        TokenCountSource::EstimatedHeuristic
    } else if any_proxy {
        TokenCountSource::ProxyExact
    } else {
        TokenCountSource::EngineExact
    };

    let (tokens_per_joule, joules_per_1k_tokens) = match telemetry.total_energy_joules {
        Some(j) if j > 0.0 && completion_tokens > 0 => (
            Some((completion_tokens as f64) / j),
            Some(1000.0 * j / (completion_tokens as f64)),
        ),
        _ => (None, None),
    };
    let tokens_per_watt = match telemetry.total_power_mean_watts {
        Some(w) if w > 0.0 && decode_tps > 0.0 => Some(decode_tps / w),
        _ => None,
    };
    let tokens_per_gb_vram = if telemetry.total_vram_peak_mib > 0.0 && decode_tps > 0.0 {
        Some(decode_tps / (telemetry.total_vram_peak_mib / 1024.0))
    } else {
        None
    };

    TrialMetrics {
        load_duration_ms: load_ms,
        server_startup_ms,
        ttft_ms,
        prefill_duration_ms: prefill_ms,
        decode_duration_ms: decode_ms,
        e2e_duration_ms,
        harness_overhead_ms,
        mcp_tool_duration_ms,
        tpot_ms,
        itl_mean_ms: mean(&all_itl),
        itl_p50_ms: percentile_sorted(&all_itl, 50.0),
        itl_p95_ms: percentile_sorted(&all_itl, 95.0),
        itl_p99_ms: percentile_sorted(&all_itl, 99.0),
        itl_stddev_ms: stddev(&all_itl),
        prefill_tps,
        gross_prefill_tps,
        decode_tps,
        e2e_tps,
        prompt_tokens,
        cached_prompt_tokens,
        completion_tokens,
        reasoning_tokens_est: estimate_tokens_from_chars(reasoning_chars),
        total_tokens: prompt_tokens + completion_tokens,
        token_count_source,
        stop_reason,
        llm_turns: turns.len() as u32,
        tool_calls_count,
        kv_cache_hit_ratio,
        tokens_per_joule,
        joules_per_1k_tokens,
        tokens_per_watt,
        tokens_per_gb_vram,
        non_selected_gpu_max_vram_delta_mib: None,
        non_selected_gpu_max_util_pct: None,
    }
}

/// Audit per-GPU hardware telemetry against `gpu_config` to verify that non-selected GPUs did not
/// allocate VRAM or execute compute kernels during Single/Multi/CpuOnly isolated runs.
pub fn apply_gpu_isolation_audit(
    metrics: &mut TrialMetrics,
    telemetry: &TelemetrySummary,
    gpu_config: Option<&GpuRunConfig>,
) {
    let Some(cfg) = gpu_config else {
        return;
    };
    if cfg.mode == GpuSelectionMode::Auto {
        return;
    }
    let mut max_delta: Option<f64> = None;
    let mut max_util: Option<f32> = None;
    for g in &telemetry.gpus {
        let is_selected =
            cfg.mode != GpuSelectionMode::CpuOnly && cfg.gpu_indices.contains(&g.index);
        if !is_selected {
            max_delta = Some(max_delta.map_or(g.vram_delta_mib, |cur| cur.max(g.vram_delta_mib)));
            max_util = Some(max_util.map_or(g.gpu_util_peak_pct, |cur| {
                cur.max(g.gpu_util_peak_pct)
            }));
        }
    }
    metrics.non_selected_gpu_max_vram_delta_mib = max_delta;
    metrics.non_selected_gpu_max_util_pct = max_util;
}

type TrialGroupKey = (String, String, String, String);
type TrialGroupBucket<'a> = (EngineKind, Vec<&'a TrialResult>);

/// Group trial results by `(engine, model_id, config_name, harness_name)` (excluding warmups from
/// throughput averages while still preserving cold-load & server-startup measurements across warmups)
/// and compute aggregated suite metrics across all prompts.
pub fn aggregate_trials(trials: &[TrialResult]) -> Vec<AggregatedMetrics> {
    let mut groups: BTreeMap<TrialGroupKey, TrialGroupBucket<'_>> = BTreeMap::new();
    let mut cold_load_by_group: BTreeMap<TrialGroupKey, (f64, f64)> = BTreeMap::new();

    for t in trials {
        let key = (
            t.engine.as_str().to_string(),
            t.model_id.clone(),
            t.config_name.clone(),
            t.harness_name.clone(),
        );
        let entry = cold_load_by_group.entry(key.clone()).or_insert((0.0, 0.0));
        entry.0 = entry.0.max(t.metrics.load_duration_ms);
        entry.1 = entry.1.max(t.metrics.server_startup_ms);

        if !t.is_warmup {
            groups
                .entry(key)
                .or_insert_with(|| (t.engine, Vec::new()))
                .1
                .push(t);
        }
    }

    let mut out = Vec::new();
    for (key, (engine, items)) in groups {
        let (_, model_id, config_name, harness_name) = &key;
        let (cold_load_duration_ms, server_startup_ms) =
            cold_load_by_group.get(&key).copied().unwrap_or((0.0, 0.0));
        let gpu_cfg = items.iter().find_map(|t| t.gpu_config.as_ref());
        let gpu_profile = gpu_cfg
            .map(|c| {
                if c.profile_name.is_empty() {
                    c.mode.as_str().to_string()
                } else {
                    c.profile_name.clone()
                }
            })
            .unwrap_or_else(|| "auto".to_string());
        let selected_gpus = gpu_cfg.map(|c| c.gpu_indices.clone()).unwrap_or_default();
        let attempted = items.len();
        let succeeded: Vec<&TrialResult> = items
            .iter()
            .copied()
            .filter(|t| t.status == TrialStatus::Succeeded)
            .collect();
        let succ_count = succeeded.len();
        let success_rate_pct = if attempted > 0 {
            100.0 * (succ_count as f64) / (attempted as f64)
        } else {
            0.0
        };

        let mut decode_tps_vals: Vec<f64> = succeeded.iter().map(|t| t.metrics.decode_tps).collect();
        decode_tps_vals.sort_by(|a, b| a.total_cmp(b));
        let prefill_tps_vals: Vec<f64> = succeeded.iter().map(|t| t.metrics.prefill_tps).collect();
        let mut ttft_vals: Vec<f64> = succeeded.iter().map(|t| t.metrics.ttft_ms).collect();
        ttft_vals.sort_by(|a, b| a.total_cmp(b));
        let itl_p95_vals: Vec<f64> = succeeded.iter().map(|t| t.metrics.itl_p95_ms).collect();
        let load_vals: Vec<f64> = succeeded
            .iter()
            .map(|t| t.metrics.load_duration_ms)
            .collect();

        let total_prompt_tokens: u64 = succeeded.iter().map(|t| t.metrics.prompt_tokens).sum();
        let total_cached_prompt_tokens: u64 = succeeded
            .iter()
            .map(|t| t.metrics.cached_prompt_tokens)
            .sum();
        let total_completion_tokens: u64 =
            succeeded.iter().map(|t| t.metrics.completion_tokens).sum();

        let total_decode_s: f64 = succeeded
            .iter()
            .map(|t| t.metrics.decode_duration_ms / 1000.0)
            .sum();
        let total_prefill_s: f64 = succeeded
            .iter()
            .map(|t| t.metrics.prefill_duration_ms / 1000.0)
            .sum();
        let total_e2e_ms: f64 = succeeded.iter().map(|t| t.metrics.e2e_duration_ms).sum();

        let uncached_prompt_total = total_prompt_tokens.saturating_sub(total_cached_prompt_tokens);
        let weighted_decode_tps = if total_decode_s > 0.0 {
            (total_completion_tokens as f64) / total_decode_s
        } else {
            0.0
        };
        let weighted_prefill_tps = if total_prefill_s > 0.0 && uncached_prompt_total > 0 {
            (uncached_prompt_total as f64) / total_prefill_s
        } else {
            0.0
        };
        let weighted_e2e_tps = if total_e2e_ms > 0.0 {
            (total_completion_tokens as f64) / (total_e2e_ms / 1000.0)
        } else {
            0.0
        };

        let peak_vram_mib = succeeded
            .iter()
            .map(|t| t.telemetry.total_vram_peak_mib)
            .fold(0.0_f64, f64::max);
        let peak_gpu_util_pct = succeeded
            .iter()
            .flat_map(|t| t.telemetry.gpus.iter().map(|g| g.gpu_util_peak_pct))
            .fold(0.0_f32, f32::max);

        // Sum energy and tokens over the exact same subset of trials that have energy data
        // so trials without power telemetry never inflate agg_tokens_per_joule.
        let mut energy_sum = 0.0_f64;
        let mut energy_tokens = 0_u64;
        let mut any_energy = false;
        for t in &succeeded {
            if let Some(j) = t.telemetry.total_energy_joules {
                any_energy = true;
                energy_sum += j;
                energy_tokens += t.metrics.completion_tokens;
            }
        }
        let total_energy_joules = if any_energy { Some(energy_sum) } else { None };
        let agg_tokens_per_joule = total_energy_joules.and_then(|j| {
            if j > 0.0 && energy_tokens > 0 {
                Some((energy_tokens as f64) / j)
            } else {
                None
            }
        });
        let tpw_vals: Vec<f64> = succeeded
            .iter()
            .filter_map(|t| t.metrics.tokens_per_watt)
            .collect();
        let mean_tokens_per_watt = if tpw_vals.is_empty() {
            None
        } else {
            Some(mean(&tpw_vals))
        };

        let non_selected_gpu_max_vram_delta_mib = succeeded
            .iter()
            .filter_map(|t| t.metrics.non_selected_gpu_max_vram_delta_mib)
            .reduce(f64::max);
        let non_selected_gpu_max_util_pct = succeeded
            .iter()
            .filter_map(|t| t.metrics.non_selected_gpu_max_util_pct)
            .reduce(f32::max);

        let total_files_created: usize = succeeded.iter().map(|t| t.files_created.len()).sum();

        out.push(AggregatedMetrics {
            engine,
            model_id: model_id.clone(),
            config_name: config_name.clone(),
            harness_name: harness_name.clone(),
            gpu_profile,
            selected_gpus,
            trials_attempted: attempted,
            trials_succeeded: succ_count,
            success_rate_pct,
            weighted_decode_tps,
            weighted_prefill_tps,
            weighted_e2e_tps,
            mean_decode_tps: mean(&decode_tps_vals),
            p50_decode_tps: percentile_sorted(&decode_tps_vals, 50.0),
            p95_decode_tps: percentile_sorted(&decode_tps_vals, 95.0),
            min_decode_tps: decode_tps_vals.first().copied().unwrap_or(0.0),
            max_decode_tps: decode_tps_vals.last().copied().unwrap_or(0.0),
            stddev_decode_tps: stddev(&decode_tps_vals),
            mean_prefill_tps: mean(&prefill_tps_vals),
            mean_ttft_ms: mean(&ttft_vals),
            p50_ttft_ms: percentile_sorted(&ttft_vals, 50.0),
            p95_ttft_ms: percentile_sorted(&ttft_vals, 95.0),
            mean_itl_p95_ms: mean(&itl_p95_vals),
            mean_load_duration_ms: mean(&load_vals),
            cold_load_duration_ms,
            server_startup_ms,
            total_e2e_duration_ms: total_e2e_ms,
            total_prompt_tokens,
            total_cached_prompt_tokens,
            total_completion_tokens,
            peak_vram_mib,
            peak_gpu_util_pct,
            total_energy_joules,
            agg_tokens_per_joule,
            mean_tokens_per_watt,
            non_selected_gpu_max_vram_delta_mib,
            non_selected_gpu_max_util_pct,
            total_files_created,
        });
    }

    // Sort leaderboard descending by weighted_decode_tps
    out.sort_by(|a, b| b.weighted_decode_tps.total_cmp(&a.weighted_decode_tps));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_percentiles_and_energy() {
        let vals = vec![10.0, 20.0, 30.0, 40.0, 50.0];
        assert!((percentile(&vals, 50.0) - 30.0).abs() < 1e-6);
        assert!((percentile(&vals, 0.0) - 10.0).abs() < 1e-6);
        assert!((percentile(&vals, 100.0) - 50.0).abs() < 1e-6);

        // Constant 100W for 2.5 seconds => 250 Joules
        let power = vec![(0.0, 100.0), (1.0, 100.0), (2.5, 100.0)];
        let j = trapezoidal_energy_joules(&power).unwrap();
        assert!((j - 250.0).abs() < 1e-6);
    }

    #[test]
    fn test_compute_trial_metrics_uncached_prefill() {
        let turn = RawTurnCapture {
            load_duration_ms: Some(100.0),
            ttft_ms: 150.0,
            engine_prefill_ms: Some(50.0),
            engine_decode_ms: Some(2000.0),
            client_decode_ms: 2010.0,
            e2e_ms: 2150.0,
            chunk_itl_ms: vec![20.0, 19.0, 21.0, 20.0],
            prompt_tokens: Some(1000),
            cached_prompt_tokens: 500,
            completion_tokens: Some(100),
            ..Default::default()
        };
        let tel = TelemetrySummary {
            total_energy_joules: Some(200.0),
            total_power_mean_watts: Some(100.0),
            total_vram_peak_mib: 4096.0,
            ..Default::default()
        };
        let m = compute_trial_metrics(&[turn], 2200.0, 0.0, &tel);
        // Uncached prefill: 500 tokens / 0.05s = 10,000 tok/s
        assert!((m.prefill_tps - 10_000.0).abs() < 1e-3);
        // Gross prefill: 1000 / 0.05s = 20,000 tok/s
        assert!((m.gross_prefill_tps - 20_000.0).abs() < 1e-3);
        // Decode: 100 / 2.0s = 50 tok/s
        assert!((m.decode_tps - 50.0).abs() < 1e-3);
        // Tokens/Joule: 100 / 200J = 0.5
        assert!((m.tokens_per_joule.unwrap() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_metrics_edge_cases_and_aggregation() {
        use crate::models::{GpuSnapshot, TelemetrySample};
        use chrono::Utc;
        use std::path::PathBuf;

        // Empty / single-element math helpers
        assert_eq!(estimate_tokens_from_chars(0), 0);
        assert_eq!(estimate_tokens_from_chars(38), 10);
        assert_eq!(percentile(&[], 50.0), 0.0);
        assert_eq!(percentile(&[42.0], 95.0), 42.0);
        assert!((percentile(&[10.0, 20.0], 25.0) - 12.5).abs() < 1e-6);
        assert_eq!(mean(&[]), 0.0);
        assert_eq!(stddev(&[]), 0.0);
        assert_eq!(stddev(&[5.0]), 0.0);
        assert!(stddev(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]) > 2.0);
        assert_eq!(trapezoidal_energy_joules(&[(0.0, 100.0)]), None);

        // Empty telemetry summary
        let empty_tel = summarize_telemetry(&[], None);
        assert_eq!(empty_tel.sample_count, 0);

        // Multi-GPU telemetry summary (one GPU with power/temp/clk, one without)
        let s0 = TelemetrySample {
            timestamp_ms: 0,
            elapsed_ms: 0.0,
            cpu_util_pct: 10.0,
            ram_used_mib: 1000.0,
            ram_total_mib: 16000.0,
            swap_used_mib: 50.0,
            gpus: vec![
                GpuSnapshot {
                    index: 0,
                    uuid: None,
                    pci_bus_id: None,
                    name: "GPU0".into(),
                    vendor: "NVIDIA".into(),
                    vram_used_mib: 500.0,
                    vram_total_mib: 16384.0,
                    gpu_util_pct: 20.0,
                    mem_util_pct: 10.0,
                    power_watts: Some(50.0),
                    temp_celsius: Some(45.0),
                    gpu_clock_mhz: Some(1500),
                    mem_clock_mhz: Some(7000),
                },
                GpuSnapshot {
                    index: 1,
                    uuid: None,
                    pci_bus_id: None,
                    name: "GPU1".into(),
                    vendor: "AMD".into(),
                    vram_used_mib: 100.0,
                    vram_total_mib: 8192.0,
                    gpu_util_pct: 0.0,
                    mem_util_pct: 0.0,
                    power_watts: None,
                    temp_celsius: None,
                    gpu_clock_mhz: None,
                    mem_clock_mhz: None,
                },
            ],
        };
        let s1 = TelemetrySample {
            timestamp_ms: 2000,
            elapsed_ms: 2000.0,
            cpu_util_pct: 30.0,
            ram_used_mib: 1500.0,
            ram_total_mib: 16000.0,
            swap_used_mib: 100.0,
            gpus: vec![
                GpuSnapshot {
                    index: 0,
                    uuid: None,
                    pci_bus_id: None,
                    name: "GPU0".into(),
                    vendor: "NVIDIA".into(),
                    vram_used_mib: 2500.0,
                    vram_total_mib: 16384.0,
                    gpu_util_pct: 80.0,
                    mem_util_pct: 90.0,
                    power_watts: Some(150.0),
                    temp_celsius: Some(62.0),
                    gpu_clock_mhz: Some(1900),
                    mem_clock_mhz: Some(7000),
                },
                GpuSnapshot {
                    index: 1,
                    uuid: None,
                    pci_bus_id: None,
                    name: "GPU1".into(),
                    vendor: "AMD".into(),
                    vram_used_mib: 200.0,
                    vram_total_mib: 8192.0,
                    gpu_util_pct: 10.0,
                    mem_util_pct: 5.0,
                    power_watts: None,
                    temp_celsius: None,
                    gpu_clock_mhz: None,
                    mem_clock_mhz: None,
                },
            ],
        };
        let sum = summarize_telemetry(&[s0.clone(), s1], Some(&s0));
        assert_eq!(sum.sample_count, 2);
        assert_eq!(sum.gpus.len(), 2);
        assert!((sum.total_energy_joules.unwrap() - 200.0).abs() < 1e-3);
        assert!((sum.ram_delta_mib - 500.0).abs() < 1e-3);
        assert_eq!(sum.gpus[1].gpu_clock_mean_mhz, None);

        // Empty turns compute_trial_metrics
        let m_empty = compute_trial_metrics(&[], 500.0, 25.0, &sum);
        assert_eq!(m_empty.llm_turns, 0);
        assert_eq!(m_empty.mcp_tool_duration_ms, 25.0);

        // Heuristic fallback + proxy flag + single token TPOT
        let heuristic_turn = RawTurnCapture {
            ttft_ms: 50.0,
            client_decode_ms: 100.0,
            e2e_ms: 150.0,
            prompt_tokens: None,
            completion_tokens: None,
            prompt_chars: 38,
            content_chars: 1,
            reasoning_chars: 0,
            from_proxy: true,
            stop_reason: Some("stop".into()),
            ..Default::default()
        };
        let m_heur = compute_trial_metrics(&[heuristic_turn], 200.0, 10.0, &sum);
        assert_eq!(m_heur.token_count_source, TokenCountSource::EstimatedHeuristic);
        assert_eq!(m_heur.completion_tokens, 1);
        assert!((m_heur.tpot_ms - 100.0).abs() < 1e-6);

        // ProxyExact token source
        let proxy_turn = RawTurnCapture {
            ttft_ms: 40.0,
            engine_prefill_ms: Some(20.0),
            engine_decode_ms: Some(1000.0),
            e2e_ms: 1040.0,
            prompt_tokens: Some(100),
            cached_prompt_tokens: 100,
            completion_tokens: Some(50),
            from_proxy: true,
            ..Default::default()
        };
        let m_proxy = compute_trial_metrics(&[proxy_turn], 1050.0, 0.0, &sum);
        assert_eq!(m_proxy.token_count_source, TokenCountSource::ProxyExact);
        assert!((m_proxy.kv_cache_hit_ratio - 1.0).abs() < 1e-6);

        // Aggregation across succeeded + failed + warmup trials
        let mk_trial = |id: &str, model: &str, warmup: bool, status: TrialStatus, dec_tps: f64| {
            TrialResult {
                id: id.into(),
                run_id: "r1".into(),
                engine: EngineKind::Ollama,
                model_id: model.into(),
                config_name: "cfg".into(),
                harness_name: "direct".into(),
                prompt_id: "p1".into(),
                prompt_title: "P1".into(),
                iteration: 1,
                is_warmup: warmup,
                status,
                error_message: None,
                started_at: Utc::now(),
                finished_at: Utc::now(),
                metrics: TrialMetrics {
                    decode_tps: dec_tps,
                    prefill_tps: 1000.0,
                    ttft_ms: 50.0,
                    prompt_tokens: 100,
                    completion_tokens: (dec_tps as u64),
                    decode_duration_ms: 1000.0,
                    prefill_duration_ms: 100.0,
                    e2e_duration_ms: 1100.0,
                    tokens_per_watt: Some(2.0),
                    ..Default::default()
                },
                telemetry: sum.clone(),
                output_dir: PathBuf::from("/tmp/o"),
                workspace_dir: PathBuf::from("/tmp/w"),
                files_created: vec!["a.rs".into()],
                output_bytes_written: 10,
                response_preview: "hi".into(),
                recipe_json: "{}".into(),
                gpu_config: None,
            }
        };

        let trials = vec![
            mk_trial("w", "fast", true, TrialStatus::Succeeded, 999.0), // excluded
            mk_trial("t1", "fast", false, TrialStatus::Succeeded, 200.0),
            mk_trial("t2", "fast", false, TrialStatus::Failed, 0.0),
            mk_trial("t3", "slow", false, TrialStatus::Succeeded, 50.0),
        ];
        let agg = aggregate_trials(&trials);
        assert_eq!(agg.len(), 2);
        assert_eq!(agg[0].model_id, "fast");
        assert!((agg[0].success_rate_pct - 50.0).abs() < 1e-6);
        assert_eq!(agg[0].total_files_created, 1);
        assert_eq!(agg[1].model_id, "slow");
        assert!((agg[1].success_rate_pct - 100.0).abs() < 1e-6);
    }

    #[test]
    fn test_regression_100pct_cache_hit_startup_load_and_energy_subset() {
        let tel_with_energy = TelemetrySummary {
            total_energy_joules: Some(100.0),
            ..Default::default()
        };

        // 1. 100% KV cache hit must NOT inflate uncached prefill_tps into gross_prefill_tps
        let full_cache_turn = RawTurnCapture {
            ttft_ms: 10.0,
            engine_prefill_ms: Some(2.0),
            engine_decode_ms: Some(500.0),
            e2e_ms: 510.0,
            prompt_tokens: Some(1000),
            cached_prompt_tokens: 1000,
            completion_tokens: Some(50),
            ..Default::default()
        };
        let m_cached = compute_trial_metrics(&[full_cache_turn], 510.0, 0.0, &tel_with_energy);
        assert_eq!(m_cached.prefill_tps, 0.0);
        assert!((m_cached.gross_prefill_tps - 500_000.0).abs() < 1.0);

        // 2. Pre-started server load_duration_ms (vLLM/MLX) must NOT zero out fallback prefill_ms
        let vllm_turn = RawTurnCapture {
            load_duration_ms: Some(12_000.0),
            load_excluded_from_ttft: true,
            ttft_ms: 80.0,
            engine_prefill_ms: None,
            engine_decode_ms: None,
            client_decode_ms: 400.0,
            e2e_ms: 480.0,
            prompt_tokens: Some(400),
            completion_tokens: Some(21),
            ..Default::default()
        };
        let m_vllm = compute_trial_metrics(&[vllm_turn], 480.0, 0.0, &tel_with_energy);
        assert!((m_vllm.prefill_duration_ms - 80.0).abs() < 1e-6);
        assert!((m_vllm.prefill_tps - 5000.0).abs() < 1e-3);
        assert!((m_vllm.tpot_ms - 20.0).abs() < 1e-6); // 400ms / (21 - 1)

        // 3. agg_tokens_per_joule must only count completion tokens from trials that have energy
        use chrono::Utc;
        use std::path::PathBuf;
        let mk = |id: &str, toks: u64, energy: Option<f64>| TrialResult {
            id: id.into(),
            run_id: "r1".into(),
            engine: EngineKind::LlamaCpp,
            model_id: "m".into(),
            config_name: "c".into(),
            harness_name: "direct".into(),
            prompt_id: id.into(),
            prompt_title: id.into(),
            iteration: 1,
            is_warmup: false,
            status: TrialStatus::Succeeded,
            error_message: None,
            started_at: Utc::now(),
            finished_at: Utc::now(),
            metrics: TrialMetrics {
                prompt_tokens: 100,
                cached_prompt_tokens: 100,
                completion_tokens: toks,
                prefill_duration_ms: 5.0,
                decode_duration_ms: 1000.0,
                e2e_duration_ms: 1005.0,
                ..Default::default()
            },
            telemetry: TelemetrySummary {
                total_energy_joules: energy,
                ..Default::default()
            },
            output_dir: PathBuf::from("/tmp/o"),
            workspace_dir: PathBuf::from("/tmp/w"),
            files_created: Vec::new(),
            output_bytes_written: 0,
            response_preview: String::new(),
            recipe_json: "{}".into(),
            gpu_config: None,
        };
        let agg = aggregate_trials(&[mk("t1", 50, Some(100.0)), mk("t2", 500, None)]);
        assert_eq!(agg.len(), 1);
        // 50 / 100 = 0.5 tok/J (NOT (50+500)/100 = 5.5)
        assert!((agg[0].agg_tokens_per_joule.unwrap() - 0.5).abs() < 1e-6);
        // All prompt tokens cached => weighted_prefill_tps must be 0.0
        assert_eq!(agg[0].weighted_prefill_tps, 0.0);
    }

    #[test]
    fn test_gpu_isolation_audit_and_cold_load_aggregation() {
        use crate::models::{GpuRunConfig, GpuSelectionMode, GpuTelemetrySummary};
        use chrono::Utc;
        use std::path::PathBuf;

        let tel = TelemetrySummary {
            gpus: vec![
                GpuTelemetrySummary {
                    index: 0,
                    name: "RTX 3080 Ti".into(),
                    vram_baseline_mib: 500.0,
                    vram_peak_mib: 9200.0,
                    vram_mean_mib: 9000.0,
                    vram_delta_mib: 8700.0,
                    vram_total_mib: 16384.0,
                    gpu_util_mean_pct: 92.0,
                    gpu_util_peak_pct: 100.0,
                    mem_util_mean_pct: 80.0,
                    mem_util_peak_pct: 95.0,
                    power_mean_watts: Some(140.0),
                    power_peak_watts: Some(150.0),
                    energy_joules: Some(280.0),
                    temp_peak_celsius: Some(74.0),
                    gpu_clock_mean_mhz: Some(1650.0),
                },
                GpuTelemetrySummary {
                    index: 1,
                    name: "RTX 3090".into(),
                    vram_baseline_mib: 120.0,
                    vram_peak_mib: 122.0,
                    vram_mean_mib: 121.0,
                    vram_delta_mib: 2.0,
                    vram_total_mib: 24576.0,
                    gpu_util_mean_pct: 0.0,
                    gpu_util_peak_pct: 1.0,
                    mem_util_mean_pct: 0.0,
                    mem_util_peak_pct: 0.0,
                    power_mean_watts: Some(7.0),
                    power_peak_watts: Some(8.0),
                    energy_joules: Some(14.0),
                    temp_peak_celsius: Some(36.0),
                    gpu_clock_mean_mhz: Some(210.0),
                },
            ],
            total_vram_peak_mib: 9322.0,
            total_energy_joules: Some(294.0),
            ..Default::default()
        };

        let gpu0_cfg = GpuRunConfig {
            profile_name: "gpu0-rtx3080ti".into(),
            mode: GpuSelectionMode::Single,
            gpu_indices: vec![0],
            ..Default::default()
        };
        let mut m = TrialMetrics::default();
        apply_gpu_isolation_audit(&mut m, &tel, Some(&gpu0_cfg));
        assert!((m.non_selected_gpu_max_vram_delta_mib.unwrap() - 2.0).abs() < 1e-6);
        assert!((m.non_selected_gpu_max_util_pct.unwrap() - 1.0).abs() < 1e-6);

        // Multi-GPU covering all GPUs has no non-selected GPU
        let multi_cfg = GpuRunConfig {
            profile_name: "multi-gpu".into(),
            mode: GpuSelectionMode::Multi,
            gpu_indices: vec![0, 1],
            ..Default::default()
        };
        let mut m_multi = TrialMetrics::default();
        apply_gpu_isolation_audit(&mut m_multi, &tel, Some(&multi_cfg));
        assert_eq!(m_multi.non_selected_gpu_max_vram_delta_mib, None);
        assert_eq!(m_multi.non_selected_gpu_max_util_pct, None);

        // Warmup captures cold load + server startup, measured trial captures steady-state throughput
        let warmup = TrialResult {
            id: "w1".into(),
            run_id: "r_iso".into(),
            engine: EngineKind::Ollama,
            model_id: "gemma4:e2b".into(),
            config_name: "gpu0-rtx3080ti".into(),
            harness_name: "direct".into(),
            prompt_id: "warmup_1".into(),
            prompt_title: "Warmup".into(),
            iteration: 1,
            is_warmup: true,
            status: TrialStatus::Succeeded,
            error_message: None,
            started_at: Utc::now(),
            finished_at: Utc::now(),
            metrics: TrialMetrics {
                server_startup_ms: 420.0,
                load_duration_ms: 1850.0,
                completion_tokens: 1,
                decode_duration_ms: 50.0,
                ..Default::default()
            },
            telemetry: tel.clone(),
            output_dir: PathBuf::from("/tmp/o"),
            workspace_dir: PathBuf::from("/tmp/w"),
            files_created: Vec::new(),
            output_bytes_written: 0,
            response_preview: String::new(),
            recipe_json: "{}".into(),
            gpu_config: Some(gpu0_cfg.clone()),
        };
        let mut measured = warmup.clone();
        measured.id = "t1".into();
        measured.prompt_id = "p1".into();
        measured.is_warmup = false;
        measured.metrics = TrialMetrics {
            server_startup_ms: 0.0,
            load_duration_ms: 12.0,
            prompt_tokens: 200,
            completion_tokens: 200,
            prefill_duration_ms: 100.0,
            decode_duration_ms: 2000.0,
            e2e_duration_ms: 2100.0,
            non_selected_gpu_max_vram_delta_mib: Some(2.0),
            non_selected_gpu_max_util_pct: Some(1.0),
            ..Default::default()
        };

        let agg = aggregate_trials(&[warmup, measured]);
        assert_eq!(agg.len(), 1);
        assert_eq!(agg[0].trials_succeeded, 1);
        assert_eq!(agg[0].gpu_profile, "gpu0-rtx3080ti");
        assert_eq!(agg[0].selected_gpus, vec![0]);
        assert!((agg[0].cold_load_duration_ms - 1850.0).abs() < 1e-6);
        assert!((agg[0].server_startup_ms - 420.0).abs() < 1e-6);
        assert!((agg[0].non_selected_gpu_max_vram_delta_mib.unwrap() - 2.0).abs() < 1e-6);
    }
}
