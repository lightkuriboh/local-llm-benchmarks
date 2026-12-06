use crate::models::{
    AggregatedMetrics, EngineKind, GpuTelemetrySummary, TelemetrySample, TelemetrySummary,
    TokenCountSource, TrialMetrics, TrialResult, TrialStatus,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Raw timing & token capture from either direct streaming or the local intercepting proxy.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RawTurnCapture {
    pub load_duration_ms: Option<f64>,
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

/// Compute linear-interpolated percentile (p in 0.0..=100.0) over a slice.
pub fn percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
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
    let mut stop_reason = None;

    for t in turns {
        let l = t.load_duration_ms.unwrap_or(0.0);
        load_ms += l;
        let p_ms = t
            .engine_prefill_ms
            .unwrap_or_else(|| (t.ttft_ms - l).max(0.0));
        prefill_ms += p_ms;
        let d_ms = t.engine_decode_ms.unwrap_or(t.client_decode_ms).max(0.0);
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
    let e2e_duration_ms = trial_wall_ms.max(llm_e2e_sum_ms);
    let harness_overhead_ms = (e2e_duration_ms - llm_e2e_sum_ms - mcp_tool_duration_ms).max(0.0);

    let uncached_prompt_tokens = prompt_tokens.saturating_sub(cached_prompt_tokens);
    let prefill_tps = if prefill_ms > 0.0 && uncached_prompt_tokens > 0 {
        (uncached_prompt_tokens as f64) / (prefill_ms / 1000.0)
    } else if prefill_ms > 0.0 && prompt_tokens > 0 {
        (prompt_tokens as f64) / (prefill_ms / 1000.0)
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
    let tpot_ms = if completion_tokens > 1 {
        decode_ms / ((completion_tokens - 1) as f64)
    } else if completion_tokens == 1 {
        decode_ms
    } else {
        0.0
    };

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
        ttft_ms,
        prefill_duration_ms: prefill_ms,
        decode_duration_ms: decode_ms,
        e2e_duration_ms,
        harness_overhead_ms,
        mcp_tool_duration_ms,
        tpot_ms,
        itl_mean_ms: mean(&all_itl),
        itl_p50_ms: percentile(&all_itl, 50.0),
        itl_p95_ms: percentile(&all_itl, 95.0),
        itl_p99_ms: percentile(&all_itl, 99.0),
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
    }
}

/// Group trial results by `(engine, model_id, config_name, harness_name)` (excluding warmups)
/// and compute aggregated suite metrics across all prompts.
pub fn aggregate_trials(trials: &[TrialResult]) -> Vec<AggregatedMetrics> {
    let mut groups: BTreeMap<(String, String, String, String), (EngineKind, Vec<&TrialResult>)> =
        BTreeMap::new();

    for t in trials.iter().filter(|t| !t.is_warmup) {
        let key = (
            t.engine.as_str().to_string(),
            t.model_id.clone(),
            t.config_name.clone(),
            t.harness_name.clone(),
        );
        groups
            .entry(key)
            .or_insert_with(|| (t.engine, Vec::new()))
            .1
            .push(t);
    }

    let mut out = Vec::new();
    for ((_, model_id, config_name, harness_name), (engine, items)) in groups {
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

        let decode_tps_vals: Vec<f64> = succeeded.iter().map(|t| t.metrics.decode_tps).collect();
        let prefill_tps_vals: Vec<f64> = succeeded.iter().map(|t| t.metrics.prefill_tps).collect();
        let ttft_vals: Vec<f64> = succeeded.iter().map(|t| t.metrics.ttft_ms).collect();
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
        } else if total_prefill_s > 0.0 {
            (total_prompt_tokens as f64) / total_prefill_s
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

        let energy_vals: Vec<f64> = succeeded
            .iter()
            .filter_map(|t| t.telemetry.total_energy_joules)
            .collect();
        let total_energy_joules = if energy_vals.is_empty() {
            None
        } else {
            Some(energy_vals.iter().sum::<f64>())
        };
        let agg_tokens_per_joule = total_energy_joules.and_then(|j| {
            if j > 0.0 && total_completion_tokens > 0 {
                Some((total_completion_tokens as f64) / j)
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

        let total_files_created: usize = succeeded.iter().map(|t| t.files_created.len()).sum();

        out.push(AggregatedMetrics {
            engine,
            model_id,
            config_name,
            harness_name,
            trials_attempted: attempted,
            trials_succeeded: succ_count,
            success_rate_pct,
            weighted_decode_tps,
            weighted_prefill_tps,
            weighted_e2e_tps,
            mean_decode_tps: mean(&decode_tps_vals),
            p50_decode_tps: percentile(&decode_tps_vals, 50.0),
            p95_decode_tps: percentile(&decode_tps_vals, 95.0),
            min_decode_tps: decode_tps_vals
                .iter()
                .copied()
                .reduce(f64::min)
                .unwrap_or(0.0),
            max_decode_tps: decode_tps_vals
                .iter()
                .copied()
                .reduce(f64::max)
                .unwrap_or(0.0),
            stddev_decode_tps: stddev(&decode_tps_vals),
            mean_prefill_tps: mean(&prefill_tps_vals),
            mean_ttft_ms: mean(&ttft_vals),
            p50_ttft_ms: percentile(&ttft_vals, 50.0),
            p95_ttft_ms: percentile(&ttft_vals, 95.0),
            mean_itl_p95_ms: mean(&itl_p95_vals),
            mean_load_duration_ms: mean(&load_vals),
            total_e2e_duration_ms: total_e2e_ms,
            total_prompt_tokens,
            total_cached_prompt_tokens,
            total_completion_tokens,
            peak_vram_mib,
            peak_gpu_util_pct,
            total_energy_joules,
            agg_tokens_per_joule,
            mean_tokens_per_watt,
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
}
