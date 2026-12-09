//! Zero-dependency lightweight kernel auto-tuner (`~/.cipanion/autotune_v1.json`).
//!
//! Runs a fast hardware micro-benchmark across CPU decode thread/chunk granularity, Apple Metal
//! threadgroup/simdgroup dispatch, and real on-GPU NVIDIA CUDA PTX block/warp geometry (`2/4/8` warps
//! + `dp4a`), caching the winning [`AutoTuneProfile`] keyed by host hardware fingerprint.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use cipanion_core::GgmlType;

use crate::backend::ComputeEngine;
use crate::cuda::CudaDispatchConfig;
use crate::metal::MetalDispatchConfig;
use crate::quant::{quantize_f32_to_q8_0, row_byte_size};

/// Measured bandwidth result for one candidate kernel dispatch configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct AutoTuneCandidate {
    pub label: String,
    pub decode_threads: usize,
    pub rows_per_chunk: usize,
    pub metal_threads_per_tg: usize,
    pub cuda_warps_per_cta: u32,
    pub cuda_prefer_dp4a: bool,
    pub cuda_tc_min_batch: usize,
    pub gbps: f64,
    pub elapsed_ms: f64,
}

/// Persisted winning kernel configuration for the current machine.
#[derive(Debug, Clone, PartialEq)]
pub struct AutoTuneProfile {
    pub hardware_fingerprint: String,
    pub backend: String,
    pub cpu_decode_threads: usize,
    pub cpu_rows_per_chunk: usize,
    pub metal_threads_per_tg: usize,
    pub cuda_warps_per_cta: u32,
    pub cuda_prefer_dp4a: bool,
    pub cuda_tc_min_batch: usize,
    pub cuda_tc_strip_mib: usize,
    pub cuda_measured_gbps: f64,
    pub gpu_min_ops: usize,
    pub measured_gbps: f64,
    pub tuned_in_ms: u64,
    pub candidates: Vec<AutoTuneCandidate>,
}

impl AutoTuneProfile {
    /// Applies this profile's tuned parameters to a live [`ComputeEngine`].
    pub fn apply_to_engine(&self, engine: &ComputeEngine) {
        engine.set_tuned_decode_threads(self.cpu_decode_threads);
        engine.set_tuned_rows_per_chunk(self.cpu_rows_per_chunk);
        if let Some(metal) = engine.metal_accelerator() {
            metal.set_dispatch_config(MetalDispatchConfig {
                threads_per_tg: self.metal_threads_per_tg,
                use_simdgroup: self.metal_threads_per_tg >= 128,
            });
        }
        if let Some(cuda) = engine.cuda_accelerator() {
            cuda.set_dispatch_config(CudaDispatchConfig {
                matvec_warps_per_cta: self.cuda_warps_per_cta,
                prefer_dp4a: self.cuda_prefer_dp4a,
                tc_min_batch: self.cuda_tc_min_batch,
                tc_strip_mib: self.cuda_tc_strip_mib,
            });
        }
        engine.set_autotune_profile(self.clone());
    }

    /// Serializes this profile into clean indented JSON (zero external deps).
    pub fn to_json(&self) -> String {
        let mut out = String::from("{\n");
        out.push_str(&format!(
            "  \"hardware_fingerprint\": {},\n",
            escape_json_str(&self.hardware_fingerprint)
        ));
        out.push_str(&format!(
            "  \"backend\": {},\n",
            escape_json_str(&self.backend)
        ));
        out.push_str(&format!(
            "  \"cpu_decode_threads\": {},\n",
            self.cpu_decode_threads
        ));
        out.push_str(&format!(
            "  \"cpu_rows_per_chunk\": {},\n",
            self.cpu_rows_per_chunk
        ));
        out.push_str(&format!(
            "  \"metal_threads_per_tg\": {},\n",
            self.metal_threads_per_tg
        ));
        out.push_str(&format!(
            "  \"cuda_warps_per_cta\": {},\n",
            self.cuda_warps_per_cta
        ));
        out.push_str(&format!(
            "  \"cuda_prefer_dp4a\": {},\n",
            self.cuda_prefer_dp4a
        ));
        out.push_str(&format!(
            "  \"cuda_tc_min_batch\": {},\n",
            self.cuda_tc_min_batch
        ));
        out.push_str(&format!(
            "  \"cuda_tc_strip_mib\": {},\n",
            self.cuda_tc_strip_mib
        ));
        out.push_str(&format!(
            "  \"cuda_measured_gbps\": {:.3},\n",
            self.cuda_measured_gbps
        ));
        out.push_str(&format!("  \"gpu_min_ops\": {},\n", self.gpu_min_ops));
        out.push_str(&format!("  \"measured_gbps\": {:.3},\n", self.measured_gbps));
        out.push_str(&format!("  \"tuned_in_ms\": {},\n", self.tuned_in_ms));
        out.push_str("  \"candidates\": [");
        if self.candidates.is_empty() {
            out.push_str("]\n");
        } else {
            out.push('\n');
            for (idx, c) in self.candidates.iter().enumerate() {
                out.push_str("    {");
                out.push_str(&format!("\"label\": {}, ", escape_json_str(&c.label)));
                out.push_str(&format!("\"decode_threads\": {}, ", c.decode_threads));
                out.push_str(&format!("\"rows_per_chunk\": {}, ", c.rows_per_chunk));
                out.push_str(&format!(
                    "\"metal_threads_per_tg\": {}, ",
                    c.metal_threads_per_tg
                ));
                out.push_str(&format!("\"cuda_warps_per_cta\": {}, ", c.cuda_warps_per_cta));
                out.push_str(&format!("\"cuda_prefer_dp4a\": {}, ", c.cuda_prefer_dp4a));
                out.push_str(&format!("\"cuda_tc_min_batch\": {}, ", c.cuda_tc_min_batch));
                out.push_str(&format!("\"gbps\": {:.3}, ", c.gbps));
                out.push_str(&format!("\"elapsed_ms\": {:.3}", c.elapsed_ms));
                out.push('}');
                if idx + 1 < self.candidates.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str("  ]\n");
        }
        out.push('}');
        out
    }
}

/// Computes a stable host hardware fingerprint combining OS, arch, SIMD ISA, threads, and active backend.
pub fn compute_hardware_fingerprint(engine: &ComputeEngine) -> String {
    format!(
        "{}-{}-{}-t{}-{}",
        env::consts::OS,
        env::consts::ARCH,
        engine.simd_isa(),
        engine.num_threads(),
        engine.active_backend_label()
    )
}

/// Default cache path: `~/.cipanion/autotune_v1.json`.
pub fn default_autotune_path() -> PathBuf {
    let home = env::var("USERPROFILE")
        .or_else(|_| env::var("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| env::temp_dir());
    home.join(".cipanion").join("autotune_v1.json")
}

/// Runs a fast micro-benchmark across CPU/Metal/CUDA PTX configurations (`warps_per_cta`, `dp4a`,
/// Tensor Core batch/strip thresholds) and applies the fastest settings to `engine`.
pub fn run_quick_autotune(engine: &ComputeEngine) -> AutoTuneProfile {
    let tune_start = Instant::now();
    const ROWS: usize = 1024;
    const COLS: usize = 2048;
    let row_stride = row_byte_size(GgmlType::Q8_0, COLS).unwrap_or(COLS);
    let mut weight_bytes = vec![0u8; ROWS * row_stride];
    let mut row_f32 = vec![0.05f32; COLS];
    for (c, slot) in row_f32.iter_mut().enumerate() {
        *slot = ((c % 19) as f32 - 9.0) * 0.02;
    }
    let mut sample_row = vec![0u8; row_stride];
    let _ = quantize_f32_to_q8_0(&row_f32, &mut sample_row);
    for r in 0..ROWS {
        let off = r * row_stride;
        weight_bytes[off..off + sample_row.len()].copy_from_slice(&sample_row);
    }
    let x: Vec<f32> = (0..COLS).map(|i| ((i % 13) as f32 - 6.0) * 0.03).collect();
    let mut out = vec![0.0f32; ROWS];

    let total_bytes = (weight_bytes.len() + x.len() * 4) as f64;
    let max_threads = engine.num_threads().max(1);
    let default_decode = engine.decode_threads().max(1);

    let mut thread_choices = vec![default_decode, max_threads];
    if max_threads >= 4 {
        thread_choices.push((max_threads / 2).max(1));
    }
    thread_choices.sort_unstable();
    thread_choices.dedup();

    let mut chunk_choices = vec![0usize, 32, 64, 128];
    chunk_choices.sort_unstable();
    chunk_choices.dedup();

    let metal_choices: Vec<usize> = if engine.metal_accelerator().is_some() {
        vec![32, 128]
    } else {
        vec![0]
    };

    let mut candidates = Vec::new();
    let mut best_cuda_cfg = CudaDispatchConfig::default();
    let mut best_cuda_gbps = 0.0f64;

    // 1. Real per-GPU NVIDIA CUDA PTX MatVec Auto-Tuner (2048 x 4096 Q8_0 stresses true VRAM bandwidth).
    if let Some(cuda) = engine.cuda_accelerator() {
        const GPU_ROWS: usize = 2048;
        const GPU_COLS: usize = 4096;
        let gpu_stride = row_byte_size(GgmlType::Q8_0, GPU_COLS).unwrap_or(GPU_COLS);
        let mut gpu_w = vec![0u8; GPU_ROWS * gpu_stride];
        let gpu_row_f32: Vec<f32> = (0..GPU_COLS)
            .map(|c| ((c % 23) as f32 - 11.0) * 0.02)
            .collect();
        let mut gpu_sample_row = vec![0u8; gpu_stride];
        let _ = quantize_f32_to_q8_0(&gpu_row_f32, &mut gpu_sample_row);
        for r in 0..GPU_ROWS {
            let off = r * gpu_stride;
            gpu_w[off..off + gpu_sample_row.len()].copy_from_slice(&gpu_sample_row);
        }
        let gpu_x: Vec<f32> = (0..GPU_COLS)
            .map(|c| ((c % 17) as f32 - 8.0) * 0.03)
            .collect();
        let vram_gib = cuda.vram_total_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        let tc_strip_mib = if vram_gib <= 8.5 {
            16
        } else if vram_gib <= 16.5 {
            32
        } else {
            64
        };
        let tc_min_batch = 16;

        for &warps in &[2u32, 4u32, 8u32] {
            for &prefer_dp4a in &[true, false] {
                let cfg = CudaDispatchConfig {
                    matvec_warps_per_cta: warps,
                    prefer_dp4a,
                    tc_min_batch,
                    tc_strip_mib,
                };
                if let Ok((gbps, ms)) = cuda.benchmark_matvec_config(
                    cfg,
                    GgmlType::Q8_0,
                    &gpu_w,
                    GPU_ROWS,
                    GPU_COLS,
                    &gpu_x,
                    8,
                ) {
                    let label = format!(
                        "cuda_w{warps}_{}",
                        if prefer_dp4a { "dp4a" } else { "f32" }
                    );
                    if gbps > best_cuda_gbps {
                        best_cuda_gbps = gbps;
                        best_cuda_cfg = cfg;
                    }
                    candidates.push(AutoTuneCandidate {
                        label,
                        decode_threads: default_decode,
                        rows_per_chunk: 0,
                        metal_threads_per_tg: 0,
                        cuda_warps_per_cta: warps,
                        cuda_prefer_dp4a: prefer_dp4a,
                        cuda_tc_min_batch: tc_min_batch,
                        gbps,
                        elapsed_ms: ms,
                    });
                }
            }
        }
    }

    // 2. CPU / Apple Metal kernel micro-benchmark (fast <= 120ms budget).
    let _ = engine.matvec(&weight_bytes, GgmlType::Q8_0, ROWS, COLS, &x, &mut out);
    let budget_limit_ms = 220.0f64;

    'outer: for &mt in &metal_choices {
        if let Some(metal) = engine.metal_accelerator() {
            metal.set_dispatch_config(MetalDispatchConfig {
                threads_per_tg: mt,
                use_simdgroup: mt >= 128,
            });
        }
        for &th in &thread_choices {
            engine.set_tuned_decode_threads(th);
            for &ch in &chunk_choices {
                if candidates.len() >= 18
                    || tune_start.elapsed().as_secs_f64() * 1000.0 >= budget_limit_ms
                {
                    break 'outer;
                }
                engine.set_tuned_rows_per_chunk(ch);

                let iters = 4usize;
                let t0 = Instant::now();
                for _ in 0..iters {
                    let _ = engine.matvec(&weight_bytes, GgmlType::Q8_0, ROWS, COLS, &x, &mut out);
                }
                let dt_secs = t0.elapsed().as_secs_f64().max(1e-7);
                let gbps = (total_bytes * (iters as f64)) / dt_secs / 1e9;
                let label = if mt > 0 {
                    format!("metal_tg{mt}_t{th}_c{ch}")
                } else if ch == 0 {
                    format!("t{th}_balanced")
                } else {
                    format!("t{th}_chunk{ch}")
                };
                candidates.push(AutoTuneCandidate {
                    label,
                    decode_threads: th,
                    rows_per_chunk: ch,
                    metal_threads_per_tg: mt,
                    cuda_warps_per_cta: best_cuda_cfg.matvec_warps_per_cta,
                    cuda_prefer_dp4a: best_cuda_cfg.prefer_dp4a,
                    cuda_tc_min_batch: best_cuda_cfg.tc_min_batch,
                    gbps,
                    elapsed_ms: dt_secs * 1000.0,
                });
            }
        }
    }

    let best_host = candidates
        .iter()
        .filter(|c| !c.label.starts_with("cuda_"))
        .max_by(|a, b| a.gbps.total_cmp(&b.gbps))
        .cloned();
    let best_overall = candidates
        .iter()
        .max_by(|a, b| a.gbps.total_cmp(&b.gbps))
        .cloned()
        .unwrap_or(AutoTuneCandidate {
            label: "default".to_owned(),
            decode_threads: default_decode,
            rows_per_chunk: 0,
            metal_threads_per_tg: 128,
            cuda_warps_per_cta: 4,
            cuda_prefer_dp4a: true,
            cuda_tc_min_batch: 32,
            gbps: 0.0,
            elapsed_ms: 0.0,
        });
    let host_choice = best_host.as_ref().unwrap_or(&best_overall);

    let profile = AutoTuneProfile {
        hardware_fingerprint: compute_hardware_fingerprint(engine),
        backend: engine.active_backend_label(),
        cpu_decode_threads: host_choice.decode_threads,
        cpu_rows_per_chunk: host_choice.rows_per_chunk,
        metal_threads_per_tg: if host_choice.metal_threads_per_tg == 0 {
            128
        } else {
            host_choice.metal_threads_per_tg
        },
        cuda_warps_per_cta: best_cuda_cfg.matvec_warps_per_cta,
        cuda_prefer_dp4a: best_cuda_cfg.prefer_dp4a,
        cuda_tc_min_batch: best_cuda_cfg.tc_min_batch,
        cuda_tc_strip_mib: best_cuda_cfg.tc_strip_mib,
        cuda_measured_gbps: best_cuda_gbps,
        gpu_min_ops: engine.gpu_min_ops(),
        measured_gbps: best_overall.gbps.max(best_cuda_gbps),
        tuned_in_ms: tune_start.elapsed().as_millis().max(1) as u64,
        candidates,
    };
    profile.apply_to_engine(engine);
    profile
}

/// Loads a cached [`AutoTuneProfile`] from `path` if it exists and matches `expected_fingerprint`.
pub fn load_cached_autotune_at(path: &Path, expected_fingerprint: &str) -> Option<AutoTuneProfile> {
    let raw = fs::read_to_string(path).ok()?;
    let fp = extract_json_str(&raw, "hardware_fingerprint")?;
    if fp != expected_fingerprint {
        return None;
    }
    let backend = extract_json_str(&raw, "backend").unwrap_or_default();
    let cpu_decode_threads = extract_json_u64(&raw, "cpu_decode_threads")? as usize;
    let cpu_rows_per_chunk = extract_json_u64(&raw, "cpu_rows_per_chunk")? as usize;
    let metal_threads_per_tg = extract_json_u64(&raw, "metal_threads_per_tg").unwrap_or(128) as usize;
    let cuda_warps_per_cta = extract_json_u64(&raw, "cuda_warps_per_cta").unwrap_or(4) as u32;
    let cuda_prefer_dp4a = extract_json_bool(&raw, "cuda_prefer_dp4a").unwrap_or(true);
    let cuda_tc_min_batch = extract_json_u64(&raw, "cuda_tc_min_batch").unwrap_or(32) as usize;
    let cuda_tc_strip_mib = extract_json_u64(&raw, "cuda_tc_strip_mib").unwrap_or(32) as usize;
    let cuda_measured_gbps = extract_json_f64(&raw, "cuda_measured_gbps").unwrap_or(0.0);
    let gpu_min_ops = extract_json_u64(&raw, "gpu_min_ops").unwrap_or(32_768) as usize;
    let measured_gbps = extract_json_f64(&raw, "measured_gbps").unwrap_or(0.0);
    let tuned_in_ms = extract_json_u64(&raw, "tuned_in_ms").unwrap_or(0);

    Some(AutoTuneProfile {
        hardware_fingerprint: fp,
        backend,
        cpu_decode_threads,
        cpu_rows_per_chunk,
        metal_threads_per_tg,
        cuda_warps_per_cta,
        cuda_prefer_dp4a,
        cuda_tc_min_batch,
        cuda_tc_strip_mib,
        cuda_measured_gbps,
        gpu_min_ops,
        measured_gbps,
        tuned_in_ms,
        candidates: Vec::new(),
    })
}

pub fn load_cached_autotune(engine: &ComputeEngine) -> Option<AutoTuneProfile> {
    let fp = compute_hardware_fingerprint(engine);
    load_cached_autotune_at(&default_autotune_path(), &fp)
}

pub fn save_cached_autotune_at(path: &Path, profile: &AutoTuneProfile) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, profile.to_json())
}

pub fn save_cached_autotune(profile: &AutoTuneProfile) -> std::io::Result<()> {
    save_cached_autotune_at(&default_autotune_path(), profile)
}

/// Returns cached [`AutoTuneProfile`] if `force == false` and hardware matches, otherwise runs
/// [`run_quick_autotune`], applies it to `engine`, and persists `~/.cipanion/autotune_v1.json`.
pub fn load_or_run_autotune(engine: &ComputeEngine, force: bool) -> AutoTuneProfile {
    if !force && let Some(cached) = load_cached_autotune(engine) {
        cached.apply_to_engine(engine);
        return cached;
    }
    let profile = run_quick_autotune(engine);
    let _ = save_cached_autotune(&profile);
    profile
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn extract_json_str(raw: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let pos = raw.find(&pat)?;
    let rest = &raw[pos + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let after = after.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = after.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => out.push(other),
            },
            other => out.push(other),
        }
    }
    None
}

fn extract_json_f64(raw: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\"");
    let pos = raw.find(&pat)?;
    let rest = &raw[pos + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let end = after
        .find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-' && c != 'e' && c != 'E')
        .unwrap_or(after.len());
    after[..end].parse::<f64>().ok()
}

fn extract_json_u64(raw: &str, key: &str) -> Option<u64> {
    let pat = format!("\"{key}\"");
    let pos = raw.find(&pat)?;
    let rest = &raw[pos + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let end = after
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(after.len());
    after[..end].parse::<u64>().ok()
}

fn extract_json_bool(raw: &str, key: &str) -> Option<bool> {
    let pat = format!("\"{key}\"");
    let pos = raw.find(&pat)?;
    let rest = &raw[pos + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    if after.starts_with("true") {
        Some(true)
    } else if after.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ComputeConfig;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn quick_autotune_produces_valid_gbps_and_roundtrips_json() {
        let engine = ComputeEngine::new(ComputeConfig {
            use_gpu: false,
            ..ComputeConfig::default()
        });
        let profile = run_quick_autotune(&engine);
        assert!(profile.measured_gbps > 0.0);
        assert!(profile.cpu_decode_threads >= 1);
        assert!(!profile.candidates.is_empty());

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = env::temp_dir().join(format!("cipanion_autotune_{nanos}"));
        let file = dir.join("autotune_v1.json");
        save_cached_autotune_at(&file, &profile).expect("save autotune cache");

        let loaded = load_cached_autotune_at(&file, &profile.hardware_fingerprint)
            .expect("load matching fingerprint");
        assert_eq!(loaded.cpu_decode_threads, profile.cpu_decode_threads);
        assert_eq!(loaded.cpu_rows_per_chunk, profile.cpu_rows_per_chunk);
        assert_eq!(loaded.backend, profile.backend);

        assert!(load_cached_autotune_at(&file, "different-machine").is_none());
        let _ = fs::remove_dir_all(&dir);
    }
}
