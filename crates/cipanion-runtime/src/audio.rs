//! Pure-Rust zero-dependency **Offline Whisper Speech-to-Text (`STT`)** engine.
//!
//! Decodes WAV PCM audio (8/16/24/32-bit int & IEEE float, any sample rate/channel count) to
//! 16 kHz mono, computes exact 80/128-bin Whisper log-Mel spectrograms, loads standard
//! `whisper.cpp` GGML models (`ggml-*.bin`), and runs Transformer encoder-decoder inference
//! locally via `cipanion-compute` quantized dot-product & matrix kernels.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;

use cipanion_compute::quant::{dequantize_row, dot_f32, row_byte_size, vec_dot_row};
use cipanion_compute::ComputeEngine;
use cipanion_core::GgmlType;

use crate::error::{Result, RuntimeError};

/// Whisper audio front-end constants matching OpenAI / whisper.cpp.
pub const WHISPER_SAMPLE_RATE: usize = 16_000;
pub const WHISPER_N_FFT: usize = 400;
pub const WHISPER_HOP_LENGTH: usize = 160;
pub const WHISPER_N_FFT_BINS: usize = WHISPER_N_FFT / 2 + 1; // 201
pub const WHISPER_CHUNK_SECS: usize = 30;
pub const WHISPER_CHUNK_SAMPLES: usize = WHISPER_SAMPLE_RATE * WHISPER_CHUNK_SECS; // 480_000
pub const WHISPER_CHUNK_FRAMES: usize = WHISPER_CHUNK_SAMPLES / WHISPER_HOP_LENGTH; // 3000

const GGML_FILE_MAGIC: u32 = 0x6767_6d6c; // "lmgg" little-endian

/// Official Whisper multilingual language code order (indices `0..99`, plus `yue` at `99` for v3).
pub const WHISPER_LANGUAGES: &[&str] = &[
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv",
    "it", "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no",
    "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr",
    "az", "sl", "kn", "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw",
    "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu",
    "am", "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl",
    "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su", "yue",
];

#[derive(Debug, Clone)]
pub struct LocalWhisperModel {
    pub id: String,
    pub name: String,
    pub filename: String,
    pub path: String,
    pub size_bytes: u64,
    pub variant: &'static str,
    pub kind: &'static str, // "whisper" | "qwen3-asr"
    pub mmproj_path: Option<String>,
}

#[derive(Debug, Clone)]
pub struct TranscriptionSegment {
    pub start_secs: f32,
    pub end_secs: f32,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct TranscriptionResult {
    pub text: String,
    pub language: String,
    pub duration_secs: f32,
    pub transcribe_ms: u64,
    pub rtf: f32,
    pub model_name: String,
    pub segments: Vec<TranscriptionSegment>,
}

/// Returns `true` if `filename` matches a supported Qwen3-ASR primary `.gguf` checkpoint.
pub fn is_qwen3_asr_filename(filename: &str) -> bool {
    let lower = filename.to_ascii_lowercase();
    let base = Path::new(&lower)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&lower);
    base.ends_with(".gguf")
        && (base.contains("qwen3-asr") || base.contains("qwen3_asr"))
        && !base.starts_with("mmproj")
        && !base.contains("-mmproj")
        && !base.contains("_mmproj")
}

/// Discovers installed offline STT models in `dir` (`ggml-*.bin` Whisper & `Qwen3-ASR-*.gguf` + `mmproj`).
pub fn discover_local_whisper_models(dir: &Path) -> Vec<LocalWhisperModel> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<(String, PathBuf, u64)> = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
        if size_bytes < 4096 {
            continue;
        }
        files.push((fname.to_owned(), p, size_bytes));
    }

    let mut out = Vec::new();
    for (fname, p, size_bytes) in &files {
        let lower = fname.to_ascii_lowercase();
        if is_whisper_model_filename(fname) {
            let (id, name, variant) = if lower.contains("large-v3-turbo") || lower.contains("turbo") {
                ("whisper-large-v3-turbo", "Whisper Large v3 Turbo", "large-v3-turbo")
            } else if lower.contains("large") {
                ("whisper-large", "Whisper Large", "large")
            } else if lower.contains("medium") {
                ("whisper-medium", "Whisper Medium", "medium")
            } else if lower.contains("small") {
                ("whisper-small", "Whisper Small", "small")
            } else if lower.contains("base") {
                ("whisper-base", "Whisper Base", "base")
            } else if lower.contains("tiny") {
                ("whisper-tiny", "Whisper Tiny", "tiny")
            } else {
                ("whisper-custom", fname.as_str(), "custom")
            };
            out.push(LocalWhisperModel {
                id: id.to_owned(),
                name: name.to_owned(),
                filename: fname.clone(),
                path: p.to_string_lossy().into_owned(),
                size_bytes: *size_bytes,
                variant,
                kind: "whisper",
                mmproj_path: None,
            });
        } else if is_qwen3_asr_filename(fname) {
            let scale = if lower.contains("1.7b") {
                "1.7b"
            } else if lower.contains("0.6b") {
                "0.6b"
            } else {
                ""
            };
            // Pair companion `mmproj-Qwen3-ASR-*.gguf` matching model scale if present.
            let mmproj = files
                .iter()
                .filter(|(mf, _, _)| {
                    let ml = mf.to_ascii_lowercase();
                    ml.ends_with(".gguf")
                        && (ml.starts_with("mmproj") || ml.contains("-mmproj") || ml.contains("_mmproj"))
                        && (ml.contains("qwen3-asr") || ml.contains("qwen3_asr"))
                        && (scale.is_empty() || ml.contains(scale))
                })
                .min_by_key(|(mf, _, _)| {
                    let ml = mf.to_ascii_lowercase();
                    if ml.contains("q8_0") { 0 } else if ml.contains("f16") { 1 } else { 2 }
                });
            let Some((_, mm_path, mm_size)) = mmproj else {
                continue;
            };
            let (id, name, variant) = if lower.contains("1.7b") {
                ("qwen3-asr-1.7b", "Qwen3-ASR 1.7B (2026 Pro)", "qwen3-asr-1.7b")
            } else {
                ("qwen3-asr-0.6b", "Qwen3-ASR 0.6B (2026)", "qwen3-asr-0.6b")
            };
            out.push(LocalWhisperModel {
                id: id.to_owned(),
                name: name.to_owned(),
                filename: fname.clone(),
                path: p.to_string_lossy().into_owned(),
                size_bytes: size_bytes.saturating_add(*mm_size),
                variant,
                kind: "qwen3-asr",
                mmproj_path: Some(mm_path.to_string_lossy().into_owned()),
            });
        }
    }
    out.sort_by_key(|m| (m.kind != "qwen3-asr", m.size_bytes));
    out
}

/// Returns `true` if `filename` matches a Whisper GGML model file.
pub fn is_whisper_model_filename(filename: &str) -> bool {
    let lower = filename.to_ascii_lowercase();
    if lower.ends_with(".part") {
        return false;
    }
    (lower.starts_with("ggml-") && lower.ends_with(".bin"))
        || (lower.contains("whisper") && lower.ends_with(".bin"))
}

// ============================================================================
// WAV Decoder & 16 kHz Mono Resampler
// ============================================================================

/// Decodes raw RIFF/WAVE bytes (PCM 8/16/24/32-bit or IEEE float 32/64-bit, any channels/Hz)
/// into normalized 16 kHz mono `f32` samples in `[-1.0, 1.0]`.
pub fn decode_wav_to_16k_mono(wav_bytes: &[u8]) -> Result<Vec<f32>> {
    if wav_bytes.len() < 44 || &wav_bytes[0..4] != b"RIFF" || &wav_bytes[8..12] != b"WAVE" {
        return Err(RuntimeError::Http(
            "invalid audio payload: expected RIFF/WAVE WAV PCM file".to_owned(),
        ));
    }

    let mut audio_format: Option<u16> = None;
    let mut channels: u16 = 1;
    let mut sample_rate: u32 = 16_000;
    let mut bits_per_sample: u16 = 16;
    let mut valid_subformat: Option<u16> = None;
    let mut data_slice: Option<&[u8]> = None;

    let mut pos = 12usize;
    while pos + 8 <= wav_bytes.len() {
        let id = &wav_bytes[pos..pos + 4];
        let chunk_len = u32::from_le_bytes([
            wav_bytes[pos + 4],
            wav_bytes[pos + 5],
            wav_bytes[pos + 6],
            wav_bytes[pos + 7],
        ]) as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start.saturating_add(chunk_len).min(wav_bytes.len());
        let chunk = &wav_bytes[payload_start..payload_end];

        if id == b"fmt " && chunk.len() >= 16 {
            let fmt_tag = u16::from_le_bytes([chunk[0], chunk[1]]);
            channels = u16::from_le_bytes([chunk[2], chunk[3]]).max(1);
            sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]).max(1);
            bits_per_sample = u16::from_le_bytes([chunk[14], chunk[15]]);
            if fmt_tag == 0xFFFE && chunk.len() >= 26 {
                valid_subformat = Some(u16::from_le_bytes([chunk[24], chunk[25]]));
            }
            audio_format = Some(fmt_tag);
        } else if id == b"data" {
            data_slice = Some(chunk);
            break;
        }

        // RIFF chunks are word-aligned (padded to an even byte boundary).
        let padded = chunk_len + (chunk_len & 1);
        pos = payload_start.saturating_add(padded);
    }

    let fmt_tag = audio_format.ok_or_else(|| {
        RuntimeError::Http("invalid WAV file: missing `fmt ` chunk".to_owned())
    })?;
    let effective_fmt = if fmt_tag == 0xFFFE {
        valid_subformat.unwrap_or(1)
    } else {
        fmt_tag
    };
    let data = data_slice.ok_or_else(|| {
        RuntimeError::Http("invalid WAV file: missing `data` chunk".to_owned())
    })?;

    let bytes_per_sample = (bits_per_sample as usize / 8).max(1);
    let ch = channels as usize;
    let frame_stride = bytes_per_sample * ch;
    if frame_stride == 0 {
        return Err(RuntimeError::Http("invalid WAV sample format".to_owned()));
    }
    let n_frames = data.len() / frame_stride;
    let mut mono = Vec::with_capacity(n_frames);

    for frame_idx in 0..n_frames {
        let base = frame_idx * frame_stride;
        let mut sum = 0.0f32;
        for c in 0..ch {
            let s_off = base + c * bytes_per_sample;
            let sample = match (effective_fmt, bits_per_sample) {
                (1, 8) => (data[s_off] as f32 - 128.0) / 128.0,
                (1, 16) => {
                    let v = i16::from_le_bytes([data[s_off], data[s_off + 1]]);
                    v as f32 / 32768.0
                }
                (1, 24) => {
                    let sign = if (data[s_off + 2] & 0x80) != 0 {
                        0xFFu8
                    } else {
                        0x00u8
                    };
                    let v = i32::from_le_bytes([data[s_off], data[s_off + 1], data[s_off + 2], sign]);
                    v as f32 / 8_388_608.0
                }
                (1, 32) => {
                    let v = i32::from_le_bytes([
                        data[s_off],
                        data[s_off + 1],
                        data[s_off + 2],
                        data[s_off + 3],
                    ]);
                    (v as f64 / 2_147_483_648.0) as f32
                }
                (3, 32) => f32::from_le_bytes([
                    data[s_off],
                    data[s_off + 1],
                    data[s_off + 2],
                    data[s_off + 3],
                ]),
                (3, 64) => f64::from_le_bytes([
                    data[s_off],
                    data[s_off + 1],
                    data[s_off + 2],
                    data[s_off + 3],
                    data[s_off + 4],
                    data[s_off + 5],
                    data[s_off + 6],
                    data[s_off + 7],
                ]) as f32,
                _ => {
                    return Err(RuntimeError::Http(format!(
                        "unsupported WAV format tag={effective_fmt}, bits={bits_per_sample}"
                    )));
                }
            };
            sum += sample.clamp(-1.0, 1.0);
        }
        mono.push(sum / ch as f32);
    }

    if sample_rate == WHISPER_SAMPLE_RATE as u32 {
        return Ok(mono);
    }
    if mono.is_empty() {
        return Ok(mono);
    }

    let ratio = sample_rate as f64 / WHISPER_SAMPLE_RATE as f64;
    let out_len = ((mono.len() as f64) / ratio).round().max(1.0) as usize;
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = i as f64 * ratio;
        let idx0 = (src_pos.floor() as usize).min(mono.len() - 1);
        let idx1 = (idx0 + 1).min(mono.len() - 1);
        let frac = (src_pos - idx0 as f64) as f32;
        resampled.push(mono[idx0] * (1.0 - frac) + mono[idx1] * frac);
    }
    Ok(resampled)
}

// ============================================================================
// Whisper Log-Mel Spectrogram
// ============================================================================

/// Generates a Slaney-scaled Mel filterbank `[n_mels, WHISPER_N_FFT_BINS]` matching Whisper.
pub fn build_slaney_mel_filters(n_mels: usize) -> Vec<f32> {
    let f_min = 0.0f64;
    let f_max = 8000.0f64;
    let hz_to_mel = |f: f64| -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_hz = 1000.0;
        let min_log_mel = min_log_hz / f_sp;
        let logstep = (6.4f64).ln() / 27.0;
        if f >= min_log_hz {
            min_log_mel + (f / min_log_hz).ln() / logstep
        } else {
            f / f_sp
        }
    };
    let mel_to_hz = |m: f64| -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_hz = 1000.0;
        let min_log_mel = min_log_hz / f_sp;
        let logstep = (6.4f64).ln() / 27.0;
        if m >= min_log_mel {
            min_log_hz * ((m - min_log_mel) * logstep).exp()
        } else {
            m * f_sp
        }
    };

    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);
    let n_pts = n_mels + 2;
    let mel_pts: Vec<f64> = (0..n_pts)
        .map(|i| mel_min + (mel_max - mel_min) * (i as f64) / ((n_pts - 1) as f64))
        .collect();
    let hz_pts: Vec<f64> = mel_pts.into_iter().map(mel_to_hz).collect();
    let fft_freqs: Vec<f64> = (0..WHISPER_N_FFT_BINS)
        .map(|k| (k as f64) * (WHISPER_SAMPLE_RATE as f64) / (WHISPER_N_FFT as f64))
        .collect();

    let mut filters = vec![0.0f32; n_mels * WHISPER_N_FFT_BINS];
    for m in 0..n_mels {
        let f_left = hz_pts[m];
        let f_center = hz_pts[m + 1];
        let f_right = hz_pts[m + 2];
        let enorm = 2.0 / (f_right - f_left).max(1e-12);
        for k in 0..WHISPER_N_FFT_BINS {
            let fk = fft_freqs[k];
            let lower = (fk - f_left) / (f_center - f_left).max(1e-12);
            let upper = (f_right - fk) / (f_right - f_center).max(1e-12);
            let w = lower.min(upper).max(0.0) * enorm;
            filters[m * WHISPER_N_FFT_BINS + k] = w as f32;
        }
    }
    filters
}

fn compute_whisper_mel_core(
    samples: &[f32],
    n_mels: usize,
    mel_filters: &[f32],
    pad_to_3000: bool,
) -> (Vec<f32>, usize) {
    let n_fft = WHISPER_N_FFT;
    let hop = WHISPER_HOP_LENGTH;
    let n_bins = WHISPER_N_FFT_BINS;
    let half_fft = n_fft / 2; // 200

    let clipped_len = samples.len().min(WHISPER_CHUNK_SAMPLES);
    let valid_frames = if clipped_len == 0 {
        if pad_to_3000 { 0 } else { 1 }
    } else if pad_to_3000 {
        (clipped_len / hop + 1).min(WHISPER_CHUNK_FRAMES)
    } else {
        (clipped_len / hop).clamp(1, WHISPER_CHUNK_FRAMES)
    };
    let n_frames = if pad_to_3000 { WHISPER_CHUNK_FRAMES } else { valid_frames };

    // Reflect-pad left (200) and right (200) around clipped samples to cover all STFT frames.
    let buf_len = half_fft + (if pad_to_3000 { WHISPER_CHUNK_SAMPLES } else { clipped_len }) + half_fft;
    let mut padded = vec![0.0f32; buf_len];
    if clipped_len > 0 {
        for (i, slot) in padded.iter_mut().enumerate().take(half_fft) {
            let src = (half_fft - i).min(clipped_len - 1);
            *slot = samples[src];
        }
        padded[half_fft..half_fft + clipped_len].copy_from_slice(&samples[..clipped_len]);
        if !pad_to_3000 && clipped_len > 1 {
            for i in 0..half_fft {
                let offset = i + 1;
                let src = clipped_len.saturating_sub(1 + offset.min(clipped_len - 1));
                padded[half_fft + clipped_len + i] = samples[src];
            }
        }
    }

    // Periodic Hann window * DFT cosine/sine basis tables [n_bins, n_fft].
    let two_pi_over_n = std::f64::consts::TAU / (n_fft as f64);
    let hann: Vec<f32> = (0..n_fft)
        .map(|n| (0.5 * (1.0 - (two_pi_over_n * n as f64).cos())) as f32)
        .collect();
    let mut cos_basis = vec![0.0f32; n_bins * n_fft];
    let mut sin_basis = vec![0.0f32; n_bins * n_fft];
    for k in 0..n_bins {
        let row = k * n_fft;
        for n in 0..n_fft {
            let angle = two_pi_over_n * (k as f64) * (n as f64);
            cos_basis[row + n] = angle.cos() as f32;
            sin_basis[row + n] = -angle.sin() as f32;
        }
    }

    let mut mel_out = vec![0.0f32; n_mels * n_frames];
    let mut windowed = vec![0.0f32; n_fft];
    let mut mag_sq = vec![0.0f32; n_bins];
    let silence_log = 1e-10f32.log10();

    let mut max_val = f32::NEG_INFINITY;
    for t in 0..n_frames {
        if (pad_to_3000 && t < valid_frames) || (!pad_to_3000 && clipped_len > 0) {
            let start = t * hop;
            let frame = &padded[start..start + n_fft];
            for n in 0..n_fft {
                windowed[n] = frame[n] * hann[n];
            }
            for k in 0..n_bins {
                let row = &cos_basis[k * n_fft..(k + 1) * n_fft];
                let row_s = &sin_basis[k * n_fft..(k + 1) * n_fft];
                let re = dot_f32(row, &windowed);
                let im = dot_f32(row_s, &windowed);
                mag_sq[k] = re * re + im * im;
            }
            for m in 0..n_mels {
                let f_row = &mel_filters[m * n_bins..(m + 1) * n_bins];
                let mel_e = dot_f32(f_row, &mag_sq).max(1e-10);
                let lv = mel_e.log10();
                mel_out[m * n_frames + t] = lv;
                if lv > max_val {
                    max_val = lv;
                }
            }
        } else {
            for m in 0..n_mels {
                mel_out[m * n_frames + t] = silence_log;
                if silence_log > max_val {
                    max_val = silence_log;
                }
            }
        }
    }

    if !max_val.is_finite() {
        max_val = silence_log;
    }
    let floor = max_val - 8.0;
    for v in &mut mel_out {
        *v = (v.max(floor) + 4.0) * 0.25;
    }
    (mel_out, n_frames)
}

/// Computes the padded Whisper `[n_mels, WHISPER_CHUNK_FRAMES]` log-Mel spectrogram
/// (row-major: `mel[m * WHISPER_CHUNK_FRAMES + t]`) from up to 30s of 16 kHz mono PCM.
pub fn compute_whisper_mel(
    samples: &[f32],
    n_mels: usize,
    mel_filters: &[f32],
) -> Vec<f32> {
    compute_whisper_mel_core(samples, n_mels, mel_filters, true).0
}

/// Computes an unpadded Whisper log-Mel spectrogram `[n_mels, n_frames]` matching
/// HuggingFace `WhisperFeatureExtractor` for variable-length 2026 ASR encoders (`Qwen3-ASR`).
pub fn compute_unpadded_whisper_mel(
    samples: &[f32],
    n_mels: usize,
    mel_filters: &[f32],
) -> (Vec<f32>, usize) {
    compute_whisper_mel_core(samples, n_mels, mel_filters, false)
}

/// Splits long 16 kHz audio into ≤30s slices, preferring low-RMS silence boundaries in `[24s..30s]`.
pub fn split_pcm16k_chunks(samples: &[f32]) -> Vec<(usize, usize)> {
    if samples.is_empty() {
        return vec![(0, 0)];
    }
    if samples.len() <= WHISPER_CHUNK_SAMPLES {
        return vec![(0, samples.len())];
    }
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let search_min = WHISPER_SAMPLE_RATE * 24;
    let win = WHISPER_SAMPLE_RATE / 5; // 200ms RMS window

    while start < samples.len() {
        let remaining = samples.len() - start;
        if remaining <= WHISPER_CHUNK_SAMPLES {
            chunks.push((start, samples.len()));
            break;
        }
        let mut best_cut = start + WHISPER_CHUNK_SAMPLES;
        let mut best_energy = f32::MAX;
        let mut probe = start + search_min;
        while probe + win <= start + WHISPER_CHUNK_SAMPLES {
            let e: f32 = samples[probe..probe + win].iter().map(|s| s * s).sum();
            if e < best_energy {
                best_energy = e;
                best_cut = probe + win / 2;
            }
            probe += win;
        }
        chunks.push((start, best_cut));
        start = best_cut;
    }
    chunks
}

// ============================================================================
// Whisper GGML Model Loader & Transformer Inference
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub struct WhisperHparams {
    pub n_vocab: usize,
    pub n_audio_ctx: usize,
    pub n_audio_state: usize,
    pub n_audio_head: usize,
    pub n_audio_layer: usize,
    pub n_text_ctx: usize,
    pub n_text_state: usize,
    pub n_text_head: usize,
    pub n_text_layer: usize,
    pub n_mels: usize,
    pub ftype: u32,
}

#[derive(Clone)]
pub(crate) struct LinearWeight {
    pub(crate) ty: GgmlType,
    pub(crate) out_dim: usize,
    pub(crate) in_dim: usize,
    pub(crate) data: Vec<u8>,
}

impl LinearWeight {
    pub(crate) fn from_tensor(ty: GgmlType, dims: &[usize], data: Vec<u8>) -> Result<Self> {
        let in_dim = dims.first().copied().unwrap_or(0);
        let out_dim = dims.get(1).copied().unwrap_or(1);
        Ok(Self {
            ty,
            out_dim,
            in_dim,
            data,
        })
    }

    pub(crate) fn matvec_add_bias(
        &self,
        x: &[f32],
        bias: Option<&[f32]>,
        engine: Option<&ComputeEngine>,
    ) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; self.out_dim];
        if let Some(eng) = engine
            && cipanion_compute::quant::is_supported_quant(self.ty)
            && self.in_dim % (self.ty.block_size() as usize) == 0
        {
            eng.matvec(&self.data, self.ty, self.out_dim, self.in_dim, x, &mut out)?;
        } else {
            let row_stride = row_byte_size(self.ty, self.in_dim).map_err(|e| {
                RuntimeError::Http(format!("whisper matvec stride error: {e}"))
            })?;
            for (r, slot) in out.iter_mut().enumerate().take(self.out_dim) {
                let row_bytes = &self.data[r * row_stride..(r + 1) * row_stride];
                *slot = vec_dot_row(row_bytes, self.ty, x).map_err(|e| {
                    RuntimeError::Http(format!("whisper vec_dot_row error: {e}"))
                })?;
            }
        }
        if let Some(b) = bias {
            for (o, bv) in out.iter_mut().zip(b.iter()) {
                *o += *bv;
            }
        }
        Ok(out)
    }

    pub(crate) fn matmul_add_bias(
        &self,
        x_batch: &[f32],
        batch_size: usize,
        bias: Option<&[f32]>,
        engine: Option<&ComputeEngine>,
    ) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; batch_size * self.out_dim];
        if let Some(eng) = engine
            && batch_size > 1
            && cipanion_compute::quant::is_supported_quant(self.ty)
            && self.in_dim % (self.ty.block_size() as usize) == 0
        {
            eng.matmul(
                &self.data,
                self.ty,
                self.out_dim,
                self.in_dim,
                x_batch,
                batch_size,
                &mut out,
            )?;
        } else {
            let row_stride = row_byte_size(self.ty, self.in_dim).map_err(|e| {
                RuntimeError::Http(format!("whisper matmul stride error: {e}"))
            })?;
            for t in 0..batch_size {
                let x = &x_batch[t * self.in_dim..(t + 1) * self.in_dim];
                let o = &mut out[t * self.out_dim..(t + 1) * self.out_dim];
                for (r, slot) in o.iter_mut().enumerate().take(self.out_dim) {
                    let row_bytes = &self.data[r * row_stride..(r + 1) * row_stride];
                    *slot = vec_dot_row(row_bytes, self.ty, x).map_err(|e| {
                        RuntimeError::Http(format!("whisper vec_dot_row error: {e}"))
                    })?;
                }
            }
        }
        if let Some(b) = bias {
            for t in 0..batch_size {
                let o = &mut out[t * self.out_dim..(t + 1) * self.out_dim];
                for (ov, bv) in o.iter_mut().zip(b.iter()) {
                    *ov += *bv;
                }
            }
        }
        Ok(out)
    }
}

struct EncoderBlock {
    attn_ln_w: Vec<f32>,
    attn_ln_b: Vec<f32>,
    q_w: LinearWeight,
    q_b: Vec<f32>,
    k_w: LinearWeight,
    v_w: LinearWeight,
    v_b: Vec<f32>,
    out_w: LinearWeight,
    out_b: Vec<f32>,
    mlp_ln_w: Vec<f32>,
    mlp_ln_b: Vec<f32>,
    mlp_0_w: LinearWeight,
    mlp_0_b: Vec<f32>,
    mlp_2_w: LinearWeight,
    mlp_2_b: Vec<f32>,
}

struct DecoderBlock {
    attn_ln_w: Vec<f32>,
    attn_ln_b: Vec<f32>,
    q_w: LinearWeight,
    q_b: Vec<f32>,
    k_w: LinearWeight,
    v_w: LinearWeight,
    v_b: Vec<f32>,
    out_w: LinearWeight,
    out_b: Vec<f32>,
    cross_ln_w: Vec<f32>,
    cross_ln_b: Vec<f32>,
    cross_q_w: LinearWeight,
    cross_q_b: Vec<f32>,
    cross_k_w: LinearWeight,
    cross_v_w: LinearWeight,
    cross_v_b: Vec<f32>,
    cross_out_w: LinearWeight,
    cross_out_b: Vec<f32>,
    mlp_ln_w: Vec<f32>,
    mlp_ln_b: Vec<f32>,
    mlp_0_w: LinearWeight,
    mlp_0_b: Vec<f32>,
    mlp_2_w: LinearWeight,
    mlp_2_b: Vec<f32>,
}

#[derive(Debug, Clone)]
struct SpecialTokens {
    eot: usize,
    sot: usize,
    lang_start: usize,
    n_langs: usize,
    translate: usize,
    transcribe: usize,
    no_speech: usize,
    no_timestamps: usize,
    timestamp_begin: usize,
}

pub struct WhisperModel {
    pub model_name: String,
    pub hparams: WhisperHparams,
    mel_filters: Vec<f32>,
    vocab: Vec<Vec<u8>>,
    special: SpecialTokens,
    conv1_w: Vec<f32>, // [n_audio_state, n_mels, 3] (or F32 unpacked)
    conv1_b: Vec<f32>,
    conv2_w: Vec<f32>, // [n_audio_state, n_audio_state, 3]
    conv2_b: Vec<f32>,
    enc_pos_emb: Vec<f32>,
    enc_ln_post_w: Vec<f32>,
    enc_ln_post_b: Vec<f32>,
    enc_blocks: Vec<EncoderBlock>,
    dec_tok_emb: LinearWeight,
    dec_pos_emb: Vec<f32>,
    dec_ln_w: Vec<f32>,
    dec_ln_b: Vec<f32>,
    dec_blocks: Vec<DecoderBlock>,
    proj_out: Option<LinearWeight>,
}

fn read_u32_from<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(RuntimeError::Io)?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32_from<R: Read>(r: &mut R) -> Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(RuntimeError::Io)?;
    Ok(i32::from_le_bytes(b))
}

fn ggml_ftype_to_type(ftype: i32) -> Result<GgmlType> {
    match ftype {
        0 => Ok(GgmlType::F32),
        1 => Ok(GgmlType::F16),
        2 => Ok(GgmlType::Q4_0),
        3 => Ok(GgmlType::Q4_1),
        6 => Ok(GgmlType::Q5_0),
        7 => Ok(GgmlType::Q5_1),
        8 => Ok(GgmlType::Q8_0),
        12 => Ok(GgmlType::Q4_K),
        13 => Ok(GgmlType::Q5_K),
        14 => Ok(GgmlType::Q6_K),
        other => Err(RuntimeError::Http(format!(
            "unsupported Whisper GGML tensor ftype {other}"
        ))),
    }
}

struct RawTensor {
    ty: GgmlType,
    dims: Vec<usize>,
    data: Vec<u8>,
}

impl RawTensor {
    fn to_f32(&self) -> Result<Vec<f32>> {
        let total: usize = self.dims.iter().product::<usize>().max(1);
        if self.ty == GgmlType::F32 {
            let mut out = Vec::with_capacity(total);
            for chunk in self.data.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            return Ok(out);
        }
        let n_cols = self.dims.first().copied().unwrap_or(total);
        let n_rows = (total / n_cols.max(1)).max(1);
        let row_stride = row_byte_size(self.ty, n_cols)
            .map_err(|e| RuntimeError::Http(format!("whisper tensor stride error: {e}")))?;
        let mut out = vec![0.0f32; total];
        for r in 0..n_rows {
            dequantize_row(
                &self.data[r * row_stride..(r + 1) * row_stride],
                self.ty,
                &mut out[r * n_cols..(r + 1) * n_cols],
            )
            .map_err(|e| RuntimeError::Http(format!("whisper dequantize error: {e}")))?;
        }
        Ok(out)
    }

    fn into_linear(self) -> Result<LinearWeight> {
        LinearWeight::from_tensor(self.ty, &self.dims, self.data)
    }
}

fn take_f32(map: &mut HashMap<String, RawTensor>, name: &str) -> Result<Vec<f32>> {
    let t = map.remove(name).ok_or_else(|| {
        RuntimeError::Http(format!("missing Whisper tensor `{name}`"))
    })?;
    t.to_f32()
}

fn take_linear(map: &mut HashMap<String, RawTensor>, name: &str) -> Result<LinearWeight> {
    let t = map.remove(name).ok_or_else(|| {
        RuntimeError::Http(format!("missing Whisper tensor `{name}`"))
    })?;
    t.into_linear()
}

fn derive_special_tokens(hparams: &WhisperHparams, vocab: &[Vec<u8>]) -> SpecialTokens {
    let find_tok = |needle: &str| -> Option<usize> {
        let nb = needle.as_bytes();
        vocab.iter().position(|t| t.as_slice() == nb)
    };
    let n_vocab = hparams.n_vocab;
    let is_multilingual = n_vocab >= 51865;
    let n_langs = if is_multilingual {
        (n_vocab - 51865 + 99).min(WHISPER_LANGUAGES.len())
    } else {
        0
    };
    let default_eot = if is_multilingual {
        50_257
    } else if n_vocab == 51_864 {
        50_256
    } else {
        0
    };
    let eot = find_tok("<|endoftext|>").unwrap_or(default_eot);
    let sot = find_tok("<|startoftranscript|>").unwrap_or(eot + 1);
    let lang_start = find_tok("<|en|>").unwrap_or(sot + 1);
    let default_translate = if is_multilingual {
        lang_start + n_langs
    } else {
        sot + 1
    };
    let translate = find_tok("<|translate|>").unwrap_or(default_translate);
    let transcribe = find_tok("<|transcribe|>").unwrap_or(translate + 1);
    let no_speech = find_tok("<|nospeech|>").unwrap_or(transcribe + 3);
    let no_timestamps = find_tok("<|notimestamps|>").unwrap_or(no_speech + 1);
    let timestamp_begin = find_tok("<|0.00|>").unwrap_or(no_timestamps + 1);

    SpecialTokens {
        eot,
        sot,
        lang_start,
        n_langs,
        translate,
        transcribe,
        no_speech,
        no_timestamps,
        timestamp_begin,
    }
}

impl WhisperModel {
    /// Loads a `whisper.cpp` GGML model binary from disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref).map_err(RuntimeError::Io)?;
        let model_name = path_ref
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("whisper")
            .to_owned();
        let mut reader = BufReader::new(file);
        Self::from_reader(&mut reader, model_name)
    }

    /// Loads a `whisper.cpp` GGML model binary from any buffered reader.
    pub fn from_reader<R: Read>(r: &mut R, model_name: String) -> Result<Self> {
        let magic = read_u32_from(r)?;
        if magic != GGML_FILE_MAGIC {
            return Err(RuntimeError::Http(format!(
                "invalid Whisper GGML magic 0x{magic:08x} (expected 0x{GGML_FILE_MAGIC:08x}; use whisper.cpp ggml-*.bin model)"
            )));
        }
        let hparams = WhisperHparams {
            n_vocab: read_i32_from(r)?.max(1) as usize,
            n_audio_ctx: read_i32_from(r)?.max(1) as usize,
            n_audio_state: read_i32_from(r)?.max(1) as usize,
            n_audio_head: read_i32_from(r)?.max(1) as usize,
            n_audio_layer: read_i32_from(r)?.max(1) as usize,
            n_text_ctx: read_i32_from(r)?.max(1) as usize,
            n_text_state: read_i32_from(r)?.max(1) as usize,
            n_text_head: read_i32_from(r)?.max(1) as usize,
            n_text_layer: read_i32_from(r)?.max(1) as usize,
            n_mels: read_i32_from(r)?.max(1) as usize,
            ftype: read_i32_from(r)? as u32,
        };

        // Read embedded Mel filterbank [n_mel, n_fft].
        let mel_n = read_i32_from(r)?.max(0) as usize;
        let mel_fft = read_i32_from(r)?.max(0) as usize;
        let filter_floats = mel_n.saturating_mul(mel_fft);
        let mut filter_bytes = vec![0u8; filter_floats * 4];
        r.read_exact(&mut filter_bytes).map_err(RuntimeError::Io)?;
        let mut mel_filters: Vec<f32> = filter_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if mel_filters.len() != hparams.n_mels * WHISPER_N_FFT_BINS {
            mel_filters = build_slaney_mel_filters(hparams.n_mels);
        }

        // Read vocabulary tokens.
        let n_tokens = read_i32_from(r)?.max(0) as usize;
        let mut vocab = Vec::with_capacity(n_tokens);
        for _ in 0..n_tokens {
            let len = read_u32_from(r)? as usize;
            let mut word = vec![0u8; len.min(4096)];
            r.read_exact(&mut word).map_err(RuntimeError::Io)?;
            if len > 4096 {
                let mut skip = vec![0u8; len - 4096];
                r.read_exact(&mut skip).map_err(RuntimeError::Io)?;
            }
            vocab.push(word);
        }

        let special = derive_special_tokens(&hparams, &vocab);

        // Read all named GGML tensors until EOF.
        let mut tensors: HashMap<String, RawTensor> = HashMap::new();
        loop {
            let mut hdr = [0u8; 4];
            match r.read_exact(&mut hdr) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(RuntimeError::Io(e)),
            }
            let n_dims = i32::from_le_bytes(hdr) as usize;
            if n_dims == 0 || n_dims > 4 {
                return Err(RuntimeError::Http(format!(
                    "corrupted Whisper tensor n_dims={n_dims}"
                )));
            }
            let name_len = read_i32_from(r)? as usize;
            let ftype_raw = read_i32_from(r)?;
            let ty = ggml_ftype_to_type(ftype_raw)?;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(read_i32_from(r)?.max(1) as usize);
            }
            let mut name_buf = vec![0u8; name_len.min(1024)];
            r.read_exact(&mut name_buf).map_err(RuntimeError::Io)?;
            let name = String::from_utf8_lossy(&name_buf).into_owned();

            let dims_u64: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
            let byte_len = ty
                .tensor_byte_size(&name, &dims_u64)
                .map_err(|e| RuntimeError::Http(format!("tensor size error `{name}`: {e}")))?
                as usize;
            let mut data = vec![0u8; byte_len];
            r.read_exact(&mut data).map_err(RuntimeError::Io)?;
            tensors.insert(name, RawTensor { ty, dims, data });
        }

        let conv1_w = take_f32(&mut tensors, "encoder.conv1.weight")?;
        let conv1_b = take_f32(&mut tensors, "encoder.conv1.bias")?;
        let conv2_w = take_f32(&mut tensors, "encoder.conv2.weight")?;
        let conv2_b = take_f32(&mut tensors, "encoder.conv2.bias")?;
        let enc_pos_emb = take_f32(&mut tensors, "encoder.positional_embedding")?;
        let enc_ln_post_w = take_f32(&mut tensors, "encoder.ln_post.weight")?;
        let enc_ln_post_b = take_f32(&mut tensors, "encoder.ln_post.bias")?;

        let mut enc_blocks = Vec::with_capacity(hparams.n_audio_layer);
        for i in 0..hparams.n_audio_layer {
            let p = format!("encoder.blocks.{i}");
            enc_blocks.push(EncoderBlock {
                attn_ln_w: take_f32(&mut tensors, &format!("{p}.attn_ln.weight"))?,
                attn_ln_b: take_f32(&mut tensors, &format!("{p}.attn_ln.bias"))?,
                q_w: take_linear(&mut tensors, &format!("{p}.attn.query.weight"))?,
                q_b: take_f32(&mut tensors, &format!("{p}.attn.query.bias"))?,
                k_w: take_linear(&mut tensors, &format!("{p}.attn.key.weight"))?,
                v_w: take_linear(&mut tensors, &format!("{p}.attn.value.weight"))?,
                v_b: take_f32(&mut tensors, &format!("{p}.attn.value.bias"))?,
                out_w: take_linear(&mut tensors, &format!("{p}.attn.out.weight"))?,
                out_b: take_f32(&mut tensors, &format!("{p}.attn.out.bias"))?,
                mlp_ln_w: take_f32(&mut tensors, &format!("{p}.mlp_ln.weight"))?,
                mlp_ln_b: take_f32(&mut tensors, &format!("{p}.mlp_ln.bias"))?,
                mlp_0_w: take_linear(&mut tensors, &format!("{p}.mlp.0.weight"))?,
                mlp_0_b: take_f32(&mut tensors, &format!("{p}.mlp.0.bias"))?,
                mlp_2_w: take_linear(&mut tensors, &format!("{p}.mlp.2.weight"))?,
                mlp_2_b: take_f32(&mut tensors, &format!("{p}.mlp.2.bias"))?,
            });
        }

        let dec_tok_emb = take_linear(&mut tensors, "decoder.token_embedding.weight")?;
        let dec_pos_emb = take_f32(&mut tensors, "decoder.positional_embedding")?;
        let dec_ln_w = take_f32(&mut tensors, "decoder.ln.weight")?;
        let dec_ln_b = take_f32(&mut tensors, "decoder.ln.bias")?;
        let proj_out = tensors
            .remove("decoder.proj_out.weight")
            .and_then(|t| t.into_linear().ok());

        let mut dec_blocks = Vec::with_capacity(hparams.n_text_layer);
        for i in 0..hparams.n_text_layer {
            let p = format!("decoder.blocks.{i}");
            dec_blocks.push(DecoderBlock {
                attn_ln_w: take_f32(&mut tensors, &format!("{p}.attn_ln.weight"))?,
                attn_ln_b: take_f32(&mut tensors, &format!("{p}.attn_ln.bias"))?,
                q_w: take_linear(&mut tensors, &format!("{p}.attn.query.weight"))?,
                q_b: take_f32(&mut tensors, &format!("{p}.attn.query.bias"))?,
                k_w: take_linear(&mut tensors, &format!("{p}.attn.key.weight"))?,
                v_w: take_linear(&mut tensors, &format!("{p}.attn.value.weight"))?,
                v_b: take_f32(&mut tensors, &format!("{p}.attn.value.bias"))?,
                out_w: take_linear(&mut tensors, &format!("{p}.attn.out.weight"))?,
                out_b: take_f32(&mut tensors, &format!("{p}.attn.out.bias"))?,
                cross_ln_w: take_f32(&mut tensors, &format!("{p}.cross_attn_ln.weight"))?,
                cross_ln_b: take_f32(&mut tensors, &format!("{p}.cross_attn_ln.bias"))?,
                cross_q_w: take_linear(&mut tensors, &format!("{p}.cross_attn.query.weight"))?,
                cross_q_b: take_f32(&mut tensors, &format!("{p}.cross_attn.query.bias"))?,
                cross_k_w: take_linear(&mut tensors, &format!("{p}.cross_attn.key.weight"))?,
                cross_v_w: take_linear(&mut tensors, &format!("{p}.cross_attn.value.weight"))?,
                cross_v_b: take_f32(&mut tensors, &format!("{p}.cross_attn.value.bias"))?,
                cross_out_w: take_linear(&mut tensors, &format!("{p}.cross_attn.out.weight"))?,
                cross_out_b: take_f32(&mut tensors, &format!("{p}.cross_attn.out.bias"))?,
                mlp_ln_w: take_f32(&mut tensors, &format!("{p}.mlp_ln.weight"))?,
                mlp_ln_b: take_f32(&mut tensors, &format!("{p}.mlp_ln.bias"))?,
                mlp_0_w: take_linear(&mut tensors, &format!("{p}.mlp.0.weight"))?,
                mlp_0_b: take_f32(&mut tensors, &format!("{p}.mlp.0.bias"))?,
                mlp_2_w: take_linear(&mut tensors, &format!("{p}.mlp.2.weight"))?,
                mlp_2_b: take_f32(&mut tensors, &format!("{p}.mlp.2.bias"))?,
            });
        }

        Ok(Self {
            model_name,
            hparams,
            mel_filters,
            vocab,
            special,
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            enc_pos_emb,
            enc_ln_post_w,
            enc_ln_post_b,
            enc_blocks,
            dec_tok_emb,
            dec_pos_emb,
            dec_ln_w,
            dec_ln_b,
            dec_blocks,
            proj_out,
        })
    }

    fn language_token_for(&self, code: &str) -> Option<(usize, &'static str)> {
        if self.special.n_langs == 0 {
            return None;
        }
        let norm = code.trim().to_ascii_lowercase();
        let mapped = match norm.as_str() {
            "bm" | "bahasa" | "malay" | "zsm" => "ms",
            "indonesian" | "bahasa indonesia" => "id",
            "english" => "en",
            "chinese" | "mandarin" => "zh",
            "arabic" => "ar",
            other => other,
        };
        let idx = WHISPER_LANGUAGES[..self.special.n_langs]
            .iter()
            .position(|&c| c == mapped)?;
        Some((self.special.lang_start + idx, WHISPER_LANGUAGES[idx]))
    }

    fn encode_mel(&self, mel: &[f32], engine: Option<&ComputeEngine>) -> Result<Vec<f32>> {
        let d_model = self.hparams.n_audio_state;
        let n_mels = self.hparams.n_mels;
        let in_frames = WHISPER_CHUNK_FRAMES;
        // Conv1: kernel=3, pad=1, stride=1 -> [in_frames, d_model]
        let c1 = conv1d_gelu(
            mel,
            n_mels,
            in_frames,
            &self.conv1_w,
            &self.conv1_b,
            d_model,
            3,
            1,
            1,
        );
        // Conv2: kernel=3, pad=1, stride=2 -> [n_audio_ctx, d_model] (1500 frames)
        let n_ctx = self.hparams.n_audio_ctx.min(in_frames / 2);
        let mut hidden = conv1d_gelu(
            &c1,
            d_model,
            in_frames,
            &self.conv2_w,
            &self.conv2_b,
            d_model,
            3,
            1,
            2,
        );
        hidden.truncate(n_ctx * d_model);
        for (h, p) in hidden.iter_mut().zip(self.enc_pos_emb.iter()) {
            *h += *p;
        }

        let n_head = self.hparams.n_audio_head;
        for blk in &self.enc_blocks {
            let norm = layer_norm_batch(&hidden, n_ctx, d_model, &blk.attn_ln_w, &blk.attn_ln_b);
            let q = blk.q_w.matmul_add_bias(&norm, n_ctx, Some(&blk.q_b), engine)?;
            let k = blk.k_w.matmul_add_bias(&norm, n_ctx, None, engine)?;
            let v = blk.v_w.matmul_add_bias(&norm, n_ctx, Some(&blk.v_b), engine)?;
            let attn = multi_head_attention(&q, &k, &v, n_ctx, n_ctx, n_head, d_model, false);
            let attn_proj = blk
                .out_w
                .matmul_add_bias(&attn, n_ctx, Some(&blk.out_b), engine)?;
            for i in 0..hidden.len() {
                hidden[i] += attn_proj[i];
            }

            let norm_mlp =
                layer_norm_batch(&hidden, n_ctx, d_model, &blk.mlp_ln_w, &blk.mlp_ln_b);
            let mut ffn = blk
                .mlp_0_w
                .matmul_add_bias(&norm_mlp, n_ctx, Some(&blk.mlp_0_b), engine)?;
            gelu_inplace(&mut ffn);
            let ffn_out = blk
                .mlp_2_w
                .matmul_add_bias(&ffn, n_ctx, Some(&blk.mlp_2_b), engine)?;
            for i in 0..hidden.len() {
                hidden[i] += ffn_out[i];
            }
        }

        Ok(layer_norm_batch(
            &hidden,
            n_ctx,
            d_model,
            &self.enc_ln_post_w,
            &self.enc_ln_post_b,
        ))
    }

    /// Transcribes normalized 16 kHz mono PCM samples using greedy Whisper decoding.
    pub fn transcribe_pcm16k(
        &self,
        pcm_16k: &[f32],
        language_hint: Option<&str>,
        engine: Option<&ComputeEngine>,
    ) -> Result<TranscriptionResult> {
        let t0 = Instant::now();
        let duration_secs = pcm_16k.len() as f32 / WHISPER_SAMPLE_RATE as f32;
        let chunks = split_pcm16k_chunks(pcm_16k);

        let mut full_text = String::new();
        let mut segments = Vec::with_capacity(chunks.len());
        let mut final_lang = "en".to_owned();

        for (start_s, end_s) in chunks {
            let slice = &pcm_16k[start_s..end_s];
            let mel = compute_whisper_mel(slice, self.hparams.n_mels, &self.mel_filters);
            let enc_out = self.encode_mel(&mel, engine)?;
            let (seg_text, detected_lang) =
                self.decode_chunk(&enc_out, language_hint, engine)?;
            final_lang = detected_lang;
            let trimmed = seg_text.trim();
            if !trimmed.is_empty() {
                if !full_text.is_empty() {
                    full_text.push(' ');
                }
                full_text.push_str(trimmed);
                segments.push(TranscriptionSegment {
                    start_secs: start_s as f32 / WHISPER_SAMPLE_RATE as f32,
                    end_secs: end_s as f32 / WHISPER_SAMPLE_RATE as f32,
                    text: trimmed.to_owned(),
                });
            }
        }

        let transcribe_ms = t0.elapsed().as_millis() as u64;
        let rtf = if duration_secs > 0.0 {
            (transcribe_ms as f32 / 1000.0) / duration_secs
        } else {
            0.0
        };

        Ok(TranscriptionResult {
            text: full_text,
            language: final_lang,
            duration_secs,
            transcribe_ms,
            rtf,
            model_name: self.model_name.clone(),
            segments,
        })
    }

    fn lookup_token_emb(&self, tok_id: usize) -> Result<Vec<f32>> {
        let d = self.dec_tok_emb.in_dim;
        let mut row = vec![0.0f32; d];
        let stride = row_byte_size(self.dec_tok_emb.ty, d)
            .map_err(|e| RuntimeError::Http(format!("token emb stride error: {e}")))?;
        let clamped = tok_id.min(self.dec_tok_emb.out_dim.saturating_sub(1));
        dequantize_row(
            &self.dec_tok_emb.data[clamped * stride..(clamped + 1) * stride],
            self.dec_tok_emb.ty,
            &mut row,
        )
        .map_err(|e| RuntimeError::Http(format!("token emb dequant error: {e}")))?;
        Ok(row)
    }

    fn decode_chunk(
        &self,
        enc_out: &[f32],
        language_hint: Option<&str>,
        engine: Option<&ComputeEngine>,
    ) -> Result<(String, String)> {
        let d_model = self.hparams.n_text_state;
        let n_head = self.hparams.n_text_head;
        let enc_ctx = enc_out.len() / self.hparams.n_audio_state.max(1);
        let n_layers = self.dec_blocks.len();

        // Precompute cross-attention K and V once for the whole 30s chunk.
        let mut cross_kv: Vec<(Vec<f32>, Vec<f32>)> = Vec::with_capacity(n_layers);
        for blk in &self.dec_blocks {
            let ck = blk.cross_k_w.matmul_add_bias(enc_out, enc_ctx, None, engine)?;
            let cv = blk
                .cross_v_w
                .matmul_add_bias(enc_out, enc_ctx, Some(&blk.cross_v_b), engine)?;
            cross_kv.push((ck, cv));
        }

        // Per-layer autoregressive self-attention KV cache.
        let mut self_k_cache: Vec<Vec<f32>> = vec![Vec::new(); n_layers];
        let mut self_v_cache: Vec<Vec<f32>> = vec![Vec::new(); n_layers];
        let mut pos = 0usize;

        let mut step_decoder = |tok_id: usize| -> Result<Vec<f32>> {
            let mut h = self.lookup_token_emb(tok_id)?;
            let pos_off = pos.min(self.hparams.n_text_ctx - 1) * d_model;
            for (hv, pv) in h.iter_mut().zip(&self.dec_pos_emb[pos_off..pos_off + d_model]) {
                *hv += *pv;
            }
            pos += 1;

            for (l_idx, blk) in self.dec_blocks.iter().enumerate() {
                let norm = layer_norm_vec(&h, &blk.attn_ln_w, &blk.attn_ln_b);
                let q = blk.q_w.matvec_add_bias(&norm, Some(&blk.q_b), engine)?;
                let k = blk.k_w.matvec_add_bias(&norm, None, engine)?;
                let v = blk.v_w.matvec_add_bias(&norm, Some(&blk.v_b), engine)?;
                self_k_cache[l_idx].extend_from_slice(&k);
                self_v_cache[l_idx].extend_from_slice(&v);
                let self_len = self_k_cache[l_idx].len() / d_model;
                let sa = multi_head_attention(
                    &q,
                    &self_k_cache[l_idx],
                    &self_v_cache[l_idx],
                    1,
                    self_len,
                    n_head,
                    d_model,
                    false,
                );
                let sa_out = blk.out_w.matvec_add_bias(&sa, Some(&blk.out_b), engine)?;
                for i in 0..d_model {
                    h[i] += sa_out[i];
                }

                let c_norm = layer_norm_vec(&h, &blk.cross_ln_w, &blk.cross_ln_b);
                let cq = blk
                    .cross_q_w
                    .matvec_add_bias(&c_norm, Some(&blk.cross_q_b), engine)?;
                let ca = multi_head_attention(
                    &cq,
                    &cross_kv[l_idx].0,
                    &cross_kv[l_idx].1,
                    1,
                    enc_ctx,
                    n_head,
                    d_model,
                    false,
                );
                let ca_out = blk
                    .cross_out_w
                    .matvec_add_bias(&ca, Some(&blk.cross_out_b), engine)?;
                for i in 0..d_model {
                    h[i] += ca_out[i];
                }

                let m_norm = layer_norm_vec(&h, &blk.mlp_ln_w, &blk.mlp_ln_b);
                let mut ffn = blk.mlp_0_w.matvec_add_bias(&m_norm, Some(&blk.mlp_0_b), engine)?;
                gelu_inplace(&mut ffn);
                let m_out = blk.mlp_2_w.matvec_add_bias(&ffn, Some(&blk.mlp_2_b), engine)?;
                for i in 0..d_model {
                    h[i] += m_out[i];
                }
            }

            let final_h = layer_norm_vec(&h, &self.dec_ln_w, &self.dec_ln_b);
            if let Some(ref proj) = self.proj_out {
                proj.matvec_add_bias(&final_h, None, engine)
            } else {
                self.dec_tok_emb.matvec_add_bias(&final_h, None, engine)
            }
        };

        // 1. Run SOT and select/detect language.
        let logits_sot = step_decoder(self.special.sot)?;
        let mut detected_lang = "en";
        let mut prompt_tail = Vec::new();
        if self.special.n_langs > 0 {
            let lang_tok = if let Some(hint) = language_hint
                && !hint.trim().is_empty()
                && !hint.trim().eq_ignore_ascii_case("auto")
                && let Some((tok, code)) = self.language_token_for(hint)
            {
                detected_lang = code;
                tok
            } else {
                // Argmax over language tokens.
                let mut best_idx = 0usize;
                let mut best_val = f32::NEG_INFINITY;
                for l in 0..self.special.n_langs {
                    let tid = self.special.lang_start + l;
                    if let Some(&v) = logits_sot.get(tid)
                        && v > best_val
                    {
                        best_val = v;
                        best_idx = l;
                    }
                }
                detected_lang = WHISPER_LANGUAGES
                    .get(best_idx)
                    .copied()
                    .unwrap_or("en");
                self.special.lang_start + best_idx
            };
            prompt_tail.push(lang_tok);
        }
        if self.special.transcribe < self.vocab.len() {
            prompt_tail.push(self.special.transcribe);
        }
        if self.special.no_timestamps < self.vocab.len() {
            prompt_tail.push(self.special.no_timestamps);
        }

        let mut last_logits = logits_sot;
        for &tok in &prompt_tail {
            last_logits = step_decoder(tok)?;
        }

        // 2. Greedy autoregressive decoding with repetition guard.
        let max_gen = (self.hparams.n_text_ctx / 2).clamp(16, 224);
        let prompt_len = 1 + prompt_tail.len();
        let mut generated: Vec<usize> = Vec::new();
        let mut raw_bytes: Vec<u8> = Vec::new();
        for _ in 0..max_gen {
            if prompt_len + generated.len() >= self.hparams.n_text_ctx {
                break;
            }
            let mut best_id = self.special.eot;
            let mut best_logit = f32::NEG_INFINITY;
            for (tid, &val) in last_logits.iter().enumerate() {
                if tid != self.special.eot && is_suppressed_token(tid, &self.special) {
                    continue;
                }
                if val > best_logit {
                    best_logit = val;
                    best_id = tid;
                }
            }
            if best_id == self.special.eot {
                break;
            }
            generated.push(best_id);
            if let Some(piece) = self.vocab.get(best_id) {
                raw_bytes.extend_from_slice(piece);
            }
            // Repetition guard: stop if the last 8 tokens repeat verbatim.
            if generated.len() >= 16 {
                let n = generated.len();
                if generated[n - 8..n] == generated[n - 16..n - 8] {
                    break;
                }
            }
            last_logits = step_decoder(best_id)?;
        }

        let decoded = String::from_utf8_lossy(&raw_bytes).into_owned();
        Ok((decoded, detected_lang.to_owned()))
    }
}

fn is_suppressed_token(tid: usize, sp: &SpecialTokens) -> bool {
    tid == sp.sot
        || tid == sp.translate
        || tid == sp.transcribe
        || tid == sp.no_speech
        || tid == sp.no_timestamps
        || tid >= sp.timestamp_begin
        || (sp.n_langs > 0 && tid >= sp.lang_start && tid < sp.lang_start + sp.n_langs)
}

#[allow(clippy::too_many_arguments)]
fn conv1d_gelu(
    input: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32], // [c_out, c_in, kernel] stored as c_out * (c_in * kernel)
    bias: &[f32],
    c_out: usize,
    kernel: usize,
    pad: usize,
    stride: usize,
) -> Vec<f32> {
    let t_out = (t_in + 2 * pad).saturating_sub(kernel) / stride + 1;
    // Output laid out row-major [t_out, c_out] when feeding Transformer blocks (Wait: conv2 expects channel-major!)
    // Store channel-major [c_out, t_out] for Conv1->Conv2, or let's use [c_out, t_out] here and transpose once after Conv2!
    let mut out = vec![0.0f32; c_out * t_out];
    let w_co_stride = c_in * kernel;
    for co in 0..c_out {
        let b = bias.get(co).copied().unwrap_or(0.0);
        let w_base = co * w_co_stride;
        for to in 0..t_out {
            let t_start = (to * stride) as isize - pad as isize;
            let mut acc = b;
            for ci in 0..c_in {
                let in_row = ci * t_in;
                let w_ci = w_base + ci * kernel;
                for k in 0..kernel {
                    let ti = t_start + k as isize;
                    if ti >= 0 && (ti as usize) < t_in {
                        acc += input[in_row + ti as usize] * weight[w_ci + k];
                    }
                }
            }
            out[co * t_out + to] = gelu_scalar(acc);
        }
    }
    if stride == 2 {
        // Transpose [c_out, t_out] -> [t_out, c_out] ready for encoder attention.
        let mut trans = vec![0.0f32; t_out * c_out];
        for co in 0..c_out {
            for to in 0..t_out {
                trans[to * c_out + co] = out[co * t_out + to];
            }
        }
        trans
    } else {
        out
    }
}

#[inline]
fn gelu_scalar(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

fn gelu_inplace(buf: &mut [f32]) {
    for v in buf {
        *v = gelu_scalar(*v);
    }
}

pub(crate) fn layer_norm_vec_eps(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mean = x.iter().sum::<f32>() / n.max(1) as f32;
    let var = x.iter().map(|v| (*v - mean) * (*v - mean)).sum::<f32>() / n.max(1) as f32;
    let inv = 1.0 / (var + eps).sqrt();
    (0..n)
        .map(|i| ((x[i] - mean) * inv) * w.get(i).copied().unwrap_or(1.0) + b.get(i).copied().unwrap_or(0.0))
        .collect()
}

fn layer_norm_vec(x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
    layer_norm_vec_eps(x, w, b, 1e-5)
}

pub(crate) fn layer_norm_batch_eps(
    x: &[f32],
    rows: usize,
    cols: usize,
    w: &[f32],
    b: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        out.extend(layer_norm_vec_eps(row, w, b, eps));
    }
    out
}

fn layer_norm_batch(x: &[f32], rows: usize, cols: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
    layer_norm_batch_eps(x, rows, cols, w, b, 1e-5)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn multi_head_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_len: usize,
    kv_len: usize,
    n_head: usize,
    d_model: usize,
    causal: bool,
) -> Vec<f32> {
    let head_dim = (d_model / n_head.max(1)).max(1);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; q_len * d_model];
    let mut scores = vec![0.0f32; kv_len];

    for h in 0..n_head {
        let h_off = h * head_dim;
        for qi in 0..q_len {
            let q_slice = &q[qi * d_model + h_off..qi * d_model + h_off + head_dim];
            let max_kv = if causal { (qi + 1).min(kv_len) } else { kv_len };
            let mut max_s = f32::NEG_INFINITY;
            for ki in 0..max_kv {
                let k_slice = &k[ki * d_model + h_off..ki * d_model + h_off + head_dim];
                let s = dot_f32(q_slice, k_slice) * scale;
                scores[ki] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_exp = 0.0f32;
            for s in &mut scores[..max_kv] {
                let e = (*s - max_s).exp();
                *s = e;
                sum_exp += e;
            }
            let inv = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            let out_slice = &mut out[qi * d_model + h_off..qi * d_model + h_off + head_dim];
            for ki in 0..max_kv {
                let w = scores[ki] * inv;
                let v_slice = &v[ki * d_model + h_off..ki * d_model + h_off + head_dim];
                for d in 0..head_dim {
                    out_slice[d] += w * v_slice[d];
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn build_wav_16bit(sample_rate: u32, channels: u16, samples_per_ch: usize, freq_hz: f32) -> Vec<u8> {
        let data_bytes = (samples_per_ch * channels as usize * 2) as u32;
        let riff_len = 36 + data_bytes;
        let mut buf = Vec::with_capacity(44 + data_bytes as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&riff_len.to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&channels.to_le_bytes());
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        let byte_rate = sample_rate * channels as u32 * 2;
        buf.extend_from_slice(&byte_rate.to_le_bytes());
        buf.extend_from_slice(&(channels * 2).to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..samples_per_ch {
            let v = (std::f32::consts::TAU * freq_hz * (i as f32) / (sample_rate as f32)).sin() * 0.5;
            let q = (v * 32767.0).round() as i16;
            for _ in 0..channels {
                buf.extend_from_slice(&q.to_le_bytes());
            }
        }
        buf
    }

    fn write_test_tensor(buf: &mut Vec<u8>, name: &str, dims: &[usize], fill: f32) {
        buf.extend_from_slice(&(dims.len() as i32).to_le_bytes());
        buf.extend_from_slice(&(name.len() as i32).to_le_bytes());
        buf.extend_from_slice(&0i32.to_le_bytes()); // F32
        for &d in dims {
            buf.extend_from_slice(&(d as i32).to_le_bytes());
        }
        buf.extend_from_slice(name.as_bytes());
        let total: usize = dims.iter().product();
        for _ in 0..total {
            buf.extend_from_slice(&fill.to_le_bytes());
        }
    }

    #[test]
    fn decodes_and_resamples_stereo_44k1_wav_to_16k_mono() {
        let wav = build_wav_16bit(44_100, 2, 44_100, 440.0); // 1.0s
        let pcm = decode_wav_to_16k_mono(&wav).unwrap();
        assert!((pcm.len() as isize - 16_000).abs() <= 2);
        let rms = (pcm.iter().map(|s| s * s).sum::<f32>() / pcm.len() as f32).sqrt();
        assert!(rms > 0.3 && rms < 0.45, "unexpected RMS {rms}");
    }

    #[test]
    fn computes_whisper_mel_with_tone_energy_above_silence() {
        let filters = build_slaney_mel_filters(80);
        let silence = vec![0.0f32; 16_000];
        let tone: Vec<f32> = (0..16_000)
            .map(|i| (std::f32::consts::TAU * 440.0 * i as f32 / 16_000.0).sin() * 0.4)
            .collect();
        let mel_sil = compute_whisper_mel(&silence, 80, &filters);
        let mel_tone = compute_whisper_mel(&tone, 80, &filters);
        assert_eq!(mel_tone.len(), 80 * WHISPER_CHUNK_FRAMES);
        assert!(mel_tone.iter().all(|v| v.is_finite()));
        let active_sum: f32 = (0..80).map(|m| mel_tone[m * WHISPER_CHUNK_FRAMES + 10]).sum();
        let sil_sum: f32 = (0..80).map(|m| mel_sil[m * WHISPER_CHUNK_FRAMES + 10]).sum();
        assert!(active_sum > sil_sum);
    }

    #[test]
    fn loads_and_runs_synthetic_ggml_whisper_end_to_end() {
        let n_vocab = 16usize;
        let d_model = 8usize;
        let n_head = 2usize;
        let n_mels = 80usize;
        let enc_ctx = 1500usize;
        let text_ctx = 32usize;

        let mut bin = Vec::new();
        bin.extend_from_slice(&GGML_FILE_MAGIC.to_le_bytes());
        for v in [
            n_vocab as i32,
            enc_ctx as i32,
            d_model as i32,
            n_head as i32,
            1, // enc layers
            text_ctx as i32,
            d_model as i32,
            n_head as i32,
            1, // dec layers
            n_mels as i32,
            0, // F32
        ] {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        let filters = build_slaney_mel_filters(n_mels);
        bin.extend_from_slice(&(n_mels as i32).to_le_bytes());
        bin.extend_from_slice(&(WHISPER_N_FFT_BINS as i32).to_le_bytes());
        for f in &filters {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        bin.extend_from_slice(&(n_vocab as i32).to_le_bytes());
        let toks = [
            "<|endoftext|>",
            "<|startoftranscript|>",
            "<|transcribe|>",
            "<|notimestamps|>",
            " salam",
            " dunia",
        ];
        for i in 0..n_vocab {
            let s = toks.get(i).copied().unwrap_or(" x");
            bin.extend_from_slice(&(s.len() as u32).to_le_bytes());
            bin.extend_from_slice(s.as_bytes());
        }

        write_test_tensor(&mut bin, "encoder.conv1.weight", &[3, n_mels, d_model], 0.01);
        write_test_tensor(&mut bin, "encoder.conv1.bias", &[d_model], 0.0);
        write_test_tensor(&mut bin, "encoder.conv2.weight", &[3, d_model, d_model], 0.01);
        write_test_tensor(&mut bin, "encoder.conv2.bias", &[d_model], 0.0);
        write_test_tensor(&mut bin, "encoder.positional_embedding", &[d_model, enc_ctx], 0.0);
        write_test_tensor(&mut bin, "encoder.ln_post.weight", &[d_model], 1.0);
        write_test_tensor(&mut bin, "encoder.ln_post.bias", &[d_model], 0.0);

        write_test_tensor(&mut bin, "encoder.blocks.0.attn_ln.weight", &[d_model], 1.0);
        write_test_tensor(&mut bin, "encoder.blocks.0.attn_ln.bias", &[d_model], 0.0);
        write_test_tensor(&mut bin, "encoder.blocks.0.attn.query.weight", &[d_model, d_model], 0.02);
        write_test_tensor(&mut bin, "encoder.blocks.0.attn.query.bias", &[d_model], 0.0);
        write_test_tensor(&mut bin, "encoder.blocks.0.attn.key.weight", &[d_model, d_model], 0.02);
        write_test_tensor(&mut bin, "encoder.blocks.0.attn.value.weight", &[d_model, d_model], 0.02);
        write_test_tensor(&mut bin, "encoder.blocks.0.attn.value.bias", &[d_model], 0.0);
        write_test_tensor(&mut bin, "encoder.blocks.0.attn.out.weight", &[d_model, d_model], 0.02);
        write_test_tensor(&mut bin, "encoder.blocks.0.attn.out.bias", &[d_model], 0.0);
        write_test_tensor(&mut bin, "encoder.blocks.0.mlp_ln.weight", &[d_model], 1.0);
        write_test_tensor(&mut bin, "encoder.blocks.0.mlp_ln.bias", &[d_model], 0.0);
        write_test_tensor(&mut bin, "encoder.blocks.0.mlp.0.weight", &[d_model, d_model * 4], 0.01);
        write_test_tensor(&mut bin, "encoder.blocks.0.mlp.0.bias", &[d_model * 4], 0.0);
        write_test_tensor(&mut bin, "encoder.blocks.0.mlp.2.weight", &[d_model * 4, d_model], 0.01);
        write_test_tensor(&mut bin, "encoder.blocks.0.mlp.2.bias", &[d_model], 0.0);

        write_test_tensor(&mut bin, "decoder.token_embedding.weight", &[d_model, n_vocab], 0.05);
        write_test_tensor(&mut bin, "decoder.positional_embedding", &[d_model, text_ctx], 0.0);
        write_test_tensor(&mut bin, "decoder.ln.weight", &[d_model], 1.0);
        write_test_tensor(&mut bin, "decoder.ln.bias", &[d_model], 0.0);

        for name in [
            "decoder.blocks.0.attn_ln.weight",
            "decoder.blocks.0.cross_attn_ln.weight",
            "decoder.blocks.0.mlp_ln.weight",
        ] {
            write_test_tensor(&mut bin, name, &[d_model], 1.0);
        }
        for name in [
            "decoder.blocks.0.attn_ln.bias",
            "decoder.blocks.0.attn.query.bias",
            "decoder.blocks.0.attn.value.bias",
            "decoder.blocks.0.attn.out.bias",
            "decoder.blocks.0.cross_attn_ln.bias",
            "decoder.blocks.0.cross_attn.query.bias",
            "decoder.blocks.0.cross_attn.value.bias",
            "decoder.blocks.0.cross_attn.out.bias",
            "decoder.blocks.0.mlp_ln.bias",
            "decoder.blocks.0.mlp.2.bias",
        ] {
            write_test_tensor(&mut bin, name, &[d_model], 0.0);
        }
        for name in [
            "decoder.blocks.0.attn.query.weight",
            "decoder.blocks.0.attn.key.weight",
            "decoder.blocks.0.attn.value.weight",
            "decoder.blocks.0.attn.out.weight",
            "decoder.blocks.0.cross_attn.query.weight",
            "decoder.blocks.0.cross_attn.key.weight",
            "decoder.blocks.0.cross_attn.value.weight",
            "decoder.blocks.0.cross_attn.out.weight",
        ] {
            write_test_tensor(&mut bin, name, &[d_model, d_model], 0.01);
        }
        write_test_tensor(&mut bin, "decoder.blocks.0.mlp.0.weight", &[d_model, d_model * 4], 0.01);
        write_test_tensor(&mut bin, "decoder.blocks.0.mlp.0.bias", &[d_model * 4], 0.0);
        write_test_tensor(&mut bin, "decoder.blocks.0.mlp.2.weight", &[d_model * 4, d_model], 0.01);

        let model = WhisperModel::from_reader(&mut Cursor::new(bin), "tiny-test.bin".to_owned()).unwrap();
        let pcm = vec![0.1f32; 8000];
        let res = model.transcribe_pcm16k(&pcm, None, None).unwrap();
        assert_eq!(res.model_name, "tiny-test.bin");
        assert!((res.duration_secs - 0.5).abs() < 0.01);
    }

    #[test]
    fn derives_exact_whisper_special_token_ids_for_v2_v3_and_en() {
        let make_hp = |n_vocab: usize| WhisperHparams {
            n_vocab,
            n_audio_ctx: 1500,
            n_audio_state: 384,
            n_audio_head: 6,
            n_audio_layer: 4,
            n_text_ctx: 448,
            n_text_state: 384,
            n_text_head: 6,
            n_text_layer: 4,
            n_mels: 80,
            ftype: 0,
        };
        let v2 = derive_special_tokens(&make_hp(51_865), &[]);
        assert_eq!((v2.eot, v2.sot, v2.lang_start, v2.n_langs, v2.translate, v2.transcribe, v2.no_timestamps, v2.timestamp_begin),
            (50_257, 50_258, 50_259, 99, 50_358, 50_359, 50_363, 50_364));

        let v3 = derive_special_tokens(&make_hp(51_866), &[]);
        assert_eq!((v3.eot, v3.sot, v3.lang_start, v3.n_langs, v3.translate, v3.transcribe, v3.no_timestamps, v3.timestamp_begin),
            (50_257, 50_258, 50_259, 100, 50_359, 50_360, 50_364, 50_365));

        let en = derive_special_tokens(&make_hp(51_864), &[]);
        assert_eq!((en.eot, en.sot, en.n_langs, en.translate, en.transcribe, en.no_timestamps, en.timestamp_begin),
            (50_256, 50_257, 0, 50_258, 50_259, 50_263, 50_264));
    }
}
