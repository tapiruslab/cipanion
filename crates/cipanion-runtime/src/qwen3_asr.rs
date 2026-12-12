//! Pure-Rust zero-dependency **Qwen3-ASR (`0.6B` / `1.7B` — 2026 Offline Multilingual STT)** engine.
//!
//! Runs `ggml-org/Qwen3-ASR-*-GGUF` (`Qwen3-ASR-*.gguf` decoder + `mmproj-Qwen3-ASR-*.gguf` AuT encoder)
//! completely offline via Cipanion's `ComputeEngine`, supporting 30+ languages including **Bahasa Melayu**,
//! **English**, **Bahasa Indonesia**, **Chinese**, and **Arabic**.

use std::path::{Path, PathBuf};
use std::time::Instant;

use cipanion_compute::quant::dequantize_row;
use cipanion_compute::ComputeEngine;
use cipanion_compute::KvCachePrecision;
use cipanion_core::{GgufIndex, ParseOptions, TensorInfo};
use cipanion_io_streamer::{AccessPattern, GgufFileReader};

use crate::audio::{
    LinearWeight, TranscriptionResult, TranscriptionSegment, WHISPER_CHUNK_SAMPLES,
    WHISPER_N_FFT_BINS, WHISPER_SAMPLE_RATE, build_slaney_mel_filters,
    compute_unpadded_whisper_mel, layer_norm_batch_eps, multi_head_attention, split_pcm16k_chunks,
};
use crate::error::{Result, RuntimeError};
use crate::sampler::SamplingParams;
use crate::session::{CipanionRuntime, GenerationParams, RuntimeConfig, RuntimeProfile};

const QWEN3_ASR_N_WINDOW: usize = 50;
const QWEN3_ASR_N_WINDOW_INFER: usize = 800;

/// Fast, dependency-free `erf(x)` approximation (Abramowitz & Stegun 7.1.26, error < 1.5e-7)
/// for exact PyTorch `F.gelu` parity inside Qwen3-ASR Conv2D stem and encoder FFN.
#[inline]
fn erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152) * t) + 1.421_413_7) * t - 0.284_496_74) * t
            + 0.254_829_6)
            * t
            * (-ax * ax).exp();
    sign * y
}

#[inline]
fn gelu_exact_scalar(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_f32(x * std::f32::consts::FRAC_1_SQRT_2))
}

fn gelu_exact_inplace(buf: &mut [f32]) {
    for v in buf {
        *v = gelu_exact_scalar(*v);
    }
}

/// Exact Qwen3-ASR Conv2D downsampling output token count (`_get_feat_extract_output_lengths`).
#[inline]
pub fn qwen3_asr_feat_output_len(input_mel_frames: usize) -> usize {
    if input_mel_frames == 0 {
        return 0;
    }
    let chunk_w = QWEN3_ASR_N_WINDOW * 2; // 100 frames -> 13 tokens
    let full_chunks = input_mel_frames / chunk_w;
    let rem = input_mel_frames % chunk_w;
    let rem_tokens = if rem == 0 {
        0
    } else {
        let f1 = (rem - 1) / 2 + 1;
        let f2 = (f1 - 1) / 2 + 1;
        (f2 - 1) / 2 + 1
    };
    full_chunks * 13 + rem_tokens
}

struct Conv2dLayer {
    in_ch: usize,
    out_ch: usize,
    kh: usize,
    kw: usize,
    weight: Vec<f32>, // [out_ch, in_ch, kh, kw] row-major
    bias: Vec<f32>,
}

impl Conv2dLayer {
    /// Runs `Conv2d(stride=2, padding=1)` + exact GELU on channel-first `[in_ch, h, w]`.
    fn forward_gelu(&self, input: &[f32], h_in: usize, w_in: usize) -> (Vec<f32>, usize, usize) {
        let pad = 1usize;
        let stride = 2usize;
        let h_out = (h_in + 2 * pad).saturating_sub(self.kh) / stride + 1;
        let w_out = (w_in + 2 * pad).saturating_sub(self.kw) / stride + 1;
        let hw_in = h_in * w_in;
        let hw_out = h_out * w_out;
        let mut out = vec![0.0f32; self.out_ch * hw_out];

        for oc in 0..self.out_ch {
            let b = self.bias.get(oc).copied().unwrap_or(0.0);
            let w_oc = oc * self.in_ch * self.kh * self.kw;
            let o_oc = oc * hw_out;
            for oh in 0..h_out {
                let ih_base = (oh * stride) as isize - pad as isize;
                for ow in 0..w_out {
                    let iw_base = (ow * stride) as isize - pad as isize;
                    let mut acc = b;
                    for ic in 0..self.in_ch {
                        let in_ic = ic * hw_in;
                        let w_ic = w_oc + ic * self.kh * self.kw;
                        for kh in 0..self.kh {
                            let ih = ih_base + kh as isize;
                            if ih < 0 || (ih as usize) >= h_in {
                                continue;
                            }
                            let in_row = in_ic + (ih as usize) * w_in;
                            let w_row = w_ic + kh * self.kw;
                            for kw in 0..self.kw {
                                let iw = iw_base + kw as isize;
                                if iw >= 0 && (iw as usize) < w_in {
                                    acc += input[in_row + iw as usize] * self.weight[w_row + kw];
                                }
                            }
                        }
                    }
                    out[o_oc + oh * w_out + ow] = gelu_exact_scalar(acc);
                }
            }
        }
        (out, h_out, w_out)
    }
}

struct AudioEncoderBlock {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    q_w: LinearWeight,
    q_b: Vec<f32>,
    k_w: LinearWeight,
    k_b: Vec<f32>,
    v_w: LinearWeight,
    v_b: Vec<f32>,
    out_w: LinearWeight,
    out_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc1_w: LinearWeight,
    fc1_b: Vec<f32>,
    fc2_w: LinearWeight,
    fc2_b: Vec<f32>,
}

/// AuT (`Qwen3ASRAudioEncoder`) + 2-layer GELU adapter loaded from `mmproj-Qwen3-ASR-*.gguf`.
pub struct Qwen3AsrAudioEncoder {
    d_model: usize,
    n_heads: usize,
    n_mels: usize,
    proj_dim: usize,
    ln_eps: f32,
    mel_filters: Vec<f32>,
    pos_emb: Vec<f32>,
    max_pos: usize,
    conv1: Conv2dLayer,
    conv2: Conv2dLayer,
    conv3: Conv2dLayer,
    conv_out: LinearWeight,
    blocks: Vec<AudioEncoderBlock>,
    post_ln_w: Vec<f32>,
    post_ln_b: Vec<f32>,
    mlp_1_w: LinearWeight,
    mlp_1_b: Vec<f32>,
    mlp_2_w: LinearWeight,
    mlp_2_b: Vec<f32>,
}

fn read_tensor_bytes(reader: &GgufFileReader, t: &TensorInfo) -> Result<Vec<u8>> {
    let len = usize::try_from(t.byte_size)
        .map_err(|_| RuntimeError::InvalidConfig("Qwen3-ASR mmproj tensor exceeds usize"))?;
    let mut buf = vec![0u8; len];
    reader.read_tensor(t, &mut buf)?;
    Ok(buf)
}

fn read_tensor_f32(reader: &GgufFileReader, index: &GgufIndex, name: &str) -> Result<Vec<f32>> {
    let t = index
        .tensor(name)
        .ok_or_else(|| RuntimeError::Http(format!("missing Qwen3-ASR audio tensor `{name}`")))?;
    let bytes = read_tensor_bytes(reader, t)?;
    let n_elem = t.shape().iter().copied().product::<u64>() as usize;
    let mut out = vec![0.0f32; n_elem];
    dequantize_row(&bytes, t.dtype, &mut out)?;
    Ok(out)
}

fn read_linear(reader: &GgufFileReader, index: &GgufIndex, name: &str) -> Result<LinearWeight> {
    let t = index
        .tensor(name)
        .ok_or_else(|| RuntimeError::Http(format!("missing Qwen3-ASR audio tensor `{name}`")))?;
    let dims: Vec<usize> = t.shape().iter().map(|&d| d as usize).collect();
    let data = read_tensor_bytes(reader, t)?;
    LinearWeight::from_tensor(t.dtype, &dims, data)
}

fn read_conv2d(
    reader: &GgufFileReader,
    index: &GgufIndex,
    w_name: &str,
    b_name: &str,
) -> Result<Conv2dLayer> {
    let wt = index
        .tensor(w_name)
        .ok_or_else(|| RuntimeError::Http(format!("missing Qwen3-ASR conv tensor `{w_name}`")))?;
    let shape = wt.shape();
    // GGML Conv2d shape order: [kw, kh, in_ch, out_ch].
    let kw = shape.first().copied().unwrap_or(3) as usize;
    let kh = shape.get(1).copied().unwrap_or(3) as usize;
    let in_ch = shape.get(2).copied().unwrap_or(1) as usize;
    let out_ch = shape.get(3).copied().unwrap_or(1) as usize;
    let weight = read_tensor_f32(reader, index, w_name)?;
    let bias = read_tensor_f32(reader, index, b_name)?;
    Ok(Conv2dLayer {
        in_ch,
        out_ch,
        kh,
        kw,
        weight,
        bias,
    })
}

impl Qwen3AsrAudioEncoder {
    /// Loads the Qwen3-ASR AuT audio encoder from a validated `mmproj-Qwen3-ASR-*.gguf` file.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let p = path.as_ref();
        let index = GgufIndex::from_file(p, &ParseOptions::default())?;
        let reader = GgufFileReader::open(p, AccessPattern::Sequential)?;

        let has_audio = index.get_u32("clip.has_audio_encoder").unwrap_or(0) != 0
            || index.tensor("a.conv2d.1.weight").is_some();
        if !has_audio {
            return Err(RuntimeError::Http(
                "mmproj GGUF does not contain a Qwen3-ASR audio encoder".to_owned(),
            ));
        }

        let d_model = index
            .get_u32("clip.audio.embedding_length")
            .unwrap_or(896) as usize;
        let n_heads = index
            .get_u32("clip.audio.attention.head_count")
            .unwrap_or(14) as usize;
        let n_layers = index.get_u32("clip.audio.block_count").unwrap_or(18) as usize;
        let n_mels = index.get_u32("clip.audio.num_mel_bins").unwrap_or(128) as usize;
        let proj_dim = index
            .get_u32("clip.audio.projection_dim")
            .unwrap_or(1024) as usize;
        let ln_eps = index
            .get_f32("clip.audio.attention.layer_norm_epsilon")
            .unwrap_or(1e-5);

        let pos_t = index
            .tensor("a.position_embd.weight")
            .ok_or_else(|| RuntimeError::Http("missing `a.position_embd.weight`".to_owned()))?;
        let max_pos = pos_t.shape().get(1).copied().unwrap_or(1500) as usize;
        let pos_emb = read_tensor_f32(&reader, &index, "a.position_embd.weight")?;

        let conv1 = read_conv2d(&reader, &index, "a.conv2d.1.weight", "a.conv2d.1.bias")?;
        let conv2 = read_conv2d(&reader, &index, "a.conv2d.2.weight", "a.conv2d.2.bias")?;
        let conv3 = read_conv2d(&reader, &index, "a.conv2d.3.weight", "a.conv2d.3.bias")?;
        let conv_out = read_linear(&reader, &index, "a.conv_out.weight")?;

        let mut blocks = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let pfx = format!("a.blk.{i}");
            blocks.push(AudioEncoderBlock {
                ln1_w: read_tensor_f32(&reader, &index, &format!("{pfx}.ln1.weight"))?,
                ln1_b: read_tensor_f32(&reader, &index, &format!("{pfx}.ln1.bias"))?,
                q_w: read_linear(&reader, &index, &format!("{pfx}.attn_q.weight"))?,
                q_b: read_tensor_f32(&reader, &index, &format!("{pfx}.attn_q.bias"))?,
                k_w: read_linear(&reader, &index, &format!("{pfx}.attn_k.weight"))?,
                k_b: read_tensor_f32(&reader, &index, &format!("{pfx}.attn_k.bias"))?,
                v_w: read_linear(&reader, &index, &format!("{pfx}.attn_v.weight"))?,
                v_b: read_tensor_f32(&reader, &index, &format!("{pfx}.attn_v.bias"))?,
                out_w: read_linear(&reader, &index, &format!("{pfx}.attn_out.weight"))?,
                out_b: read_tensor_f32(&reader, &index, &format!("{pfx}.attn_out.bias"))?,
                ln2_w: read_tensor_f32(&reader, &index, &format!("{pfx}.ln2.weight"))?,
                ln2_b: read_tensor_f32(&reader, &index, &format!("{pfx}.ln2.bias"))?,
                fc1_w: read_linear(&reader, &index, &format!("{pfx}.ffn_up.weight"))?,
                fc1_b: read_tensor_f32(&reader, &index, &format!("{pfx}.ffn_up.bias"))?,
                fc2_w: read_linear(&reader, &index, &format!("{pfx}.ffn_down.weight"))?,
                fc2_b: read_tensor_f32(&reader, &index, &format!("{pfx}.ffn_down.bias"))?,
            });
        }

        let post_ln_w = read_tensor_f32(&reader, &index, "a.post_ln.weight")?;
        let post_ln_b = read_tensor_f32(&reader, &index, "a.post_ln.bias")?;
        let mlp_1_w = read_linear(&reader, &index, "mm.a.mlp.1.weight")?;
        let mlp_1_b = read_tensor_f32(&reader, &index, "mm.a.mlp.1.bias")?;
        let mlp_2_w = read_linear(&reader, &index, "mm.a.mlp.2.weight")?;
        let mlp_2_b = read_tensor_f32(&reader, &index, "mm.a.mlp.2.bias")?;

        let mut mel_filters = build_slaney_mel_filters(n_mels);
        if mel_filters.len() != n_mels * WHISPER_N_FFT_BINS {
            mel_filters.resize(n_mels * WHISPER_N_FFT_BINS, 0.0);
        }

        Ok(Self {
            d_model,
            n_heads,
            n_mels,
            proj_dim,
            ln_eps,
            mel_filters,
            pos_emb,
            max_pos,
            conv1,
            conv2,
            conv3,
            conv_out,
            blocks,
            post_ln_w,
            post_ln_b,
            mlp_1_w,
            mlp_1_b,
            mlp_2_w,
            mlp_2_b,
        })
    }

    /// Encodes a <= 30s 16 kHz mono PCM slice into `(flat_embeddings, n_audio_tokens)` in LLM hidden space.
    pub fn encode_pcm_chunk(
        &self,
        pcm_16k: &[f32],
        engine: Option<&ComputeEngine>,
    ) -> Result<(Vec<f32>, usize)> {
        let (mel, n_frames) = compute_unpadded_whisper_mel(pcm_16k, self.n_mels, &self.mel_filters);
        let chunk_w = QWEN3_ASR_N_WINDOW * 2; // 100 mel frames
        let n_chunks = n_frames.div_ceil(chunk_w).max(1);
        let max_chunk_w = if n_chunks > 1 { chunk_w } else { n_frames };

        let mut hidden_all: Vec<f32> = Vec::new();
        let mut t3_per_chunk_max = 0usize;

        for ci in 0..n_chunks {
            let t_start = ci * chunk_w;
            let t_end = (t_start + chunk_w).min(n_frames);
            let real_t = t_end - t_start;
            let valid_tokens = qwen3_asr_feat_output_len(real_t);

            // Pad each Mel chunk to `max_chunk_w` along width axis to mirror PyTorch pad_sequence.
            let mut patch = vec![0.0f32; self.n_mels * max_chunk_w];
            for m in 0..self.n_mels {
                let src_row = &mel[m * n_frames + t_start..m * n_frames + t_end];
                patch[m * max_chunk_w..m * max_chunk_w + real_t].copy_from_slice(src_row);
            }

            let (c1, h1, w1) = self.conv1.forward_gelu(&patch, self.n_mels, max_chunk_w);
            let (c2, h2, w2) = self.conv2.forward_gelu(&c1, h1, w1);
            let (c3, h3, w3) = self.conv3.forward_gelu(&c2, h2, w2);
            if t3_per_chunk_max == 0 {
                t3_per_chunk_max = w3;
            }

            // Permute [c_out, f=h3, t=w3] -> [t=w3, c_out * f]
            let cf = self.conv3.out_ch * h3;
            let mut flat = vec![0.0f32; w3 * cf];
            for t in 0..w3 {
                let dst = &mut flat[t * cf..(t + 1) * cf];
                for c in 0..self.conv3.out_ch {
                    for f in 0..h3 {
                        dst[c * h3 + f] = c3[(c * h3 + f) * w3 + t];
                    }
                }
            }

            let proj = self.conv_out.matmul_add_bias(&flat, w3, None, engine)?;
            let keep = valid_tokens.min(w3);
            for t in 0..keep {
                let pos_off = t.min(self.max_pos.saturating_sub(1)) * self.d_model;
                let row = &proj[t * self.d_model..(t + 1) * self.d_model];
                let pos_row = &self.pos_emb[pos_off..pos_off + self.d_model];
                hidden_all.extend(row.iter().zip(pos_row).map(|(a, b)| a + b));
            }
        }

        let total_tokens = hidden_all.len() / self.d_model.max(1);
        if total_tokens == 0 {
            return Ok((Vec::new(), 0));
        }

        let win_mul = (QWEN3_ASR_N_WINDOW_INFER / chunk_w).max(1);
        let window_aftercnn = (t3_per_chunk_max.max(1) * win_mul).max(1);

        let mut hidden = hidden_all;
        for blk in &self.blocks {
            let norm1 = layer_norm_batch_eps(
                &hidden,
                total_tokens,
                self.d_model,
                &blk.ln1_w,
                &blk.ln1_b,
                self.ln_eps,
            );
            let q = blk.q_w.matmul_add_bias(&norm1, total_tokens, Some(&blk.q_b), engine)?;
            let k = blk.k_w.matmul_add_bias(&norm1, total_tokens, Some(&blk.k_b), engine)?;
            let v = blk.v_w.matmul_add_bias(&norm1, total_tokens, Some(&blk.v_b), engine)?;

            // Ragged window attention across disjoint chunks of `window_aftercnn` tokens.
            let mut attn_cat = Vec::with_capacity(hidden.len());
            let mut w_start = 0usize;
            while w_start < total_tokens {
                let w_end = (w_start + window_aftercnn).min(total_tokens);
                let w_len = w_end - w_start;
                let q_w = &q[w_start * self.d_model..w_end * self.d_model];
                let k_w = &k[w_start * self.d_model..w_end * self.d_model];
                let v_w = &v[w_start * self.d_model..w_end * self.d_model];
                let win_out = multi_head_attention(
                    q_w,
                    k_w,
                    v_w,
                    w_len,
                    w_len,
                    self.n_heads,
                    self.d_model,
                    false,
                );
                attn_cat.extend_from_slice(&win_out);
                w_start = w_end;
            }

            let attn_proj = blk
                .out_w
                .matmul_add_bias(&attn_cat, total_tokens, Some(&blk.out_b), engine)?;
            for (h, a) in hidden.iter_mut().zip(attn_proj.iter()) {
                *h += *a;
            }

            let norm2 = layer_norm_batch_eps(
                &hidden,
                total_tokens,
                self.d_model,
                &blk.ln2_w,
                &blk.ln2_b,
                self.ln_eps,
            );
            let mut ffn = blk
                .fc1_w
                .matmul_add_bias(&norm2, total_tokens, Some(&blk.fc1_b), engine)?;
            gelu_exact_inplace(&mut ffn);
            let ffn_out = blk
                .fc2_w
                .matmul_add_bias(&ffn, total_tokens, Some(&blk.fc2_b), engine)?;
            for (h, f) in hidden.iter_mut().zip(ffn_out.iter()) {
                *h += *f;
            }
        }

        let post = layer_norm_batch_eps(
            &hidden,
            total_tokens,
            self.d_model,
            &self.post_ln_w,
            &self.post_ln_b,
            self.ln_eps,
        );
        let mut mid = self
            .mlp_1_w
            .matmul_add_bias(&post, total_tokens, Some(&self.mlp_1_b), engine)?;
        gelu_exact_inplace(&mut mid);
        let out = self
            .mlp_2_w
            .matmul_add_bias(&mid, total_tokens, Some(&self.mlp_2_b), engine)?;
        Ok((out, total_tokens))
    }

    pub fn proj_dim(&self) -> usize {
        self.proj_dim
    }
}

/// Canonical Qwen3-ASR language name mapping matching `SUPPORTED_LANGUAGES`.
pub fn canonical_qwen3_asr_language(code: Option<&str>) -> Option<(&'static str, &'static str)> {
    let raw = code?.trim();
    if raw.is_empty() || raw.eq_ignore_ascii_case("auto") {
        return None;
    }
    match raw.to_ascii_lowercase().as_str() {
        "ms" | "bm" | "malay" | "bahasa" | "bahasa melayu" | "zsm" => Some(("Malay", "ms")),
        "id" | "indonesian" | "bahasa indonesia" => Some(("Indonesian", "id")),
        "en" | "english" => Some(("English", "en")),
        "zh" | "chinese" | "mandarin" => Some(("Chinese", "zh")),
        "yue" | "cantonese" => Some(("Cantonese", "yue")),
        "ar" | "arabic" => Some(("Arabic", "ar")),
        "ja" | "japanese" => Some(("Japanese", "ja")),
        "ko" | "korean" => Some(("Korean", "ko")),
        "th" | "thai" => Some(("Thai", "th")),
        "vi" | "vietnamese" => Some(("Vietnamese", "vi")),
        "hi" | "hindi" => Some(("Hindi", "hi")),
        "fr" | "french" => Some(("French", "fr")),
        "de" | "german" => Some(("German", "de")),
        "es" | "spanish" => Some(("Spanish", "es")),
        "pt" | "portuguese" => Some(("Portuguese", "pt")),
        "ru" | "russian" => Some(("Russian", "ru")),
        "tr" | "turkish" => Some(("Turkish", "tr")),
        "fil" | "filipino" | "tl" | "tagalog" => Some(("Filipino", "fil")),
        _ => None,
    }
}

fn lang_name_to_iso(name: &str) -> &'static str {
    match name.trim().to_ascii_lowercase().as_str() {
        "malay" => "ms",
        "indonesian" => "id",
        "english" => "en",
        "chinese" => "zh",
        "cantonese" => "yue",
        "arabic" => "ar",
        "japanese" => "ja",
        "korean" => "ko",
        "thai" => "th",
        "vietnamese" => "vi",
        "hindi" => "hi",
        "french" => "fr",
        "german" => "de",
        "spanish" => "es",
        "portuguese" => "pt",
        "russian" => "ru",
        "turkish" => "tr",
        "filipino" => "fil",
        _ => "auto",
    }
}

/// Parses Qwen3-ASR raw output (`"language Malay<asr_text>..."`) into `(iso_lang, clean_text)`.
pub fn parse_qwen3_asr_output(raw: &str, forced_iso: Option<&str>) -> (String, String) {
    let trimmed = raw
        .trim()
        .trim_end_matches("<|im_end|>")
        .trim_end_matches("<|endoftext|>")
        .trim();
    if trimmed.is_empty() {
        return (forced_iso.unwrap_or("en").to_owned(), String::new());
    }
    if let Some(iso) = forced_iso {
        let cleaned = trimmed
            .split_once("<asr_text>")
            .map(|(_, t)| t.trim())
            .unwrap_or(trimmed);
        return (iso.to_owned(), cleaned.to_owned());
    }
    if let Some((meta, text)) = trimmed.split_once("<asr_text>") {
        let meta_low = meta.to_ascii_lowercase();
        if meta_low.contains("language none") {
            let t = text.trim();
            if t.is_empty() {
                return (String::new(), String::new());
            }
            return ("auto".to_owned(), t.to_owned());
        }
        let mut lang = "auto".to_owned();
        for line in meta.lines() {
            let l = line.trim();
            if let Some(val) = l
                .strip_prefix("language ")
                .or_else(|| l.strip_prefix("Language "))
            {
                let v = val.trim();
                if !v.is_empty() {
                    lang = lang_name_to_iso(v).to_owned();
                }
                break;
            }
        }
        return (lang, text.trim().to_owned());
    }
    ("auto".to_owned(), trimmed.to_owned())
}

/// Complete offline 2026 Qwen3-ASR STT model (`Qwen3-ASR-*.gguf` decoder + `mmproj-Qwen3-ASR-*.gguf` encoder).
pub struct Qwen3AsrModel {
    pub model_name: String,
    pub model_path: PathBuf,
    pub mmproj_path: PathBuf,
    encoder: Qwen3AsrAudioEncoder,
    decoder: CipanionRuntime,
}

impl Qwen3AsrModel {
    /// Opens a Qwen3-ASR model pair (`model_path` + companion `mmproj_path`).
    pub fn from_files<P1: AsRef<Path>, P2: AsRef<Path>>(
        model_path: P1,
        mmproj_path: P2,
    ) -> Result<Self> {
        let m_path = model_path.as_ref().to_path_buf();
        let mm_path = mmproj_path.as_ref().to_path_buf();
        let encoder = Qwen3AsrAudioEncoder::open(&mm_path)?;

        let mut cfg = RuntimeConfig::for_profile(RuntimeProfile::Balanced);
        cfg.context_len = Some(2048);
        cfg.kv_precision = KvCachePrecision::F16;
        cfg.prefix_disk_swap = false;
        cfg.draft_model_path = None;
        cfg.mmproj_path = None; // Audio mmproj handled directly by Qwen3AsrAudioEncoder, never VisionProjector.
        let decoder = CipanionRuntime::open(&m_path, cfg)?;

        let model_name = m_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Qwen3-ASR")
            .to_owned();

        Ok(Self {
            model_name,
            model_path: m_path,
            mmproj_path: mm_path,
            encoder,
            decoder,
        })
    }

    /// Transcribes 16 kHz mono PCM samples using 30s silence-boundary chunks cleanly.
    pub fn transcribe_pcm16k(
        &mut self,
        pcm_16k: &[f32],
        language_hint: Option<&str>,
    ) -> Result<TranscriptionResult> {
        let t0 = Instant::now();
        let duration_secs = pcm_16k.len() as f32 / WHISPER_SAMPLE_RATE as f32;
        let slices = if pcm_16k.len() <= WHISPER_CHUNK_SAMPLES {
            vec![(0usize, pcm_16k.len())]
        } else {
            split_pcm16k_chunks(pcm_16k)
        };

        let forced = canonical_qwen3_asr_language(language_hint);
        let pre_text = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>";
        let post_text = match forced {
            Some((lang_name, _)) => format!(
                "<|audio_end|><|im_end|>\n<|im_start|>assistant\nlanguage {lang_name}<asr_text>"
            ),
            None => "<|audio_end|><|im_end|>\n<|im_start|>assistant\n".to_owned(),
        };

        let params = GenerationParams {
            max_tokens: 512,
            sampling: SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                min_p: 0.0,
                repeat_penalty: 1.05,
                dry_multiplier: 0.0,
                seed: 42,
                ..SamplingParams::default()
            },
            add_bos: Some(false),
            enable_thinking: Some(false),
            ..GenerationParams::default()
        };

        let mut full_text = String::new();
        let mut segments = Vec::with_capacity(slices.len());
        let mut final_lang = forced.map(|(_, iso)| iso).unwrap_or("en").to_owned();

        for (start_s, end_s) in slices {
            let chunk = &pcm_16k[start_s..end_s];
            let (audio_embeds, n_audio_tokens) =
                self.encoder.encode_pcm_chunk(chunk, Some(&self.decoder.engine))?;
            let stats = self.decoder.prefill_interleaved_embeddings_and_decode(
                pre_text,
                &audio_embeds,
                n_audio_tokens,
                &post_text,
                &params,
                |_| true,
            )?;
            let (seg_lang, seg_text) =
                parse_qwen3_asr_output(&stats.text, forced.map(|(_, iso)| iso));
            if !seg_lang.is_empty() && seg_lang != "auto" {
                final_lang = seg_lang;
            }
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use cipanion_core::{GgmlType, GgufTensorSpec, GgufWriter, MetadataValue};
    use std::collections::BTreeMap;

    /// Minimal in-memory GGUF builder for synthetic test fixtures.
    #[derive(Default)]
    struct TestGguf {
        meta: BTreeMap<String, MetadataValue>,
        tensors: Vec<(String, Vec<u64>, Vec<u8>)>,
    }

    impl TestGguf {
        fn insert_metadata(&mut self, key: &str, val: MetadataValue) {
            self.meta.insert(key.to_owned(), val);
        }

        fn write_file(&self, path: &Path) -> std::io::Result<()> {
            let specs = self
                .tensors
                .iter()
                .map(|(n, d, _)| GgufTensorSpec::new(n.clone(), d.clone(), GgmlType::F32).unwrap())
                .collect();
            let file = std::fs::File::create(path)?;
            let mut w = GgufWriter::start(file, &self.meta, specs, 32).unwrap();
            for (_, _, bytes) in &self.tensors {
                w.write_next_tensor(bytes).unwrap();
            }
            w.finish().unwrap();
            Ok(())
        }
    }

    #[test]
    fn computes_exact_qwen3_asr_conv_output_token_lengths() {
        assert_eq!(qwen3_asr_feat_output_len(0), 0);
        assert_eq!(qwen3_asr_feat_output_len(1), 1);
        assert_eq!(qwen3_asr_feat_output_len(50), 7);
        assert_eq!(qwen3_asr_feat_output_len(100), 13);
        assert_eq!(qwen3_asr_feat_output_len(200), 26);
        assert_eq!(qwen3_asr_feat_output_len(150), 20);
    }

    #[test]
    fn parses_language_tagged_and_forced_qwen3_asr_outputs() {
        let (lang, txt) = parse_qwen3_asr_output("language Malay<asr_text>Apa khabar semua?<|im_end|>", None);
        assert_eq!(lang, "ms");
        assert_eq!(txt, "Apa khabar semua?");

        let (empty_lang, empty_txt) = parse_qwen3_asr_output("language None<asr_text>", None);
        assert!(empty_lang.is_empty());
        assert!(empty_txt.is_empty());

        let (forced_lang, forced_txt) =
            parse_qwen3_asr_output("Selamat pagi Malaysia.<|im_end|>", Some("ms"));
        assert_eq!(forced_lang, "ms");
        assert_eq!(forced_txt, "Selamat pagi Malaysia.");
    }

    #[test]
    fn synthetic_qwen3_asr_encoder_and_decoder_transcribe_finite_end_to_end() {
        let dir = std::env::temp_dir().join(format!("cipanion_q3asr_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mm_path = dir.join("mmproj-Qwen3-ASR-Test.gguf");
        let llm_path = dir.join("Qwen3-ASR-Test.gguf");

        // 1. Build compact synthetic `mmproj-Qwen3-ASR` GGUF (`d_model=16, n_heads=2, n_layers=1, proj_dim=16`).
        let d_model = 16usize;
        let conv_ch = 2usize;
        let ffn_dim = 32usize;
        let proj_dim = 16usize;
        let n_mels = 128usize;
        let mut mm_w = TestGguf::default();
        mm_w.insert_metadata("general.architecture", MetadataValue::String("clip".to_owned()));
        mm_w.insert_metadata("clip.has_audio_encoder", MetadataValue::U32(1));
        mm_w.insert_metadata("clip.audio.embedding_length", MetadataValue::U32(d_model as u32));
        mm_w.insert_metadata("clip.audio.attention.head_count", MetadataValue::U32(2));
        mm_w.insert_metadata("clip.audio.block_count", MetadataValue::U32(1));
        mm_w.insert_metadata("clip.audio.num_mel_bins", MetadataValue::U32(n_mels as u32));
        mm_w.insert_metadata("clip.audio.projection_dim", MetadataValue::U32(proj_dim as u32));
        mm_w.insert_metadata(
            "clip.audio.attention.layer_norm_epsilon",
            MetadataValue::F32(1e-5),
        );

        let f32_bytes = |n: usize, val: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 4);
            for i in 0..n {
                let v = val * (1.0 + ((i % 7) as f32) * 0.05);
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };
        let add_f32 = |w: &mut TestGguf, name: &str, dims: Vec<u64>, val: f32| {
            let n: usize = dims.iter().product::<u64>() as usize;
            w.tensors.push((name.to_owned(), dims, f32_bytes(n, val)));
        };

        add_f32(&mut mm_w, "a.position_embd.weight", vec![d_model as u64, 64], 0.01);
        add_f32(&mut mm_w, "a.conv2d.1.weight", vec![3, 3, 1, conv_ch as u64], 0.02);
        add_f32(&mut mm_w, "a.conv2d.1.bias", vec![1, 1, conv_ch as u64], 0.0);
        add_f32(&mut mm_w, "a.conv2d.2.weight", vec![3, 3, conv_ch as u64, conv_ch as u64], 0.02);
        add_f32(&mut mm_w, "a.conv2d.2.bias", vec![1, 1, conv_ch as u64], 0.0);
        add_f32(&mut mm_w, "a.conv2d.3.weight", vec![3, 3, conv_ch as u64, conv_ch as u64], 0.02);
        add_f32(&mut mm_w, "a.conv2d.3.bias", vec![1, 1, conv_ch as u64], 0.0);
        add_f32(&mut mm_w, "a.conv_out.weight", vec![(conv_ch * 16) as u64, d_model as u64], 0.01);

        add_f32(&mut mm_w, "a.blk.0.ln1.weight", vec![d_model as u64], 1.0);
        add_f32(&mut mm_w, "a.blk.0.ln1.bias", vec![d_model as u64], 0.0);
        for k in ["attn_q", "attn_k", "attn_v", "attn_out"] {
            add_f32(&mut mm_w, &format!("a.blk.0.{k}.weight"), vec![d_model as u64, d_model as u64], 0.01);
            add_f32(&mut mm_w, &format!("a.blk.0.{k}.bias"), vec![d_model as u64], 0.0);
        }
        add_f32(&mut mm_w, "a.blk.0.ln2.weight", vec![d_model as u64], 1.0);
        add_f32(&mut mm_w, "a.blk.0.ln2.bias", vec![d_model as u64], 0.0);
        add_f32(&mut mm_w, "a.blk.0.ffn_up.weight", vec![d_model as u64, ffn_dim as u64], 0.01);
        add_f32(&mut mm_w, "a.blk.0.ffn_up.bias", vec![ffn_dim as u64], 0.0);
        add_f32(&mut mm_w, "a.blk.0.ffn_down.weight", vec![ffn_dim as u64, d_model as u64], 0.01);
        add_f32(&mut mm_w, "a.blk.0.ffn_down.bias", vec![d_model as u64], 0.0);
        add_f32(&mut mm_w, "a.post_ln.weight", vec![d_model as u64], 1.0);
        add_f32(&mut mm_w, "a.post_ln.bias", vec![d_model as u64], 0.0);
        add_f32(&mut mm_w, "mm.a.mlp.1.weight", vec![d_model as u64, d_model as u64], 0.02);
        add_f32(&mut mm_w, "mm.a.mlp.1.bias", vec![d_model as u64], 0.0);
        add_f32(&mut mm_w, "mm.a.mlp.2.weight", vec![d_model as u64, proj_dim as u64], 0.02);
        add_f32(&mut mm_w, "mm.a.mlp.2.bias", vec![proj_dim as u64], 0.0);
        mm_w.write_file(&mm_path).unwrap();

        // 2. Build compact synthetic `qwen3vl` decoder GGUF (`vocab=16, hidden=16, ffn=32, 1 layer`).
        let mut lw = TestGguf::default();
        lw.insert_metadata("general.architecture", MetadataValue::String("qwen3vl".to_owned()));
        lw.insert_metadata("general.name", MetadataValue::String("Qwen3-ASR-Test".to_owned()));
        lw.insert_metadata("qwen3vl.block_count", MetadataValue::U32(1));
        lw.insert_metadata("qwen3vl.context_length", MetadataValue::U32(256));
        lw.insert_metadata("qwen3vl.embedding_length", MetadataValue::U32(16));
        lw.insert_metadata("qwen3vl.feed_forward_length", MetadataValue::U32(32));
        lw.insert_metadata("qwen3vl.attention.head_count", MetadataValue::U32(2));
        lw.insert_metadata("qwen3vl.attention.head_count_kv", MetadataValue::U32(2));
        lw.insert_metadata("qwen3vl.attention.key_length", MetadataValue::U32(8));
        lw.insert_metadata("qwen3vl.attention.value_length", MetadataValue::U32(8));
        lw.insert_metadata("qwen3vl.rope.freq_base", MetadataValue::F32(1_000_000.0));
        lw.insert_metadata("qwen3vl.attention.layer_norm_rms_epsilon", MetadataValue::F32(1e-6));
        lw.insert_metadata("tokenizer.ggml.model", MetadataValue::String("gpt2".to_owned()));
        lw.insert_metadata("tokenizer.ggml.pre", MetadataValue::String("qwen2".to_owned()));
        let tokens = vec![
            "<|endoftext|>".to_owned(),
            "<|im_start|>".to_owned(),
            "<|im_end|>".to_owned(),
            "<|audio_start|>".to_owned(),
            "<|audio_end|>".to_owned(),
            "<asr_text>".to_owned(),
            "system".to_owned(),
            "user".to_owned(),
            "assistant".to_owned(),
            "\n".to_owned(),
            "language".to_owned(),
            " Malay".to_owned(),
            "hello".to_owned(),
            " dunia".to_owned(),
            " ".to_owned(),
            ".".to_owned(),
        ];
        lw.insert_metadata(
            "tokenizer.ggml.tokens",
            MetadataValue::Array(tokens.into_iter().map(MetadataValue::String).collect()),
        );
        lw.insert_metadata("tokenizer.ggml.eos_token_id", MetadataValue::U32(2));
        lw.insert_metadata("tokenizer.ggml.bos_token_id", MetadataValue::U32(0));
        add_f32(&mut lw, "token_embd.weight", vec![16, 16], 0.02);
        add_f32(&mut lw, "output_norm.weight", vec![16], 1.0);
        add_f32(&mut lw, "output.weight", vec![16, 16], 0.02);
        add_f32(&mut lw, "blk.0.attn_norm.weight", vec![16], 1.0);
        add_f32(&mut lw, "blk.0.attn_q_norm.weight", vec![8], 1.0);
        add_f32(&mut lw, "blk.0.attn_k_norm.weight", vec![8], 1.0);
        for k in ["attn_q", "attn_k", "attn_v", "attn_output"] {
            add_f32(&mut lw, &format!("blk.0.{k}.weight"), vec![16, 16], 0.02);
        }
        add_f32(&mut lw, "blk.0.ffn_norm.weight", vec![16], 1.0);
        add_f32(&mut lw, "blk.0.ffn_gate.weight", vec![16, 32], 0.02);
        add_f32(&mut lw, "blk.0.ffn_up.weight", vec![16, 32], 0.02);
        add_f32(&mut lw, "blk.0.ffn_down.weight", vec![32, 16], 0.02);
        lw.write_file(&llm_path).unwrap();

        let mut model = Qwen3AsrModel::from_files(&llm_path, &mm_path).unwrap();
        let pcm = vec![0.1f32; 16_000]; // 1.0s -> 100 mel frames -> 13 audio tokens
        let (emb, n_tok) = model.encoder.encode_pcm_chunk(&pcm, Some(&model.decoder.engine)).unwrap();
        assert_eq!(n_tok, 13);
        assert_eq!(emb.len(), 13 * 16);
        assert!(emb.iter().all(|v| v.is_finite()));

        let res = model.transcribe_pcm16k(&pcm, Some("ms")).unwrap();
        assert_eq!(res.language, "ms");
        assert!((res.duration_secs - 1.0).abs() < 1e-3);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
