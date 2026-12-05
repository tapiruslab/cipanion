//! Pure-Rust zero-dependency Vision Multimodal Encoder (`mmproj.gguf` — SigLIP / CLIP / ViT).
//!
//! Supports on-demand image decoding (`PNG`, `BMP`, `PPM` + base64 `data:image/...` URLs),
//! bilinear resizing, patch embedding, bidirectional ViT/SigLIP Transformer blocks, and
//! multimodal projection heads (`idefics3` / SmolVLM pixel-shuffle, `gemma3` 4x4 pooling +
//! soft-emb RMSNorm, and generic `mlp` LLaVA projectors).
//!
//! Designed for **On-Demand 3-Tier Execution**: vision weights are read from the companion
//! `mmproj.gguf` only while encoding an attached image and dropped immediately afterward so
//! GPU VRAM and host RAM remain dedicated to LLM token generation.

use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use cipanion_compute::{
    ComputeEngine, GgmlType, dequantize_row, dot_f32, gelu_tanh, layer_norm, rms_norm,
    softmax_inplace,
};
use cipanion_core::{GgufIndex, ParseOptions, TensorInfo};
use cipanion_io_streamer::{AccessPattern, GgufFileReader};

use crate::error::{Result, RuntimeError};

/// Decoded 8-bit RGB image (`width * height * 3` bytes, row-major RGB).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// Supported `mmproj` multimodal projector architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionProjectorKind {
    /// SmolVLM / SmolVLM2 (`clip.projector_type = "idefics3"`): spatial pixel-shuffle + `mm.model.fc`.
    Idefics3,
    /// Gemma 3 Vision (`clip.projector_type = "gemma3"`): 4x4 avg-pool + `mm.soft_emb_norm` + `mm.input_projection`.
    Gemma3,
    /// Gemma 4 Vision (`clip.projector_type = "gemma4"`): spatial avg-pool + `mm.soft_emb_norm` + `mm.input_projection`.
    Gemma4,
    /// Qwen2-VL / Qwen2.5-VL / Qwen3-VL (`qwen2vl`/`qwen2_5_vl`/`qwen3vl`): 2x2 patch merger + 2-layer MLP.
    Qwen2Vl,
    /// Meta Llama 4 Vision (`llama4`/`mllama`): spatial pixel-shuffle + linear/MLP projector.
    Llama4,
    /// Classic LLaVA / CLIP 2-layer MLP (`mm.0` + GELU + `mm.2`).
    Mlp,
}

impl VisionProjectorKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Idefics3 => "idefics3",
            Self::Gemma3 => "gemma3",
            Self::Gemma4 => "gemma4",
            Self::Qwen2Vl => "qwen2vl",
            Self::Llama4 => "llama4",
            Self::Mlp => "mlp",
        }
    }
}

/// Parsed hyperparameters from a companion `mmproj-*.gguf` vision projector file.
#[derive(Debug, Clone)]
pub struct VisionProjectorMeta {
    pub path: PathBuf,
    pub name: String,
    pub kind: VisionProjectorKind,
    pub image_size: usize,
    pub patch_size: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub block_count: usize,
    pub head_count: usize,
    pub projection_dim: usize,
    pub scale_factor: usize,
    pub layer_norm_eps: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub use_gelu: bool,
}

impl VisionProjectorMeta {
    /// Number of projected visual tokens injected into the LLM per encoded image.
    pub fn output_token_count(&self) -> usize {
        let grid = (self.image_size / self.patch_size.max(1)).max(1);
        match self.kind {
            VisionProjectorKind::Idefics3 | VisionProjectorKind::Llama4 => {
                let s = m_scale_or(self.scale_factor, 1);
                let out_g = (grid / s).max(1);
                out_g * out_g
            }
            VisionProjectorKind::Qwen2Vl => {
                let s = m_scale_or(self.scale_factor, 2);
                let out_g = (grid / s).max(1);
                out_g * out_g
            }
            VisionProjectorKind::Gemma3 | VisionProjectorKind::Gemma4 => {
                let s = self.scale_factor.max(4);
                let out_g = (grid / s).max(1);
                out_g * out_g
            }
            VisionProjectorKind::Mlp => grid * grid,
        }
    }
}

#[inline]
fn m_scale_or(val: usize, fallback: usize) -> usize {
    if val == 0 { fallback } else { val }
}

const DEFAULT_IMAGE_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Telemetry for the multi-turn [`ImageEmbeddingCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ImageCacheStats {
    pub entries: usize,
    pub bytes_used: usize,
    pub max_bytes: usize,
    pub hits: u64,
    pub misses: u64,
}

struct CachedImageEmb {
    embeddings: Vec<f32>,
    n_tokens: usize,
    byte_size: usize,
    last_used: u64,
}

/// Bounded LRU cache storing encoded visual token embeddings keyed by content hash
/// so multi-turn conversations referencing the same image skip redundant ViT passes.
struct ImageEmbeddingCache {
    entries: HashMap<u128, CachedImageEmb>,
    bytes_used: usize,
    max_bytes: usize,
    tick: u64,
    hits: u64,
    misses: u64,
}

impl ImageEmbeddingCache {
    fn new(max_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            bytes_used: 0,
            max_bytes,
            tick: 0,
            hits: 0,
            misses: 0,
        }
    }

    fn get(&mut self, key: u128) -> Option<(Vec<f32>, usize)> {
        if let Some(entry) = self.entries.get_mut(&key) {
            self.tick += 1;
            entry.last_used = self.tick;
            self.hits += 1;
            Some((entry.embeddings.clone(), entry.n_tokens))
        } else {
            self.misses += 1;
            None
        }
    }

    fn insert(&mut self, key: u128, embeddings: Vec<f32>, n_tokens: usize) {
        let byte_size = embeddings.len() * std::mem::size_of::<f32>();
        if byte_size > self.max_bytes {
            return;
        }
        if let Some(prev) = self.entries.remove(&key) {
            self.bytes_used = self.bytes_used.saturating_sub(prev.byte_size);
        }
        while self.bytes_used + byte_size > self.max_bytes && !self.entries.is_empty() {
            let Some(&evict_key) = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| k)
            else {
                break;
            };
            if let Some(removed) = self.entries.remove(&evict_key) {
                self.bytes_used = self.bytes_used.saturating_sub(removed.byte_size);
            }
        }
        self.tick += 1;
        self.bytes_used += byte_size;
        self.entries.insert(
            key,
            CachedImageEmb {
                embeddings,
                n_tokens,
                byte_size,
                last_used: self.tick,
            },
        );
    }

    fn stats(&self) -> ImageCacheStats {
        ImageCacheStats {
            entries: self.entries.len(),
            bytes_used: self.bytes_used,
            max_bytes: self.max_bytes,
            hits: self.hits,
            misses: self.misses,
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.bytes_used = 0;
    }
}

fn hash_image_key(img: &RgbImage, expected_llm_dim: usize) -> u128 {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for &v in &(img.width as u64).to_le_bytes() {
        h1 = (h1 ^ v as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &v in &(img.height as u64).to_le_bytes() {
        h2 = (h2 ^ v as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &v in &(expected_llm_dim as u64).to_le_bytes() {
        h1 = (h1 ^ v as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    for (idx, chunk) in img.rgb.chunks(8).enumerate() {
        let mut word = 0u64;
        for (i, &b) in chunk.iter().enumerate() {
            word |= (b as u64) << (i * 8);
        }
        if idx & 1 == 0 {
            h1 = (h1 ^ word).wrapping_mul(0x0000_0100_0000_01b3);
        } else {
            h2 = (h2 ^ word).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    ((h1 as u128) << 64) | (h2 as u128)
}

/// Lightweight handle to a validated `mmproj-*.gguf` file.
///
/// Holds only the parsed GGUF header index (~100 KiB) plus a bounded LRU embedding cache for
/// multi-turn conversations; actual tensor weights are streamed on-demand and released immediately.
pub struct VisionProjector {
    meta: VisionProjectorMeta,
    index: GgufIndex,
    cache: Mutex<ImageEmbeddingCache>,
}

impl VisionProjector {
    /// Inspects and validates an `mmproj-*.gguf` vision projector file without pinning its weights.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let index = GgufIndex::from_file(&path_buf, &ParseOptions::default())?;

        let has_vision = index
            .get_bool("clip.has_vision_encoder")
            .unwrap_or_else(|| index.tensor("v.patch_embd.weight").is_some());
        if !has_vision || index.tensor("v.patch_embd.weight").is_none() {
            return Err(RuntimeError::InvalidConfig(
                "mmproj GGUF does not contain a supported vision encoder (`v.patch_embd.weight`)",
            ));
        }

        let proj_str = index
            .get_str("clip.projector_type")
            .unwrap_or("mlp")
            .to_ascii_lowercase();
        let kind = if proj_str.contains("gemma4") {
            VisionProjectorKind::Gemma4
        } else if proj_str.contains("gemma3") || index.tensor("mm.input_projection.weight").is_some()
        {
            VisionProjectorKind::Gemma3
        } else if proj_str.contains("qwen2") || proj_str.contains("qwen3") {
            VisionProjectorKind::Qwen2Vl
        } else if proj_str.contains("llama4") || proj_str.contains("mllama") {
            VisionProjectorKind::Llama4
        } else if proj_str.contains("idefics3") || index.tensor("mm.model.fc.weight").is_some() {
            VisionProjectorKind::Idefics3
        } else {
            VisionProjectorKind::Mlp
        };

        let image_size = index.get_u32("clip.vision.image_size").unwrap_or(384) as usize;
        let patch_size = index.get_u32("clip.vision.patch_size").unwrap_or(14) as usize;
        let embedding_length = index
            .get_u32("clip.vision.embedding_length")
            .ok_or(RuntimeError::InvalidConfig(
                "mmproj missing `clip.vision.embedding_length`",
            ))? as usize;
        let feed_forward_length = index
            .get_u32("clip.vision.feed_forward_length")
            .unwrap_or((embedding_length * 4) as u32) as usize;
        let block_count = index
            .get_u32("clip.vision.block_count")
            .ok_or(RuntimeError::InvalidConfig(
                "mmproj missing `clip.vision.block_count`",
            ))? as usize;
        let head_count = index
            .get_u32("clip.vision.attention.head_count")
            .unwrap_or(12) as usize;
        let projection_dim = index
            .get_u32("clip.vision.projection_dim")
            .unwrap_or(embedding_length as u32) as usize;
        let default_scale = match kind {
            VisionProjectorKind::Gemma3 | VisionProjectorKind::Gemma4 => 4,
            VisionProjectorKind::Qwen2Vl | VisionProjectorKind::Llama4 => 2,
            VisionProjectorKind::Idefics3 | VisionProjectorKind::Mlp => 1,
        };
        let scale_factor = index
            .get_u32("clip.vision.projector.scale_factor")
            .or_else(|| index.get_u32("clip.vision.spatial_merge_size"))
            .unwrap_or(default_scale) as usize;
        let layer_norm_eps = index
            .get_f32("clip.vision.attention.layer_norm_epsilon")
            .unwrap_or(1e-6);
        let use_gelu = index.get_bool("clip.use_gelu").unwrap_or(true);

        let mut image_mean = [0.5f32; 3];
        let mut image_std = [0.5f32; 3];
        if let Ok(file) = File::open(&path_buf) {
            let mut br = BufReader::new(file);
            if let Ok(Some(mean)) = index.read_f32_array(&mut br, "clip.vision.image_mean")
                && mean.len() >= 3
            {
                image_mean = [mean[0], mean[1], mean[2]];
            }
            if let Ok(Some(std)) = index.read_f32_array(&mut br, "clip.vision.image_std")
                && std.len() >= 3
            {
                image_std = [std[0], std[1], std[2]];
            }
        }

        let name = index
            .get_str("general.name")
            .map(str::to_owned)
            .unwrap_or_else(|| {
                path_buf
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("mmproj.gguf")
                    .to_owned()
            });

        if patch_size == 0 || image_size < patch_size || head_count == 0 || embedding_length % head_count != 0 {
            return Err(RuntimeError::InvalidConfig(
                "invalid vision encoder dimensions in mmproj GGUF",
            ));
        }

        Ok(Self {
            meta: VisionProjectorMeta {
                path: path_buf,
                name,
                kind,
                image_size,
                patch_size,
                embedding_length,
                feed_forward_length,
                block_count,
                head_count,
                projection_dim,
                scale_factor,
                layer_norm_eps,
                image_mean,
                image_std,
                use_gelu,
            },
            index,
            cache: Mutex::new(ImageEmbeddingCache::new(DEFAULT_IMAGE_CACHE_MAX_BYTES)),
        })
    }

    pub fn meta(&self) -> &VisionProjectorMeta {
        &self.meta
    }

    pub fn cache_stats(&self) -> ImageCacheStats {
        self.cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats()
    }

    pub fn clear_cache(&self) {
        self.cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// Decodes a `data:image/...;base64,...` URL and encodes it into `[n_tokens, projection_dim]`
    /// LLM embedding vectors using on-demand streaming from `mmproj.gguf`.
    pub fn encode_data_url(
        &self,
        engine: &ComputeEngine,
        data_url: &str,
        expected_llm_dim: usize,
    ) -> Result<(Vec<f32>, usize)> {
        let img = decode_image_data_url(data_url)?;
        self.encode_image(engine, &img, expected_llm_dim)
    }

    /// Runs the full Vision Transformer + multimodal projector forward pass on `img`,
    /// returning `(flat_embeddings, n_visual_tokens)` where `flat_embeddings.len() == n_visual_tokens * expected_llm_dim`.
    pub fn encode_image(
        &self,
        engine: &ComputeEngine,
        img: &RgbImage,
        expected_llm_dim: usize,
    ) -> Result<(Vec<f32>, usize)> {
        let m = &self.meta;
        if m.projection_dim != expected_llm_dim {
            return Err(RuntimeError::Http(format!(
                "vision projector output dim ({}) does not match active LLM hidden_dim ({expected_llm_dim}); please pair matching model and mmproj files",
                m.projection_dim
            )));
        }

        let cache_key = hash_image_key(img, expected_llm_dim);
        if let Some(hit) = self
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(cache_key)
        {
            return Ok(hit);
        }

        let reader = GgufFileReader::open(&m.path, AccessPattern::Sequential)?;
        let p = m.patch_size;
        let merge_s = m_scale_or(m.scale_factor, 2);
        // Qwen2-VL / Qwen3-VL / Qwen3.5-VL support native dynamic resolution (multiples of `p * merge_s`).
        // Cap working side at 256px (e.g. 16x16=256 patches -> 64 merged vision tokens) so interactive
        // laptop vision stays sub-second while preserving full spatial fidelity.
        let eff_size = if m.kind == VisionProjectorKind::Qwen2Vl && m.image_size > 256 {
            let unit = (p * merge_s).max(1);
            ((256 / unit).max(1)) * unit
        } else {
            m.image_size
        };
        let resized = resize_bilinear(img, eff_size, eff_size);

        let grid = eff_size / p;
        let n_patches = grid * grid;
        let patch_dim = 3 * p * p;
        let d = m.embedding_length;
        let n_heads = m.head_count;
        let head_dim = d / n_heads;

        // 1. Extract normalized patches laid out to match GGUF Conv2D [p, p, 3, d]:
        //    for each patch, c in 0..3 (outer), py in 0..p, px in 0..p (inner).
        let mut patches = vec![0.0f32; n_patches * patch_dim];
        for gy in 0..grid {
            for gx in 0..grid {
                let patch_idx = gy * grid + gx;
                let dst = &mut patches[patch_idx * patch_dim..(patch_idx + 1) * patch_dim];
                for c in 0..3 {
                    let mean = m.image_mean[c];
                    let inv_std = if m.image_std[c].abs() > 1e-8 {
                        1.0 / m.image_std[c]
                    } else {
                        1.0
                    };
                    for py in 0..p {
                        let iy = gy * p + py;
                        for px in 0..p {
                            let ix = gx * p + px;
                            let pix = resized.rgb[(iy * eff_size + ix) * 3 + c] as f32 / 255.0;
                            dst[(c * p + py) * p + px] = (pix - mean) * inv_std;
                        }
                    }
                }
            }
        }

        // 2. Patch embedding projection (`v.patch_embd.weight` [p, p, 3, d] -> [patch_dim, d]).
        //    Qwen2-VL / Qwen3-VL / Qwen3.5-VL also store a second temporal frame kernel
        //    (`v.patch_embd.weight.1`); for static images both frames are identical, so their
        //    projections sum directly.
        let patch_w_info = self
            .index
            .tensor("v.patch_embd.weight")
            .ok_or(RuntimeError::MissingTensor("v.patch_embd.weight"))?;
        let patch_w_bytes = read_tensor_bytes(&reader, patch_w_info)?;
        let mut hidden = vec![0.0f32; n_patches * d];
        engine.matmul(
            &patch_w_bytes,
            patch_w_info.dtype,
            d,
            patch_dim,
            &patches,
            n_patches,
            &mut hidden,
        )?;
        drop(patch_w_bytes);
        if let Some(patch_w1_info) = self.index.tensor("v.patch_embd.weight.1") {
            let patch_w1_bytes = read_tensor_bytes(&reader, patch_w1_info)?;
            let mut hidden_t1 = vec![0.0f32; n_patches * d];
            engine.matmul(
                &patch_w1_bytes,
                patch_w1_info.dtype,
                d,
                patch_dim,
                &patches,
                n_patches,
                &mut hidden_t1,
            )?;
            for (h, &h1) in hidden.iter_mut().zip(hidden_t1.iter()) {
                *h += h1;
            }
        }
        drop(patches);

        if let Some(bias_t) = self.index.tensor("v.patch_embd.bias") {
            let bias = read_tensor_f32(&reader, bias_t)?;
            add_bias_rows(&mut hidden, n_patches, d, &bias);
        }

        // 3. Add learned position embeddings (`v.position_embd.weight` [d, n_pos]).
        if let Some(pos_t) = self.index.tensor("v.position_embd.weight") {
            let pos_w = read_tensor_f32(&reader, pos_t)?;
            let n_pos = pos_w.len() / d;
            if n_pos == n_patches {
                for (h, &pv) in hidden.iter_mut().zip(pos_w.iter()) {
                    *h += pv;
                }
            } else if n_pos == n_patches + 1 {
                // Skip leading [CLS] position embedding if present.
                for (h, &pv) in hidden.iter_mut().zip(pos_w[d..].iter()) {
                    *h += pv;
                }
            } else if n_pos > 0 {
                let orig_g = (n_pos as f64).sqrt().round() as usize;
                if orig_g * orig_g == n_pos && orig_g >= 2 && grid >= 2 {
                    // Exact bilinear interpolation with align_corners=true (matches Qwen3-VL / llama.cpp).
                    let scale = (orig_g - 1) as f32 / (grid - 1) as f32;
                    for gy in 0..grid {
                        let sy = gy as f32 * scale;
                        let y0 = (sy.floor() as usize).min(orig_g - 1);
                        let y1 = (y0 + 1).min(orig_g - 1);
                        let wy = sy - y0 as f32;
                        for gx in 0..grid {
                            let sx = gx as f32 * scale;
                            let x0 = (sx.floor() as usize).min(orig_g - 1);
                            let x1 = (x0 + 1).min(orig_g - 1);
                            let wx = sx - x0 as f32;
                            let dst = &mut hidden[(gy * grid + gx) * d..(gy * grid + gx + 1) * d];
                            let p00 = &pos_w[(y0 * orig_g + x0) * d..];
                            let p01 = &pos_w[(y0 * orig_g + x1) * d..];
                            let p10 = &pos_w[(y1 * orig_g + x0) * d..];
                            let p11 = &pos_w[(y1 * orig_g + x1) * d..];
                            let w00 = (1.0 - wy) * (1.0 - wx);
                            let w01 = (1.0 - wy) * wx;
                            let w10 = wy * (1.0 - wx);
                            let w11 = wy * wx;
                            for k in 0..d {
                                dst[k] +=
                                    w00 * p00[k] + w01 * p01[k] + w10 * p10[k] + w11 * p11[k];
                            }
                        }
                    }
                } else {
                    for i in 0..n_patches {
                        let src_idx = (i * n_pos / n_patches).min(n_pos - 1);
                        let dst_row = &mut hidden[i * d..(i + 1) * d];
                        let src_row = &pos_w[src_idx * d..(src_idx + 1) * d];
                        for (a, &b) in dst_row.iter_mut().zip(src_row.iter()) {
                            *a += b;
                        }
                    }
                }
            }
        }

        // Optional pre-LN (used in some CLIP variants).
        if let Some(pre_w_t) = self.index.tensor("v.pre_ln.weight") {
            let pre_w = read_tensor_f32(&reader, pre_w_t)?;
            let pre_b = read_optional_f32(&reader, &self.index, "v.pre_ln.bias")?;
            let mut normed = vec![0.0f32; n_patches * d];
            for i in 0..n_patches {
                layer_norm(
                    &mut normed[i * d..(i + 1) * d],
                    &hidden[i * d..(i + 1) * d],
                    &pre_w,
                    pre_b.as_deref(),
                    m.layer_norm_eps,
                )?;
            }
            hidden = normed;
        }

        // 4. Bidirectional Vision Transformer blocks (`v.blk.{i}.*`), streamed layer by layer.
        let mut norm_buf = vec![0.0f32; n_patches * d];
        let mut q_buf = vec![0.0f32; n_patches * d];
        let mut k_buf = vec![0.0f32; n_patches * d];
        let mut v_buf = vec![0.0f32; n_patches * d];
        let mut attn_ctx = vec![0.0f32; n_patches * d];
        let mut proj_buf = vec![0.0f32; n_patches * d];
        let mut scores = vec![0.0f32; n_patches];
        let attn_scale = 1.0 / (head_dim as f32).sqrt();

        for layer_idx in 0..m.block_count {
            let prefix = format!("v.blk.{layer_idx}");

            // Pre-attention LayerNorm (`ln1`).
            let ln1_w = read_named_f32(&reader, &self.index, &format!("{prefix}.ln1.weight"))?;
            let ln1_b = read_optional_f32(&reader, &self.index, &format!("{prefix}.ln1.bias"))?;
            for i in 0..n_patches {
                layer_norm(
                    &mut norm_buf[i * d..(i + 1) * d],
                    &hidden[i * d..(i + 1) * d],
                    &ln1_w,
                    ln1_b.as_deref(),
                    m.layer_norm_eps,
                )?;
            }

            // Q, K, V projections (supports fused `attn_qkv.weight` for Qwen3-VL / Qwen3.5-VL
            // as well as separate `attn_q` / `attn_k` / `attn_v` tensors).
            let qkv_name = format!("{prefix}.attn_qkv.weight");
            if self.index.tensor(&qkv_name).is_some() {
                let mut qkv_buf = vec![0.0f32; n_patches * 3 * d];
                linear_proj(
                    engine,
                    &reader,
                    &self.index,
                    &qkv_name,
                    Some(&format!("{prefix}.attn_qkv.bias")),
                    &norm_buf,
                    n_patches,
                    d,
                    3 * d,
                    &mut qkv_buf,
                )?;
                for i in 0..n_patches {
                    let row = &qkv_buf[i * 3 * d..(i + 1) * 3 * d];
                    q_buf[i * d..(i + 1) * d].copy_from_slice(&row[..d]);
                    k_buf[i * d..(i + 1) * d].copy_from_slice(&row[d..2 * d]);
                    v_buf[i * d..(i + 1) * d].copy_from_slice(&row[2 * d..3 * d]);
                }
            } else {
                linear_proj(
                    engine,
                    &reader,
                    &self.index,
                    &format!("{prefix}.attn_q.weight"),
                    Some(&format!("{prefix}.attn_q.bias")),
                    &norm_buf,
                    n_patches,
                    d,
                    d,
                    &mut q_buf,
                )?;
                linear_proj(
                    engine,
                    &reader,
                    &self.index,
                    &format!("{prefix}.attn_k.weight"),
                    Some(&format!("{prefix}.attn_k.bias")),
                    &norm_buf,
                    n_patches,
                    d,
                    d,
                    &mut k_buf,
                )?;
                linear_proj(
                    engine,
                    &reader,
                    &self.index,
                    &format!("{prefix}.attn_v.weight"),
                    Some(&format!("{prefix}.attn_v.bias")),
                    &norm_buf,
                    n_patches,
                    d,
                    d,
                    &mut v_buf,
                )?;
            }

            // 2D Vision M-RoPE for Qwen2-VL / Qwen2.5-VL / Qwen3-VL / Qwen3.5-VL
            // (`GGML_ROPE_TYPE_VISION`, base=10000, quarter=head_dim/4).
            if m.kind == VisionProjectorKind::Qwen2Vl && head_dim >= 4 && head_dim % 4 == 0 {
                let half = head_dim / 2;
                let quarter = head_dim / 4;
                let inv_q = -1.0f32 / (quarter as f32);
                let ln_base = 10_000.0f32.ln();
                for gy in 0..grid {
                    for gx in 0..grid {
                        let tok = gy * grid + gx;
                        for buf in [&mut q_buf, &mut k_buf] {
                            let row = &mut buf[tok * d..(tok + 1) * d];
                            for h in 0..n_heads {
                                let head = &mut row[h * head_dim..(h + 1) * head_dim];
                                for k in 0..quarter {
                                    let inv_freq = ((k as f32) * inv_q * ln_base).exp();
                                    let (sy, cy) = ((gy as f32) * inv_freq).sin_cos();
                                    let y0 = head[k];
                                    let y1 = head[k + half];
                                    head[k] = y0 * cy - y1 * sy;
                                    head[k + half] = y0 * sy + y1 * cy;

                                    let (sx, cx) = ((gx as f32) * inv_freq).sin_cos();
                                    let x0 = head[quarter + k];
                                    let x1 = head[quarter + k + half];
                                    head[quarter + k] = x0 * cx - x1 * sx;
                                    head[quarter + k + half] = x0 * sx + x1 * cx;
                                }
                            }
                        }
                    }
                }
            }

            // Full bidirectional multi-head self-attention.
            attn_ctx.fill(0.0);
            for h in 0..n_heads {
                let h_off = h * head_dim;
                for qi in 0..n_patches {
                    let q_slice = &q_buf[qi * d + h_off..qi * d + h_off + head_dim];
                    for ki in 0..n_patches {
                        let k_slice = &k_buf[ki * d + h_off..ki * d + h_off + head_dim];
                        scores[ki] = dot_f32(q_slice, k_slice) * attn_scale;
                    }
                    softmax_inplace(&mut scores);
                    let out_slice = &mut attn_ctx[qi * d + h_off..qi * d + h_off + head_dim];
                    for (ki, &w) in scores.iter().enumerate() {
                        if w == 0.0 {
                            continue;
                        }
                        let v_slice = &v_buf[ki * d + h_off..ki * d + h_off + head_dim];
                        for (dst, &vv) in out_slice.iter_mut().zip(v_slice.iter()) {
                            *dst += w * vv;
                        }
                    }
                }
            }

            // Attention output projection + residual.
            linear_proj(
                engine,
                &reader,
                &self.index,
                &format!("{prefix}.attn_out.weight"),
                Some(&format!("{prefix}.attn_out.bias")),
                &attn_ctx,
                n_patches,
                d,
                d,
                &mut proj_buf,
            )?;
            for (dst, &src) in hidden.iter_mut().zip(proj_buf.iter()) {
                *dst += src;
            }

            // Pre-FFN LayerNorm (`ln2`).
            let ln2_w = read_named_f32(&reader, &self.index, &format!("{prefix}.ln2.weight"))?;
            let ln2_b = read_optional_f32(&reader, &self.index, &format!("{prefix}.ln2.bias"))?;
            for i in 0..n_patches {
                layer_norm(
                    &mut norm_buf[i * d..(i + 1) * d],
                    &hidden[i * d..(i + 1) * d],
                    &ln2_w,
                    ln2_b.as_deref(),
                    m.layer_norm_eps,
                )?;
            }

            // Auto-detect fc1 (d -> d_ff) vs fc2 (d_ff -> d) because SmolVLM/idefics3 names
            // expand=`ffn_down` and contract=`ffn_up`, whereas Gemma3 names expand=`ffn_up`
            // and contract=`ffn_down`!
            let up_name = format!("{prefix}.ffn_up.weight");
            let down_name = format!("{prefix}.ffn_down.weight");
            let up_t = self.index.tensor(&up_name).ok_or(RuntimeError::Http(format!(
                "mmproj missing tensor `{up_name}`"
            )))?;
            let down_t = self.index.tensor(&down_name).ok_or(RuntimeError::Http(format!(
                "mmproj missing tensor `{down_name}`"
            )))?;
            let (fc1_w, fc1_b, fc2_w, fc2_b, d_ff) = if up_t.shape().first().copied() == Some(d as u64)
                && up_t.shape().get(1).copied().unwrap_or(0) > d as u64
            {
                (
                    up_name,
                    format!("{prefix}.ffn_up.bias"),
                    down_name,
                    format!("{prefix}.ffn_down.bias"),
                    up_t.shape()[1] as usize,
                )
            } else {
                (
                    down_name,
                    format!("{prefix}.ffn_down.bias"),
                    up_name,
                    format!("{prefix}.ffn_up.bias"),
                    down_t.shape().get(1).copied().unwrap_or(m.feed_forward_length as u64) as usize,
                )
            };

            let mut ffn_mid = vec![0.0f32; n_patches * d_ff];
            linear_proj(
                engine,
                &reader,
                &self.index,
                &fc1_w,
                Some(&fc1_b),
                &norm_buf,
                n_patches,
                d,
                d_ff,
                &mut ffn_mid,
            )?;
            for v in &mut ffn_mid {
                *v = if m.use_gelu {
                    gelu_tanh(*v)
                } else {
                    quick_gelu(*v)
                };
            }
            linear_proj(
                engine,
                &reader,
                &self.index,
                &fc2_w,
                Some(&fc2_b),
                &ffn_mid,
                n_patches,
                d_ff,
                d,
                &mut proj_buf,
            )?;
            for (dst, &src) in hidden.iter_mut().zip(proj_buf.iter()) {
                *dst += src;
            }
        }

        // 5. Post-encoder LayerNorm (`v.post_ln`).
        if let Some(post_w_t) = self.index.tensor("v.post_ln.weight") {
            let post_w = read_tensor_f32(&reader, post_w_t)?;
            let post_b = read_optional_f32(&reader, &self.index, "v.post_ln.bias")?;
            for i in 0..n_patches {
                layer_norm(
                    &mut norm_buf[i * d..(i + 1) * d],
                    &hidden[i * d..(i + 1) * d],
                    &post_w,
                    post_b.as_deref(),
                    m.layer_norm_eps,
                )?;
            }
            hidden.copy_from_slice(&norm_buf);
        }

        // 6. Multimodal projector head -> LLM embedding space (`[n_out, projection_dim]`).
        let result: (Vec<f32>, usize) = match m.kind {
            VisionProjectorKind::Idefics3 | VisionProjectorKind::Llama4 => {
                let s = m.scale_factor.max(1);
                let out_g = (grid / s).max(1);
                let n_out = out_g * out_g;
                let merged_dim = d * s * s;
                let mut shuffled = vec![0.0f32; n_out * merged_dim];
                for oy in 0..out_g {
                    for ox in 0..out_g {
                        let out_tok = oy * out_g + ox;
                        let dst = &mut shuffled[out_tok * merged_dim..(out_tok + 1) * merged_dim];
                        let mut k = 0usize;
                        for dy in 0..s {
                            for dx in 0..s {
                                let src_tok = (oy * s + dy) * grid + (ox * s + dx);
                                dst[k * d..(k + 1) * d]
                                    .copy_from_slice(&hidden[src_tok * d..(src_tok + 1) * d]);
                                k += 1;
                            }
                        }
                    }
                }
                if self.index.tensor("mm.model.fc.weight").is_some() {
                    let mut out = vec![0.0f32; n_out * m.projection_dim];
                    linear_proj(
                        engine,
                        &reader,
                        &self.index,
                        "mm.model.fc.weight",
                        Some("mm.model.fc.bias"),
                        &shuffled,
                        n_out,
                        merged_dim,
                        m.projection_dim,
                        &mut out,
                    )?;
                    (out, n_out)
                } else {
                    // Llama 4 2-layer projector (`mm.0.weight` + GELU + `mm.2.weight`)
                    let mm0 = self
                        .index
                        .tensor("mm.0.weight")
                        .ok_or(RuntimeError::MissingTensor("mm.0.weight"))?;
                    let mid_dim = mm0
                        .shape()
                        .get(1)
                        .copied()
                        .unwrap_or(m.projection_dim as u64) as usize;
                    let mut mid = vec![0.0f32; n_out * mid_dim];
                    linear_proj(
                        engine,
                        &reader,
                        &self.index,
                        "mm.0.weight",
                        Some("mm.0.bias"),
                        &shuffled,
                        n_out,
                        merged_dim,
                        mid_dim,
                        &mut mid,
                    )?;
                    for v in &mut mid {
                        *v = gelu_tanh(*v);
                    }
                    if self.index.tensor("mm.2.weight").is_some() {
                        let mut out = vec![0.0f32; n_out * m.projection_dim];
                        linear_proj(
                            engine,
                            &reader,
                            &self.index,
                            "mm.2.weight",
                            Some("mm.2.bias"),
                            &mid,
                            n_out,
                            mid_dim,
                            m.projection_dim,
                            &mut out,
                        )?;
                        (out, n_out)
                    } else {
                        (mid, n_out)
                    }
                }
            }
            VisionProjectorKind::Qwen2Vl => {
                // Qwen2-VL / Qwen2.5-VL / Qwen3-VL: optional post RMSNorm + 2x2 spatial patch merger + 2-layer MLP
                let s = m_scale_or(m.scale_factor, 2);
                let out_g = (grid / s).max(1);
                let n_out = out_g * out_g;
                let merged_dim = d * s * s;
                let mut merged = vec![0.0f32; n_out * merged_dim];
                for oy in 0..out_g {
                    for ox in 0..out_g {
                        let out_tok = oy * out_g + ox;
                        let dst = &mut merged[out_tok * merged_dim..(out_tok + 1) * merged_dim];
                        let mut k = 0usize;
                        for dy in 0..s {
                            for dx in 0..s {
                                let src_tok = (oy * s + dy) * grid + (ox * s + dx);
                                dst[k * d..(k + 1) * d]
                                    .copy_from_slice(&hidden[src_tok * d..(src_tok + 1) * d]);
                                k += 1;
                            }
                        }
                    }
                }
                let (w0, b0, w2, b2) = if self.index.tensor("mm.0.weight").is_some() {
                    ("mm.0.weight", "mm.0.bias", "mm.2.weight", "mm.2.bias")
                } else {
                    (
                        "mm.mlp.0.weight",
                        "mm.mlp.0.bias",
                        "mm.mlp.2.weight",
                        "mm.mlp.2.bias",
                    )
                };
                let mm0 = self
                    .index
                    .tensor(w0)
                    .ok_or(RuntimeError::MissingTensor("mm.0.weight"))?;
                let mid_dim = mm0.shape().get(1).copied().unwrap_or(merged_dim as u64) as usize;
                let mut mid = vec![0.0f32; n_out * mid_dim];
                linear_proj(
                    engine,
                    &reader,
                    &self.index,
                    w0,
                    Some(b0),
                    &merged,
                    n_out,
                    merged_dim,
                    mid_dim,
                    &mut mid,
                )?;
                for v in &mut mid {
                    *v = gelu_tanh(*v);
                }
                if self.index.tensor(w2).is_some() {
                    let mut out = vec![0.0f32; n_out * m.projection_dim];
                    linear_proj(
                        engine,
                        &reader,
                        &self.index,
                        w2,
                        Some(b2),
                        &mid,
                        n_out,
                        mid_dim,
                        m.projection_dim,
                        &mut out,
                    )?;
                    (out, n_out)
                } else {
                    (mid, n_out)
                }
            }
            VisionProjectorKind::Gemma3 | VisionProjectorKind::Gemma4 => {
                let s = m.scale_factor.max(4);
                let out_g = (grid / s).max(1);
                let n_out = out_g * out_g;
                let inv_area = 1.0 / (s * s) as f32;
                let mut pooled = vec![0.0f32; n_out * d];
                for oy in 0..out_g {
                    for ox in 0..out_g {
                        let out_tok = oy * out_g + ox;
                        let dst = &mut pooled[out_tok * d..(out_tok + 1) * d];
                        for dy in 0..s {
                            for dx in 0..s {
                                let src_tok = (oy * s + dy) * grid + (ox * s + dx);
                                let src = &hidden[src_tok * d..(src_tok + 1) * d];
                                for (a, &b) in dst.iter_mut().zip(src.iter()) {
                                    *a += b * inv_area;
                                }
                            }
                        }
                    }
                }
                if let Some(norm_t) = self.index.tensor("mm.soft_emb_norm.weight") {
                    let norm_w = read_tensor_f32(&reader, norm_t)?;
                    let mut normed = vec![0.0f32; n_out * d];
                    for i in 0..n_out {
                        rms_norm(
                            &mut normed[i * d..(i + 1) * d],
                            &pooled[i * d..(i + 1) * d],
                            &norm_w,
                            m.layer_norm_eps,
                        )?;
                    }
                    pooled = normed;
                }
                let mut out = vec![0.0f32; n_out * m.projection_dim];
                linear_proj_auto_transpose(
                    engine,
                    &reader,
                    &self.index,
                    "mm.input_projection.weight",
                    None,
                    &pooled,
                    n_out,
                    d,
                    m.projection_dim,
                    &mut out,
                )?;
                (out, n_out)
            }
            VisionProjectorKind::Mlp => {
                let mm0 = self
                    .index
                    .tensor("mm.0.weight")
                    .ok_or(RuntimeError::MissingTensor("mm.0.weight"))?;
                let mid_dim = mm0.shape().get(1).copied().unwrap_or(m.projection_dim as u64) as usize;
                let mut mid = vec![0.0f32; n_patches * mid_dim];
                linear_proj(
                    engine,
                    &reader,
                    &self.index,
                    "mm.0.weight",
                    Some("mm.0.bias"),
                    &hidden,
                    n_patches,
                    d,
                    mid_dim,
                    &mut mid,
                )?;
                for v in &mut mid {
                    *v = gelu_tanh(*v);
                }
                if self.index.tensor("mm.2.weight").is_some() {
                    let mut out = vec![0.0f32; n_patches * m.projection_dim];
                    linear_proj(
                        engine,
                        &reader,
                        &self.index,
                        "mm.2.weight",
                        Some("mm.2.bias"),
                        &mid,
                        n_patches,
                        mid_dim,
                        m.projection_dim,
                        &mut out,
                    )?;
                    (out, n_patches)
                } else {
                    (mid, n_patches)
                }
            }
        };

        self.cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(cache_key, result.0.clone(), result.1);
        Ok(result)
    }
}

#[inline]
fn quick_gelu(x: f32) -> f32 {
    x / (1.0 + (-1.702 * x).exp())
}

fn add_bias_rows(buf: &mut [f32], n_rows: usize, dim: usize, bias: &[f32]) {
    if bias.len() < dim {
        return;
    }
    for r in 0..n_rows {
        let row = &mut buf[r * dim..(r + 1) * dim];
        for (dst, &b) in row.iter_mut().zip(bias[..dim].iter()) {
            *dst += b;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn linear_proj(
    engine: &ComputeEngine,
    reader: &GgufFileReader,
    index: &GgufIndex,
    weight_name: &str,
    bias_name: Option<&str>,
    x: &[f32],
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    out: &mut [f32],
) -> Result<()> {
    let w_t = index
        .tensor(weight_name)
        .ok_or_else(|| RuntimeError::Http(format!("mmproj missing tensor `{weight_name}`")))?;
    let w_bytes = read_tensor_bytes(reader, w_t)?;
    engine.matmul(&w_bytes, w_t.dtype, out_dim, in_dim, x, batch, out)?;
    if let Some(bn) = bias_name
        && let Some(bias) = read_optional_f32(reader, index, bn)?
    {
        add_bias_rows(out, batch, out_dim, &bias);
    }
    Ok(())
}

/// Linear projection that automatically handles transposed GGUF weights (`[out_dim, in_dim]`
/// such as Gemma 3's `mm.input_projection.weight`).
#[allow(clippy::too_many_arguments)]
fn linear_proj_auto_transpose(
    engine: &ComputeEngine,
    reader: &GgufFileReader,
    index: &GgufIndex,
    weight_name: &str,
    bias_name: Option<&str>,
    x: &[f32],
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    out: &mut [f32],
) -> Result<()> {
    let w_t = index
        .tensor(weight_name)
        .ok_or_else(|| RuntimeError::Http(format!("mmproj missing tensor `{weight_name}`")))?;
    let shape = w_t.shape();
    let is_transposed = shape.len() >= 2
        && shape[0] as usize == out_dim
        && shape[1] as usize == in_dim
        && out_dim != in_dim;

    if !is_transposed {
        return linear_proj(
            engine,
            reader,
            index,
            weight_name,
            bias_name,
            x,
            batch,
            in_dim,
            out_dim,
            out,
        );
    }

    // Dequantize transposed `[out_dim, in_dim]` (`in_dim` rows of `out_dim`) and transpose to
    // standard `[in_dim, out_dim]` (`out_dim` rows of `in_dim`) for fast matmul.
    let raw = read_tensor_f32(reader, w_t)?;
    let mut w_t_f32 = vec![0.0f32; out_dim * in_dim];
    for r in 0..in_dim {
        let src_row = &raw[r * out_dim..(r + 1) * out_dim];
        for c in 0..out_dim {
            w_t_f32[c * in_dim + r] = src_row[c];
        }
    }
    let mut w_bytes = Vec::with_capacity(w_t_f32.len() * 4);
    for &v in &w_t_f32 {
        w_bytes.extend_from_slice(&v.to_le_bytes());
    }
    engine.matmul(&w_bytes, GgmlType::F32, out_dim, in_dim, x, batch, out)?;
    if let Some(bn) = bias_name
        && let Some(bias) = read_optional_f32(reader, index, bn)?
    {
        add_bias_rows(out, batch, out_dim, &bias);
    }
    Ok(())
}

fn read_tensor_bytes(reader: &GgufFileReader, tensor: &TensorInfo) -> Result<Vec<u8>> {
    let len = usize::try_from(tensor.byte_size)
        .map_err(|_| RuntimeError::InvalidConfig("mmproj tensor byte_size exceeds usize"))?;
    let mut buf = vec![0u8; len];
    reader.read_tensor(tensor, &mut buf)?;
    Ok(buf)
}

fn read_tensor_f32(reader: &GgufFileReader, tensor: &TensorInfo) -> Result<Vec<f32>> {
    let bytes = read_tensor_bytes(reader, tensor)?;
    let n_elem = tensor.shape().iter().copied().product::<u64>() as usize;
    let mut out = vec![0.0f32; n_elem];
    dequantize_row(&bytes, tensor.dtype, &mut out)?;
    Ok(out)
}

fn read_named_f32(reader: &GgufFileReader, index: &GgufIndex, name: &str) -> Result<Vec<f32>> {
    let t = index
        .tensor(name)
        .ok_or_else(|| RuntimeError::Http(format!("mmproj missing tensor `{name}`")))?;
    read_tensor_f32(reader, t)
}

fn read_optional_f32(
    reader: &GgufFileReader,
    index: &GgufIndex,
    name: &str,
) -> Result<Option<Vec<f32>>> {
    match index.tensor(name) {
        Some(t) => Ok(Some(read_tensor_f32(reader, t)?)),
        None => Ok(None),
    }
}

/// Bilinearly resizes `img` to `dst_w x dst_h`.
pub fn resize_bilinear(img: &RgbImage, dst_w: usize, dst_h: usize) -> RgbImage {
    if img.width == dst_w && img.height == dst_h {
        return img.clone();
    }
    let mut out = vec![0u8; dst_w * dst_h * 3];
    let sw = img.width.max(1) as f32;
    let sh = img.height.max(1) as f32;
    let dw = dst_w.max(1) as f32;
    let dh = dst_h.max(1) as f32;

    for y in 0..dst_h {
        let fy = ((y as f32 + 0.5) * sh / dh - 0.5).clamp(0.0, (img.height - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(img.height - 1);
        let wy = fy - y0 as f32;

        for x in 0..dst_w {
            let fx = ((x as f32 + 0.5) * sw / dw - 0.5).clamp(0.0, (img.width - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(img.width - 1);
            let wx = fx - x0 as f32;

            let i00 = (y0 * img.width + x0) * 3;
            let i10 = (y0 * img.width + x1) * 3;
            let i01 = (y1 * img.width + x0) * 3;
            let i11 = (y1 * img.width + x1) * 3;
            let o = (y * dst_w + x) * 3;

            for c in 0..3 {
                let top = img.rgb[i00 + c] as f32 * (1.0 - wx) + img.rgb[i10 + c] as f32 * wx;
                let bot = img.rgb[i01 + c] as f32 * (1.0 - wx) + img.rgb[i11 + c] as f32 * wx;
                out[o + c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    RgbImage {
        width: dst_w,
        height: dst_h,
        rgb: out,
    }
}

// ============================================================================
// Pure-Rust Base64 + Image Decoders (PNG with RFC 1951 Inflate, BMP, PPM)
// ============================================================================

/// Decodes a `data:image/...;base64,...` data URL (or raw base64 image bytes) into an [`RgbImage`].
pub fn decode_image_data_url(data_url: &str) -> Result<RgbImage> {
    let b64 = if let Some(rest) = data_url.strip_prefix("data:") {
        let Some((_meta, payload)) = rest.split_once(",") else {
            return Err(RuntimeError::Http("malformed image data URL".to_owned()));
        };
        payload
    } else {
        data_url
    };
    let bytes = decode_base64(b64)?;
    decode_image_bytes(&bytes)
}

/// Decodes JPEG, PNG, BMP, or binary PPM (`P6`) bytes into an [`RgbImage`] with zero external dependencies.
pub fn decode_image_bytes(bytes: &[u8]) -> Result<RgbImage> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        decode_png(bytes)
    } else if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        decode_jpeg(bytes)
    } else if bytes.starts_with(b"BM") {
        decode_bmp(bytes)
    } else if bytes.starts_with(b"P6") {
        decode_ppm(bytes)
    } else {
        Err(RuntimeError::Http(
            "unsupported image format; send JPEG, PNG, BMP, or PPM".to_owned(),
        ))
    }
}

/// Pure-Rust RFC 4648 Base64 decoder (ignores ASCII whitespace).
pub fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = [0u8; 4];
    let mut n = 0usize;
    let mut pad = 0usize;

    for &b in input.as_bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => {
                pad += 1;
                0
            }
            _ => {
                return Err(RuntimeError::Http(format!(
                    "invalid base64 byte: 0x{b:02x}"
                )));
            }
        };
        buf[n] = val;
        n += 1;
        if n == 4 {
            out.push((buf[0] << 2) | (buf[1] >> 4));
            if pad < 2 {
                out.push((buf[1] << 4) | (buf[2] >> 2));
            }
            if pad < 1 {
                out.push((buf[2] << 6) | buf[3]);
            }
            n = 0;
            pad = 0;
        }
    }
    if n == 2 {
        out.push((buf[0] << 2) | (buf[1] >> 4));
    } else if n == 3 {
        out.push((buf[0] << 2) | (buf[1] >> 4));
        out.push((buf[1] << 4) | (buf[2] >> 2));
    }
    Ok(out)
}

/// Decodes uncompressed 24-bit or 32-bit Windows BMP images.
fn decode_bmp(bytes: &[u8]) -> Result<RgbImage> {
    if bytes.len() < 54 {
        return Err(RuntimeError::Http("truncated BMP header".to_owned()));
    }
    let data_offset = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
    let width = i32::from_le_bytes(bytes[18..22].try_into().unwrap());
    let height = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
    let bpp = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
    let compression = u32::from_le_bytes(bytes[30..34].try_into().unwrap());
    if width <= 0 || height == 0 || (bpp != 24 && bpp != 32) || compression != 0 {
        return Err(RuntimeError::Http(
            "unsupported BMP variant (expected uncompressed 24/32-bit)".to_owned(),
        ));
    }
    let w = width as usize;
    let h = height.unsigned_abs() as usize;
    let top_down = height < 0;
    let bytes_per_px = (bpp / 8) as usize;
    let row_stride = (w * bytes_per_px).next_multiple_of(4);
    if data_offset + row_stride * h > bytes.len() {
        return Err(RuntimeError::Http("truncated BMP pixel payload".to_owned()));
    }
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        let src_y = if top_down { y } else { h - 1 - y };
        let row = &bytes[data_offset + src_y * row_stride..];
        for x in 0..w {
            let s = x * bytes_per_px;
            let d = (y * w + x) * 3;
            rgb[d] = row[s + 2];
            rgb[d + 1] = row[s + 1];
            rgb[d + 2] = row[s];
        }
    }
    Ok(RgbImage {
        width: w,
        height: h,
        rgb,
    })
}

/// Decodes binary PPM (`P6`) RGB images.
fn decode_ppm(bytes: &[u8]) -> Result<RgbImage> {
    let mut i = 2usize;
    let mut nums = Vec::with_capacity(3);
    while nums.len() < 3 && i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let tok = std::str::from_utf8(&bytes[start..i])
            .map_err(|_| RuntimeError::Http("invalid PPM header".to_owned()))?;
        let val = tok
            .parse::<usize>()
            .map_err(|_| RuntimeError::Http("invalid PPM integer".to_owned()))?;
        nums.push(val);
    }
    if nums.len() < 3 || nums[0] == 0 || nums[1] == 0 || nums[2] != 255 {
        return Err(RuntimeError::Http("unsupported PPM dimensions/maxval".to_owned()));
    }
    if i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let need = nums[0] * nums[1] * 3;
    if i + need > bytes.len() {
        return Err(RuntimeError::Http("truncated PPM payload".to_owned()));
    }
    Ok(RgbImage {
        width: nums[0],
        height: nums[1],
        rgb: bytes[i..i + need].to_vec(),
    })
}

/// Pure-Rust PNG decoder supporting 8-bit Grayscale, RGB, Palette (PLTE), Gray+Alpha, and RGBA
/// with full RFC 1950/1951 zlib Inflate decompression and all 5 PNG scanline filters.
fn decode_png(bytes: &[u8]) -> Result<RgbImage> {
    let mut pos = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut idat = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let chunk_type = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start.saturating_add(len);
        if data_end + 4 > bytes.len() {
            return Err(RuntimeError::Http("truncated PNG chunk".to_owned()));
        }
        let chunk = &bytes[data_start..data_end];
        match chunk_type {
            b"IHDR" => {
                if chunk.len() < 13 {
                    return Err(RuntimeError::Http("invalid PNG IHDR".to_owned()));
                }
                width = u32::from_be_bytes(chunk[0..4].try_into().unwrap()) as usize;
                height = u32::from_be_bytes(chunk[4..8].try_into().unwrap()) as usize;
                bit_depth = chunk[8];
                color_type = chunk[9];
                interlace = chunk[12];
            }
            b"PLTE" => {
                for rgb in chunk.chunks_exact(3) {
                    palette.push([rgb[0], rgb[1], rgb[2]]);
                }
            }
            b"IDAT" => idat.extend_from_slice(chunk),
            b"IEND" => break,
            _ => {}
        }
        pos = data_end + 4;
    }

    if width == 0 || height == 0 || width > 8192 || height > 8192 {
        return Err(RuntimeError::Http("invalid PNG dimensions".to_owned()));
    }
    if bit_depth != 8 || interlace != 0 {
        return Err(RuntimeError::Http(
            "unsupported PNG bit depth or Adam7 interlace (expected 8-bit non-interlaced PNG)"
                .to_owned(),
        ));
    }

    let bpp = match color_type {
        0 | 3 => 1usize, // Gray / Indexed
        2 => 3,          // RGB
        4 => 2,          // Gray + Alpha
        6 => 4,          // RGBA
        _ => {
            return Err(RuntimeError::Http(format!(
                "unsupported PNG color type {color_type}"
            )));
        }
    };

    let raw = inflate_zlib(&idat)?;
    let stride = width * bpp;
    let expected = height * (1 + stride);
    if raw.len() < expected {
        return Err(RuntimeError::Http("decompressed PNG stream too short".to_owned()));
    }

    let mut prev_row = vec![0u8; stride];
    let mut cur_row = vec![0u8; stride];
    let mut rgb = vec![0u8; width * height * 3];

    for y in 0..height {
        let row_off = y * (1 + stride);
        let filter = raw[row_off];
        let src = &raw[row_off + 1..row_off + 1 + stride];

        for i in 0..stride {
            let a = if i >= bpp { cur_row[i - bpp] } else { 0 };
            let b = prev_row[i];
            let c = if i >= bpp { prev_row[i - bpp] } else { 0 };
            let recon = match filter {
                0 => src[i],
                1 => src[i].wrapping_add(a),
                2 => src[i].wrapping_add(b),
                3 => src[i].wrapping_add(((a as u16 + b as u16) >> 1) as u8),
                4 => src[i].wrapping_add(paeth_predictor(a, b, c)),
                _ => {
                    return Err(RuntimeError::Http(format!(
                        "invalid PNG filter byte {filter}"
                    )));
                }
            };
            cur_row[i] = recon;
        }

        for x in 0..width {
            let dst = (y * width + x) * 3;
            match color_type {
                0 => {
                    let g = cur_row[x];
                    rgb[dst] = g;
                    rgb[dst + 1] = g;
                    rgb[dst + 2] = g;
                }
                2 => {
                    let s = x * 3;
                    rgb[dst] = cur_row[s];
                    rgb[dst + 1] = cur_row[s + 1];
                    rgb[dst + 2] = cur_row[s + 2];
                }
                3 => {
                    let p = palette.get(cur_row[x] as usize).copied().unwrap_or([0, 0, 0]);
                    rgb[dst] = p[0];
                    rgb[dst + 1] = p[1];
                    rgb[dst + 2] = p[2];
                }
                4 => {
                    let s = x * 2;
                    let g = cur_row[s];
                    rgb[dst] = g;
                    rgb[dst + 1] = g;
                    rgb[dst + 2] = g;
                }
                6 => {
                    let s = x * 4;
                    let a = cur_row[s + 3] as u16;
                    // Composite semi-transparent pixels over white background for clean OCR/vision.
                    let inv = 255 - a;
                    rgb[dst] = ((cur_row[s] as u16 * a + 255 * inv) / 255) as u8;
                    rgb[dst + 1] = ((cur_row[s + 1] as u16 * a + 255 * inv) / 255) as u8;
                    rgb[dst + 2] = ((cur_row[s + 2] as u16 * a + 255 * inv) / 255) as u8;
                }
                _ => {}
            }
        }
        std::mem::swap(&mut prev_row, &mut cur_row);
    }

    Ok(RgbImage { width, height, rgb })
}

#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a = a as i32;
    let b = b as i32;
    let c = c as i32;
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

/// Pure-Rust RFC 1950 zlib + RFC 1951 Deflate Inflate decompressor (zero external crates).
fn inflate_zlib(data: &[u8]) -> Result<Vec<u8>> {
    if data.len() < 6 {
        return Err(RuntimeError::Http("truncated zlib stream".to_owned()));
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 || (((cmf as u16) << 8 | flg as u16) % 31) != 0 {
        return Err(RuntimeError::Http("invalid zlib header".to_owned()));
    }
    let mut start = 2usize;
    if (flg & 0x20) != 0 {
        start += 4; // FDICT
    }
    if start >= data.len() {
        return Err(RuntimeError::Http("truncated zlib body".to_owned()));
    }
    inflate_raw(&data[start..])
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_count: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    #[inline]
    fn ensure(&mut self, n: u32) -> Result<()> {
        while self.bit_count < n {
            if self.byte_pos >= self.data.len() {
                return Err(RuntimeError::Http("unexpected EOF in deflate stream".to_owned()));
            }
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_count;
            self.byte_pos += 1;
            self.bit_count += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n)?;
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop_bits = self.bit_count & 7;
        self.bit_buf >>= drop_bits;
        self.bit_count -= drop_bits;
    }

    fn read_u16_le_aligned(&mut self) -> Result<u16> {
        self.align_byte();
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }
}

struct HuffmanTree {
    counts: [u16; 16],
    symbols: Vec<u16>,
    max_bits: usize,
}

impl HuffmanTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0usize;
        for &len in lengths {
            let l = len as usize;
            if l > 15 {
                return Err(RuntimeError::Http("invalid Huffman code length".to_owned()));
            }
            if l > 0 {
                counts[l] += 1;
                if l > max_bits {
                    max_bits = l;
                }
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for bits in 1..=15 {
            offsets[bits] = total;
            total += counts[bits];
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = offsets[len as usize] as usize;
                symbols[idx] = sym as u16;
                offsets[len as usize] += 1;
            }
        }
        Ok(Self {
            counts,
            symbols,
            max_bits,
        })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=self.max_bits {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(RuntimeError::Http("invalid Huffman code in deflate stream".to_owned()))
    }
}

fn inflate_raw(data: &[u8]) -> Result<Vec<u8>> {
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut br = BitReader::new(data);
    let mut out = Vec::new();

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                // Stored uncompressed block.
                let len = br.read_u16_le_aligned()?;
                let nlen = br.read_u16_le_aligned()?;
                if len != !nlen {
                    return Err(RuntimeError::Http("corrupt stored deflate block".to_owned()));
                }
                for _ in 0..len {
                    out.push(br.read_bits(8)? as u8);
                }
            }
            1 | 2 => {
                let (lit_tree, dist_tree) = if btype == 1 {
                    let mut lit_lens = [0u8; 288];
                    lit_lens[0..144].fill(8);
                    lit_lens[144..256].fill(9);
                    lit_lens[256..280].fill(7);
                    lit_lens[280..288].fill(8);
                    let dist_lens = [5u8; 32];
                    (
                        HuffmanTree::from_lengths(&lit_lens)?,
                        HuffmanTree::from_lengths(&dist_lens)?,
                    )
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    let mut cl_lens = [0u8; 19];
                    for &idx in CL_ORDER.iter().take(hclen) {
                        cl_lens[idx] = br.read_bits(3)? as u8;
                    }
                    let cl_tree = HuffmanTree::from_lengths(&cl_lens)?;
                    let total = hlit + hdist;
                    let mut lens = Vec::with_capacity(total);
                    while lens.len() < total {
                        let sym = cl_tree.decode(&mut br)?;
                        match sym {
                            0..=15 => lens.push(sym as u8),
                            16 => {
                                let prev = *lens.last().ok_or_else(|| {
                                    RuntimeError::Http("invalid repeat in deflate".to_owned())
                                })?;
                                let rep = br.read_bits(2)? as usize + 3;
                                lens.resize((lens.len() + rep).min(total), prev);
                            }
                            17 => {
                                let rep = br.read_bits(3)? as usize + 3;
                                lens.resize((lens.len() + rep).min(total), 0);
                            }
                            18 => {
                                let rep = br.read_bits(7)? as usize + 11;
                                lens.resize((lens.len() + rep).min(total), 0);
                            }
                            _ => {
                                return Err(RuntimeError::Http(
                                    "invalid code-length symbol".to_owned(),
                                ));
                            }
                        }
                    }
                    (
                        HuffmanTree::from_lengths(&lens[..hlit])?,
                        HuffmanTree::from_lengths(&lens[hlit..hlit + hdist])?,
                    )
                };

                loop {
                    let sym = lit_tree.decode(&mut br)? as usize;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let li = sym - 257;
                        let length = LEN_BASE[li] as usize + br.read_bits(LEN_EXTRA[li] as u32)? as usize;
                        let di = dist_tree.decode(&mut br)? as usize;
                        if di >= DIST_BASE.len() {
                            return Err(RuntimeError::Http("invalid deflate distance".to_owned()));
                        }
                        let dist = DIST_BASE[di] as usize + br.read_bits(DIST_EXTRA[di] as u32)? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err(RuntimeError::Http(
                                "deflate back-reference out of bounds".to_owned(),
                            ));
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    } else {
                        return Err(RuntimeError::Http("invalid deflate literal symbol".to_owned()));
                    }
                }
            }
            _ => {
                return Err(RuntimeError::Http("invalid deflate block type".to_owned()));
            }
        }
        if bfinal != 0 {
            break;
        }
    }

    Ok(out)
}

// ============================================================================
// Pure-Rust Zero-Dependency Baseline Sequential JPEG Decoder (ITU-T T.81)
// ============================================================================

const JPEG_ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

#[derive(Clone, Default)]
struct JpegHuffTable {
    min_code: [i32; 17],
    max_code: [i32; 17],
    val_ptr: [usize; 17],
    symbols: Vec<u8>,
    defined: bool,
}

impl JpegHuffTable {
    fn from_counts_and_vals(counts: &[u8; 16], vals: &[u8]) -> Result<Self> {
        let total: usize = counts.iter().map(|&c| c as usize).sum();
        if total > vals.len() {
            return Err(RuntimeError::Http("truncated JPEG DHT table".to_owned()));
        }
        let mut min_code = [0i32; 17];
        let mut max_code = [-1i32; 17];
        let mut val_ptr = [0usize; 17];
        let mut code: i32 = 0;
        let mut k = 0usize;
        for bits in 1..=16usize {
            let cnt = counts[bits - 1] as usize;
            if cnt > 0 {
                val_ptr[bits] = k;
                min_code[bits] = code;
                code += cnt as i32;
                k += cnt;
                max_code[bits] = code - 1;
            }
            code <<= 1;
        }
        Ok(Self {
            min_code,
            max_code,
            val_ptr,
            symbols: vals[..total].to_vec(),
            defined: true,
        })
    }
}

struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_cnt: u8,
}

impl<'a> JpegBitReader<'a> {
    fn new(data: &'a [u8], start: usize) -> Self {
        Self {
            data,
            pos: start,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    fn reset_bits(&mut self) {
        self.bit_buf = 0;
        self.bit_cnt = 0;
    }

    fn next_byte(&mut self) -> Result<u8> {
        if self.pos >= self.data.len() {
            return Ok(0);
        }
        let b = self.data[self.pos];
        self.pos += 1;
        if b == 0xFF {
            while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
                self.pos += 1;
            }
            if self.pos < self.data.len() {
                let next = self.data[self.pos];
                if next == 0x00 {
                    self.pos += 1;
                    return Ok(0xFF);
                }
                // Marker encountered (e.g. EOI / RST): rewind before 0xFF and pad 0 bits.
                self.pos -= 1;
                return Ok(0);
            }
        }
        Ok(b)
    }

    fn read_bit(&mut self) -> Result<u32> {
        if self.bit_cnt == 0 {
            let b = self.next_byte()?;
            self.bit_buf = b as u32;
            self.bit_cnt = 8;
        }
        self.bit_cnt -= 1;
        Ok((self.bit_buf >> self.bit_cnt) & 1)
    }

    fn read_bits(&mut self, n: u8) -> Result<u32> {
        let mut val = 0u32;
        for _ in 0..n {
            val = (val << 1) | self.read_bit()?;
        }
        Ok(val)
    }

    fn decode_huff(&mut self, tbl: &JpegHuffTable) -> Result<u8> {
        if !tbl.defined {
            return Err(RuntimeError::Http("JPEG missing Huffman table".to_owned()));
        }
        let mut code: i32 = 0;
        for bits in 1..=16usize {
            code = (code << 1) | (self.read_bit()? as i32);
            if tbl.max_code[bits] >= 0 && code <= tbl.max_code[bits] {
                let idx = tbl.val_ptr[bits] + (code - tbl.min_code[bits]) as usize;
                if let Some(&sym) = tbl.symbols.get(idx) {
                    return Ok(sym);
                }
                break;
            }
        }
        Err(RuntimeError::Http(
            "invalid JPEG Huffman code in entropy scan".to_owned(),
        ))
    }

    fn consume_restart_marker(&mut self) {
        self.reset_bits();
        while self.pos + 1 < self.data.len() {
            if self.data[self.pos] == 0xFF && (0xD0..=0xD7).contains(&self.data[self.pos + 1]) {
                self.pos += 2;
                return;
            }
            if self.data[self.pos] != 0xFF {
                return;
            }
            self.pos += 1;
        }
    }

    /// Advances to the next non-stuffed JPEG marker (`0xFF <marker>`, excluding `0x00` and `RST0..RST7`)
    /// after completing an entropy-coded scan.
    fn end_of_scan_pos(&self) -> usize {
        // If `next_byte()` stopped immediately after `0xFF` on a marker byte, step back to `0xFF`.
        let mut p = if self.pos > 0
            && self.pos < self.data.len()
            && self.data[self.pos - 1] == 0xFF
            && self.data[self.pos] != 0x00
            && self.data[self.pos] != 0xFF
        {
            self.pos - 1
        } else {
            self.pos
        };
        while p + 1 < self.data.len() {
            if self.data[p] == 0xFF {
                let mut q = p + 1;
                while q < self.data.len() && self.data[q] == 0xFF {
                    q += 1;
                }
                if q >= self.data.len() {
                    return self.data.len();
                }
                let next = self.data[q];
                if next == 0x00 || (0xD0..=0xD7).contains(&next) {
                    p = q + 1;
                    continue;
                }
                return q - 1;
            }
            p += 1;
        }
        self.data.len()
    }
}

#[inline]
fn jpeg_extend(v: u32, nbits: u8) -> i32 {
    if nbits == 0 {
        return 0;
    }
    let threshold = 1u32 << (nbits - 1);
    if v < threshold {
        (v as i32) - ((1i32 << nbits) - 1)
    } else {
        v as i32
    }
}

#[derive(Clone, Copy, Default)]
struct JpegComponent {
    id: u8,
    h_samp: usize,
    v_samp: usize,
    q_idx: usize,
    dc_tbl: usize,
    ac_tbl: usize,
}

/// Exact 8x8 2D separable inverse DCT outputting level-shifted pixel values in `[0, 255]`.
fn jpeg_idct_8x8(block: &[f32; 64], out: &mut [u8; 64]) {
    const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let mut cos_tbl = [[0.0f32; 8]; 8];
    for (u, row) in cos_tbl.iter_mut().enumerate() {
        for (x, cell) in row.iter_mut().enumerate() {
            let angle = ((2 * x + 1) * u) as f32 * std::f32::consts::PI / 16.0;
            *cell = angle.cos();
        }
    }
    let mut tmp = [0.0f32; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0f32;
            for u in 0..8 {
                let cu = if u == 0 { INV_SQRT2 } else { 1.0 };
                sum += cu * block[y * 8 + u] * cos_tbl[u][x];
            }
            tmp[y * 8 + x] = sum * 0.5;
        }
    }
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0f32;
            for v in 0..8 {
                let cv = if v == 0 { INV_SQRT2 } else { 1.0 };
                sum += cv * tmp[v * 8 + x] * cos_tbl[v][y];
            }
            let val = (sum * 0.5 + 128.0).round().clamp(0.0, 255.0);
            out[y * 8 + x] = val as u8;
        }
    }
}

/// Refines a single already-nonzero AC coefficient during an ITU-T T.81 progressive AC refine scan.
#[inline]
fn jpeg_refine_nonzero_ac(
    coeff: &mut i16,
    br: &mut JpegBitReader<'_>,
    p1: i16,
    m1: i16,
) -> Result<()> {
    let bit = br.read_bit()?;
    if bit != 0 && (*coeff & p1) == 0 {
        if *coeff > 0 {
            *coeff = coeff.saturating_add(p1);
        } else {
            *coeff = coeff.saturating_add(m1);
        }
    }
    Ok(())
}

/// Decodes one progressive JPEG (`SOF2`) entropy scan into zigzag-ordered per-component DCT blocks.
#[allow(clippy::too_many_arguments)]
fn decode_jpeg_progressive_scan(
    bytes: &[u8],
    scan_start: usize,
    width: usize,
    height: usize,
    max_h: usize,
    max_v: usize,
    mcus_x: usize,
    mcus_y: usize,
    comps: &[JpegComponent],
    scan_comps: &[(usize, usize, usize)],
    ss: usize,
    se: usize,
    ah: u8,
    al: u8,
    restart_interval: usize,
    dc_huff: &[JpegHuffTable; 4],
    ac_huff: &[JpegHuffTable; 4],
    coeff_blocks: &mut [Vec<[i16; 64]>],
) -> Result<usize> {
    if ss > se || se >= 64 || ah > 13 || al > 13 {
        return Err(RuntimeError::Http(
            "invalid progressive JPEG spectral/approximation parameters".to_owned(),
        ));
    }
    if ss == 0 && se != 0 {
        return Err(RuntimeError::Http(
            "invalid progressive JPEG scan mixing DC and AC bands".to_owned(),
        ));
    }

    let mut br = JpegBitReader::new(bytes, scan_start);
    let mut dc_pred = [0i32; 4];
    let mut eob_run = 0usize;
    let mut mcu_count = 0usize;

    let decode_block = |br: &mut JpegBitReader<'_>,
                        dc_pred: &mut [i32; 4],
                        eob_run: &mut usize,
                        ci: usize,
                        dc_tbl: usize,
                        ac_tbl: usize,
                        block: &mut [i16; 64]|
     -> Result<()> {
        if ss == 0 {
            if ah == 0 {
                // DC first scan
                let dc_cat = br.decode_huff(&dc_huff[dc_tbl])?;
                if dc_cat > 11 {
                    return Err(RuntimeError::Http("invalid JPEG DC category".to_owned()));
                }
                let dc_diff = if dc_cat > 0 {
                    jpeg_extend(br.read_bits(dc_cat)?, dc_cat)
                } else {
                    0
                };
                dc_pred[ci] += dc_diff;
                block[0] = (dc_pred[ci] << al) as i16;
            } else {
                // DC successive-approximation refinement scan
                let bit = br.read_bit()?;
                if bit != 0 {
                    block[0] |= 1i16 << al;
                }
            }
            return Ok(());
        }

        if ah == 0 {
            // AC first scan
            if *eob_run > 0 {
                *eob_run -= 1;
                return Ok(());
            }
            let mut k = ss;
            while k <= se {
                let rs = br.decode_huff(&ac_huff[ac_tbl])?;
                let run = (rs >> 4) as usize;
                let size = rs & 0x0F;
                if size == 0 {
                    if run == 15 {
                        k += 16;
                        continue;
                    }
                    let extra = if run > 0 {
                        br.read_bits(run as u8)? as usize
                    } else {
                        0
                    };
                    *eob_run = ((1usize << run) + extra).saturating_sub(1);
                    break;
                }
                k += run;
                if k > se {
                    break;
                }
                let val = jpeg_extend(br.read_bits(size)?, size);
                block[k] = (val << al) as i16;
                k += 1;
            }
        } else {
            // AC successive-approximation refinement scan
            let p1 = 1i16 << al;
            let m1 = p1.wrapping_neg();
            if *eob_run > 0 {
                for coeff in &mut block[ss..=se] {
                    if *coeff != 0 {
                        jpeg_refine_nonzero_ac(coeff, br, p1, m1)?;
                    }
                }
                *eob_run -= 1;
                return Ok(());
            }
            let mut k = ss;
            while k <= se {
                let rs = br.decode_huff(&ac_huff[ac_tbl])?;
                let mut run = (rs >> 4) as usize;
                let size = rs & 0x0F;
                let mut new_val = 0i16;
                if size == 1 {
                    let sign_bit = br.read_bit()?;
                    new_val = if sign_bit != 0 { p1 } else { m1 };
                } else if size == 0 {
                    if run != 15 {
                        let extra = if run > 0 {
                            br.read_bits(run as u8)? as usize
                        } else {
                            0
                        };
                        *eob_run = (1usize << run) + extra;
                        break;
                    }
                } else {
                    return Err(RuntimeError::Http(
                        "invalid progressive JPEG AC refinement magnitude".to_owned(),
                    ));
                }

                while k <= se {
                    if block[k] != 0 {
                        jpeg_refine_nonzero_ac(&mut block[k], br, p1, m1)?;
                    } else if run == 0 {
                        break;
                    } else {
                        run -= 1;
                    }
                    k += 1;
                }
                if size == 1 && k <= se {
                    block[k] = new_val;
                }
                k += 1;
            }
            if *eob_run > 0 {
                while k <= se {
                    if block[k] != 0 {
                        jpeg_refine_nonzero_ac(&mut block[k], br, p1, m1)?;
                    }
                    k += 1;
                }
                *eob_run -= 1;
            }
        }
        Ok(())
    };

    if scan_comps.len() == 1 {
        // Non-interleaved scan (ITU-T T.81 A.2.2): iterate only visible component blocks.
        let (ci, dc_tbl, ac_tbl) = scan_comps[0];
        let comp = comps[ci];
        let stride_blocks = mcus_x * comp.h_samp;
        let active_blocks_x = width
            .saturating_mul(comp.h_samp)
            .div_ceil(max_h)
            .div_ceil(8)
            .min(stride_blocks);
        let active_blocks_y = height
            .saturating_mul(comp.v_samp)
            .div_ceil(max_v)
            .div_ceil(8)
            .min(mcus_y * comp.v_samp);
        for by in 0..active_blocks_y {
            for bx in 0..active_blocks_x {
                if restart_interval > 0 && mcu_count > 0 && mcu_count % restart_interval == 0 {
                    br.consume_restart_marker();
                    dc_pred = [0; 4];
                    eob_run = 0;
                }
                let bidx = by * stride_blocks + bx;
                decode_block(
                    &mut br,
                    &mut dc_pred,
                    &mut eob_run,
                    ci,
                    dc_tbl,
                    ac_tbl,
                    &mut coeff_blocks[ci][bidx],
                )?;
                mcu_count += 1;
            }
        }
    } else {
        // Interleaved scan (multiple components in MCU order, e.g. progressive DC scans).
        for my in 0..mcus_y {
            for mx in 0..mcus_x {
                if restart_interval > 0 && mcu_count > 0 && mcu_count % restart_interval == 0 {
                    br.consume_restart_marker();
                    dc_pred = [0; 4];
                    eob_run = 0;
                }
                for &(ci, dc_tbl, ac_tbl) in scan_comps {
                    let comp = comps[ci];
                    let stride_blocks = mcus_x * comp.h_samp;
                    for v in 0..comp.v_samp {
                        for h in 0..comp.h_samp {
                            let bidx = (my * comp.v_samp + v) * stride_blocks
                                + (mx * comp.h_samp + h);
                            decode_block(
                                &mut br,
                                &mut dc_pred,
                                &mut eob_run,
                                ci,
                                dc_tbl,
                                ac_tbl,
                                &mut coeff_blocks[ci][bidx],
                            )?;
                        }
                    }
                }
                mcu_count += 1;
            }
        }
    }

    Ok(br.end_of_scan_pos())
}

/// Decodes Baseline (`SOF0`), Extended Sequential (`SOF1`), and Progressive (`SOF2`) DCT JPEG images
/// with zero external crates.
fn decode_jpeg(bytes: &[u8]) -> Result<RgbImage> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return Err(RuntimeError::Http("invalid JPEG SOI header".to_owned()));
    }

    let mut qt: [[u16; 64]; 4] = [[1; 64]; 4];
    let mut dc_huff: [JpegHuffTable; 4] = std::array::from_fn(|_| JpegHuffTable::default());
    let mut ac_huff: [JpegHuffTable; 4] = std::array::from_fn(|_| JpegHuffTable::default());
    let mut width = 0usize;
    let mut height = 0usize;
    let mut comps: Vec<JpegComponent> = Vec::new();
    let mut restart_interval = 0usize;
    let mut is_progressive = false;
    let mut prog_coeffs: Vec<Vec<[i16; 64]>> = Vec::new();
    let mut prog_scans_decoded = 0usize;

    let mut pos = 2usize;
    let mut sos_data_start: Option<usize> = None;

    while pos + 1 < bytes.len() {
        while pos < bytes.len() && bytes[pos] != 0xFF {
            pos += 1;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;

        if marker == 0xD9 {
            break;
        }
        if marker == 0x00 || (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            continue;
        }
        if pos + 2 > bytes.len() {
            return Err(RuntimeError::Http("truncated JPEG marker length".to_owned()));
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() {
            return Err(RuntimeError::Http("invalid JPEG segment length".to_owned()));
        }
        let seg = &bytes[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            0xDB => {
                // DQT — Define Quantization Table(s)
                let mut i = 0usize;
                while i < seg.len() {
                    let pq_tq = seg[i];
                    i += 1;
                    let prec = (pq_tq >> 4) & 0x0F;
                    let tq = (pq_tq & 0x0F) as usize;
                    if tq >= 4 {
                        return Err(RuntimeError::Http("invalid JPEG DQT index".to_owned()));
                    }
                    if prec == 0 {
                        if i + 64 > seg.len() {
                            return Err(RuntimeError::Http("truncated 8-bit DQT".to_owned()));
                        }
                        for k in 0..64 {
                            qt[tq][JPEG_ZIGZAG[k]] = seg[i + k] as u16;
                        }
                        i += 64;
                    } else if prec == 1 {
                        if i + 128 > seg.len() {
                            return Err(RuntimeError::Http("truncated 16-bit DQT".to_owned()));
                        }
                        for k in 0..64 {
                            qt[tq][JPEG_ZIGZAG[k]] =
                                u16::from_be_bytes([seg[i + 2 * k], seg[i + 2 * k + 1]]);
                        }
                        i += 128;
                    } else {
                        return Err(RuntimeError::Http("unsupported DQT precision".to_owned()));
                    }
                }
            }
            0xC0..=0xC2 => {
                // SOF0 / SOF1 (Baseline / Extended Sequential) or SOF2 (Progressive DCT)
                is_progressive = marker == 0xC2;
                if seg.len() < 6 {
                    return Err(RuntimeError::Http("truncated JPEG SOF segment".to_owned()));
                }
                let prec = seg[0];
                if prec != 8 {
                    return Err(RuntimeError::Http(format!(
                        "unsupported JPEG bit depth {prec} (expected 8-bit)"
                    )));
                }
                height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                let n_comp = seg[5] as usize;
                if width == 0 || height == 0 || width > 16_384 || height > 16_384 {
                    return Err(RuntimeError::Http("invalid JPEG dimensions".to_owned()));
                }
                if (n_comp != 1 && n_comp != 3) || seg.len() < 6 + n_comp * 3 {
                    return Err(RuntimeError::Http(
                        "unsupported JPEG component count (expected Grayscale or YCbCr 3-ch)"
                            .to_owned(),
                    ));
                }
                comps.clear();
                for c in 0..n_comp {
                    let base = 6 + c * 3;
                    let id = seg[base];
                    let hv = seg[base + 1];
                    let q_idx = seg[base + 2] as usize;
                    let h_samp = ((hv >> 4) & 0x0F).max(1) as usize;
                    let v_samp = (hv & 0x0F).max(1) as usize;
                    if q_idx >= 4 || h_samp > 4 || v_samp > 4 {
                        return Err(RuntimeError::Http(
                            "invalid JPEG component sampling/quant params".to_owned(),
                        ));
                    }
                    comps.push(JpegComponent {
                        id,
                        h_samp,
                        v_samp,
                        q_idx,
                        dc_tbl: 0,
                        ac_tbl: 0,
                    });
                }
            }
            0xC4 => {
                // DHT — Define Huffman Table(s)
                let mut i = 0usize;
                while i < seg.len() {
                    if i + 17 > seg.len() {
                        return Err(RuntimeError::Http("truncated JPEG DHT header".to_owned()));
                    }
                    let tc_th = seg[i];
                    i += 1;
                    let tc = (tc_th >> 4) & 0x0F;
                    let th = (tc_th & 0x0F) as usize;
                    if th >= 4 || tc > 1 {
                        return Err(RuntimeError::Http("invalid JPEG DHT class/id".to_owned()));
                    }
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&seg[i..i + 16]);
                    i += 16;
                    let sum: usize = counts.iter().map(|&c| c as usize).sum();
                    if i + sum > seg.len() {
                        return Err(RuntimeError::Http("truncated JPEG DHT values".to_owned()));
                    }
                    let tbl = JpegHuffTable::from_counts_and_vals(&counts, &seg[i..i + sum])?;
                    i += sum;
                    if tc == 0 {
                        dc_huff[th] = tbl;
                    } else {
                        ac_huff[th] = tbl;
                    }
                }
            }
            0xDD => {
                if seg.len() >= 2 {
                    restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
                }
            }
            0xDA => {
                // SOS — Start of Scan
                if seg.is_empty() {
                    return Err(RuntimeError::Http("empty JPEG SOS segment".to_owned()));
                }
                let ns = seg[0] as usize;
                if ns == 0 || seg.len() < 1 + ns * 2 + 3 {
                    return Err(RuntimeError::Http("truncated JPEG SOS header".to_owned()));
                }
                let mut scan_comps = Vec::with_capacity(ns);
                for c in 0..ns {
                    let cid = seg[1 + c * 2];
                    let td_ta = seg[2 + c * 2];
                    let td = ((td_ta >> 4) & 0x0F) as usize;
                    let ta = (td_ta & 0x0F) as usize;
                    if td >= 4 || ta >= 4 {
                        return Err(RuntimeError::Http("invalid JPEG SOS table index".to_owned()));
                    }
                    if let Some((ci, comp)) =
                        comps.iter_mut().enumerate().find(|(_, cc)| cc.id == cid)
                    {
                        comp.dc_tbl = td;
                        comp.ac_tbl = ta;
                        scan_comps.push((ci, td, ta));
                    }
                }
                let ss = seg[1 + ns * 2] as usize;
                let se = seg[1 + ns * 2 + 1] as usize;
                let ah_al = seg[1 + ns * 2 + 2];
                let ah = (ah_al >> 4) & 0x0F;
                let al = ah_al & 0x0F;

                if is_progressive {
                    if width == 0 || height == 0 || comps.is_empty() {
                        return Err(RuntimeError::Http(
                            "JPEG SOS encountered before SOF2 frame header".to_owned(),
                        ));
                    }
                    let max_h = comps.iter().map(|c| c.h_samp).max().unwrap_or(1);
                    let max_v = comps.iter().map(|c| c.v_samp).max().unwrap_or(1);
                    let mcus_x = width.div_ceil(max_h * 8);
                    let mcus_y = height.div_ceil(max_v * 8);
                    if prog_coeffs.is_empty() {
                        prog_coeffs = comps
                            .iter()
                            .map(|c| vec![[0i16; 64]; (mcus_x * c.h_samp) * (mcus_y * c.v_samp)])
                            .collect();
                    }
                    pos = decode_jpeg_progressive_scan(
                        bytes,
                        pos,
                        width,
                        height,
                        max_h,
                        max_v,
                        mcus_x,
                        mcus_y,
                        &comps,
                        &scan_comps,
                        ss,
                        se,
                        ah,
                        al,
                        restart_interval,
                        &dc_huff,
                        &ac_huff,
                        &mut prog_coeffs,
                    )?;
                    prog_scans_decoded += 1;
                } else {
                    sos_data_start = Some(pos);
                    break;
                }
            }
            _ => {
                // Skip APP0..APP15, COM, etc.
            }
        }
    }

    if width == 0 || height == 0 || comps.is_empty() {
        return Err(RuntimeError::Http("JPEG missing SOF frame header".to_owned()));
    }

    let max_h = comps.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = comps.iter().map(|c| c.v_samp).max().unwrap_or(1);
    let mcu_w = max_h * 8;
    let mcu_h = max_v * 8;
    let mcus_x = width.div_ceil(mcu_w);
    let mcus_y = height.div_ceil(mcu_h);

    let mut planes: Vec<Vec<u8>> = comps
        .iter()
        .map(|c| vec![128u8; (mcus_x * c.h_samp * 8) * (mcus_y * c.v_samp * 8)])
        .collect();
    let plane_strides: Vec<usize> = comps.iter().map(|c| mcus_x * c.h_samp * 8).collect();

    if is_progressive {
        if prog_scans_decoded == 0 {
            return Err(RuntimeError::Http(
                "progressive JPEG (SOF2) missing SOS scan data".to_owned(),
            ));
        }
        for (ci, comp) in comps.iter().enumerate() {
            let stride = plane_strides[ci];
            let blocks_x = mcus_x * comp.h_samp;
            let blocks_y = mcus_y * comp.v_samp;
            let plane = &mut planes[ci];
            let qtbl = &qt[comp.q_idx];
            for by in 0..blocks_y {
                for bx in 0..blocks_x {
                    let zz_block = &prog_coeffs[ci][by * blocks_x + bx];
                    let mut coeffs = [0.0f32; 64];
                    for k in 0..64 {
                        let zz = JPEG_ZIGZAG[k];
                        coeffs[zz] = (zz_block[k] as f32) * (qtbl[zz] as f32);
                    }
                    let mut pixels = [0u8; 64];
                    jpeg_idct_8x8(&coeffs, &mut pixels);
                    let px_x = bx * 8;
                    let px_y = by * 8;
                    for py in 0..8 {
                        let row_off = (px_y + py) * stride + px_x;
                        plane[row_off..row_off + 8].copy_from_slice(&pixels[py * 8..py * 8 + 8]);
                    }
                }
            }
        }
    } else {
        let Some(scan_start) = sos_data_start else {
            return Err(RuntimeError::Http("JPEG missing SOS scan data".to_owned()));
        };
        let mut br = JpegBitReader::new(bytes, scan_start);
        let mut dc_pred = [0i32; 4];
        let mut mcu_count = 0usize;

        for my in 0..mcus_y {
            for mx in 0..mcus_x {
                if restart_interval > 0 && mcu_count > 0 && mcu_count % restart_interval == 0 {
                    br.consume_restart_marker();
                    dc_pred = [0; 4];
                }
                for (ci, comp) in comps.iter().enumerate() {
                    let stride = plane_strides[ci];
                    for v in 0..comp.v_samp {
                        for h in 0..comp.h_samp {
                            let mut coeffs = [0.0f32; 64];
                            // Decode DC coefficient
                            let dc_cat = br.decode_huff(&dc_huff[comp.dc_tbl])?;
                            if dc_cat > 11 {
                                return Err(RuntimeError::Http(
                                    "invalid JPEG DC category".to_owned(),
                                ));
                            }
                            let dc_diff = if dc_cat > 0 {
                                jpeg_extend(br.read_bits(dc_cat)?, dc_cat)
                            } else {
                                0
                            };
                            dc_pred[ci] += dc_diff;
                            coeffs[0] = (dc_pred[ci] as f32) * (qt[comp.q_idx][0] as f32);

                            // Decode AC coefficients (indices 1..64 in zigzag order)
                            let mut k = 1usize;
                            while k < 64 {
                                let rs = br.decode_huff(&ac_huff[comp.ac_tbl])?;
                                let run = (rs >> 4) as usize;
                                let size = rs & 0x0F;
                                if size == 0 {
                                    if run == 0 {
                                        break; // EOB
                                    }
                                    if run == 15 {
                                        k += 16; // ZRL
                                        continue;
                                    }
                                    break;
                                }
                                k += run;
                                if k >= 64 {
                                    break;
                                }
                                let ac_val = jpeg_extend(br.read_bits(size)?, size);
                                let zz = JPEG_ZIGZAG[k];
                                coeffs[zz] = (ac_val as f32) * (qt[comp.q_idx][zz] as f32);
                                k += 1;
                            }

                            let mut pixels = [0u8; 64];
                            jpeg_idct_8x8(&coeffs, &mut pixels);

                            let bx = (mx * comp.h_samp + h) * 8;
                            let by = (my * comp.v_samp + v) * 8;
                            let plane = &mut planes[ci];
                            for py in 0..8 {
                                let row_off = (by + py) * stride + bx;
                                plane[row_off..row_off + 8]
                                    .copy_from_slice(&pixels[py * 8..py * 8 + 8]);
                            }
                        }
                    }
                }
                mcu_count += 1;
            }
        }
    }

    let mut rgb = vec![0u8; width * height * 3];
    if comps.len() == 1 {
        let stride0 = plane_strides[0];
        let p0 = &planes[0];
        for y in 0..height {
            for x in 0..width {
                let g = p0[y * stride0 + x];
                let o = (y * width + x) * 3;
                rgb[o] = g;
                rgb[o + 1] = g;
                rgb[o + 2] = g;
            }
        }
    } else {
        let s0 = plane_strides[0];
        let s1 = plane_strides[1];
        let s2 = plane_strides[2];
        let (h0, v0) = (comps[0].h_samp, comps[0].v_samp);
        let (h1, v1) = (comps[1].h_samp, comps[1].v_samp);
        let (h2, v2) = (comps[2].h_samp, comps[2].v_samp);
        for y in 0..height {
            let y0 = y * v0 / max_v;
            let y1 = y * v1 / max_v;
            let y2 = y * v2 / max_v;
            for x in 0..width {
                let x0 = x * h0 / max_h;
                let x1 = x * h1 / max_h;
                let x2 = x * h2 / max_h;
                let yy = planes[0][y0 * s0 + x0] as f32;
                let cb = planes[1][y1 * s1 + x1] as f32 - 128.0;
                let cr = planes[2][y2 * s2 + x2] as f32 - 128.0;

                let r = (yy + 1.402 * cr).round().clamp(0.0, 255.0) as u8;
                let g = (yy - 0.344_136 * cb - 0.714_136 * cr)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                let b = (yy + 1.772 * cb).round().clamp(0.0, 255.0) as u8;
                let o = (y * width + x) * 3;
                rgb[o] = r;
                rgb[o + 1] = g;
                rgb[o + 2] = b;
            }
        }
    }

    Ok(RgbImage { width, height, rgb })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Generates a minimal, spec-compliant 8x8 Baseline Grayscale JPEG (flat luminance `luma`).
    fn build_minimal_grayscale_jpeg_8x8(luma: u8) -> Vec<u8> {
        // DC diff = (luma - 128) * 8 with quant=1 -> encoded directly via simple 1-symbol DC/AC DHT.
        let mut out = Vec::new();
        out.extend_from_slice(&[0xFF, 0xD8]); // SOI

        // DQT: table 0, 8-bit, all 1s
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        out.extend_from_slice(&[1u8; 64]);

        // SOF0: 8-bit, 8x8, 1 component (id=1, 1x1, q=0)
        out.extend_from_slice(&[0xFF, 0xC0, 0x00, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);

        // Compute DC coefficient for constant 8x8 block: F(0,0) = 8 * (luma - 128)
        let dc_val: i32 = (luma as i32 - 128) * 8;
        let abs_dc = dc_val.unsigned_abs();
        let dc_cat: u8 = if abs_dc == 0 {
            0
        } else {
            (32 - abs_dc.leading_zeros()) as u8
        };

        // DHT DC table 0: 1 code of length 1 -> code `0` maps to `dc_cat`
        let mut dc_counts = [0u8; 16];
        dc_counts[0] = 1;
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 20, 0x00]);
        out.extend_from_slice(&dc_counts);
        out.push(dc_cat);

        // DHT AC table 0: 1 code of length 1 -> code `0` maps to 0x00 (EOB)
        let mut ac_counts = [0u8; 16];
        ac_counts[0] = 1;
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 20, 0x10]);
        out.extend_from_slice(&ac_counts);
        out.push(0x00);

        // SOS: 1 component (id=1, dc=0, ac=0)
        out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 63, 0]);

        // Bitstream: DC huff `0` (1 bit) + dc_cat bits + AC EOB `0` (1 bit)
        let mut bits: u32 = 0;
        let mut nbits: u8 = 0;
        let mut push_bit = |b: u32, buf: &mut Vec<u8>| {
            bits = (bits << 1) | (b & 1);
            nbits += 1;
            if nbits == 8 {
                let byte = (bits & 0xFF) as u8;
                buf.push(byte);
                if byte == 0xFF {
                    buf.push(0x00);
                }
                bits = 0;
                nbits = 0;
            }
        };
        push_bit(0, &mut out); // DC symbol
        if dc_cat > 0 {
            let encoded = if dc_val < 0 {
                (dc_val + ((1 << dc_cat) - 1)) as u32
            } else {
                dc_val as u32
            };
            for shift in (0..dc_cat).rev() {
                push_bit((encoded >> shift) & 1, &mut out);
            }
        }
        push_bit(0, &mut out); // AC EOB
        if nbits > 0 {
            let pad = 8 - nbits;
            let byte = ((bits << pad) | ((1 << pad) - 1)) as u8;
            out.push(byte);
            if byte == 0xFF {
                out.push(0x00);
            }
        }

        out.extend_from_slice(&[0xFF, 0xD9]); // EOI
        out
    }

    #[test]
    fn pure_rust_jpeg_decoder_roundtrips_baseline_dct() {
        let jpeg = build_minimal_grayscale_jpeg_8x8(200);
        let img = decode_image_bytes(&jpeg).expect("JPEG decode succeeds");
        assert_eq!(img.width, 8);
        assert_eq!(img.height, 8);
        assert_eq!(img.rgb.len(), 8 * 8 * 3);
        for px in img.rgb.chunks_exact(3) {
            assert!((px[0] as i32 - 200).abs() <= 1, "got {}", px[0]);
            assert_eq!(px[0], px[1]);
            assert_eq!(px[1], px[2]);
        }
    }

    /// Helper bitstream writer with JPEG `0xFF -> 0xFF 0x00` byte stuffing.
    struct TestJpegBitWriter {
        buf: Vec<u8>,
        bits: u32,
        nbits: u8,
    }

    impl TestJpegBitWriter {
        fn new() -> Self {
            Self {
                buf: Vec::new(),
                bits: 0,
                nbits: 0,
            }
        }

        fn push_bit(&mut self, b: u32) {
            self.bits = (self.bits << 1) | (b & 1);
            self.nbits += 1;
            if self.nbits == 8 {
                let byte = (self.bits & 0xFF) as u8;
                self.buf.push(byte);
                if byte == 0xFF {
                    self.buf.push(0x00);
                }
                self.bits = 0;
                self.nbits = 0;
            }
        }

        fn push_bits(&mut self, val: u32, n: u8) {
            for shift in (0..n).rev() {
                self.push_bit((val >> shift) & 1);
            }
        }

        fn finish(mut self) -> Vec<u8> {
            if self.nbits > 0 {
                let pad = 8 - self.nbits;
                let byte = ((self.bits << pad) | ((1 << pad) - 1)) as u8;
                self.buf.push(byte);
                if byte == 0xFF {
                    self.buf.push(0x00);
                }
            }
            self.buf
        }
    }

    #[test]
    fn pure_rust_progressive_jpeg_sof2_multi_scan_refinement_roundtrips() {
        // Construct a spec-compliant 4-scan Progressive JPEG (SOF2, 8x8 grayscale):
        //   Target DC = 577 (`(200 - 128) * 8 + 1` -> luma ~200):
        //     Scan 1 (DC first,  Ss=0, Se=0, Ah=0, Al=1): sends coarse DC = 288 -> 288 << 1 = 576
        //     Scan 2 (DC refine, Ss=0, Se=0, Ah=1, Al=0): sends refine bit `1`  -> 576 | 1  = 577
        //   Target AC[k=1] = +82, AC[k=2] = -2 (adds asymmetric gradient verifiable against exact IDCT):
        //     Scan 3 (AC first,  Ss=1, Se=63, Ah=0, Al=1): sets AC[1] = 40 << 1 = 80, then EOB
        //     Scan 4 (AC refine, Ss=1, Se=63, Ah=1, Al=0): refines AC[1] (+1 bit -> 82), inserts
        //            newly-nonzero AC[2] (size=1, sign=0 -> -1 << 0 = -1), then EOB!
        let mut out = Vec::new();
        out.extend_from_slice(&[0xFF, 0xD8]); // SOI

        // DQT table 0: all 1s
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        out.extend_from_slice(&[1u8; 64]);

        // SOF2 (0xC2): Progressive DCT, 8-bit, 8x8, 1 component (id=1, 1x1, q=0)
        out.extend_from_slice(&[0xFF, 0xC2, 0x00, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);

        // DHT DC table 0: 1-bit code `0` -> category 9 (for coarse DC = 288, since 256 <= 288 < 512)
        let mut dc_counts = [0u8; 16];
        dc_counts[0] = 1;
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 20, 0x00]);
        out.extend_from_slice(&dc_counts);
        out.push(9u8);

        // DHT AC table 0 (2-bit codes for 3 symbols):
        //   `00` -> 0x00 (EOB)
        //   `01` -> 0x06 (run=0, size=6 for AC[1] coarse = 40)
        //   `10` -> 0x01 (run=0, size=1 for AC[2] newly-nonzero in AC refine)
        let mut ac_counts = [0u8; 16];
        ac_counts[1] = 3; // 3 symbols of bit-length 2
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 22, 0x10]);
        out.extend_from_slice(&ac_counts);
        out.extend_from_slice(&[0x00, 0x06, 0x01]);

        // Scan 1: DC first (Ss=0, Se=0, Ah=0, Al=1)
        out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 0, 0x01]);
        let mut bw1 = TestJpegBitWriter::new();
        bw1.push_bit(0); // DC huff sym = cat 9
        bw1.push_bits(288, 9); // +288
        out.extend_from_slice(&bw1.finish());

        // Scan 2: DC refine (Ss=0, Se=0, Ah=1, Al=0)
        out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 0, 0x10]);
        let mut bw2 = TestJpegBitWriter::new();
        bw2.push_bit(1); // refine LSB -> 576 + 1 = 577
        out.extend_from_slice(&bw2.finish());

        // Scan 3: AC first (Ss=1, Se=63, Ah=0, Al=1)
        out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 1, 63, 0x01]);
        let mut bw3 = TestJpegBitWriter::new();
        bw3.push_bits(0b01, 2); // sym 0x06 (run=0, size=6) -> k=1
        bw3.push_bits(40, 6); // +40 << 1 = +80
        bw3.push_bits(0b00, 2); // sym 0x00 (EOB)
        out.extend_from_slice(&bw3.finish());

        // Scan 4: AC refine (Ss=1, Se=63, Ah=1, Al=0)
        // Wait: in AC refine, `0x01` has run=0, size=1, sign=0 (-1). It skips over non-zero k=1
        // (consuming 1 refinement bit = `1` -> AC[1] becomes 80 + 1 = 81), then places -1 at k=2!
        out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 1, 63, 0x10]);
        let mut bw4 = TestJpegBitWriter::new();
        bw4.push_bits(0b10, 2); // sym 0x01 (run=0, size=1)
        bw4.push_bit(0); // sign bit 0 -> -1
        bw4.push_bit(1); // refinement bit for already-nonzero AC[1] -> 80 + 1 = 81
        bw4.push_bits(0b00, 2); // sym 0x00 (EOB)
        out.extend_from_slice(&bw4.finish());

        out.extend_from_slice(&[0xFF, 0xD9]); // EOI

        let img = decode_image_bytes(&out).expect("Progressive SOF2 JPEG decode succeeds");
        assert_eq!(img.width, 8);
        assert_eq!(img.height, 8);

        // Compute exact expected 8x8 pixels from the known reconstructed DCT coefficients.
        let mut expected_coeffs = [0.0f32; 64];
        expected_coeffs[JPEG_ZIGZAG[0]] = 577.0;
        expected_coeffs[JPEG_ZIGZAG[1]] = 81.0;
        expected_coeffs[JPEG_ZIGZAG[2]] = -1.0;
        let mut expected_px = [0u8; 64];
        jpeg_idct_8x8(&expected_coeffs, &mut expected_px);

        for (idx, px) in img.rgb.chunks_exact(3).enumerate() {
            assert_eq!(
                px[0], expected_px[idx],
                "progressive pixel {idx} mismatch: got {}, expected {}",
                px[0], expected_px[idx]
            );
            assert_eq!(px[0], px[1]);
            assert_eq!(px[1], px[2]);
        }

        // Also verify horizontal gradient from AC[1]=+81 is genuinely present (left brighter than right).
        assert!(
            img.rgb[0] > img.rgb[7 * 3] + 15,
            "AC coefficient must produce visible gradient: left={} right={}",
            img.rgb[0],
            img.rgb[7 * 3]
        );
    }

    #[test]
    fn image_embedding_cache_enforces_lru_eviction() {
        let mut cache = ImageEmbeddingCache::new(64); // 16 f32s max
        cache.insert(1, vec![1.0; 8], 2); // 32 bytes
        cache.insert(2, vec![2.0; 8], 2); // 32 bytes (full)
        assert!(cache.get(1).is_some()); // key 1 becomes MRU
        cache.insert(3, vec![3.0; 8], 2); // evicts key 2 (LRU)
        assert!(cache.get(2).is_none());
        assert!(cache.get(1).is_some());
        assert!(cache.get(3).is_some());
        assert_eq!(cache.stats().entries, 2);
        assert!(cache.stats().hits >= 3);
    }
}
