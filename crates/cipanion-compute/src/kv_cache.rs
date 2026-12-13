//! Multi-precision Grouped-Query Attention (GQA) KV-Cache (`F32`, `F16`, `Fp8`, `Q8_0`, `Q4_0`,
//! `TurboQuant`) with Online-Softmax Tiled FlashAttention (`Bc = 64`, $O(1)$ scratch memory per head),
//! fixed-size **Paged KV-Cache Blocks** (`KV_PAGE_TOKENS = 16`), and an SGLang-style
//! **Radix Prefix KV-Cache Tree** (`RadixPrefixKvCache`) with LRU leaf eviction and NVMe disk swap.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use cipanion_core::GgmlType;

use crate::error::{ComputeError, Result};
use crate::float16::{f16_to_f32, f32_to_f16};
use crate::ops::{RopeScalingCfg, RopeStyle, apply_rope_delta_inplace, softcap_logits_inplace};
use crate::quant::{
    dot_f32, quantize_f32_to_q4_0, quantize_f32_to_q8_0, row_byte_size, vec_dot_row_unchecked,
};

/// KV block size (`Bc`) for CPU L1-resident Online-Softmax Tiled FlashAttention.
pub const FLASH_ATTN_TILE_KV: usize = 64;

/// Fixed token block size for Paged KV-Cache & Radix Prefix KV-Cache Tree pages (vLLM / SGLang style).
pub const KV_PAGE_TOKENS: usize = 16;

/// Storage precision for cached Key and Value vectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCachePrecision {
    /// Full 32-bit float (4 bytes/element).
    F32,
    /// IEEE 754 half precision (2 bytes/element, 2x memory savings).
    F16,
    /// 8-bit E4M3FN floating-point compression (1 byte/element, 4x vs F32, 2x vs F16).
    Fp8,
    /// GGML `Q8_0` block quantization (34 bytes per 32 elements, ~3.76x memory savings).
    Q8_0,
    /// GGML `Q4_0` 4-bit block quantization (18 bytes per 32 elements, ~7.11x memory savings vs F32).
    Q4_0,
    /// Walsh-Hadamard rotated 4-bit block quantization (`TurboQuant`, 18 bytes per 32 elements).
    /// Spreads outlier KV channels evenly via orthogonal `H_32` rotation before 4-bit quantization.
    TurboQuant,
}

impl KvCachePrecision {
    #[inline]
    pub const fn ggml_type(self) -> GgmlType {
        match self {
            Self::F32 => GgmlType::F32,
            Self::F16 => GgmlType::F16,
            Self::Fp8 => GgmlType::I8,
            Self::Q8_0 => GgmlType::Q8_0,
            Self::Q4_0 | Self::TurboQuant => GgmlType::Q4_0,
        }
    }

    /// Effective storage bits per scalar element (including block scales).
    #[inline]
    pub const fn bits_per_elem(self) -> u32 {
        match self {
            Self::F32 => 32,
            Self::F16 => 16,
            Self::Fp8 => 8,
            Self::Q8_0 => 9,
            Self::Q4_0 | Self::TurboQuant => 5,
        }
    }

    /// Stable human-readable label used in CLI/UI telemetry and `.json` responses.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Fp8 => "fp8",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::TurboQuant => "turboquant",
        }
    }
}

/// Computes exact byte stride for a single KV head vector under `precision`.
#[inline]
pub fn kv_head_byte_size(precision: KvCachePrecision, head_dim: usize) -> Result<usize> {
    match precision {
        KvCachePrecision::Fp8 => Ok(head_dim),
        KvCachePrecision::TurboQuant => row_byte_size(GgmlType::Q4_0, head_dim),
        _ => row_byte_size(precision.ggml_type(), head_dim),
    }
}

/// RoPE geometry parameters required to re-rotate shifted Key vectors in-place during
/// StreamingLLM KV-cache context shifting (`R(-discard) * K(p_old) = K(p_old - discard)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KvShiftRopeParams {
    pub rope_dim: usize,
    pub freq_base: f32,
    pub scaling: RopeScalingCfg,
    pub style: RopeStyle,
}

/// Configuration for constructing a [`KvCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCacheConfig {
    pub n_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
    pub precision: KvCachePrecision,
}

/// Contiguous multi-layer KV-cache supporting Multi-Head Attention (MHA) and Grouped-Query Attention (GQA).
pub struct KvCache {
    cfg: KvCacheConfig,
    head_stride_bytes: usize,
    pos_stride_bytes: usize,
    layer_stride_bytes: usize,
    k_data: Vec<u8>,
    v_data: Vec<u8>,
    seq_len: usize,
}

impl KvCache {
    /// Allocates zeroed K and V backing buffers for `cfg`.
    pub fn new(cfg: KvCacheConfig) -> Result<Self> {
        if cfg.n_layers == 0 || cfg.n_kv_heads == 0 || cfg.head_dim == 0 || cfg.max_seq_len == 0 {
            return Err(ComputeError::InvalidConfig(
                "KvCache dimensions (n_layers, n_kv_heads, head_dim, max_seq_len) must be > 0",
            ));
        }

        let head_stride_bytes = kv_head_byte_size(cfg.precision, cfg.head_dim)?;
        let pos_stride_bytes = cfg
            .n_kv_heads
            .checked_mul(head_stride_bytes)
            .ok_or(ComputeError::InvalidConfig("KV pos stride overflow"))?;
        let layer_stride_bytes = cfg
            .max_seq_len
            .checked_mul(pos_stride_bytes)
            .ok_or(ComputeError::InvalidConfig("KV layer stride overflow"))?;
        let total_per_tensor = cfg
            .n_layers
            .checked_mul(layer_stride_bytes)
            .ok_or(ComputeError::InvalidConfig("KV total buffer overflow"))?;

        Ok(Self {
            cfg,
            head_stride_bytes,
            pos_stride_bytes,
            layer_stride_bytes,
            k_data: vec![0u8; total_per_tensor],
            v_data: vec![0u8; total_per_tensor],
            seq_len: 0,
        })
    }

    #[inline]
    pub const fn config(&self) -> KvCacheConfig {
        self.cfg
    }

    /// Number of sequence positions currently stored (`0..=max_seq_len`).
    #[inline]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Total resident memory consumed by both K and V buffers in bytes.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.k_data.len() + self.v_data.len()
    }

    /// Resets the logical sequence length to 0 without deallocating backing storage.
    pub fn clear(&mut self) {
        self.seq_len = 0;
    }

    /// Truncates the logical KV-cache sequence length to `new_len` (used for prefix KV-cache reuse).
    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.seq_len {
            self.seq_len = new_len;
        }
    }

    /// Performs in-place StreamingLLM KV-cache context shifting using uniform RoPE parameters across layers.
    pub fn shift_context_with_sinks(
        &mut self,
        keep_sinks: usize,
        discard_count: usize,
        rope: Option<KvShiftRopeParams>,
    ) -> Result<usize> {
        self.shift_context_with_sinks_per_layer(keep_sinks, discard_count, |_| rope)
    }

    /// Performs in-place StreamingLLM KV-cache context shifting with per-layer RoPE configuration
    /// (supporting dual local/global RoPE bases in Gemma 3/4 and NoPE layers in Llama 4):
    /// - Keeps the leading `keep_sinks` positions (`0..keep_sinks`) intact (Attention Sinks + pinned system prompt).
    /// - Evicts `discard_count` oldest non-sink positions (`keep_sinks..keep_sinks + discard_count`).
    /// - Compacts surviving recent positions `(keep_sinks + discard_count)..self.seq_len` down to
    ///   `keep_sinks..(self.seq_len - discard_count)` across all layers.
    /// - When `layer_rope(layer_idx)` returns `Some`, applies an exact relative RoPE delta rotation
    ///   (`delta_pos = -(discard_count as i32)`) to every shifted Key vector in that layer.
    ///
    /// Returns the new logical `seq_len`.
    pub fn shift_context_with_sinks_per_layer<F>(
        &mut self,
        keep_sinks: usize,
        discard_count: usize,
        mut layer_rope: F,
    ) -> Result<usize>
    where
        F: FnMut(usize) -> Option<KvShiftRopeParams>,
    {
        if discard_count == 0 || self.seq_len <= keep_sinks {
            return Ok(self.seq_len);
        }
        let max_discard = self.seq_len.saturating_sub(keep_sinks);
        let discard = discard_count.min(max_discard);
        if discard == 0 {
            return Ok(self.seq_len);
        }

        let new_seq_len = self.seq_len - discard;
        let tail_count = new_seq_len.saturating_sub(keep_sinks);
        let pos_bytes = self.pos_stride_bytes;
        let head_bytes = self.head_stride_bytes;
        let hd = self.cfg.head_dim;
        let n_kv_heads = self.cfg.n_kv_heads;
        let delta_pos = -(discard as i32);

        let mut k_f32_buf = Vec::new();

        for l in 0..self.cfg.n_layers {
            let layer_base = l * self.layer_stride_bytes;
            if tail_count > 0 {
                let src_start = layer_base + (keep_sinks + discard) * pos_bytes;
                let src_end = src_start + tail_count * pos_bytes;
                let dst_start = layer_base + keep_sinks * pos_bytes;
                self.k_data.copy_within(src_start..src_end, dst_start);
                self.v_data.copy_within(src_start..src_end, dst_start);

                if let Some(rp) = layer_rope(l) {
                    if k_f32_buf.len() != n_kv_heads * hd {
                        k_f32_buf.resize(n_kv_heads * hd, 0.0);
                    }
                    for pos in keep_sinks..new_seq_len {
                        for h in 0..n_kv_heads {
                            let off = layer_base + pos * pos_bytes + h * head_bytes;
                            let dst_head = &mut k_f32_buf[h * hd..(h + 1) * hd];
                            decode_head(
                                self.cfg.precision,
                                &self.k_data[off..off + head_bytes],
                                dst_head,
                            );
                        }
                        apply_rope_delta_inplace(
                            &mut k_f32_buf,
                            n_kv_heads,
                            hd,
                            rp.rope_dim,
                            delta_pos,
                            rp.freq_base,
                            rp.scaling,
                            rp.style,
                        )?;
                        for h in 0..n_kv_heads {
                            let off = layer_base + pos * pos_bytes + h * head_bytes;
                            let src_head = &k_f32_buf[h * hd..(h + 1) * hd];
                            encode_head(
                                self.cfg.precision,
                                src_head,
                                &mut self.k_data[off..off + head_bytes],
                            )?;
                        }
                    }
                }
            }
        }

        self.seq_len = new_seq_len;
        Ok(new_seq_len)
    }

    #[inline]
    fn head_offset(&self, layer_idx: usize, pos: usize, kv_head: usize) -> usize {
        layer_idx * self.layer_stride_bytes
            + pos * self.pos_stride_bytes
            + kv_head * self.head_stride_bytes
    }

    /// Raw packed Key buffer for `layer_idx` covering positions `0..attend_len`.
    #[inline]
    pub fn layer_k_bytes(&self, layer_idx: usize, attend_len: usize) -> Option<&[u8]> {
        if layer_idx >= self.cfg.n_layers || attend_len > self.cfg.max_seq_len {
            return None;
        }
        let start = layer_idx * self.layer_stride_bytes;
        let len = attend_len * self.pos_stride_bytes;
        self.k_data.get(start..start + len)
    }

    /// Raw packed Value buffer for `layer_idx` covering positions `0..attend_len`.
    #[inline]
    pub fn layer_v_bytes(&self, layer_idx: usize, attend_len: usize) -> Option<&[u8]> {
        if layer_idx >= self.cfg.n_layers || attend_len > self.cfg.max_seq_len {
            return None;
        }
        let start = layer_idx * self.layer_stride_bytes;
        let len = attend_len * self.pos_stride_bytes;
        self.v_data.get(start..start + len)
    }

    /// Serializes the active prefix KV-cache (`0..seq_len`) and `token_ids` into a self-verifying
    /// binary `.ckv` snapshot (`CKV00001` header + compressed K/V slabs + FNV-1a 64-bit checksum).
    pub fn to_ckv_snapshot(&self, token_ids: &[u32], model_fingerprint: u64) -> Result<Vec<u8>> {
        if token_ids.len() != self.seq_len {
            return Err(ComputeError::DimensionMismatch {
                context: "KvCache::to_ckv_snapshot token_ids vs seq_len",
                expected: self.seq_len,
                actual: token_ids.len(),
            });
        }
        let layer_bytes = self.seq_len * self.pos_stride_bytes;
        let payload_len =
            8 + 8 + 6 * 4 + token_ids.len() * 4 + self.cfg.n_layers * layer_bytes * 2 + 8;
        let mut out = Vec::with_capacity(payload_len);
        out.extend_from_slice(b"CKV00001");
        out.extend_from_slice(&model_fingerprint.to_le_bytes());
        out.extend_from_slice(&(self.cfg.n_layers as u32).to_le_bytes());
        out.extend_from_slice(&(self.cfg.n_kv_heads as u32).to_le_bytes());
        out.extend_from_slice(&(self.cfg.head_dim as u32).to_le_bytes());
        let prec_code: u32 = match self.cfg.precision {
            KvCachePrecision::F32 => 0,
            KvCachePrecision::F16 => 1,
            KvCachePrecision::Q8_0 => 2,
            KvCachePrecision::Q4_0 => 3,
            KvCachePrecision::Fp8 => 4,
            KvCachePrecision::TurboQuant => 5,
        };
        out.extend_from_slice(&prec_code.to_le_bytes());
        out.extend_from_slice(&(self.seq_len as u32).to_le_bytes());
        out.extend_from_slice(&(token_ids.len() as u32).to_le_bytes());
        for &tok in token_ids {
            out.extend_from_slice(&tok.to_le_bytes());
        }
        for l in 0..self.cfg.n_layers {
            let start = l * self.layer_stride_bytes;
            out.extend_from_slice(&self.k_data[start..start + layer_bytes]);
            out.extend_from_slice(&self.v_data[start..start + layer_bytes]);
        }
        let checksum = fnv1a_64(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        Ok(out)
    }

    /// Restores a `.ckv` snapshot (`CKV00001`) directly into this KV-cache after verifying magic,
    /// FNV-1a checksum, model fingerprint, geometry, and precision. Returns the restored `token_ids`.
    pub fn load_ckv_snapshot(
        &mut self,
        bytes: &[u8],
        expected_fingerprint: u64,
    ) -> Result<Vec<u32>> {
        const HEADER_LEN: usize = 8 + 8 + 6 * 4;
        if bytes.len() < HEADER_LEN + 8 {
            return Err(ComputeError::InvalidConfig("CKV snapshot file is truncated"));
        }
        if &bytes[0..8] != b"CKV00001" {
            return Err(ComputeError::InvalidConfig("invalid CKV snapshot magic"));
        }
        let body = &bytes[..bytes.len() - 8];
        let stored_sum = u64::from_le_bytes(
            bytes[bytes.len() - 8..]
                .try_into()
                .map_err(|_| ComputeError::InvalidConfig("CKV checksum slice error"))?,
        );
        if fnv1a_64(body) != stored_sum {
            return Err(ComputeError::InvalidConfig(
                "CKV snapshot checksum mismatch (corrupted file)",
            ));
        }
        let rd_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let fp = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        if fp != expected_fingerprint {
            return Err(ComputeError::InvalidConfig(
                "CKV snapshot belongs to a different model fingerprint",
            ));
        }
        let n_layers = rd_u32(16) as usize;
        let n_kv_heads = rd_u32(20) as usize;
        let head_dim = rd_u32(24) as usize;
        let prec_code = rd_u32(28);
        let seq_len = rd_u32(32) as usize;
        let token_count = rd_u32(36) as usize;

        let expected_prec: u32 = match self.cfg.precision {
            KvCachePrecision::F32 => 0,
            KvCachePrecision::F16 => 1,
            KvCachePrecision::Q8_0 => 2,
            KvCachePrecision::Q4_0 => 3,
            KvCachePrecision::Fp8 => 4,
            KvCachePrecision::TurboQuant => 5,
        };
        if n_layers != self.cfg.n_layers
            || n_kv_heads != self.cfg.n_kv_heads
            || head_dim != self.cfg.head_dim
            || prec_code != expected_prec
        {
            return Err(ComputeError::InvalidConfig(
                "CKV snapshot geometry or KV precision does not match active runtime",
            ));
        }
        if seq_len != token_count {
            return Err(ComputeError::InvalidConfig(
                "CKV snapshot seq_len and token_count mismatch",
            ));
        }
        if seq_len > self.cfg.max_seq_len {
            return Err(ComputeError::ContextOverflow {
                position: seq_len,
                max_seq_len: self.cfg.max_seq_len,
            });
        }
        let layer_bytes = seq_len * self.pos_stride_bytes;
        let expected_total =
            HEADER_LEN + token_count * 4 + self.cfg.n_layers * layer_bytes * 2 + 8;
        if bytes.len() != expected_total {
            return Err(ComputeError::InvalidBufferSize {
                context: "KvCache::load_ckv_snapshot",
                expected: expected_total,
                actual: bytes.len(),
            });
        }

        let mut off = HEADER_LEN;
        let mut tokens = Vec::with_capacity(token_count);
        for _ in 0..token_count {
            tokens.push(rd_u32(off));
            off += 4;
        }
        for l in 0..self.cfg.n_layers {
            let dst_start = l * self.layer_stride_bytes;
            self.k_data[dst_start..dst_start + layer_bytes]
                .copy_from_slice(&bytes[off..off + layer_bytes]);
            off += layer_bytes;
            self.v_data[dst_start..dst_start + layer_bytes]
                .copy_from_slice(&bytes[off..off + layer_bytes]);
            off += layer_bytes;
        }
        self.seq_len = seq_len;
        Ok(tokens)
    }

    /// Computes causal Grouped-Query Attention via **Online-Softmax Tiled FlashAttention**
    /// (`Bc = 64`, zero heap allocation, $O(1)$ stack scratch independent of sequence length).
    ///
    /// Supports arbitrary context lengths, optional Gemma-2 logit soft-capping, optional
    /// sliding-window masking, and multi-threaded head parallelism when `num_threads > 1`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_flash_attention_gqa(
        &self,
        layer_idx: usize,
        pos: usize,
        q: &[f32],
        n_heads: usize,
        logit_softcap: Option<f32>,
        sliding_window: Option<usize>,
        num_threads: usize,
        out: &mut [f32],
    ) -> Result<()> {
        self.compute_flash_attention_gqa_with_scale(
            layer_idx,
            pos,
            q,
            n_heads,
            logit_softcap,
            sliding_window,
            None,
            num_threads,
            out,
        )
    }

    /// Executes exact GQA FlashAttention with an optional custom attention scale (`{arch}.attention.scale`).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_flash_attention_gqa_with_scale(
        &self,
        layer_idx: usize,
        pos: usize,
        q: &[f32],
        n_heads: usize,
        logit_softcap: Option<f32>,
        sliding_window: Option<usize>,
        attn_scale: Option<f32>,
        num_threads: usize,
        out: &mut [f32],
    ) -> Result<()> {
        if layer_idx >= self.cfg.n_layers {
            return Err(ComputeError::InvalidConfig(
                "KV-cache layer_idx out of bounds",
            ));
        }
        if pos >= self.cfg.max_seq_len {
            return Err(ComputeError::ContextOverflow {
                position: pos,
                max_seq_len: self.cfg.max_seq_len,
            });
        }
        if n_heads == 0 || n_heads % self.cfg.n_kv_heads != 0 {
            return Err(ComputeError::InvalidConfig(
                "n_heads must be a positive multiple of n_kv_heads",
            ));
        }

        let hd = self.cfg.head_dim;
        let q_len = n_heads * hd;
        if q.len() != q_len || out.len() != q_len {
            return Err(ComputeError::DimensionMismatch {
                context: "KvCache::compute_flash_attention_gqa",
                expected: q_len,
                actual: if q.len() != q_len { q.len() } else { out.len() },
            });
        }

        let attend_len = pos + 1;
        let start_t = match sliding_window {
            Some(w) if w > 0 => pos.saturating_sub(w - 1),
            _ => 0,
        };
        let active_len = attend_len - start_t;
        let kv_group_size = n_heads / self.cfg.n_kv_heads;
        let scale = match attn_scale {
            Some(s) if s.is_finite() && s > 0.0 => s,
            _ => 1.0 / (hd as f32).sqrt(),
        };

        // Parallelize across query heads for long contexts where attention compute outweighs sync.
        let use_parallel = num_threads > 1 && n_heads >= 4 && active_len * n_heads * hd >= 131_072;
        if use_parallel {
            let workers = num_threads.min(n_heads);
            let heads_per_chunk = n_heads.div_ceil(workers);
            std::thread::scope(|scope| {
                for (chunk_idx, out_chunk) in out.chunks_mut(heads_per_chunk * hd).enumerate() {
                    let h_start = chunk_idx * heads_per_chunk;
                    let h_count = out_chunk.len() / hd;
                    scope.spawn(move || {
                        for local_h in 0..h_count {
                            let h = h_start + local_h;
                            let kv_h = h / kv_group_size;
                            let q_head = &q[h * hd..(h + 1) * hd];
                            let out_head = &mut out_chunk[local_h * hd..(local_h + 1) * hd];
                            self.flash_attention_head(
                                layer_idx,
                                start_t,
                                attend_len,
                                kv_h,
                                q_head,
                                scale,
                                logit_softcap,
                                out_head,
                            );
                        }
                    });
                }
            });
        } else {
            for h in 0..n_heads {
                let kv_h = h / kv_group_size;
                let q_head = &q[h * hd..(h + 1) * hd];
                let out_head = &mut out[h * hd..(h + 1) * hd];
                self.flash_attention_head(
                    layer_idx,
                    start_t,
                    attend_len,
                    kv_h,
                    q_head,
                    scale,
                    logit_softcap,
                    out_head,
                );
            }
        }

        Ok(())
    }

    /// Extended Online-Softmax Tiled FlashAttention supporting per-layer variable `(n_kv_heads, k_head_dim, v_head_dim)`
    /// (for Gemma 4 SWA/Global layers and DeepSeek Native MLA) and optional per-head learned attention sinks (OpenAI `gpt-oss`).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_flash_attention_gqa_ext(
        &self,
        layer_idx: usize,
        pos: usize,
        q: &[f32],
        n_heads: usize,
        n_kv_heads: usize,
        k_head_dim: usize,
        v_head_dim: usize,
        logit_softcap: Option<f32>,
        sliding_window: Option<usize>,
        attn_scale: Option<f32>,
        sinks: Option<&[f32]>,
        num_threads: usize,
        out: &mut [f32],
    ) -> Result<()> {
        self.compute_flash_attention_gqa_ext_with_positions(
            layer_idx,
            pos,
            q,
            n_heads,
            n_kv_heads,
            k_head_dim,
            v_head_dim,
            logit_softcap,
            sliding_window,
            attn_scale,
            sinks,
            None,
            num_threads,
            out,
        )
    }

    /// Extended online-softmax attention optionally restricted to `selected_positions` (for QSA / DSA sparse attention).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_flash_attention_gqa_ext_with_positions(
        &self,
        layer_idx: usize,
        pos: usize,
        q: &[f32],
        n_heads: usize,
        n_kv_heads: usize,
        k_head_dim: usize,
        v_head_dim: usize,
        logit_softcap: Option<f32>,
        sliding_window: Option<usize>,
        attn_scale: Option<f32>,
        sinks: Option<&[f32]>,
        selected_positions: Option<&[usize]>,
        num_threads: usize,
        out: &mut [f32],
    ) -> Result<()> {
        if layer_idx >= self.cfg.n_layers {
            return Err(ComputeError::InvalidConfig(
                "KV-cache layer_idx out of bounds",
            ));
        }
        if pos >= self.cfg.max_seq_len {
            return Err(ComputeError::ContextOverflow {
                position: pos,
                max_seq_len: self.cfg.max_seq_len,
            });
        }
        if n_kv_heads == 0
            || n_kv_heads > self.cfg.n_kv_heads
            || n_heads == 0
            || n_heads % n_kv_heads != 0
            || k_head_dim == 0
            || v_head_dim == 0
            || k_head_dim > self.cfg.head_dim
            || v_head_dim > self.cfg.head_dim
        {
            return Err(ComputeError::InvalidConfig(
                "invalid variable FlashAttention head configuration for KV-cache",
            ));
        }
        let q_len = n_heads * k_head_dim;
        let out_len = n_heads * v_head_dim;
        if q.len() != q_len || out.len() != out_len {
            return Err(ComputeError::DimensionMismatch {
                context: "KvCache::compute_flash_attention_gqa_ext",
                expected: if q.len() != q_len { q_len } else { out_len },
                actual: if q.len() != q_len { q.len() } else { out.len() },
            });
        }
        if let Some(sk) = sinks
            && sk.len() != n_heads
        {
            return Err(ComputeError::DimensionMismatch {
                context: "KvCache attention sinks",
                expected: n_heads,
                actual: sk.len(),
            });
        }

        let k_stride = kv_head_byte_size(self.cfg.precision, k_head_dim)?;
        let v_stride = kv_head_byte_size(self.cfg.precision, v_head_dim)?;
        let attend_len = pos + 1;
        let start_t = match sliding_window {
            Some(w) if w > 0 => pos.saturating_sub(w - 1),
            _ => 0,
        };
        let active_len = selected_positions.map_or(attend_len - start_t, <[usize]>::len);
        let kv_group_size = n_heads / n_kv_heads;
        let scale = match attn_scale {
            Some(s) if s.is_finite() && s > 0.0 => s,
            _ => 1.0 / (k_head_dim.max(1) as f32).sqrt(),
        };

        let use_parallel =
            num_threads > 1 && n_heads >= 4 && active_len * n_heads * k_head_dim >= 131_072;
        if use_parallel {
            let workers = num_threads.min(n_heads);
            let heads_per_chunk = n_heads.div_ceil(workers);
            std::thread::scope(|scope| {
                for (chunk_idx, out_chunk) in out.chunks_mut(heads_per_chunk * v_head_dim).enumerate()
                {
                    let h_start = chunk_idx * heads_per_chunk;
                    let h_count = out_chunk.len() / v_head_dim;
                    scope.spawn(move || {
                        for local_h in 0..h_count {
                            let h = h_start + local_h;
                            let kv_h = h / kv_group_size;
                            let q_head = &q[h * k_head_dim..(h + 1) * k_head_dim];
                            let out_head =
                                &mut out_chunk[local_h * v_head_dim..(local_h + 1) * v_head_dim];
                            let sink = sinks.map(|sk| sk[h]);
                            self.flash_attention_head_ext(
                                layer_idx,
                                start_t,
                                attend_len,
                                selected_positions,
                                kv_h,
                                k_stride,
                                v_stride,
                                q_head,
                                scale,
                                logit_softcap,
                                sink,
                                out_head,
                            );
                        }
                    });
                }
            });
        } else {
            for h in 0..n_heads {
                let kv_h = h / kv_group_size;
                let q_head = &q[h * k_head_dim..(h + 1) * k_head_dim];
                let out_head = &mut out[h * v_head_dim..(h + 1) * v_head_dim];
                let sink = sinks.map(|sk| sk[h]);
                self.flash_attention_head_ext(
                    layer_idx,
                    start_t,
                    attend_len,
                    selected_positions,
                    kv_h,
                    k_stride,
                    v_stride,
                    q_head,
                    scale,
                    logit_softcap,
                    sink,
                    out_head,
                );
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn flash_attention_head_ext(
        &self,
        layer_idx: usize,
        start_t: usize,
        attend_len: usize,
        selected_positions: Option<&[usize]>,
        kv_h: usize,
        k_stride: usize,
        v_stride: usize,
        q_head: &[f32],
        scale: f32,
        logit_softcap: Option<f32>,
        sink: Option<f32>,
        out_head: &mut [f32],
    ) {
        let ty = self.cfg.precision.ggml_type();
        let mut tile_scores = [0.0f32; FLASH_ATTN_TILE_KV];
        let mut q_rot_stack = [0.0f32; 1024];
        let mut q_rot_heap = Vec::new();
        let q_query: &[f32] = if self.cfg.precision == KvCachePrecision::TurboQuant {
            let buf: &mut [f32] = if q_head.len() <= q_rot_stack.len() {
                &mut q_rot_stack[..q_head.len()]
            } else {
                q_rot_heap.resize(q_head.len(), 0.0);
                q_rot_heap.as_mut_slice()
            };
            buf.copy_from_slice(q_head);
            fwht_blocks_inplace(buf);
            buf
        } else {
            q_head
        };

        out_head.fill(0.0);
        let mut m_i = f32::NEG_INFINITY;
        let mut l_i = 0.0f32;

        let sparse_pos_storage;
        let total_items = match selected_positions {
            Some(sel) => {
                sparse_pos_storage = sel;
                sparse_pos_storage.len()
            }
            None => attend_len.saturating_sub(start_t),
        };
        let mut tile_pos = [0usize; FLASH_ATTN_TILE_KV];
        let mut tile_idx = 0usize;
        while tile_idx < total_items {
            let tile_len = (total_items - tile_idx).min(FLASH_ATTN_TILE_KV);
            let scores = &mut tile_scores[..tile_len];

            for (j, score) in scores.iter_mut().enumerate() {
                let t = match selected_positions {
                    Some(sel) => sel[tile_idx + j],
                    None => start_t + tile_idx + j,
                };
                tile_pos[j] = t;
                let off = self.head_offset(layer_idx, t, kv_h);
                let k_bytes = &self.k_data[off..off + k_stride];
                let dot = match self.cfg.precision {
                    KvCachePrecision::F32 => dot_f32_le_bytes(k_bytes, q_query),
                    KvCachePrecision::Fp8 => dot_fp8_e4m3(k_bytes, q_query),
                    KvCachePrecision::F16
                    | KvCachePrecision::Q8_0
                    | KvCachePrecision::Q4_0
                    | KvCachePrecision::TurboQuant => vec_dot_row_unchecked(k_bytes, ty, q_query),
                };
                *score = dot * scale;
            }

            if let Some(cap) = logit_softcap {
                softcap_logits_inplace(scores, cap);
            }

            let mut m_tile = f32::NEG_INFINITY;
            for &s in scores.iter() {
                if s > m_tile {
                    m_tile = s;
                }
            }
            let m_new = m_i.max(m_tile);
            let alpha = if m_i.is_finite() {
                (m_i - m_new).exp()
            } else {
                0.0
            };

            if alpha != 1.0 && l_i > 0.0 {
                for o in out_head.iter_mut() {
                    *o *= alpha;
                }
                l_i *= alpha;
            }

            let mut tile_sum = 0.0f32;
            for (j, &s) in scores.iter().enumerate() {
                let p = (s - m_new).exp();
                tile_sum += p;
                if p == 0.0 {
                    continue;
                }
                let t = tile_pos[j];
                let off = self.head_offset(layer_idx, t, kv_h);
                let v_bytes = &self.v_data[off..off + v_stride];
                accumulate_weighted_head(self.cfg.precision, v_bytes, p, out_head);
            }

            l_i += tile_sum;
            m_i = m_new;
            tile_idx += tile_len;
        }

        // OpenAI `gpt-oss` learned attention sink: virtual token with logit `s_sink` and zero value.
        if let Some(s_sink) = sink {
            let m_new = m_i.max(s_sink);
            let alpha = if m_i.is_finite() {
                (m_i - m_new).exp()
            } else {
                0.0
            };
            if alpha != 1.0 && l_i > 0.0 {
                for o in out_head.iter_mut() {
                    *o *= alpha;
                }
                l_i *= alpha;
            }
            l_i += (s_sink - m_new).exp();
        }

        if l_i > 0.0 {
            let inv_l = 1.0 / l_i;
            for o in out_head.iter_mut() {
                *o *= inv_l;
            }
            if self.cfg.precision == KvCachePrecision::TurboQuant {
                fwht_blocks_inplace(out_head);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn flash_attention_head(
        &self,
        layer_idx: usize,
        start_t: usize,
        attend_len: usize,
        kv_h: usize,
        q_head: &[f32],
        scale: f32,
        logit_softcap: Option<f32>,
        out_head: &mut [f32],
    ) {
        let ty = self.cfg.precision.ggml_type();
        let stride = self.head_stride_bytes;
        let mut tile_scores = [0.0f32; FLASH_ATTN_TILE_KV];
        let mut q_rot_stack = [0.0f32; 1024];
        let mut q_rot_heap = Vec::new();
        let q_query: &[f32] = if self.cfg.precision == KvCachePrecision::TurboQuant {
            let buf: &mut [f32] = if q_head.len() <= q_rot_stack.len() {
                &mut q_rot_stack[..q_head.len()]
            } else {
                q_rot_heap.resize(q_head.len(), 0.0);
                q_rot_heap.as_mut_slice()
            };
            buf.copy_from_slice(q_head);
            fwht_blocks_inplace(buf);
            buf
        } else {
            q_head
        };

        out_head.fill(0.0);
        let mut m_i = f32::NEG_INFINITY;
        let mut l_i = 0.0f32;

        let mut tile_start = start_t;
        while tile_start < attend_len {
            let tile_end = (tile_start + FLASH_ATTN_TILE_KV).min(attend_len);
            let tile_len = tile_end - tile_start;
            let scores = &mut tile_scores[..tile_len];

            // 1. Compute Q * K^T tile scores into L1-resident stack array.
            for (j, score) in scores.iter_mut().enumerate() {
                let t = tile_start + j;
                let off = self.head_offset(layer_idx, t, kv_h);
                let k_bytes = &self.k_data[off..off + stride];
                let dot = match self.cfg.precision {
                    KvCachePrecision::F32 => dot_f32_le_bytes(k_bytes, q_query),
                    KvCachePrecision::Fp8 => dot_fp8_e4m3(k_bytes, q_query),
                    KvCachePrecision::F16
                    | KvCachePrecision::Q8_0
                    | KvCachePrecision::Q4_0
                    | KvCachePrecision::TurboQuant => vec_dot_row_unchecked(k_bytes, ty, q_query),
                };
                *score = dot * scale;
            }

            if let Some(cap) = logit_softcap {
                softcap_logits_inplace(scores, cap);
            }

            // 2. Online-softmax tile max + running accumulator rescaling.
            let mut m_tile = f32::NEG_INFINITY;
            for &s in scores.iter() {
                if s > m_tile {
                    m_tile = s;
                }
            }
            let m_new = m_i.max(m_tile);
            let alpha = if m_i.is_finite() {
                (m_i - m_new).exp()
            } else {
                0.0
            };

            if alpha != 1.0 && l_i > 0.0 {
                for o in out_head.iter_mut() {
                    *o *= alpha;
                }
                l_i *= alpha;
            }

            // 3. Exponentiate tile weights and accumulate p_j * V_j directly into out_head.
            let mut tile_sum = 0.0f32;
            for (j, &s) in scores.iter().enumerate() {
                let p = (s - m_new).exp();
                tile_sum += p;
                if p == 0.0 {
                    continue;
                }
                let t = tile_start + j;
                let off = self.head_offset(layer_idx, t, kv_h);
                let v_bytes = &self.v_data[off..off + stride];
                accumulate_weighted_head(self.cfg.precision, v_bytes, p, out_head);
            }

            l_i += tile_sum;
            m_i = m_new;
            tile_start = tile_end;
        }

        if l_i > 0.0 {
            let inv_l = 1.0 / l_i;
            for o in out_head.iter_mut() {
                *o *= inv_l;
            }
            if self.cfg.precision == KvCachePrecision::TurboQuant {
                fwht_blocks_inplace(out_head);
            }
        }
    }

    /// Writes projected Key and Value vectors (`len == n_kv_heads * head_dim`) for `(layer_idx, pos)`.
    pub fn append(
        &mut self,
        layer_idx: usize,
        pos: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<()> {
        if layer_idx >= self.cfg.n_layers {
            return Err(ComputeError::InvalidConfig(
                "KV-cache layer_idx out of bounds",
            ));
        }
        if pos >= self.cfg.max_seq_len {
            return Err(ComputeError::ContextOverflow {
                position: pos,
                max_seq_len: self.cfg.max_seq_len,
            });
        }
        let expected_elems = self.cfg.n_kv_heads * self.cfg.head_dim;
        if k.len() != expected_elems || v.len() != expected_elems {
            return Err(ComputeError::DimensionMismatch {
                context: "KvCache::append",
                expected: expected_elems,
                actual: if k.len() != expected_elems {
                    k.len()
                } else {
                    v.len()
                },
            });
        }

        let hd = self.cfg.head_dim;
        for h in 0..self.cfg.n_kv_heads {
            let off = self.head_offset(layer_idx, pos, h);
            let k_src = &k[h * hd..(h + 1) * hd];
            let v_src = &v[h * hd..(h + 1) * hd];
            encode_head(
                self.cfg.precision,
                k_src,
                &mut self.k_data[off..off + self.head_stride_bytes],
            )?;
            encode_head(
                self.cfg.precision,
                v_src,
                &mut self.v_data[off..off + self.head_stride_bytes],
            )?;
        }

        if pos + 1 > self.seq_len {
            self.seq_len = pos + 1;
        }
        Ok(())
    }

    /// Writes variable-shape Key (`n_kv_heads * k_head_dim`) and Value (`n_kv_heads * v_head_dim`)
    /// vectors into `(layer_idx, pos)` for architectures whose KV dimensions vary per layer (Gemma 4, DeepSeek MLA).
    #[allow(clippy::too_many_arguments)]
    pub fn append_variable(
        &mut self,
        layer_idx: usize,
        pos: usize,
        k: &[f32],
        v: &[f32],
        n_kv_heads: usize,
        k_head_dim: usize,
        v_head_dim: usize,
    ) -> Result<()> {
        if layer_idx >= self.cfg.n_layers {
            return Err(ComputeError::InvalidConfig(
                "KV-cache layer_idx out of bounds",
            ));
        }
        if pos >= self.cfg.max_seq_len {
            return Err(ComputeError::ContextOverflow {
                position: pos,
                max_seq_len: self.cfg.max_seq_len,
            });
        }
        if n_kv_heads == 0
            || n_kv_heads > self.cfg.n_kv_heads
            || k_head_dim == 0
            || v_head_dim == 0
            || k_head_dim > self.cfg.head_dim
            || v_head_dim > self.cfg.head_dim
        {
            return Err(ComputeError::InvalidConfig(
                "KvCache::append_variable dimensions exceed allocated KV-cache capacity",
            ));
        }
        if k.len() != n_kv_heads * k_head_dim || v.len() != n_kv_heads * v_head_dim {
            return Err(ComputeError::DimensionMismatch {
                context: "KvCache::append_variable",
                expected: n_kv_heads * k_head_dim,
                actual: k.len(),
            });
        }

        let k_stride = kv_head_byte_size(self.cfg.precision, k_head_dim)?;
        let v_stride = kv_head_byte_size(self.cfg.precision, v_head_dim)?;
        for h in 0..n_kv_heads {
            let off = self.head_offset(layer_idx, pos, h);
            encode_head(
                self.cfg.precision,
                &k[h * k_head_dim..(h + 1) * k_head_dim],
                &mut self.k_data[off..off + k_stride],
            )?;
            encode_head(
                self.cfg.precision,
                &v[h * v_head_dim..(h + 1) * v_head_dim],
                &mut self.v_data[off..off + v_stride],
            )?;
        }

        if pos + 1 > self.seq_len {
            self.seq_len = pos + 1;
        }
        Ok(())
    }

    /// Computes bidirectional GQA attention for query `q` at sequence position `pos` attending
    /// over `0..total_len` (optionally restricted to symmetric window `[pos - w/2 ..= pos + w/2]`),
    /// used by `gemma-embedding` and `gemma-embedding2` (`attention.causal = false`).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_bidirectional_attention_gqa(
        &self,
        layer_idx: usize,
        pos: usize,
        total_len: usize,
        q: &[f32],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        sliding_window: Option<usize>,
        attn_scale: Option<f32>,
        out: &mut [f32],
    ) -> Result<()> {
        self.compute_bidirectional_attention_gqa_range(
            layer_idx,
            pos,
            0,
            total_len,
            q,
            n_heads,
            n_kv_heads,
            head_dim,
            sliding_window,
            attn_scale,
            out,
        )
    }

    /// Computes bidirectional GQA attention for query `q` at sequence position `pos` attending
    /// exclusively over `span_start..span_end` (preserving strict sequence isolation when multiple
    /// chunks are packed into a single batched pass).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_bidirectional_attention_gqa_range(
        &self,
        layer_idx: usize,
        pos: usize,
        span_start: usize,
        span_end: usize,
        q: &[f32],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        sliding_window: Option<usize>,
        attn_scale: Option<f32>,
        out: &mut [f32],
    ) -> Result<()> {
        if layer_idx >= self.cfg.n_layers
            || span_start >= span_end
            || span_end > self.cfg.max_seq_len
            || pos < span_start
            || pos >= span_end
        {
            return Err(ComputeError::InvalidConfig(
                "invalid layer or span for bidirectional attention",
            ));
        }
        if n_kv_heads == 0
            || n_kv_heads > self.cfg.n_kv_heads
            || n_heads == 0
            || n_heads % n_kv_heads != 0
            || head_dim == 0
            || head_dim > self.cfg.head_dim
        {
            return Err(ComputeError::InvalidConfig(
                "invalid head configuration for bidirectional attention",
            ));
        }
        let q_len = n_heads * head_dim;
        if q.len() != q_len || out.len() != q_len {
            return Err(ComputeError::DimensionMismatch {
                context: "KvCache::compute_bidirectional_attention_gqa_range",
                expected: q_len,
                actual: if q.len() != q_len { q.len() } else { out.len() },
            });
        }
        let stride = kv_head_byte_size(self.cfg.precision, head_dim)?;
        let (start_t, end_t) = match sliding_window {
            Some(w) if w > 0 => {
                let half = w / 2;
                (
                    pos.saturating_sub(half).max(span_start),
                    (pos + half + 1).min(span_end),
                )
            }
            _ => (span_start, span_end),
        };
        let kv_group_size = n_heads / n_kv_heads;
        let scale = match attn_scale {
            Some(s) if s.is_finite() && s > 0.0 => s,
            _ => 1.0 / (head_dim.max(1) as f32).sqrt(),
        };
        for h in 0..n_heads {
            let kv_h = h / kv_group_size;
            let q_head = &q[h * head_dim..(h + 1) * head_dim];
            let out_head = &mut out[h * head_dim..(h + 1) * head_dim];
            self.flash_attention_head_ext(
                layer_idx,
                start_t,
                end_t,
                None,
                kv_h,
                stride,
                stride,
                q_head,
                scale,
                None,
                None,
                out_head,
            );
        }
        Ok(())
    }

    /// Computes causal Grouped-Query Attention for query `q` (`n_heads * head_dim`) attending over
    /// positions `0..=pos` in `layer_idx`, writing the result into `out` with zero heap allocation.
    pub fn compute_gqa_attention(
        &self,
        layer_idx: usize,
        pos: usize,
        q: &[f32],
        n_heads: usize,
        out: &mut [f32],
        scores_scratch: &mut [f32],
    ) -> Result<()> {
        self.compute_gqa_attention_with_softcap(
            layer_idx,
            pos,
            q,
            n_heads,
            None,
            out,
            scores_scratch,
        )
    }

    /// Exports one fixed-size [`KV_PAGE_TOKENS`]-token paged KV block starting at `start_pos`
    /// across all layers (`0..n_layers`) for storage in [`RadixPrefixKvCache`].
    pub fn export_page(&self, start_pos: usize) -> Option<KvPage> {
        let end_pos = start_pos.checked_add(KV_PAGE_TOKENS)?;
        if end_pos > self.seq_len || end_pos > self.cfg.max_seq_len {
            return None;
        }
        let layer_chunk = KV_PAGE_TOKENS.checked_mul(self.pos_stride_bytes)?;
        let total = self.cfg.n_layers.checked_mul(layer_chunk)?;
        let mut k_bytes = Vec::with_capacity(total);
        let mut v_bytes = Vec::with_capacity(total);
        let pos_off = start_pos * self.pos_stride_bytes;
        for layer_idx in 0..self.cfg.n_layers {
            let base = layer_idx * self.layer_stride_bytes + pos_off;
            k_bytes.extend_from_slice(&self.k_data[base..base + layer_chunk]);
            v_bytes.extend_from_slice(&self.v_data[base..base + layer_chunk]);
        }
        Some(KvPage {
            k_bytes,
            v_bytes,
            n_layers: self.cfg.n_layers,
            pos_stride_bytes: self.pos_stride_bytes,
        })
    }

    /// Imports a previously exported [`KvPage`] directly into `start_pos..start_pos + KV_PAGE_TOKENS`
    /// across all layers (`0..n_layers`), advancing `seq_len` accordingly.
    pub fn import_page(&mut self, start_pos: usize, page: &KvPage) -> bool {
        let Some(end_pos) = start_pos.checked_add(KV_PAGE_TOKENS) else {
            return false;
        };
        if end_pos > self.cfg.max_seq_len
            || page.n_layers != self.cfg.n_layers
            || page.pos_stride_bytes != self.pos_stride_bytes
        {
            return false;
        }
        let layer_chunk = KV_PAGE_TOKENS * self.pos_stride_bytes;
        let expected = self.cfg.n_layers * layer_chunk;
        if page.k_bytes.len() != expected || page.v_bytes.len() != expected {
            return false;
        }
        let pos_off = start_pos * self.pos_stride_bytes;
        for layer_idx in 0..self.cfg.n_layers {
            let dst_base = layer_idx * self.layer_stride_bytes + pos_off;
            let src_base = layer_idx * layer_chunk;
            self.k_data[dst_base..dst_base + layer_chunk]
                .copy_from_slice(&page.k_bytes[src_base..src_base + layer_chunk]);
            self.v_data[dst_base..dst_base + layer_chunk]
                .copy_from_slice(&page.v_bytes[src_base..src_base + layer_chunk]);
        }
        if end_pos > self.seq_len {
            self.seq_len = end_pos;
        }
        true
    }

    /// Computes causal Grouped-Query Attention with optional Gemma-2 attention logit soft-capping.
    ///
    /// Backed by L1-tiled Online-Softmax FlashAttention (`Bc = 64`); `scores_scratch` is retained
    /// only for API backwards compatibility and does not limit context length.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_gqa_attention_with_softcap(
        &self,
        layer_idx: usize,
        pos: usize,
        q: &[f32],
        n_heads: usize,
        logit_softcap: Option<f32>,
        out: &mut [f32],
        _scores_scratch: &mut [f32],
    ) -> Result<()> {
        self.compute_flash_attention_gqa(layer_idx, pos, q, n_heads, logit_softcap, None, 1, out)
    }
}

#[inline]
fn fwht_block32_inplace(x: &mut [f32; 32]) {
    const INV_SQRT32: f32 = 0.176_776_7;
    let mut len = 1usize;
    while len < 32 {
        let step = len * 2;
        let mut i = 0usize;
        while i < 32 {
            let mut j = 0usize;
            while j < len {
                let u = x[i + j];
                let v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
                j += 1;
            }
            i += step;
        }
        len = step;
    }
    for v in x.iter_mut() {
        *v *= INV_SQRT32;
    }
}

#[inline]
pub(crate) fn fwht_blocks_inplace(buf: &mut [f32]) {
    for blk in buf.chunks_exact_mut(32) {
        let mut arr = [0.0f32; 32];
        arr.copy_from_slice(blk);
        fwht_block32_inplace(&mut arr);
        blk.copy_from_slice(&arr);
    }
}

const fn build_fp8_e4m3_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    let mut b = 0usize;
    while b < 256 {
        let sign = ((b >> 7) & 1) as u32;
        let exp = (b >> 3) & 0x0F;
        let mant = b & 0x07;
        let bits = if exp == 15 && mant == 7 {
            0u32
        } else if exp == 0 {
            match mant {
                0 => 0u32,
                1 => (sign << 31) | (118u32 << 23),
                2 => (sign << 31) | (119u32 << 23),
                3 => (sign << 31) | (119u32 << 23) | (1u32 << 22),
                4 => (sign << 31) | (120u32 << 23),
                5 => (sign << 31) | (120u32 << 23) | (1u32 << 21),
                6 => (sign << 31) | (120u32 << 23) | (1u32 << 22),
                7 => (sign << 31) | (120u32 << 23) | (3u32 << 21),
                _ => 0u32,
            }
        } else {
            (sign << 31) | (((exp as u32) + 120) << 23) | ((mant as u32) << 20)
        };
        lut[b] = f32::from_bits(bits);
        b += 1;
    }
    lut
}

static FP8_E4M3_LUT: [f32; 256] = build_fp8_e4m3_lut();

#[inline]
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    FP8_E4M3_LUT[b as usize]
}

#[inline]
pub fn f32_to_fp8_e4m3(v: f32) -> u8 {
    if !v.is_finite() {
        return if v.is_nan() {
            0
        } else if v.is_sign_negative() {
            0xFE
        } else {
            0x7E
        };
    }
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    let a = v.abs().min(448.0);
    if a == 0.0 {
        return 0;
    }
    if a < 0.015_625 {
        let m = (a * 512.0).round() as u32;
        if m == 0 {
            return 0;
        }
        if m >= 8 {
            return sign | (1u8 << 3);
        }
        return sign | (m as u8);
    }
    let bits = a.to_bits();
    let exp = ((bits >> 23) as i32) - 127;
    let eb = exp + 7;
    if eb >= 16 {
        return sign | 0x7E;
    }
    let frac = ((bits & 0x007F_FFFF) + (1 << 19)) >> 20;
    let (final_eb, final_m) = if frac >= 8 {
        (eb + 1, 0u32)
    } else {
        (eb, frac)
    };
    if final_eb > 15 || (final_eb == 15 && final_m > 6) {
        return sign | 0x7E;
    }
    sign | ((final_eb as u8) << 3) | (final_m as u8)
}

#[inline]
fn dot_fp8_e4m3(k_bytes: &[u8], q: &[f32]) -> f32 {
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    let chunks = k_bytes.len() / 4;
    let mut i = 0usize;
    while i < chunks {
        let base = i * 4;
        sum0 += fp8_e4m3_to_f32(k_bytes[base]) * q[base];
        sum1 += fp8_e4m3_to_f32(k_bytes[base + 1]) * q[base + 1];
        sum2 += fp8_e4m3_to_f32(k_bytes[base + 2]) * q[base + 2];
        sum3 += fp8_e4m3_to_f32(k_bytes[base + 3]) * q[base + 3];
        i += 1;
    }
    let mut tail = chunks * 4;
    while tail < k_bytes.len() && tail < q.len() {
        sum0 += fp8_e4m3_to_f32(k_bytes[tail]) * q[tail];
        tail += 1;
    }
    (sum0 + sum1) + (sum2 + sum3)
}

fn encode_head(precision: KvCachePrecision, src: &[f32], dst: &mut [u8]) -> Result<()> {
    match precision {
        KvCachePrecision::F32 => {
            for (&val, chunk) in src.iter().zip(dst.chunks_exact_mut(4)) {
                chunk.copy_from_slice(&val.to_le_bytes());
            }
        }
        KvCachePrecision::F16 => {
            for (&val, chunk) in src.iter().zip(dst.chunks_exact_mut(2)) {
                chunk.copy_from_slice(&f32_to_f16(val).to_le_bytes());
            }
        }
        KvCachePrecision::Fp8 => {
            for (&val, byte) in src.iter().zip(dst.iter_mut()) {
                *byte = f32_to_fp8_e4m3(val);
            }
        }
        KvCachePrecision::Q8_0 => {
            quantize_f32_to_q8_0(src, dst)?;
        }
        KvCachePrecision::Q4_0 => {
            quantize_f32_to_q4_0(src, dst)?;
        }
        KvCachePrecision::TurboQuant => {
            if src.len() % 32 != 0 {
                return Err(ComputeError::InvalidConfig(
                    "TurboQuant KV head_dim must be a multiple of 32",
                ));
            }
            for (src_blk, dst_blk) in src.chunks_exact(32).zip(dst.chunks_exact_mut(18)) {
                let mut rot = [0.0f32; 32];
                rot.copy_from_slice(src_blk);
                fwht_block32_inplace(&mut rot);
                quantize_f32_to_q4_0(&rot, dst_blk)?;
            }
        }
    }
    Ok(())
}

fn decode_head(precision: KvCachePrecision, src: &[u8], dst: &mut [f32]) {
    match precision {
        KvCachePrecision::F32 => {
            for (chunk, out) in src.chunks_exact(4).zip(dst.iter_mut()) {
                *out = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        KvCachePrecision::F16 => {
            for (chunk, out) in src.chunks_exact(2).zip(dst.iter_mut()) {
                *out = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        KvCachePrecision::Fp8 => {
            for (&b, out) in src.iter().zip(dst.iter_mut()) {
                *out = fp8_e4m3_to_f32(b);
            }
        }
        KvCachePrecision::Q8_0 => {
            for (blk, out_blk) in src.chunks_exact(34).zip(dst.chunks_exact_mut(32)) {
                let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..34];
                for j in 0..32 {
                    out_blk[j] = (qs[j] as i8) as f32 * scale;
                }
            }
        }
        KvCachePrecision::Q4_0 => {
            for (blk, out_blk) in src.chunks_exact(18).zip(dst.chunks_exact_mut(32)) {
                let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                for j in 0..16 {
                    let b = qs[j];
                    let lo = ((b & 0x0F) as i32 - 8) as f32;
                    let hi = (((b >> 4) & 0x0F) as i32 - 8) as f32;
                    out_blk[j] = lo * scale;
                    out_blk[j + 16] = hi * scale;
                }
            }
        }
        KvCachePrecision::TurboQuant => {
            for (blk, out_blk) in src.chunks_exact(18).zip(dst.chunks_exact_mut(32)) {
                let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                let mut rot = [0.0f32; 32];
                for j in 0..16 {
                    let b = qs[j];
                    let lo = ((b & 0x0F) as i32 - 8) as f32;
                    let hi = (((b >> 4) & 0x0F) as i32 - 8) as f32;
                    rot[j] = lo * scale;
                    rot[j + 16] = hi * scale;
                }
                fwht_block32_inplace(&mut rot);
                out_blk.copy_from_slice(&rot);
            }
        }
    }
}

#[inline]
fn dot_f32_le_bytes(bytes: &[u8], q: &[f32]) -> f32 {
    #[cfg(target_endian = "little")]
    {
        if (bytes.as_ptr() as usize) % std::mem::align_of::<f32>() == 0 {
            // SAFETY: 4-byte aligned little-endian buffer with exact length `q.len() * 4`.
            let k = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, q.len()) };
            return dot_f32(k, q);
        }
    }
    let mut sum = 0.0f32;
    for (chunk, &qv) in bytes.chunks_exact(4).zip(q.iter()) {
        sum += f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) * qv;
    }
    sum
}

fn accumulate_weighted_head(
    precision: KvCachePrecision,
    v_bytes: &[u8],
    weight: f32,
    out: &mut [f32],
) {
    match precision {
        KvCachePrecision::F32 => {
            for (chunk, o) in v_bytes.chunks_exact(4).zip(out.iter_mut()) {
                *o += f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) * weight;
            }
        }
        KvCachePrecision::F16 => {
            for (chunk, o) in v_bytes.chunks_exact(2).zip(out.iter_mut()) {
                let v = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                *o += v * weight;
            }
        }
        KvCachePrecision::Fp8 => {
            for (&b, o) in v_bytes.iter().zip(out.iter_mut()) {
                *o += fp8_e4m3_to_f32(b) * weight;
            }
        }
        KvCachePrecision::Q8_0 => {
            for (blk, out_blk) in v_bytes.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
                let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * weight;
                let qs = &blk[2..34];
                for j in 0..32 {
                    out_blk[j] += (qs[j] as i8) as f32 * scale;
                }
            }
        }
        KvCachePrecision::Q4_0 | KvCachePrecision::TurboQuant => {
            // GGML Q4_0 layout: 2-byte F16 scale + 16 packed nibble bytes (lo -> 0..16, hi -> 16..32).
            // For TurboQuant, V blocks live in Walsh-Hadamard rotated space and unrotate once per head.
            for (blk, out_blk) in v_bytes.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
                let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * weight;
                let qs = &blk[2..18];
                for j in 0..16 {
                    let b = qs[j];
                    let lo = ((b & 0x0F) as i32 - 8) as f32;
                    let hi = (((b >> 4) & 0x0F) as i32 - 8) as f32;
                    out_blk[j] += lo * scale;
                    out_blk[j + 16] += hi * scale;
                }
            }
        }
    }
}

// ============================================================================
// Paged KV-Cache Block & SGLang-Style Radix Prefix KV-Cache Tree + NVMe Swap
// ============================================================================

/// Fixed-size (`KV_PAGE_TOKENS = 16`) packed KV-cache page storing Keys and Values across all layers.
#[derive(Debug, Clone)]
pub struct KvPage {
    k_bytes: Vec<u8>,
    v_bytes: Vec<u8>,
    n_layers: usize,
    pos_stride_bytes: usize,
}

impl KvPage {
    #[inline]
    pub fn byte_size(&self) -> usize {
        self.k_bytes.len() + self.v_bytes.len()
    }
}

/// Telemetry counters for [`RadixPrefixKvCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RadixCacheStats {
    pub cached_pages: usize,
    pub resident_bytes: usize,
    pub max_budget_bytes: usize,
    pub page_hits: u64,
    pub evictions: u64,
    pub disk_swapped_pages: usize,
    pub disk_swapped_bytes: usize,
    pub disk_swap_reads: u64,
    pub disk_swap_writes: u64,
}

struct RadixNode {
    parent: Option<usize>,
    edge_key: [u32; KV_PAGE_TOKENS],
    page: Option<KvPage>,
    disk_swap_id: Option<u64>,
    disk_swap_bytes: usize,
    children: HashMap<[u32; KV_PAGE_TOKENS], usize>,
    last_used: u64,
}

/// **SGLang-style Radix Prefix KV-Cache Tree** backed by fixed-size 16-token [`KvPage`] blocks
/// with strict LRU eviction under a configurable RAM budget and optional NVMe Prefix Disk Swap.
///
/// Enables instant multi-session / multi-project KV prefix sharing: switching between chats or
/// coding-agent sessions that share system prompts or RAG context restores exact KV pages
/// from RAM or NVMe disk swap without re-running prefill GEMMs.
pub struct RadixPrefixKvCache {
    nodes: Vec<Option<RadixNode>>,
    free_list: Vec<usize>,
    max_budget_bytes: usize,
    resident_bytes: usize,
    cached_pages: usize,
    clock: u64,
    page_hits: u64,
    evictions: u64,
    swap_dir: Option<PathBuf>,
    max_disk_bytes: usize,
    disk_swapped_pages: usize,
    disk_swapped_bytes: usize,
    disk_swap_reads: u64,
    disk_swap_writes: u64,
    next_swap_id: u64,
}

impl Drop for RadixPrefixKvCache {
    fn drop(&mut self) {
        self.cleanup_swap_dir();
    }
}

impl RadixPrefixKvCache {
    /// Creates an empty Radix Prefix KV-Cache Tree bounded to `max_budget_bytes`.
    pub fn new(max_budget_bytes: usize) -> Self {
        let root = RadixNode {
            parent: None,
            edge_key: [0u32; KV_PAGE_TOKENS],
            page: None,
            disk_swap_id: None,
            disk_swap_bytes: 0,
            children: HashMap::new(),
            last_used: 0,
        };
        Self {
            nodes: vec![Some(root)],
            free_list: Vec::new(),
            max_budget_bytes,
            resident_bytes: 0,
            cached_pages: 0,
            clock: 1,
            page_hits: 0,
            evictions: 0,
            swap_dir: None,
            max_disk_bytes: 0,
            disk_swapped_pages: 0,
            disk_swapped_bytes: 0,
            disk_swap_reads: 0,
            disk_swap_writes: 0,
            next_swap_id: 1,
        }
    }

    /// Creates a Radix Prefix KV-Cache Tree with both RAM budget and NVMe Prefix Disk Swap enabled.
    pub fn new_with_disk_swap(
        max_budget_bytes: usize,
        swap_dir: PathBuf,
        max_disk_bytes: usize,
    ) -> Self {
        let mut tree = Self::new(max_budget_bytes);
        tree.enable_disk_swap(swap_dir, max_disk_bytes);
        tree
    }

    /// Enables NVMe Prefix Disk Swap under `dir` up to `max_disk_bytes` when RAM budget spills.
    pub fn enable_disk_swap(&mut self, dir: PathBuf, max_disk_bytes: usize) {
        if max_disk_bytes == 0 {
            self.swap_dir = None;
            self.max_disk_bytes = 0;
            return;
        }
        if fs::create_dir_all(&dir).is_ok() {
            self.swap_dir = Some(dir);
            self.max_disk_bytes = max_disk_bytes;
        }
    }

    fn swap_file_path(dir: &Path, id: u64) -> PathBuf {
        dir.join(format!("page_{id:016x}.ckvp"))
    }

    fn cleanup_swap_dir(&mut self) {
        if let Some(dir) = &self.swap_dir {
            for slot in &mut self.nodes {
                if let Some(node) = slot.as_mut()
                    && let Some(id) = node.disk_swap_id.take()
                {
                    let _ = fs::remove_file(Self::swap_file_path(dir, id));
                }
            }
            let _ = fs::remove_dir(dir);
        }
        self.disk_swapped_pages = 0;
        self.disk_swapped_bytes = 0;
    }

    /// Clears all cached prefix pages while preserving the configured byte budget and swap directory.
    pub fn clear(&mut self) {
        if let Some(dir) = &self.swap_dir {
            for slot in &mut self.nodes {
                if let Some(node) = slot.as_mut()
                    && let Some(id) = node.disk_swap_id.take()
                {
                    let _ = fs::remove_file(Self::swap_file_path(dir, id));
                }
            }
        }
        self.nodes.clear();
        self.free_list.clear();
        self.nodes.push(Some(RadixNode {
            parent: None,
            edge_key: [0u32; KV_PAGE_TOKENS],
            page: None,
            disk_swap_id: None,
            disk_swap_bytes: 0,
            children: HashMap::new(),
            last_used: 0,
        }));
        self.resident_bytes = 0;
        self.cached_pages = 0;
        self.disk_swapped_pages = 0;
        self.disk_swapped_bytes = 0;
    }

    pub fn stats(&self) -> RadixCacheStats {
        RadixCacheStats {
            cached_pages: self.cached_pages,
            resident_bytes: self.resident_bytes,
            max_budget_bytes: self.max_budget_bytes,
            page_hits: self.page_hits,
            evictions: self.evictions,
            disk_swapped_pages: self.disk_swapped_pages,
            disk_swapped_bytes: self.disk_swapped_bytes,
            disk_swap_reads: self.disk_swap_reads,
            disk_swap_writes: self.disk_swap_writes,
        }
    }

    /// Commits all complete `KV_PAGE_TOKENS`-sized pages of `tokens` from `kv_cache` into the
    /// Radix Prefix Tree, spilling LRU RAM pages to NVMe disk swap (or evicting) if over budget.
    pub fn commit_from_kv(&mut self, tokens: &[u32], kv_cache: &KvCache) -> usize {
        if self.max_budget_bytes == 0 || tokens.len() < KV_PAGE_TOKENS {
            return 0;
        }
        let n_pages = tokens.len() / KV_PAGE_TOKENS;
        let mut cur = 0usize;
        let mut newly_stored = 0usize;

        for p in 0..n_pages {
            let start = p * KV_PAGE_TOKENS;
            let mut key = [0u32; KV_PAGE_TOKENS];
            key.copy_from_slice(&tokens[start..start + KV_PAGE_TOKENS]);

            self.clock = self.clock.saturating_add(1);
            let tick = self.clock;

            let existing_child = self.nodes[cur]
                .as_ref()
                .and_then(|n| n.children.get(&key).copied());

            if let Some(child_id) = existing_child {
                if let Some(child) = self.nodes[child_id].as_mut() {
                    child.last_used = tick;
                }
                cur = child_id;
                continue;
            }

            let Some(page) = kv_cache.export_page(start) else {
                break;
            };
            let page_bytes = page.byte_size();
            if page_bytes > self.max_budget_bytes {
                break;
            }
            self.evict_until_fits(page_bytes, cur);
            if self.resident_bytes.saturating_add(page_bytes) > self.max_budget_bytes {
                break;
            }

            let new_node = RadixNode {
                parent: Some(cur),
                edge_key: key,
                page: Some(page),
                disk_swap_id: None,
                disk_swap_bytes: 0,
                children: HashMap::new(),
                last_used: tick,
            };
            let new_id = if let Some(slot) = self.free_list.pop() {
                self.nodes[slot] = Some(new_node);
                slot
            } else {
                self.nodes.push(Some(new_node));
                self.nodes.len() - 1
            };
            if let Some(parent_node) = self.nodes[cur].as_mut() {
                parent_node.children.insert(key, new_id);
                parent_node.last_used = tick;
            }
            self.resident_bytes = self.resident_bytes.saturating_add(page_bytes);
            self.cached_pages = self.cached_pages.saturating_add(1);
            newly_stored += 1;
            cur = new_id;
        }

        newly_stored
    }

    /// Returns the number of leading tokens in `tokens` that match complete cached pages in the tree
    /// (covering both RAM-resident pages and NVMe disk-swapped pages).
    pub fn match_prefix_len(&self, tokens: &[u32]) -> usize {
        let n_pages = tokens.len() / KV_PAGE_TOKENS;
        let mut cur = 0usize;
        let mut matched_pages = 0usize;
        for p in 0..n_pages {
            let start = p * KV_PAGE_TOKENS;
            let mut key = [0u32; KV_PAGE_TOKENS];
            key.copy_from_slice(&tokens[start..start + KV_PAGE_TOKENS]);
            let Some(child_id) = self.nodes[cur]
                .as_ref()
                .and_then(|n| n.children.get(&key).copied())
            else {
                break;
            };
            if self.nodes[child_id]
                .as_ref()
                .is_none_or(|n| n.page.is_none() && n.disk_swap_id.is_none())
            {
                break;
            }
            cur = child_id;
            matched_pages += 1;
        }
        matched_pages * KV_PAGE_TOKENS
    }

    /// Restores up to `max_tokens` (floored to `KV_PAGE_TOKENS`) matching prefix tokens from the
    /// Radix Tree (or transparent NVMe Prefix Disk Swap) directly into `kv_cache`.
    pub fn restore_prefix_into_kv(
        &mut self,
        tokens: &[u32],
        max_tokens: usize,
        kv_cache: &mut KvCache,
    ) -> usize {
        let limit_pages = tokens.len().min(max_tokens) / KV_PAGE_TOKENS;
        if limit_pages == 0 {
            return 0;
        }

        // First walk to collect matching node IDs.
        let mut path_ids = Vec::with_capacity(limit_pages);
        let mut cur = 0usize;
        for p in 0..limit_pages {
            let start = p * KV_PAGE_TOKENS;
            let mut key = [0u32; KV_PAGE_TOKENS];
            key.copy_from_slice(&tokens[start..start + KV_PAGE_TOKENS]);
            let Some(child_id) = self.nodes[cur]
                .as_ref()
                .and_then(|n| n.children.get(&key).copied())
            else {
                break;
            };
            path_ids.push(child_id);
            cur = child_id;
        }
        if path_ids.is_empty() {
            return 0;
        }

        kv_cache.clear();
        let mut restored_pages = 0usize;
        for (p, &nid) in path_ids.iter().enumerate() {
            self.clock = self.clock.saturating_add(1);
            let tick = self.clock;
            let swap_id = match self.nodes[nid].as_mut() {
                Some(node) => {
                    if let Some(page) = node.page.as_ref() {
                        if !kv_cache.import_page(p * KV_PAGE_TOKENS, page) {
                            break;
                        }
                        node.last_used = tick;
                        restored_pages += 1;
                        self.page_hits = self.page_hits.saturating_add(1);
                        continue;
                    }
                    node.disk_swap_id
                }
                None => break,
            };
            let Some(id) = swap_id else {
                break;
            };
            let Some(dir) = &self.swap_dir else {
                break;
            };
            let Ok(page) = read_swap_page_file(&Self::swap_file_path(dir, id)) else {
                break;
            };
            if !kv_cache.import_page(p * KV_PAGE_TOKENS, &page) {
                break;
            }
            if let Some(node) = self.nodes[nid].as_mut() {
                node.last_used = tick;
            }
            restored_pages += 1;
            self.page_hits = self.page_hits.saturating_add(1);
            self.disk_swap_reads = self.disk_swap_reads.saturating_add(1);
        }
        restored_pages * KV_PAGE_TOKENS
    }

    fn evict_disk_swap_until_fits(&mut self, incoming_disk_bytes: usize) {
        while self.disk_swapped_bytes.saturating_add(incoming_disk_bytes) > self.max_disk_bytes {
            let mut victim: Option<(usize, u64)> = None;
            for (id, slot) in self.nodes.iter().enumerate().skip(1) {
                let Some(node) = slot.as_ref() else {
                    continue;
                };
                if node.disk_swap_id.is_none() || !node.children.is_empty() {
                    continue;
                }
                if victim.is_none_or(|(_, ts)| node.last_used < ts) {
                    victim = Some((id, node.last_used));
                }
            }
            let Some((vid, _)) = victim else {
                break;
            };
            if let Some(mut removed) = self.nodes[vid].take() {
                if let Some(pid) = removed.parent
                    && let Some(parent) = self.nodes[pid].as_mut()
                {
                    parent.children.remove(&removed.edge_key);
                }
                if let Some(swap_id) = removed.disk_swap_id.take() {
                    if let Some(dir) = &self.swap_dir {
                        let _ = fs::remove_file(Self::swap_file_path(dir, swap_id));
                    }
                    self.disk_swapped_bytes =
                        self.disk_swapped_bytes.saturating_sub(removed.disk_swap_bytes);
                    self.disk_swapped_pages = self.disk_swapped_pages.saturating_sub(1);
                    self.cached_pages = self.cached_pages.saturating_sub(1);
                }
                self.free_list.push(vid);
            }
        }
    }

    fn evict_until_fits(&mut self, incoming_bytes: usize, protected_ancestor: usize) {
        while self.resident_bytes.saturating_add(incoming_bytes) > self.max_budget_bytes {
            // 1. Prefer spilling LRU RAM page to NVMe Prefix Disk Swap (preserving radix tree branch).
            if self.swap_dir.is_some() && self.max_disk_bytes > 0 {
                let mut spill_victim: Option<(usize, u64)> = None;
                for (id, slot) in self.nodes.iter().enumerate().skip(1) {
                    let Some(node) = slot.as_ref() else {
                        continue;
                    };
                    if id == protected_ancestor || node.page.is_none() {
                        continue;
                    }
                    if spill_victim.is_none_or(|(_, ts)| node.last_used < ts) {
                        spill_victim = Some((id, node.last_used));
                    }
                }
                if let Some((sid, _)) = spill_victim {
                    let page_bytes = self.nodes[sid]
                        .as_ref()
                        .and_then(|n| n.page.as_ref())
                        .map_or(0, KvPage::byte_size);
                    if page_bytes <= self.max_disk_bytes {
                        self.evict_disk_swap_until_fits(page_bytes);
                        if self.disk_swapped_bytes.saturating_add(page_bytes)
                            <= self.max_disk_bytes
                        {
                            let swap_id = self.next_swap_id;
                            self.next_swap_id = self.next_swap_id.saturating_add(1);
                            let wrote = if let (Some(dir), Some(page)) = (
                                self.swap_dir.as_ref(),
                                self.nodes[sid].as_ref().and_then(|n| n.page.as_ref()),
                            ) {
                                write_swap_page_file(&Self::swap_file_path(dir, swap_id), page)
                                    .is_ok()
                            } else {
                                false
                            };
                            if wrote {
                                if let Some(node) = self.nodes[sid].as_mut() {
                                    node.page = None;
                                    node.disk_swap_id = Some(swap_id);
                                    node.disk_swap_bytes = page_bytes;
                                }
                                self.resident_bytes = self.resident_bytes.saturating_sub(page_bytes);
                                self.disk_swapped_pages =
                                    self.disk_swapped_pages.saturating_add(1);
                                self.disk_swapped_bytes =
                                    self.disk_swapped_bytes.saturating_add(page_bytes);
                                self.disk_swap_writes = self.disk_swap_writes.saturating_add(1);
                                self.evictions = self.evictions.saturating_add(1);
                                continue;
                            }
                        }
                    }
                }
            }

            // 2. Hard-evict LRU RAM-resident leaf node when disk swap is disabled/full.
            let mut victim: Option<(usize, u64)> = None;
            for (id, slot) in self.nodes.iter().enumerate().skip(1) {
                let Some(node) = slot.as_ref() else {
                    continue;
                };
                if id == protected_ancestor || !node.children.is_empty() || node.page.is_none() {
                    continue;
                }
                if victim.is_none_or(|(_, ts)| node.last_used < ts) {
                    victim = Some((id, node.last_used));
                }
            }
            let Some((vid, _)) = victim else {
                break;
            };
            if let Some(removed) = self.nodes[vid].take() {
                if let Some(pid) = removed.parent
                    && let Some(parent) = self.nodes[pid].as_mut()
                {
                    parent.children.remove(&removed.edge_key);
                }
                if let Some(page) = removed.page {
                    self.resident_bytes = self.resident_bytes.saturating_sub(page.byte_size());
                    self.cached_pages = self.cached_pages.saturating_sub(1);
                    self.evictions = self.evictions.saturating_add(1);
                }
                self.free_list.push(vid);
            }
        }
    }
}

fn write_swap_page_file(path: &Path, page: &KvPage) -> std::io::Result<()> {
    let mut buf = Vec::with_capacity(8 + 16 + page.k_bytes.len() + page.v_bytes.len() + 8);
    buf.extend_from_slice(b"CKVP0001");
    buf.extend_from_slice(&(page.n_layers as u32).to_le_bytes());
    buf.extend_from_slice(&(page.pos_stride_bytes as u32).to_le_bytes());
    buf.extend_from_slice(&(page.k_bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(&page.k_bytes);
    buf.extend_from_slice(&page.v_bytes);
    let sum = fnv1a_64(&buf);
    buf.extend_from_slice(&sum.to_le_bytes());
    fs::write(path, &buf)
}

fn read_swap_page_file(path: &Path) -> Result<KvPage> {
    let bytes = fs::read(path)
        .map_err(|_| ComputeError::InvalidConfig("failed to read Radix KV disk swap page"))?;
    const HDR: usize = 8 + 4 + 4 + 8;
    if bytes.len() < HDR + 8 || &bytes[0..8] != b"CKVP0001" {
        return Err(ComputeError::InvalidConfig("corrupt Radix KV swap header"));
    }
    let body = &bytes[..bytes.len() - 8];
    let stored = u64::from_le_bytes(
        bytes[bytes.len() - 8..]
            .try_into()
            .map_err(|_| ComputeError::InvalidConfig("swap checksum slice error"))?,
    );
    if fnv1a_64(body) != stored {
        return Err(ComputeError::InvalidConfig(
            "Radix KV disk swap page checksum mismatch",
        ));
    }
    let n_layers = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let pos_stride_bytes =
        u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let k_len = u64::from_le_bytes([
        bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
    ]) as usize;
    if HDR + k_len * 2 + 8 != bytes.len() {
        return Err(ComputeError::InvalidConfig(
            "Radix KV disk swap payload size mismatch",
        ));
    }
    let k_bytes = bytes[HDR..HDR + k_len].to_vec();
    let v_bytes = bytes[HDR + k_len..HDR + k_len * 2].to_vec();
    Ok(KvPage {
        k_bytes,
        v_bytes,
        n_layers,
        pos_stride_bytes,
    })
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_0_kv_cache_achieves_7x_compression_and_matches_f32_attention() {
        let cfg_f32 = KvCacheConfig {
            n_layers: 1,
            n_kv_heads: 2,
            head_dim: 64,
            max_seq_len: 32,
            precision: KvCachePrecision::F32,
        };
        let cfg_q4 = KvCacheConfig {
            precision: KvCachePrecision::Q4_0,
            ..cfg_f32
        };
        let mut kv_f32 = KvCache::new(cfg_f32).unwrap();
        let mut kv_q4 = KvCache::new(cfg_q4).unwrap();

        assert!(
            kv_f32.memory_bytes() / kv_q4.memory_bytes() >= 7,
            "expected >=7x compression for Q4_0 KV-cache vs F32 ({} vs {})",
            kv_f32.memory_bytes(),
            kv_q4.memory_bytes()
        );

        let kv_dim = 2 * 64;
        for pos in 0..16 {
            let k: Vec<f32> = (0..kv_dim)
                .map(|i| (((pos * 13 + i) as f32) * 0.17).sin() * 0.8)
                .collect();
            let v: Vec<f32> = (0..kv_dim)
                .map(|i| (((pos * 17 + i) as f32) * 0.13).cos() * 0.8)
                .collect();
            kv_f32.append(0, pos, &k, &v).unwrap();
            kv_q4.append(0, pos, &k, &v).unwrap();
        }
        let q: Vec<f32> = (0..4 * 64).map(|i| ((i as f32) * 0.11).sin()).collect();
        let mut out_f32 = vec![0.0f32; 4 * 64];
        let mut out_q4 = vec![0.0f32; 4 * 64];
        kv_f32
            .compute_flash_attention_gqa(0, 15, &q, 4, None, None, 1, &mut out_f32)
            .unwrap();
        kv_q4
            .compute_flash_attention_gqa(0, 15, &q, 4, None, None, 1, &mut out_q4)
            .unwrap();

        let mse: f32 = out_f32
            .iter()
            .zip(out_q4.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / out_f32.len() as f32;
        assert!(mse < 0.02, "Q4_0 KV attention MSE too high: {mse}");
    }

    #[test]
    fn radix_prefix_kv_tree_shares_multi_session_pages_and_enforces_lru_budget() {
        let cfg = KvCacheConfig {
            n_layers: 2,
            n_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 64,
            precision: KvCachePrecision::F16,
        };
        let mut kv = KvCache::new(cfg).unwrap();
        let kv_dim = 2 * 32;

        // Shared 16-token system prompt + Branch A (16 tokens) -> total 32 tokens (2 pages).
        let sys: Vec<u32> = (100..116).collect();
        let mut session_a = sys.clone();
        session_a.extend(200..216);
        let mut session_b = sys.clone();
        session_b.extend(300..316);

        for pos in 0..32 {
            let k = vec![(pos as f32 + 1.0) * 0.05; kv_dim];
            let v = vec![(pos as f32 + 1.0) * 0.03; kv_dim];
            kv.append(0, pos, &k, &v).unwrap();
            kv.append(1, pos, &k, &v).unwrap();
        }
        let expected_a_k0 = kv.layer_k_bytes(0, 32).unwrap().to_vec();

        // Commit Session A into Radix Tree.
        let page_bytes = kv.export_page(0).unwrap().byte_size();
        let mut radix = RadixPrefixKvCache::new(page_bytes * 3); // Fits 3 pages (sys + A + B)
        assert_eq!(radix.commit_from_kv(&session_a, &kv), 2);
        assert_eq!(radix.match_prefix_len(&session_b), 16);

        // Switch to Session B: restore shared 16-token system prefix, append B's 16 tokens, commit B.
        kv.clear();
        assert_eq!(radix.restore_prefix_into_kv(&session_b, 32, &mut kv), 16);
        for pos in 16..32 {
            let k = vec![(pos as f32 + 50.0) * 0.01; kv_dim];
            let v = vec![(pos as f32 + 50.0) * 0.02; kv_dim];
            kv.append(0, pos, &k, &v).unwrap();
            kv.append(1, pos, &k, &v).unwrap();
        }
        assert_eq!(radix.commit_from_kv(&session_b, &kv), 1); // Only B's tail page is new!
        assert_eq!(radix.stats().cached_pages, 3);

        // Switch BACK to Session A -> restores all 32 tokens bit-for-bit!
        kv.clear();
        assert_eq!(radix.restore_prefix_into_kv(&session_a, 32, &mut kv), 32);
        assert_eq!(kv.layer_k_bytes(0, 32).unwrap(), expected_a_k0.as_slice());

        // Trigger LRU eviction by committing Session C (3rd branch, budget only fits 3 pages).
        let mut session_c = sys;
        session_c.extend(400..416);
        assert_eq!(radix.commit_from_kv(&session_c, &kv), 1);
        assert!(radix.stats().evictions >= 1);
        assert!(radix.stats().resident_bytes <= page_bytes * 3);
    }

    #[test]
    fn streaming_llm_kv_shift_preserves_sinks_and_exact_rope_phases() {
        use crate::ops::apply_rope_yarn_inplace;

        for (prec, tol) in [
            (KvCachePrecision::F32, 1e-4f32),
            (KvCachePrecision::F16, 1e-2f32),
            (KvCachePrecision::Q8_0, 3e-2f32),
            (KvCachePrecision::Q4_0, 0.25f32),
        ] {
            let cfg = KvCacheConfig {
                n_layers: 2,
                n_kv_heads: 2,
                head_dim: 32,
                max_seq_len: 16,
                precision: prec,
            };
            let mut kv_shifted = KvCache::new(cfg).unwrap();
            let mut kv_ref = KvCache::new(cfg).unwrap();
            let rope_params = KvShiftRopeParams {
                rope_dim: 32,
                freq_base: 10_000.0,
                scaling: RopeScalingCfg::linear(1.0),
                style: RopeStyle::NeoX,
            };
            let kv_dim = cfg.n_kv_heads * cfg.head_dim;

            // Populate 16 tokens in `kv_shifted`; keep sinks = 4, discard = 6 -> new_seq_len = 10.
            let keep_sinks = 4usize;
            let discard = 6usize;
            for pos in 0..16 {
                let base_k: Vec<f32> = (0..kv_dim)
                    .map(|i| (((pos * 13 + i * 7) % 29) as f32 - 14.0) * 0.05)
                    .collect();
                let v: Vec<f32> = (0..kv_dim)
                    .map(|i| (((pos * 11 + i * 5) % 23) as f32 - 11.0) * 0.04)
                    .collect();

                let mut k_rot = base_k.clone();
                apply_rope_yarn_inplace(
                    &mut k_rot,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    rope_params.rope_dim,
                    pos,
                    rope_params.freq_base,
                    rope_params.scaling,
                    rope_params.style,
                )
                .unwrap();
                for l in 0..cfg.n_layers {
                    kv_shifted.append(l, pos, &k_rot, &v).unwrap();
                }

                // Reference cache receives sinks at 0..4 and tail tokens freshly rotated at 4..10.
                if pos < keep_sinks {
                    for l in 0..cfg.n_layers {
                        kv_ref.append(l, pos, &k_rot, &v).unwrap();
                    }
                } else if pos >= keep_sinks + discard {
                    let new_pos = pos - discard;
                    let mut k_new = base_k;
                    apply_rope_yarn_inplace(
                        &mut k_new,
                        cfg.n_kv_heads,
                        cfg.head_dim,
                        rope_params.rope_dim,
                        new_pos,
                        rope_params.freq_base,
                        rope_params.scaling,
                        rope_params.style,
                    )
                    .unwrap();
                    for l in 0..cfg.n_layers {
                        kv_ref.append(l, new_pos, &k_new, &v).unwrap();
                    }
                }
            }

            let new_len = kv_shifted
                .shift_context_with_sinks(keep_sinks, discard, Some(rope_params))
                .unwrap();
            assert_eq!(new_len, 10);
            assert_eq!(kv_shifted.seq_len(), 10);

            // Sinks (0..4) and all Values (0..10) must be bit-identical!
            assert_eq!(
                kv_shifted.layer_v_bytes(0, 10).unwrap(),
                kv_ref.layer_v_bytes(0, 10).unwrap()
            );
            assert_eq!(
                kv_shifted.layer_k_bytes(0, keep_sinks).unwrap(),
                kv_ref.layer_k_bytes(0, keep_sinks).unwrap()
            );

            // Attention output at pos=9 must match fresh reference cache within quantization tolerance!
            let q: Vec<f32> = (0..2 * 32).map(|i| ((i % 17) as f32 - 8.0) * 0.08).collect();
            let mut out_shifted = vec![0.0f32; q.len()];
            let mut out_ref = vec![0.0f32; q.len()];
            kv_shifted
                .compute_flash_attention_gqa(0, 9, &q, 2, None, None, 1, &mut out_shifted)
                .unwrap();
            kv_ref
                .compute_flash_attention_gqa(0, 9, &q, 2, None, None, 1, &mut out_ref)
                .unwrap();
            for (&a, &b) in out_shifted.iter().zip(out_ref.iter()) {
                assert!(
                    (a - b).abs() < tol,
                    "StreamingLLM KV shift mismatch for {prec:?}: shifted={a}, ref={b}, tol={tol}"
                );
            }
        }
    }

    #[test]
    fn fp8_and_turboquant_kv_compression_and_outlier_fidelity() {
        // Verify WHT orthonormality & involution first.
        let a: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.37).sin()).collect();
        let b: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.53).cos()).collect();
        let mut ha: [f32; 32] = a.clone().try_into().unwrap();
        let mut hb: [f32; 32] = b.clone().try_into().unwrap();
        fwht_block32_inplace(&mut ha);
        fwht_block32_inplace(&mut hb);
        let dot_ab: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let dot_hahb: f32 = ha.iter().zip(hb.iter()).map(|(x, y)| x * y).sum();
        assert!(
            (dot_ab - dot_hahb).abs() < 1e-4,
            "WHT dot mismatch: {dot_ab} vs {dot_hahb}"
        );
        fwht_block32_inplace(&mut ha);
        for (orig, round) in a.iter().zip(ha.iter()) {
            assert!((orig - round).abs() < 1e-4);
        }

        // Verify TurboQuant dramatically beats raw Q4_0 on realistic varied KV vectors with channel outliers.
        let mut outlier_k: Vec<f32> = (0..64)
            .map(|i| (((i * 7 + 3) % 11) as f32 - 5.0) * 0.3)
            .collect();
        outlier_k[3] = 28.0;
        outlier_k[41] = -24.0;
        let mut q4_bytes = vec![0u8; kv_head_byte_size(KvCachePrecision::Q4_0, 64).unwrap()];
        let mut tq_bytes = vec![0u8; kv_head_byte_size(KvCachePrecision::TurboQuant, 64).unwrap()];
        encode_head(KvCachePrecision::Q4_0, &outlier_k, &mut q4_bytes).unwrap();
        encode_head(KvCachePrecision::TurboQuant, &outlier_k, &mut tq_bytes).unwrap();
        let mut q4_dec = vec![0.0f32; 64];
        let mut tq_dec = vec![0.0f32; 64];
        decode_head(KvCachePrecision::Q4_0, &q4_bytes, &mut q4_dec);
        decode_head(KvCachePrecision::TurboQuant, &tq_bytes, &mut tq_dec);
        let mse_q4: f32 = outlier_k
            .iter()
            .zip(q4_dec.iter())
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f32>()
            / 64.0;
        let mse_tq: f32 = outlier_k
            .iter()
            .zip(tq_dec.iter())
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f32>()
            / 64.0;
        assert!(
            mse_tq < mse_q4,
            "TurboQuant outlier MSE ({mse_tq}) should beat raw Q4_0 ({mse_q4})"
        );

        // Full FlashAttention + .ckv round-trip for both Fp8 and TurboQuant.
        let cfg_f32 = KvCacheConfig {
            n_layers: 1,
            n_kv_heads: 2,
            head_dim: 64,
            max_seq_len: 32,
            precision: KvCachePrecision::F32,
        };
        let mut kv_f32 = KvCache::new(cfg_f32).unwrap();
        let mut kv_fp8 = KvCache::new(KvCacheConfig {
            precision: KvCachePrecision::Fp8,
            ..cfg_f32
        })
        .unwrap();
        let mut kv_tq = KvCache::new(KvCacheConfig {
            precision: KvCachePrecision::TurboQuant,
            ..cfg_f32
        })
        .unwrap();
        assert_eq!(kv_f32.memory_bytes() / kv_fp8.memory_bytes(), 4);
        assert!(kv_f32.memory_bytes() / kv_tq.memory_bytes() >= 7);

        let kv_dim = 2 * 64;
        let tokens: Vec<u32> = (0..16).collect();
        for pos in 0..16 {
            let k: Vec<f32> = (0..kv_dim)
                .map(|i| (((pos * 13 + i) as f32) * 0.17).sin() * 1.2)
                .collect();
            let v: Vec<f32> = (0..kv_dim)
                .map(|i| (((pos * 17 + i) as f32) * 0.13).cos() * 1.2)
                .collect();
            kv_f32.append(0, pos, &k, &v).unwrap();
            kv_fp8.append(0, pos, &k, &v).unwrap();
            kv_tq.append(0, pos, &k, &v).unwrap();
        }
        let q: Vec<f32> = (0..4 * 64).map(|i| ((i as f32) * 0.11).sin()).collect();
        let mut out_f32 = vec![0.0f32; 4 * 64];
        let mut out_fp8 = vec![0.0f32; 4 * 64];
        let mut out_tq = vec![0.0f32; 4 * 64];
        kv_f32
            .compute_flash_attention_gqa(0, 15, &q, 4, None, None, 1, &mut out_f32)
            .unwrap();
        kv_fp8
            .compute_flash_attention_gqa(0, 15, &q, 4, None, None, 1, &mut out_fp8)
            .unwrap();
        kv_tq
            .compute_flash_attention_gqa(0, 15, &q, 4, None, None, 1, &mut out_tq)
            .unwrap();

        let mse_attn_fp8: f32 = out_f32
            .iter()
            .zip(out_fp8.iter())
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f32>()
            / out_f32.len() as f32;
        let mse_attn_tq: f32 = out_f32
            .iter()
            .zip(out_tq.iter())
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f32>()
            / out_f32.len() as f32;
        assert!(mse_attn_fp8 < 0.005, "Fp8 attention MSE too high: {mse_attn_fp8}");
        assert!(
            mse_attn_tq < 0.02,
            "TurboQuant attention MSE too high: {mse_attn_tq}"
        );

        let snap = kv_tq.to_ckv_snapshot(&tokens, 0xCAFE_1234).unwrap();
        let mut kv_tq_restored = KvCache::new(KvCacheConfig {
            precision: KvCachePrecision::TurboQuant,
            ..cfg_f32
        })
        .unwrap();
        let restored_toks = kv_tq_restored.load_ckv_snapshot(&snap, 0xCAFE_1234).unwrap();
        assert_eq!(restored_toks, tokens);
    }

    #[test]
    fn radix_prefix_kv_cache_spills_to_disk_swap_and_restores_across_sessions() {
        let cfg = KvCacheConfig {
            n_layers: 2,
            n_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 64,
            precision: KvCachePrecision::TurboQuant,
        };
        let mut kv = KvCache::new(cfg).unwrap();
        let kv_dim = 2 * 32;
        for pos in 0..48 {
            let k: Vec<f32> = (0..kv_dim).map(|i| ((pos + i) as f32) * 0.03).collect();
            let v: Vec<f32> = (0..kv_dim).map(|i| ((pos * 2 + i) as f32) * 0.02).collect();
            kv.append(0, pos, &k, &v).unwrap();
            kv.append(1, pos, &k, &v).unwrap();
        }
        let page_bytes = kv.export_page(0).unwrap().byte_size();
        let swap_dir = std::env::temp_dir().join(format!(
            "cipanion_radix_swap_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&swap_dir);

        // RAM budget fits only 1 page (sys), so storing 48 tokens (3 pages) forces disk swap!
        let mut radix =
            RadixPrefixKvCache::new_with_disk_swap(page_bytes * 2, swap_dir.clone(), page_bytes * 8);
        let sess_a: Vec<u32> = (1000..1048).collect();
        let expected_k0 = kv.layer_k_bytes(0, 48).unwrap().to_vec();
        assert_eq!(radix.commit_from_kv(&sess_a, &kv), 3);
        let st = radix.stats();
        assert!(st.resident_bytes <= page_bytes * 2);
        assert!(st.disk_swapped_pages >= 1);
        assert!(st.disk_swap_writes >= 1);
        assert_eq!(radix.match_prefix_len(&sess_a), 48);

        kv.clear();
        assert_eq!(radix.restore_prefix_into_kv(&sess_a, 48, &mut kv), 48);
        assert_eq!(kv.layer_k_bytes(0, 48).unwrap(), expected_k0.as_slice());
        assert!(radix.stats().disk_swap_reads >= 1);

        drop(radix);
        assert!(!swap_dir.exists(), "Drop should remove session swap directory");
    }
}
