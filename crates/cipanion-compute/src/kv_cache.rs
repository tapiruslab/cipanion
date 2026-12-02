//! Multi-precision Grouped-Query Attention (GQA) KV-Cache (`F32`, `F16`, `Q8_0`, `Q4_0`)
//! with Online-Softmax Tiled FlashAttention (`Bc = 64`, $O(1)$ scratch memory per head),
//! fixed-size **Paged KV-Cache Blocks** (`KV_PAGE_TOKENS = 16`), and an SGLang-style
//! **Radix Prefix KV-Cache Tree** (`RadixPrefixKvCache`) with LRU leaf eviction.

use std::collections::HashMap;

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
    /// GGML `Q8_0` block quantization (34 bytes per 32 elements, ~3.76x memory savings).
    Q8_0,
    /// GGML `Q4_0` 4-bit block quantization (18 bytes per 32 elements, ~7.11x memory savings vs F32).
    Q4_0,
}

impl KvCachePrecision {
    #[inline]
    pub const fn ggml_type(self) -> GgmlType {
        match self {
            Self::F32 => GgmlType::F32,
            Self::F16 => GgmlType::F16,
            Self::Q8_0 => GgmlType::Q8_0,
            Self::Q4_0 => GgmlType::Q4_0,
        }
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

        let head_stride_bytes = row_byte_size(cfg.precision.ggml_type(), cfg.head_dim)?;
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

        let ty = self.cfg.precision.ggml_type();
        let k_stride = row_byte_size(ty, k_head_dim)?;
        let v_stride = row_byte_size(ty, v_head_dim)?;
        let attend_len = pos + 1;
        let start_t = match sliding_window {
            Some(w) if w > 0 => pos.saturating_sub(w - 1),
            _ => 0,
        };
        let active_len = attend_len - start_t;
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

        out_head.fill(0.0);
        let mut m_i = f32::NEG_INFINITY;
        let mut l_i = 0.0f32;

        let mut tile_start = start_t;
        while tile_start < attend_len {
            let tile_end = (tile_start + FLASH_ATTN_TILE_KV).min(attend_len);
            let tile_len = tile_end - tile_start;
            let scores = &mut tile_scores[..tile_len];

            for (j, score) in scores.iter_mut().enumerate() {
                let t = tile_start + j;
                let off = self.head_offset(layer_idx, t, kv_h);
                let k_bytes = &self.k_data[off..off + k_stride];
                let dot = match self.cfg.precision {
                    KvCachePrecision::F32 => dot_f32_le_bytes(k_bytes, q_head),
                    KvCachePrecision::F16 | KvCachePrecision::Q8_0 | KvCachePrecision::Q4_0 => {
                        vec_dot_row_unchecked(k_bytes, ty, q_head)
                    }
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
                let t = tile_start + j;
                let off = self.head_offset(layer_idx, t, kv_h);
                let v_bytes = &self.v_data[off..off + v_stride];
                accumulate_weighted_head(self.cfg.precision, v_bytes, p, out_head);
            }

            l_i += tile_sum;
            m_i = m_new;
            tile_start = tile_end;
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
                    KvCachePrecision::F32 => dot_f32_le_bytes(k_bytes, q_head),
                    KvCachePrecision::F16 | KvCachePrecision::Q8_0 | KvCachePrecision::Q4_0 => {
                        vec_dot_row_unchecked(k_bytes, ty, q_head)
                    }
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

        let ty = self.cfg.precision.ggml_type();
        let k_stride = row_byte_size(ty, k_head_dim)?;
        let v_stride = row_byte_size(ty, v_head_dim)?;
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
        if layer_idx >= self.cfg.n_layers || total_len == 0 || total_len > self.cfg.max_seq_len {
            return Err(ComputeError::InvalidConfig(
                "invalid layer or total_len for bidirectional attention",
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
                context: "KvCache::compute_bidirectional_attention_gqa",
                expected: q_len,
                actual: if q.len() != q_len { q.len() } else { out.len() },
            });
        }
        let ty = self.cfg.precision.ggml_type();
        let stride = row_byte_size(ty, head_dim)?;
        let (start_t, end_t) = match sliding_window {
            Some(w) if w > 0 => {
                let half = w / 2;
                (pos.saturating_sub(half), (pos + half + 1).min(total_len))
            }
            _ => (0, total_len),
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
        KvCachePrecision::Q8_0 => {
            quantize_f32_to_q8_0(src, dst)?;
        }
        KvCachePrecision::Q4_0 => {
            quantize_f32_to_q4_0(src, dst)?;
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
        KvCachePrecision::Q8_0 => {
            for (blk, out_blk) in v_bytes.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
                let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * weight;
                let qs = &blk[2..34];
                for j in 0..32 {
                    out_blk[j] += (qs[j] as i8) as f32 * scale;
                }
            }
        }
        KvCachePrecision::Q4_0 => {
            // GGML Q4_0 layout: 2-byte F16 scale + 16 packed nibble bytes (lo -> 0..16, hi -> 16..32).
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
// Paged KV-Cache Block & SGLang-Style Radix Prefix KV-Cache Tree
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
}

struct RadixNode {
    parent: Option<usize>,
    edge_key: [u32; KV_PAGE_TOKENS],
    page: Option<KvPage>,
    children: HashMap<[u32; KV_PAGE_TOKENS], usize>,
    last_used: u64,
}

/// **SGLang-style Radix Prefix KV-Cache Tree** backed by fixed-size 16-token [`KvPage`] blocks
/// with strict LRU leaf eviction under a configurable memory budget.
///
/// Enables instant multi-session / multi-project KV prefix sharing: switching between chats or
/// Studio projects that share system prompts or RAG context restores exact KV pages in microseconds
/// without re-running prefill GEMMs.
pub struct RadixPrefixKvCache {
    nodes: Vec<Option<RadixNode>>,
    free_list: Vec<usize>,
    max_budget_bytes: usize,
    resident_bytes: usize,
    cached_pages: usize,
    clock: u64,
    page_hits: u64,
    evictions: u64,
}

impl RadixPrefixKvCache {
    /// Creates an empty Radix Prefix KV-Cache Tree bounded to `max_budget_bytes`.
    pub fn new(max_budget_bytes: usize) -> Self {
        let root = RadixNode {
            parent: None,
            edge_key: [0u32; KV_PAGE_TOKENS],
            page: None,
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
        }
    }

    /// Clears all cached prefix pages while preserving the configured byte budget.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.free_list.clear();
        self.nodes.push(Some(RadixNode {
            parent: None,
            edge_key: [0u32; KV_PAGE_TOKENS],
            page: None,
            children: HashMap::new(),
            last_used: 0,
        }));
        self.resident_bytes = 0;
        self.cached_pages = 0;
    }

    pub fn stats(&self) -> RadixCacheStats {
        RadixCacheStats {
            cached_pages: self.cached_pages,
            resident_bytes: self.resident_bytes,
            max_budget_bytes: self.max_budget_bytes,
            page_hits: self.page_hits,
            evictions: self.evictions,
        }
    }

    /// Commits all complete `KV_PAGE_TOKENS`-sized pages of `tokens` from `kv_cache` into the
    /// Radix Prefix Tree, evicting least-recently-used leaf pages if the byte budget is exceeded.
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

    /// Returns the number of leading tokens in `tokens` that match complete cached pages in the tree.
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
                .is_none_or(|n| n.page.is_none())
            {
                break;
            }
            cur = child_id;
            matched_pages += 1;
        }
        matched_pages * KV_PAGE_TOKENS
    }

    /// Restores up to `max_tokens` (floored to `KV_PAGE_TOKENS`) matching prefix tokens from the
    /// Radix Tree directly into `kv_cache`, returning the exact number of restored tokens.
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
            let Some(node) = self.nodes[nid].as_mut() else {
                break;
            };
            let Some(page) = node.page.as_ref() else {
                break;
            };
            if !kv_cache.import_page(p * KV_PAGE_TOKENS, page) {
                break;
            }
            node.last_used = tick;
            restored_pages += 1;
            self.page_hits = self.page_hits.saturating_add(1);
        }
        restored_pages * KV_PAGE_TOKENS
    }

    fn evict_until_fits(&mut self, incoming_bytes: usize, protected_ancestor: usize) {
        while self.resident_bytes.saturating_add(incoming_bytes) > self.max_budget_bytes {
            // Find the least-recently-used leaf node (excluding root `0` and `protected_ancestor`).
            let mut victim: Option<(usize, u64)> = None;
            for (id, slot) in self.nodes.iter().enumerate().skip(1) {
                let Some(node) = slot.as_ref() else {
                    continue;
                };
                if id == protected_ancestor || !node.children.is_empty() {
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
}
