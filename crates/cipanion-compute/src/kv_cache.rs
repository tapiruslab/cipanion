//! Multi-precision Grouped-Query Attention (GQA) KV-Cache (`F32`, `F16`, `Q8_0`)
//! with Online-Softmax Tiled FlashAttention (`Bc = 64`, $O(1)$ scratch memory per head).

use cipanion_core::GgmlType;

use crate::error::{ComputeError, Result};
use crate::float16::{f16_to_f32, f32_to_f16};
use crate::ops::softcap_logits_inplace;
use crate::quant::{dot_f32, quantize_f32_to_q8_0, row_byte_size, vec_dot_row_unchecked};

/// KV block size (`Bc`) for CPU L1-resident Online-Softmax Tiled FlashAttention.
pub const FLASH_ATTN_TILE_KV: usize = 64;

/// Storage precision for cached Key and Value vectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCachePrecision {
    /// Full 32-bit float (4 bytes/element).
    F32,
    /// IEEE 754 half precision (2 bytes/element, 2x memory savings).
    F16,
    /// GGML `Q8_0` block quantization (34 bytes per 32 elements, ~3.76x memory savings).
    Q8_0,
}

impl KvCachePrecision {
    #[inline]
    pub const fn ggml_type(self) -> GgmlType {
        match self {
            Self::F32 => GgmlType::F32,
            Self::F16 => GgmlType::F16,
            Self::Q8_0 => GgmlType::Q8_0,
        }
    }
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
                    KvCachePrecision::F16 | KvCachePrecision::Q8_0 => {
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
                    KvCachePrecision::F16 | KvCachePrecision::Q8_0 => {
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
    }
    Ok(())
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
    }
}
