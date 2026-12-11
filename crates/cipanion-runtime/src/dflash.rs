//! Native Auxiliary Speculative Drafter (`DFlash`, `EAGLE`, `EAGLE-2/3`, `Medusa`).
//!
//! Loads lightweight auxiliary draft-head `.gguf` files (typically 3–8 shallow Transformer blocks
//! without `token_embd.weight` or `output.weight`), reuses the target model's resident token
//! embedding table and LM head, and proposes `K` draft candidate tokens per step for lossless
//! batched speculative verification.

use std::path::Path;

use cipanion_compute::{
    ComputeEngine, ForwardLayerContext, GgmlType, KvCache, KvCacheConfig, KvCachePrecision,
    TransformerScratch, dequantize_row, forward_layer_ex, rms_norm, row_byte_size,
};
use cipanion_core::{
    GgufIndex, ModelArchMeta, ModelLayout, ParseOptions, is_auxiliary_draft_arch,
};
use cipanion_io_streamer::{GgufFileReader, LayerPrefetcher, PrefetchConfig};

use crate::error::{Result, RuntimeError};
use crate::tokenizer::Tokenizer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FcInputKind {
    /// No `fc` projection tensor in draft GGUF; blends target hidden + token embedding directly.
    DirectBlend,
    /// `fc` takes target hidden state `[target_hidden]` -> `[draft_hidden]`.
    HiddenOnly,
    /// `fc` takes concatenated `[embd, hidden]` `[2 * target_hidden]` -> `[draft_hidden]`.
    ConcatEmbdHidden,
}

pub(crate) struct DFlashDraftEngine {
    model_id: String,
    index: GgufIndex,
    layout: ModelLayout,
    prefetcher: LayerPrefetcher,
    kv_cache: KvCache,
    scratch: TransformerScratch,
    draft_hidden_dim: usize,
    fc_kind: FcInputKind,
    fc_bytes: Vec<u8>,
    fc_type: GgmlType,
    fc_rows: usize,
    fc_cols: usize,
    draft_norm_bytes: Option<(Vec<u8>, GgmlType)>,
    emb_buf: Vec<f32>,
    fc_in_buf: Vec<f32>,
    norm_w: Vec<f32>,
    h_cur: Vec<f32>,
    h_out: Vec<f32>,
    logits: Vec<f32>,
}

impl DFlashDraftEngine {
    /// Inspects `path` and returns `true` if its GGUF metadata declares an auxiliary speculative
    /// draft architecture (`dflash`, `eagle`, `eagle2`, `eagle3`, `medusa`).
    pub fn is_auxiliary_draft_file(path: &Path) -> bool {
        let Ok(index) = GgufIndex::from_file(path, &ParseOptions::default()) else {
            return false;
        };
        index
            .get_str("general.architecture")
            .is_some_and(is_auxiliary_draft_arch)
    }

    /// Loads an auxiliary DFlash/EAGLE/Medusa draft `.gguf` tuned for `target_hidden_dim`.
    pub fn try_load(
        path: &Path,
        target_hidden_dim: usize,
        max_seq_len: usize,
        kv_precision: KvCachePrecision,
    ) -> Result<Self> {
        let index = GgufIndex::from_file(path, &ParseOptions::default())?;
        let layout = ModelLayout::from_gguf(&index);
        if !is_auxiliary_draft_arch(&layout.arch.architecture) {
            return Err(RuntimeError::InvalidConfig(
                "draft model architecture is not an auxiliary DFlash/EAGLE/Medusa head",
            ));
        }
        if layout.layers.is_empty() {
            return Err(RuntimeError::InvalidConfig(
                "auxiliary draft model contains 0 transformer layers",
            ));
        }

        let draft_hidden_dim = layout
            .arch
            .embedding_length
            .unwrap_or(target_hidden_dim as u32) as usize;
        if draft_hidden_dim == 0 {
            return Err(RuntimeError::InvalidConfig(
                "auxiliary draft model has zero hidden dimension",
            ));
        }

        let reader = GgufFileReader::open(path, cipanion_io_streamer::AccessPattern::Random)?;
        let (fc_kind, fc_bytes, fc_type, fc_rows, fc_cols) =
            discover_fc_projection(&reader, &index, target_hidden_dim, draft_hidden_dim)?;

        if fc_kind == FcInputKind::DirectBlend && draft_hidden_dim != target_hidden_dim {
            return Err(RuntimeError::InvalidConfig(
                "auxiliary draft hidden_dim does not match target model hidden_dim",
            ));
        }

        let draft_norm_bytes = discover_draft_norm(&reader, &index, draft_hidden_dim);

        let ring_slots = layout.layers.len().clamp(2, 16);
        let prefetcher = LayerPrefetcher::open(
            path,
            &index,
            &layout,
            PrefetchConfig {
                ring_slots,
                io_workers: 1,
                use_mmap: false,
                evict_os_page_cache: false,
                ..PrefetchConfig::default()
            },
        )?;

        let arch = &layout.arch;
        let n_heads = arch.head_count.unwrap_or(1).max(1) as usize;
        let n_kv_heads = arch.head_count_kv.unwrap_or(n_heads as u32).max(1) as usize;
        let head_dim = arch
            .head_dim_override
            .map(|v| v as usize)
            .unwrap_or_else(|| (draft_hidden_dim / n_heads).max(1));

        let kv_cache = KvCache::new(KvCacheConfig {
            n_layers: layout.layers.len(),
            max_seq_len: max_seq_len.max(64),
            n_kv_heads,
            head_dim,
            precision: kv_precision,
        })?;

        let model_id = arch
            .model_name
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("dflash-drafter")
                    .to_owned()
            });

        let scratch = TransformerScratch::for_arch(arch, max_seq_len.max(64));

        Ok(Self {
            model_id,
            index,
            layout,
            prefetcher,
            kv_cache,
            scratch,
            draft_hidden_dim,
            fc_kind,
            fc_bytes,
            fc_type,
            fc_rows,
            fc_cols,
            draft_norm_bytes,
            emb_buf: vec![0.0; target_hidden_dim],
            fc_in_buf: vec![0.0; target_hidden_dim * 2],
            norm_w: vec![0.0; draft_hidden_dim],
            h_cur: vec![0.0; draft_hidden_dim],
            h_out: vec![0.0; draft_hidden_dim],
            logits: Vec::new(),
        })
    }

    #[inline]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    #[inline]
    pub fn clear_kv(&mut self) {
        self.kv_cache.clear();
    }

    #[inline]
    pub fn truncate_kv(&mut self, new_len: usize) {
        self.kv_cache.truncate(new_len);
    }

    /// Generates up to `max_draft` candidate tokens using the shallow DFlash transformer stack
    /// anchored at `(anchor_token, anchor_hidden)` and sharing the target model's embedding/LM head.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_candidates(
        &mut self,
        engine: &ComputeEngine,
        _target_arch: &ModelArchMeta,
        token_embd_bytes: &[u8],
        token_embd_type: GgmlType,
        output_norm_bytes: &[u8],
        output_norm_type: GgmlType,
        lm_head_bytes: &[u8],
        lm_head_type: GgmlType,
        vocab_size: usize,
        scales_embd: bool,
        tokenizer: &Tokenizer,
        anchor_token: u32,
        anchor_hidden: &[f32],
        pos: usize,
        max_draft: usize,
    ) -> Result<Vec<u32>> {
        let k_steps = max_draft.min(8);
        if k_steps == 0 || vocab_size == 0 || self.layout.layers.is_empty() {
            return Ok(Vec::new());
        }
        let target_dim = anchor_hidden.len();
        let eps = self.layout.arch.rms_norm_eps.unwrap_or(1e-5);

        self.emb_buf.resize(target_dim, 0.0);
        self.h_cur.resize(self.draft_hidden_dim, 0.0);
        self.h_out.resize(self.draft_hidden_dim, 0.0);
        self.norm_w.resize(self.draft_hidden_dim, 0.0);
        self.logits.resize(vocab_size, 0.0);

        let mut cur_tok = anchor_token;
        let mut drafts = Vec::with_capacity(k_steps);

        for step in 0..k_steps {
            let clamped = (cur_tok as usize).min(vocab_size.saturating_sub(1));
            dequantize_embedding_row(
                token_embd_bytes,
                token_embd_type,
                target_dim,
                clamped,
                &mut self.emb_buf,
            )?;
            if scales_embd {
                let s = (target_dim as f32).sqrt();
                for v in &mut self.emb_buf {
                    *v *= s;
                }
            }

            // Fuse token embedding with anchor/previous hidden state.
            match self.fc_kind {
                FcInputKind::DirectBlend => {
                    if step == 0 {
                        for (h, (&e, &a)) in self
                            .h_cur
                            .iter_mut()
                            .zip(self.emb_buf.iter().zip(anchor_hidden.iter()))
                        {
                            *h = 0.5 * e + 0.5 * a;
                        }
                    } else {
                        for (h, &e) in self.h_cur.iter_mut().zip(self.emb_buf.iter()) {
                            *h = 0.5 * e + 0.5 * (*h);
                        }
                    }
                }
                FcInputKind::HiddenOnly => {
                    let prev_src = if step == 0 {
                        anchor_hidden
                    } else if self.draft_hidden_dim == target_dim {
                        &self.h_cur
                    } else {
                        anchor_hidden
                    };
                    self.fc_in_buf.resize(self.fc_cols, 0.0);
                    self.fc_in_buf.copy_from_slice(&prev_src[..self.fc_cols]);
                    engine.matvec(
                        &self.fc_bytes,
                        self.fc_type,
                        self.fc_rows,
                        self.fc_cols,
                        &self.fc_in_buf[..self.fc_cols],
                        &mut self.h_cur,
                    )?;
                    if self.draft_hidden_dim == target_dim {
                        for (h, &e) in self.h_cur.iter_mut().zip(self.emb_buf.iter()) {
                            *h += e;
                        }
                    }
                }
                FcInputKind::ConcatEmbdHidden => {
                    let prev_src = if step == 0 {
                        anchor_hidden
                    } else if self.draft_hidden_dim == target_dim {
                        &self.h_cur
                    } else {
                        anchor_hidden
                    };
                    self.fc_in_buf.resize(self.fc_cols, 0.0);
                    let split = target_dim.min(self.fc_cols / 2);
                    self.fc_in_buf[..split].copy_from_slice(&self.emb_buf[..split]);
                    self.fc_in_buf[split..split + split].copy_from_slice(&prev_src[..split]);
                    engine.matvec(
                        &self.fc_bytes,
                        self.fc_type,
                        self.fc_rows,
                        self.fc_cols,
                        &self.fc_in_buf[..self.fc_cols],
                        &mut self.h_cur,
                    )?;
                }
            }

            // Execute all shallow DFlash Transformer blocks using dedicated DFlash KV cache.
            for (slot_idx, layer) in self.layout.layers.iter().enumerate() {
                let loaded = self.prefetcher.take_layer(layer.layer_index)?;
                let mut ctx = ForwardLayerContext {
                    recurrent: None,
                    ple_input: None,
                    lora: None,
                    kv_layer_override: Some(slot_idx),
                    loop_pass: 0,
                    ..Default::default()
                };
                let step_res = forward_layer_ex(
                    engine,
                    &self.index,
                    &self.layout.arch,
                    &loaded,
                    pos + step,
                    &mut self.h_cur,
                    &mut self.kv_cache,
                    None,
                    &mut ctx,
                    &mut self.scratch,
                );
                let rel_res = self.prefetcher.release_layer(loaded, true);
                step_res?;
                rel_res?;
            }

            // Norm + project via shared target LM head (when draft_hidden_dim == target_dim).
            if self.draft_hidden_dim != target_dim {
                break;
            }
            if let Some((ref nb, nt)) = self.draft_norm_bytes {
                dequantize_row(nb, nt, &mut self.norm_w)?;
            } else {
                dequantize_row(output_norm_bytes, output_norm_type, &mut self.norm_w)?;
            }
            rms_norm(&mut self.h_out, &self.h_cur, &self.norm_w, eps)?;
            engine.matvec(
                lm_head_bytes,
                lm_head_type,
                vocab_size,
                target_dim,
                &self.h_out,
                &mut self.logits,
            )?;

            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (tid, &val) in self.logits.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_id = tid;
                }
            }
            let cand = best_id as u32;
            if tokenizer.is_stop_token(cand) {
                break;
            }
            drafts.push(cand);
            cur_tok = cand;
        }

        Ok(drafts)
    }
}

fn discover_fc_projection(
    reader: &GgufFileReader,
    index: &GgufIndex,
    target_dim: usize,
    draft_dim: usize,
) -> Result<(FcInputKind, Vec<u8>, GgmlType, usize, usize)> {
    let fc_tensor = index.tensors.iter().find(|t| {
        matches!(
            t.name.as_str(),
            "fc.weight" | "dflash.fc.weight" | "eagle.fc.weight" | "model.fc.weight"
        )
    });
    let Some(t) = fc_tensor else {
        return Ok((FcInputKind::DirectBlend, Vec::new(), GgmlType::F32, 0, 0));
    };
    let shape = t.shape();
    if shape.len() < 2 {
        return Ok((FcInputKind::DirectBlend, Vec::new(), GgmlType::F32, 0, 0));
    }
    let cols = shape[0] as usize;
    let rows = shape[1] as usize;
    let kind = if cols == 2 * target_dim && rows == draft_dim {
        FcInputKind::ConcatEmbdHidden
    } else if cols == target_dim && rows == draft_dim {
        FcInputKind::HiddenOnly
    } else {
        return Ok((FcInputKind::DirectBlend, Vec::new(), GgmlType::F32, 0, 0));
    };
    let len = usize::try_from(t.byte_size)
        .map_err(|_| RuntimeError::InvalidConfig("draft fc tensor exceeds usize"))?;
    let mut buf = vec![0u8; len];
    reader.read_tensor(t, &mut buf)?;
    Ok((kind, buf, t.dtype, rows, cols))
}

fn discover_draft_norm(
    reader: &GgufFileReader,
    index: &GgufIndex,
    draft_dim: usize,
) -> Option<(Vec<u8>, GgmlType)> {
    let norm_t = index.tensors.iter().find(|t| {
        matches!(
            t.name.as_str(),
            "output_norm.weight" | "dflash.norm.weight" | "norm.weight"
        )
    })?;
    let elem_count: u64 = norm_t.shape().iter().copied().product();
    if elem_count as usize != draft_dim {
        return None;
    }
    let len = usize::try_from(norm_t.byte_size).ok()?;
    let mut buf = vec![0u8; len];
    reader.read_tensor(norm_t, &mut buf).ok()?;
    Some((buf, norm_t.dtype))
}

fn dequantize_embedding_row(
    table: &[u8],
    ggml_type: GgmlType,
    hidden_dim: usize,
    row_idx: usize,
    out: &mut [f32],
) -> Result<()> {
    let row_bytes = row_byte_size(ggml_type, hidden_dim)?;
    let start = row_idx.saturating_mul(row_bytes);
    let end = start.saturating_add(row_bytes);
    let slice = table
        .get(start..end)
        .ok_or(RuntimeError::InvalidConfig(
            "DFlash token_embd row index out of bounds",
        ))?;
    dequantize_row(slice, ggml_type, out)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_auxiliary_draft_architectures() {
        assert!(is_auxiliary_draft_arch("dflash"));
        assert!(is_auxiliary_draft_arch("eagle3"));
        assert!(is_auxiliary_draft_arch("medusa"));
        assert!(!is_auxiliary_draft_arch("llama"));
    }
}
