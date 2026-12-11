//! Native Multi-Token Prediction (MTP / NextN) draft engine for frontier GGUF models
//! (DeepSeek-V3/R1, Qwen3-Next, Qwen3.5, Qwen4, GLM-5).
//!
//! Detects appended `blk.{bid}.nextn.{eh_proj,enorm,hnorm}` blocks (`bid >= block_count`),
//! runs autoregressive multi-step draft proposals without requiring a separate draft `.gguf`,
//! and feeds candidate tokens into Cipanion's lossless batched speculative verifier.

use cipanion_compute::{
    ComputeEngine, ForwardLayerContext, GgmlType, KvCache, KvCacheConfig, KvCachePrecision,
    TransformerScratch, dequantize_row, forward_layer_ex, rms_norm,
};
use cipanion_core::{GgufIndex, LayerTensorRole, ModelArchMeta, ModelLayout};
use cipanion_io_streamer::{GgufFileReader, LayerPrefetcher, MoeExpertStore};

use crate::error::Result;
use crate::tokenizer::Tokenizer;

/// Resident weights for one appended NextN / MTP draft block (`blk.{layer_index}`).
pub(crate) struct MtpDraftBlock {
    pub layer_index: u32,
    pub enorm_bytes: Vec<u8>,
    pub enorm_type: GgmlType,
    pub hnorm_bytes: Vec<u8>,
    pub hnorm_type: GgmlType,
    pub eh_proj_bytes: Vec<u8>,
    pub eh_proj_type: GgmlType,
    pub eh_proj_rows: usize,
    pub eh_proj_cols: usize,
    pub shared_head_norm: Option<(Vec<u8>, GgmlType)>,
    pub has_transformer_subblock: bool,
}

/// Self-contained Native MTP draft runtime attached to a [`crate::CipanionRuntime`].
pub(crate) struct NativeMtpEngine {
    blocks: Vec<MtpDraftBlock>,
    kv_cache: KvCache,
    scratch: TransformerScratch,
    emb_buf: Vec<f32>,
    enorm_w: Vec<f32>,
    hnorm_w: Vec<f32>,
    head_norm_w: Vec<f32>,
    eh_concat: Vec<f32>,
    h_cur: Vec<f32>,
    h_out: Vec<f32>,
    logits: Vec<f32>,
}

impl NativeMtpEngine {
    /// Inspects `layout` for valid appended MTP/NextN blocks (`layer_index >= block_count`)
    /// containing `nextn.eh_proj`, `nextn.enorm`, and `nextn.hnorm`.
    /// Returns `None` with zero overhead on standard models without MTP heads.
    pub fn try_load(
        reader: &GgufFileReader,
        index: &GgufIndex,
        layout: &ModelLayout,
        hidden_dim: usize,
        max_seq_len: usize,
        kv_precision: KvCachePrecision,
    ) -> Option<Self> {
        let active_blocks = layout.arch.block_count.unwrap_or(layout.layers.len() as u32);
        let mut blocks = Vec::new();

        for layer in &layout.layers {
            if layer.layer_index < active_blocks {
                continue;
            }
            let find_role = |role: LayerTensorRole| {
                layer
                    .tensors
                    .iter()
                    .find(|t| t.role == role)
                    .map(|t| &index.tensors[t.tensor_index])
            };
            let (Some(eh_t), Some(en_t), Some(hn_t)) = (
                find_role(LayerTensorRole::NextnEhProj),
                find_role(LayerTensorRole::NextnEnorm),
                find_role(LayerTensorRole::NextnHnorm),
            ) else {
                continue;
            };

            let eh_shape = eh_t.shape();
            if eh_shape.len() < 2 {
                continue;
            }
            let eh_cols = eh_shape[0] as usize;
            let eh_rows = eh_shape[1] as usize;
            if eh_cols != 2 * hidden_dim || eh_rows != hidden_dim {
                continue;
            }

            let read_tensor_bytes = |t: &cipanion_core::TensorInfo| -> Option<Vec<u8>> {
                let mut buf = vec![0u8; usize::try_from(t.byte_size).ok()?];
                reader.read_tensor(t, &mut buf).ok()?;
                Some(buf)
            };

            let (Some(eh_proj_bytes), Some(enorm_bytes), Some(hnorm_bytes)) = (
                read_tensor_bytes(eh_t),
                read_tensor_bytes(en_t),
                read_tensor_bytes(hn_t),
            ) else {
                continue;
            };

            let shared_head_norm = find_role(LayerTensorRole::NextnSharedHeadNorm)
                .and_then(|t| read_tensor_bytes(t).map(|b| (b, t.dtype)));

            let has_transformer_subblock = find_role(LayerTensorRole::AttnNorm).is_some()
                && (find_role(LayerTensorRole::AttnQ).is_some()
                    || find_role(LayerTensorRole::AttnQkv).is_some()
                    || find_role(LayerTensorRole::AttnQA).is_some());

            blocks.push(MtpDraftBlock {
                layer_index: layer.layer_index,
                enorm_bytes,
                enorm_type: en_t.dtype,
                hnorm_bytes,
                hnorm_type: hn_t.dtype,
                eh_proj_bytes,
                eh_proj_type: eh_t.dtype,
                eh_proj_rows: eh_rows,
                eh_proj_cols: eh_cols,
                shared_head_norm,
                has_transformer_subblock,
            });
        }

        if blocks.is_empty() {
            return None;
        }

        let arch = &layout.arch;
        let n_heads = arch.head_count.unwrap_or(1).max(1) as usize;
        let n_kv_heads = arch.head_count_kv.unwrap_or(n_heads as u32).max(1) as usize;
        let head_dim = arch
            .head_dim_override
            .map(|v| v as usize)
            .unwrap_or_else(|| (hidden_dim / n_heads).max(1));

        let kv_cache = KvCache::new(KvCacheConfig {
            n_layers: blocks.len(),
            max_seq_len,
            n_kv_heads,
            head_dim,
            precision: kv_precision,
        })
        .ok()?;

        Some(Self {
            blocks,
            kv_cache,
            scratch: TransformerScratch::default(),
            emb_buf: vec![0.0; hidden_dim],
            enorm_w: vec![0.0; hidden_dim],
            hnorm_w: vec![0.0; hidden_dim],
            head_norm_w: vec![0.0; hidden_dim],
            eh_concat: vec![0.0; 2 * hidden_dim],
            h_cur: vec![0.0; hidden_dim],
            h_out: vec![0.0; hidden_dim],
            logits: Vec::new(),
        })
    }

    #[inline]
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    #[inline]
    pub fn truncate_kv(&mut self, new_len: usize) {
        self.kv_cache.truncate(new_len);
    }

    #[inline]
    pub fn clear_kv(&mut self) {
        self.kv_cache.clear();
    }

    /// Autoregressively proposes up to `max_draft` candidate tokens using the embedded NextN/MTP
    /// draft head(s), starting from `(anchor_token, anchor_hidden)` at sequence position `pos`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_candidates(
        &mut self,
        engine: &ComputeEngine,
        index: &GgufIndex,
        arch: &ModelArchMeta,
        prefetcher: &mut LayerPrefetcher,
        mut moe_store: Option<&mut MoeExpertStore>,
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
        let k_steps = max_draft.min(4);
        if k_steps == 0 || self.blocks.is_empty() || vocab_size == 0 {
            return Ok(Vec::new());
        }
        let hidden_dim = anchor_hidden.len();
        let eps = arch.rms_norm_eps.unwrap_or(1e-5);
        self.h_cur.resize(hidden_dim, 0.0);
        self.h_cur.copy_from_slice(anchor_hidden);
        self.emb_buf.resize(hidden_dim, 0.0);
        self.enorm_w.resize(hidden_dim, 0.0);
        self.hnorm_w.resize(hidden_dim, 0.0);
        self.head_norm_w.resize(hidden_dim, 0.0);
        self.eh_concat.resize(2 * hidden_dim, 0.0);
        self.h_out.resize(hidden_dim, 0.0);
        self.logits.resize(vocab_size, 0.0);

        let mut cur_tok = anchor_token;
        let mut drafts = Vec::with_capacity(k_steps);

        for step in 0..k_steps {
            let block_slot = step % self.blocks.len();
            let block = &self.blocks[block_slot];

            // 1. Embed `cur_tok` -> RMSNorm with `nextn.enorm`.
            let clamped = (cur_tok as usize).min(vocab_size.saturating_sub(1));
            dequantize_embedding_row_mtp(
                token_embd_bytes,
                token_embd_type,
                hidden_dim,
                clamped,
                &mut self.emb_buf,
            )?;
            if scales_embd {
                let s = (hidden_dim as f32).sqrt();
                for v in &mut self.emb_buf {
                    *v *= s;
                }
            }
            dequantize_row(&block.enorm_bytes, block.enorm_type, &mut self.enorm_w)?;
            rms_norm(
                &mut self.eh_concat[..hidden_dim],
                &self.emb_buf,
                &self.enorm_w,
                eps,
            )?;

            // 2. RMSNorm previous hidden state with `nextn.hnorm`.
            dequantize_row(&block.hnorm_bytes, block.hnorm_type, &mut self.hnorm_w)?;
            rms_norm(
                &mut self.eh_concat[hidden_dim..2 * hidden_dim],
                &self.h_cur,
                &self.hnorm_w,
                eps,
            )?;

            // 3. Fuse `[enorm(e), hnorm(h)]` through `nextn.eh_proj` -> `[hidden_dim]`.
            engine.matvec(
                &block.eh_proj_bytes,
                block.eh_proj_type,
                block.eh_proj_rows,
                block.eh_proj_cols,
                &self.eh_concat,
                &mut self.h_cur,
            )?;

            // 4. Optional full NextN Transformer decoder sub-block (using dedicated MTP KV slot).
            if block.has_transformer_subblock {
                let loaded = prefetcher.take_layer(block.layer_index)?;
                let mut ctx = ForwardLayerContext {
                    recurrent: None,
                    ple_input: None,
                    lora: None,
                    kv_layer_override: Some(block_slot),
                    loop_pass: 0,
                    ..Default::default()
                };
                let step_res = forward_layer_ex(
                    engine,
                    index,
                    arch,
                    &loaded,
                    pos + step,
                    &mut self.h_cur,
                    &mut self.kv_cache,
                    moe_store.as_deref_mut(),
                    &mut ctx,
                    &mut self.scratch,
                );
                let rel_res = prefetcher.release_layer(loaded, true);
                step_res?;
                rel_res?;
            }

            // 5. Shared head RMSNorm + LM Head projection -> greedy draft token.
            if let Some((ref hn_b, hn_t)) = block.shared_head_norm {
                dequantize_row(hn_b, hn_t, &mut self.head_norm_w)?;
            } else {
                dequantize_row(output_norm_bytes, output_norm_type, &mut self.head_norm_w)?;
            }
            rms_norm(&mut self.h_out, &self.h_cur, &self.head_norm_w, eps)?;
            engine.matvec(
                lm_head_bytes,
                lm_head_type,
                vocab_size,
                hidden_dim,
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

fn dequantize_embedding_row_mtp(
    table: &[u8],
    ggml_type: GgmlType,
    hidden_dim: usize,
    row_idx: usize,
    out: &mut [f32],
) -> Result<()> {
    let row_bytes = cipanion_compute::row_byte_size(ggml_type, hidden_dim)?;
    let start = row_idx.saturating_mul(row_bytes);
    let end = start.saturating_add(row_bytes);
    let slice = table
        .get(start..end)
        .ok_or(crate::error::RuntimeError::InvalidConfig(
            "MTP token_embd row index out of bounds",
        ))?;
    dequantize_row(slice, ggml_type, out)?;
    Ok(())
}
