//! End-to-end Transformer decoder block executor wired directly into `LoadedLayer` & `MoeExpertStore`.

use std::time::{Duration, Instant};

use cipanion_core::{GgmlType, GgufIndex, LayerTensorRole, ModelArchMeta};
use cipanion_io_streamer::{LoadedLayer, MoeExpertStore};

use crate::backend::ComputeEngine;
use crate::cuda::{CudaMatmulTask, GpuDenseLayerParams, GpuMatrixRef, GpuVectorRef};
use crate::error::{ComputeError, Result};
use crate::kv_cache::KvCache;
use crate::moe::{SelectedExpert, resolve_expert_ffn_weights, route_top_k};
use crate::ops::{
    RopeScalingCfg, RopeStyle, add_assign, add_scaled_assign, apply_rope_yarn_inplace,
    geglu_inplace, rms_norm, rms_norm_heads_inplace, softcap_logits_inplace, swiglu_inplace,
};

#[inline]
fn rope_scaling_for_arch(arch: &ModelArchMeta) -> RopeScalingCfg {
    let freq_scale = arch.rope_freq_scale.unwrap_or(1.0);
    let is_yarn = arch.has_yarn_rope();
    RopeScalingCfg {
        freq_scale,
        is_yarn,
        orig_ctx_len: arch
            .rope_orig_ctx_len
            .or(arch.context_length)
            .unwrap_or(8192) as usize,
        ext_factor: arch
            .rope_yarn_ext_factor
            .unwrap_or(if is_yarn { 1.0 } else { 0.0 }),
        attn_factor: arch.rope_yarn_attn_factor.unwrap_or(1.0),
        beta_fast: arch.rope_yarn_beta_fast.unwrap_or(32.0),
        beta_slow: arch.rope_yarn_beta_slow.unwrap_or(1.0),
    }
}
use crate::quant::dequantize_row;

/// Reusable scratchpad buffers for zero-allocation Transformer forward passes.
#[derive(Debug, Default)]
pub struct TransformerScratch {
    pub normed: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub qkv_fused: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub proj_out: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub ffn_out: Vec<f32>,
    pub expert_out: Vec<f32>,
    pub router_logits: Vec<f32>,
    pub attn_scores: Vec<f32>,
    pub tmp_1d: Vec<f32>,
}

impl TransformerScratch {
    /// Pre-allocates scratch buffers sized for `arch`.
    ///
    /// Note: Online-Softmax Tiled FlashAttention uses $O(1)$ L1 stack tiles, so `attn_scores`
    /// no longer allocates a `max_seq_len` buffer.
    pub fn for_arch(arch: &ModelArchMeta, _max_seq_len: usize) -> Self {
        let hidden = arch.embedding_length.unwrap_or(0) as usize;
        let ffn = arch.feed_forward_length.unwrap_or(0) as usize;
        let n_experts = arch.expert_count.unwrap_or(0) as usize;

        Self {
            normed: vec![0.0; hidden],
            q: vec![0.0; hidden],
            k: vec![0.0; hidden],
            v: vec![0.0; hidden],
            qkv_fused: Vec::new(),
            attn_out: vec![0.0; hidden],
            proj_out: vec![0.0; hidden],
            gate: vec![0.0; ffn],
            up: vec![0.0; ffn],
            ffn_out: vec![0.0; hidden],
            expert_out: vec![0.0; hidden],
            router_logits: vec![0.0; n_experts],
            attn_scores: Vec::new(),
            tmp_1d: vec![0.0; hidden],
        }
    }
}

/// Per-layer execution report returned by [`forward_layer`].
#[derive(Debug, Clone)]
pub struct LayerForwardReport {
    pub layer_index: u32,
    pub used_moe: bool,
    pub selected_experts: Vec<SelectedExpert>,
    pub moe_cache_hits: usize,
    pub moe_cache_misses: usize,
    pub attn_duration: Duration,
    pub ffn_duration: Duration,
}

#[derive(Debug, Clone, Copy)]
struct LayerMatrix<'a> {
    bytes: &'a [u8],
    ggml_type: GgmlType,
    n_rows: usize,
    n_cols: usize,
}

#[derive(Debug, Clone, Copy)]
struct LayerVector<'a> {
    bytes: &'a [u8],
    ggml_type: GgmlType,
    len: usize,
}

/// Executes a complete Pre-Norm Transformer decoder block on `hidden` at sequence position `pos`.
///
/// Consumes quantized weight slices directly out of a streamed [`LoadedLayer`] and, for MoE
/// blocks, routes top-K active experts on demand through [`MoeExpertStore`].
#[allow(clippy::too_many_arguments)]
pub fn forward_layer(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    pos: usize,
    hidden: &mut [f32],
    kv_cache: &mut KvCache,
    moe_store: Option<&mut MoeExpertStore>,
    scratch: &mut TransformerScratch,
) -> Result<LayerForwardReport> {
    let hidden_dim = arch
        .embedding_length
        .ok_or(ComputeError::InvalidConfig(
            "ModelArchMeta missing embedding_length",
        ))? as usize;
    let n_heads = arch
        .head_count
        .ok_or(ComputeError::InvalidConfig(
            "ModelArchMeta missing head_count",
        ))? as usize;
    let n_kv_heads = arch.head_count_kv.unwrap_or(n_heads as u32) as usize;
    if n_heads == 0 || arch.effective_head_dim().is_none() {
        return Err(ComputeError::InvalidConfig(
            "embedding_length must be divisible by head_count or key_length must be set",
        ));
    }
    if hidden.len() != hidden_dim {
        return Err(ComputeError::DimensionMismatch {
            context: "forward_layer hidden state",
            expected: hidden_dim,
            actual: hidden.len(),
        });
    }

    let head_dim = arch.effective_head_dim().ok_or(ComputeError::InvalidConfig(
        "embedding_length must be divisible by head_count or key_length must be set",
    ))?;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let eps = arch.rms_norm_eps.unwrap_or(1e-5);
    let layer_idx = layer.layer_index;
    let freq_base = arch.layer_rope_freq_base(layer_idx);
    let rope_scaling = rope_scaling_for_arch(arch);
    let rope_dim = arch
        .rope_dimension_count
        .map(|d| (d as usize).clamp(2, head_dim))
        .unwrap_or(head_dim);
    let rope_style = RopeStyle::for_architecture(&arch.architecture);

    // -----------------------------------------------------------------------
    // 1. Pre-Attention RMSNorm + Q/K/V Projections + RoPE + GQA Attention
    // -----------------------------------------------------------------------
    let attn_start = Instant::now();

    scratch.normed.resize(hidden_dim, 0.0);
    let attn_norm_w = find_1d_tensor(index, layer, LayerTensorRole::AttnNorm, false).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnNorm,
        },
    )?;
    dequantize_1d_into(attn_norm_w, &mut scratch.tmp_1d)?;
    rms_norm(&mut scratch.normed, hidden, &scratch.tmp_1d, eps)?;

    scratch.q.resize(q_dim, 0.0);
    scratch.k.resize(kv_dim, 0.0);
    scratch.v.resize(kv_dim, 0.0);

    if let Some(qkv_w) = find_2d_tensor(index, layer, LayerTensorRole::AttnQkv) {
        let total_qkv = q_dim + 2 * kv_dim;
        if qkv_w.n_rows != total_qkv {
            return Err(ComputeError::DimensionMismatch {
                context: "attn_qkv rows",
                expected: total_qkv,
                actual: qkv_w.n_rows,
            });
        }
        scratch.qkv_fused.resize(total_qkv, 0.0);
        engine.matvec(
            qkv_w.bytes,
            qkv_w.ggml_type,
            qkv_w.n_rows,
            qkv_w.n_cols,
            &scratch.normed,
            &mut scratch.qkv_fused,
        )?;
        if let Some(bias) = find_1d_tensor(index, layer, LayerTensorRole::AttnQkv, true) {
            dequantize_1d_into(bias, &mut scratch.tmp_1d)?;
            add_assign(&mut scratch.qkv_fused, &scratch.tmp_1d)?;
        }
        scratch.q.copy_from_slice(&scratch.qkv_fused[..q_dim]);
        scratch
            .k
            .copy_from_slice(&scratch.qkv_fused[q_dim..q_dim + kv_dim]);
        scratch
            .v
            .copy_from_slice(&scratch.qkv_fused[q_dim + kv_dim..total_qkv]);
    } else {
        let wq = find_2d_tensor(index, layer, LayerTensorRole::AttnQ).ok_or(
            ComputeError::MissingTensor {
                layer_index: layer_idx,
                role: LayerTensorRole::AttnQ,
            },
        )?;
        let wk = find_2d_tensor(index, layer, LayerTensorRole::AttnK).ok_or(
            ComputeError::MissingTensor {
                layer_index: layer_idx,
                role: LayerTensorRole::AttnK,
            },
        )?;
        let wv = find_2d_tensor(index, layer, LayerTensorRole::AttnV).ok_or(
            ComputeError::MissingTensor {
                layer_index: layer_idx,
                role: LayerTensorRole::AttnV,
            },
        )?;

        let mut qkv_tasks = [
            CudaMatmulTask {
                weight_bytes: wq.bytes,
                weight_type: wq.ggml_type,
                n_rows: wq.n_rows,
                out_batch: &mut scratch.q,
            },
            CudaMatmulTask {
                weight_bytes: wk.bytes,
                weight_type: wk.ggml_type,
                n_rows: wk.n_rows,
                out_batch: &mut scratch.k,
            },
            CudaMatmulTask {
                weight_bytes: wv.bytes,
                weight_type: wv.ggml_type,
                n_rows: wv.n_rows,
                out_batch: &mut scratch.v,
            },
        ];
        engine.matmul_group(wq.n_cols, &scratch.normed, 1, &mut qkv_tasks)?;

        if let Some(bq) = find_1d_tensor(index, layer, LayerTensorRole::AttnQ, true) {
            dequantize_1d_into(bq, &mut scratch.tmp_1d)?;
            add_assign(&mut scratch.q, &scratch.tmp_1d)?;
        }
        if let Some(bk) = find_1d_tensor(index, layer, LayerTensorRole::AttnK, true) {
            dequantize_1d_into(bk, &mut scratch.tmp_1d)?;
            add_assign(&mut scratch.k, &scratch.tmp_1d)?;
        }
        if let Some(bv) = find_1d_tensor(index, layer, LayerTensorRole::AttnV, true) {
            dequantize_1d_into(bv, &mut scratch.tmp_1d)?;
            add_assign(&mut scratch.v, &scratch.tmp_1d)?;
        }
    }

    // Optional QK-Norm (`attn_q_norm.weight`, `attn_k_norm.weight` in Qwen3 / Gemma-3 / Cohere).
    if let Some(q_norm_w) = find_1d_tensor(index, layer, LayerTensorRole::AttnQNorm, false) {
        dequantize_1d_into(q_norm_w, &mut scratch.tmp_1d)?;
        rms_norm_heads_inplace(&mut scratch.q, n_heads, head_dim, &scratch.tmp_1d, eps)?;
    }
    if let Some(k_norm_w) = find_1d_tensor(index, layer, LayerTensorRole::AttnKNorm, false) {
        dequantize_1d_into(k_norm_w, &mut scratch.tmp_1d)?;
        rms_norm_heads_inplace(&mut scratch.k, n_kv_heads, head_dim, &scratch.tmp_1d, eps)?;
    }

    apply_rope_yarn_inplace(
        &mut scratch.q,
        n_heads,
        head_dim,
        rope_dim,
        pos,
        freq_base,
        rope_scaling,
        rope_style,
    )?;
    apply_rope_yarn_inplace(
        &mut scratch.k,
        n_kv_heads,
        head_dim,
        rope_dim,
        pos,
        freq_base,
        rope_scaling,
        rope_style,
    )?;

    kv_cache.append(layer_idx as usize, pos, &scratch.k, &scratch.v)?;

    scratch.attn_out.resize(q_dim, 0.0);
    engine.flash_attention_gqa_with_scale(
        kv_cache,
        layer_idx as usize,
        pos,
        &scratch.q,
        n_heads,
        arch.attn_logit_softcapping,
        arch.layer_sliding_window(layer_idx),
        arch.attn_scale,
        &mut scratch.attn_out,
    )?;

    let wo = find_2d_tensor(index, layer, LayerTensorRole::AttnOutput).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnOutput,
        },
    )?;
    scratch.proj_out.resize(hidden_dim, 0.0);
    engine.matvec(
        wo.bytes,
        wo.ggml_type,
        wo.n_rows,
        wo.n_cols,
        &scratch.attn_out,
        &mut scratch.proj_out,
    )?;
    if let Some(bo) = find_1d_tensor(index, layer, LayerTensorRole::AttnOutput, true) {
        dequantize_1d_into(bo, &mut scratch.tmp_1d)?;
        add_assign(&mut scratch.proj_out, &scratch.tmp_1d)?;
    }
    // Optional Gemma-2 Post-Attention RMSNorm (`attn_post_norm.weight`).
    if let Some(post_attn_w) = find_1d_tensor(index, layer, LayerTensorRole::AttnPostNorm, false) {
        dequantize_1d_into(post_attn_w, &mut scratch.tmp_1d)?;
        scratch.normed.copy_from_slice(&scratch.proj_out);
        rms_norm(&mut scratch.proj_out, &scratch.normed, &scratch.tmp_1d, eps)?;
    }

    // Attention residual connection.
    add_assign(hidden, &scratch.proj_out)?;
    let attn_duration = attn_start.elapsed();

    // -----------------------------------------------------------------------
    // 2. Pre-FFN RMSNorm + Dense SwiGLU OR Sparse MoE Top-K Routing
    // -----------------------------------------------------------------------
    let ffn_start = Instant::now();

    let ffn_norm_w = find_1d_tensor(index, layer, LayerTensorRole::FfnNorm, false).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::FfnNorm,
        },
    )?;
    dequantize_1d_into(ffn_norm_w, &mut scratch.tmp_1d)?;
    rms_norm(&mut scratch.normed, hidden, &scratch.tmp_1d, eps)?;

    let mut used_moe = false;
    let mut selected_experts = Vec::new();
    let mut moe_cache_hits = 0usize;
    let mut moe_cache_misses = 0usize;

    if let Some(router_w) = find_2d_tensor(index, layer, LayerTensorRole::FfnGateInp) {
        let store = moe_store.ok_or(ComputeError::InvalidConfig(
            "MoE layer requires an active MoeExpertStore",
        ))?;

        used_moe = true;
        scratch.router_logits.resize(router_w.n_rows, 0.0);
        engine.matvec(
            router_w.bytes,
            router_w.ggml_type,
            router_w.n_rows,
            router_w.n_cols,
            &scratch.normed,
            &mut scratch.router_logits,
        )?;

        let top_k = arch.expert_used_count.unwrap_or(2) as usize;
        selected_experts = route_top_k(&scratch.router_logits, top_k, true);

        scratch.ffn_out.resize(hidden_dim, 0.0);
        scratch.ffn_out.fill(0.0);
        scratch.expert_out.resize(hidden_dim, 0.0);

        for sel in &selected_experts {
            let loaded_exp = store.load_expert(layer_idx, sel.expert_id)?;
            if loaded_exp.cache_hit {
                moe_cache_hits += 1;
            } else {
                moe_cache_misses += 1;
            }

            let exp_w = resolve_expert_ffn_weights(index, loaded_exp.payload)?;
            let ffn_dim = exp_w.gate.n_rows;
            scratch.gate.resize(ffn_dim, 0.0);
            scratch.up.resize(ffn_dim, 0.0);

            engine.matvec(
                exp_w.gate.bytes,
                exp_w.gate.ggml_type,
                exp_w.gate.n_rows,
                exp_w.gate.n_cols,
                &scratch.normed,
                &mut scratch.gate,
            )?;
            engine.matvec(
                exp_w.up.bytes,
                exp_w.up.ggml_type,
                exp_w.up.n_rows,
                exp_w.up.n_cols,
                &scratch.normed,
                &mut scratch.up,
            )?;
            swiglu_inplace(&mut scratch.gate, &scratch.up)?;
            engine.matvec(
                exp_w.down.bytes,
                exp_w.down.ggml_type,
                exp_w.down.n_rows,
                exp_w.down.n_cols,
                &scratch.gate,
                &mut scratch.expert_out,
            )?;

            add_scaled_assign(&mut scratch.ffn_out, &scratch.expert_out, sel.weight)?;
        }

        // Optional shared expert (`ffn_*_shexp` in Qwen-MoE / DeepSeek-MoE).
        if let Some((sg, su, sd)) = find_shared_expert_tensors(index, layer) {
            let sh_dim = sg.n_rows;
            scratch.gate.resize(sh_dim, 0.0);
            scratch.up.resize(sh_dim, 0.0);
            engine.matvec(
                sg.bytes,
                sg.ggml_type,
                sg.n_rows,
                sg.n_cols,
                &scratch.normed,
                &mut scratch.gate,
            )?;
            engine.matvec(
                su.bytes,
                su.ggml_type,
                su.n_rows,
                su.n_cols,
                &scratch.normed,
                &mut scratch.up,
            )?;
            swiglu_inplace(&mut scratch.gate, &scratch.up)?;
            engine.matvec(
                sd.bytes,
                sd.ggml_type,
                sd.n_rows,
                sd.n_cols,
                &scratch.gate,
                &mut scratch.expert_out,
            )?;
            add_assign(&mut scratch.ffn_out, &scratch.expert_out)?;
        }

        if let Some(post_ffn_w) = find_1d_tensor(index, layer, LayerTensorRole::FfnPostNorm, false)
        {
            dequantize_1d_into(post_ffn_w, &mut scratch.tmp_1d)?;
            scratch.normed.copy_from_slice(&scratch.ffn_out);
            rms_norm(&mut scratch.ffn_out, &scratch.normed, &scratch.tmp_1d, eps)?;
        }
        add_assign(hidden, &scratch.ffn_out)?;
    } else {
        let w_gate = find_2d_tensor(index, layer, LayerTensorRole::FfnGate).ok_or(
            ComputeError::MissingTensor {
                layer_index: layer_idx,
                role: LayerTensorRole::FfnGate,
            },
        )?;
        let w_up = find_2d_tensor(index, layer, LayerTensorRole::FfnUp).ok_or(
            ComputeError::MissingTensor {
                layer_index: layer_idx,
                role: LayerTensorRole::FfnUp,
            },
        )?;
        let w_down = find_2d_tensor(index, layer, LayerTensorRole::FfnDown).ok_or(
            ComputeError::MissingTensor {
                layer_index: layer_idx,
                role: LayerTensorRole::FfnDown,
            },
        )?;

        let ffn_dim = w_gate.n_rows;
        scratch.gate.resize(ffn_dim, 0.0);
        scratch.up.resize(ffn_dim, 0.0);
        scratch.ffn_out.resize(hidden_dim, 0.0);

        let mut ffn_gu_tasks = [
            CudaMatmulTask {
                weight_bytes: w_gate.bytes,
                weight_type: w_gate.ggml_type,
                n_rows: w_gate.n_rows,
                out_batch: &mut scratch.gate,
            },
            CudaMatmulTask {
                weight_bytes: w_up.bytes,
                weight_type: w_up.ggml_type,
                n_rows: w_up.n_rows,
                out_batch: &mut scratch.up,
            },
        ];
        engine.matmul_group(w_gate.n_cols, &scratch.normed, 1, &mut ffn_gu_tasks)?;
        if arch.uses_geglu() {
            geglu_inplace(&mut scratch.gate, &scratch.up)?;
        } else {
            swiglu_inplace(&mut scratch.gate, &scratch.up)?;
        }
        engine.matvec(
            w_down.bytes,
            w_down.ggml_type,
            w_down.n_rows,
            w_down.n_cols,
            &scratch.gate,
            &mut scratch.ffn_out,
        )?;
        if let Some(post_ffn_w) = find_1d_tensor(index, layer, LayerTensorRole::FfnPostNorm, false)
        {
            dequantize_1d_into(post_ffn_w, &mut scratch.tmp_1d)?;
            scratch.normed.copy_from_slice(&scratch.ffn_out);
            rms_norm(&mut scratch.ffn_out, &scratch.normed, &scratch.tmp_1d, eps)?;
        }

        add_assign(hidden, &scratch.ffn_out)?;
    }

    let ffn_duration = ffn_start.elapsed();

    Ok(LayerForwardReport {
        layer_index: layer_idx,
        used_moe,
        selected_experts,
        moe_cache_hits,
        moe_cache_misses,
        attn_duration,
        ffn_duration,
    })
}

/// Executes a complete Pre-Norm Transformer decoder block across a batch of `batch_size` tokens
/// (`hidden_batch.len() == batch_size * hidden_dim`, sequence positions `start_pos..start_pos + batch_size`).
///
/// Uses [`ComputeEngine::matmul`] to project `Q`, `K`, `V`, `AttnOutput`, and dense `FFN` weights
/// across the entire token batch in a single pass per weight matrix—allowing a streamed NVMe layer
/// to process all `batch_size` prompt tokens from a single SSD read.
#[allow(clippy::too_many_arguments)]
pub fn forward_layer_batch(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    start_pos: usize,
    batch_size: usize,
    hidden_batch: &mut [f32],
    kv_cache: &mut KvCache,
    mut moe_store: Option<&mut MoeExpertStore>,
    scratch: &mut TransformerScratch,
) -> Result<LayerForwardReport> {
    if batch_size == 0 {
        return Ok(LayerForwardReport {
            layer_index: layer.layer_index,
            used_moe: false,
            selected_experts: Vec::new(),
            moe_cache_hits: 0,
            moe_cache_misses: 0,
            attn_duration: Duration::ZERO,
            ffn_duration: Duration::ZERO,
        });
    }
    if batch_size == 1 {
        return forward_layer(
            engine,
            index,
            arch,
            layer,
            start_pos,
            hidden_batch,
            kv_cache,
            moe_store,
            scratch,
        );
    }

    let hidden_dim = arch
        .embedding_length
        .ok_or(ComputeError::InvalidConfig(
            "ModelArchMeta missing embedding_length",
        ))? as usize;
    let n_heads = arch
        .head_count
        .ok_or(ComputeError::InvalidConfig(
            "ModelArchMeta missing head_count",
        ))? as usize;
    let n_kv_heads = arch.head_count_kv.unwrap_or(n_heads as u32) as usize;
    if n_heads == 0 || arch.effective_head_dim().is_none() {
        return Err(ComputeError::InvalidConfig(
            "embedding_length must be divisible by head_count or key_length must be set",
        ));
    }
    let expected_batch_len = batch_size.saturating_mul(hidden_dim);
    if hidden_batch.len() != expected_batch_len {
        return Err(ComputeError::DimensionMismatch {
            context: "forward_layer_batch hidden_batch",
            expected: expected_batch_len,
            actual: hidden_batch.len(),
        });
    }

    // If this layer uses MoE or fused QKV, execute each token on the already-loaded `layer` in RAM
    // (still 1 single NVMe layer read across all `batch_size` tokens!).
    if find_2d_tensor(index, layer, LayerTensorRole::FfnGateInp).is_some()
        || find_2d_tensor(index, layer, LayerTensorRole::AttnQkv).is_some()
    {
        let mut last_report = None;
        let mut total_attn = Duration::ZERO;
        let mut total_ffn = Duration::ZERO;
        let mut total_hits = 0usize;
        let mut total_misses = 0usize;
        for b in 0..batch_size {
            let slice = &mut hidden_batch[b * hidden_dim..(b + 1) * hidden_dim];
            let rep = forward_layer(
                engine,
                index,
                arch,
                layer,
                start_pos + b,
                slice,
                kv_cache,
                moe_store.as_deref_mut(),
                scratch,
            )?;
            total_attn += rep.attn_duration;
            total_ffn += rep.ffn_duration;
            total_hits += rep.moe_cache_hits;
            total_misses += rep.moe_cache_misses;
            last_report = Some(rep);
        }
        let mut rep = last_report.unwrap();
        rep.attn_duration = total_attn;
        rep.ffn_duration = total_ffn;
        rep.moe_cache_hits = total_hits;
        rep.moe_cache_misses = total_misses;
        return Ok(rep);
    }

    let head_dim = arch.effective_head_dim().ok_or(ComputeError::InvalidConfig(
        "embedding_length must be divisible by head_count or key_length must be set",
    ))?;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let eps = arch.rms_norm_eps.unwrap_or(1e-5);
    let layer_idx = layer.layer_index;
    let freq_base = arch.layer_rope_freq_base(layer_idx);
    let rope_scaling = rope_scaling_for_arch(arch);
    let rope_dim = arch
        .rope_dimension_count
        .map(|d| (d as usize).clamp(2, head_dim))
        .unwrap_or(head_dim);
    let rope_style = RopeStyle::for_architecture(&arch.architecture);

    // -----------------------------------------------------------------------
    // 1. Batched Pre-Attention RMSNorm + Batched Q/K/V GEMM (`matmul`)
    // -----------------------------------------------------------------------
    let attn_start = Instant::now();
    let attn_norm_w = find_1d_tensor(index, layer, LayerTensorRole::AttnNorm, false).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnNorm,
        },
    )?;
    dequantize_1d_into(attn_norm_w, &mut scratch.tmp_1d)?;

    scratch.normed.resize(batch_size * hidden_dim, 0.0);
    for b in 0..batch_size {
        rms_norm(
            &mut scratch.normed[b * hidden_dim..(b + 1) * hidden_dim],
            &hidden_batch[b * hidden_dim..(b + 1) * hidden_dim],
            &scratch.tmp_1d,
            eps,
        )?;
    }

    let wq = find_2d_tensor(index, layer, LayerTensorRole::AttnQ).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnQ,
        },
    )?;
    let wk = find_2d_tensor(index, layer, LayerTensorRole::AttnK).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnK,
        },
    )?;
    let wv = find_2d_tensor(index, layer, LayerTensorRole::AttnV).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnV,
        },
    )?;

    scratch.q.resize(batch_size * q_dim, 0.0);
    scratch.k.resize(batch_size * kv_dim, 0.0);
    scratch.v.resize(batch_size * kv_dim, 0.0);

    let mut qkv_batch_tasks = [
        CudaMatmulTask {
            weight_bytes: wq.bytes,
            weight_type: wq.ggml_type,
            n_rows: wq.n_rows,
            out_batch: &mut scratch.q,
        },
        CudaMatmulTask {
            weight_bytes: wk.bytes,
            weight_type: wk.ggml_type,
            n_rows: wk.n_rows,
            out_batch: &mut scratch.k,
        },
        CudaMatmulTask {
            weight_bytes: wv.bytes,
            weight_type: wv.ggml_type,
            n_rows: wv.n_rows,
            out_batch: &mut scratch.v,
        },
    ];
    engine.matmul_group(wq.n_cols, &scratch.normed, batch_size, &mut qkv_batch_tasks)?;
    if let Some(bq) = find_1d_tensor(index, layer, LayerTensorRole::AttnQ, true) {
        dequantize_1d_into(bq, &mut scratch.tmp_1d)?;
        for b in 0..batch_size {
            add_assign(&mut scratch.q[b * q_dim..(b + 1) * q_dim], &scratch.tmp_1d)?;
        }
    }
    if let Some(bk) = find_1d_tensor(index, layer, LayerTensorRole::AttnK, true) {
        dequantize_1d_into(bk, &mut scratch.tmp_1d)?;
        for b in 0..batch_size {
            add_assign(&mut scratch.k[b * kv_dim..(b + 1) * kv_dim], &scratch.tmp_1d)?;
        }
    }
    if let Some(bv) = find_1d_tensor(index, layer, LayerTensorRole::AttnV, true) {
        dequantize_1d_into(bv, &mut scratch.tmp_1d)?;
        for b in 0..batch_size {
            add_assign(&mut scratch.v[b * kv_dim..(b + 1) * kv_dim], &scratch.tmp_1d)?;
        }
    }

    if let Some(q_norm_w) = find_1d_tensor(index, layer, LayerTensorRole::AttnQNorm, false) {
        dequantize_1d_into(q_norm_w, &mut scratch.tmp_1d)?;
        for b in 0..batch_size {
            rms_norm_heads_inplace(
                &mut scratch.q[b * q_dim..(b + 1) * q_dim],
                n_heads,
                head_dim,
                &scratch.tmp_1d,
                eps,
            )?;
        }
    }
    if let Some(k_norm_w) = find_1d_tensor(index, layer, LayerTensorRole::AttnKNorm, false) {
        dequantize_1d_into(k_norm_w, &mut scratch.tmp_1d)?;
        for b in 0..batch_size {
            rms_norm_heads_inplace(
                &mut scratch.k[b * kv_dim..(b + 1) * kv_dim],
                n_kv_heads,
                head_dim,
                &scratch.tmp_1d,
                eps,
            )?;
        }
    }

    scratch.attn_out.resize(batch_size * q_dim, 0.0);

    for b in 0..batch_size {
        let pos = start_pos + b;
        let q_b = &mut scratch.q[b * q_dim..(b + 1) * q_dim];
        let k_b = &mut scratch.k[b * kv_dim..(b + 1) * kv_dim];
        let v_b = &scratch.v[b * kv_dim..(b + 1) * kv_dim];

        apply_rope_yarn_inplace(
            q_b,
            n_heads,
            head_dim,
            rope_dim,
            pos,
            freq_base,
            rope_scaling,
            rope_style,
        )?;
        apply_rope_yarn_inplace(
            k_b,
            n_kv_heads,
            head_dim,
            rope_dim,
            pos,
            freq_base,
            rope_scaling,
            rope_style,
        )?;
        kv_cache.append(layer_idx as usize, pos, k_b, v_b)?;
        engine.flash_attention_gqa_with_scale(
            kv_cache,
            layer_idx as usize,
            pos,
            q_b,
            n_heads,
            arch.attn_logit_softcapping,
            arch.layer_sliding_window(layer_idx),
            arch.attn_scale,
            &mut scratch.attn_out[b * q_dim..(b + 1) * q_dim],
        )?;
    }

    let wo = find_2d_tensor(index, layer, LayerTensorRole::AttnOutput).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnOutput,
        },
    )?;
    scratch.proj_out.resize(batch_size * hidden_dim, 0.0);
    engine.matmul(
        wo.bytes,
        wo.ggml_type,
        wo.n_rows,
        wo.n_cols,
        &scratch.attn_out,
        batch_size,
        &mut scratch.proj_out,
    )?;
    if let Some(bo) = find_1d_tensor(index, layer, LayerTensorRole::AttnOutput, true) {
        dequantize_1d_into(bo, &mut scratch.tmp_1d)?;
        for b in 0..batch_size {
            add_assign(
                &mut scratch.proj_out[b * hidden_dim..(b + 1) * hidden_dim],
                &scratch.tmp_1d,
            )?;
        }
    }
    if let Some(post_attn_w) = find_1d_tensor(index, layer, LayerTensorRole::AttnPostNorm, false) {
        dequantize_1d_into(post_attn_w, &mut scratch.tmp_1d)?;
        scratch.normed.copy_from_slice(&scratch.proj_out);
        for b in 0..batch_size {
            rms_norm(
                &mut scratch.proj_out[b * hidden_dim..(b + 1) * hidden_dim],
                &scratch.normed[b * hidden_dim..(b + 1) * hidden_dim],
                &scratch.tmp_1d,
                eps,
            )?;
        }
    }

    add_assign(hidden_batch, &scratch.proj_out)?;
    let attn_duration = attn_start.elapsed();

    // -----------------------------------------------------------------------
    // 2. Batched Pre-FFN RMSNorm + Batched Dense SwiGLU GEMM (`matmul`)
    // -----------------------------------------------------------------------
    let ffn_start = Instant::now();
    let ffn_norm_w = find_1d_tensor(index, layer, LayerTensorRole::FfnNorm, false).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::FfnNorm,
        },
    )?;
    dequantize_1d_into(ffn_norm_w, &mut scratch.tmp_1d)?;
    for b in 0..batch_size {
        rms_norm(
            &mut scratch.normed[b * hidden_dim..(b + 1) * hidden_dim],
            &hidden_batch[b * hidden_dim..(b + 1) * hidden_dim],
            &scratch.tmp_1d,
            eps,
        )?;
    }

    let w_gate = find_2d_tensor(index, layer, LayerTensorRole::FfnGate).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::FfnGate,
        },
    )?;
    let w_up = find_2d_tensor(index, layer, LayerTensorRole::FfnUp).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::FfnUp,
        },
    )?;
    let w_down = find_2d_tensor(index, layer, LayerTensorRole::FfnDown).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::FfnDown,
        },
    )?;

    let ffn_dim = w_gate.n_rows;
    scratch.gate.resize(batch_size * ffn_dim, 0.0);
    scratch.up.resize(batch_size * ffn_dim, 0.0);
    scratch.ffn_out.resize(batch_size * hidden_dim, 0.0);

    let mut ffn_gu_batch_tasks = [
        CudaMatmulTask {
            weight_bytes: w_gate.bytes,
            weight_type: w_gate.ggml_type,
            n_rows: w_gate.n_rows,
            out_batch: &mut scratch.gate,
        },
        CudaMatmulTask {
            weight_bytes: w_up.bytes,
            weight_type: w_up.ggml_type,
            n_rows: w_up.n_rows,
            out_batch: &mut scratch.up,
        },
    ];
    engine.matmul_group(w_gate.n_cols, &scratch.normed, batch_size, &mut ffn_gu_batch_tasks)?;
    if arch.uses_geglu() {
        geglu_inplace(&mut scratch.gate, &scratch.up)?;
    } else {
        swiglu_inplace(&mut scratch.gate, &scratch.up)?;
    }
    engine.matmul(
        w_down.bytes,
        w_down.ggml_type,
        w_down.n_rows,
        w_down.n_cols,
        &scratch.gate,
        batch_size,
        &mut scratch.ffn_out,
    )?;

    if let Some(post_ffn_w) = find_1d_tensor(index, layer, LayerTensorRole::FfnPostNorm, false) {
        dequantize_1d_into(post_ffn_w, &mut scratch.tmp_1d)?;
        scratch.normed.copy_from_slice(&scratch.ffn_out);
        for b in 0..batch_size {
            rms_norm(
                &mut scratch.ffn_out[b * hidden_dim..(b + 1) * hidden_dim],
                &scratch.normed[b * hidden_dim..(b + 1) * hidden_dim],
                &scratch.tmp_1d,
                eps,
            )?;
        }
    }

    add_assign(hidden_batch, &scratch.ffn_out)?;
    let ffn_duration = ffn_start.elapsed();

    Ok(LayerForwardReport {
        layer_index: layer_idx,
        used_moe: false,
        selected_experts: Vec::new(),
        moe_cache_hits: 0,
        moe_cache_misses: 0,
        attn_duration,
        ffn_duration,
    })
}

/// Applies final `output_norm` RMSNorm and projects `hidden` through the LM head (`output.weight`)
/// to produce vocabulary `logits`.
#[allow(clippy::too_many_arguments)]
pub fn forward_lm_head(
    engine: &ComputeEngine,
    hidden: &[f32],
    output_norm_bytes: &[u8],
    output_norm_type: GgmlType,
    lm_head_bytes: &[u8],
    lm_head_type: GgmlType,
    vocab_size: usize,
    eps: f32,
    scratch: &mut TransformerScratch,
    logits_out: &mut [f32],
) -> Result<()> {
    forward_lm_head_with_softcap(
        engine,
        hidden,
        output_norm_bytes,
        output_norm_type,
        lm_head_bytes,
        lm_head_type,
        vocab_size,
        eps,
        None,
        scratch,
        logits_out,
    )
}

/// Applies final `output_norm` RMSNorm, projects through the LM head, and applies optional
/// Gemma-2 final logit soft-capping (`final_logit_softcap`).
#[allow(clippy::too_many_arguments)]
pub fn forward_lm_head_with_softcap(
    engine: &ComputeEngine,
    hidden: &[f32],
    output_norm_bytes: &[u8],
    output_norm_type: GgmlType,
    lm_head_bytes: &[u8],
    lm_head_type: GgmlType,
    vocab_size: usize,
    eps: f32,
    final_logit_softcap: Option<f32>,
    scratch: &mut TransformerScratch,
    logits_out: &mut [f32],
) -> Result<()> {
    let hidden_dim = hidden.len();
    scratch.tmp_1d.resize(hidden_dim, 0.0);
    dequantize_row(output_norm_bytes, output_norm_type, &mut scratch.tmp_1d)?;

    scratch.normed.resize(hidden_dim, 0.0);
    rms_norm(&mut scratch.normed, hidden, &scratch.tmp_1d, eps)?;

    engine.matvec(
        lm_head_bytes,
        lm_head_type,
        vocab_size,
        hidden_dim,
        &scratch.normed,
        logits_out,
    )?;

    if let Some(cap) = final_logit_softcap {
        softcap_logits_inplace(logits_out, cap);
    }
    Ok(())
}

/// Returns `true` if `layer` is eligible for zero-sync single-stream GPU-resident execution on `engine`.
pub fn can_use_gpu_resident_layer(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
) -> bool {
    if !engine.has_cuda_gpu()
        || arch.attn_logit_softcapping.is_some()
        || arch.attn_scale.is_some()
        || arch.has_yarn_rope()
        || arch.uses_geglu()
    {
        return false;
    }
    let Some(head_dim) = arch.effective_head_dim() else {
        return false;
    };
    if head_dim == 0 || head_dim > 256 || (head_dim & 1) != 0 {
        return false;
    }
    if find_2d_tensor(index, layer, LayerTensorRole::FfnGateInp).is_some()
        || find_2d_tensor(index, layer, LayerTensorRole::AttnQkv).is_some()
        || find_1d_tensor(index, layer, LayerTensorRole::AttnPostNorm, false).is_some()
        || find_1d_tensor(index, layer, LayerTensorRole::FfnPostNorm, false).is_some()
    {
        return false;
    }
    if find_1d_tensor(index, layer, LayerTensorRole::AttnNorm, false).is_none()
        || find_1d_tensor(index, layer, LayerTensorRole::FfnNorm, false).is_none()
    {
        return false;
    }
    let required_2d = [
        LayerTensorRole::AttnQ,
        LayerTensorRole::AttnK,
        LayerTensorRole::AttnV,
        LayerTensorRole::AttnOutput,
        LayerTensorRole::FfnGate,
        LayerTensorRole::FfnUp,
        LayerTensorRole::FfnDown,
    ];
    for role in required_2d {
        let Some(m) = find_2d_tensor(index, layer, role) else {
            return false;
        };
        if !engine.supports_gpu_type(m.ggml_type) {
            return false;
        }
    }
    true
}

/// Executes a complete dense Pre-Norm Transformer decoder block entirely inside GPU VRAM on a
/// single non-blocking CUDA stream (**zero CPU↔GPU transfers and zero intermediate syncs**).
///
/// Caller must bracket a stack of layers with [`ComputeEngine::gpu_begin_forward`] and
/// [`ComputeEngine::gpu_finish_forward`].
#[allow(clippy::too_many_arguments)]
pub fn forward_layer_gpu_resident(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    start_pos: usize,
    batch_size: usize,
) -> Result<LayerForwardReport> {
    let hidden_dim = arch
        .embedding_length
        .ok_or(ComputeError::InvalidConfig(
            "ModelArchMeta missing embedding_length",
        ))? as usize;
    let n_heads = arch
        .head_count
        .ok_or(ComputeError::InvalidConfig(
            "ModelArchMeta missing head_count",
        ))? as usize;
    let n_kv_heads = arch.head_count_kv.unwrap_or(n_heads as u32) as usize;
    let head_dim = arch.effective_head_dim().ok_or(ComputeError::InvalidConfig(
        "embedding_length must be divisible by head_count or key_length must be set",
    ))?;
    let layer_idx = layer.layer_index;
    let eps = arch.rms_norm_eps.unwrap_or(1e-5);
    let freq_base = arch.layer_rope_freq_base(layer_idx);
    let rope_scaling = rope_scaling_for_arch(arch);
    let rope_dim = arch
        .rope_dimension_count
        .map(|d| (d as usize).clamp(2, head_dim))
        .unwrap_or(head_dim);
    let is_neox = matches!(
        RopeStyle::for_architecture(&arch.architecture),
        RopeStyle::NeoX
    );

    fn to_mat(m: LayerMatrix<'_>) -> GpuMatrixRef<'_> {
        GpuMatrixRef {
            bytes: m.bytes,
            ggml_type: m.ggml_type,
            n_rows: m.n_rows,
            n_cols: m.n_cols,
        }
    }
    fn to_vec(v: LayerVector<'_>) -> GpuVectorRef<'_> {
        GpuVectorRef {
            bytes: v.bytes,
            ggml_type: v.ggml_type,
            len: v.len,
        }
    }

    let attn_norm = find_1d_tensor(index, layer, LayerTensorRole::AttnNorm, false).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnNorm,
        },
    )?;
    let wq = find_2d_tensor(index, layer, LayerTensorRole::AttnQ).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnQ,
        },
    )?;
    let wk = find_2d_tensor(index, layer, LayerTensorRole::AttnK).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnK,
        },
    )?;
    let wv = find_2d_tensor(index, layer, LayerTensorRole::AttnV).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnV,
        },
    )?;
    let wo = find_2d_tensor(index, layer, LayerTensorRole::AttnOutput).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnOutput,
        },
    )?;
    let ffn_norm = find_1d_tensor(index, layer, LayerTensorRole::FfnNorm, false).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::FfnNorm,
        },
    )?;
    let w_gate = find_2d_tensor(index, layer, LayerTensorRole::FfnGate).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::FfnGate,
        },
    )?;
    let w_up = find_2d_tensor(index, layer, LayerTensorRole::FfnUp).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::FfnUp,
        },
    )?;
    let w_down = find_2d_tensor(index, layer, LayerTensorRole::FfnDown).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::FfnDown,
        },
    )?;

    let params = GpuDenseLayerParams {
        layer_idx: layer_idx as usize,
        start_pos,
        batch_size,
        hidden_dim,
        n_heads,
        n_kv_heads,
        head_dim,
        rope_dim,
        freq_base,
        freq_scale: rope_scaling.freq_scale,
        is_neox,
        eps,
        attn_norm: to_vec(attn_norm),
        wq: to_mat(wq),
        wk: to_mat(wk),
        wv: to_mat(wv),
        bq: find_1d_tensor(index, layer, LayerTensorRole::AttnQ, true).map(to_vec),
        bk: find_1d_tensor(index, layer, LayerTensorRole::AttnK, true).map(to_vec),
        bv: find_1d_tensor(index, layer, LayerTensorRole::AttnV, true).map(to_vec),
        q_norm: find_1d_tensor(index, layer, LayerTensorRole::AttnQNorm, false).map(to_vec),
        k_norm: find_1d_tensor(index, layer, LayerTensorRole::AttnKNorm, false).map(to_vec),
        wo: to_mat(wo),
        bo: find_1d_tensor(index, layer, LayerTensorRole::AttnOutput, true).map(to_vec),
        ffn_norm: to_vec(ffn_norm),
        w_gate: to_mat(w_gate),
        w_up: to_mat(w_up),
        w_down: to_mat(w_down),
    };

    let t0 = Instant::now();
    engine.gpu_forward_dense_layer(&params)?;
    let elapsed = t0.elapsed();

    Ok(LayerForwardReport {
        layer_index: layer_idx,
        used_moe: false,
        selected_experts: Vec::new(),
        moe_cache_hits: 0,
        moe_cache_misses: 0,
        attn_duration: elapsed,
        ffn_duration: Duration::ZERO,
    })
}

fn find_2d_tensor<'a>(
    index: &GgufIndex,
    layer: &'a LoadedLayer,
    role: LayerTensorRole,
) -> Option<LayerMatrix<'a>> {
    for (slice, bytes) in layer.iter_tensors() {
        if slice.role != role {
            continue;
        }
        let tensor = &index.tensors[slice.tensor_index];
        if tensor.name.ends_with(".bias") {
            continue;
        }
        let shape = tensor.shape();
        if shape.len() >= 2 {
            return Some(LayerMatrix {
                bytes,
                ggml_type: tensor.dtype,
                n_cols: shape[0] as usize,
                n_rows: shape[1] as usize,
            });
        }
    }
    None
}

fn find_1d_tensor<'a>(
    index: &GgufIndex,
    layer: &'a LoadedLayer,
    role: LayerTensorRole,
    is_bias: bool,
) -> Option<LayerVector<'a>> {
    for (slice, bytes) in layer.iter_tensors() {
        if slice.role != role {
            continue;
        }
        let tensor = &index.tensors[slice.tensor_index];
        if tensor.name.ends_with(".bias") != is_bias {
            continue;
        }
        let shape = tensor.shape();
        if shape.len() == 1 {
            return Some(LayerVector {
                bytes,
                ggml_type: tensor.dtype,
                len: shape[0] as usize,
            });
        }
    }
    None
}

fn find_shared_expert_tensors<'a>(
    index: &GgufIndex,
    layer: &'a LoadedLayer,
) -> Option<(LayerMatrix<'a>, LayerMatrix<'a>, LayerMatrix<'a>)> {
    let mut gate = None;
    let mut up = None;
    let mut down = None;
    for (slice, bytes) in layer.iter_tensors() {
        if slice.role != LayerTensorRole::FfnSharedExpert {
            continue;
        }
        let tensor = &index.tensors[slice.tensor_index];
        if tensor.name.ends_with(".bias") {
            continue;
        }
        let shape = tensor.shape();
        if shape.len() < 2 {
            continue;
        }
        let mat = LayerMatrix {
            bytes,
            ggml_type: tensor.dtype,
            n_cols: shape[0] as usize,
            n_rows: shape[1] as usize,
        };
        if tensor.name.contains("ffn_gate") {
            gate = Some(mat);
        } else if tensor.name.contains("ffn_up") {
            up = Some(mat);
        } else if tensor.name.contains("ffn_down") {
            down = Some(mat);
        }
    }
    Some((gate?, up?, down?))
}

fn dequantize_1d_into(vec_t: LayerVector<'_>, dst: &mut Vec<f32>) -> Result<()> {
    dst.resize(vec_t.len, 0.0);
    dequantize_row(vec_t.bytes, vec_t.ggml_type, dst)
}
