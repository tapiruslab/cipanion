//! End-to-end Transformer decoder block executor wired directly into `LoadedLayer` & `MoeExpertStore`.

use std::time::{Duration, Instant};

use cipanion_core::{GgmlType, GgufIndex, LayerTensorRole, ModelArchMeta};
use cipanion_io_streamer::{LoadedLayer, MoeExpertStore};

use crate::backend::ComputeEngine;
use crate::error::{ComputeError, Result};
use crate::kv_cache::KvCache;
use crate::moe::{SelectedExpert, resolve_expert_ffn_weights, route_top_k};
use crate::ops::{
    RopeStyle, add_assign, add_scaled_assign, apply_rope_inplace, rms_norm, swiglu_inplace,
};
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
    /// Pre-allocates scratch buffers sized for `arch` and `max_seq_len`.
    pub fn for_arch(arch: &ModelArchMeta, max_seq_len: usize) -> Self {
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
            attn_scores: vec![0.0; max_seq_len],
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
    if n_heads == 0 || hidden_dim % n_heads != 0 {
        return Err(ComputeError::InvalidConfig(
            "embedding_length must be divisible by head_count",
        ));
    }
    if hidden.len() != hidden_dim {
        return Err(ComputeError::DimensionMismatch {
            context: "forward_layer hidden state",
            expected: hidden_dim,
            actual: hidden.len(),
        });
    }

    let head_dim = hidden_dim / n_heads;
    let kv_dim = n_kv_heads * head_dim;
    let eps = arch.rms_norm_eps.unwrap_or(1e-5);
    let freq_base = arch.rope_freq_base.unwrap_or(10_000.0);
    let rope_style = RopeStyle::for_architecture(&arch.architecture);
    let layer_idx = layer.layer_index;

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

    scratch.q.resize(hidden_dim, 0.0);
    scratch.k.resize(kv_dim, 0.0);
    scratch.v.resize(kv_dim, 0.0);

    if let Some(qkv_w) = find_2d_tensor(index, layer, LayerTensorRole::AttnQkv) {
        let total_qkv = hidden_dim + 2 * kv_dim;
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
        scratch.q.copy_from_slice(&scratch.qkv_fused[..hidden_dim]);
        scratch
            .k
            .copy_from_slice(&scratch.qkv_fused[hidden_dim..hidden_dim + kv_dim]);
        scratch
            .v
            .copy_from_slice(&scratch.qkv_fused[hidden_dim + kv_dim..total_qkv]);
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

        engine.matvec(
            wq.bytes,
            wq.ggml_type,
            wq.n_rows,
            wq.n_cols,
            &scratch.normed,
            &mut scratch.q,
        )?;
        if let Some(bq) = find_1d_tensor(index, layer, LayerTensorRole::AttnQ, true) {
            dequantize_1d_into(bq, &mut scratch.tmp_1d)?;
            add_assign(&mut scratch.q, &scratch.tmp_1d)?;
        }

        engine.matvec(
            wk.bytes,
            wk.ggml_type,
            wk.n_rows,
            wk.n_cols,
            &scratch.normed,
            &mut scratch.k,
        )?;
        if let Some(bk) = find_1d_tensor(index, layer, LayerTensorRole::AttnK, true) {
            dequantize_1d_into(bk, &mut scratch.tmp_1d)?;
            add_assign(&mut scratch.k, &scratch.tmp_1d)?;
        }

        engine.matvec(
            wv.bytes,
            wv.ggml_type,
            wv.n_rows,
            wv.n_cols,
            &scratch.normed,
            &mut scratch.v,
        )?;
        if let Some(bv) = find_1d_tensor(index, layer, LayerTensorRole::AttnV, true) {
            dequantize_1d_into(bv, &mut scratch.tmp_1d)?;
            add_assign(&mut scratch.v, &scratch.tmp_1d)?;
        }
    }

    apply_rope_inplace(&mut scratch.q, n_heads, head_dim, pos, freq_base, rope_style)?;
    apply_rope_inplace(
        &mut scratch.k,
        n_kv_heads,
        head_dim,
        pos,
        freq_base,
        rope_style,
    )?;

    kv_cache.append(layer_idx as usize, pos, &scratch.k, &scratch.v)?;

    scratch.attn_out.resize(hidden_dim, 0.0);
    if scratch.attn_scores.len() < pos + 1 {
        scratch.attn_scores.resize(pos + 1, 0.0);
    }
    kv_cache.compute_gqa_attention(
        layer_idx as usize,
        pos,
        &scratch.q,
        n_heads,
        &mut scratch.attn_out,
        &mut scratch.attn_scores,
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

        engine.matvec(
            w_gate.bytes,
            w_gate.ggml_type,
            w_gate.n_rows,
            w_gate.n_cols,
            &scratch.normed,
            &mut scratch.gate,
        )?;
        engine.matvec(
            w_up.bytes,
            w_up.ggml_type,
            w_up.n_rows,
            w_up.n_cols,
            &scratch.normed,
            &mut scratch.up,
        )?;
        swiglu_inplace(&mut scratch.gate, &scratch.up)?;
        engine.matvec(
            w_down.bytes,
            w_down.ggml_type,
            w_down.n_rows,
            w_down.n_cols,
            &scratch.gate,
            &mut scratch.ffn_out,
        )?;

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
    )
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
