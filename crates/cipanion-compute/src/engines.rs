//! Dedicated execution engines for next-generation GGUF architectures:
//! - DeepSeek Native Multi-Head Latent Attention (MLA: absorbed `wk_b`/`wv_b` & unsplit `wkv_b`)
//! - Alibaba Qwen 3.5 / Qwen3-Next Gated DeltaNet linear attention layers
//! - NVIDIA Nemotron-H & Mamba-2 Selective State Space / Hybrid ReLU² blocks
//! - Google Gemma 4 / EmbeddingGemma 1 & 2 bidirectional attention, Per-Layer Embeddings (PLE),
//!   and dual-branch MoE layers.

use std::time::{Duration, Instant};

use cipanion_core::{GgmlType, GgufIndex, LayerTensorRole, ModelArchMeta};
use cipanion_io_streamer::{LoadedLayer, MoeExpertStore};

use crate::backend::ComputeEngine;
use crate::cuda::CudaMatmulTask;
use crate::error::{ComputeError, Result};
use crate::executor::{ForwardLayerContext, LayerForwardReport, TransformerScratch};
use crate::kv_cache::KvCache;
use crate::moe::{
    ExpertGatingFunc, maybe_apply_cache_route_affinity, next_two_moe_layers,
    resolve_expert_ffn_weights, route_top_k_ex,
};
use crate::nextgen::{SparseIndexerCache, dsa_select_positions};
use crate::ops::{
    RopeScalingCfg, RopeStyle, add_assign, add_scaled_assign, apply_rope_yarn_inplace,
    geglu_inplace, gelu_tanh, l2_norm_heads_inplace, relu_sqr_inplace, rms_norm,
    rms_norm_heads_inplace, rms_norm_heads_unweighted_inplace, rms_norm_unweighted_inplace,
    sigmoid, silu, softplus, swiglu_inplace, swiglu_oai_inplace,
};
use crate::quant::{dequantize_row, dot_f32, row_byte_size};
use crate::recurrent::{
    chunked_gated_delta_net_prefill, chunked_mamba2_ssd_prefill, step_causal_conv1d_silu,
    step_gated_delta_net, step_mamba2_scan,
};

#[derive(Debug, Clone, Copy)]
pub(crate) struct LayerMatrix<'a> {
    pub bytes: &'a [u8],
    pub ggml_type: GgmlType,
    pub n_rows: usize,
    pub n_cols: usize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct LayerTensor3D<'a> {
    pub bytes: &'a [u8],
    pub ggml_type: GgmlType,
    pub dim0: usize,
    pub dim1: usize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct LayerVector<'a> {
    pub bytes: &'a [u8],
    pub ggml_type: GgmlType,
    pub len: usize,
}

#[inline]
pub fn rope_scaling_for_arch(arch: &ModelArchMeta) -> RopeScalingCfg {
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

pub(crate) fn find_2d_tensor<'a>(
    index: &GgufIndex,
    layer: &'a LoadedLayer,
    role: LayerTensorRole,
) -> Option<LayerMatrix<'a>> {
    for (slice, bytes) in layer.iter_tensors() {
        if slice.role != role {
            continue;
        }
        let tensor = &index.tensors[slice.tensor_index];
        if tensor.name.ends_with(".bias") || tensor.name.ends_with(".scale") {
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

pub(crate) fn find_3d_tensor<'a>(
    index: &GgufIndex,
    layer: &'a LoadedLayer,
    role: LayerTensorRole,
) -> Option<LayerTensor3D<'a>> {
    for (slice, bytes) in layer.iter_tensors() {
        if slice.role != role {
            continue;
        }
        let tensor = &index.tensors[slice.tensor_index];
        if tensor.name.ends_with(".bias") || tensor.name.ends_with(".scale") {
            continue;
        }
        let shape = tensor.shape();
        if shape.len() >= 3 {
            return Some(LayerTensor3D {
                bytes,
                ggml_type: tensor.dtype,
                dim0: shape[0] as usize,
                dim1: shape[1] as usize,
            });
        }
    }
    None
}

pub(crate) fn find_1d_tensor<'a>(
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
        if tensor.name.ends_with(".scale") {
            continue;
        }
        if tensor.name.ends_with(".bias") != is_bias {
            continue;
        }
        let shape = tensor.shape();
        if shape.len() == 1 || (shape.len() == 2 && shape[0] == 1) {
            let len = if shape.len() == 1 {
                shape[0] as usize
            } else {
                shape[1] as usize
            };
            return Some(LayerVector {
                bytes,
                ggml_type: tensor.dtype,
                len,
            });
        }
    }
    None
}

/// Finds a 1D tensor regardless of suffix (`.weight`, `.bias`, `.scale`, or bare name like `ssm_a` / `ssm_d`),
/// optionally flattening `[a, b]` tensors (such as `ssm_a [1, n_head]` or `ssm_norm [d_inner/g, g]`).
pub(crate) fn find_any_vector_tensor<'a>(
    index: &GgufIndex,
    layer: &'a LoadedLayer,
    role: LayerTensorRole,
    required_suffix: Option<&str>,
) -> Option<LayerVector<'a>> {
    for (slice, bytes) in layer.iter_tensors() {
        if slice.role != role {
            continue;
        }
        let tensor = &index.tensors[slice.tensor_index];
        if let Some(suf) = required_suffix
            && !tensor.name.ends_with(suf)
        {
            continue;
        }
        let total_elems: usize = tensor
            .shape()
            .iter()
            .copied()
            .fold(1u64, |a, b| a.saturating_mul(b)) as usize;
        if total_elems > 0 {
            return Some(LayerVector {
                bytes,
                ggml_type: tensor.dtype,
                len: total_elems,
            });
        }
    }
    None
}

pub(crate) fn find_shared_expert_tensors<'a>(
    index: &GgufIndex,
    layer: &'a LoadedLayer,
) -> Option<(Option<LayerMatrix<'a>>, LayerMatrix<'a>, LayerMatrix<'a>)> {
    let mut gate = None;
    let mut up = None;
    let mut down = None;
    for (slice, bytes) in layer.iter_tensors() {
        if slice.role != LayerTensorRole::FfnSharedExpert {
            continue;
        }
        let tensor = &index.tensors[slice.tensor_index];
        if tensor.name.ends_with(".bias") || tensor.name.ends_with(".scale") {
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
    Some((gate, up?, down?))
}

pub(crate) fn dequantize_1d_into(vec_t: LayerVector<'_>, dst: &mut Vec<f32>) -> Result<()> {
    dst.resize(vec_t.len, 0.0);
    dequantize_row(vec_t.bytes, vec_t.ggml_type, dst)
}

/// Returns `true` if `arch` / `layer` uses a non-standard execution path that must bypass
/// the legacy standard-GQA batched GEMM or GPU-resident CUDA path.
pub(crate) fn uses_nextgen_layer_path(
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
) -> bool {
    if arch.uses_hyper_connections()
        || arch.is_sparse_indexer_layer(layer.layer_index)
        || arch.is_ple_hash_layer(layer.layer_index)
    {
        return true;
    }
    let a = arch.architecture.as_str();
    if matches!(
        a,
        "llama4"
            | "gpt-oss"
            | "gemma4"
            | "gemma4-assistant"
            | "gemma-embedding"
            | "gemma-embedding2"
            | "deepseek2"
            | "deepseek32"
            | "deepseek4"
            | "deepseek41"
            | "glm4"
            | "glm4moe"
            | "glm-dsa"
            | "glm5-next"
            | "mistral4"
            | "mistral-large4"
            | "kimi-linear"
            | "kimi-k3"
            | "kimi-k31"
            | "minimax-m2"
            | "minimax-m3"
            | "mimo2"
            | "step35"
            | "qwen35"
            | "qwen35moe"
            | "qwen3next"
            | "qwen4exp"
            | "nemotron_h"
            | "nemotron_h_moe"
            | "mamba2"
    ) {
        return true;
    }
    find_2d_tensor(index, layer, LayerTensorRole::AttnKvAMqa).is_some()
        || find_2d_tensor(index, layer, LayerTensorRole::SsmIn).is_some()
        || find_2d_tensor(index, layer, LayerTensorRole::SsmOut).is_some()
        || find_1d_tensor(index, layer, LayerTensorRole::AttnSinks, false).is_some()
        || find_2d_tensor(index, layer, LayerTensorRole::PerLayerInpGate).is_some()
}

/// Batched Chunked Parallel Prefill executor for **Qwen 3.5 / Qwen3-Next Gated DeltaNet**
/// linear-attention layers (`can_use_gated_deltanet_batch`):
/// - Runs ALL input projections (`qkv_mixed`, `z`, `beta`, `alpha`), output projection (`ssm_out`),
///   and dense FFN (`w_gate`/`w_up`/`w_down`) via batched GEMM (`engine.matmul` / `matmul_group`)!
/// - Runs the recurrence via WY-Representation Chunked Parallel Gated DeltaNet (`C = 64`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_gated_deltanet_layer_batch(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    batch_size: usize,
    hidden_batch: &mut [f32],
    ctx: &mut ForwardLayerContext<'_>,
    scratch: &mut TransformerScratch,
) -> Result<LayerForwardReport> {
    let hidden_dim = arch
        .embedding_length
        .ok_or(ComputeError::InvalidConfig(
            "ModelArchMeta missing embedding_length",
        ))? as usize;
    let layer_idx = layer.layer_index;
    let eps = arch.rms_norm_eps.unwrap_or(1e-6);
    let head_dim = arch.ssm_state_size.unwrap_or(128) as usize;
    let n_k_heads = arch.ssm_group_count.unwrap_or(16) as usize;
    let n_v_heads = arch.ssm_time_step_rank.unwrap_or(32) as usize;
    let d_conv = arch.ssm_conv_kernel.unwrap_or(4) as usize;
    let key_dim = head_dim.saturating_mul(n_k_heads);
    let value_dim = arch
        .ssm_inner_size
        .map(|v| v as usize)
        .unwrap_or(head_dim.saturating_mul(n_v_heads));
    let head_v_dim = value_dim / n_v_heads.max(1);
    let conv_dim = 2 * key_dim + value_dim;
    if head_dim == 0 || n_k_heads == 0 || n_v_heads == 0 || head_v_dim == 0 {
        return Err(ComputeError::InvalidConfig(
            "Gated DeltaNet dimensions must be > 0",
        ));
    }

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

    // 1+2. Fused `(qkv_mixed, z, beta, alpha)` projection sharing `scratch.normed` in one GPU group.
    project_gated_deltanet_inputs(
        engine,
        index,
        layer,
        hidden_dim,
        conv_dim,
        value_dim,
        n_v_heads,
        batch_size,
        scratch,
    )?;

    for b_v in &mut scratch.aux_c {
        *b_v = sigmoid(*b_v);
    }
    let dt_bias = find_any_vector_tensor(index, layer, LayerTensorRole::SsmDt, None).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::SsmDt,
        },
    )?;
    let ssm_a = find_any_vector_tensor(index, layer, LayerTensorRole::SsmA, None).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::SsmA,
        },
    )?;
    dequantize_1d_into(dt_bias, &mut scratch.aux_e)?;
    dequantize_1d_into(ssm_a, &mut scratch.aux_f)?;
    if scratch.aux_e.len() < n_v_heads || scratch.aux_f.len() < n_v_heads {
        return Err(ComputeError::DimensionMismatch {
            context: "DeltaNet batch dt_bias / ssm_a length",
            expected: n_v_heads,
            actual: scratch.aux_e.len().min(scratch.aux_f.len()),
        });
    }
    for b in 0..batch_size {
        for h in 0..n_v_heads {
            let idx = b * n_v_heads + h;
            scratch.aux_d[idx] =
                softplus(scratch.aux_d[idx] + scratch.aux_e[h]) * scratch.aux_f[h];
        }
    }

    // 3. Causal depthwise conv1d + SiLU across `0..batch_size`, splitting directly into `q/k/v` batches.
    let conv_w_t = find_any_vector_tensor(index, layer, LayerTensorRole::SsmConv1d, Some(".weight"))
        .or_else(|| find_any_vector_tensor(index, layer, LayerTensorRole::SsmConv1d, None))
        .ok_or(ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::SsmConv1d,
        })?;
    dequantize_1d_into(conv_w_t, &mut scratch.aux_e)?;
    let has_conv_b =
        if let Some(cb) = find_1d_tensor(index, layer, LayerTensorRole::SsmConv1d, true) {
            dequantize_1d_into(cb, &mut scratch.aux_f)?;
            true
        } else {
            false
        };

    let recurrent = ctx.recurrent.as_deref_mut().ok_or(ComputeError::InvalidConfig(
        "Gated DeltaNet batch layer requires an active RecurrentStateCache",
    ))?;
    let conv_hist_len = conv_dim * d_conv.saturating_sub(1);
    let ssm_state_len = n_v_heads * head_v_dim * head_v_dim;
    let (conv_hist, ssm_state) = recurrent.layer_state_mut(layer_idx, conv_hist_len, ssm_state_len);

    scratch.ssm_conv_out.resize(conv_dim, 0.0);
    scratch.q.resize(batch_size * key_dim, 0.0);
    scratch.k.resize(batch_size * key_dim, 0.0);
    scratch.v.resize(batch_size * value_dim, 0.0);
    for b in 0..batch_size {
        step_causal_conv1d_silu(
            conv_hist,
            &scratch.aux_a[b * conv_dim..(b + 1) * conv_dim],
            &scratch.aux_e,
            if has_conv_b {
                Some(scratch.aux_f.as_slice())
            } else {
                None
            },
            d_conv,
            &mut scratch.ssm_conv_out,
        );
        l2_norm_heads_inplace(&mut scratch.ssm_conv_out[..key_dim], n_k_heads, head_dim, eps)?;
        l2_norm_heads_inplace(
            &mut scratch.ssm_conv_out[key_dim..2 * key_dim],
            n_k_heads,
            head_dim,
            eps,
        )?;
        scratch.q[b * key_dim..(b + 1) * key_dim]
            .copy_from_slice(&scratch.ssm_conv_out[..key_dim]);
        scratch.k[b * key_dim..(b + 1) * key_dim]
            .copy_from_slice(&scratch.ssm_conv_out[key_dim..2 * key_dim]);
        scratch.v[b * value_dim..(b + 1) * value_dim]
            .copy_from_slice(&scratch.ssm_conv_out[2 * key_dim..2 * key_dim + value_dim]);
    }

    // 4. Chunked WY-Form Parallel Gated DeltaNet (`C = 64`).
    scratch.attn_out.resize(batch_size * value_dim, 0.0);
    chunked_gated_delta_net_prefill(
        ssm_state,
        &scratch.q,
        &scratch.k,
        &scratch.v,
        &scratch.aux_d,
        &scratch.aux_c,
        batch_size,
        n_k_heads,
        n_v_heads,
        head_v_dim,
        &mut scratch.attn_out,
    );

    // 5. Batched Gated RMSNorm + `silu(z)` + Batched `ssm_out` GEMM.
    if let Some(norm_t) = find_any_vector_tensor(index, layer, LayerTensorRole::SsmNorm, None) {
        dequantize_1d_into(norm_t, &mut scratch.tmp_1d)?;
        if scratch.tmp_1d.len() == head_v_dim {
            for b in 0..batch_size {
                rms_norm_heads_inplace(
                    &mut scratch.attn_out[b * value_dim..(b + 1) * value_dim],
                    n_v_heads,
                    head_v_dim,
                    &scratch.tmp_1d,
                    eps,
                )?;
            }
        } else if scratch.tmp_1d.len() == value_dim {
            scratch.aux_a.resize(value_dim, 0.0);
            for b in 0..batch_size {
                let slice = &mut scratch.attn_out[b * value_dim..(b + 1) * value_dim];
                scratch.aux_a.copy_from_slice(slice);
                rms_norm(slice, &scratch.aux_a, &scratch.tmp_1d, eps)?;
            }
        }
    }
    let use_sigmoid_z = arch.uses_sigmoid_gdn_gate();
    for (o, &zv) in scratch.attn_out.iter_mut().zip(scratch.aux_b.iter()) {
        *o *= if use_sigmoid_z { sigmoid(zv) } else { silu(zv) };
    }

    let ssm_out = find_2d_tensor(index, layer, LayerTensorRole::SsmOut).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::SsmOut,
        },
    )?;
    scratch.proj_out.resize(batch_size * hidden_dim, 0.0);
    engine.matmul(
        ssm_out.bytes,
        ssm_out.ggml_type,
        ssm_out.n_rows,
        ssm_out.n_cols,
        &scratch.attn_out,
        batch_size,
        &mut scratch.proj_out,
    )?;

    let ffn_norm_opt = find_1d_tensor(index, layer, LayerTensorRole::FfnNorm, false);
    let attn_post_norm_opt = find_1d_tensor(index, layer, LayerTensorRole::AttnPostNorm, false);
    if ffn_norm_opt.is_some()
        && let Some(post_attn_w) = attn_post_norm_opt
    {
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

    // 6. Batched Dense SwiGLU/GeGLU FFN GEMM.
    let ffn_start = Instant::now();
    let pre_ffn_norm_w = ffn_norm_opt.or(attn_post_norm_opt).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::FfnNorm,
        },
    )?;
    dequantize_1d_into(pre_ffn_norm_w, &mut scratch.tmp_1d)?;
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
    engine.matmul_group(w_gate.n_cols, &scratch.normed, batch_size, &mut ffn_gu_tasks)?;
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

    Ok(LayerForwardReport {
        layer_index: layer_idx,
        used_moe: false,
        selected_experts: Vec::new(),
        moe_cache_hits: 0,
        moe_cache_misses: 0,
        attn_duration,
        ffn_duration: ffn_start.elapsed(),
    })
}

/// Batched Chunked Parallel SSD Prefill executor for **Mamba-2 / Nemotron-H** SSM & dense ReLU²
/// single-sublayer blocks (`ssm_in` + `chunked_mamba2_ssd_prefill` + `ssm_out` GEMM, or dense ReLU² GEMM).
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_mamba2_ssd_layer_batch(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    batch_size: usize,
    hidden_batch: &mut [f32],
    ctx: &mut ForwardLayerContext<'_>,
    scratch: &mut TransformerScratch,
) -> Result<LayerForwardReport> {
    let hidden_dim = arch
        .embedding_length
        .ok_or(ComputeError::InvalidConfig(
            "ModelArchMeta missing embedding_length",
        ))? as usize;
    let layer_idx = layer.layer_index;
    let eps = arch.rms_norm_eps.unwrap_or(1e-5);
    let t0 = Instant::now();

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

    if let Some(ssm_in) = find_2d_tensor(index, layer, LayerTensorRole::SsmIn) {
        let d_conv = arch.ssm_conv_kernel.unwrap_or(4) as usize;
        let d_inner = arch.ssm_inner_size.unwrap_or(hidden_dim as u32 * 2) as usize;
        let d_state = arch.ssm_state_size.unwrap_or(128) as usize;
        let n_ssm_head = arch.ssm_time_step_rank.unwrap_or(64) as usize;
        let n_group = arch.ssm_group_count.unwrap_or(8) as usize;
        let head_dim = d_inner / n_ssm_head.max(1);
        let conv_channels = d_inner + 2 * n_group * d_state;
        let grp_stride = n_group * d_state;
        if n_ssm_head == 0 || n_group == 0 || head_dim == 0 || d_state == 0 {
            return Err(ComputeError::InvalidConfig(
                "Mamba-2 batch SSM dimensions must be > 0",
            ));
        }
        let min_rows = d_inner
            .saturating_add(conv_channels)
            .saturating_add(n_ssm_head);
        if min_rows > ssm_in.n_rows {
            return Err(ComputeError::DimensionMismatch {
                context: "Mamba-2 batch ssm_in rows",
                expected: min_rows,
                actual: ssm_in.n_rows,
            });
        }

        // 1. Batched `ssm_in` GEMM across all `batch_size` tokens.
        scratch.ssm_buf.resize(batch_size * ssm_in.n_rows, 0.0);
        engine.matmul(
            ssm_in.bytes,
            ssm_in.ggml_type,
            ssm_in.n_rows,
            ssm_in.n_cols,
            &scratch.normed,
            batch_size,
            &mut scratch.ssm_buf,
        )?;
        if let Some(b_in) = find_1d_tensor(index, layer, LayerTensorRole::SsmIn, true) {
            dequantize_1d_into(b_in, &mut scratch.tmp_1d)?;
            for b in 0..batch_size {
                add_assign(
                    &mut scratch.ssm_buf[b * ssm_in.n_rows..(b + 1) * ssm_in.n_rows],
                    &scratch.tmp_1d,
                )?;
            }
        }

        // Extract `dt` batch into `aux_a` and add optional `dt_b`.
        scratch.aux_a.resize(batch_size * n_ssm_head, 0.0);
        for b in 0..batch_size {
            let row = &scratch.ssm_buf[b * ssm_in.n_rows..(b + 1) * ssm_in.n_rows];
            scratch.aux_a[b * n_ssm_head..(b + 1) * n_ssm_head].copy_from_slice(
                &row[d_inner + conv_channels..d_inner + conv_channels + n_ssm_head],
            );
        }
        if let Some(dt_b) = find_any_vector_tensor(index, layer, LayerTensorRole::SsmDt, None) {
            dequantize_1d_into(dt_b, &mut scratch.tmp_1d)?;
            for b in 0..batch_size {
                add_assign(
                    &mut scratch.aux_a[b * n_ssm_head..(b + 1) * n_ssm_head],
                    &scratch.tmp_1d,
                )?;
            }
        }

        let conv_w_t =
            find_any_vector_tensor(index, layer, LayerTensorRole::SsmConv1d, Some(".weight"))
                .or_else(|| find_any_vector_tensor(index, layer, LayerTensorRole::SsmConv1d, None))
                .ok_or(ComputeError::MissingTensor {
                    layer_index: layer_idx,
                    role: LayerTensorRole::SsmConv1d,
                })?;
        dequantize_1d_into(conv_w_t, &mut scratch.aux_b)?;
        let has_conv_b =
            if let Some(cb) = find_1d_tensor(index, layer, LayerTensorRole::SsmConv1d, true) {
                dequantize_1d_into(cb, &mut scratch.aux_c)?;
                true
            } else {
                false
            };
        let a_t = find_any_vector_tensor(index, layer, LayerTensorRole::SsmA, None).ok_or(
            ComputeError::MissingTensor {
                layer_index: layer_idx,
                role: LayerTensorRole::SsmA,
            },
        )?;
        dequantize_1d_into(a_t, &mut scratch.aux_d)?;
        scratch.aux_e.clear();
        if let Some(d_t) = find_any_vector_tensor(index, layer, LayerTensorRole::SsmD, None) {
            dequantize_1d_into(d_t, &mut scratch.aux_e)?;
        }

        let recurrent = ctx.recurrent.as_deref_mut().ok_or(ComputeError::InvalidConfig(
            "Mamba-2 batch SSD layer requires an active RecurrentStateCache",
        ))?;
        let (conv_hist, ssm_state) = recurrent.layer_state_mut(
            layer_idx,
            conv_channels * d_conv.saturating_sub(1),
            d_inner * d_state,
        );

        // 2. Causal conv1d + SiLU -> pack `x` (`scratch.q`), `B` (`scratch.k`), `C` (`scratch.v`).
        scratch.ssm_conv_out.resize(conv_channels, 0.0);
        scratch.q.resize(batch_size * d_inner, 0.0);
        scratch.k.resize(batch_size * grp_stride, 0.0);
        scratch.v.resize(batch_size * grp_stride, 0.0);
        for b in 0..batch_size {
            let row = &scratch.ssm_buf[b * ssm_in.n_rows..(b + 1) * ssm_in.n_rows];
            step_causal_conv1d_silu(
                conv_hist,
                &row[d_inner..d_inner + conv_channels],
                &scratch.aux_b,
                if has_conv_b {
                    Some(scratch.aux_c.as_slice())
                } else {
                    None
                },
                d_conv,
                &mut scratch.ssm_conv_out,
            );
            scratch.q[b * d_inner..(b + 1) * d_inner]
                .copy_from_slice(&scratch.ssm_conv_out[..d_inner]);
            scratch.k[b * grp_stride..(b + 1) * grp_stride]
                .copy_from_slice(&scratch.ssm_conv_out[d_inner..d_inner + grp_stride]);
            scratch.v[b * grp_stride..(b + 1) * grp_stride]
                .copy_from_slice(&scratch.ssm_conv_out[d_inner + grp_stride..conv_channels]);
        }

        // 3. Chunked Parallel Mamba-2 SSD (`C = 64`).
        scratch.attn_out.resize(batch_size * d_inner, 0.0);
        chunked_mamba2_ssd_prefill(
            ssm_state,
            &scratch.q,
            &scratch.aux_a,
            &scratch.aux_d,
            &scratch.k,
            &scratch.v,
            &scratch.aux_e,
            batch_size,
            n_ssm_head,
            head_dim,
            n_group,
            d_state,
            &mut scratch.attn_out,
        );

        // 4. `y *= silu(z)` + grouped RMSNorm + Batched `ssm_out` GEMM.
        for b in 0..batch_size {
            let z_b = &scratch.ssm_buf[b * ssm_in.n_rows..b * ssm_in.n_rows + d_inner];
            let y_b = &mut scratch.attn_out[b * d_inner..(b + 1) * d_inner];
            for (y, &zv) in y_b.iter_mut().zip(z_b.iter()) {
                *y *= silu(zv);
            }
        }
        if let Some(norm_t) = find_any_vector_tensor(index, layer, LayerTensorRole::SsmNorm, None) {
            dequantize_1d_into(norm_t, &mut scratch.tmp_1d)?;
            let group_size = d_inner / n_group.max(1);
            if scratch.tmp_1d.len() == d_inner {
                scratch.aux_f.resize(group_size, 0.0);
                for b in 0..batch_size {
                    let y_b = &mut scratch.attn_out[b * d_inner..(b + 1) * d_inner];
                    for g in 0..n_group {
                        let slice = &mut y_b[g * group_size..(g + 1) * group_size];
                        let w_g = &scratch.tmp_1d[g * group_size..(g + 1) * group_size];
                        scratch.aux_f.copy_from_slice(slice);
                        rms_norm(slice, &scratch.aux_f, w_g, eps)?;
                    }
                }
            } else if scratch.tmp_1d.len() == group_size {
                for b in 0..batch_size {
                    rms_norm_heads_inplace(
                        &mut scratch.attn_out[b * d_inner..(b + 1) * d_inner],
                        n_group,
                        group_size,
                        &scratch.tmp_1d,
                        eps,
                    )?;
                }
            }
        }

        let ssm_out = find_2d_tensor(index, layer, LayerTensorRole::SsmOut).ok_or(
            ComputeError::MissingTensor {
                layer_index: layer_idx,
                role: LayerTensorRole::SsmOut,
            },
        )?;
        scratch.proj_out.resize(batch_size * hidden_dim, 0.0);
        engine.matmul(
            ssm_out.bytes,
            ssm_out.ggml_type,
            ssm_out.n_rows,
            ssm_out.n_cols,
            &scratch.attn_out,
            batch_size,
            &mut scratch.proj_out,
        )?;
        if let Some(bo) = find_1d_tensor(index, layer, LayerTensorRole::SsmOut, true) {
            dequantize_1d_into(bo, &mut scratch.tmp_1d)?;
            for b in 0..batch_size {
                add_assign(
                    &mut scratch.proj_out[b * hidden_dim..(b + 1) * hidden_dim],
                    &scratch.tmp_1d,
                )?;
            }
        }
        add_assign(hidden_batch, &scratch.proj_out)?;
    } else {
        // Dense Nemotron-H ReLU² FFN block via Batched GEMM!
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
        let ffn_dim = w_up.n_rows;
        scratch.up.resize(batch_size * ffn_dim, 0.0);
        engine.matmul(
            w_up.bytes,
            w_up.ggml_type,
            w_up.n_rows,
            w_up.n_cols,
            &scratch.normed,
            batch_size,
            &mut scratch.up,
        )?;
        if let Some(bu) = find_1d_tensor(index, layer, LayerTensorRole::FfnUp, true) {
            dequantize_1d_into(bu, &mut scratch.tmp_1d)?;
            for b in 0..batch_size {
                add_assign(
                    &mut scratch.up[b * ffn_dim..(b + 1) * ffn_dim],
                    &scratch.tmp_1d,
                )?;
            }
        }
        relu_sqr_inplace(&mut scratch.up);
        scratch.ffn_out.resize(batch_size * hidden_dim, 0.0);
        engine.matmul(
            w_down.bytes,
            w_down.ggml_type,
            w_down.n_rows,
            w_down.n_cols,
            &scratch.up,
            batch_size,
            &mut scratch.ffn_out,
        )?;
        if let Some(bd) = find_1d_tensor(index, layer, LayerTensorRole::FfnDown, true) {
            dequantize_1d_into(bd, &mut scratch.tmp_1d)?;
            for b in 0..batch_size {
                add_assign(
                    &mut scratch.ffn_out[b * hidden_dim..(b + 1) * hidden_dim],
                    &scratch.tmp_1d,
                )?;
            }
        }
        add_assign(hidden_batch, &scratch.ffn_out)?;
    }

    Ok(LayerForwardReport {
        layer_index: layer_idx,
        used_moe: false,
        selected_experts: Vec::new(),
        moe_cache_hits: 0,
        moe_cache_misses: 0,
        attn_duration: t0.elapsed(),
        ffn_duration: Duration::ZERO,
    })
}

/// Returns `true` if `layer` can execute through the fast Chunked WY-Form Gated DeltaNet batch path.
pub(crate) fn can_use_gated_deltanet_batch(
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
) -> bool {
    is_gated_delta_net_layer(index, arch, layer)
        && find_2d_tensor(index, layer, LayerTensorRole::FfnGateInp).is_none()
        && find_2d_tensor(index, layer, LayerTensorRole::FfnGate).is_some()
        && find_2d_tensor(index, layer, LayerTensorRole::FfnUp).is_some()
        && find_2d_tensor(index, layer, LayerTensorRole::FfnDown).is_some()
}

/// Returns `true` if `layer` can execute through the fast Chunked Mamba-2 SSD / ReLU² dense batch path.
pub(crate) fn can_use_mamba2_ssd_batch(
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
) -> bool {
    if !is_mamba_or_nemotron_arch(arch) {
        return false;
    }
    if find_2d_tensor(index, layer, LayerTensorRole::SsmIn).is_some() {
        return true;
    }
    find_2d_tensor(index, layer, LayerTensorRole::AttnQ).is_none()
        && find_2d_tensor(index, layer, LayerTensorRole::AttnQkv).is_none()
        && find_2d_tensor(index, layer, LayerTensorRole::FfnGateInp).is_none()
        && find_2d_tensor(index, layer, LayerTensorRole::FfnUp).is_some()
        && find_2d_tensor(index, layer, LayerTensorRole::FfnDown).is_some()
}

/// Returns `true` if `layer` is a dense full-attention next-generation layer (`gemma4`,
/// `gemma4-assistant`, `qwen35`, `llama4`) that can execute through the fast Batched Prefill
/// GEMM path (`forward_nextgen_dense_layer_batch`) instead of falling back to token-by-token
/// execution during prompt prefill.
pub(crate) fn can_use_nextgen_dense_batch(
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
) -> bool {
    if !matches!(
        arch.architecture.as_str(),
        "gemma4" | "gemma4-assistant" | "qwen35" | "qwen35moe" | "qwen3next" | "llama4"
    ) {
        return false;
    }
    if is_deepseek_mla_layer(index, layer)
        || is_gated_delta_net_layer(index, arch, layer)
        || is_mamba_or_nemotron_arch(arch)
    {
        return false;
    }
    find_2d_tensor(index, layer, LayerTensorRole::FfnGateInp).is_none()
        && find_2d_tensor(index, layer, LayerTensorRole::AttnQkv).is_none()
        && find_2d_tensor(index, layer, LayerTensorRole::AttnQ).is_some()
        && find_2d_tensor(index, layer, LayerTensorRole::FfnGate).is_some()
        && find_2d_tensor(index, layer, LayerTensorRole::FfnUp).is_some()
        && find_2d_tensor(index, layer, LayerTensorRole::FfnDown).is_some()
}

/// Batched Prefill GEMM executor for dense next-generation layers (`gemma4`, `gemma4-assistant`,
/// `qwen35` full-attention layers, and `llama4` dense layers).
///
/// Produces bit-consistent results with token-by-token `forward_layer_ex` while executing all
/// linear projections (`Q/K/V`, `Wo`, `FfnGate/Up/Down`, and Gemma 4 `PerLayerInpGate/Proj`)
/// as batched `engine.matmul` / `engine.matmul_group` GEMMs across all `batch_size` tokens.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_nextgen_dense_layer_batch(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    start_pos: usize,
    batch_size: usize,
    hidden_batch: &mut [f32],
    kv_cache: &mut KvCache,
    ctx: &mut ForwardLayerContext<'_>,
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
    if n_heads == 0 {
        return Err(ComputeError::InvalidConfig("head_count must be > 0"));
    }
    let layer_idx = layer.layer_index;
    let arch_name = arch.architecture.as_str();
    let eps = arch.rms_norm_eps.unwrap_or(1e-5);
    let n_kv_heads = arch
        .layer_head_count_kv(layer_idx)
        .filter(|&v| v > 0)
        .unwrap_or(n_heads);
    let head_dim = arch.layer_head_dim(layer_idx).ok_or(ComputeError::InvalidConfig(
        "embedding_length must be divisible by head_count or key_length must be set",
    ))?;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let freq_base = arch.layer_rope_freq_base(layer_idx);
    let rope_scaling = rope_scaling_for_arch(arch);
    let rope_dim = arch.layer_rope_dim(layer_idx, head_dim);
    let rope_style = RopeStyle::for_architecture(&arch.architecture);
    let use_rope = arch.layer_uses_rope(layer_idx);
    let use_v_norm = matches!(arch_name, "gemma4" | "gemma4-assistant" | "gemma-embedding2");
    let kv_src_layer = arch.kv_source_layer(layer_idx) as usize;
    let has_own_kv = arch.layer_has_own_kv(layer_idx)
        && find_2d_tensor(index, layer, LayerTensorRole::AttnK).is_some();

    // -----------------------------------------------------------------------
    // 1. Batched Pre-Attention RMSNorm + Batched Q/K/V GEMM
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
    let is_gated_q = wq.n_rows == 2 * q_dim;
    scratch.q.resize(batch_size * q_dim, 0.0);
    if has_own_kv {
        scratch.k.resize(batch_size * kv_dim, 0.0);
        scratch.v.resize(batch_size * kv_dim, 0.0);
    }

    if is_gated_q {
        scratch.qkv_fused.resize(batch_size * 2 * q_dim, 0.0);
        engine.matmul(
            wq.bytes,
            wq.ggml_type,
            wq.n_rows,
            wq.n_cols,
            &scratch.normed,
            batch_size,
            &mut scratch.qkv_fused,
        )?;
        if let Some(bq) = find_1d_tensor(index, layer, LayerTensorRole::AttnQ, true) {
            dequantize_1d_into(bq, &mut scratch.tmp_1d)?;
            let row_len = 2 * q_dim;
            for b in 0..batch_size {
                add_assign(
                    &mut scratch.qkv_fused[b * row_len..(b + 1) * row_len],
                    &scratch.tmp_1d,
                )?;
            }
        }
        scratch.gate_attn.resize(batch_size * q_dim, 0.0);
        for b in 0..batch_size {
            let src_b = &scratch.qkv_fused[b * 2 * q_dim..(b + 1) * 2 * q_dim];
            let q_b = &mut scratch.q[b * q_dim..(b + 1) * q_dim];
            let g_b = &mut scratch.gate_attn[b * q_dim..(b + 1) * q_dim];
            for h in 0..n_heads {
                let base = h * 2 * head_dim;
                q_b[h * head_dim..(h + 1) * head_dim]
                    .copy_from_slice(&src_b[base..base + head_dim]);
                g_b[h * head_dim..(h + 1) * head_dim]
                    .copy_from_slice(&src_b[base + head_dim..base + 2 * head_dim]);
            }
        }
        if has_own_kv {
            let wk = find_2d_tensor(index, layer, LayerTensorRole::AttnK).ok_or(
                ComputeError::MissingTensor {
                    layer_index: layer_idx,
                    role: LayerTensorRole::AttnK,
                },
            )?;
            if let Some(wv) = find_2d_tensor(index, layer, LayerTensorRole::AttnV) {
                let mut kv_tasks = [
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
                engine.matmul_group(wk.n_cols, &scratch.normed, batch_size, &mut kv_tasks)?;
            } else {
                engine.matmul(
                    wk.bytes,
                    wk.ggml_type,
                    wk.n_rows,
                    wk.n_cols,
                    &scratch.normed,
                    batch_size,
                    &mut scratch.k,
                )?;
                scratch.v.copy_from_slice(&scratch.k);
            }
            if let Some(bk) = find_1d_tensor(index, layer, LayerTensorRole::AttnK, true) {
                dequantize_1d_into(bk, &mut scratch.tmp_1d)?;
                for b in 0..batch_size {
                    add_assign(
                        &mut scratch.k[b * kv_dim..(b + 1) * kv_dim],
                        &scratch.tmp_1d,
                    )?;
                }
            }
            if let Some(bv) = find_1d_tensor(index, layer, LayerTensorRole::AttnV, true) {
                dequantize_1d_into(bv, &mut scratch.tmp_1d)?;
                for b in 0..batch_size {
                    add_assign(
                        &mut scratch.v[b * kv_dim..(b + 1) * kv_dim],
                        &scratch.tmp_1d,
                    )?;
                }
            }
        }
    } else if has_own_kv {
        let wk = find_2d_tensor(index, layer, LayerTensorRole::AttnK).ok_or(
            ComputeError::MissingTensor {
                layer_index: layer_idx,
                role: LayerTensorRole::AttnK,
            },
        )?;
        if let Some(wv) = find_2d_tensor(index, layer, LayerTensorRole::AttnV) {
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
            engine.matmul_group(wq.n_cols, &scratch.normed, batch_size, &mut qkv_tasks)?;
        } else {
            let mut qk_tasks = [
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
            ];
            engine.matmul_group(wq.n_cols, &scratch.normed, batch_size, &mut qk_tasks)?;
            scratch.v.copy_from_slice(&scratch.k);
        }
        if let Some(bq) = find_1d_tensor(index, layer, LayerTensorRole::AttnQ, true) {
            dequantize_1d_into(bq, &mut scratch.tmp_1d)?;
            for b in 0..batch_size {
                add_assign(&mut scratch.q[b * q_dim..(b + 1) * q_dim], &scratch.tmp_1d)?;
            }
        }
        if let Some(bk) = find_1d_tensor(index, layer, LayerTensorRole::AttnK, true) {
            dequantize_1d_into(bk, &mut scratch.tmp_1d)?;
            for b in 0..batch_size {
                add_assign(
                    &mut scratch.k[b * kv_dim..(b + 1) * kv_dim],
                    &scratch.tmp_1d,
                )?;
            }
        }
        if let Some(bv) = find_1d_tensor(index, layer, LayerTensorRole::AttnV, true) {
            dequantize_1d_into(bv, &mut scratch.tmp_1d)?;
            for b in 0..batch_size {
                add_assign(
                    &mut scratch.v[b * kv_dim..(b + 1) * kv_dim],
                    &scratch.tmp_1d,
                )?;
            }
        }
    } else {
        // Gemma 4 KV-shared layer: only project Q across the batch!
        engine.matmul(
            wq.bytes,
            wq.ggml_type,
            wq.n_rows,
            wq.n_cols,
            &scratch.normed,
            batch_size,
            &mut scratch.q,
        )?;
        if let Some(bq) = find_1d_tensor(index, layer, LayerTensorRole::AttnQ, true) {
            dequantize_1d_into(bq, &mut scratch.tmp_1d)?;
            for b in 0..batch_size {
                add_assign(&mut scratch.q[b * q_dim..(b + 1) * q_dim], &scratch.tmp_1d)?;
            }
        }
    }

    // QK-Norm & optional Gemma 4 unweighted V-RMSNorm.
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
    if has_own_kv {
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
        if use_v_norm {
            for b in 0..batch_size {
                rms_norm_heads_unweighted_inplace(
                    &mut scratch.v[b * kv_dim..(b + 1) * kv_dim],
                    n_kv_heads,
                    head_dim,
                    eps,
                )?;
            }
        }
    }

    let sinks_opt =
        if let Some(s_t) = find_1d_tensor(index, layer, LayerTensorRole::AttnSinks, false) {
            dequantize_1d_into(s_t, &mut scratch.sinks)?;
            Some(scratch.sinks.as_slice())
        } else {
            None
        };

    // Per-token RoPE / Llama 4 NoPE temp scaling + KV append + FlashAttention.
    scratch.attn_out.resize(batch_size * q_dim, 0.0);
    let attn_scale = Some(arch.effective_attn_scale(head_dim));
    let swa = arch.layer_sliding_window(layer_idx);
    for b in 0..batch_size {
        let pos = start_pos + b;
        let q_b = &mut scratch.q[b * q_dim..(b + 1) * q_dim];

        if use_rope {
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
            if has_own_kv {
                let k_b = &mut scratch.k[b * kv_dim..(b + 1) * kv_dim];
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
            }
            if arch_name == "llama4" && arch.expert_count != Some(128) {
                rms_norm_heads_unweighted_inplace(q_b, n_heads, head_dim, eps)?;
                if has_own_kv {
                    let k_b = &mut scratch.k[b * kv_dim..(b + 1) * kv_dim];
                    rms_norm_heads_unweighted_inplace(k_b, n_kv_heads, head_dim, eps)?;
                }
            }
        } else if arch_name == "llama4" {
            let temp_scale = arch.attn_temp_scale.unwrap_or(0.1);
            let temp_len = arch.attn_temp_length.unwrap_or(8192).max(1) as f32;
            let attn_temp =
                (((pos as f32 + 1.0) / temp_len).floor() + 1.0).ln() * temp_scale + 1.0;
            for qv in q_b.iter_mut() {
                *qv *= attn_temp;
            }
        }

        if has_own_kv {
            let k_b = &scratch.k[b * kv_dim..(b + 1) * kv_dim];
            let v_b = &scratch.v[b * kv_dim..(b + 1) * kv_dim];
            kv_cache.append_variable(
                layer_idx as usize,
                pos,
                k_b,
                v_b,
                n_kv_heads,
                head_dim,
                head_dim,
            )?;
        }

        engine.flash_attention_gqa_ext(
            kv_cache,
            kv_src_layer,
            pos,
            q_b,
            n_heads,
            n_kv_heads,
            head_dim,
            head_dim,
            arch.attn_logit_softcapping,
            swa,
            attn_scale,
            sinks_opt,
            &mut scratch.attn_out[b * q_dim..(b + 1) * q_dim],
        )?;
    }

    if is_gated_q {
        for (o, &g) in scratch
            .attn_out
            .iter_mut()
            .zip(scratch.gate_attn.iter())
        {
            *o *= sigmoid(g);
        }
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

    let ffn_norm_opt = find_1d_tensor(index, layer, LayerTensorRole::FfnNorm, false);
    let attn_post_norm_opt = find_1d_tensor(index, layer, LayerTensorRole::AttnPostNorm, false);
    if ffn_norm_opt.is_some()
        && let Some(post_attn_w) = attn_post_norm_opt
    {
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
    // 2. Batched Pre-FFN RMSNorm + Batched Dense SwiGLU/GeGLU GEMM
    // -----------------------------------------------------------------------
    let ffn_start = Instant::now();
    let pre_ffn_norm_w = ffn_norm_opt.or(attn_post_norm_opt).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::FfnNorm,
        },
    )?;
    dequantize_1d_into(pre_ffn_norm_w, &mut scratch.tmp_1d)?;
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
    engine.matmul_group(w_gate.n_cols, &scratch.normed, batch_size, &mut ffn_gu_tasks)?;
    if let Some(bg) = find_1d_tensor(index, layer, LayerTensorRole::FfnGate, true) {
        dequantize_1d_into(bg, &mut scratch.tmp_1d)?;
        for b in 0..batch_size {
            add_assign(
                &mut scratch.gate[b * ffn_dim..(b + 1) * ffn_dim],
                &scratch.tmp_1d,
            )?;
        }
    }
    if let Some(bu) = find_1d_tensor(index, layer, LayerTensorRole::FfnUp, true) {
        dequantize_1d_into(bu, &mut scratch.tmp_1d)?;
        for b in 0..batch_size {
            add_assign(
                &mut scratch.up[b * ffn_dim..(b + 1) * ffn_dim],
                &scratch.tmp_1d,
            )?;
        }
    }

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
    if let Some(bd) = find_1d_tensor(index, layer, LayerTensorRole::FfnDown, true) {
        dequantize_1d_into(bd, &mut scratch.tmp_1d)?;
        for b in 0..batch_size {
            add_assign(
                &mut scratch.ffn_out[b * hidden_dim..(b + 1) * hidden_dim],
                &scratch.tmp_1d,
            )?;
        }
    }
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

    // -----------------------------------------------------------------------
    // 3. Batched Gemma 4 Per-Layer Embedding (PLE) + Layer Output Scale
    // -----------------------------------------------------------------------
    if let (Some(ple_all), Some(w_ple_gate), Some(w_ple_proj)) = (
        ctx.ple_input,
        find_2d_tensor(index, layer, LayerTensorRole::PerLayerInpGate),
        find_2d_tensor(index, layer, LayerTensorRole::PerLayerProj),
    ) {
        let ple_dim = w_ple_gate.n_rows;
        if ple_all.len() >= batch_size.saturating_mul(ple_dim) {
            scratch.ple_buf.resize(batch_size * ple_dim, 0.0);
            engine.matmul(
                w_ple_gate.bytes,
                w_ple_gate.ggml_type,
                w_ple_gate.n_rows,
                w_ple_gate.n_cols,
                hidden_batch,
                batch_size,
                &mut scratch.ple_buf,
            )?;
            for (g, &p) in scratch
                .ple_buf
                .iter_mut()
                .zip(ple_all[..batch_size * ple_dim].iter())
            {
                *g = gelu_tanh(*g) * p;
            }
            scratch.proj_out.resize(batch_size * hidden_dim, 0.0);
            engine.matmul(
                w_ple_proj.bytes,
                w_ple_proj.ggml_type,
                w_ple_proj.n_rows,
                w_ple_proj.n_cols,
                &scratch.ple_buf,
                batch_size,
                &mut scratch.proj_out,
            )?;
            if let Some(post_norm) =
                find_1d_tensor(index, layer, LayerTensorRole::PerLayerPostNorm, false)
            {
                dequantize_1d_into(post_norm, &mut scratch.tmp_1d)?;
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
        }
    }

    if let Some(scale_t) = find_any_vector_tensor(index, layer, LayerTensorRole::LayerOutScale, None)
    {
        dequantize_1d_into(scale_t, &mut scratch.tmp_1d)?;
        if let Some(&s) = scratch.tmp_1d.first() {
            for v in hidden_batch.iter_mut() {
                *v *= s;
            }
        }
    }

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

/// Returns `true` if this architecture uses `nemotron_h` / `mamba2` single-sublayer blocks.
#[inline]
pub(crate) fn is_mamba_or_nemotron_arch(arch: &ModelArchMeta) -> bool {
    matches!(
        arch.architecture.as_str(),
        "mamba2" | "nemotron_h" | "nemotron_h_moe"
    )
}

/// Returns `true` if this layer is a DeepSeek Native MLA attention layer.
#[inline]
pub(crate) fn is_deepseek_mla_layer(index: &GgufIndex, layer: &LoadedLayer) -> bool {
    find_2d_tensor(index, layer, LayerTensorRole::AttnKvAMqa).is_some()
}

/// Returns `true` if this layer is a Qwen 3.5 / Qwen3-Next Gated DeltaNet recurrent layer.
#[inline]
pub(crate) fn is_gated_delta_net_layer(
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
) -> bool {
    matches!(
        arch.architecture.as_str(),
        "qwen35" | "qwen35moe" | "qwen3next" | "qwen4exp" | "kimi-linear" | "kimi-k3" | "kimi-k31" | "glm5-next"
    ) && (arch.is_recurrent_layer(layer.layer_index)
        || find_2d_tensor(index, layer, LayerTensorRole::SsmOut).is_some())
}

// ============================================================================
// 1. DeepSeek Native MLA Attention (`deepseek2` — absorbed & unsplit)
// ============================================================================

/// Executes DeepSeek-V2 / V3 / R1 Multi-Head Latent Attention (MLA) on `scratch.normed`,
/// writing the post-`wo` attention output (`hidden_dim`) into `scratch.proj_out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_deepseek_mla_attention(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    pos: usize,
    kv_cache: &mut KvCache,
    sparse_indexer: Option<&mut SparseIndexerCache>,
    scratch: &mut TransformerScratch,
) -> Result<()> {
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
    let layer_idx = layer.layer_index;
    let eps = arch.rms_norm_eps.unwrap_or(1e-6);

    let wkv_a = find_2d_tensor(index, layer, LayerTensorRole::AttnKvAMqa).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnKvAMqa,
        },
    )?;
    let kv_a_norm = find_1d_tensor(index, layer, LayerTensorRole::AttnKvANorm, false).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnKvANorm,
        },
    )?;

    let kv_lora_rank = arch
        .kv_lora_rank
        .map(|v| v as usize)
        .unwrap_or(kv_a_norm.len);
    let n_rot = arch
        .rope_dimension_count
        .map(|v| v as usize)
        .unwrap_or_else(|| wkv_a.n_rows.saturating_sub(kv_lora_rank));

    let need_dsa = arch.is_sparse_indexer_layer(layer_idx) && sparse_indexer.is_some();
    let mut qr_saved: Option<Vec<f32>> = None;

    // 1. Query projection: either LoRA (`wq_a -> attn_q_a_norm -> wq_b`) or direct (`wq`).
    let q_total_dim = if let (Some(wq_a), Some(wq_b)) = (
        find_2d_tensor(index, layer, LayerTensorRole::AttnQA),
        find_2d_tensor(index, layer, LayerTensorRole::AttnQB),
    ) {
        let q_rank = wq_a.n_rows;
        scratch.mla_buf.resize(q_rank, 0.0);
        engine.matvec(
            wq_a.bytes,
            wq_a.ggml_type,
            wq_a.n_rows,
            wq_a.n_cols,
            &scratch.normed,
            &mut scratch.mla_buf,
        )?;
        if let Some(q_a_norm) = find_1d_tensor(index, layer, LayerTensorRole::AttnQANorm, false) {
            dequantize_1d_into(q_a_norm, &mut scratch.tmp_1d)?;
            scratch.gate_attn.resize(q_rank, 0.0);
            rms_norm(&mut scratch.gate_attn, &scratch.mla_buf, &scratch.tmp_1d, eps)?;
            scratch.mla_buf.copy_from_slice(&scratch.gate_attn);
        }
        if need_dsa {
            qr_saved = Some(scratch.mla_buf.clone());
        }
        scratch.q.resize(wq_b.n_rows, 0.0);
        engine.matvec(
            wq_b.bytes,
            wq_b.ggml_type,
            wq_b.n_rows,
            wq_b.n_cols,
            &scratch.mla_buf,
            &mut scratch.q,
        )?;
        wq_b.n_rows
    } else {
        let wq = find_2d_tensor(index, layer, LayerTensorRole::AttnQ).ok_or(
            ComputeError::MissingTensor {
                layer_index: layer_idx,
                role: LayerTensorRole::AttnQ,
            },
        )?;
        scratch.q.resize(wq.n_rows, 0.0);
        engine.matvec(
            wq.bytes,
            wq.ggml_type,
            wq.n_rows,
            wq.n_cols,
            &scratch.normed,
            &mut scratch.q,
        )?;
        wq.n_rows
    };

    let selected_positions = if let Some(si) = sparse_indexer
        && need_dsa
    {
        Some(dsa_select_positions(
            engine,
            index,
            arch,
            layer,
            pos,
            &scratch.normed,
            qr_saved.as_deref(),
            si,
        )?)
    } else {
        None
    };

    let n_embd_head_k_mla = arch
        .key_length_mla
        .map(|v| v as usize)
        .unwrap_or(q_total_dim / n_heads.max(1));
    if n_heads == 0 || n_embd_head_k_mla == 0 || kv_lora_rank == 0 {
        return Err(ComputeError::InvalidConfig(
            "DeepSeek MLA requires non-zero head_count, key_length_mla, and kv_lora_rank",
        ));
    }
    if n_rot > n_embd_head_k_mla {
        return Err(ComputeError::DimensionMismatch {
            context: "MLA rope_dimension_count exceeds key_length_mla",
            expected: n_embd_head_k_mla,
            actual: n_rot,
        });
    }
    if n_heads.saturating_mul(n_embd_head_k_mla) > scratch.q.len() {
        return Err(ComputeError::DimensionMismatch {
            context: "MLA q projection length",
            expected: n_heads.saturating_mul(n_embd_head_k_mla),
            actual: scratch.q.len(),
        });
    }
    let n_nope = n_embd_head_k_mla - n_rot;

    // 2. Compressed KV + K_pe projection (`wkv_a_mqa`).
    let kv_a_out_len = wkv_a.n_rows;
    if kv_lora_rank.saturating_add(n_rot) > kv_a_out_len {
        return Err(ComputeError::DimensionMismatch {
            context: "MLA wkv_a_mqa rows",
            expected: kv_lora_rank.saturating_add(n_rot),
            actual: kv_a_out_len,
        });
    }
    scratch.mla_buf.resize(kv_a_out_len, 0.0);
    engine.matvec(
        wkv_a.bytes,
        wkv_a.ggml_type,
        wkv_a.n_rows,
        wkv_a.n_cols,
        &scratch.normed,
        &mut scratch.mla_buf,
    )?;

    // Zero-alloc reusable buffers: aux_a = kv_cmpr, aux_b = k_pe, aux_c = q_pe.
    scratch.aux_a.resize(kv_lora_rank, 0.0);
    dequantize_1d_into(kv_a_norm, &mut scratch.tmp_1d)?;
    rms_norm(
        &mut scratch.aux_a,
        &scratch.mla_buf[..kv_lora_rank],
        &scratch.tmp_1d,
        eps,
    )?;

    scratch.aux_b.resize(n_rot, 0.0);
    scratch
        .aux_b
        .copy_from_slice(&scratch.mla_buf[kv_lora_rank..kv_lora_rank + n_rot]);

    // 3. Decoupled Interleaved RoPE on trailing `q_pe` (`[n_heads, n_rot]`) and `k_pe` (`[1, n_rot]`).
    let freq_base = arch.layer_rope_freq_base(layer_idx);
    let rope_scaling = rope_scaling_for_arch(arch);
    let rope_style = RopeStyle::for_architecture(&arch.architecture);

    scratch.aux_c.resize(n_heads * n_rot, 0.0);
    for h in 0..n_heads {
        let src =
            &scratch.q[h * n_embd_head_k_mla + n_nope..h * n_embd_head_k_mla + n_embd_head_k_mla];
        scratch.aux_c[h * n_rot..(h + 1) * n_rot].copy_from_slice(src);
    }
    apply_rope_yarn_inplace(
        &mut scratch.aux_c,
        n_heads,
        n_rot,
        n_rot,
        pos,
        freq_base,
        rope_scaling,
        rope_style,
    )?;
    apply_rope_yarn_inplace(
        &mut scratch.aux_b,
        1,
        n_rot,
        n_rot,
        pos,
        freq_base,
        rope_scaling,
        rope_style,
    )?;

    // 4. DeepSeek MLA YaRN attention scale (`deepseek2.cpp:300-307`).
    let kq_scale = {
        let scale = arch.rope_freq_scale.unwrap_or(1.0);
        let mscale = if arch.has_yarn_rope() && scale > 1.0 {
            let attn_factor = arch.rope_yarn_attn_factor.unwrap_or(1.0);
            let ln_s = scale.ln();
            let attn_factor_org = attn_factor * (1.0 + 0.1 * ln_s);
            let raw_log_mul = arch.rope_yarn_log_mul.unwrap_or(0.0);
            attn_factor_org * (1.0 + raw_log_mul * ln_s)
        } else {
            1.0
        };
        let mut s = (mscale * mscale) / (n_embd_head_k_mla.max(1) as f32).sqrt();
        if let Some(temp_scale) = arch.attn_temp_scale
            && temp_scale != 0.0
        {
            let floor_len = arch.attn_temp_length.unwrap_or(8192).max(1) as f32;
            let mult = (((pos as f32 + 1.0) / floor_len).floor() + 1.0).ln() * temp_scale + 1.0;
            s *= mult;
        }
        s
    };

    let wo = find_2d_tensor(index, layer, LayerTensorRole::AttnOutput).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnOutput,
        },
    )?;

    // 5. Absorbed MLA (`wk_b` + `wv_b`) vs Unsplit legacy MLA (`wkv_b`).
    if let (Some(wk_b), Some(wv_b)) = (
        find_3d_tensor(index, layer, LayerTensorRole::AttnKB),
        find_3d_tensor(index, layer, LayerTensorRole::AttnVB),
    ) {
        // Absorbed MLA:
        //   wk_b shape = [n_nope, kv_lora_rank, n_heads] -> slice h has (n_rows=kv_lora_rank, n_cols=n_nope)
        //   wv_b shape = [kv_lora_rank, n_v, n_heads]    -> slice h has (n_rows=n_v, n_cols=kv_lora_rank)
        let k_head_dim = kv_lora_rank + n_rot;
        let v_head_dim = kv_lora_rank;
        let n_v = wv_b.dim1;

        let wk_row_bytes = row_byte_size(wk_b.ggml_type, wk_b.dim0)?;
        let wk_head_bytes = wk_row_bytes.saturating_mul(wk_b.dim1);
        let wv_row_bytes = row_byte_size(wv_b.ggml_type, wv_b.dim0)?;
        let wv_head_bytes = wv_row_bytes.saturating_mul(wv_b.dim1);
        if wk_b.dim0 != n_nope || wk_b.dim1 != kv_lora_rank {
            return Err(ComputeError::DimensionMismatch {
                context: "MLA wk_b shape",
                expected: n_nope.saturating_mul(kv_lora_rank),
                actual: wk_b.dim0.saturating_mul(wk_b.dim1),
            });
        }
        if n_heads.saturating_mul(wk_head_bytes) > wk_b.bytes.len() {
            return Err(ComputeError::DimensionMismatch {
                context: "MLA wk_b byte size",
                expected: n_heads.saturating_mul(wk_head_bytes),
                actual: wk_b.bytes.len(),
            });
        }
        if n_heads.saturating_mul(wv_head_bytes) > wv_b.bytes.len() {
            return Err(ComputeError::DimensionMismatch {
                context: "MLA wv_b byte size",
                expected: n_heads.saturating_mul(wv_head_bytes),
                actual: wv_b.bytes.len(),
            });
        }

        // aux_d = q_absorbed, scratch.k = k_cached, aux_e = attn_latent.
        scratch.aux_d.resize(n_heads * k_head_dim, 0.0);
        for h in 0..n_heads {
            let q_nope_h = &scratch.q[h * n_embd_head_k_mla..h * n_embd_head_k_mla + n_nope];
            let wk_h = &wk_b.bytes[h * wk_head_bytes..(h + 1) * wk_head_bytes];
            let dst = &mut scratch.aux_d[h * k_head_dim..h * k_head_dim + kv_lora_rank];
            engine.matvec(wk_h, wk_b.ggml_type, wk_b.dim1, wk_b.dim0, q_nope_h, dst)?;
            scratch.aux_d[h * k_head_dim + kv_lora_rank..(h + 1) * k_head_dim]
                .copy_from_slice(&scratch.aux_c[h * n_rot..(h + 1) * n_rot]);
        }

        // Cache K = [kv_cmpr, k_pe] (1 MQA head) and V = kv_cmpr (1 MQA head).
        scratch.k.resize(k_head_dim, 0.0);
        scratch.k[..kv_lora_rank].copy_from_slice(&scratch.aux_a);
        scratch.k[kv_lora_rank..k_head_dim].copy_from_slice(&scratch.aux_b);
        kv_cache.append_variable(
            layer_idx as usize,
            pos,
            &scratch.k,
            &scratch.aux_a,
            1,
            k_head_dim,
            v_head_dim,
        )?;

        scratch.aux_e.resize(n_heads * v_head_dim, 0.0);
        engine.flash_attention_gqa_sparse(
            kv_cache,
            layer_idx as usize,
            pos,
            &scratch.aux_d,
            n_heads,
            1,
            k_head_dim,
            v_head_dim,
            arch.attn_logit_softcapping,
            arch.layer_sliding_window(layer_idx),
            Some(kq_scale),
            None,
            selected_positions.as_deref(),
            &mut scratch.aux_e,
        )?;

        // Decompress V output per head via `wv_b[h]` (`kv_lora_rank -> n_v`).
        scratch.attn_out.resize(n_heads * n_v, 0.0);
        for h in 0..n_heads {
            let lat_h = &scratch.aux_e[h * v_head_dim..(h + 1) * v_head_dim];
            let wv_h = &wv_b.bytes[h * wv_head_bytes..(h + 1) * wv_head_bytes];
            let out_h = &mut scratch.attn_out[h * n_v..(h + 1) * n_v];
            engine.matvec(wv_h, wv_b.ggml_type, wv_b.dim1, wv_b.dim0, lat_h, out_h)?;
        }
    } else if let Some(wkv_b) = find_2d_tensor(index, layer, LayerTensorRole::AttnKvB) {
        // Legacy unsplit MLA: `wkv_b` projects `kv_cmpr` -> `n_heads * (n_nope + n_v)`.
        let per_head = wkv_b.n_rows / n_heads.max(1);
        let n_v = arch
            .value_length_mla
            .map(|v| v as usize)
            .unwrap_or_else(|| per_head.saturating_sub(n_nope));
        if n_v == 0 || n_heads.saturating_mul(n_nope + n_v) > wkv_b.n_rows {
            return Err(ComputeError::DimensionMismatch {
                context: "MLA wkv_b rows",
                expected: n_heads.saturating_mul(n_nope + n_v),
                actual: wkv_b.n_rows,
            });
        }
        // aux_d = kv_decompressed, aux_e = q_full, scratch.k = k_full, scratch.v = v_full.
        scratch.aux_d.resize(wkv_b.n_rows, 0.0);
        engine.matvec(
            wkv_b.bytes,
            wkv_b.ggml_type,
            wkv_b.n_rows,
            wkv_b.n_cols,
            &scratch.aux_a,
            &mut scratch.aux_d,
        )?;

        let k_head_dim = n_nope + n_rot;
        scratch.aux_e.resize(n_heads * k_head_dim, 0.0);
        scratch.k.resize(n_heads * k_head_dim, 0.0);
        scratch.v.resize(n_heads * n_v, 0.0);
        for h in 0..n_heads {
            scratch.aux_e[h * k_head_dim..h * k_head_dim + n_nope]
                .copy_from_slice(&scratch.q[h * n_embd_head_k_mla..h * n_embd_head_k_mla + n_nope]);
            scratch.aux_e[h * k_head_dim + n_nope..(h + 1) * k_head_dim]
                .copy_from_slice(&scratch.aux_c[h * n_rot..(h + 1) * n_rot]);

            let src_kv = &scratch.aux_d[h * (n_nope + n_v)..(h + 1) * (n_nope + n_v)];
            scratch.k[h * k_head_dim..h * k_head_dim + n_nope].copy_from_slice(&src_kv[..n_nope]);
            scratch.k[h * k_head_dim + n_nope..(h + 1) * k_head_dim]
                .copy_from_slice(&scratch.aux_b);
            scratch.v[h * n_v..(h + 1) * n_v].copy_from_slice(&src_kv[n_nope..n_nope + n_v]);
        }

        kv_cache.append_variable(
            layer_idx as usize,
            pos,
            &scratch.k,
            &scratch.v,
            n_heads,
            k_head_dim,
            n_v,
        )?;
        scratch.attn_out.resize(n_heads * n_v, 0.0);
        engine.flash_attention_gqa_sparse(
            kv_cache,
            layer_idx as usize,
            pos,
            &scratch.aux_e,
            n_heads,
            n_heads,
            k_head_dim,
            n_v,
            arch.attn_logit_softcapping,
            arch.layer_sliding_window(layer_idx),
            Some(kq_scale),
            None,
            selected_positions.as_deref(),
            &mut scratch.attn_out,
        )?;
    } else {
        return Err(ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnKB,
        });
    }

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
    Ok(())
}

// ============================================================================
// 2. Qwen 3.5 / Qwen3-Next Gated DeltaNet Linear Attention
// ============================================================================

/// Executes one autoregressive step of a Qwen 3.5 / Qwen3-Next Gated DeltaNet linear-attention
/// sub-layer on `scratch.normed`, writing the output (`hidden_dim`) into `scratch.proj_out`.
/// Fuses all Gated DeltaNet input projections (`qkv_mixed`, `z`, `beta`, `alpha`) that share
/// `scratch.normed` into a single `engine.matmul_group` GPU transaction per layer.
#[allow(clippy::too_many_arguments)]
fn project_gated_deltanet_inputs(
    engine: &ComputeEngine,
    index: &GgufIndex,
    layer: &LoadedLayer,
    hidden_dim: usize,
    conv_dim: usize,
    value_dim: usize,
    n_v_heads: usize,
    batch_size: usize,
    scratch: &mut TransformerScratch,
) -> Result<()> {
    let layer_idx = layer.layer_index;
    scratch.aux_a.resize(batch_size * conv_dim, 0.0);
    scratch.aux_b.resize(batch_size * value_dim, 0.0);
    scratch.aux_c.resize(batch_size * n_v_heads, 0.0);
    scratch.aux_d.resize(batch_size * n_v_heads, 0.0);

    let qkv_z_fused = find_2d_tensor(index, layer, LayerTensorRole::AttnQkvGate)
        .or_else(|| find_2d_tensor(index, layer, LayerTensorRole::SsmIn));
    let ba_fused = find_2d_tensor(index, layer, LayerTensorRole::SsmBetaAlpha);

    let mut qkv_z_rows = 0usize;
    let mut ba_rows = 0usize;

    {
        let mut tasks: Vec<CudaMatmulTask<'_>> = Vec::with_capacity(4);
        if let Some(wqkv_z) = qkv_z_fused {
            if conv_dim.saturating_add(value_dim) > wqkv_z.n_rows {
                return Err(ComputeError::DimensionMismatch {
                    context: "DeltaNet fused qkv_z rows",
                    expected: conv_dim.saturating_add(value_dim),
                    actual: wqkv_z.n_rows,
                });
            }
            qkv_z_rows = wqkv_z.n_rows;
            scratch.ssm_buf.resize(batch_size * qkv_z_rows, 0.0);
            tasks.push(CudaMatmulTask {
                weight_bytes: wqkv_z.bytes,
                weight_type: wqkv_z.ggml_type,
                n_rows: wqkv_z.n_rows,
                out_batch: &mut scratch.ssm_buf,
            });
        } else {
            let wqkv = find_2d_tensor(index, layer, LayerTensorRole::AttnQkv).ok_or(
                ComputeError::MissingTensor {
                    layer_index: layer_idx,
                    role: LayerTensorRole::AttnQkv,
                },
            )?;
            let wgate = find_2d_tensor(index, layer, LayerTensorRole::AttnGate).ok_or(
                ComputeError::MissingTensor {
                    layer_index: layer_idx,
                    role: LayerTensorRole::AttnGate,
                },
            )?;
            tasks.push(CudaMatmulTask {
                weight_bytes: wqkv.bytes,
                weight_type: wqkv.ggml_type,
                n_rows: wqkv.n_rows,
                out_batch: &mut scratch.aux_a,
            });
            tasks.push(CudaMatmulTask {
                weight_bytes: wgate.bytes,
                weight_type: wgate.ggml_type,
                n_rows: wgate.n_rows,
                out_batch: &mut scratch.aux_b,
            });
        }

        if let Some(wba) = ba_fused {
            if 2 * n_v_heads > wba.n_rows {
                return Err(ComputeError::DimensionMismatch {
                    context: "DeltaNet ssm_ba rows",
                    expected: 2 * n_v_heads,
                    actual: wba.n_rows,
                });
            }
            ba_rows = wba.n_rows;
            scratch.aux_e.resize(batch_size * ba_rows, 0.0);
            tasks.push(CudaMatmulTask {
                weight_bytes: wba.bytes,
                weight_type: wba.ggml_type,
                n_rows: wba.n_rows,
                out_batch: &mut scratch.aux_e,
            });
        } else {
            let wbeta = find_2d_tensor(index, layer, LayerTensorRole::SsmBeta).ok_or(
                ComputeError::MissingTensor {
                    layer_index: layer_idx,
                    role: LayerTensorRole::SsmBeta,
                },
            )?;
            let walpha = find_2d_tensor(index, layer, LayerTensorRole::SsmAlpha).ok_or(
                ComputeError::MissingTensor {
                    layer_index: layer_idx,
                    role: LayerTensorRole::SsmAlpha,
                },
            )?;
            tasks.push(CudaMatmulTask {
                weight_bytes: wbeta.bytes,
                weight_type: wbeta.ggml_type,
                n_rows: wbeta.n_rows,
                out_batch: &mut scratch.aux_c,
            });
            tasks.push(CudaMatmulTask {
                weight_bytes: walpha.bytes,
                weight_type: walpha.ggml_type,
                n_rows: walpha.n_rows,
                out_batch: &mut scratch.aux_d,
            });
        }

        engine.matmul_group(hidden_dim, &scratch.normed, batch_size, &mut tasks)?;
    }

    if qkv_z_rows > 0 {
        for b in 0..batch_size {
            let row = &scratch.ssm_buf[b * qkv_z_rows..(b + 1) * qkv_z_rows];
            scratch.aux_a[b * conv_dim..(b + 1) * conv_dim].copy_from_slice(&row[..conv_dim]);
            scratch.aux_b[b * value_dim..(b + 1) * value_dim]
                .copy_from_slice(&row[conv_dim..conv_dim + value_dim]);
        }
    }
    if ba_rows > 0 {
        for b in 0..batch_size {
            let row = &scratch.aux_e[b * ba_rows..(b + 1) * ba_rows];
            scratch.aux_c[b * n_v_heads..(b + 1) * n_v_heads].copy_from_slice(&row[..n_v_heads]);
            scratch.aux_d[b * n_v_heads..(b + 1) * n_v_heads]
                .copy_from_slice(&row[n_v_heads..2 * n_v_heads]);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_gated_delta_net_attention(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    ctx: &mut ForwardLayerContext<'_>,
    scratch: &mut TransformerScratch,
) -> Result<()> {
    let hidden_dim = arch
        .embedding_length
        .ok_or(ComputeError::InvalidConfig(
            "ModelArchMeta missing embedding_length",
        ))? as usize;
    let layer_idx = layer.layer_index;
    let eps = arch.rms_norm_eps.unwrap_or(1e-6);

    let head_dim = arch.ssm_state_size.unwrap_or(128) as usize;
    let n_k_heads = arch.ssm_group_count.unwrap_or(16) as usize;
    let n_v_heads = arch.ssm_time_step_rank.unwrap_or(32) as usize;
    let d_conv = arch.ssm_conv_kernel.unwrap_or(4) as usize;
    let key_dim = head_dim.saturating_mul(n_k_heads);
    let value_dim = arch
        .ssm_inner_size
        .map(|v| v as usize)
        .unwrap_or(head_dim.saturating_mul(n_v_heads));
    let head_v_dim = value_dim / n_v_heads.max(1);
    let conv_dim = 2 * key_dim + value_dim;
    if head_dim == 0 || n_k_heads == 0 || n_v_heads == 0 || head_v_dim == 0 {
        return Err(ComputeError::InvalidConfig(
            "Gated DeltaNet dimensions must be > 0",
        ));
    }

    // 1+2. Fused `(qkv_mixed, z, beta, alpha)` projections in one GPU group transaction.
    // Zero-alloc mapping: aux_a = qkv_mixed, aux_b = z, aux_c = beta, aux_d = alpha / gate_log_decay.
    project_gated_deltanet_inputs(
        engine,
        index,
        layer,
        hidden_dim,
        conv_dim,
        value_dim,
        n_v_heads,
        1,
        scratch,
    )?;

    for b in &mut scratch.aux_c {
        *b = sigmoid(*b);
    }

    let dt_bias = find_any_vector_tensor(index, layer, LayerTensorRole::SsmDt, None).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::SsmDt,
        },
    )?;
    let ssm_a = find_any_vector_tensor(index, layer, LayerTensorRole::SsmA, None).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::SsmA,
        },
    )?;
    dequantize_1d_into(dt_bias, &mut scratch.aux_e)?;
    dequantize_1d_into(ssm_a, &mut scratch.aux_f)?;
    if scratch.aux_e.len() < n_v_heads || scratch.aux_f.len() < n_v_heads {
        return Err(ComputeError::DimensionMismatch {
            context: "DeltaNet dt_bias / ssm_a length",
            expected: n_v_heads,
            actual: scratch.aux_e.len().min(scratch.aux_f.len()),
        });
    }

    // Compute `gate_log_decay` in-place inside `scratch.aux_d`.
    for h in 0..n_v_heads {
        scratch.aux_d[h] = softplus(scratch.aux_d[h] + scratch.aux_e[h]) * scratch.aux_f[h];
    }

    // 3. Causal depthwise 1D convolution + SiLU (reuse aux_e = conv_w, aux_f = conv_b).
    let conv_w_t = find_any_vector_tensor(index, layer, LayerTensorRole::SsmConv1d, Some(".weight"))
        .or_else(|| find_any_vector_tensor(index, layer, LayerTensorRole::SsmConv1d, None))
        .ok_or(ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::SsmConv1d,
        })?;
    dequantize_1d_into(conv_w_t, &mut scratch.aux_e)?;

    let has_conv_b =
        if let Some(cb) = find_1d_tensor(index, layer, LayerTensorRole::SsmConv1d, true) {
            dequantize_1d_into(cb, &mut scratch.aux_f)?;
            true
        } else {
            false
        };

    let recurrent = ctx.recurrent.as_deref_mut().ok_or(ComputeError::InvalidConfig(
        "Gated DeltaNet layer requires an active RecurrentStateCache in ForwardLayerContext",
    ))?;
    let conv_hist_len = conv_dim * d_conv.saturating_sub(1);
    let ssm_state_len = n_v_heads * head_v_dim * head_v_dim;
    let (conv_hist, ssm_state) = recurrent.layer_state_mut(layer_idx, conv_hist_len, ssm_state_len);

    scratch.ssm_conv_out.resize(conv_dim, 0.0);
    step_causal_conv1d_silu(
        conv_hist,
        &scratch.aux_a,
        &scratch.aux_e,
        if has_conv_b {
            Some(scratch.aux_f.as_slice())
        } else {
            None
        },
        d_conv,
        &mut scratch.ssm_conv_out,
    );

    // 4. Split `(Q, K, V)` directly in-place inside `scratch.ssm_conv_out` (zero copy/alloc!).
    l2_norm_heads_inplace(&mut scratch.ssm_conv_out[..key_dim], n_k_heads, head_dim, eps)?;
    l2_norm_heads_inplace(
        &mut scratch.ssm_conv_out[key_dim..2 * key_dim],
        n_k_heads,
        head_dim,
        eps,
    )?;

    let (q_conv, kv_rest) = scratch.ssm_conv_out.split_at(key_dim);
    let (k_conv, v_rest) = kv_rest.split_at(key_dim);
    let v_conv = &v_rest[..value_dim];

    scratch.attn_out.resize(value_dim, 0.0);
    step_gated_delta_net(
        ssm_state,
        q_conv,
        k_conv,
        v_conv,
        &scratch.aux_d,
        &scratch.aux_c,
        n_k_heads,
        n_v_heads,
        head_v_dim,
        &mut scratch.attn_out,
    );

    // 5. Gated RMSNorm (`rms_norm(out, ssm_norm) * silu(z)`).
    if let Some(norm_t) = find_any_vector_tensor(index, layer, LayerTensorRole::SsmNorm, None) {
        dequantize_1d_into(norm_t, &mut scratch.tmp_1d)?;
        if scratch.tmp_1d.len() == head_v_dim {
            rms_norm_heads_inplace(
                &mut scratch.attn_out,
                n_v_heads,
                head_v_dim,
                &scratch.tmp_1d,
                eps,
            )?;
        } else if scratch.tmp_1d.len() == value_dim {
            scratch.aux_a.resize(value_dim, 0.0);
            scratch.aux_a.copy_from_slice(&scratch.attn_out);
            rms_norm(&mut scratch.attn_out, &scratch.aux_a, &scratch.tmp_1d, eps)?;
        }
    }
    let use_sigmoid_z = arch.uses_sigmoid_gdn_gate();
    for (o, &zv) in scratch.attn_out.iter_mut().zip(scratch.aux_b.iter()) {
        *o *= if use_sigmoid_z { sigmoid(zv) } else { silu(zv) };
    }

    // 6. Output projection (`ssm_out`).
    let ssm_out = find_2d_tensor(index, layer, LayerTensorRole::SsmOut).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::SsmOut,
        },
    )?;
    scratch.proj_out.resize(hidden_dim, 0.0);
    engine.matvec(
        ssm_out.bytes,
        ssm_out.ggml_type,
        ssm_out.n_rows,
        ssm_out.n_cols,
        &scratch.attn_out,
        &mut scratch.proj_out,
    )?;
    Ok(())
}

// ============================================================================
// 3. Mamba-2 & NVIDIA Nemotron-H Hybrid Block (SSM / Attn / ReLU² FFN-MoE)
// ============================================================================

/// Executes a complete single-sublayer Mamba-2 or Nemotron-H (`nemotron_h`, `nemotron_h_moe`, `mamba2`)
/// block: `attn_norm` -> (Mamba-2 SSM | GQA Attention | ReLU² Dense/MoE FFN) -> residual.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_mamba2_or_nemotron_layer(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    pos: usize,
    hidden: &mut [f32],
    kv_cache: &mut KvCache,
    moe_store: Option<&mut MoeExpertStore>,
    ctx: &mut ForwardLayerContext<'_>,
    scratch: &mut TransformerScratch,
) -> Result<LayerForwardReport> {
    let hidden_dim = arch
        .embedding_length
        .ok_or(ComputeError::InvalidConfig(
            "ModelArchMeta missing embedding_length",
        ))? as usize;
    let layer_idx = layer.layer_index;
    let eps = arch.rms_norm_eps.unwrap_or(1e-5);
    let t0 = Instant::now();

    scratch.normed.resize(hidden_dim, 0.0);
    let attn_norm_w = find_1d_tensor(index, layer, LayerTensorRole::AttnNorm, false).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnNorm,
        },
    )?;
    dequantize_1d_into(attn_norm_w, &mut scratch.tmp_1d)?;
    rms_norm(&mut scratch.normed, hidden, &scratch.tmp_1d, eps)?;

    let mut used_moe = false;
    let mut selected_experts = Vec::new();
    let mut moe_cache_hits = 0usize;
    let mut moe_cache_misses = 0usize;

    // Dispatch by layer contents: Mamba-2 SSM vs Attention vs ReLU² Dense/MoE FFN.
    if let Some(ssm_in) = find_2d_tensor(index, layer, LayerTensorRole::SsmIn) {
        let d_conv = arch.ssm_conv_kernel.unwrap_or(4) as usize;
        let d_inner = arch.ssm_inner_size.unwrap_or(hidden_dim as u32 * 2) as usize;
        let d_state = arch.ssm_state_size.unwrap_or(128) as usize;
        let n_ssm_head = arch.ssm_time_step_rank.unwrap_or(64) as usize;
        let n_group = arch.ssm_group_count.unwrap_or(8) as usize;
        let head_dim = d_inner / n_ssm_head.max(1);
        let conv_channels = d_inner + 2 * n_group * d_state;
        if n_ssm_head == 0 || n_group == 0 || head_dim == 0 || d_state == 0 {
            return Err(ComputeError::InvalidConfig(
                "Mamba-2 SSM dimensions must be > 0",
            ));
        }
        let min_ssm_in_rows = d_inner
            .saturating_add(conv_channels)
            .saturating_add(n_ssm_head);
        if min_ssm_in_rows > ssm_in.n_rows {
            return Err(ComputeError::DimensionMismatch {
                context: "Mamba-2 ssm_in rows",
                expected: min_ssm_in_rows,
                actual: ssm_in.n_rows,
            });
        }

        scratch.ssm_buf.resize(ssm_in.n_rows, 0.0);
        engine.matvec(
            ssm_in.bytes,
            ssm_in.ggml_type,
            ssm_in.n_rows,
            ssm_in.n_cols,
            &scratch.normed,
            &mut scratch.ssm_buf,
        )?;
        if let Some(b_in) = find_1d_tensor(index, layer, LayerTensorRole::SsmIn, true) {
            dequantize_1d_into(b_in, &mut scratch.tmp_1d)?;
            add_assign(&mut scratch.ssm_buf, &scratch.tmp_1d)?;
        }

        // Zero-alloc layout: borrow z & xbc_in directly from `scratch.ssm_buf`;
        // aux_a = dt, aux_b = conv_w, aux_c = conv_b, aux_d = a_vec, aux_e = d_vec.
        scratch.aux_a.resize(n_ssm_head, 0.0);
        scratch.aux_a.copy_from_slice(
            &scratch.ssm_buf[d_inner + conv_channels..d_inner + conv_channels + n_ssm_head],
        );

        if let Some(dt_b) = find_any_vector_tensor(index, layer, LayerTensorRole::SsmDt, None) {
            dequantize_1d_into(dt_b, &mut scratch.tmp_1d)?;
            add_assign(&mut scratch.aux_a, &scratch.tmp_1d)?;
        }

        let conv_w_t =
            find_any_vector_tensor(index, layer, LayerTensorRole::SsmConv1d, Some(".weight"))
                .or_else(|| find_any_vector_tensor(index, layer, LayerTensorRole::SsmConv1d, None))
                .ok_or(ComputeError::MissingTensor {
                    layer_index: layer_idx,
                    role: LayerTensorRole::SsmConv1d,
                })?;
        dequantize_1d_into(conv_w_t, &mut scratch.aux_b)?;
        let has_conv_b =
            if let Some(cb) = find_1d_tensor(index, layer, LayerTensorRole::SsmConv1d, true) {
                dequantize_1d_into(cb, &mut scratch.aux_c)?;
                true
            } else {
                false
            };

        let a_t = find_any_vector_tensor(index, layer, LayerTensorRole::SsmA, None).ok_or(
            ComputeError::MissingTensor {
                layer_index: layer_idx,
                role: LayerTensorRole::SsmA,
            },
        )?;
        dequantize_1d_into(a_t, &mut scratch.aux_d)?;
        scratch.aux_e.clear();
        if let Some(d_t) = find_any_vector_tensor(index, layer, LayerTensorRole::SsmD, None) {
            dequantize_1d_into(d_t, &mut scratch.aux_e)?;
        }

        let recurrent = ctx.recurrent.as_deref_mut().ok_or(ComputeError::InvalidConfig(
            "Mamba-2 / Nemotron-H SSM layer requires an active RecurrentStateCache",
        ))?;
        let (conv_hist, ssm_state) = recurrent.layer_state_mut(
            layer_idx,
            conv_channels * d_conv.saturating_sub(1),
            d_inner * d_state,
        );

        scratch.ssm_conv_out.resize(conv_channels, 0.0);
        step_causal_conv1d_silu(
            conv_hist,
            &scratch.ssm_buf[d_inner..d_inner + conv_channels],
            &scratch.aux_b,
            if has_conv_b {
                Some(scratch.aux_c.as_slice())
            } else {
                None
            },
            d_conv,
            &mut scratch.ssm_conv_out,
        );

        let x = &scratch.ssm_conv_out[..d_inner];
        let b_proj = &scratch.ssm_conv_out[d_inner..d_inner + n_group * d_state];
        let c_proj = &scratch.ssm_conv_out[d_inner + n_group * d_state..conv_channels];

        scratch.attn_out.resize(d_inner, 0.0);
        step_mamba2_scan(
            ssm_state,
            x,
            &scratch.aux_a,
            &scratch.aux_d,
            b_proj,
            c_proj,
            &scratch.aux_e,
            n_ssm_head,
            head_dim,
            n_group,
            d_state,
            &mut scratch.attn_out,
        );

        // `y = y * silu(z)` then grouped RMSNorm (`mamba-base.cpp:274-284`).
        for (y, &zv) in scratch
            .attn_out
            .iter_mut()
            .zip(scratch.ssm_buf[..d_inner].iter())
        {
            *y *= silu(zv);
        }
        if let Some(norm_t) = find_any_vector_tensor(index, layer, LayerTensorRole::SsmNorm, None) {
            dequantize_1d_into(norm_t, &mut scratch.tmp_1d)?;
            let group_size = d_inner / n_group.max(1);
            if scratch.tmp_1d.len() == d_inner {
                scratch.aux_f.resize(group_size, 0.0);
                for g in 0..n_group {
                    let slice = &mut scratch.attn_out[g * group_size..(g + 1) * group_size];
                    let w_g = &scratch.tmp_1d[g * group_size..(g + 1) * group_size];
                    scratch.aux_f.copy_from_slice(slice);
                    rms_norm(slice, &scratch.aux_f, w_g, eps)?;
                }
            } else if scratch.tmp_1d.len() == group_size {
                rms_norm_heads_inplace(
                    &mut scratch.attn_out,
                    n_group,
                    group_size,
                    &scratch.tmp_1d,
                    eps,
                )?;
            }
        }

        let ssm_out = find_2d_tensor(index, layer, LayerTensorRole::SsmOut).ok_or(
            ComputeError::MissingTensor {
                layer_index: layer_idx,
                role: LayerTensorRole::SsmOut,
            },
        )?;
        scratch.proj_out.resize(hidden_dim, 0.0);
        engine.matvec(
            ssm_out.bytes,
            ssm_out.ggml_type,
            ssm_out.n_rows,
            ssm_out.n_cols,
            &scratch.attn_out,
            &mut scratch.proj_out,
        )?;
        if let Some(bo) = find_1d_tensor(index, layer, LayerTensorRole::SsmOut, true) {
            dequantize_1d_into(bo, &mut scratch.tmp_1d)?;
            add_assign(&mut scratch.proj_out, &scratch.tmp_1d)?;
        }
        add_assign(hidden, &scratch.proj_out)?;
    } else if find_2d_tensor(index, layer, LayerTensorRole::AttnQ).is_some()
        || find_2d_tensor(index, layer, LayerTensorRole::AttnQkv).is_some()
    {
        // Nemotron-H pure GQA attention layer (no RoPE per `nemotron-h.cpp:282-290`).
        let n_heads = arch
            .head_count
            .ok_or(ComputeError::InvalidConfig(
                "ModelArchMeta missing head_count",
            ))? as usize;
        let n_kv_heads = arch
            .layer_head_count_kv(layer_idx)
            .filter(|&v| v > 0)
            .unwrap_or(n_heads);
        let head_dim = arch.layer_head_dim(layer_idx).ok_or(ComputeError::InvalidConfig(
            "Nemotron-H attention layer missing head_dim",
        ))?;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;

        scratch.q.resize(q_dim, 0.0);
        scratch.k.resize(kv_dim, 0.0);
        scratch.v.resize(kv_dim, 0.0);

        if let Some(qkv_w) = find_2d_tensor(index, layer, LayerTensorRole::AttnQkv) {
            let total = q_dim + 2 * kv_dim;
            scratch.qkv_fused.resize(total, 0.0);
            engine.matvec(
                qkv_w.bytes,
                qkv_w.ggml_type,
                qkv_w.n_rows,
                qkv_w.n_cols,
                &scratch.normed,
                &mut scratch.qkv_fused,
            )?;
            scratch.q.copy_from_slice(&scratch.qkv_fused[..q_dim]);
            scratch
                .k
                .copy_from_slice(&scratch.qkv_fused[q_dim..q_dim + kv_dim]);
            scratch
                .v
                .copy_from_slice(&scratch.qkv_fused[q_dim + kv_dim..total]);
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
            let mut tasks = [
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
            engine.matmul_group(wq.n_cols, &scratch.normed, 1, &mut tasks)?;
        }

        kv_cache.append_variable(
            layer_idx as usize,
            pos,
            &scratch.k,
            &scratch.v,
            n_kv_heads,
            head_dim,
            head_dim,
        )?;
        scratch.attn_out.resize(q_dim, 0.0);
        engine.flash_attention_gqa_ext(
            kv_cache,
            layer_idx as usize,
            pos,
            &scratch.q,
            n_heads,
            n_kv_heads,
            head_dim,
            head_dim,
            arch.attn_logit_softcapping,
            arch.layer_sliding_window(layer_idx),
            Some(arch.effective_attn_scale(head_dim)),
            None,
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
        add_assign(hidden, &scratch.proj_out)?;
    } else if let Some(router_w) = find_2d_tensor(index, layer, LayerTensorRole::FfnGateInp) {
        // Nemotron-H MoE FFN layer (ReLU² experts + optional latent projection + ReLU² shared expert).
        let store = moe_store.ok_or(ComputeError::InvalidConfig(
            "Nemotron-H MoE layer requires an active MoeExpertStore",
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
        let exp_probs_b = if let Some(pb) =
            find_any_vector_tensor(index, layer, LayerTensorRole::FfnExpProbsB, None)
        {
            dequantize_1d_into(pb, &mut scratch.exp_bias)?;
            Some(scratch.exp_bias.as_slice())
        } else {
            None
        };
        let top_k = arch.expert_used_count.unwrap_or(6) as usize;
        let router_n_experts = scratch.router_logits.len();
        maybe_apply_cache_route_affinity(
            store,
            layer_idx,
            &mut scratch.router_logits,
            1,
            router_n_experts,
        );
        selected_experts = route_top_k_ex(
            &scratch.router_logits,
            exp_probs_b,
            top_k,
            ExpertGatingFunc::Sigmoid,
            arch.expert_weights_norm.unwrap_or(true),
            arch.expert_weights_scale.unwrap_or(1.0),
        );

        let latent_down = find_2d_tensor(index, layer, LayerTensorRole::FfnLatentDown);
        let latent_up = find_2d_tensor(index, layer, LayerTensorRole::FfnLatentUp);
        if let Some(ld) = latent_down {
            scratch.aux_a.resize(ld.n_rows, 0.0);
            engine.matvec(
                ld.bytes,
                ld.ggml_type,
                ld.n_rows,
                ld.n_cols,
                &scratch.normed,
                &mut scratch.aux_a,
            )?;
        } else {
            scratch.aux_a.resize(scratch.normed.len(), 0.0);
            scratch.aux_a.copy_from_slice(&scratch.normed);
        }
        let moe_dim = scratch.aux_a.len();

        let selected_ids: Vec<u32> = selected_experts.iter().map(|s| s.expert_id).collect();
        let (next_layer, next_next_layer) = next_two_moe_layers(arch.block_count, layer_idx);
        store.hint_layer_routed_ext(layer_idx, &selected_ids, next_layer, next_next_layer);

        scratch.aux_b.resize(moe_dim, 0.0);
        scratch.aux_b.fill(0.0);
        scratch.expert_out.resize(moe_dim, 0.0);
        for sel in &selected_experts {
            let loaded_exp = store.load_expert(layer_idx, sel.expert_id)?;
            if loaded_exp.cache_hit {
                moe_cache_hits += 1;
            } else {
                moe_cache_misses += 1;
            }
            let exp_w = resolve_expert_ffn_weights(index, loaded_exp.payload)?;
            scratch.up.resize(exp_w.up.n_rows, 0.0);
            engine.matvec(
                exp_w.up.bytes,
                exp_w.up.ggml_type,
                exp_w.up.n_rows,
                exp_w.up.n_cols,
                &scratch.aux_a,
                &mut scratch.up,
            )?;
            relu_sqr_inplace(&mut scratch.up);
            engine.matvec(
                exp_w.down.bytes,
                exp_w.down.ggml_type,
                exp_w.down.n_rows,
                exp_w.down.n_cols,
                &scratch.up,
                &mut scratch.expert_out,
            )?;
            add_scaled_assign(&mut scratch.aux_b, &scratch.expert_out, sel.weight)?;
        }

        scratch.ffn_out.resize(hidden_dim, 0.0);
        if let Some(lu) = latent_up {
            engine.matvec(
                lu.bytes,
                lu.ggml_type,
                lu.n_rows,
                lu.n_cols,
                &scratch.aux_b,
                &mut scratch.ffn_out,
            )?;
        } else {
            scratch.ffn_out.copy_from_slice(&scratch.aux_b);
        }

        if let Some((_, su, sd)) = find_shared_expert_tensors(index, layer) {
            scratch.up.resize(su.n_rows, 0.0);
            engine.matvec(
                su.bytes,
                su.ggml_type,
                su.n_rows,
                su.n_cols,
                &scratch.normed,
                &mut scratch.up,
            )?;
            relu_sqr_inplace(&mut scratch.up);
            scratch.expert_out.resize(hidden_dim, 0.0);
            engine.matvec(
                sd.bytes,
                sd.ggml_type,
                sd.n_rows,
                sd.n_cols,
                &scratch.up,
                &mut scratch.expert_out,
            )?;
            add_assign(&mut scratch.ffn_out, &scratch.expert_out)?;
        }
        add_assign(hidden, &scratch.ffn_out)?;
    } else {
        // Nemotron-H dense ReLU² FFN layer (`ffn_up -> relu^2 -> ffn_down`).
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
        scratch.up.resize(w_up.n_rows, 0.0);
        engine.matvec(
            w_up.bytes,
            w_up.ggml_type,
            w_up.n_rows,
            w_up.n_cols,
            &scratch.normed,
            &mut scratch.up,
        )?;
        if let Some(bu) = find_1d_tensor(index, layer, LayerTensorRole::FfnUp, true) {
            dequantize_1d_into(bu, &mut scratch.tmp_1d)?;
            add_assign(&mut scratch.up, &scratch.tmp_1d)?;
        }
        relu_sqr_inplace(&mut scratch.up);

        scratch.ffn_out.resize(hidden_dim, 0.0);
        engine.matvec(
            w_down.bytes,
            w_down.ggml_type,
            w_down.n_rows,
            w_down.n_cols,
            &scratch.up,
            &mut scratch.ffn_out,
        )?;
        if let Some(bd) = find_1d_tensor(index, layer, LayerTensorRole::FfnDown, true) {
            dequantize_1d_into(bd, &mut scratch.tmp_1d)?;
            add_assign(&mut scratch.ffn_out, &scratch.tmp_1d)?;
        }
        add_assign(hidden, &scratch.ffn_out)?;
    }

    let elapsed = t0.elapsed();
    Ok(LayerForwardReport {
        layer_index: layer_idx,
        used_moe,
        selected_experts,
        moe_cache_hits,
        moe_cache_misses,
        attn_duration: elapsed,
        ffn_duration: Duration::ZERO,
    })
}

// ============================================================================
// 4. Gemma 4 Helpers (Dual-Branch MoE, Per-Layer Embeddings, Layer Scale)
// ============================================================================

/// Applies Gemma 4 / EmbeddingGemma 2 Per-Layer Embedding (PLE) residual block & optional
/// `layer_output_scale` scalar multiplier to a single token hidden vector `hidden`.
pub(crate) fn apply_gemma4_ple_and_scale(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    ple_input: Option<&[f32]>,
    hidden: &mut [f32],
    scratch: &mut TransformerScratch,
) -> Result<()> {
    let eps = arch.rms_norm_eps.unwrap_or(1e-6);
    if let (Some(ple_in), Some(w_gate), Some(w_proj)) = (
        ple_input,
        find_2d_tensor(index, layer, LayerTensorRole::PerLayerInpGate),
        find_2d_tensor(index, layer, LayerTensorRole::PerLayerProj),
    ) {
        let ple_dim = w_gate.n_rows;
        scratch.ple_buf.resize(ple_dim, 0.0);
        engine.matvec(
            w_gate.bytes,
            w_gate.ggml_type,
            w_gate.n_rows,
            w_gate.n_cols,
            hidden,
            &mut scratch.ple_buf,
        )?;
        for (g, &p) in scratch.ple_buf.iter_mut().zip(ple_in.iter()) {
            *g = gelu_tanh(*g) * p;
        }
        scratch.proj_out.resize(hidden.len(), 0.0);
        engine.matvec(
            w_proj.bytes,
            w_proj.ggml_type,
            w_proj.n_rows,
            w_proj.n_cols,
            &scratch.ple_buf,
            &mut scratch.proj_out,
        )?;
        if let Some(post_norm) =
            find_1d_tensor(index, layer, LayerTensorRole::PerLayerPostNorm, false)
        {
            dequantize_1d_into(post_norm, &mut scratch.tmp_1d)?;
            scratch.normed.resize(hidden.len(), 0.0);
            scratch.normed.copy_from_slice(&scratch.proj_out);
            rms_norm(&mut scratch.proj_out, &scratch.normed, &scratch.tmp_1d, eps)?;
        }
        add_assign(hidden, &scratch.proj_out)?;
    }

    if let Some(scale_t) = find_any_vector_tensor(index, layer, LayerTensorRole::LayerOutScale, None)
    {
        dequantize_1d_into(scale_t, &mut scratch.tmp_1d)?;
        if let Some(&s) = scratch.tmp_1d.first() {
            for v in hidden.iter_mut() {
                *v *= s;
            }
        }
    }
    Ok(())
}

/// Batched version of [`apply_gemma4_ple_and_scale`] operating over all `seq_len` tokens in
/// `hidden_batch` (`seq_len * hidden_dim`) with 2 batched `engine.matmul` calls instead of
/// `2 * seq_len` per-token `matvec` calls.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_gemma4_ple_and_scale_batch(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    ple_batch: Option<&[f32]>,
    hidden_batch: &mut [f32],
    seq_len: usize,
    hidden_dim: usize,
    scratch: &mut TransformerScratch,
) -> Result<()> {
    if seq_len == 0 {
        return Ok(());
    }
    let expected_hidden = seq_len.saturating_mul(hidden_dim);
    if hidden_batch.len() != expected_hidden {
        return Err(ComputeError::DimensionMismatch {
            context: "apply_gemma4_ple_and_scale_batch hidden_batch",
            expected: expected_hidden,
            actual: hidden_batch.len(),
        });
    }
    let eps = arch.rms_norm_eps.unwrap_or(1e-6);
    if let (Some(ple_in), Some(w_gate), Some(w_proj)) = (
        ple_batch,
        find_2d_tensor(index, layer, LayerTensorRole::PerLayerInpGate),
        find_2d_tensor(index, layer, LayerTensorRole::PerLayerProj),
    ) {
        let ple_dim = w_gate.n_rows;
        let expected_ple = seq_len.saturating_mul(ple_dim);
        if ple_in.len() < expected_ple {
            return Err(ComputeError::DimensionMismatch {
                context: "apply_gemma4_ple_and_scale_batch ple_batch",
                expected: expected_ple,
                actual: ple_in.len(),
            });
        }
        scratch.ple_buf.resize(expected_ple, 0.0);
        engine.matmul(
            w_gate.bytes,
            w_gate.ggml_type,
            w_gate.n_rows,
            w_gate.n_cols,
            hidden_batch,
            seq_len,
            &mut scratch.ple_buf,
        )?;
        for (g, &p) in scratch.ple_buf.iter_mut().zip(ple_in[..expected_ple].iter()) {
            *g = gelu_tanh(*g) * p;
        }
        scratch.proj_out.resize(expected_hidden, 0.0);
        engine.matmul(
            w_proj.bytes,
            w_proj.ggml_type,
            w_proj.n_rows,
            w_proj.n_cols,
            &scratch.ple_buf,
            seq_len,
            &mut scratch.proj_out,
        )?;
        if let Some(post_norm) =
            find_1d_tensor(index, layer, LayerTensorRole::PerLayerPostNorm, false)
        {
            dequantize_1d_into(post_norm, &mut scratch.tmp_1d)?;
            scratch.normed.resize(expected_hidden, 0.0);
            scratch.normed.copy_from_slice(&scratch.proj_out);
            for t in 0..seq_len {
                rms_norm(
                    &mut scratch.proj_out[t * hidden_dim..(t + 1) * hidden_dim],
                    &scratch.normed[t * hidden_dim..(t + 1) * hidden_dim],
                    &scratch.tmp_1d,
                    eps,
                )?;
            }
        }
        add_assign(hidden_batch, &scratch.proj_out)?;
    }

    if let Some(scale_t) = find_any_vector_tensor(index, layer, LayerTensorRole::LayerOutScale, None)
    {
        dequantize_1d_into(scale_t, &mut scratch.tmp_1d)?;
        if let Some(&s) = scratch.tmp_1d.first() {
            for v in hidden_batch.iter_mut() {
                *v *= s;
            }
        }
    }
    Ok(())
}

/// Executes a Gemma 4 dual-branch MoE FFN block (`gemma4.cpp:367-437`):
/// `cur = post_ffw_norm(post_ffw_norm_1(dense_geglu(ffn_norm(attn_out))) + post_ffw_norm_2(moe_geglu(pre_ffw_norm_2(attn_out)))) + attn_out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_gemma4_dual_moe_ffn(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    hidden: &mut [f32],
    moe_store: &mut MoeExpertStore,
    scratch: &mut TransformerScratch,
) -> Result<(Vec<crate::moe::SelectedExpert>, usize, usize)> {
    let hidden_dim = hidden.len();
    let layer_idx = layer.layer_index;
    let eps = arch.rms_norm_eps.unwrap_or(1e-6);

    // Branch 1: Dense shared MLP (`ffn_norm` -> GeGLU -> `post_ffw_norm_1`).
    let ffn_norm = find_1d_tensor(index, layer, LayerTensorRole::FfnNorm, false).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::FfnNorm,
        },
    )?;
    dequantize_1d_into(ffn_norm, &mut scratch.tmp_1d)?;
    scratch.normed.resize(hidden_dim, 0.0);
    rms_norm(&mut scratch.normed, hidden, &scratch.tmp_1d, eps)?;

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

    scratch.gate.resize(w_gate.n_rows, 0.0);
    scratch.up.resize(w_up.n_rows, 0.0);
    let mut gu_tasks = [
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
    engine.matmul_group(w_gate.n_cols, &scratch.normed, 1, &mut gu_tasks)?;
    geglu_inplace(&mut scratch.gate, &scratch.up)?;

    // Zero-alloc mapping: aux_a = cur_mlp, aux_b = tmp/router_in, aux_c = cur_moe.
    scratch.aux_a.resize(hidden_dim, 0.0);
    engine.matvec(
        w_down.bytes,
        w_down.ggml_type,
        w_down.n_rows,
        w_down.n_cols,
        &scratch.gate,
        &mut scratch.aux_a,
    )?;
    if let Some(pn1) = find_1d_tensor(index, layer, LayerTensorRole::FfnPostNorm1, false) {
        dequantize_1d_into(pn1, &mut scratch.tmp_1d)?;
        scratch.aux_b.resize(hidden_dim, 0.0);
        scratch.aux_b.copy_from_slice(&scratch.aux_a);
        rms_norm(&mut scratch.aux_a, &scratch.aux_b, &scratch.tmp_1d, eps)?;
    }

    // Branch 2: Expert FFN (`pre_ffw_norm_2` -> custom router on `attn_out` -> GeGLU MoE -> `post_ffw_norm_2`).
    let pre_norm_2 = find_1d_tensor(index, layer, LayerTensorRole::FfnPreNorm2, false).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::FfnPreNorm2,
        },
    )?;
    dequantize_1d_into(pre_norm_2, &mut scratch.tmp_1d)?;
    rms_norm(&mut scratch.normed, hidden, &scratch.tmp_1d, eps)?;

    // Custom Gemma 4 router input: `rms_norm_unweighted(attn_out) / sqrt(n_embd) * ffn_gate_inp.scale`.
    scratch.aux_b.resize(hidden_dim, 0.0);
    scratch.aux_b.copy_from_slice(hidden);
    rms_norm_unweighted_inplace(&mut scratch.aux_b, eps);
    let inv_sqrt = 1.0 / (hidden_dim.max(1) as f32).sqrt();
    for v in &mut scratch.aux_b {
        *v *= inv_sqrt;
    }
    if let Some(scale_t) =
        find_any_vector_tensor(index, layer, LayerTensorRole::FfnGateInp, Some(".scale"))
    {
        dequantize_1d_into(scale_t, &mut scratch.tmp_1d)?;
        for (v, &s) in scratch.aux_b.iter_mut().zip(scratch.tmp_1d.iter()) {
            *v *= s;
        }
    }

    let router_w = find_2d_tensor(index, layer, LayerTensorRole::FfnGateInp).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::FfnGateInp,
        },
    )?;
    scratch.router_logits.resize(router_w.n_rows, 0.0);
    engine.matvec(
        router_w.bytes,
        router_w.ggml_type,
        router_w.n_rows,
        router_w.n_cols,
        &scratch.aux_b,
        &mut scratch.router_logits,
    )?;

    let top_k = arch.expert_used_count.unwrap_or(8) as usize;
    let router_n_experts = scratch.router_logits.len();
    maybe_apply_cache_route_affinity(
        moe_store,
        layer_idx,
        &mut scratch.router_logits,
        1,
        router_n_experts,
    );
    let selected = route_top_k_ex(
        &scratch.router_logits,
        None,
        top_k,
        ExpertGatingFunc::Softmax,
        true,
        1.0,
    );

    let selected_ids: Vec<u32> = selected.iter().map(|s| s.expert_id).collect();
    let (next_layer, next_next_layer) = next_two_moe_layers(arch.block_count, layer_idx);
    moe_store.hint_layer_routed_ext(layer_idx, &selected_ids, next_layer, next_next_layer);

    scratch.aux_c.resize(hidden_dim, 0.0);
    scratch.aux_c.fill(0.0);
    scratch.expert_out.resize(hidden_dim, 0.0);
    let mut hits = 0usize;
    let mut misses = 0usize;
    for sel in &selected {
        let loaded_exp = moe_store.load_expert(layer_idx, sel.expert_id)?;
        if loaded_exp.cache_hit {
            hits += 1;
        } else {
            misses += 1;
        }
        let exp_w = resolve_expert_ffn_weights(index, loaded_exp.payload)?;
        let gate_w = exp_w.gate.ok_or(ComputeError::MissingExpertTensor {
            layer_index: layer_idx,
            expert_id: sel.expert_id,
            kind: "ffn_gate",
        })?;
        scratch.gate.resize(gate_w.n_rows, 0.0);
        scratch.up.resize(exp_w.up.n_rows, 0.0);
        let mut gu_tasks = [
            CudaMatmulTask {
                weight_bytes: gate_w.bytes,
                weight_type: gate_w.ggml_type,
                n_rows: gate_w.n_rows,
                out_batch: &mut scratch.gate,
            },
            CudaMatmulTask {
                weight_bytes: exp_w.up.bytes,
                weight_type: exp_w.up.ggml_type,
                n_rows: exp_w.up.n_rows,
                out_batch: &mut scratch.up,
            },
        ];
        engine.matmul_group(gate_w.n_cols, &scratch.normed, 1, &mut gu_tasks)?;
        geglu_inplace(&mut scratch.gate, &scratch.up)?;
        engine.matvec(
            exp_w.down.bytes,
            exp_w.down.ggml_type,
            exp_w.down.n_rows,
            exp_w.down.n_cols,
            &scratch.gate,
            &mut scratch.expert_out,
        )?;
        add_scaled_assign(&mut scratch.aux_c, &scratch.expert_out, sel.weight)?;
    }

    if let Some(pn2) = find_1d_tensor(index, layer, LayerTensorRole::FfnPostNorm2, false) {
        dequantize_1d_into(pn2, &mut scratch.tmp_1d)?;
        scratch.aux_b.resize(hidden_dim, 0.0);
        scratch.aux_b.copy_from_slice(&scratch.aux_c);
        rms_norm(&mut scratch.aux_c, &scratch.aux_b, &scratch.tmp_1d, eps)?;
    }

    scratch.ffn_out.resize(hidden_dim, 0.0);
    for i in 0..hidden_dim {
        scratch.ffn_out[i] = scratch.aux_a[i] + scratch.aux_c[i];
    }
    if let Some(post_ffn_w) = find_1d_tensor(index, layer, LayerTensorRole::FfnPostNorm, false) {
        dequantize_1d_into(post_ffn_w, &mut scratch.tmp_1d)?;
        scratch.normed.copy_from_slice(&scratch.ffn_out);
        rms_norm(&mut scratch.ffn_out, &scratch.normed, &scratch.tmp_1d, eps)?;
    }
    add_assign(hidden, &scratch.ffn_out)?;
    Ok((selected, hits, misses))
}

pub(crate) fn moe_routing_config(
    arch: &ModelArchMeta,
    has_exp_probs_b: bool,
) -> (ExpertGatingFunc, bool, f32, bool) {
    match arch.architecture.as_str() {
        "llama4" => (
            ExpertGatingFunc::Llama4Sigmoid,
            false,
            arch.expert_weights_scale.unwrap_or(1.0),
            true,
        ),
        "gpt-oss" => (
            ExpertGatingFunc::SoftmaxWeight,
            false,
            arch.expert_weights_scale.unwrap_or(1.0),
            false,
        ),
        "deepseek2"
        | "deepseek32"
        | "deepseek4"
        | "deepseek41"
        | "glm4moe"
        | "glm-dsa"
        | "glm5-next"
        | "kimi-linear"
        | "kimi-k3"
        | "kimi-k31" => {
            let g = match arch.expert_gating_func {
                Some(2) => ExpertGatingFunc::Sigmoid,
                _ if has_exp_probs_b => ExpertGatingFunc::Sigmoid,
                _ => ExpertGatingFunc::Softmax,
            };
            (
                g,
                arch.expert_weights_norm.unwrap_or(true),
                arch.expert_weights_scale.unwrap_or(1.0),
                false,
            )
        }
        "minimax-m2" | "minimax-m3" | "mimo2" | "step35" => {
            let g = match arch.expert_gating_func {
                Some(1) => ExpertGatingFunc::Softmax,
                _ => ExpertGatingFunc::Sigmoid,
            };
            (
                g,
                arch.expert_weights_norm.unwrap_or(true),
                arch.expert_weights_scale.unwrap_or(1.0),
                false,
            )
        }
        "qwen35moe" | "qwen3next" | "qwen4exp" => (
            ExpertGatingFunc::Softmax,
            arch.expert_weights_norm.unwrap_or(true),
            arch.expert_weights_scale.unwrap_or(1.0),
            false,
        ),
        "olmoe" => (
            ExpertGatingFunc::Softmax,
            arch.expert_weights_norm.unwrap_or(false),
            arch.expert_weights_scale.unwrap_or(1.0),
            false,
        ),
        _ => (
            match arch.expert_gating_func {
                Some(2) => ExpertGatingFunc::Sigmoid,
                Some(3) => ExpertGatingFunc::SoftmaxWeight,
                _ => ExpertGatingFunc::Softmax,
            },
            arch.expert_weights_norm.unwrap_or(true),
            arch.expert_weights_scale.unwrap_or(1.0),
            false,
        ),
    }
}

fn apply_shared_expert_batched(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    batch_size: usize,
    hidden_dim: usize,
    scratch: &mut TransformerScratch,
) -> Result<()> {
    let Some((sg_opt, su, sd)) = find_shared_expert_tensors(index, layer) else {
        return Ok(());
    };
    scratch
        .expert_out
        .resize(batch_size.saturating_mul(hidden_dim), 0.0);
    if let Some(sg) = sg_opt {
        scratch.gate.resize(batch_size * sg.n_rows, 0.0);
        scratch.up.resize(batch_size * su.n_rows, 0.0);
        let mut sgu_tasks = [
            CudaMatmulTask {
                weight_bytes: sg.bytes,
                weight_type: sg.ggml_type,
                n_rows: sg.n_rows,
                out_batch: &mut scratch.gate,
            },
            CudaMatmulTask {
                weight_bytes: su.bytes,
                weight_type: su.ggml_type,
                n_rows: su.n_rows,
                out_batch: &mut scratch.up,
            },
        ];
        engine.matmul_group(sg.n_cols, &scratch.normed, batch_size, &mut sgu_tasks)?;
        if arch.uses_geglu() {
            geglu_inplace(&mut scratch.gate, &scratch.up)?;
        } else {
            swiglu_inplace(&mut scratch.gate, &scratch.up)?;
        }
        engine.matmul(
            sd.bytes,
            sd.ggml_type,
            sd.n_rows,
            sd.n_cols,
            &scratch.gate,
            batch_size,
            &mut scratch.expert_out,
        )?;
    } else {
        scratch.up.resize(batch_size * su.n_rows, 0.0);
        engine.matmul(
            su.bytes,
            su.ggml_type,
            su.n_rows,
            su.n_cols,
            &scratch.normed,
            batch_size,
            &mut scratch.up,
        )?;
        relu_sqr_inplace(&mut scratch.up);
        engine.matmul(
            sd.bytes,
            sd.ggml_type,
            sd.n_rows,
            sd.n_cols,
            &scratch.up,
            batch_size,
            &mut scratch.expert_out,
        )?;
    }

    if let Some(shexp_gate) =
        find_any_vector_tensor(index, layer, LayerTensorRole::FfnGateInpShexp, None)
    {
        dequantize_1d_into(shexp_gate, &mut scratch.tmp_1d)?;
        for b in 0..batch_size {
            let n_row = &scratch.normed[b * hidden_dim..(b + 1) * hidden_dim];
            let s = sigmoid(dot_f32(&scratch.tmp_1d, n_row));
            let dst = &mut scratch.ffn_out[b * hidden_dim..(b + 1) * hidden_dim];
            let src = &scratch.expert_out[b * hidden_dim..(b + 1) * hidden_dim];
            add_scaled_assign(dst, src, s)?;
        }
    } else {
        add_assign(&mut scratch.ffn_out, &scratch.expert_out)?;
    }
    Ok(())
}

/// Executes an expert-grouped batched sparse MoE FFN block across `batch_size` tokens on
/// `scratch.normed`, loading each unique active expert at most **once** per layer and running
/// batched GEMMs per active expert before applying optional `ffn_post_norm` and residual add into
/// `hidden_batch`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_general_moe_ffn_batch(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    router_w: LayerMatrix<'_>,
    batch_size: usize,
    hidden_dim: usize,
    hidden_batch: &mut [f32],
    moe_store: &mut MoeExpertStore,
    scratch: &mut TransformerScratch,
) -> Result<(Vec<crate::moe::SelectedExpert>, usize, usize)> {
    let layer_idx = layer.layer_index;
    let eps = arch.rms_norm_eps.unwrap_or(1e-5);
    let arch_name = arch.architecture.as_str();
    let n_experts = router_w.n_rows.max(1);

    scratch.router_logits.resize(batch_size * n_experts, 0.0);
    engine.matmul(
        router_w.bytes,
        router_w.ggml_type,
        router_w.n_rows,
        router_w.n_cols,
        &scratch.normed,
        batch_size,
        &mut scratch.router_logits,
    )?;
    if let Some(rb) = find_1d_tensor(index, layer, LayerTensorRole::FfnGateInp, true) {
        dequantize_1d_into(rb, &mut scratch.tmp_1d)?;
        for b in 0..batch_size {
            add_assign(
                &mut scratch.router_logits[b * n_experts..(b + 1) * n_experts],
                &scratch.tmp_1d,
            )?;
        }
    }

    let has_exp_probs_b =
        if let Some(pb) = find_any_vector_tensor(index, layer, LayerTensorRole::FfnExpProbsB, None)
        {
            dequantize_1d_into(pb, &mut scratch.exp_bias)?;
            true
        } else {
            false
        };
    let exp_probs_b = has_exp_probs_b.then_some(scratch.exp_bias.as_slice());

    let (gating, normalize_w, weight_scale, weight_before_ffn) =
        moe_routing_config(arch, has_exp_probs_b);
    let top_k = arch.expert_used_count.unwrap_or(2) as usize;

    maybe_apply_cache_route_affinity(
        moe_store,
        layer_idx,
        &mut scratch.router_logits,
        batch_size,
        n_experts,
    );

    let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_experts];
    let mut last_selected = Vec::new();
    for b in 0..batch_size {
        let logits_b = &scratch.router_logits[b * n_experts..(b + 1) * n_experts];
        let sel_list = route_top_k_ex(
            logits_b,
            exp_probs_b,
            top_k,
            gating,
            normalize_w,
            weight_scale,
        );
        for sel in &sel_list {
            if let Some(bucket) = buckets.get_mut(sel.expert_id as usize) {
                bucket.push((b, sel.weight));
            }
        }
        if b + 1 == batch_size {
            last_selected = sel_list;
        }
    }

    let unique_active_ids: Vec<u32> = buckets
        .iter()
        .enumerate()
        .filter_map(|(eid, list)| (!list.is_empty()).then_some(eid as u32))
        .collect();
    let (next_layer, next_next_layer) = next_two_moe_layers(arch.block_count, layer_idx);
    moe_store.hint_layer_routed_ext(
        layer_idx,
        &unique_active_ids,
        next_layer,
        next_next_layer,
    );

    scratch.ffn_out.resize(batch_size * hidden_dim, 0.0);
    scratch.ffn_out.fill(0.0);
    let mut hits = 0usize;
    let mut misses = 0usize;
    let can_try_gpu_fused = engine.has_cuda_gpu()
        && !weight_before_ffn
        && !arch.uses_geglu()
        && arch_name != "gpt-oss";
    let mut gpu_fused_started = false;
    let mut gpu_fused_finished = false;
    let mut tok_ids_scratch: Vec<u32> = Vec::new();
    let mut weights_scratch: Vec<f32> = Vec::new();

    for (eid, assigns) in buckets.iter().enumerate() {
        if assigns.is_empty() {
            continue;
        }
        let loaded_exp = moe_store.load_expert(layer_idx, eid as u32)?;
        if loaded_exp.cache_hit {
            hits += 1;
        } else {
            misses += 1;
        }
        let exp_w = resolve_expert_ffn_weights(index, loaded_exp.payload)?;
        let k_tok = assigns.len();
        if can_try_gpu_fused
            && !gpu_fused_finished
            && let Some(gate_w) = exp_w.gate
            && exp_w.gate_bias.is_none()
            && exp_w.up_bias.is_none()
            && exp_w.down_bias.is_none()
            && engine.supports_gpu_type(gate_w.ggml_type)
            && engine.supports_gpu_type(exp_w.up.ggml_type)
            && engine.supports_gpu_type(exp_w.down.ggml_type)
        {
            if !gpu_fused_started {
                engine.gpu_begin_moe_ffn_resident(batch_size, hidden_dim, Some(&scratch.normed))?;
                gpu_fused_started = true;
            }
            fn exp_to_gpu<'a>(m: crate::moe::ExpertMatrixView<'a>) -> crate::cuda::GpuMatrixRef<'a> {
                crate::cuda::GpuMatrixRef {
                    bytes: m.bytes,
                    ggml_type: m.ggml_type,
                    n_rows: m.n_rows,
                    n_cols: m.n_cols,
                }
            }
            tok_ids_scratch.clear();
            weights_scratch.clear();
            for &(b, w) in assigns {
                tok_ids_scratch.push(b as u32);
                weights_scratch.push(w);
            }
            engine.gpu_accumulate_moe_expert_resident(
                batch_size,
                hidden_dim,
                exp_to_gpu(gate_w),
                exp_to_gpu(exp_w.up),
                exp_to_gpu(exp_w.down),
                Some(&tok_ids_scratch),
                &weights_scratch,
            )?;
            continue;
        }
        if gpu_fused_started && !gpu_fused_finished {
            engine.gpu_finish_moe_ffn_resident(batch_size, hidden_dim, Some(&mut scratch.ffn_out))?;
            gpu_fused_finished = true;
        }

        scratch.aux_a.resize(k_tok * hidden_dim, 0.0);
        for (r, &(b, w)) in assigns.iter().enumerate() {
            let src = &scratch.normed[b * hidden_dim..(b + 1) * hidden_dim];
            let dst = &mut scratch.aux_a[r * hidden_dim..(r + 1) * hidden_dim];
            if weight_before_ffn {
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = s * w;
                }
            } else {
                dst.copy_from_slice(src);
            }
        }

        scratch.expert_out.resize(k_tok * hidden_dim, 0.0);
        if let Some(gate_w) = exp_w.gate {
            let ffn_dim = gate_w.n_rows;
            scratch.gate.resize(k_tok * ffn_dim, 0.0);
            scratch.up.resize(k_tok * exp_w.up.n_rows, 0.0);
            let mut gu_tasks = [
                CudaMatmulTask {
                    weight_bytes: gate_w.bytes,
                    weight_type: gate_w.ggml_type,
                    n_rows: gate_w.n_rows,
                    out_batch: &mut scratch.gate,
                },
                CudaMatmulTask {
                    weight_bytes: exp_w.up.bytes,
                    weight_type: exp_w.up.ggml_type,
                    n_rows: exp_w.up.n_rows,
                    out_batch: &mut scratch.up,
                },
            ];
            engine.matmul_group(gate_w.n_cols, &scratch.aux_a, k_tok, &mut gu_tasks)?;
            if let Some(gb) = exp_w.gate_bias {
                scratch.tmp_1d.resize(gb.len, 0.0);
                dequantize_row(gb.bytes, gb.ggml_type, &mut scratch.tmp_1d)?;
                for r in 0..k_tok {
                    add_assign(&mut scratch.gate[r * ffn_dim..(r + 1) * ffn_dim], &scratch.tmp_1d)?;
                }
            }
            if let Some(ub) = exp_w.up_bias {
                let up_dim = exp_w.up.n_rows;
                scratch.tmp_1d.resize(ub.len, 0.0);
                dequantize_row(ub.bytes, ub.ggml_type, &mut scratch.tmp_1d)?;
                for r in 0..k_tok {
                    add_assign(&mut scratch.up[r * up_dim..(r + 1) * up_dim], &scratch.tmp_1d)?;
                }
            }
            if arch_name == "gpt-oss" {
                swiglu_oai_inplace(&mut scratch.gate, &scratch.up, 1.702, 7.0)?;
            } else if arch.uses_geglu() {
                geglu_inplace(&mut scratch.gate, &scratch.up)?;
            } else {
                swiglu_inplace(&mut scratch.gate, &scratch.up)?;
            }
            engine.matmul(
                exp_w.down.bytes,
                exp_w.down.ggml_type,
                exp_w.down.n_rows,
                exp_w.down.n_cols,
                &scratch.gate,
                k_tok,
                &mut scratch.expert_out,
            )?;
        } else {
            let up_dim = exp_w.up.n_rows;
            scratch.up.resize(k_tok * up_dim, 0.0);
            engine.matmul(
                exp_w.up.bytes,
                exp_w.up.ggml_type,
                exp_w.up.n_rows,
                exp_w.up.n_cols,
                &scratch.aux_a,
                k_tok,
                &mut scratch.up,
            )?;
            if let Some(ub) = exp_w.up_bias {
                scratch.tmp_1d.resize(ub.len, 0.0);
                dequantize_row(ub.bytes, ub.ggml_type, &mut scratch.tmp_1d)?;
                for r in 0..k_tok {
                    add_assign(&mut scratch.up[r * up_dim..(r + 1) * up_dim], &scratch.tmp_1d)?;
                }
            }
            relu_sqr_inplace(&mut scratch.up);
            engine.matmul(
                exp_w.down.bytes,
                exp_w.down.ggml_type,
                exp_w.down.n_rows,
                exp_w.down.n_cols,
                &scratch.up,
                k_tok,
                &mut scratch.expert_out,
            )?;
        }

        if let Some(db) = exp_w.down_bias {
            scratch.tmp_1d.resize(db.len, 0.0);
            dequantize_row(db.bytes, db.ggml_type, &mut scratch.tmp_1d)?;
            for r in 0..k_tok {
                add_assign(
                    &mut scratch.expert_out[r * hidden_dim..(r + 1) * hidden_dim],
                    &scratch.tmp_1d,
                )?;
            }
        }

        for (r, &(b, w)) in assigns.iter().enumerate() {
            let out_scale = if weight_before_ffn { 1.0 } else { w };
            let src = &scratch.expert_out[r * hidden_dim..(r + 1) * hidden_dim];
            let dst = &mut scratch.ffn_out[b * hidden_dim..(b + 1) * hidden_dim];
            add_scaled_assign(dst, src, out_scale)?;
        }
    }
    if gpu_fused_started && !gpu_fused_finished {
        engine.gpu_finish_moe_ffn_resident(batch_size, hidden_dim, Some(&mut scratch.ffn_out))?;
    }

    apply_shared_expert_batched(engine, index, arch, layer, batch_size, hidden_dim, scratch)?;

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
    Ok((last_selected, hits, misses))
}

/// Executes a general MoE block (Llama 4, OpenAI `gpt-oss`, DeepSeek V2/V3/R1, Qwen3.5-MoE,
/// Qwen3-Next, Qwen2/3-MoE, Mixtral, OLMoE) on `scratch.normed`, applying optional `ffn_post_norm`
/// and adding the residual into `hidden`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_general_moe_ffn(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    router_w: LayerMatrix<'_>,
    hidden: &mut [f32],
    moe_store: &mut MoeExpertStore,
    scratch: &mut TransformerScratch,
) -> Result<(Vec<crate::moe::SelectedExpert>, usize, usize)> {
    let hidden_dim = hidden.len();
    let layer_idx = layer.layer_index;
    let eps = arch.rms_norm_eps.unwrap_or(1e-5);
    let arch_name = arch.architecture.as_str();

    scratch.router_logits.resize(router_w.n_rows, 0.0);
    engine.matvec(
        router_w.bytes,
        router_w.ggml_type,
        router_w.n_rows,
        router_w.n_cols,
        &scratch.normed,
        &mut scratch.router_logits,
    )?;
    if let Some(rb) = find_1d_tensor(index, layer, LayerTensorRole::FfnGateInp, true) {
        dequantize_1d_into(rb, &mut scratch.tmp_1d)?;
        add_assign(&mut scratch.router_logits, &scratch.tmp_1d)?;
    }

    let exp_probs_b =
        if let Some(pb) = find_any_vector_tensor(index, layer, LayerTensorRole::FfnExpProbsB, None)
        {
            dequantize_1d_into(pb, &mut scratch.exp_bias)?;
            Some(scratch.exp_bias.as_slice())
        } else {
            None
        };

    let (gating, normalize_w, weight_scale, weight_before_ffn) =
        moe_routing_config(arch, exp_probs_b.is_some());

    let top_k = arch.expert_used_count.unwrap_or(2) as usize;
    let router_n_experts = scratch.router_logits.len();
    maybe_apply_cache_route_affinity(
        moe_store,
        layer_idx,
        &mut scratch.router_logits,
        1,
        router_n_experts,
    );
    let selected_experts = route_top_k_ex(
        &scratch.router_logits,
        exp_probs_b,
        top_k,
        gating,
        normalize_w,
        weight_scale,
    );

    let selected_ids: Vec<u32> = selected_experts.iter().map(|s| s.expert_id).collect();
    let (next_layer, next_next_layer) = next_two_moe_layers(arch.block_count, layer_idx);
    moe_store.hint_layer_routed_ext(layer_idx, &selected_ids, next_layer, next_next_layer);

    scratch.ffn_out.resize(hidden_dim, 0.0);
    scratch.ffn_out.fill(0.0);
    scratch.expert_out.resize(hidden_dim, 0.0);
    let mut hits = 0usize;
    let mut misses = 0usize;
    let can_try_gpu_fused = engine.has_cuda_gpu()
        && !weight_before_ffn
        && !arch.uses_geglu()
        && arch_name != "gpt-oss";
    let mut gpu_fused_started = false;
    let mut gpu_fused_finished = false;

    for sel in &selected_experts {
        let loaded_exp = moe_store.load_expert(layer_idx, sel.expert_id)?;
        if loaded_exp.cache_hit {
            hits += 1;
        } else {
            misses += 1;
        }
        let exp_w = resolve_expert_ffn_weights(index, loaded_exp.payload)?;
        if can_try_gpu_fused
            && !gpu_fused_finished
            && let Some(gate_w) = exp_w.gate
            && exp_w.gate_bias.is_none()
            && exp_w.up_bias.is_none()
            && exp_w.down_bias.is_none()
            && engine.supports_gpu_type(gate_w.ggml_type)
            && engine.supports_gpu_type(exp_w.up.ggml_type)
            && engine.supports_gpu_type(exp_w.down.ggml_type)
        {
            if !gpu_fused_started {
                engine.gpu_begin_moe_ffn_resident(1, hidden_dim, Some(&scratch.normed))?;
                gpu_fused_started = true;
            }
            fn exp_to_gpu<'a>(m: crate::moe::ExpertMatrixView<'a>) -> crate::cuda::GpuMatrixRef<'a> {
                crate::cuda::GpuMatrixRef {
                    bytes: m.bytes,
                    ggml_type: m.ggml_type,
                    n_rows: m.n_rows,
                    n_cols: m.n_cols,
                }
            }
            let w_arr = [sel.weight];
            engine.gpu_accumulate_moe_expert_resident(
                1,
                hidden_dim,
                exp_to_gpu(gate_w),
                exp_to_gpu(exp_w.up),
                exp_to_gpu(exp_w.down),
                None,
                &w_arr,
            )?;
            continue;
        }
        if gpu_fused_started && !gpu_fused_finished {
            engine.gpu_finish_moe_ffn_resident(1, hidden_dim, Some(&mut scratch.ffn_out))?;
            gpu_fused_finished = true;
        }
        let inp: &[f32] = if weight_before_ffn {
            scratch.aux_a.resize(hidden_dim, 0.0);
            for (d, &s) in scratch.aux_a.iter_mut().zip(scratch.normed.iter()) {
                *d = s * sel.weight;
            }
            &scratch.aux_a
        } else {
            &scratch.normed
        };

        if let Some(gate_w) = exp_w.gate {
            let ffn_dim = gate_w.n_rows;
            scratch.gate.resize(ffn_dim, 0.0);
            scratch.up.resize(exp_w.up.n_rows, 0.0);
            let mut gu_tasks = [
                CudaMatmulTask {
                    weight_bytes: gate_w.bytes,
                    weight_type: gate_w.ggml_type,
                    n_rows: gate_w.n_rows,
                    out_batch: &mut scratch.gate,
                },
                CudaMatmulTask {
                    weight_bytes: exp_w.up.bytes,
                    weight_type: exp_w.up.ggml_type,
                    n_rows: exp_w.up.n_rows,
                    out_batch: &mut scratch.up,
                },
            ];
            engine.matmul_group(gate_w.n_cols, inp, 1, &mut gu_tasks)?;
            if let Some(gb) = exp_w.gate_bias {
                scratch.tmp_1d.resize(gb.len, 0.0);
                dequantize_row(gb.bytes, gb.ggml_type, &mut scratch.tmp_1d)?;
                add_assign(&mut scratch.gate, &scratch.tmp_1d)?;
            }
            if let Some(ub) = exp_w.up_bias {
                scratch.tmp_1d.resize(ub.len, 0.0);
                dequantize_row(ub.bytes, ub.ggml_type, &mut scratch.tmp_1d)?;
                add_assign(&mut scratch.up, &scratch.tmp_1d)?;
            }

            if arch_name == "gpt-oss" {
                swiglu_oai_inplace(&mut scratch.gate, &scratch.up, 1.702, 7.0)?;
            } else if arch.uses_geglu() {
                geglu_inplace(&mut scratch.gate, &scratch.up)?;
            } else {
                swiglu_inplace(&mut scratch.gate, &scratch.up)?;
            }

            engine.matvec(
                exp_w.down.bytes,
                exp_w.down.ggml_type,
                exp_w.down.n_rows,
                exp_w.down.n_cols,
                &scratch.gate,
                &mut scratch.expert_out,
            )?;
        } else {
            scratch.up.resize(exp_w.up.n_rows, 0.0);
            engine.matvec(
                exp_w.up.bytes,
                exp_w.up.ggml_type,
                exp_w.up.n_rows,
                exp_w.up.n_cols,
                inp,
                &mut scratch.up,
            )?;
            if let Some(ub) = exp_w.up_bias {
                scratch.tmp_1d.resize(ub.len, 0.0);
                dequantize_row(ub.bytes, ub.ggml_type, &mut scratch.tmp_1d)?;
                add_assign(&mut scratch.up, &scratch.tmp_1d)?;
            }
            relu_sqr_inplace(&mut scratch.up);
            engine.matvec(
                exp_w.down.bytes,
                exp_w.down.ggml_type,
                exp_w.down.n_rows,
                exp_w.down.n_cols,
                &scratch.up,
                &mut scratch.expert_out,
            )?;
        }

        if let Some(db) = exp_w.down_bias {
            scratch.tmp_1d.resize(db.len, 0.0);
            dequantize_row(db.bytes, db.ggml_type, &mut scratch.tmp_1d)?;
            add_assign(&mut scratch.expert_out, &scratch.tmp_1d)?;
        }

        let out_scale = if weight_before_ffn { 1.0 } else { sel.weight };
        add_scaled_assign(&mut scratch.ffn_out, &scratch.expert_out, out_scale)?;
    }
    if gpu_fused_started && !gpu_fused_finished {
        engine.gpu_finish_moe_ffn_resident(1, hidden_dim, Some(&mut scratch.ffn_out))?;
    }

    // Optional shared expert (`ffn_*_shexp` in Llama 4, DeepSeek, Qwen-MoE, Qwen 3.5 MoE, Qwen3-Next).
    if let Some((sg_opt, su, sd)) = find_shared_expert_tensors(index, layer) {
        if let Some(sg) = sg_opt {
            scratch.gate.resize(sg.n_rows, 0.0);
            scratch.up.resize(su.n_rows, 0.0);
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
            if arch.uses_geglu() {
                geglu_inplace(&mut scratch.gate, &scratch.up)?;
            } else {
                swiglu_inplace(&mut scratch.gate, &scratch.up)?;
            }
            engine.matvec(
                sd.bytes,
                sd.ggml_type,
                sd.n_rows,
                sd.n_cols,
                &scratch.gate,
                &mut scratch.expert_out,
            )?;
        } else {
            scratch.up.resize(su.n_rows, 0.0);
            engine.matvec(
                su.bytes,
                su.ggml_type,
                su.n_rows,
                su.n_cols,
                &scratch.normed,
                &mut scratch.up,
            )?;
            relu_sqr_inplace(&mut scratch.up);
            engine.matvec(
                sd.bytes,
                sd.ggml_type,
                sd.n_rows,
                sd.n_cols,
                &scratch.up,
                &mut scratch.expert_out,
            )?;
        }

        // Optional Qwen 3.5 MoE / Qwen3-Next scalar sigmoid gate (`ffn_gate_inp_shexp`).
        let shexp_scale = if let Some(shexp_gate) =
            find_any_vector_tensor(index, layer, LayerTensorRole::FfnGateInpShexp, None)
        {
            dequantize_1d_into(shexp_gate, &mut scratch.tmp_1d)?;
            sigmoid(dot_f32(&scratch.tmp_1d, &scratch.normed))
        } else {
            1.0
        };
        add_scaled_assign(&mut scratch.ffn_out, &scratch.expert_out, shexp_scale)?;
    }

    if let Some(post_ffn_w) = find_1d_tensor(index, layer, LayerTensorRole::FfnPostNorm, false) {
        dequantize_1d_into(post_ffn_w, &mut scratch.tmp_1d)?;
        scratch.normed.copy_from_slice(&scratch.ffn_out);
        rms_norm(&mut scratch.ffn_out, &scratch.normed, &scratch.tmp_1d, eps)?;
    }
    add_assign(hidden, &scratch.ffn_out)?;
    Ok((selected_experts, hits, misses))
}

// ============================================================================
// 5. Bidirectional Full-Sequence Embedding Layer (`gemma-embedding` / `gemma-embedding2`)
// ============================================================================

/// Executes a full-sequence **bidirectional** Transformer encoder layer (used by `gemma-embedding`
/// and `gemma-embedding2` with optional Per-Layer Embeddings and `layer_output_scale`).
///
/// `hidden_batch` has shape `[seq_len, hidden_dim]`; optional `ple_batch` has shape `[seq_len, ple_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn forward_bidirectional_layer(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    seq_len: usize,
    hidden_batch: &mut [f32],
    kv_cache: &mut KvCache,
    ple_batch: Option<&[f32]>,
    scratch: &mut TransformerScratch,
) -> Result<()> {
    if seq_len == 0 {
        return Ok(());
    }
    let spans = [(0, seq_len)];
    forward_bidirectional_layer_packed(
        engine,
        index,
        arch,
        layer,
        &spans,
        hidden_batch,
        kv_cache,
        ple_batch,
        scratch,
    )
}

/// Packed bidirectional transformer layer pass across multiple isolated token spans
/// `seq_spans` (`&[(span_start, span_end)]`, contiguous from 0), allowing multiple document chunks
/// to share weight reads and batched `matmul` / `matmul_group` kernels without cross-chunk attention
/// leakage or RoPE position drift.
#[allow(clippy::too_many_arguments)]
pub fn forward_bidirectional_layer_packed(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    seq_spans: &[(usize, usize)],
    hidden_batch: &mut [f32],
    kv_cache: &mut KvCache,
    ple_batch: Option<&[f32]>,
    scratch: &mut TransformerScratch,
) -> Result<()> {
    if seq_spans.is_empty() {
        return Ok(());
    }
    let mut seq_len = 0usize;
    for &(span_start, span_end) in seq_spans {
        if span_start != seq_len || span_end <= span_start {
            return Err(ComputeError::InvalidConfig(
                "seq_spans must be contiguous, non-empty, and start at 0",
            ));
        }
        seq_len = span_end;
    }
    let hidden_dim = arch
        .embedding_length
        .ok_or(ComputeError::InvalidConfig(
            "ModelArchMeta missing embedding_length",
        ))? as usize;
    let expected_hidden = seq_len.saturating_mul(hidden_dim);
    if hidden_batch.len() != expected_hidden {
        return Err(ComputeError::DimensionMismatch {
            context: "forward_bidirectional_layer_packed hidden_batch",
            expected: expected_hidden,
            actual: hidden_batch.len(),
        });
    }
    let n_heads = arch
        .head_count
        .ok_or(ComputeError::InvalidConfig(
            "ModelArchMeta missing head_count",
        ))? as usize;
    let layer_idx = layer.layer_index;
    let n_kv_heads = arch
        .layer_head_count_kv(layer_idx)
        .filter(|&v| v > 0)
        .unwrap_or(n_heads);
    let head_dim = arch.layer_head_dim(layer_idx).ok_or(ComputeError::InvalidConfig(
        "embedding_length must be divisible by head_count or key_length must be set",
    ))?;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let eps = arch.rms_norm_eps.unwrap_or(1e-6);
    let freq_base = arch.layer_rope_freq_base(layer_idx);
    let rope_scaling = rope_scaling_for_arch(arch);
    let rope_dim = arch.layer_rope_dim(layer_idx, head_dim);
    let rope_style = RopeStyle::for_architecture(&arch.architecture);
    let use_v_norm = matches!(
        arch.architecture.as_str(),
        "gemma4" | "gemma4-assistant" | "gemma-embedding2"
    );
    let kv_src_layer = arch.kv_source_layer(layer_idx) as usize;
    let has_own_kv = arch.layer_has_own_kv(layer_idx)
        && find_2d_tensor(index, layer, LayerTensorRole::AttnK).is_some();

    // 1. Pre-Attention RMSNorm across all tokens.
    let attn_norm_w = find_1d_tensor(index, layer, LayerTensorRole::AttnNorm, false).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnNorm,
        },
    )?;
    dequantize_1d_into(attn_norm_w, &mut scratch.tmp_1d)?;
    scratch.normed.resize(seq_len * hidden_dim, 0.0);
    for t in 0..seq_len {
        rms_norm(
            &mut scratch.normed[t * hidden_dim..(t + 1) * hidden_dim],
            &hidden_batch[t * hidden_dim..(t + 1) * hidden_dim],
            &scratch.tmp_1d,
            eps,
        )?;
    }

    // 2. Q/K/V projections grouped into a single matmul_group transaction.
    scratch.q.resize(seq_len * q_dim, 0.0);
    let wq = find_2d_tensor(index, layer, LayerTensorRole::AttnQ).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnQ,
        },
    )?;
    if has_own_kv {
        scratch.k.resize(seq_len * kv_dim, 0.0);
        scratch.v.resize(seq_len * kv_dim, 0.0);
        let wk = find_2d_tensor(index, layer, LayerTensorRole::AttnK).ok_or(
            ComputeError::MissingTensor {
                layer_index: layer_idx,
                role: LayerTensorRole::AttnK,
            },
        )?;
        if let Some(wv) = find_2d_tensor(index, layer, LayerTensorRole::AttnV) {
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
            engine.matmul_group(wq.n_cols, &scratch.normed, seq_len, &mut qkv_tasks)?;
        } else {
            let mut qk_tasks = [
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
            ];
            engine.matmul_group(wq.n_cols, &scratch.normed, seq_len, &mut qk_tasks)?;
            scratch.v.copy_from_slice(&scratch.k);
        }
    } else {
        engine.matmul(
            wq.bytes,
            wq.ggml_type,
            wq.n_rows,
            wq.n_cols,
            &scratch.normed,
            seq_len,
            &mut scratch.q,
        )?;
    }

    if let Some(qn) = find_1d_tensor(index, layer, LayerTensorRole::AttnQNorm, false) {
        dequantize_1d_into(qn, &mut scratch.tmp_1d)?;
        for t in 0..seq_len {
            rms_norm_heads_inplace(
                &mut scratch.q[t * q_dim..(t + 1) * q_dim],
                n_heads,
                head_dim,
                &scratch.tmp_1d,
                eps,
            )?;
        }
    }
    for &(span_start, span_end) in seq_spans {
        for t in span_start..span_end {
            apply_rope_yarn_inplace(
                &mut scratch.q[t * q_dim..(t + 1) * q_dim],
                n_heads,
                head_dim,
                rope_dim,
                t - span_start,
                freq_base,
                rope_scaling,
                rope_style,
            )?;
        }
    }

    if has_own_kv {
        if let Some(kn) = find_1d_tensor(index, layer, LayerTensorRole::AttnKNorm, false) {
            dequantize_1d_into(kn, &mut scratch.tmp_1d)?;
            for t in 0..seq_len {
                rms_norm_heads_inplace(
                    &mut scratch.k[t * kv_dim..(t + 1) * kv_dim],
                    n_kv_heads,
                    head_dim,
                    &scratch.tmp_1d,
                    eps,
                )?;
            }
        }
        if use_v_norm {
            for t in 0..seq_len {
                rms_norm_heads_unweighted_inplace(
                    &mut scratch.v[t * kv_dim..(t + 1) * kv_dim],
                    n_kv_heads,
                    head_dim,
                    eps,
                )?;
            }
        }
        for &(span_start, span_end) in seq_spans {
            for t in span_start..span_end {
                apply_rope_yarn_inplace(
                    &mut scratch.k[t * kv_dim..(t + 1) * kv_dim],
                    n_kv_heads,
                    head_dim,
                    rope_dim,
                    t - span_start,
                    freq_base,
                    rope_scaling,
                    rope_style,
                )?;
            }
        }
        for t in 0..seq_len {
            kv_cache.append_variable(
                layer_idx as usize,
                t,
                &scratch.k[t * kv_dim..(t + 1) * kv_dim],
                &scratch.v[t * kv_dim..(t + 1) * kv_dim],
                n_kv_heads,
                head_dim,
                head_dim,
            )?;
        }
    }

    // 3. Full-sequence bidirectional GQA attention isolated per chunk span.
    scratch.attn_out.resize(seq_len * q_dim, 0.0);
    let swa = arch.layer_sliding_window(layer_idx);
    let attn_scale = Some(arch.effective_attn_scale(head_dim));
    for &(span_start, span_end) in seq_spans {
        for t in span_start..span_end {
            kv_cache.compute_bidirectional_attention_gqa_range(
                kv_src_layer,
                t,
                span_start,
                span_end,
                &scratch.q[t * q_dim..(t + 1) * q_dim],
                n_heads,
                n_kv_heads,
                head_dim,
                swa,
                attn_scale,
                &mut scratch.attn_out[t * q_dim..(t + 1) * q_dim],
            )?;
        }
    }

    let wo = find_2d_tensor(index, layer, LayerTensorRole::AttnOutput).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnOutput,
        },
    )?;
    scratch.proj_out.resize(seq_len * hidden_dim, 0.0);
    engine.matmul(
        wo.bytes,
        wo.ggml_type,
        wo.n_rows,
        wo.n_cols,
        &scratch.attn_out,
        seq_len,
        &mut scratch.proj_out,
    )?;
    if let Some(post_attn_w) = find_1d_tensor(index, layer, LayerTensorRole::AttnPostNorm, false) {
        dequantize_1d_into(post_attn_w, &mut scratch.tmp_1d)?;
        scratch.normed.copy_from_slice(&scratch.proj_out);
        for t in 0..seq_len {
            rms_norm(
                &mut scratch.proj_out[t * hidden_dim..(t + 1) * hidden_dim],
                &scratch.normed[t * hidden_dim..(t + 1) * hidden_dim],
                &scratch.tmp_1d,
                eps,
            )?;
        }
    }
    add_assign(hidden_batch, &scratch.proj_out)?;

    // 4. GeGLU FFN block.
    let ffn_norm_w = find_1d_tensor(index, layer, LayerTensorRole::FfnNorm, false).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::FfnNorm,
        },
    )?;
    dequantize_1d_into(ffn_norm_w, &mut scratch.tmp_1d)?;
    for t in 0..seq_len {
        rms_norm(
            &mut scratch.normed[t * hidden_dim..(t + 1) * hidden_dim],
            &hidden_batch[t * hidden_dim..(t + 1) * hidden_dim],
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
    scratch.gate.resize(seq_len * ffn_dim, 0.0);
    scratch.up.resize(seq_len * ffn_dim, 0.0);
    scratch.ffn_out.resize(seq_len * hidden_dim, 0.0);

    let mut gu_tasks = [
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
    engine.matmul_group(w_gate.n_cols, &scratch.normed, seq_len, &mut gu_tasks)?;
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
        seq_len,
        &mut scratch.ffn_out,
    )?;
    if let Some(post_ffn_w) = find_1d_tensor(index, layer, LayerTensorRole::FfnPostNorm, false) {
        dequantize_1d_into(post_ffn_w, &mut scratch.tmp_1d)?;
        scratch.normed.copy_from_slice(&scratch.ffn_out);
        for t in 0..seq_len {
            rms_norm(
                &mut scratch.ffn_out[t * hidden_dim..(t + 1) * hidden_dim],
                &scratch.normed[t * hidden_dim..(t + 1) * hidden_dim],
                &scratch.tmp_1d,
                eps,
            )?;
        }
    }
    add_assign(hidden_batch, &scratch.ffn_out)?;

    // 5. Batched Per-Layer Embedding (PLE) + Layer output scale across all tokens.
    if ple_batch.is_some()
        || find_any_vector_tensor(index, layer, LayerTensorRole::LayerOutScale, None).is_some()
    {
        apply_gemma4_ple_and_scale_batch(
            engine,
            index,
            arch,
            layer,
            ple_batch,
            hidden_batch,
            seq_len,
            hidden_dim,
            scratch,
        )?;
    }
    Ok(())
}
