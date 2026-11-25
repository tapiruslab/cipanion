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
use crate::moe::{ExpertGatingFunc, resolve_expert_ffn_weights, route_top_k_ex};
use crate::ops::{
    RopeScalingCfg, RopeStyle, add_assign, add_scaled_assign, apply_rope_yarn_inplace,
    geglu_inplace, gelu_tanh, l2_norm_heads_inplace, relu_sqr_inplace, rms_norm,
    rms_norm_heads_inplace, rms_norm_heads_unweighted_inplace, rms_norm_unweighted_inplace,
    sigmoid, silu, softplus, swiglu_inplace, swiglu_oai_inplace,
};
use crate::quant::{dequantize_row, dot_f32, row_byte_size};
use crate::recurrent::{step_causal_conv1d_silu, step_gated_delta_net, step_mamba2_scan};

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
pub(crate) fn rope_scaling_for_arch(arch: &ModelArchMeta) -> RopeScalingCfg {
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
            | "qwen35"
            | "qwen35moe"
            | "qwen3next"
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
        "qwen35" | "qwen35moe" | "qwen3next"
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

    let n_embd_head_k_mla = arch
        .key_length_mla
        .map(|v| v as usize)
        .unwrap_or(q_total_dim / n_heads.max(1));
    let n_nope = n_embd_head_k_mla.saturating_sub(n_rot);

    // 2. Compressed KV + K_pe projection (`wkv_a_mqa`).
    let kv_a_out_len = wkv_a.n_rows;
    scratch.mla_buf.resize(kv_a_out_len, 0.0);
    engine.matvec(
        wkv_a.bytes,
        wkv_a.ggml_type,
        wkv_a.n_rows,
        wkv_a.n_cols,
        &scratch.normed,
        &mut scratch.mla_buf,
    )?;

    let mut kv_cmpr = vec![0.0f32; kv_lora_rank];
    dequantize_1d_into(kv_a_norm, &mut scratch.tmp_1d)?;
    rms_norm(
        &mut kv_cmpr,
        &scratch.mla_buf[..kv_lora_rank],
        &scratch.tmp_1d,
        eps,
    )?;

    let mut k_pe = scratch.mla_buf[kv_lora_rank..kv_lora_rank + n_rot].to_vec();

    // 3. Decoupled Interleaved RoPE on trailing `q_pe` (`[n_heads, n_rot]`) and `k_pe` (`[1, n_rot]`).
    let freq_base = arch.layer_rope_freq_base(layer_idx);
    let rope_scaling = rope_scaling_for_arch(arch);
    let rope_style = RopeStyle::for_architecture(&arch.architecture);

    let mut q_pe = vec![0.0f32; n_heads * n_rot];
    for h in 0..n_heads {
        let src = &scratch.q[h * n_embd_head_k_mla + n_nope..h * n_embd_head_k_mla + n_embd_head_k_mla];
        q_pe[h * n_rot..(h + 1) * n_rot].copy_from_slice(src);
    }
    apply_rope_yarn_inplace(
        &mut q_pe,
        n_heads,
        n_rot,
        n_rot,
        pos,
        freq_base,
        rope_scaling,
        rope_style,
    )?;
    apply_rope_yarn_inplace(
        &mut k_pe,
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
        let wk_head_bytes = wk_row_bytes * wk_b.dim1;
        let wv_row_bytes = row_byte_size(wv_b.ggml_type, wv_b.dim0)?;
        let wv_head_bytes = wv_row_bytes * wv_b.dim1;

        let mut q_absorbed = vec![0.0f32; n_heads * k_head_dim];
        for h in 0..n_heads {
            let q_nope_h = &scratch.q[h * n_embd_head_k_mla..h * n_embd_head_k_mla + n_nope];
            let wk_h = &wk_b.bytes[h * wk_head_bytes..(h + 1) * wk_head_bytes];
            let dst = &mut q_absorbed[h * k_head_dim..h * k_head_dim + kv_lora_rank];
            engine.matvec(wk_h, wk_b.ggml_type, wk_b.dim1, wk_b.dim0, q_nope_h, dst)?;
            q_absorbed[h * k_head_dim + kv_lora_rank..(h + 1) * k_head_dim]
                .copy_from_slice(&q_pe[h * n_rot..(h + 1) * n_rot]);
        }

        // Cache K = [kv_cmpr, k_pe] (1 MQA head) and V = kv_cmpr (1 MQA head).
        let mut k_cached = Vec::with_capacity(k_head_dim);
        k_cached.extend_from_slice(&kv_cmpr);
        k_cached.extend_from_slice(&k_pe);
        kv_cache.append_variable(
            layer_idx as usize,
            pos,
            &k_cached,
            &kv_cmpr,
            1,
            k_head_dim,
            v_head_dim,
        )?;

        let mut attn_latent = vec![0.0f32; n_heads * v_head_dim];
        engine.flash_attention_gqa_ext(
            kv_cache,
            layer_idx as usize,
            pos,
            &q_absorbed,
            n_heads,
            1,
            k_head_dim,
            v_head_dim,
            arch.attn_logit_softcapping,
            arch.layer_sliding_window(layer_idx),
            Some(kq_scale),
            None,
            &mut attn_latent,
        )?;

        // Decompress V output per head via `wv_b[h]` (`kv_lora_rank -> n_v`).
        scratch.attn_out.resize(n_heads * n_v, 0.0);
        for h in 0..n_heads {
            let lat_h = &attn_latent[h * v_head_dim..(h + 1) * v_head_dim];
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
        let mut kv_decompressed = vec![0.0f32; wkv_b.n_rows];
        engine.matvec(
            wkv_b.bytes,
            wkv_b.ggml_type,
            wkv_b.n_rows,
            wkv_b.n_cols,
            &kv_cmpr,
            &mut kv_decompressed,
        )?;

        let k_head_dim = n_nope + n_rot;
        let mut q_full = vec![0.0f32; n_heads * k_head_dim];
        let mut k_full = vec![0.0f32; n_heads * k_head_dim];
        let mut v_full = vec![0.0f32; n_heads * n_v];
        for h in 0..n_heads {
            q_full[h * k_head_dim..h * k_head_dim + n_nope]
                .copy_from_slice(&scratch.q[h * n_embd_head_k_mla..h * n_embd_head_k_mla + n_nope]);
            q_full[h * k_head_dim + n_nope..(h + 1) * k_head_dim]
                .copy_from_slice(&q_pe[h * n_rot..(h + 1) * n_rot]);

            let src_kv = &kv_decompressed[h * (n_nope + n_v)..(h + 1) * (n_nope + n_v)];
            k_full[h * k_head_dim..h * k_head_dim + n_nope].copy_from_slice(&src_kv[..n_nope]);
            k_full[h * k_head_dim + n_nope..(h + 1) * k_head_dim].copy_from_slice(&k_pe);
            v_full[h * n_v..(h + 1) * n_v].copy_from_slice(&src_kv[n_nope..n_nope + n_v]);
        }

        kv_cache.append_variable(
            layer_idx as usize,
            pos,
            &k_full,
            &v_full,
            n_heads,
            k_head_dim,
            n_v,
        )?;
        scratch.attn_out.resize(n_heads * n_v, 0.0);
        engine.flash_attention_gqa_ext(
            kv_cache,
            layer_idx as usize,
            pos,
            &q_full,
            n_heads,
            n_heads,
            k_head_dim,
            n_v,
            arch.attn_logit_softcapping,
            arch.layer_sliding_window(layer_idx),
            Some(kq_scale),
            None,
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
    let key_dim = head_dim * n_k_heads;
    let value_dim = arch
        .ssm_inner_size
        .map(|v| v as usize)
        .unwrap_or(head_dim * n_v_heads);
    let head_v_dim = value_dim / n_v_heads.max(1);
    let conv_dim = 2 * key_dim + value_dim;

    // 1. Project `(qkv_mixed, z)` via fused `attn_qkv_gate`, separate `(attn_qkv, attn_gate)`, or `ssm_in`.
    let mut qkv_mixed = vec![0.0f32; conv_dim];
    let mut z = vec![0.0f32; value_dim];
    if let Some(wqkv_z) = find_2d_tensor(index, layer, LayerTensorRole::AttnQkvGate)
        .or_else(|| find_2d_tensor(index, layer, LayerTensorRole::SsmIn))
    {
        scratch.ssm_buf.resize(wqkv_z.n_rows, 0.0);
        engine.matvec(
            wqkv_z.bytes,
            wqkv_z.ggml_type,
            wqkv_z.n_rows,
            wqkv_z.n_cols,
            &scratch.normed,
            &mut scratch.ssm_buf,
        )?;
        qkv_mixed.copy_from_slice(&scratch.ssm_buf[..conv_dim]);
        z.copy_from_slice(&scratch.ssm_buf[conv_dim..conv_dim + value_dim]);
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
        engine.matvec(
            wqkv.bytes,
            wqkv.ggml_type,
            wqkv.n_rows,
            wqkv.n_cols,
            &scratch.normed,
            &mut qkv_mixed,
        )?;
        engine.matvec(
            wgate.bytes,
            wgate.ggml_type,
            wgate.n_rows,
            wgate.n_cols,
            &scratch.normed,
            &mut z,
        )?;
    }

    // 2. Project `(beta, alpha)` via fused `ssm_ba` / `ssm_beta_alpha` or separate `(ssm_beta, ssm_alpha)`.
    let mut beta = vec![0.0f32; n_v_heads];
    let mut alpha = vec![0.0f32; n_v_heads];
    if let Some(wba) = find_2d_tensor(index, layer, LayerTensorRole::SsmBetaAlpha) {
        let mut ba = vec![0.0f32; wba.n_rows];
        engine.matvec(
            wba.bytes,
            wba.ggml_type,
            wba.n_rows,
            wba.n_cols,
            &scratch.normed,
            &mut ba,
        )?;
        beta.copy_from_slice(&ba[..n_v_heads]);
        alpha.copy_from_slice(&ba[n_v_heads..2 * n_v_heads]);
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
        engine.matvec(
            wbeta.bytes,
            wbeta.ggml_type,
            wbeta.n_rows,
            wbeta.n_cols,
            &scratch.normed,
            &mut beta,
        )?;
        engine.matvec(
            walpha.bytes,
            walpha.ggml_type,
            walpha.n_rows,
            walpha.n_cols,
            &scratch.normed,
            &mut alpha,
        )?;
    }

    for b in &mut beta {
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
    let mut dt_vec = Vec::new();
    let mut a_vec = Vec::new();
    dequantize_1d_into(dt_bias, &mut dt_vec)?;
    dequantize_1d_into(ssm_a, &mut a_vec)?;

    let mut gate_log_decay = vec![0.0f32; n_v_heads];
    for h in 0..n_v_heads {
        gate_log_decay[h] = softplus(alpha[h] + dt_vec[h]) * a_vec[h];
    }

    // 3. Causal depthwise 1D convolution + SiLU.
    let conv_w_t = find_any_vector_tensor(index, layer, LayerTensorRole::SsmConv1d, Some(".weight"))
        .or_else(|| find_any_vector_tensor(index, layer, LayerTensorRole::SsmConv1d, None))
        .ok_or(ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::SsmConv1d,
        })?;
    let mut conv_w = Vec::new();
    dequantize_1d_into(conv_w_t, &mut conv_w)?;

    let conv_b = if let Some(cb) = find_1d_tensor(index, layer, LayerTensorRole::SsmConv1d, true) {
        let mut v = Vec::new();
        dequantize_1d_into(cb, &mut v)?;
        Some(v)
    } else {
        None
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
        &qkv_mixed,
        &conv_w,
        conv_b.as_deref(),
        d_conv,
        &mut scratch.ssm_conv_out,
    );

    // 4. Split `(Q, K, V)`, L2-normalize `Q` & `K` per head, and step Gated DeltaNet recurrence.
    let mut q_conv = scratch.ssm_conv_out[..key_dim].to_vec();
    let mut k_conv = scratch.ssm_conv_out[key_dim..2 * key_dim].to_vec();
    let v_conv = &scratch.ssm_conv_out[2 * key_dim..2 * key_dim + value_dim];
    l2_norm_heads_inplace(&mut q_conv, n_k_heads, head_dim, eps)?;
    l2_norm_heads_inplace(&mut k_conv, n_k_heads, head_dim, eps)?;

    scratch.attn_out.resize(value_dim, 0.0);
    step_gated_delta_net(
        ssm_state,
        &q_conv,
        &k_conv,
        v_conv,
        &gate_log_decay,
        &beta,
        n_k_heads,
        n_v_heads,
        head_v_dim,
        &mut scratch.attn_out,
    );

    // 5. Gated RMSNorm (`rms_norm(out, ssm_norm) * silu(z)`).
    if let Some(norm_t) = find_any_vector_tensor(index, layer, LayerTensorRole::SsmNorm, None) {
        dequantize_1d_into(norm_t, &mut scratch.tmp_1d)?;
        if scratch.tmp_1d.len() == head_v_dim {
            rms_norm_heads_inplace(&mut scratch.attn_out, n_v_heads, head_v_dim, &scratch.tmp_1d, eps)?;
        } else if scratch.tmp_1d.len() == value_dim {
            let copy = scratch.attn_out.clone();
            rms_norm(&mut scratch.attn_out, &copy, &scratch.tmp_1d, eps)?;
        }
    }
    for (o, &zv) in scratch.attn_out.iter_mut().zip(z.iter()) {
        *o *= silu(zv);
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

        let z = scratch.ssm_buf[..d_inner].to_vec();
        let xbc_in = scratch.ssm_buf[d_inner..d_inner + conv_channels].to_vec();
        let mut dt = scratch.ssm_buf[d_inner + conv_channels..d_inner + conv_channels + n_ssm_head]
            .to_vec();

        if let Some(dt_b) = find_any_vector_tensor(index, layer, LayerTensorRole::SsmDt, None) {
            dequantize_1d_into(dt_b, &mut scratch.tmp_1d)?;
            add_assign(&mut dt, &scratch.tmp_1d)?;
        }

        let conv_w_t =
            find_any_vector_tensor(index, layer, LayerTensorRole::SsmConv1d, Some(".weight"))
                .or_else(|| find_any_vector_tensor(index, layer, LayerTensorRole::SsmConv1d, None))
                .ok_or(ComputeError::MissingTensor {
                    layer_index: layer_idx,
                    role: LayerTensorRole::SsmConv1d,
                })?;
        let mut conv_w = Vec::new();
        dequantize_1d_into(conv_w_t, &mut conv_w)?;
        let conv_b =
            if let Some(cb) = find_1d_tensor(index, layer, LayerTensorRole::SsmConv1d, true) {
                let mut v = Vec::new();
                dequantize_1d_into(cb, &mut v)?;
                Some(v)
            } else {
                None
            };

        let a_t = find_any_vector_tensor(index, layer, LayerTensorRole::SsmA, None).ok_or(
            ComputeError::MissingTensor {
                layer_index: layer_idx,
                role: LayerTensorRole::SsmA,
            },
        )?;
        let mut a_vec = Vec::new();
        dequantize_1d_into(a_t, &mut a_vec)?;
        let mut d_vec = Vec::new();
        if let Some(d_t) = find_any_vector_tensor(index, layer, LayerTensorRole::SsmD, None) {
            dequantize_1d_into(d_t, &mut d_vec)?;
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
            &xbc_in,
            &conv_w,
            conv_b.as_deref(),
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
            &dt,
            &a_vec,
            b_proj,
            c_proj,
            &d_vec,
            n_ssm_head,
            head_dim,
            n_group,
            d_state,
            &mut scratch.attn_out,
        );

        // `y = y * silu(z)` then grouped RMSNorm (`mamba-base.cpp:274-284`).
        for (y, &zv) in scratch.attn_out.iter_mut().zip(z.iter()) {
            *y *= silu(zv);
        }
        if let Some(norm_t) = find_any_vector_tensor(index, layer, LayerTensorRole::SsmNorm, None) {
            dequantize_1d_into(norm_t, &mut scratch.tmp_1d)?;
            let group_size = d_inner / n_group.max(1);
            if scratch.tmp_1d.len() == d_inner {
                for g in 0..n_group {
                    let slice = &mut scratch.attn_out[g * group_size..(g + 1) * group_size];
                    let w_g = &scratch.tmp_1d[g * group_size..(g + 1) * group_size];
                    let copy = slice.to_vec();
                    rms_norm(slice, &copy, w_g, eps)?;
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
        let moe_input: Vec<f32> = if let Some(ld) = latent_down {
            let mut lat = vec![0.0f32; ld.n_rows];
            engine.matvec(
                ld.bytes,
                ld.ggml_type,
                ld.n_rows,
                ld.n_cols,
                &scratch.normed,
                &mut lat,
            )?;
            lat
        } else {
            scratch.normed.clone()
        };
        let moe_dim = moe_input.len();

        let mut moe_accum = vec![0.0f32; moe_dim];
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
                &moe_input,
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
            add_scaled_assign(&mut moe_accum, &scratch.expert_out, sel.weight)?;
        }

        scratch.ffn_out.resize(hidden_dim, 0.0);
        if let Some(lu) = latent_up {
            engine.matvec(
                lu.bytes,
                lu.ggml_type,
                lu.n_rows,
                lu.n_cols,
                &moe_accum,
                &mut scratch.ffn_out,
            )?;
        } else {
            scratch.ffn_out.copy_from_slice(&moe_accum);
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

    let mut cur_mlp = vec![0.0f32; hidden_dim];
    engine.matvec(
        w_down.bytes,
        w_down.ggml_type,
        w_down.n_rows,
        w_down.n_cols,
        &scratch.gate,
        &mut cur_mlp,
    )?;
    if let Some(pn1) = find_1d_tensor(index, layer, LayerTensorRole::FfnPostNorm1, false) {
        dequantize_1d_into(pn1, &mut scratch.tmp_1d)?;
        let copy = cur_mlp.clone();
        rms_norm(&mut cur_mlp, &copy, &scratch.tmp_1d, eps)?;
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
    let mut router_in = hidden.to_vec();
    rms_norm_unweighted_inplace(&mut router_in, eps);
    let inv_sqrt = 1.0 / (hidden_dim.max(1) as f32).sqrt();
    for v in &mut router_in {
        *v *= inv_sqrt;
    }
    if let Some(scale_t) =
        find_any_vector_tensor(index, layer, LayerTensorRole::FfnGateInp, Some(".scale"))
    {
        dequantize_1d_into(scale_t, &mut scratch.tmp_1d)?;
        for (v, &s) in router_in.iter_mut().zip(scratch.tmp_1d.iter()) {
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
        &router_in,
        &mut scratch.router_logits,
    )?;

    let top_k = arch.expert_used_count.unwrap_or(8) as usize;
    let selected = route_top_k_ex(
        &scratch.router_logits,
        None,
        top_k,
        ExpertGatingFunc::Softmax,
        true,
        1.0,
    );

    let mut cur_moe = vec![0.0f32; hidden_dim];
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
        engine.matvec(
            gate_w.bytes,
            gate_w.ggml_type,
            gate_w.n_rows,
            gate_w.n_cols,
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
        geglu_inplace(&mut scratch.gate, &scratch.up)?;
        engine.matvec(
            exp_w.down.bytes,
            exp_w.down.ggml_type,
            exp_w.down.n_rows,
            exp_w.down.n_cols,
            &scratch.gate,
            &mut scratch.expert_out,
        )?;
        add_scaled_assign(&mut cur_moe, &scratch.expert_out, sel.weight)?;
    }

    if let Some(pn2) = find_1d_tensor(index, layer, LayerTensorRole::FfnPostNorm2, false) {
        dequantize_1d_into(pn2, &mut scratch.tmp_1d)?;
        let copy = cur_moe.clone();
        rms_norm(&mut cur_moe, &copy, &scratch.tmp_1d, eps)?;
    }

    scratch.ffn_out.resize(hidden_dim, 0.0);
    for i in 0..hidden_dim {
        scratch.ffn_out[i] = cur_mlp[i] + cur_moe[i];
    }
    if let Some(post_ffn_w) = find_1d_tensor(index, layer, LayerTensorRole::FfnPostNorm, false) {
        dequantize_1d_into(post_ffn_w, &mut scratch.tmp_1d)?;
        scratch.normed.copy_from_slice(&scratch.ffn_out);
        rms_norm(&mut scratch.ffn_out, &scratch.normed, &scratch.tmp_1d, eps)?;
    }
    add_assign(hidden, &scratch.ffn_out)?;
    Ok((selected, hits, misses))
}

/// Executes a general MoE block (Llama 4, OpenAI `gpt-oss`, DeepSeek V2/V3/R1, Qwen3.5-MoE,
/// Qwen3-Next, Qwen2/3-MoE, Mixtral) on `scratch.normed`, applying optional `ffn_post_norm`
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

    let (gating, normalize_w, weight_scale, weight_before_ffn) = match arch_name {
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
        "deepseek2" => {
            let g = match arch.expert_gating_func {
                Some(2) => ExpertGatingFunc::Sigmoid,
                _ if exp_probs_b.is_some() => ExpertGatingFunc::Sigmoid,
                _ => ExpertGatingFunc::Softmax,
            };
            (
                g,
                arch.expert_weights_norm.unwrap_or(true),
                arch.expert_weights_scale.unwrap_or(1.0),
                false,
            )
        }
        "qwen35moe" | "qwen3next" => (
            ExpertGatingFunc::Softmax,
            arch.expert_weights_norm.unwrap_or(true),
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
    };

    let top_k = arch.expert_used_count.unwrap_or(2) as usize;
    let selected_experts = route_top_k_ex(
        &scratch.router_logits,
        exp_probs_b,
        top_k,
        gating,
        normalize_w,
        weight_scale,
    );

    scratch.ffn_out.resize(hidden_dim, 0.0);
    scratch.ffn_out.fill(0.0);
    scratch.expert_out.resize(hidden_dim, 0.0);
    let mut hits = 0usize;
    let mut misses = 0usize;
    let mut scaled_in = Vec::new();

    for sel in &selected_experts {
        let loaded_exp = moe_store.load_expert(layer_idx, sel.expert_id)?;
        if loaded_exp.cache_hit {
            hits += 1;
        } else {
            misses += 1;
        }
        let exp_w = resolve_expert_ffn_weights(index, loaded_exp.payload)?;
        let inp: &[f32] = if weight_before_ffn {
            scaled_in.resize(hidden_dim, 0.0);
            for (d, &s) in scaled_in.iter_mut().zip(scratch.normed.iter()) {
                *d = s * sel.weight;
            }
            &scaled_in
        } else {
            &scratch.normed
        };

        if let Some(gate_w) = exp_w.gate {
            let ffn_dim = gate_w.n_rows;
            scratch.gate.resize(ffn_dim, 0.0);
            scratch.up.resize(exp_w.up.n_rows, 0.0);
            engine.matvec(
                gate_w.bytes,
                gate_w.ggml_type,
                gate_w.n_rows,
                gate_w.n_cols,
                inp,
                &mut scratch.gate,
            )?;
            if let Some(gb) = exp_w.gate_bias {
                scratch.tmp_1d.resize(gb.len, 0.0);
                dequantize_row(gb.bytes, gb.ggml_type, &mut scratch.tmp_1d)?;
                add_assign(&mut scratch.gate, &scratch.tmp_1d)?;
            }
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

    // 2. Q/K/V projections (with optional `wv` fallback to raw `K` & KV-sharing in EmbeddingGemma 2).
    scratch.q.resize(seq_len * q_dim, 0.0);
    let wq = find_2d_tensor(index, layer, LayerTensorRole::AttnQ).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnQ,
        },
    )?;
    engine.matmul(
        wq.bytes,
        wq.ggml_type,
        wq.n_rows,
        wq.n_cols,
        &scratch.normed,
        seq_len,
        &mut scratch.q,
    )?;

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
    for t in 0..seq_len {
        apply_rope_yarn_inplace(
            &mut scratch.q[t * q_dim..(t + 1) * q_dim],
            n_heads,
            head_dim,
            rope_dim,
            t,
            freq_base,
            rope_scaling,
            rope_style,
        )?;
    }

    if has_own_kv {
        scratch.k.resize(seq_len * kv_dim, 0.0);
        scratch.v.resize(seq_len * kv_dim, 0.0);
        let wk = find_2d_tensor(index, layer, LayerTensorRole::AttnK).ok_or(
            ComputeError::MissingTensor {
                layer_index: layer_idx,
                role: LayerTensorRole::AttnK,
            },
        )?;
        engine.matmul(
            wk.bytes,
            wk.ggml_type,
            wk.n_rows,
            wk.n_cols,
            &scratch.normed,
            seq_len,
            &mut scratch.k,
        )?;
        if let Some(wv) = find_2d_tensor(index, layer, LayerTensorRole::AttnV) {
            engine.matmul(
                wv.bytes,
                wv.ggml_type,
                wv.n_rows,
                wv.n_cols,
                &scratch.normed,
                seq_len,
                &mut scratch.v,
            )?;
        } else {
            scratch.v.copy_from_slice(&scratch.k);
        }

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
        for t in 0..seq_len {
            apply_rope_yarn_inplace(
                &mut scratch.k[t * kv_dim..(t + 1) * kv_dim],
                n_kv_heads,
                head_dim,
                rope_dim,
                t,
                freq_base,
                rope_scaling,
                rope_style,
            )?;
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

    // 3. Full-sequence bidirectional GQA attention.
    scratch.attn_out.resize(seq_len * q_dim, 0.0);
    let swa = arch.layer_sliding_window(layer_idx);
    let attn_scale = Some(arch.effective_attn_scale(head_dim));
    for t in 0..seq_len {
        kv_cache.compute_bidirectional_attention_gqa(
            kv_src_layer,
            t,
            seq_len,
            &scratch.q[t * q_dim..(t + 1) * q_dim],
            n_heads,
            n_kv_heads,
            head_dim,
            swa,
            attn_scale,
            &mut scratch.attn_out[t * q_dim..(t + 1) * q_dim],
        )?;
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

    // 5. Per-Layer Embedding (PLE) + Layer output scale per token.
    let ple_dim = arch.embedding_length_per_layer.unwrap_or(0) as usize;
    if ple_batch.is_some() || find_any_vector_tensor(index, layer, LayerTensorRole::LayerOutScale, None).is_some() {
        for t in 0..seq_len {
            let ple_slice = ple_batch.and_then(|pb| {
                if ple_dim > 0 && (t + 1) * ple_dim <= pb.len() {
                    Some(&pb[t * ple_dim..(t + 1) * ple_dim])
                } else {
                    None
                }
            });
            apply_gemma4_ple_and_scale(
                engine,
                index,
                arch,
                layer,
                ple_slice,
                &mut hidden_batch[t * hidden_dim..(t + 1) * hidden_dim],
                scratch,
            )?;
        }
    }
    Ok(())
}
