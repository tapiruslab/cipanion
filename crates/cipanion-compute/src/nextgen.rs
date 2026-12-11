//! Composable next-generation 2026 Transformer & Hybrid primitives:
//! - Hyper-Connections (HC) multi-stream residual mixers: Low-Rank Gated (`qwen4exp`) and Sinkhorn-Knopp (`deepseek4`, `deepseek41`, `glm5-next`, `kimi-k3`, `kimi-k31`)
//! - Per-Layer N-gram Hash Embeddings (`per_layer_token_embd` + dilated depthwise causal conv1d)
//! - Sparse Attention Indexers: QSA key-pool block selection (`qwen4exp`, `glm5-next`) and DSA token selection (`deepseek32`, `deepseek4`, `deepseek41`, `glm-dsa`, `mistral-large4`, `minimax-m3`)

use std::collections::HashMap;

use cipanion_core::{GgufIndex, LayerTensorRole, ModelArchMeta};
use cipanion_io_streamer::LoadedLayer;

use crate::backend::ComputeEngine;
use crate::engines::{
    dequantize_1d_into, find_1d_tensor, find_2d_tensor, find_any_vector_tensor,
    rope_scaling_for_arch,
};
use crate::error::{ComputeError, Result};
use crate::ops::{
    RopeStyle, apply_rope_yarn_inplace, layer_norm, rms_norm, rms_norm_heads_inplace, sigmoid,
    silu,
};
use crate::quant::dot_f32;

/// Sub-block selector for Hyper-Connections pre-mix / post-combine helpers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HcSubblock {
    Attn,
    Ffn,
}

/// Runs either Low-Rank (`qwen4exp`) or Sinkhorn (`deepseek4`/`deepseek41`/`glm5-next`)
/// Hyper-Connection pre-mixing for `subblock`, writing the collapsed stream (`[hidden_dim]`)
/// into `mixed_out`. Returns `Ok(None)` if this layer has no HC mixer tensors.
#[allow(clippy::too_many_arguments)]
pub fn hc_pre_mix_layer(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    subblock: HcSubblock,
    res_hc: &[f32],
    eps: f32,
    mixed_out: &mut [f32],
) -> Result<Option<HcMixOutput>> {
    if !arch.uses_hyper_connections() {
        return Ok(None);
    }
    let hc = arch.hc_mult();
    let n_embd = mixed_out.len();
    let (norm_r, down_r, up_r, inj_r, di_r, fn_r, base_r, scale_r) = match subblock {
        HcSubblock::Attn => (
            LayerTensorRole::HcAttnNorm,
            LayerTensorRole::HcAttnDown,
            LayerTensorRole::HcAttnUp,
            LayerTensorRole::HcAttnInject,
            LayerTensorRole::HcAttnDownInject,
            LayerTensorRole::HcAttnFn,
            LayerTensorRole::HcAttnBase,
            LayerTensorRole::HcAttnScale,
        ),
        HcSubblock::Ffn => (
            LayerTensorRole::HcFfnNorm,
            LayerTensorRole::HcFfnDown,
            LayerTensorRole::HcFfnUp,
            LayerTensorRole::HcFfnInject,
            LayerTensorRole::HcFfnDownInject,
            LayerTensorRole::HcFfnFn,
            LayerTensorRole::HcFfnBase,
            LayerTensorRole::HcFfnScale,
        ),
    };

    if let (Some(norm_w), Some(up_w)) = (
        find_any_vector_tensor(index, layer, norm_r, Some(".weight")),
        find_2d_tensor(index, layer, up_r),
    ) {
        let down_opt = find_2d_tensor(index, layer, down_r)
            .map(|m| (m.bytes, m.ggml_type, m.n_rows, m.n_cols));
        let inj_opt = find_2d_tensor(index, layer, inj_r)
            .map(|m| (m.bytes, m.ggml_type, m.n_rows, m.n_cols));
        let di_opt = find_2d_tensor(index, layer, di_r)
            .map(|m| (m.bytes, m.ggml_type, m.n_rows, m.n_cols));
        let inject = hc_mix_low_rank(
            engine,
            res_hc,
            n_embd,
            hc,
            eps,
            norm_w.bytes,
            norm_w.ggml_type,
            down_opt,
            (up_w.bytes, up_w.ggml_type, up_w.n_rows, up_w.n_cols),
            inj_opt,
            di_opt,
            mixed_out,
        )?;
        return Ok(Some(HcMixOutput::LowRank { inject }));
    }

    if let (Some(fn_w), Some(base_w), Some(scale_w)) = (
        find_2d_tensor(index, layer, fn_r),
        find_any_vector_tensor(index, layer, base_r, Some(".weight")),
        find_any_vector_tensor(index, layer, scale_r, Some(".weight")),
    ) {
        let hc_eps = arch.hc_eps.unwrap_or(1e-4);
        let iters = arch.hc_sinkhorn_iters.unwrap_or(20) as usize;
        let (post, comb) = hc_mix_sinkhorn(
            engine,
            res_hc,
            n_embd,
            hc,
            eps,
            hc_eps,
            iters,
            fn_w.bytes,
            fn_w.ggml_type,
            fn_w.n_rows,
            fn_w.n_cols,
            base_w.bytes,
            base_w.ggml_type,
            scale_w.bytes,
            scale_w.ggml_type,
            mixed_out,
        )?;
        return Ok(Some(HcMixOutput::Sinkhorn { post, comb }));
    }

    Ok(None)
}

/// Applies the matching Hyper-Connections residual combine after `subblock` finishes.
pub fn hc_post_combine_layer(
    res_hc: &mut [f32],
    block_out: &[f32],
    mix_out: &HcMixOutput,
    n_embd: usize,
    hc: usize,
) -> Result<()> {
    match mix_out {
        HcMixOutput::HeadOnly => Ok(()),
        HcMixOutput::LowRank { inject } => {
            hc_combine_low_rank(res_hc, block_out, inject, n_embd, hc)
        }
        HcMixOutput::Sinkhorn { post, comb } => {
            hc_combine_sinkhorn(res_hc, block_out, post, comb, n_embd, hc)
        }
    }
}

/// Intermediate state returned by a Hyper-Connection pre-subblock mix step.
#[derive(Debug, Clone)]
pub enum HcMixOutput {
    /// No active scatter state (`output_hc_*` head mixer).
    HeadOnly,
    /// Low-rank Hyper-Connections (`qwen4exp`) scatter logits (`[hc]`).
    LowRank { inject: Vec<f32> },
    /// Full-rank Sinkhorn-Knopp Hyper-Connections (`deepseek4` et al.) post weights (`[hc]`) and doubly-stochastic comb (`[hc * hc]`).
    Sinkhorn { post: Vec<f32>, comb: Vec<f32> },
}

/// Applies grouped per-stream RMSNorm: each `hc` slice of length `n_embd` is RMS-normalized
/// independently, then multiplied by its corresponding `[n_embd]` slice of `weight` (`[n_embd * hc]`).
pub fn grouped_rms_norm(
    out: &mut [f32],
    x: &[f32],
    weight: &[f32],
    n_embd: usize,
    hc: usize,
    eps: f32,
) -> Result<()> {
    let expected = n_embd.saturating_mul(hc);
    if out.len() != expected || x.len() != expected || weight.len() != expected {
        return Err(ComputeError::DimensionMismatch {
            context: "grouped_rms_norm",
            expected,
            actual: if x.len() != expected {
                x.len()
            } else if weight.len() != expected {
                weight.len()
            } else {
                out.len()
            },
        });
    }
    for c in 0..hc {
        let s = c * n_embd;
        let e = s + n_embd;
        rms_norm(&mut out[s..e], &x[s..e], &weight[s..e], eps)?;
    }
    Ok(())
}

/// Executes Qwen4-style Low-Rank Gated Hyper-Connection pre-mixing on `res_hc` (`[n_embd * hc]`),
/// writing the collapsed `[n_embd]` stream into `mixed_out` and returning scatter `inject` logits.
#[allow(clippy::too_many_arguments)]
pub fn hc_mix_low_rank(
    engine: &ComputeEngine,
    res_hc: &[f32],
    n_embd: usize,
    hc: usize,
    eps: f32,
    w_norm_bytes: &[u8],
    w_norm_type: cipanion_core::GgmlType,
    w_down_bytes: Option<(&[u8], cipanion_core::GgmlType, usize, usize)>,
    w_up_bytes: (&[u8], cipanion_core::GgmlType, usize, usize),
    w_inject_bytes: Option<(&[u8], cipanion_core::GgmlType, usize, usize)>,
    w_down_inject_bytes: Option<(&[u8], cipanion_core::GgmlType, usize, usize)>,
    mixed_out: &mut [f32],
) -> Result<Vec<f32>> {
    let hc_dim = n_embd.saturating_mul(hc);
    if res_hc.len() != hc_dim || mixed_out.len() != n_embd || hc == 0 {
        return Err(ComputeError::DimensionMismatch {
            context: "hc_mix_low_rank",
            expected: hc_dim,
            actual: res_hc.len(),
        });
    }

    let mut norm_w = vec![0.0f32; hc_dim];
    crate::quant::dequantize_row(w_norm_bytes, w_norm_type, &mut norm_w)?;

    let mut xn = vec![0.0f32; hc_dim];
    grouped_rms_norm(&mut xn, res_hc, &norm_w, n_embd, hc, eps)?;

    let inv_hc = 1.0f32 / (hc as f32);
    let mut inject = Vec::new();
    let mut lo = if let Some((b, ty, rows, cols)) = w_down_inject_bytes {
        if rows <= hc {
            return Err(ComputeError::DimensionMismatch {
                context: "hc_down_inject rows",
                expected: hc + 1,
                actual: rows,
            });
        }
        let mut combined = vec![0.0f32; rows];
        engine.matvec(b, ty, rows, cols, &xn, &mut combined)?;
        for v in &mut combined {
            *v *= inv_hc;
        }
        let n_lo = rows - hc;
        inject = combined[n_lo..].to_vec();
        combined[..n_lo].to_vec()
    } else if let Some((b, ty, rows, cols)) = w_down_bytes {
        let mut lo_buf = vec![0.0f32; rows];
        engine.matvec(b, ty, rows, cols, &xn, &mut lo_buf)?;
        for v in &mut lo_buf {
            *v *= inv_hc;
        }
        if let Some((ib, ity, irows, icols)) = w_inject_bytes {
            inject.resize(irows, 0.0);
            engine.matvec(ib, ity, irows, icols, &xn, &mut inject)?;
            for v in &mut inject {
                *v *= inv_hc;
            }
        }
        lo_buf
    } else {
        return Err(ComputeError::InvalidConfig(
            "Low-rank HC requires either hc_down_inject or hc_down",
        ));
    };

    for v in &mut lo {
        *v = silu(*v);
    }

    let (ub, uty, urows, ucols) = w_up_bytes;
    let mut gate = vec![0.0f32; urows];
    engine.matvec(ub, uty, urows, ucols, &lo, &mut gate)?;
    if gate.len() != hc_dim {
        return Err(ComputeError::DimensionMismatch {
            context: "hc_up output",
            expected: hc_dim,
            actual: gate.len(),
        });
    }

    mixed_out.fill(0.0);
    for c in 0..hc {
        let off = c * n_embd;
        for j in 0..n_embd {
            mixed_out[j] += xn[off + j] * sigmoid(gate[off + j]);
        }
    }
    for v in mixed_out.iter_mut() {
        *v *= inv_hc;
    }

    Ok(inject)
}

/// Applies Qwen4-style Low-Rank Hyper-Connection post-subblock scatter:
/// `res_hc[c, j] += block_out[j] * (2.0 * sigmoid(inject[c]))`.
pub fn hc_combine_low_rank(
    res_hc: &mut [f32],
    block_out: &[f32],
    inject: &[f32],
    n_embd: usize,
    hc: usize,
) -> Result<()> {
    let hc_dim = n_embd.saturating_mul(hc);
    if res_hc.len() != hc_dim || block_out.len() != n_embd || inject.len() != hc {
        return Err(ComputeError::DimensionMismatch {
            context: "hc_combine_low_rank",
            expected: hc_dim,
            actual: res_hc.len(),
        });
    }
    for (c, &inj_logit) in inject.iter().enumerate() {
        let w = 2.0f32 * sigmoid(inj_logit);
        let dst = &mut res_hc[c * n_embd..(c + 1) * n_embd];
        for j in 0..n_embd {
            dst[j] += block_out[j] * w;
        }
    }
    Ok(())
}

/// Runs Sinkhorn-Knopp doubly-stochastic normalization over an `[hc, hc]` matrix (`dst + src * hc`).
pub fn sinkhorn_knopp_inplace(mat: &mut [f32], hc: usize, iters: usize) {
    if hc == 0 || mat.len() != hc * hc {
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in mat.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        max_v = 0.0;
    }
    for v in mat.iter_mut() {
        *v = (*v - max_v).exp();
    }
    for _ in 0..iters.max(1) {
        // Normalize columns (each src sum across dst = 1).
        for src in 0..hc {
            let mut sum = 0.0f32;
            for dst in 0..hc {
                sum += mat[src * hc + dst];
            }
            let inv = 1.0f32 / sum.max(1e-12);
            for dst in 0..hc {
                mat[src * hc + dst] *= inv;
            }
        }
        // Normalize rows (each dst sum across src = 1).
        for dst in 0..hc {
            let mut sum = 0.0f32;
            for src in 0..hc {
                sum += mat[src * hc + dst];
            }
            let inv = 1.0f32 / sum.max(1e-12);
            for src in 0..hc {
                mat[src * hc + dst] *= inv;
            }
        }
    }
}

/// Executes DeepSeek-V4 / GLM5-Next Sinkhorn-Knopp Hyper-Connection pre-mixing on `res_hc`.
#[allow(clippy::too_many_arguments)]
pub fn hc_mix_sinkhorn(
    engine: &ComputeEngine,
    res_hc: &[f32],
    n_embd: usize,
    hc: usize,
    rms_eps: f32,
    hc_eps: f32,
    sinkhorn_iters: usize,
    hc_fn_bytes: &[u8],
    hc_fn_type: cipanion_core::GgmlType,
    hc_fn_rows: usize,
    hc_fn_cols: usize,
    hc_base_bytes: &[u8],
    hc_base_type: cipanion_core::GgmlType,
    hc_scale_bytes: &[u8],
    hc_scale_type: cipanion_core::GgmlType,
    mixed_out: &mut [f32],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let hc_dim = n_embd.saturating_mul(hc);
    let mix_dim = (2 + hc) * hc;
    if res_hc.len() != hc_dim || mixed_out.len() != n_embd || hc_fn_rows != mix_dim {
        return Err(ComputeError::DimensionMismatch {
            context: "hc_mix_sinkhorn",
            expected: mix_dim,
            actual: hc_fn_rows,
        });
    }

    let unit_w = vec![1.0f32; hc_dim];
    let mut flat_norm = vec![0.0f32; hc_dim];
    rms_norm(&mut flat_norm, res_hc, &unit_w, rms_eps)?;

    let mut mixes = vec![0.0f32; mix_dim];
    engine.matvec(
        hc_fn_bytes,
        hc_fn_type,
        hc_fn_rows,
        hc_fn_cols,
        &flat_norm,
        &mut mixes,
    )?;

    let mut base = vec![0.0f32; mix_dim];
    crate::quant::dequantize_row(hc_base_bytes, hc_base_type, &mut base)?;
    let scale_elem_b = crate::quant::row_byte_size(hc_scale_type, 1).unwrap_or(4).max(1);
    let scale_len = hc_scale_bytes.len() / scale_elem_b;
    let mut scale = vec![1.0f32; scale_len.max(3)];
    let _ = crate::quant::dequantize_row(hc_scale_bytes, hc_scale_type, &mut scale);
    let s_pre = scale.first().copied().unwrap_or(1.0);
    let s_post = scale.get(1).copied().unwrap_or(1.0);
    let s_comb = scale.get(2).copied().unwrap_or(1.0);

    let mut pre = vec![0.0f32; hc];
    let mut post = vec![0.0f32; hc];
    for c in 0..hc {
        pre[c] = sigmoid(mixes[c] * s_pre + base[c]) + hc_eps;
        post[c] = 2.0f32 * sigmoid(mixes[hc + c] * s_post + base[hc + c]);
    }

    let mut comb = vec![0.0f32; hc * hc];
    for i in 0..(hc * hc) {
        comb[i] = mixes[2 * hc + i] * s_comb + base[2 * hc + i];
    }
    sinkhorn_knopp_inplace(&mut comb, hc, sinkhorn_iters);

    mixed_out.fill(0.0);
    for (c, &w) in pre.iter().enumerate() {
        let stream = &res_hc[c * n_embd..(c + 1) * n_embd];
        for j in 0..n_embd {
            mixed_out[j] += stream[j] * w;
        }
    }

    Ok((post, comb))
}

/// Applies DeepSeek-V4 Sinkhorn Hyper-Connection combine:
/// `res_new[dst] = post[dst] * block_out + sum_src comb[src * hc + dst] * res_hc[src]`.
pub fn hc_combine_sinkhorn(
    res_hc: &mut [f32],
    block_out: &[f32],
    post: &[f32],
    comb: &[f32],
    n_embd: usize,
    hc: usize,
) -> Result<()> {
    let hc_dim = n_embd.saturating_mul(hc);
    if res_hc.len() != hc_dim
        || block_out.len() != n_embd
        || post.len() != hc
        || comb.len() != hc * hc
    {
        return Err(ComputeError::DimensionMismatch {
            context: "hc_combine_sinkhorn",
            expected: hc_dim,
            actual: res_hc.len(),
        });
    }
    let prev = res_hc.to_vec();
    for dst in 0..hc {
        let p = post[dst];
        let out_slice = &mut res_hc[dst * n_embd..(dst + 1) * n_embd];
        for j in 0..n_embd {
            let mut acc = p * block_out[j];
            for src in 0..hc {
                acc += comb[src * hc + dst] * prev[src * n_embd + j];
            }
            out_slice[j] = acc;
        }
    }
    Ok(())
}

/// Computes `qwen4exp` rolling XOR N-gram PLE row indices for `token_id`.
///
/// Matches `llm_graph_input_qwen4exp_ple::set_input`:
/// `prev_tokens_oldest_first` contains at least `ngram_size - 1` predecessors (or fewer at BoS).
/// Any `>= 0` token equal to `eos_token_id` cuts the lookback window at itself and resets older positions to EOS.
pub fn compute_ple_ngram_row_indices(
    arch: &ModelArchMeta,
    token_id: u32,
    prev_tokens_oldest_first: &[u32],
    out_rows: &mut Vec<usize>,
) -> Result<()> {
    let ngram = arch.ple_ngram_size.unwrap_or(0) as usize;
    let per_gram = arch.ple_heads_per_ngram.unwrap_or(0) as usize;
    let n_heads = arch.ple_n_heads();
    if ngram < 2 || per_gram == 0 || n_heads == 0 {
        out_rows.clear();
        return Ok(());
    }
    if arch.ple_layer_multipliers.len() < ngram
        || arch.ple_head_offsets.len() < n_heads
        || arch.ple_head_vocab_sizes.len() < n_heads
    {
        return Err(ComputeError::InvalidConfig(
            "qwen4exp PLE N-gram metadata arrays are incomplete",
        ));
    }

    let eos = arch.ple_eos_token_id.unwrap_or(0) as u64;
    let mut ctx = vec![eos; ngram];
    ctx[0] = token_id as u64;
    let mut cut = false;
    let avail = prev_tokens_oldest_first.len();
    for s in 1..ngram {
        if cut || s > avail {
            cut = true;
            ctx[s] = eos;
        } else {
            let tok = prev_tokens_oldest_first[avail - s] as u64;
            if tok == eos {
                cut = true;
                ctx[s] = eos;
            } else {
                ctx[s] = tok;
            }
        }
    }

    out_rows.resize(n_heads, 0);
    for n in 2..=ngram {
        let mut mixed = ctx[0].wrapping_mul(arch.ple_layer_multipliers[0]);
        for (&tok, &mult) in ctx.iter().zip(arch.ple_layer_multipliers.iter()).take(n).skip(1) {
            mixed ^= tok.wrapping_mul(mult);
        }
        let base = (n - 2) * per_gram;
        for g in 0..per_gram {
            let h = base + g;
            let vocab = arch.ple_head_vocab_sizes[h].max(1);
            let offset = arch.ple_head_offsets[h];
            out_rows[h] = (mixed % vocab + offset) as usize;
        }
    }

    Ok(())
}

/// Applies `qwen4exp` Per-Layer N-gram Hash injection + dilated depthwise causal conv1d
/// directly to the multi-stream residual `res_hc` (`[n_embd * hc]`).
#[allow(clippy::too_many_arguments)]
pub fn apply_qwen4_ple_layer(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    ple_emb: &[f32],
    res_hc: &mut [f32],
    conv_state: &mut Vec<f32>,
) -> Result<()> {
    let n_embd = arch
        .embedding_length
        .ok_or(ComputeError::InvalidConfig(
            "ModelArchMeta missing embedding_length",
        ))? as usize;
    let hc = arch.hc_mult();
    let hc_dim = n_embd.saturating_mul(hc);
    if res_hc.len() != hc_dim {
        return Err(ComputeError::DimensionMismatch {
            context: "apply_qwen4_ple_layer res_hc",
            expected: hc_dim,
            actual: res_hc.len(),
        });
    }

    let layer_idx = layer.layer_index;
    let eps = arch.rms_norm_eps.unwrap_or(1e-6);
    let ple_key_w = find_2d_tensor(index, layer, LayerTensorRole::PleKey).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::PleKey,
        },
    )?;
    let ple_val_w = find_2d_tensor(index, layer, LayerTensorRole::PleValue).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::PleValue,
        },
    )?;

    let mut key = vec![0.0f32; hc_dim];
    let mut value = vec![0.0f32; n_embd];
    engine.matvec(
        ple_key_w.bytes,
        ple_key_w.ggml_type,
        ple_key_w.n_rows,
        ple_key_w.n_cols,
        ple_emb,
        &mut key,
    )?;
    engine.matvec(
        ple_val_w.bytes,
        ple_val_w.ggml_type,
        ple_val_w.n_rows,
        ple_val_w.n_cols,
        ple_emb,
        &mut value,
    )?;

    let nk_t = find_any_vector_tensor(index, layer, LayerTensorRole::PleNormKey, Some(".weight"))
        .ok_or(ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::PleNormKey,
        })?;
    let nq_t = find_any_vector_tensor(index, layer, LayerTensorRole::PleNormQuery, Some(".weight"))
        .ok_or(ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::PleNormQuery,
        })?;
    let nc_t = find_any_vector_tensor(index, layer, LayerTensorRole::PleNormConv, Some(".weight"))
        .ok_or(ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::PleNormConv,
        })?;
    let conv_w_t = find_any_vector_tensor(index, layer, LayerTensorRole::PleConv1d, Some(".weight"))
        .ok_or(ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::PleConv1d,
        })?;

    let mut w_buf = Vec::new();
    dequantize_1d_into(nk_t, &mut w_buf)?;
    let mut key_n = vec![0.0f32; hc_dim];
    grouped_rms_norm(&mut key_n, &key, &w_buf, n_embd, hc, eps)?;

    dequantize_1d_into(nq_t, &mut w_buf)?;
    let mut query_n = vec![0.0f32; hc_dim];
    grouped_rms_norm(&mut query_n, res_hc, &w_buf, n_embd, hc, eps)?;

    let inv_sqrt_d = 1.0f32 / (n_embd.max(1) as f32).sqrt();
    let mut gated = vec![0.0f32; hc_dim];
    for c in 0..hc {
        let s = c * n_embd;
        let e = s + n_embd;
        let dot = dot_f32(&key_n[s..e], &query_n[s..e]) * inv_sqrt_d;
        let gate = sigmoid(dot.signum() * dot.abs().max(1e-6).sqrt());
        for j in 0..n_embd {
            gated[s + j] = value[j] * gate;
        }
    }

    dequantize_1d_into(nc_t, &mut w_buf)?;
    let mut normalized = vec![0.0f32; hc_dim];
    grouped_rms_norm(&mut normalized, &gated, &w_buf, n_embd, hc, eps)?;

    let kern = arch.ple_conv_kernel.unwrap_or(4).max(1) as usize;
    let dil = arch.ple_ngram_size.unwrap_or(2).max(1) as usize;
    let hist = (kern - 1) * dil;
    if conv_state.len() != hc_dim * hist {
        conv_state.clear();
        conv_state.resize(hc_dim * hist, 0.0);
    }

    let mut conv_w = Vec::new();
    dequantize_1d_into(conv_w_t, &mut conv_w)?;
    if conv_w.len() < hc_dim * kern {
        return Err(ComputeError::DimensionMismatch {
            context: "ple_conv1d.weight",
            expected: hc_dim * kern,
            actual: conv_w.len(),
        });
    }

    for ch in 0..hc_dim {
        let w = &conv_w[ch * kern..(ch + 1) * kern];
        let mut acc = normalized[ch] * w[kern - 1];
        if hist > 0 {
            let h_slice = &mut conv_state[ch * hist..(ch + 1) * hist];
            for (k, &wk) in w.iter().enumerate().take(kern - 1) {
                let lag = (kern - 1 - k) * dil;
                acc += h_slice[hist - lag] * wk;
            }
            h_slice.copy_within(1..hist, 0);
            h_slice[hist - 1] = normalized[ch];
        }
        let conv_out = silu(acc);
        res_hc[ch] += gated[ch] + conv_out;
    }

    Ok(())
}

/// Runs the Hyper-Connection final head mixer (`output_hc_*` or Sinkhorn `output_hc_fn`)
/// to collapse `hc_state` (`[n_embd * hc]`) into `[n_embd]` right before the LM head.
#[allow(clippy::too_many_arguments)]
pub fn hc_apply_head_low_rank(
    engine: &ComputeEngine,
    hc_state: &[f32],
    n_embd: usize,
    hc: usize,
    eps: f32,
    w_norm_bytes: &[u8],
    w_norm_type: cipanion_core::GgmlType,
    w_down_bytes: &[u8],
    w_down_type: cipanion_core::GgmlType,
    w_down_rows: usize,
    w_down_cols: usize,
    w_up_bytes: &[u8],
    w_up_type: cipanion_core::GgmlType,
    w_up_rows: usize,
    w_up_cols: usize,
    hidden_out: &mut [f32],
) -> Result<()> {
    let _ = hc_mix_low_rank(
        engine,
        hc_state,
        n_embd,
        hc,
        eps,
        w_norm_bytes,
        w_norm_type,
        Some((w_down_bytes, w_down_type, w_down_rows, w_down_cols)),
        (w_up_bytes, w_up_type, w_up_rows, w_up_cols),
        None,
        None,
        hidden_out,
    )?;
    Ok(())
}

/// Runs Sinkhorn final head mixer (`output_hc_fn`) into `hidden_out`.
#[allow(clippy::too_many_arguments)]
pub fn hc_apply_head_sinkhorn(
    engine: &ComputeEngine,
    hc_state: &[f32],
    n_embd: usize,
    hc: usize,
    rms_eps: f32,
    hc_eps: f32,
    sinkhorn_iters: usize,
    hc_fn_bytes: &[u8],
    hc_fn_type: cipanion_core::GgmlType,
    hc_fn_rows: usize,
    hc_fn_cols: usize,
    hc_base_bytes: &[u8],
    hc_base_type: cipanion_core::GgmlType,
    hc_scale_bytes: &[u8],
    hc_scale_type: cipanion_core::GgmlType,
    hidden_out: &mut [f32],
) -> Result<()> {
    let _ = hc_mix_sinkhorn(
        engine,
        hc_state,
        n_embd,
        hc,
        rms_eps,
        hc_eps,
        sinkhorn_iters,
        hc_fn_bytes,
        hc_fn_type,
        hc_fn_rows,
        hc_fn_cols,
        hc_base_bytes,
        hc_base_type,
        hc_scale_bytes,
        hc_scale_type,
        hidden_out,
    )?;
    Ok(())
}

/// Per-layer cached indexer keys for QSA block-pooled and DSA token-level sparse attention.
#[derive(Debug, Default, Clone)]
pub struct LayerSparseIndexerState {
    pub raw_keys: Vec<f32>,
    pub pooled_keys: Vec<f32>,
    pub dsa_keys: Vec<f32>,
    pub idx_dim: usize,
    pub kpool: usize,
    pub len_tokens: usize,
}

/// Persistent Sparse Attention Indexer state cache across layers.
#[derive(Debug, Default, Clone)]
pub struct SparseIndexerCache {
    layers: HashMap<u32, LayerSparseIndexerState>,
}

impl SparseIndexerCache {
    pub fn new() -> Self {
        Self {
            layers: HashMap::new(),
        }
    }

    pub fn clear(&mut self) {
        self.layers.clear();
    }

    pub fn truncate(&mut self, new_len: usize) {
        for state in self.layers.values_mut() {
            state.len_tokens = state.len_tokens.min(new_len);
        }
    }

    fn layer_mut(&mut self, layer_idx: u32, idx_dim: usize, kpool: usize) -> &mut LayerSparseIndexerState {
        let e = self.layers.entry(layer_idx).or_default();
        if e.idx_dim != idx_dim {
            e.raw_keys.clear();
            e.pooled_keys.clear();
            e.dsa_keys.clear();
            e.idx_dim = idx_dim;
            e.len_tokens = 0;
        }
        e.kpool = kpool;
        e
    }
}

/// Computes QSA (Qwen Sparse Attention) block-pooled selected KV indices for `(layer, pos)`.
#[allow(clippy::too_many_arguments)]
pub fn qsa_select_positions(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    pos: usize,
    cur: &[f32],
    cache: &mut SparseIndexerCache,
) -> Result<Vec<usize>> {
    let layer_idx = layer.layer_index;
    let idx_dim = arch.indexer_key_length.unwrap_or(0) as usize;
    let n_idx_h = arch.indexer_head_count.unwrap_or(0) as usize;
    let top_k = arch.indexer_top_k.unwrap_or(0) as usize;
    let kpool = arch.qsa_compress_ratio(layer_idx).max(1);
    if idx_dim == 0 || n_idx_h == 0 || top_k == 0 {
        return Ok((0..=pos).collect());
    }

    let k_proj = find_2d_tensor(index, layer, LayerTensorRole::IndexerKProj).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::IndexerKProj,
        },
    )?;
    let q_proj = find_2d_tensor(index, layer, LayerTensorRole::IndexerQProj).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::IndexerQProj,
        },
    )?;

    let mut k_raw = vec![0.0f32; k_proj.n_rows];
    let mut q = vec![0.0f32; q_proj.n_rows];
    engine.matvec(k_proj.bytes, k_proj.ggml_type, k_proj.n_rows, k_proj.n_cols, cur, &mut k_raw)?;
    engine.matvec(q_proj.bytes, q_proj.ggml_type, q_proj.n_rows, q_proj.n_cols, cur, &mut q)?;

    let eps = arch.rms_norm_eps.unwrap_or(1e-6);
    if let Some(qn_t) = find_1d_tensor(index, layer, LayerTensorRole::IndexerQNorm, false) {
        let mut qn_w = Vec::new();
        dequantize_1d_into(qn_t, &mut qn_w)?;
        if qn_w.len() == idx_dim {
            rms_norm_heads_inplace(&mut q, n_idx_h, idx_dim, &qn_w, eps)?;
        }
    }

    let freq_base = arch.layer_rope_freq_base(layer_idx);
    let rope_scaling = rope_scaling_for_arch(arch);
    let rope_style = RopeStyle::for_architecture(&arch.architecture);
    let rope_dim = arch.layer_rope_dim(layer_idx, idx_dim).min(idx_dim);
    apply_rope_yarn_inplace(
        &mut q,
        n_idx_h,
        idx_dim,
        rope_dim,
        pos,
        freq_base,
        rope_scaling,
        rope_style,
    )?;

    let state = cache.layer_mut(layer_idx, idx_dim, kpool);
    let need_raw = (pos + 1) * idx_dim;
    if state.raw_keys.len() < need_raw {
        state.raw_keys.resize(need_raw, 0.0);
    }
    state.raw_keys[pos * idx_dim..(pos + 1) * idx_dim].copy_from_slice(&k_raw[..idx_dim]);
    state.len_tokens = state.len_tokens.max(pos + 1);

    let n_complete = (pos + 1) / kpool;
    if state.pooled_keys.len() < n_complete * idx_dim {
        state.pooled_keys.resize(n_complete * idx_dim, 0.0);
    }
    if (pos + 1) % kpool == 0 {
        let block = pos / kpool;
        let mut pooled = vec![0.0f32; idx_dim];
        let inv_kp = 1.0f32 / (kpool as f32);
        for t in (block * kpool)..((block + 1) * kpool) {
            let src = &state.raw_keys[t * idx_dim..(t + 1) * idx_dim];
            for d in 0..idx_dim {
                pooled[d] += src[d];
            }
        }
        for v in &mut pooled {
            *v *= inv_kp;
        }
        if let Some(kn_t) = find_1d_tensor(index, layer, LayerTensorRole::IndexerKNorm, false) {
            let mut kn_w = Vec::new();
            dequantize_1d_into(kn_t, &mut kn_w)?;
            let mut normed = vec![0.0f32; idx_dim];
            rms_norm(&mut normed, &pooled, &kn_w, eps)?;
            pooled = normed;
        }
        apply_rope_yarn_inplace(
            &mut pooled,
            1,
            idx_dim,
            rope_dim,
            block * kpool,
            freq_base,
            rope_scaling,
            rope_style,
        )?;
        state.pooled_keys[block * idx_dim..(block + 1) * idx_dim].copy_from_slice(&pooled);
    }

    let n_top_pool = n_complete.min(top_k / kpool);
    let scale = 1.0f32 / (idx_dim.max(1) as f32).sqrt();
    let mut scored: Vec<(usize, f32)> = (0..n_complete)
        .map(|b| {
            let k_vec = &state.pooled_keys[b * idx_dim..(b + 1) * idx_dim];
            let mut s = 0.0f32;
            for h in 0..n_idx_h {
                let q_h = &q[h * idx_dim..(h + 1) * idx_dim];
                s += dot_f32(q_h, k_vec).max(0.0);
            }
            (b, s * scale)
        })
        .collect();

    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut positions = Vec::with_capacity(n_top_pool * kpool + kpool);
    for &(b, _) in scored.iter().take(n_top_pool) {
        positions.extend(b * kpool..(b + 1) * kpool);
    }
    let tail_start = n_complete * kpool;
    positions.extend(tail_start..=pos);
    positions.sort_unstable();
    positions.dedup();
    Ok(positions)
}

/// Computes DSA (DeepSeek Sparse Attention) token-level selected KV positions for `(layer, pos)`.
#[allow(clippy::too_many_arguments)]
pub fn dsa_select_positions(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    pos: usize,
    cur: &[f32],
    qr_opt: Option<&[f32]>,
    cache: &mut SparseIndexerCache,
) -> Result<Vec<usize>> {
    let layer_idx = layer.layer_index;
    let idx_dim = arch.indexer_key_length.unwrap_or(0) as usize;
    let n_idx_h = arch.indexer_head_count.unwrap_or(0) as usize;
    let top_k = arch.indexer_top_k.unwrap_or(0) as usize;
    if idx_dim == 0 || n_idx_h == 0 || top_k == 0 {
        return Ok((0..=pos).collect());
    }

    let q_in = qr_opt.unwrap_or(cur);
    let q_proj = find_2d_tensor(index, layer, LayerTensorRole::IndexerAttnQB)
        .or_else(|| find_2d_tensor(index, layer, LayerTensorRole::IndexerQProj))
        .ok_or(ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::IndexerAttnQB,
        })?;
    let k_proj = find_2d_tensor(index, layer, LayerTensorRole::IndexerAttnK)
        .or_else(|| find_2d_tensor(index, layer, LayerTensorRole::IndexerKProj))
        .ok_or(ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::IndexerAttnK,
        })?;

    let mut q = vec![0.0f32; q_proj.n_rows];
    let mut k = vec![0.0f32; k_proj.n_rows];
    engine.matvec(q_proj.bytes, q_proj.ggml_type, q_proj.n_rows, q_proj.n_cols, q_in, &mut q)?;
    engine.matvec(k_proj.bytes, k_proj.ggml_type, k_proj.n_rows, k_proj.n_cols, cur, &mut k)?;

    let ln_eps = arch
        .layer_norm_eps
        .or(arch.rms_norm_eps)
        .unwrap_or(1e-5);
    if let Some(kn_w_t) = find_1d_tensor(index, layer, LayerTensorRole::IndexerKNorm, false) {
        let mut kn_w = Vec::new();
        dequantize_1d_into(kn_w_t, &mut kn_w)?;
        let kn_b = if let Some(kn_b_t) = find_1d_tensor(index, layer, LayerTensorRole::IndexerKNorm, true) {
            let mut b = Vec::new();
            dequantize_1d_into(kn_b_t, &mut b)?;
            Some(b)
        } else {
            None
        };
        let mut k_normed = vec![0.0f32; idx_dim];
        layer_norm(&mut k_normed, &k[..idx_dim], &kn_w, kn_b.as_deref(), ln_eps)?;
        k[..idx_dim].copy_from_slice(&k_normed);
    }

    let freq_base = arch.layer_rope_freq_base(layer_idx);
    let rope_scaling = rope_scaling_for_arch(arch);
    let rope_style = RopeStyle::for_architecture(&arch.architecture);
    let rope_dim = arch.layer_rope_dim(layer_idx, idx_dim).min(idx_dim);
    apply_rope_yarn_inplace(
        &mut q,
        n_idx_h,
        idx_dim,
        rope_dim,
        pos,
        freq_base,
        rope_scaling,
        rope_style,
    )?;
    apply_rope_yarn_inplace(
        &mut k[..idx_dim],
        1,
        idx_dim,
        rope_dim,
        pos,
        freq_base,
        rope_scaling,
        rope_style,
    )?;

    let w_heads = if let Some(wp) = find_2d_tensor(index, layer, LayerTensorRole::IndexerProj) {
        let mut wh = vec![0.0f32; wp.n_rows];
        engine.matvec(wp.bytes, wp.ggml_type, wp.n_rows, wp.n_cols, cur, &mut wh)?;
        wh
    } else {
        vec![1.0f32 / (idx_dim.max(1) as f32).sqrt(); n_idx_h]
    };

    let state = cache.layer_mut(layer_idx, idx_dim, 0);
    let need = (pos + 1) * idx_dim;
    if state.dsa_keys.len() < need {
        state.dsa_keys.resize(need, 0.0);
    }
    state.dsa_keys[pos * idx_dim..(pos + 1) * idx_dim].copy_from_slice(&k[..idx_dim]);
    state.len_tokens = state.len_tokens.max(pos + 1);

    if pos < top_k {
        return Ok((0..=pos).collect());
    }

    let mut scored: Vec<(usize, f32)> = (0..pos)
        .map(|t| {
            let kt = &state.dsa_keys[t * idx_dim..(t + 1) * idx_dim];
            let mut s = 0.0f32;
            for h in 0..n_idx_h {
                let qh = &q[h * idx_dim..(h + 1) * idx_dim];
                s += w_heads[h] * dot_f32(qh, kt).max(0.0);
            }
            (t, s)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut positions = Vec::with_capacity(top_k);
    positions.extend(scored.iter().take(top_k.saturating_sub(1)).map(|&(t, _)| t));
    positions.push(pos);
    positions.sort_unstable();
    positions.dedup();
    Ok(positions)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_bytes(xs: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 4);
        for &x in xs {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    #[test]
    fn hc_low_rank_mix_and_combine_matches_reference() {
        let engine = ComputeEngine::new(Default::default());
        let n_embd = 4;
        let hc = 2;
        let lr = 2;
        let res_hc = vec![1.0, 2.0, 3.0, 4.0, 0.5, -1.0, 1.5, 2.5];
        let w_norm = f32_bytes(&vec![1.0; n_embd * hc]);
        let w_down = f32_bytes(&vec![0.1; (n_embd * hc) * lr]);
        let w_up = f32_bytes(&vec![0.2; lr * (n_embd * hc)]);
        let w_inj = f32_bytes(&vec![0.05; (n_embd * hc) * hc]);
        let mut mixed = vec![0.0f32; n_embd];

        let inj = hc_mix_low_rank(
            &engine,
            &res_hc,
            n_embd,
            hc,
            1e-6,
            &w_norm,
            cipanion_core::GgmlType::F32,
            Some((&w_down, cipanion_core::GgmlType::F32, lr, n_embd * hc)),
            (&w_up, cipanion_core::GgmlType::F32, n_embd * hc, lr),
            Some((&w_inj, cipanion_core::GgmlType::F32, hc, n_embd * hc)),
            None,
            &mut mixed,
        )
        .unwrap();
        assert_eq!(inj.len(), hc);
        assert!(mixed.iter().all(|v| v.is_finite()));

        let mut updated = res_hc.clone();
        hc_combine_low_rank(&mut updated, &[1.0, 1.0, 1.0, 1.0], &[0.0, 0.0], n_embd, hc).unwrap();
        // inject == 0 -> 2*sigmoid(0) == 1.0 -> exact residual add
        for (a, b) in updated.iter().zip(res_hc.iter()) {
            assert!((a - (b + 1.0)).abs() < 1e-5);
        }
    }

    #[test]
    fn hc_sinkhorn_is_doubly_stochastic_and_combines() {
        let hc = 4;
        let mut mat = vec![
            0.2, -0.5, 1.1, 0.0, 0.7, 0.3, -0.2, 0.9, -1.0, 0.4, 0.8, 0.1, 0.5, -0.1, 0.2, 0.6,
        ];
        sinkhorn_knopp_inplace(&mut mat, hc, 20);
        for row in 0..hc {
            let s: f32 = (0..hc).map(|col| mat[row * hc + col]).sum();
            assert!((s - 1.0).abs() < 1e-4, "row {row} sum={s}");
        }
        for col in 0..hc {
            let s: f32 = (0..hc).map(|row| mat[row * hc + col]).sum();
            assert!((s - 1.0).abs() < 1e-4, "col {col} sum={s}");
        }

        let mut res = vec![1.0f32; hc * 3];
        hc_combine_sinkhorn(&mut res, &[0.5, 0.5, 0.5], &[1.0; 4], &mat, 3, hc).unwrap();
        assert!(res.iter().all(|&v| (v - 1.5).abs() < 1e-4));
    }

    #[test]
    fn ple_ngram_hash_respects_eos_cut_and_deterministic_indexing() {
        let arch = ModelArchMeta {
            architecture: "qwen4exp".to_owned(),
            ple_layers: vec![0],
            ple_ngram_size: Some(3),
            ple_heads_per_ngram: Some(2),
            ple_eos_token_id: Some(99),
            ple_layer_multipliers: vec![131, 257, 521],
            ple_head_offsets: vec![0, 100, 200, 300],
            ple_head_vocab_sizes: vec![97, 97, 97, 97],
            ..ModelArchMeta::default()
        };
        let mut rows_a = Vec::new();
        let mut rows_b = Vec::new();
        // With EOS right before [5, 7], tokens earlier than EOS must be completely ignored!
        compute_ple_ngram_row_indices(&arch, 7, &[12, 34, 99, 5], &mut rows_a).unwrap();
        compute_ple_ngram_row_indices(&arch, 7, &[88, 77, 99, 5], &mut rows_b).unwrap();
        assert_eq!(rows_a.len(), 4);
        assert_eq!(rows_a, rows_b);
        for (h, &row) in rows_a.iter().enumerate().take(4) {
            assert!(row >= arch.ple_head_offsets[h] as usize);
            assert!(
                row < (arch.ple_head_offsets[h] + arch.ple_head_vocab_sizes[h]) as usize
            );
        }
    }

    #[test]
    fn sparse_indexer_cache_truncates_cleanly() {
        let mut cache = SparseIndexerCache::new();
        let st = cache.layer_mut(0, 4, 2);
        st.raw_keys.resize(16, 1.0);
        st.len_tokens = 4;
        cache.truncate(2);
        assert_eq!(cache.layers.get(&0).unwrap().len_tokens, 2);
        cache.clear();
        assert!(cache.layers.is_empty());
    }
}
