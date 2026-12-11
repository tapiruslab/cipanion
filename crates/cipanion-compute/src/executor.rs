//! End-to-end Transformer & Hybrid-SSM decoder block executor wired directly into `LoadedLayer` & `MoeExpertStore`.

use std::time::{Duration, Instant};

use cipanion_core::{GgmlType, GgufIndex, LayerTensorRole, ModelArchMeta};
use cipanion_io_streamer::{LoadedLayer, MoeExpertStore};

use crate::backend::ComputeEngine;
use crate::cuda::{
    CudaMatmulTask, GpuDeltaNetLayerParams, GpuDeltaNetMoeRouterParams, GpuDenseLayerParams,
    GpuMatrixRef, GpuMoeAttnRouterParams, GpuVectorRef,
};
use crate::distributed::{TpShardPlan, can_tp_shard_quant};
use crate::engines::{
    LayerMatrix, LayerVector, apply_gemma4_ple_and_scale, can_use_gated_deltanet_batch,
    can_use_mamba2_ssd_batch, can_use_nextgen_dense_batch, dequantize_1d_into, find_1d_tensor,
    find_2d_tensor, find_any_vector_tensor, find_shared_expert_tensors,
    forward_deepseek_mla_attention, forward_gated_delta_net_attention,
    forward_gated_deltanet_layer_batch, forward_gemma4_dual_moe_ffn, forward_general_moe_ffn,
    forward_general_moe_ffn_batch, forward_mamba2_or_nemotron_layer,
    forward_mamba2_ssd_layer_batch, forward_nextgen_dense_layer_batch, is_deepseek_mla_layer,
    is_gated_delta_net_layer, is_mamba_or_nemotron_arch, moe_routing_config,
    rope_scaling_for_arch, uses_nextgen_layer_path,
};
use crate::error::{ComputeError, Result};
use crate::kv_cache::KvCache;
use crate::lora::LoraAdapterStack;
use crate::moe::{
    ExpertGatingFunc, SelectedExpert, maybe_apply_cache_route_affinity, next_two_moe_layers,
    resolve_expert_ffn_weights, route_top_k_ex,
};
use crate::nextgen::{
    HcSubblock, SparseIndexerCache, apply_qwen4_ple_layer, dsa_select_positions,
    hc_post_combine_layer, hc_pre_mix_layer, qsa_select_positions,
};
use crate::ops::{
    RopeStyle, add_assign, apply_rope_yarn_inplace, geglu_inplace, rms_norm,
    rms_norm_heads_inplace, rms_norm_heads_unweighted_inplace, sigmoid, softcap_logits_inplace,
    swiglu_inplace,
};
use crate::quant::dequantize_row;
use crate::recurrent::RecurrentStateCache;

/// Optional per-call execution context for next-generation hybrid architectures
/// (recurrent SSM / Gated DeltaNet states, Gemma 4 / Qwen4 Per-Layer Embeddings,
/// Hyper-Connections streams, and Sparse Attention Indexer state).
#[derive(Default)]
pub struct ForwardLayerContext<'a> {
    /// Persistent recurrent conv1d + SSM state cache (`qwen35`, `qwen3next`, `qwen4exp`, `nemotron_h`, `mamba2`).
    pub recurrent: Option<&'a mut RecurrentStateCache>,
    /// Pre-projected Gemma 4 / EmbeddingGemma 2 per-layer embedding vector(s) for this layer:
    /// `[embedding_length_per_layer]` for single-token forward or `[batch_size * embedding_length_per_layer]` for batch forward.
    pub ple_input: Option<&'a [f32]>,
    /// Gathered hashed Per-Layer N-gram Embedding row slice for `qwen4exp` / `deepseek41` (`[ple_n_heads * n_embd_per_layer]`).
    pub ple_ngram_emb: Option<&'a [f32]>,
    /// Persistent multi-stream Hyper-Connections residual (`[hc_mult * hidden_dim]`) across layers.
    pub hc_state: Option<&'a mut Vec<f32>>,
    /// Persistent QSA / DSA sparse attention indexer key cache across layers.
    pub sparse_indexer: Option<&'a mut SparseIndexerCache>,
    /// Optional hot-swappable runtime GGUF LoRA adapter stack applied to every linear projection.
    pub lora: Option<&'a LoraAdapterStack>,
    /// Optional logical KV-cache layer slot override used by Looped Transformers (`inkling2_loop`,
    /// where 24 physical layers expand to 48 logical KV slots) and Native MTP (`nextn`) draft blocks.
    pub kv_layer_override: Option<usize>,
    /// Zero-based recurrence pass index for Looped Transformer core layers (`0` for standard layers
    /// and first pass; `1..loop_count` for subsequent loop iterations).
    pub loop_pass: usize,
}

#[inline]
fn apply_lora_1d(
    lora: Option<&LoraAdapterStack>,
    layer_idx: u32,
    suffix: &str,
    x: &[f32],
    out: &mut [f32],
    scratch: &mut Vec<f32>,
) {
    if let Some(stack) = lora
        && !stack.is_empty()
    {
        let name = format!("blk.{layer_idx}.{suffix}");
        stack.apply_all(&name, x, out, scratch);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn apply_lora_batch(
    lora: Option<&LoraAdapterStack>,
    layer_idx: u32,
    suffix: &str,
    x_batch: &[f32],
    in_dim: usize,
    out_batch: &mut [f32],
    out_dim: usize,
    batch_size: usize,
    scratch: &mut Vec<f32>,
) {
    if let Some(stack) = lora
        && !stack.is_empty()
    {
        let name = format!("blk.{layer_idx}.{suffix}");
        for b in 0..batch_size {
            let xb = &x_batch[b * in_dim..(b + 1) * in_dim];
            let ob = &mut out_batch[b * out_dim..(b + 1) * out_dim];
            stack.apply_all(&name, xb, ob, scratch);
        }
    }
}

/// Reusable scratchpad buffers for zero-allocation Transformer & Hybrid-SSM forward passes.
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
    pub sinks: Vec<f32>,
    pub ple_buf: Vec<f32>,
    pub mla_buf: Vec<f32>,
    pub ssm_buf: Vec<f32>,
    pub ssm_conv_out: Vec<f32>,
    pub gate_attn: Vec<f32>,
    pub exp_bias: Vec<f32>,
    pub aux_a: Vec<f32>,
    pub aux_b: Vec<f32>,
    pub aux_c: Vec<f32>,
    pub aux_d: Vec<f32>,
    pub aux_e: Vec<f32>,
    pub aux_f: Vec<f32>,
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
            sinks: Vec::new(),
            ple_buf: Vec::new(),
            mla_buf: Vec::new(),
            ssm_buf: Vec::new(),
            ssm_conv_out: Vec::new(),
            gate_attn: Vec::new(),
            exp_bias: Vec::new(),
            aux_a: Vec::new(),
            aux_b: Vec::new(),
            aux_c: Vec::new(),
            aux_d: Vec::new(),
            aux_e: Vec::new(),
            aux_f: Vec::new(),
        }
    }
}

/// Per-layer execution report returned by [`forward_layer`] and [`forward_layer_ex`].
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

/// Executes a complete Pre-Norm Transformer decoder block on `hidden` at sequence position `pos`.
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
    let mut ctx = ForwardLayerContext::default();
    forward_layer_ex(
        engine, index, arch, layer, pos, hidden, kv_cache, moe_store, &mut ctx, scratch,
    )
}

/// Extended single-token decoder block executor supporting all 6 next-generation engines:
/// Llama 4 iRoPE/MoE, OpenAI `gpt-oss` sinks/SwiGLU-OAI, Google Gemma 4 PLE/dual-MoE/shared-KV,
/// DeepSeek Native MLA, Qwen 3.5 / Qwen3-Next Gated DeltaNet + gated full attention,
/// and Nemotron-H / Mamba-2 SSM + ReLU² blocks.
#[allow(clippy::too_many_arguments)]
pub fn forward_layer_ex(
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
    let n_layers = arch.block_count.unwrap_or(1).max(1) as usize;
    engine.with_layer_scope(layer.layer_index as usize, n_layers, || {
        forward_layer_ex_inner(
            engine, index, arch, layer, pos, hidden, kv_cache, moe_store, ctx, scratch,
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn forward_layer_ex_inner(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    pos: usize,
    hidden: &mut [f32],
    kv_cache: &mut KvCache,
    mut moe_store: Option<&mut MoeExpertStore>,
    ctx: &mut ForwardLayerContext<'_>,
    scratch: &mut TransformerScratch,
) -> Result<LayerForwardReport> {
    let hidden_dim = arch
        .embedding_length
        .ok_or(ComputeError::InvalidConfig(
            "ModelArchMeta missing embedding_length",
        ))? as usize;
    if hidden.len() != hidden_dim {
        return Err(ComputeError::DimensionMismatch {
            context: "forward_layer hidden state",
            expected: hidden_dim,
            actual: hidden.len(),
        });
    }

    // Dedicated single-sublayer execution path for Mamba-2 & NVIDIA Nemotron-H (`mamba2`, `nemotron_h`, `nemotron_h_moe`).
    if is_mamba_or_nemotron_arch(arch) {
        return forward_mamba2_or_nemotron_layer(
            engine, index, arch, layer, pos, hidden, kv_cache, moe_store, ctx, scratch,
        );
    }

    if can_use_tensor_parallel_layer(engine, index, arch, layer, ctx) {
        return forward_layer_tensor_parallel(
            engine, index, arch, layer, pos, 1, hidden, kv_cache, ctx, scratch,
        );
    }

    let eps = arch.rms_norm_eps.unwrap_or(1e-5);
    let layer_idx = layer.layer_index;
    let arch_name = arch.architecture.as_str();
    let hc = arch.hc_mult();
    let hc_active = arch.uses_hyper_connections()
        && ctx
            .hc_state
            .as_ref()
            .is_some_and(|buf| buf.len() == hidden_dim.saturating_mul(hc));

    // Optional Qwen4 / DeepSeek-V4.1 Hashed PLE N-gram injection + dilated causal conv1d.
    if hc_active
        && arch.is_ple_hash_layer(layer_idx)
        && let (Some(ple_emb), Some(hc_buf), Some(rec)) = (
            ctx.ple_ngram_emb,
            ctx.hc_state.as_deref_mut(),
            ctx.recurrent.as_deref_mut(),
        )
    {
        let kern = arch.ple_conv_kernel.unwrap_or(4).max(1) as usize;
        let dil = arch.ple_ngram_size.unwrap_or(2).max(1) as usize;
        let conv_len = hidden_dim.saturating_mul(hc).saturating_mul((kern - 1) * dil);
        let conv_state = rec.ple_conv_state_mut(layer_idx, conv_len);
        apply_qwen4_ple_layer(engine, index, arch, layer, ple_emb, hc_buf, conv_state)?;
    }

    // -----------------------------------------------------------------------
    // 1. Pre-Attention RMSNorm (or Hyper-Connections Mix) + Attention / MLA / Gated DeltaNet Sub-layer
    // -----------------------------------------------------------------------
    let attn_start = Instant::now();

    scratch.normed.resize(hidden_dim, 0.0);
    let hc_attn_mix = if hc_active
        && let Some(hc_buf) = ctx.hc_state.as_deref()
    {
        hc_pre_mix_layer(
            engine,
            index,
            arch,
            layer,
            HcSubblock::Attn,
            hc_buf,
            eps,
            &mut scratch.normed,
        )?
    } else {
        None
    };

    if hc_attn_mix.is_some() {
        if let Some(attn_norm_w) = find_1d_tensor(index, layer, LayerTensorRole::AttnNorm, false) {
            dequantize_1d_into(attn_norm_w, &mut scratch.tmp_1d)?;
            scratch.aux_e.resize(hidden_dim, 0.0);
            scratch.aux_e.copy_from_slice(&scratch.normed);
            rms_norm(&mut scratch.normed, &scratch.aux_e, &scratch.tmp_1d, eps)?;
        }
    } else {
        let attn_norm_w = find_1d_tensor(index, layer, LayerTensorRole::AttnNorm, false).ok_or(
            ComputeError::MissingTensor {
                layer_index: layer_idx,
                role: LayerTensorRole::AttnNorm,
            },
        )?;
        dequantize_1d_into(attn_norm_w, &mut scratch.tmp_1d)?;
        rms_norm(&mut scratch.normed, hidden, &scratch.tmp_1d, eps)?;
    }

    if is_deepseek_mla_layer(index, layer) {
        forward_deepseek_mla_attention(
            engine,
            index,
            arch,
            layer,
            pos,
            kv_cache,
            ctx.sparse_indexer.as_deref_mut(),
            scratch,
        )?;
    } else if is_gated_delta_net_layer(index, arch, layer) {
        forward_gated_delta_net_attention(engine, index, arch, layer, ctx, scratch)?;
    } else {
        let n_heads = arch
            .head_count
            .ok_or(ComputeError::InvalidConfig(
                "ModelArchMeta missing head_count",
            ))? as usize;
        if n_heads == 0 {
            return Err(ComputeError::InvalidConfig("head_count must be > 0"));
        }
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
        let kv_write_layer = ctx.kv_layer_override.unwrap_or(layer_idx as usize);
        let kv_src_layer = ctx
            .kv_layer_override
            .unwrap_or_else(|| arch.kv_source_layer(layer_idx) as usize);
        let has_own_kv = (ctx.kv_layer_override.is_some() || arch.layer_has_own_kv(layer_idx))
            && (find_2d_tensor(index, layer, LayerTensorRole::AttnK).is_some()
                || find_2d_tensor(index, layer, LayerTensorRole::AttnQkv).is_some());

        scratch.q.resize(q_dim, 0.0);
        scratch.k.resize(kv_dim, 0.0);
        scratch.v.resize(kv_dim, 0.0);
        let mut has_q_gate = false;

        if let Some(qkv_w) = find_2d_tensor(index, layer, LayerTensorRole::AttnQkv) {
            let expected_gated = 2 * q_dim + 2 * kv_dim;
            let expected_std = q_dim + 2 * kv_dim;
            if qkv_w.n_rows == expected_gated {
                has_q_gate = true;
                scratch.qkv_fused.resize(expected_gated, 0.0);
                engine.matvec(
                    qkv_w.bytes,
                    qkv_w.ggml_type,
                    qkv_w.n_rows,
                    qkv_w.n_cols,
                    &scratch.normed,
                    &mut scratch.qkv_fused,
                )?;
                apply_lora_1d(
                    ctx.lora,
                    layer_idx,
                    "attn_qkv.weight",
                    &scratch.normed,
                    &mut scratch.qkv_fused,
                    &mut scratch.aux_f,
                );
                if let Some(bias) = find_1d_tensor(index, layer, LayerTensorRole::AttnQkv, true) {
                    dequantize_1d_into(bias, &mut scratch.tmp_1d)?;
                    add_assign(&mut scratch.qkv_fused, &scratch.tmp_1d)?;
                }
                scratch.gate_attn.resize(q_dim, 0.0);
                for h in 0..n_heads {
                    let base = h * 2 * head_dim;
                    scratch.q[h * head_dim..(h + 1) * head_dim]
                        .copy_from_slice(&scratch.qkv_fused[base..base + head_dim]);
                    scratch.gate_attn[h * head_dim..(h + 1) * head_dim]
                        .copy_from_slice(&scratch.qkv_fused[base + head_dim..base + 2 * head_dim]);
                }
                scratch
                    .k
                    .copy_from_slice(&scratch.qkv_fused[2 * q_dim..2 * q_dim + kv_dim]);
                scratch
                    .v
                    .copy_from_slice(&scratch.qkv_fused[2 * q_dim + kv_dim..expected_gated]);
            } else {
                if qkv_w.n_rows != expected_std {
                    return Err(ComputeError::DimensionMismatch {
                        context: "attn_qkv rows",
                        expected: expected_std,
                        actual: qkv_w.n_rows,
                    });
                }
                scratch.qkv_fused.resize(expected_std, 0.0);
                engine.matvec(
                    qkv_w.bytes,
                    qkv_w.ggml_type,
                    qkv_w.n_rows,
                    qkv_w.n_cols,
                    &scratch.normed,
                    &mut scratch.qkv_fused,
                )?;
                apply_lora_1d(
                    ctx.lora,
                    layer_idx,
                    "attn_qkv.weight",
                    &scratch.normed,
                    &mut scratch.qkv_fused,
                    &mut scratch.aux_f,
                );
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
                    .copy_from_slice(&scratch.qkv_fused[q_dim + kv_dim..expected_std]);
            }
        } else {
            let wq = find_2d_tensor(index, layer, LayerTensorRole::AttnQ).ok_or(
                ComputeError::MissingTensor {
                    layer_index: layer_idx,
                    role: LayerTensorRole::AttnQ,
                },
            )?;
            let is_gated_q = wq.n_rows == 2 * q_dim;
            if is_gated_q {
                has_q_gate = true;
                scratch.qkv_fused.resize(2 * q_dim, 0.0);
                engine.matvec(
                    wq.bytes,
                    wq.ggml_type,
                    wq.n_rows,
                    wq.n_cols,
                    &scratch.normed,
                    &mut scratch.qkv_fused,
                )?;
                if let Some(bq) = find_1d_tensor(index, layer, LayerTensorRole::AttnQ, true) {
                    dequantize_1d_into(bq, &mut scratch.tmp_1d)?;
                    add_assign(&mut scratch.qkv_fused, &scratch.tmp_1d)?;
                }
                scratch.gate_attn.resize(q_dim, 0.0);
                for h in 0..n_heads {
                    let base = h * 2 * head_dim;
                    scratch.q[h * head_dim..(h + 1) * head_dim]
                        .copy_from_slice(&scratch.qkv_fused[base..base + head_dim]);
                    scratch.gate_attn[h * head_dim..(h + 1) * head_dim]
                        .copy_from_slice(&scratch.qkv_fused[base + head_dim..base + 2 * head_dim]);
                }
                if has_own_kv {
                    let wk = find_2d_tensor(index, layer, LayerTensorRole::AttnK).ok_or(
                        ComputeError::MissingTensor {
                            layer_index: layer_idx,
                            role: LayerTensorRole::AttnK,
                        },
                    )?;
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
                    if let Some(wv) = find_2d_tensor(index, layer, LayerTensorRole::AttnV) {
                        engine.matvec(
                            wv.bytes,
                            wv.ggml_type,
                            wv.n_rows,
                            wv.n_cols,
                            &scratch.normed,
                            &mut scratch.v,
                        )?;
                        if let Some(bv) = find_1d_tensor(index, layer, LayerTensorRole::AttnV, true)
                        {
                            dequantize_1d_into(bv, &mut scratch.tmp_1d)?;
                            add_assign(&mut scratch.v, &scratch.tmp_1d)?;
                        }
                    } else {
                        scratch.v.copy_from_slice(&scratch.k);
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
                    engine.matmul_group(wq.n_cols, &scratch.normed, 1, &mut qkv_tasks)?;
                } else {
                    // Gemma 4 alternative attention: `wv` absent -> reuse raw `K` as `V` before norm/RoPE.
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
                    engine.matmul_group(wq.n_cols, &scratch.normed, 1, &mut qk_tasks)?;
                    scratch.v.copy_from_slice(&scratch.k);
                }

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
                apply_lora_1d(ctx.lora, layer_idx, "attn_q.weight", &scratch.normed, &mut scratch.q, &mut scratch.aux_f);
                apply_lora_1d(ctx.lora, layer_idx, "attn_k.weight", &scratch.normed, &mut scratch.k, &mut scratch.aux_f);
                apply_lora_1d(ctx.lora, layer_idx, "attn_v.weight", &scratch.normed, &mut scratch.v, &mut scratch.aux_f);
            } else {
                // Gemma 4 KV-shared layer: only project `Q` and read earlier layer's KV-cache.
                engine.matvec(
                    wq.bytes,
                    wq.ggml_type,
                    wq.n_rows,
                    wq.n_cols,
                    &scratch.normed,
                    &mut scratch.q,
                )?;
                apply_lora_1d(ctx.lora, layer_idx, "attn_q.weight", &scratch.normed, &mut scratch.q, &mut scratch.aux_f);
                if let Some(bq) = find_1d_tensor(index, layer, LayerTensorRole::AttnQ, true) {
                    dequantize_1d_into(bq, &mut scratch.tmp_1d)?;
                    add_assign(&mut scratch.q, &scratch.tmp_1d)?;
                }
            }
        }

        // Optional weighted QK-Norm (`attn_q_norm.weight`, `attn_k_norm.weight` in Qwen3/3.5, Gemma 3/4, Cohere).
        if let Some(q_norm_w) = find_1d_tensor(index, layer, LayerTensorRole::AttnQNorm, false) {
            dequantize_1d_into(q_norm_w, &mut scratch.tmp_1d)?;
            rms_norm_heads_inplace(&mut scratch.q, n_heads, head_dim, &scratch.tmp_1d, eps)?;
        }
        if has_own_kv {
            if let Some(k_norm_w) = find_1d_tensor(index, layer, LayerTensorRole::AttnKNorm, false) {
                dequantize_1d_into(k_norm_w, &mut scratch.tmp_1d)?;
                rms_norm_heads_inplace(&mut scratch.k, n_kv_heads, head_dim, &scratch.tmp_1d, eps)?;
            }
            if use_v_norm {
                rms_norm_heads_unweighted_inplace(&mut scratch.v, n_kv_heads, head_dim, eps)?;
            }
        }

        // RoPE (or Llama 4 NoPE temperature scaling on every 4th layer).
        if use_rope {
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
            if has_own_kv {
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
            }
            // Llama 4 `Llama4TextL2Norm` (unweighted per-head RMSNorm on Q & K after RoPE, disabled for Maverick 128E).
            if arch_name == "llama4" && arch.expert_count != Some(128) {
                rms_norm_heads_unweighted_inplace(&mut scratch.q, n_heads, head_dim, eps)?;
                if has_own_kv {
                    rms_norm_heads_unweighted_inplace(&mut scratch.k, n_kv_heads, head_dim, eps)?;
                }
            }
        } else if arch_name == "llama4" {
            let temp_scale = arch.attn_temp_scale.unwrap_or(0.1);
            let temp_len = arch.attn_temp_length.unwrap_or(8192).max(1) as f32;
            let attn_temp = (((pos as f32 + 1.0) / temp_len).floor() + 1.0).ln() * temp_scale + 1.0;
            for qv in &mut scratch.q {
                *qv *= attn_temp;
            }
        }

        // Optional `inkling2_loop` per-pass recurrent Q/K/V control modulation.
        if ctx.loop_pass > 0 {
            if let Some(qc) = find_2d_tensor(index, layer, LayerTensorRole::LoopQCtrl)
                && qc.n_cols == hidden_dim
                && qc.n_rows == scratch.q.len()
            {
                scratch.aux_e.resize(qc.n_rows, 0.0);
                engine.matvec(qc.bytes, qc.ggml_type, qc.n_rows, qc.n_cols, &scratch.normed, &mut scratch.aux_e)?;
                for (q, &g) in scratch.q.iter_mut().zip(scratch.aux_e.iter()) {
                    *q *= sigmoid(g);
                }
            }
            if has_own_kv {
                if let Some(kc) = find_2d_tensor(index, layer, LayerTensorRole::LoopKCtrl)
                    && kc.n_cols == hidden_dim
                    && kc.n_rows == scratch.k.len()
                {
                    scratch.aux_e.resize(kc.n_rows, 0.0);
                    engine.matvec(kc.bytes, kc.ggml_type, kc.n_rows, kc.n_cols, &scratch.normed, &mut scratch.aux_e)?;
                    for (k, &g) in scratch.k.iter_mut().zip(scratch.aux_e.iter()) {
                        *k *= sigmoid(g);
                    }
                }
                if let Some(vc) = find_2d_tensor(index, layer, LayerTensorRole::LoopVCtrl)
                    && vc.n_cols == hidden_dim
                    && vc.n_rows == scratch.v.len()
                {
                    scratch.aux_e.resize(vc.n_rows, 0.0);
                    engine.matvec(vc.bytes, vc.ggml_type, vc.n_rows, vc.n_cols, &scratch.normed, &mut scratch.aux_e)?;
                    for (v, &g) in scratch.v.iter_mut().zip(scratch.aux_e.iter()) {
                        *v *= sigmoid(g);
                    }
                }
            }
        }

        if has_own_kv {
            kv_cache.append_variable(
                kv_write_layer,
                pos,
                &scratch.k,
                &scratch.v,
                n_kv_heads,
                head_dim,
                head_dim,
            )?;
        }

        let sinks_opt =
            if let Some(s_t) = find_1d_tensor(index, layer, LayerTensorRole::AttnSinks, false) {
                dequantize_1d_into(s_t, &mut scratch.sinks)?;
                Some(scratch.sinks.as_slice())
            } else {
                None
            };

        let sparse_positions = if arch.is_sparse_indexer_layer(layer_idx)
            && let Some(si) = ctx.sparse_indexer.as_deref_mut()
        {
            if arch.qsa_compress_ratio(layer_idx) > 0 {
                Some(qsa_select_positions(
                    engine,
                    index,
                    arch,
                    layer,
                    pos,
                    &scratch.normed,
                    si,
                )?)
            } else {
                Some(dsa_select_positions(
                    engine,
                    index,
                    arch,
                    layer,
                    pos,
                    &scratch.normed,
                    None,
                    si,
                )?)
            }
        } else {
            None
        };

        scratch.attn_out.resize(q_dim, 0.0);
        engine.flash_attention_gqa_sparse(
            kv_cache,
            kv_src_layer,
            pos,
            &scratch.q,
            n_heads,
            n_kv_heads,
            head_dim,
            head_dim,
            arch.attn_logit_softcapping,
            arch.layer_sliding_window(layer_idx),
            Some(arch.effective_attn_scale(head_dim)),
            sinks_opt,
            sparse_positions.as_deref(),
            &mut scratch.attn_out,
        )?;

        // Qwen 3.5 / Qwen3-Next gated attention output (`attn_out *= sigmoid(gate)`).
        if has_q_gate {
            for (o, &g) in scratch.attn_out.iter_mut().zip(scratch.gate_attn.iter()) {
                *o *= sigmoid(g);
            }
        }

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
        apply_lora_1d(
            ctx.lora,
            layer_idx,
            "attn_output.weight",
            &scratch.attn_out,
            &mut scratch.proj_out,
            &mut scratch.aux_f,
        );
        if let Some(bo) = find_1d_tensor(index, layer, LayerTensorRole::AttnOutput, true) {
            dequantize_1d_into(bo, &mut scratch.tmp_1d)?;
            add_assign(&mut scratch.proj_out, &scratch.tmp_1d)?;
        }
    }

    // Distinguish Gemma-style Post-Attention RMSNorm (where `ffn_norm` also exists) from
    // `gpt-oss` / `qwen35` / `qwen3next` (where `attn_post_norm` IS the Pre-FFN RMSNorm).
    let ffn_norm_opt = find_1d_tensor(index, layer, LayerTensorRole::FfnNorm, false);
    let attn_post_norm_opt = find_1d_tensor(index, layer, LayerTensorRole::AttnPostNorm, false);
    if ffn_norm_opt.is_some()
        && let Some(post_attn_w) = attn_post_norm_opt
    {
        dequantize_1d_into(post_attn_w, &mut scratch.tmp_1d)?;
        scratch.normed.copy_from_slice(&scratch.proj_out);
        rms_norm(&mut scratch.proj_out, &scratch.normed, &scratch.tmp_1d, eps)?;
    }

    // Attention residual connection (Hyper-Connections combine or standard add / loop gates).
    if let (Some(mix), Some(hc_buf)) = (&hc_attn_mix, ctx.hc_state.as_deref_mut()) {
        hc_post_combine_layer(hc_buf, &scratch.proj_out, mix, hidden_dim, hc)?;
    } else if ctx.loop_pass > 0 {
        if let Some(fg) = find_2d_tensor(index, layer, LayerTensorRole::LoopAttnForget)
            && fg.n_cols == hidden_dim
            && fg.n_rows == hidden_dim
        {
            scratch.aux_e.resize(hidden_dim, 0.0);
            engine.matvec(fg.bytes, fg.ggml_type, fg.n_rows, fg.n_cols, hidden, &mut scratch.aux_e)?;
            for (h, (&p, &f_raw)) in hidden
                .iter_mut()
                .zip(scratch.proj_out.iter().zip(scratch.aux_e.iter()))
            {
                let f = sigmoid(f_raw);
                *h = f * *h + (1.0 - f) * p;
            }
        } else if let Some(gn) = find_1d_tensor(index, layer, LayerTensorRole::LoopAttnGain, false)
            && gn.len == hidden_dim
        {
            dequantize_1d_into(gn, &mut scratch.tmp_1d)?;
            for (h, (&p, &g)) in hidden
                .iter_mut()
                .zip(scratch.proj_out.iter().zip(scratch.tmp_1d.iter()))
            {
                *h += p * sigmoid(g);
            }
        } else {
            add_assign(hidden, &scratch.proj_out)?;
        }
    } else {
        add_assign(hidden, &scratch.proj_out)?;
    }
    let attn_duration = attn_start.elapsed();

    // -----------------------------------------------------------------------
    // 2. Pre-FFN RMSNorm (or Hyper-Connections Mix) + Dense SwiGLU/GeGLU OR Sparse MoE
    // -----------------------------------------------------------------------
    let ffn_start = Instant::now();

    let mut used_moe = false;
    let mut selected_experts = Vec::new();
    let mut moe_cache_hits = 0usize;
    let mut moe_cache_misses = 0usize;

    let router_opt = find_2d_tensor(index, layer, LayerTensorRole::FfnGateInp);
    let is_gemma4_dual_moe =
        router_opt.is_some() && find_1d_tensor(index, layer, LayerTensorRole::FfnPreNorm2, false).is_some();

    if is_gemma4_dual_moe {
        let store = moe_store.take().ok_or(ComputeError::InvalidConfig(
            "Gemma 4 MoE layer requires an active MoeExpertStore",
        ))?;
        used_moe = true;
        let (sel, hits, misses) =
            forward_gemma4_dual_moe_ffn(engine, index, arch, layer, hidden, store, scratch)?;
        selected_experts = sel;
        moe_cache_hits = hits;
        moe_cache_misses = misses;
    } else {
        let hc_ffn_mix = if hc_active
            && let Some(hc_buf) = ctx.hc_state.as_deref()
        {
            hc_pre_mix_layer(
                engine,
                index,
                arch,
                layer,
                HcSubblock::Ffn,
                hc_buf,
                eps,
                &mut scratch.normed,
            )?
        } else {
            None
        };

        if hc_ffn_mix.is_some() {
            if let Some(pre_ffn_w) = ffn_norm_opt.or(attn_post_norm_opt) {
                dequantize_1d_into(pre_ffn_w, &mut scratch.tmp_1d)?;
                scratch.aux_e.resize(hidden_dim, 0.0);
                scratch.aux_e.copy_from_slice(&scratch.normed);
                rms_norm(&mut scratch.normed, &scratch.aux_e, &scratch.tmp_1d, eps)?;
            }
        } else {
            let pre_ffn_norm_w = ffn_norm_opt.or(attn_post_norm_opt).ok_or(
                ComputeError::MissingTensor {
                    layer_index: layer_idx,
                    role: LayerTensorRole::FfnNorm,
                },
            )?;
            dequantize_1d_into(pre_ffn_norm_w, &mut scratch.tmp_1d)?;
            rms_norm(&mut scratch.normed, hidden, &scratch.tmp_1d, eps)?;
        }

        if let Some(router_w) = router_opt {
            let store = moe_store.take().ok_or(ComputeError::InvalidConfig(
                "MoE layer requires an active MoeExpertStore",
            ))?;
            used_moe = true;
            let (sel, hits, misses) = forward_general_moe_ffn(
                engine, index, arch, layer, router_w, hidden, store, scratch,
            )?;
            selected_experts = sel;
            moe_cache_hits = hits;
            moe_cache_misses = misses;
            if let (Some(mix), Some(hc_buf)) = (&hc_ffn_mix, ctx.hc_state.as_deref_mut()) {
                hc_post_combine_layer(hc_buf, &scratch.ffn_out, mix, hidden_dim, hc)?;
            }
        } else {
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
            scratch.ffn_out.resize(hidden_dim, 0.0);

            if let Some(w_gate) = find_2d_tensor(index, layer, LayerTensorRole::FfnGate) {
                let ffn_dim = w_gate.n_rows;
                scratch.gate.resize(ffn_dim, 0.0);
                scratch.up.resize(ffn_dim, 0.0);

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
                apply_lora_1d(ctx.lora, layer_idx, "ffn_gate.weight", &scratch.normed, &mut scratch.gate, &mut scratch.aux_f);
                apply_lora_1d(ctx.lora, layer_idx, "ffn_up.weight", &scratch.normed, &mut scratch.up, &mut scratch.aux_f);
                if let Some(bg) = find_1d_tensor(index, layer, LayerTensorRole::FfnGate, true) {
                    dequantize_1d_into(bg, &mut scratch.tmp_1d)?;
                    add_assign(&mut scratch.gate, &scratch.tmp_1d)?;
                }
                if let Some(bu) = find_1d_tensor(index, layer, LayerTensorRole::FfnUp, true) {
                    dequantize_1d_into(bu, &mut scratch.tmp_1d)?;
                    add_assign(&mut scratch.up, &scratch.tmp_1d)?;
                }
            } else if w_up.n_rows == w_down.n_cols.saturating_mul(2) {
                // Fused GLM-4 style `ffn_up` (`[gate; up]` concatenated along rows).
                let ffn_dim = w_down.n_cols;
                scratch.aux_e.resize(w_up.n_rows, 0.0);
                engine.matvec(
                    w_up.bytes,
                    w_up.ggml_type,
                    w_up.n_rows,
                    w_up.n_cols,
                    &scratch.normed,
                    &mut scratch.aux_e,
                )?;
                if let Some(bu) = find_1d_tensor(index, layer, LayerTensorRole::FfnUp, true) {
                    dequantize_1d_into(bu, &mut scratch.tmp_1d)?;
                    add_assign(&mut scratch.aux_e, &scratch.tmp_1d)?;
                }
                scratch.gate.resize(ffn_dim, 0.0);
                scratch.up.resize(ffn_dim, 0.0);
                scratch.gate.copy_from_slice(&scratch.aux_e[..ffn_dim]);
                scratch.up.copy_from_slice(&scratch.aux_e[ffn_dim..]);
            } else {
                return Err(ComputeError::MissingTensor {
                    layer_index: layer_idx,
                    role: LayerTensorRole::FfnGate,
                });
            }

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
            apply_lora_1d(ctx.lora, layer_idx, "ffn_down.weight", &scratch.gate, &mut scratch.ffn_out, &mut scratch.aux_f);
            if let Some(bd) = find_1d_tensor(index, layer, LayerTensorRole::FfnDown, true) {
                dequantize_1d_into(bd, &mut scratch.tmp_1d)?;
                add_assign(&mut scratch.ffn_out, &scratch.tmp_1d)?;
            }
            if let Some(post_ffn_w) =
                find_1d_tensor(index, layer, LayerTensorRole::FfnPostNorm, false)
            {
                dequantize_1d_into(post_ffn_w, &mut scratch.tmp_1d)?;
                scratch.normed.copy_from_slice(&scratch.ffn_out);
                rms_norm(&mut scratch.ffn_out, &scratch.normed, &scratch.tmp_1d, eps)?;
            }

            if let (Some(mix), Some(hc_buf)) = (&hc_ffn_mix, ctx.hc_state.as_deref_mut()) {
                hc_post_combine_layer(hc_buf, &scratch.ffn_out, mix, hidden_dim, hc)?;
            } else if ctx.loop_pass > 0
                && let Some(fg) = find_2d_tensor(index, layer, LayerTensorRole::LoopMlpForget)
                && fg.n_cols == hidden_dim
                && fg.n_rows == hidden_dim
            {
                scratch.aux_e.resize(hidden_dim, 0.0);
                engine.matvec(fg.bytes, fg.ggml_type, fg.n_rows, fg.n_cols, hidden, &mut scratch.aux_e)?;
                for (h, (&p, &f_raw)) in hidden
                    .iter_mut()
                    .zip(scratch.ffn_out.iter().zip(scratch.aux_e.iter()))
                {
                    let f = sigmoid(f_raw);
                    *h = f * *h + (1.0 - f) * p;
                }
            } else if ctx.loop_pass > 0
                && let Some(gn) = find_1d_tensor(index, layer, LayerTensorRole::LoopMlpGain, false)
                && gn.len == hidden_dim
            {
                dequantize_1d_into(gn, &mut scratch.tmp_1d)?;
                for (h, (&p, &g)) in hidden
                    .iter_mut()
                    .zip(scratch.ffn_out.iter().zip(scratch.tmp_1d.iter()))
                {
                    *h += p * sigmoid(g);
                }
            } else {
                add_assign(hidden, &scratch.ffn_out)?;
            }
        }

        if let Some(hc_buf) = ctx.hc_state.as_deref()
            && hc_active
        {
            hidden.fill(0.0);
            let inv_hc = 1.0f32 / (hc as f32);
            for c in 0..hc {
                let s = &hc_buf[c * hidden_dim..(c + 1) * hidden_dim];
                for j in 0..hidden_dim {
                    hidden[j] += s[j] * inv_hc;
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 3. Optional Gemma 4 Per-Layer Embedding (PLE) + Layer Output Scale
    // -----------------------------------------------------------------------
    apply_gemma4_ple_and_scale(engine, index, arch, layer, ctx.ple_input, hidden, scratch)?;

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

/// Executes a complete Pre-Norm Transformer decoder block across a batch of `batch_size` tokens.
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
    moe_store: Option<&mut MoeExpertStore>,
    scratch: &mut TransformerScratch,
) -> Result<LayerForwardReport> {
    let mut ctx = ForwardLayerContext::default();
    forward_layer_batch_ex(
        engine,
        index,
        arch,
        layer,
        start_pos,
        batch_size,
        hidden_batch,
        kv_cache,
        moe_store,
        &mut ctx,
        scratch,
    )
}

/// Extended batched decoder block executor supporting all 6 next-generation engines while
/// preserving single-NVMe-read layer streaming across the full prompt batch.
#[allow(clippy::too_many_arguments)]
pub fn forward_layer_batch_ex(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    start_pos: usize,
    batch_size: usize,
    hidden_batch: &mut [f32],
    kv_cache: &mut KvCache,
    moe_store: Option<&mut MoeExpertStore>,
    ctx: &mut ForwardLayerContext<'_>,
    scratch: &mut TransformerScratch,
) -> Result<LayerForwardReport> {
    let n_layers = arch.block_count.unwrap_or(1).max(1) as usize;
    engine.with_layer_scope(layer.layer_index as usize, n_layers, || {
        forward_layer_batch_ex_inner(
            engine,
            index,
            arch,
            layer,
            start_pos,
            batch_size,
            hidden_batch,
            kv_cache,
            moe_store,
            ctx,
            scratch,
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn forward_layer_batch_ex_inner(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    start_pos: usize,
    batch_size: usize,
    hidden_batch: &mut [f32],
    kv_cache: &mut KvCache,
    mut moe_store: Option<&mut MoeExpertStore>,
    ctx: &mut ForwardLayerContext<'_>,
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
        return forward_layer_ex(
            engine,
            index,
            arch,
            layer,
            start_pos,
            hidden_batch,
            kv_cache,
            moe_store,
            ctx,
            scratch,
        );
    }

    let hidden_dim = arch
        .embedding_length
        .ok_or(ComputeError::InvalidConfig(
            "ModelArchMeta missing embedding_length",
        ))? as usize;
    let expected_batch_len = batch_size.saturating_mul(hidden_dim);
    if hidden_batch.len() != expected_batch_len {
        return Err(ComputeError::DimensionMismatch {
            context: "forward_layer_batch hidden_batch",
            expected: expected_batch_len,
            actual: hidden_batch.len(),
        });
    }

    let has_active_lora = ctx.lora.is_some_and(|l| !l.is_empty());

    if can_use_tensor_parallel_layer(engine, index, arch, layer, ctx) {
        return forward_layer_tensor_parallel(
            engine,
            index,
            arch,
            layer,
            start_pos,
            batch_size,
            hidden_batch,
            kv_cache,
            ctx,
            scratch,
        );
    }

    // Fast Batched Prefill GEMM path for dense next-gen layers (Gemma 4 dense, Qwen 3.5 full-attn,
    // Llama 4 dense) — bypassed when a runtime LoRA is attached so per-layer deltas are exact.
    if !has_active_lora && can_use_nextgen_dense_batch(index, arch, layer) {
        return forward_nextgen_dense_layer_batch(
            engine,
            index,
            arch,
            layer,
            start_pos,
            batch_size,
            hidden_batch,
            kv_cache,
            ctx,
            scratch,
        );
    }

    // Fast Chunked Parallel WY-Form Gated DeltaNet prefill (`qwen35` recurrent dense layers).
    if can_use_gated_deltanet_batch(index, arch, layer) {
        return forward_gated_deltanet_layer_batch(
            engine,
            index,
            arch,
            layer,
            batch_size,
            hidden_batch,
            ctx,
            scratch,
        );
    }

    // Fast Chunked Parallel Mamba-2 SSD & dense ReLU² prefill (`mamba2`, `nemotron_h`, `nemotron_h_moe`).
    if can_use_mamba2_ssd_batch(index, arch, layer) {
        return forward_mamba2_ssd_layer_batch(
            engine,
            index,
            arch,
            layer,
            batch_size,
            hidden_batch,
            ctx,
            scratch,
        );
    }

    let router_opt = find_2d_tensor(index, layer, LayerTensorRole::FfnGateInp);
    let can_use_grouped_moe = router_opt.is_some()
        && moe_store.is_some()
        && ctx.loop_pass == 0
        && find_2d_tensor(index, layer, LayerTensorRole::AttnQkv).is_none()
        && !uses_nextgen_layer_path(index, arch, layer)
        && find_1d_tensor(index, layer, LayerTensorRole::FfnPreNorm2, false).is_none()
        && find_2d_tensor(index, layer, LayerTensorRole::FfnLatentDown).is_none();

    // Fallback to per-token execution only for fused QKV, Looped > 0, next-gen MLA/SSM/Gemma4,
    // or MoE layers without a grouped batch path.
    if ctx.loop_pass > 0
        || (router_opt.is_some() && !can_use_grouped_moe)
        || find_2d_tensor(index, layer, LayerTensorRole::AttnQkv).is_some()
        || uses_nextgen_layer_path(index, arch, layer)
    {
        let ple_dim = arch.embedding_length_per_layer.unwrap_or(0) as usize;
        let ple_all = ctx.ple_input;
        let mut last_report = None;
        let mut total_attn = Duration::ZERO;
        let mut total_ffn = Duration::ZERO;
        let mut total_hits = 0usize;
        let mut total_misses = 0usize;
        for b in 0..batch_size {
            let slice = &mut hidden_batch[b * hidden_dim..(b + 1) * hidden_dim];
            let ple_slice = ple_all.and_then(|pa| {
                if ple_dim > 0 && (b + 1) * ple_dim <= pa.len() {
                    Some(&pa[b * ple_dim..(b + 1) * ple_dim])
                } else {
                    None
                }
            });
            let mut token_ctx = ForwardLayerContext {
                recurrent: ctx.recurrent.as_deref_mut(),
                ple_input: ple_slice,
                ple_ngram_emb: ctx.ple_ngram_emb,
                hc_state: ctx.hc_state.as_deref_mut(),
                sparse_indexer: ctx.sparse_indexer.as_deref_mut(),
                lora: ctx.lora,
                kv_layer_override: ctx.kv_layer_override,
                loop_pass: ctx.loop_pass,
            };
            let rep = forward_layer_ex(
                engine,
                index,
                arch,
                layer,
                start_pos + b,
                slice,
                kv_cache,
                moe_store.as_deref_mut(),
                &mut token_ctx,
                scratch,
            )?;
            total_attn += rep.attn_duration;
            total_ffn += rep.ffn_duration;
            total_hits += rep.moe_cache_hits;
            total_misses += rep.moe_cache_misses;
            last_report = Some(rep);
        }
        let mut rep = last_report.ok_or(ComputeError::InvalidConfig(
            "forward_layer_batch_ex empty batch fallback",
        ))?;
        rep.attn_duration = total_attn;
        rep.ffn_duration = total_ffn;
        rep.moe_cache_hits = total_hits;
        rep.moe_cache_misses = total_misses;
        return Ok(rep);
    }

    let n_heads = arch
        .head_count
        .ok_or(ComputeError::InvalidConfig(
            "ModelArchMeta missing head_count",
        ))? as usize;
    let n_kv_heads = arch.head_count_kv.unwrap_or(n_heads as u32) as usize;
    let head_dim = arch.effective_head_dim().ok_or(ComputeError::InvalidConfig(
        "embedding_length must be divisible by head_count or key_length must be set",
    ))?;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let eps = arch.rms_norm_eps.unwrap_or(1e-5);
    let layer_idx = layer.layer_index;
    let freq_base = arch.layer_rope_freq_base(layer_idx);
    let rope_scaling = rope_scaling_for_arch(arch);
    let rope_dim = arch.layer_rope_dim(layer_idx, head_dim);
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
    apply_lora_batch(ctx.lora, layer_idx, "attn_q.weight", &scratch.normed, hidden_dim, &mut scratch.q, q_dim, batch_size, &mut scratch.aux_f);
    apply_lora_batch(ctx.lora, layer_idx, "attn_k.weight", &scratch.normed, hidden_dim, &mut scratch.k, kv_dim, batch_size, &mut scratch.aux_f);
    apply_lora_batch(ctx.lora, layer_idx, "attn_v.weight", &scratch.normed, hidden_dim, &mut scratch.v, kv_dim, batch_size, &mut scratch.aux_f);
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
        let kv_slot = ctx.kv_layer_override.unwrap_or(layer_idx as usize);
        kv_cache.append(kv_slot, pos, k_b, v_b)?;
        engine.flash_attention_gqa_with_scale(
            kv_cache,
            kv_slot,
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
    apply_lora_batch(ctx.lora, layer_idx, "attn_output.weight", &scratch.attn_out, q_dim, &mut scratch.proj_out, hidden_dim, batch_size, &mut scratch.aux_f);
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
    // 2. Batched Pre-FFN RMSNorm + Expert-Grouped MoE OR Dense SwiGLU/GeGLU
    // -----------------------------------------------------------------------
    let ffn_start = Instant::now();
    let ffn_norm_w = find_1d_tensor(index, layer, LayerTensorRole::FfnNorm, false)
        .or_else(|| find_1d_tensor(index, layer, LayerTensorRole::AttnPostNorm, false))
        .ok_or(ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::FfnNorm,
        })?;
    dequantize_1d_into(ffn_norm_w, &mut scratch.tmp_1d)?;
    for b in 0..batch_size {
        rms_norm(
            &mut scratch.normed[b * hidden_dim..(b + 1) * hidden_dim],
            &hidden_batch[b * hidden_dim..(b + 1) * hidden_dim],
            &scratch.tmp_1d,
            eps,
        )?;
    }

    if let (Some(router_w), Some(store)) = (router_opt, moe_store.take()) {
        let (selected_experts, moe_cache_hits, moe_cache_misses) = forward_general_moe_ffn_batch(
            engine,
            index,
            arch,
            layer,
            router_w,
            batch_size,
            hidden_dim,
            hidden_batch,
            store,
            scratch,
        )?;
        let ffn_duration = ffn_start.elapsed();
        return Ok(LayerForwardReport {
            layer_index: layer_idx,
            used_moe: true,
            selected_experts,
            moe_cache_hits,
            moe_cache_misses,
            attn_duration,
            ffn_duration,
        });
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
    apply_lora_batch(ctx.lora, layer_idx, "ffn_gate.weight", &scratch.normed, hidden_dim, &mut scratch.gate, ffn_dim, batch_size, &mut scratch.aux_f);
    apply_lora_batch(ctx.lora, layer_idx, "ffn_up.weight", &scratch.normed, hidden_dim, &mut scratch.up, ffn_dim, batch_size, &mut scratch.aux_f);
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
    apply_lora_batch(ctx.lora, layer_idx, "ffn_down.weight", &scratch.gate, ffn_dim, &mut scratch.ffn_out, hidden_dim, batch_size, &mut scratch.aux_f);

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

/// Returns `true` if `layer` can execute lock-step multi-slot batched GEMM decode across
/// multiple independent concurrent user sessions (`forward_layer_multi_slot_batch`).
pub fn can_use_multi_slot_dense_batch(
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
) -> bool {
    find_2d_tensor(index, layer, LayerTensorRole::FfnGateInp).is_none()
        && find_2d_tensor(index, layer, LayerTensorRole::AttnQkv).is_none()
        && !uses_nextgen_layer_path(index, arch, layer)
        && find_2d_tensor(index, layer, LayerTensorRole::AttnQ).is_some()
        && find_2d_tensor(index, layer, LayerTensorRole::AttnK).is_some()
        && find_2d_tensor(index, layer, LayerTensorRole::AttnV).is_some()
        && find_2d_tensor(index, layer, LayerTensorRole::AttnOutput).is_some()
        && find_2d_tensor(index, layer, LayerTensorRole::FfnGate).is_some()
        && find_2d_tensor(index, layer, LayerTensorRole::FfnUp).is_some()
        && find_2d_tensor(index, layer, LayerTensorRole::FfnDown).is_some()
}

/// Executes one dense Pre-Norm Transformer layer across `M` independent concurrent user sessions
/// simultaneously, sharing **one** batched GPU/SIMD weight pass for QKV, Wo, Gate, Up, and Wdown
/// while isolating each session's RoPE position and KV-cache!
#[allow(clippy::too_many_arguments)]
pub fn forward_layer_multi_slot_batch(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    slot_positions: &[usize],
    hidden_batch: &mut [f32],
    slot_kvs: &mut [&mut KvCache],
    lora: Option<&LoraAdapterStack>,
    kv_layer_override: Option<usize>,
    scratch: &mut TransformerScratch,
) -> Result<LayerForwardReport> {
    let batch_size = slot_positions.len();
    if batch_size == 0 || slot_kvs.len() != batch_size {
        return Err(ComputeError::InvalidConfig(
            "forward_layer_multi_slot_batch slot count mismatch",
        ));
    }
    let hidden_dim = arch
        .embedding_length
        .ok_or(ComputeError::InvalidConfig(
            "ModelArchMeta missing embedding_length",
        ))? as usize;
    if hidden_batch.len() != batch_size * hidden_dim {
        return Err(ComputeError::DimensionMismatch {
            context: "forward_layer_multi_slot_batch hidden_batch",
            expected: batch_size * hidden_dim,
            actual: hidden_batch.len(),
        });
    }

    let n_heads = arch
        .head_count
        .ok_or(ComputeError::InvalidConfig("ModelArchMeta missing head_count"))? as usize;
    let n_kv_heads = arch.head_count_kv.unwrap_or(n_heads as u32) as usize;
    let head_dim = arch.effective_head_dim().ok_or(ComputeError::InvalidConfig(
        "embedding_length must be divisible by head_count or key_length must be set",
    ))?;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let eps = arch.rms_norm_eps.unwrap_or(1e-5);
    let layer_idx = layer.layer_index;
    let freq_base = arch.layer_rope_freq_base(layer_idx);
    let rope_scaling = rope_scaling_for_arch(arch);
    let rope_dim = arch.layer_rope_dim(layer_idx, head_dim);
    let rope_style = RopeStyle::for_architecture(&arch.architecture);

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
        ComputeError::MissingTensor { layer_index: layer_idx, role: LayerTensorRole::AttnQ },
    )?;
    let wk = find_2d_tensor(index, layer, LayerTensorRole::AttnK).ok_or(
        ComputeError::MissingTensor { layer_index: layer_idx, role: LayerTensorRole::AttnK },
    )?;
    let wv = find_2d_tensor(index, layer, LayerTensorRole::AttnV).ok_or(
        ComputeError::MissingTensor { layer_index: layer_idx, role: LayerTensorRole::AttnV },
    )?;

    scratch.q.resize(batch_size * q_dim, 0.0);
    scratch.k.resize(batch_size * kv_dim, 0.0);
    scratch.v.resize(batch_size * kv_dim, 0.0);
    let mut qkv_tasks = [
        CudaMatmulTask { weight_bytes: wq.bytes, weight_type: wq.ggml_type, n_rows: wq.n_rows, out_batch: &mut scratch.q },
        CudaMatmulTask { weight_bytes: wk.bytes, weight_type: wk.ggml_type, n_rows: wk.n_rows, out_batch: &mut scratch.k },
        CudaMatmulTask { weight_bytes: wv.bytes, weight_type: wv.ggml_type, n_rows: wv.n_rows, out_batch: &mut scratch.v },
    ];
    engine.matmul_group(wq.n_cols, &scratch.normed, batch_size, &mut qkv_tasks)?;
    apply_lora_batch(lora, layer_idx, "attn_q.weight", &scratch.normed, hidden_dim, &mut scratch.q, q_dim, batch_size, &mut scratch.aux_f);
    apply_lora_batch(lora, layer_idx, "attn_k.weight", &scratch.normed, hidden_dim, &mut scratch.k, kv_dim, batch_size, &mut scratch.aux_f);
    apply_lora_batch(lora, layer_idx, "attn_v.weight", &scratch.normed, hidden_dim, &mut scratch.v, kv_dim, batch_size, &mut scratch.aux_f);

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
            rms_norm_heads_inplace(&mut scratch.q[b * q_dim..(b + 1) * q_dim], n_heads, head_dim, &scratch.tmp_1d, eps)?;
        }
    }
    if let Some(k_norm_w) = find_1d_tensor(index, layer, LayerTensorRole::AttnKNorm, false) {
        dequantize_1d_into(k_norm_w, &mut scratch.tmp_1d)?;
        for b in 0..batch_size {
            rms_norm_heads_inplace(&mut scratch.k[b * kv_dim..(b + 1) * kv_dim], n_kv_heads, head_dim, &scratch.tmp_1d, eps)?;
        }
    }

    scratch.attn_out.resize(batch_size * q_dim, 0.0);
    let kv_slot = kv_layer_override.unwrap_or(layer_idx as usize);
    for b in 0..batch_size {
        let pos = slot_positions[b];
        let q_b = &mut scratch.q[b * q_dim..(b + 1) * q_dim];
        let k_b = &mut scratch.k[b * kv_dim..(b + 1) * kv_dim];
        let v_b = &scratch.v[b * kv_dim..(b + 1) * kv_dim];
        apply_rope_yarn_inplace(q_b, n_heads, head_dim, rope_dim, pos, freq_base, rope_scaling, rope_style)?;
        apply_rope_yarn_inplace(k_b, n_kv_heads, head_dim, rope_dim, pos, freq_base, rope_scaling, rope_style)?;
        slot_kvs[b].append(kv_slot, pos, k_b, v_b)?;
        engine.flash_attention_gqa_with_scale(
            slot_kvs[b],
            kv_slot,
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
        ComputeError::MissingTensor { layer_index: layer_idx, role: LayerTensorRole::AttnOutput },
    )?;
    scratch.proj_out.resize(batch_size * hidden_dim, 0.0);
    engine.matmul(wo.bytes, wo.ggml_type, wo.n_rows, wo.n_cols, &scratch.attn_out, batch_size, &mut scratch.proj_out)?;
    apply_lora_batch(lora, layer_idx, "attn_output.weight", &scratch.attn_out, q_dim, &mut scratch.proj_out, hidden_dim, batch_size, &mut scratch.aux_f);
    if let Some(bo) = find_1d_tensor(index, layer, LayerTensorRole::AttnOutput, true) {
        dequantize_1d_into(bo, &mut scratch.tmp_1d)?;
        for b in 0..batch_size {
            add_assign(&mut scratch.proj_out[b * hidden_dim..(b + 1) * hidden_dim], &scratch.tmp_1d)?;
        }
    }
    if let Some(post_attn_w) = find_1d_tensor(index, layer, LayerTensorRole::AttnPostNorm, false) {
        dequantize_1d_into(post_attn_w, &mut scratch.tmp_1d)?;
        scratch.normed.copy_from_slice(&scratch.proj_out);
        for b in 0..batch_size {
            rms_norm(&mut scratch.proj_out[b * hidden_dim..(b + 1) * hidden_dim], &scratch.normed[b * hidden_dim..(b + 1) * hidden_dim], &scratch.tmp_1d, eps)?;
        }
    }
    add_assign(hidden_batch, &scratch.proj_out)?;
    let attn_duration = attn_start.elapsed();

    let ffn_start = Instant::now();
    let ffn_norm_w = find_1d_tensor(index, layer, LayerTensorRole::FfnNorm, false).ok_or(
        ComputeError::MissingTensor { layer_index: layer_idx, role: LayerTensorRole::FfnNorm },
    )?;
    dequantize_1d_into(ffn_norm_w, &mut scratch.tmp_1d)?;
    for b in 0..batch_size {
        rms_norm(&mut scratch.normed[b * hidden_dim..(b + 1) * hidden_dim], &hidden_batch[b * hidden_dim..(b + 1) * hidden_dim], &scratch.tmp_1d, eps)?;
    }

    let w_gate = find_2d_tensor(index, layer, LayerTensorRole::FfnGate).ok_or(
        ComputeError::MissingTensor { layer_index: layer_idx, role: LayerTensorRole::FfnGate },
    )?;
    let w_up = find_2d_tensor(index, layer, LayerTensorRole::FfnUp).ok_or(
        ComputeError::MissingTensor { layer_index: layer_idx, role: LayerTensorRole::FfnUp },
    )?;
    let w_down = find_2d_tensor(index, layer, LayerTensorRole::FfnDown).ok_or(
        ComputeError::MissingTensor { layer_index: layer_idx, role: LayerTensorRole::FfnDown },
    )?;
    let ffn_dim = w_gate.n_rows;
    scratch.gate.resize(batch_size * ffn_dim, 0.0);
    scratch.up.resize(batch_size * ffn_dim, 0.0);
    scratch.ffn_out.resize(batch_size * hidden_dim, 0.0);
    let mut gu_tasks = [
        CudaMatmulTask { weight_bytes: w_gate.bytes, weight_type: w_gate.ggml_type, n_rows: w_gate.n_rows, out_batch: &mut scratch.gate },
        CudaMatmulTask { weight_bytes: w_up.bytes, weight_type: w_up.ggml_type, n_rows: w_up.n_rows, out_batch: &mut scratch.up },
    ];
    engine.matmul_group(w_gate.n_cols, &scratch.normed, batch_size, &mut gu_tasks)?;
    apply_lora_batch(lora, layer_idx, "ffn_gate.weight", &scratch.normed, hidden_dim, &mut scratch.gate, ffn_dim, batch_size, &mut scratch.aux_f);
    apply_lora_batch(lora, layer_idx, "ffn_up.weight", &scratch.normed, hidden_dim, &mut scratch.up, ffn_dim, batch_size, &mut scratch.aux_f);
    if arch.uses_geglu() {
        geglu_inplace(&mut scratch.gate, &scratch.up)?;
    } else {
        swiglu_inplace(&mut scratch.gate, &scratch.up)?;
    }
    engine.matmul(w_down.bytes, w_down.ggml_type, w_down.n_rows, w_down.n_cols, &scratch.gate, batch_size, &mut scratch.ffn_out)?;
    apply_lora_batch(lora, layer_idx, "ffn_down.weight", &scratch.gate, ffn_dim, &mut scratch.ffn_out, hidden_dim, batch_size, &mut scratch.aux_f);
    if let Some(post_ffn_w) = find_1d_tensor(index, layer, LayerTensorRole::FfnPostNorm, false) {
        dequantize_1d_into(post_ffn_w, &mut scratch.tmp_1d)?;
        scratch.normed.copy_from_slice(&scratch.ffn_out);
        for b in 0..batch_size {
            rms_norm(&mut scratch.ffn_out[b * hidden_dim..(b + 1) * hidden_dim], &scratch.normed[b * hidden_dim..(b + 1) * hidden_dim], &scratch.tmp_1d, eps)?;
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
/// Gemma-2/4 final logit soft-capping (`final_logit_softcap`).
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
        || arch.has_yarn_rope()
        || arch.uses_hyper_connections()
        || arch.is_sparse_indexer_layer(layer.layer_index)
        || arch.is_ple_hash_layer(layer.layer_index)
    {
        return false;
    }
    if find_2d_tensor(index, layer, LayerTensorRole::FfnGateInp).is_some()
        || find_2d_tensor(index, layer, LayerTensorRole::AttnKvAMqa).is_some()
        || find_1d_tensor(index, layer, LayerTensorRole::AttnSinks, false).is_some()
        || find_2d_tensor(index, layer, LayerTensorRole::PerLayerInpGate).is_some()
    {
        return false;
    }
    let has_ffn_norm = find_1d_tensor(index, layer, LayerTensorRole::FfnNorm, false).is_some();
    let has_attn_post_norm =
        find_1d_tensor(index, layer, LayerTensorRole::AttnPostNorm, false).is_some();
    if find_1d_tensor(index, layer, LayerTensorRole::AttnNorm, false).is_none()
        || (!has_ffn_norm && !has_attn_post_norm)
    {
        return false;
    }
    for role in [
        LayerTensorRole::FfnGate,
        LayerTensorRole::FfnUp,
        LayerTensorRole::FfnDown,
    ] {
        let Some(m) = find_2d_tensor(index, layer, role) else {
            return false;
        };
        if !engine.supports_gpu_type(m.ggml_type) {
            return false;
        }
    }

    let is_qwen35_dense = matches!(arch.architecture.as_str(), "qwen35" | "qwen3next");
    if is_gated_delta_net_layer(index, arch, layer) {
        if !is_qwen35_dense {
            return false;
        }
        let ssm_hd = arch.ssm_state_size.unwrap_or(128) as usize;
        let n_k_heads = arch.ssm_group_count.unwrap_or(16) as usize;
        let n_v_heads = arch.ssm_time_step_rank.unwrap_or(32) as usize;
        let d_conv = arch.ssm_conv_kernel.unwrap_or(4) as usize;
        let key_dim = ssm_hd.saturating_mul(n_k_heads);
        let value_dim = arch
            .ssm_inner_size
            .map(|v| v as usize)
            .unwrap_or(ssm_hd.saturating_mul(n_v_heads));
        let head_v_dim = value_dim / n_v_heads.max(1);
        let conv_dim = key_dim.saturating_mul(2).saturating_add(value_dim);
        if ssm_hd == 0
            || ssm_hd > 256
            || n_k_heads == 0
            || n_v_heads == 0
            || head_v_dim != ssm_hd
            || d_conv == 0
        {
            return false;
        }
        let qkv_ok = if let Some(m) = find_2d_tensor(index, layer, LayerTensorRole::AttnQkvGate)
            .or_else(|| find_2d_tensor(index, layer, LayerTensorRole::SsmIn))
        {
            m.n_rows == conv_dim.saturating_add(value_dim) && engine.supports_gpu_type(m.ggml_type)
        } else if let (Some(qkv), Some(gate)) = (
            find_2d_tensor(index, layer, LayerTensorRole::AttnQkv),
            find_2d_tensor(index, layer, LayerTensorRole::AttnGate),
        ) {
            qkv.n_rows == conv_dim
                && gate.n_rows == value_dim
                && engine.supports_gpu_type(qkv.ggml_type)
                && engine.supports_gpu_type(gate.ggml_type)
        } else {
            false
        };
        let ba_ok = if let Some(ba) = find_2d_tensor(index, layer, LayerTensorRole::SsmBetaAlpha) {
            ba.n_rows == n_v_heads.saturating_mul(2) && engine.supports_gpu_type(ba.ggml_type)
        } else if let (Some(beta), Some(alpha)) = (
            find_2d_tensor(index, layer, LayerTensorRole::SsmBeta),
            find_2d_tensor(index, layer, LayerTensorRole::SsmAlpha),
        ) {
            beta.n_rows == n_v_heads
                && alpha.n_rows == n_v_heads
                && engine.supports_gpu_type(beta.ggml_type)
                && engine.supports_gpu_type(alpha.ggml_type)
        } else {
            false
        };
        let ssm_out_ok = find_2d_tensor(index, layer, LayerTensorRole::SsmOut)
            .is_some_and(|m| engine.supports_gpu_type(m.ggml_type));
        let vecs_ok = find_any_vector_tensor(index, layer, LayerTensorRole::SsmDt, None).is_some()
            && find_any_vector_tensor(index, layer, LayerTensorRole::SsmA, None).is_some()
            && find_any_vector_tensor(index, layer, LayerTensorRole::SsmConv1d, Some(".weight"))
                .or_else(|| {
                    find_any_vector_tensor(index, layer, LayerTensorRole::SsmConv1d, None)
                })
                .is_some()
            && find_any_vector_tensor(index, layer, LayerTensorRole::SsmNorm, None)
                .is_none_or(|sn| sn.len == head_v_dim);
        return qkv_ok && ba_ok && ssm_out_ok && vecs_ok;
    }

    if !is_qwen35_dense && uses_nextgen_layer_path(index, arch, layer) {
        return false;
    }
    let Some(head_dim) = arch.effective_head_dim() else {
        return false;
    };
    let Some(n_heads) = arch.head_count.map(|v| v as usize) else {
        return false;
    };
    if head_dim == 0 || head_dim > 256 || (head_dim & 1) != 0 || n_heads == 0 {
        return false;
    }
    if find_2d_tensor(index, layer, LayerTensorRole::AttnQkv).is_some() {
        return false;
    }
    let q_dim = n_heads.saturating_mul(head_dim);
    let Some(wq) = find_2d_tensor(index, layer, LayerTensorRole::AttnQ) else {
        return false;
    };
    if !engine.supports_gpu_type(wq.ggml_type)
        || !(wq.n_rows == q_dim || (is_qwen35_dense && wq.n_rows == q_dim.saturating_mul(2)))
    {
        return false;
    }
    for role in [
        LayerTensorRole::AttnK,
        LayerTensorRole::AttnV,
        LayerTensorRole::AttnOutput,
    ] {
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
#[allow(clippy::too_many_arguments)]
pub fn forward_layer_gpu_resident(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    start_pos: usize,
    batch_size: usize,
) -> Result<LayerForwardReport> {
    forward_layer_gpu_resident_ext(engine, index, arch, layer, start_pos, batch_size, 0, None, None)
}

/// GPU-resident layer forward writing into partitioned KV-cache offset `kv_base_offset`.
pub fn forward_layer_gpu_resident_at_kv_base(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    start_pos: usize,
    batch_size: usize,
    kv_base_offset: usize,
) -> Result<LayerForwardReport> {
    forward_layer_gpu_resident_ext(
        engine,
        index,
        arch,
        layer,
        start_pos,
        batch_size,
        kv_base_offset,
        None,
        None,
    )
}

/// GPU-resident multi-slot batched layer forward across `slot_positions.len()` concurrent users.
pub fn forward_layer_gpu_resident_multi_slot(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    slot_kv_bases: &[usize],
    slot_positions: &[usize],
) -> Result<LayerForwardReport> {
    forward_layer_gpu_resident_ext(
        engine,
        index,
        arch,
        layer,
        0,
        slot_positions.len(),
        0,
        Some((slot_kv_bases, slot_positions)),
        None,
    )
}

/// GPU-resident PagedAttention batched layer forward across mixed prefill/decode concurrent slots.
pub fn forward_layer_gpu_resident_paged(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    slot_block_tables: &[&[u32]],
    slot_start_positions: &[usize],
    slot_token_counts: &[usize],
) -> Result<LayerForwardReport> {
    let total_tokens: usize = slot_token_counts.iter().sum();
    forward_layer_gpu_resident_ext(
        engine,
        index,
        arch,
        layer,
        0,
        total_tokens,
        0,
        None,
        Some((slot_block_tables, slot_start_positions, slot_token_counts)),
    )
}

type PagedSlotSlices<'a> = (&'a [&'a [u32]], &'a [usize], &'a [usize]);

#[allow(clippy::too_many_arguments)]
fn forward_layer_gpu_resident_ext(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    start_pos: usize,
    batch_size: usize,
    kv_base_offset: usize,
    multi_slot: Option<(&[usize], &[usize])>,
    paged: Option<PagedSlotSlices<'_>>,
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
    let rope_dim = arch.layer_rope_dim(layer_idx, head_dim);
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
    let ffn_norm_opt = find_1d_tensor(index, layer, LayerTensorRole::FfnNorm, false);
    let attn_post_norm_opt = find_1d_tensor(index, layer, LayerTensorRole::AttnPostNorm, false);
    let attn_post_norm = if ffn_norm_opt.is_some() {
        attn_post_norm_opt.map(to_vec)
    } else {
        None
    };
    let ffn_norm = ffn_norm_opt.or(attn_post_norm_opt).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::FfnNorm,
        },
    )?;
    let ffn_post_norm =
        find_1d_tensor(index, layer, LayerTensorRole::FfnPostNorm, false).map(to_vec);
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

    if is_gated_delta_net_layer(index, arch, layer) {
        if paged.is_some() || multi_slot.is_some() || kv_base_offset > 0 {
            return Err(ComputeError::InvalidConfig(
                "GPU-resident Gated DeltaNet only supports single-stream sequential inference",
            ));
        }
        let ssm_hd = arch.ssm_state_size.unwrap_or(128) as usize;
        let n_k_heads = arch.ssm_group_count.unwrap_or(16) as usize;
        let n_v_heads = arch.ssm_time_step_rank.unwrap_or(32) as usize;
        let d_conv = arch.ssm_conv_kernel.unwrap_or(4) as usize;
        let (wqkv_or_fused, has_fused_qkv_gate, w_gate_z) = if let Some(fused) =
            find_2d_tensor(index, layer, LayerTensorRole::AttnQkvGate)
                .or_else(|| find_2d_tensor(index, layer, LayerTensorRole::SsmIn))
        {
            (to_mat(fused), true, None)
        } else {
            let wqkv = find_2d_tensor(index, layer, LayerTensorRole::AttnQkv).ok_or(
                ComputeError::MissingTensor {
                    layer_index: layer_idx,
                    role: LayerTensorRole::AttnQkv,
                },
            )?;
            let w_gate_z = find_2d_tensor(index, layer, LayerTensorRole::AttnGate).ok_or(
                ComputeError::MissingTensor {
                    layer_index: layer_idx,
                    role: LayerTensorRole::AttnGate,
                },
            )?;
            (to_mat(wqkv), false, Some(to_mat(w_gate_z)))
        };
        let (w_beta_or_fused, has_fused_beta_alpha, w_alpha) = if let Some(fused) =
            find_2d_tensor(index, layer, LayerTensorRole::SsmBetaAlpha)
        {
            (to_mat(fused), true, None)
        } else {
            let w_beta = find_2d_tensor(index, layer, LayerTensorRole::SsmBeta).ok_or(
                ComputeError::MissingTensor {
                    layer_index: layer_idx,
                    role: LayerTensorRole::SsmBeta,
                },
            )?;
            let w_alpha = find_2d_tensor(index, layer, LayerTensorRole::SsmAlpha).ok_or(
                ComputeError::MissingTensor {
                    layer_index: layer_idx,
                    role: LayerTensorRole::SsmAlpha,
                },
            )?;
            (to_mat(w_beta), false, Some(to_mat(w_alpha)))
        };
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
        let conv_weight =
            find_any_vector_tensor(index, layer, LayerTensorRole::SsmConv1d, Some(".weight"))
                .or_else(|| {
                    find_any_vector_tensor(index, layer, LayerTensorRole::SsmConv1d, None)
                })
                .ok_or(ComputeError::MissingTensor {
                    layer_index: layer_idx,
                    role: LayerTensorRole::SsmConv1d,
                })?;
        let ssm_out = find_2d_tensor(index, layer, LayerTensorRole::SsmOut).ok_or(
            ComputeError::MissingTensor {
                layer_index: layer_idx,
                role: LayerTensorRole::SsmOut,
            },
        )?;

        let dn_params = GpuDeltaNetLayerParams {
            layer_idx: layer_idx as usize,
            batch_size,
            hidden_dim,
            head_dim: ssm_hd,
            n_k_heads,
            n_v_heads,
            d_conv,
            eps,
            attn_norm: to_vec(attn_norm),
            wqkv_or_fused,
            has_fused_qkv_gate,
            w_gate_z,
            w_beta_or_fused,
            has_fused_beta_alpha,
            w_alpha,
            dt_bias: to_vec(dt_bias),
            ssm_a: to_vec(ssm_a),
            conv_weight: to_vec(conv_weight),
            conv_bias: find_1d_tensor(index, layer, LayerTensorRole::SsmConv1d, true).map(to_vec),
            ssm_norm: find_any_vector_tensor(index, layer, LayerTensorRole::SsmNorm, None)
                .map(to_vec),
            ssm_out: to_mat(ssm_out),
            ffn_norm: to_vec(ffn_norm),
            w_gate: to_mat(w_gate),
            w_up: to_mat(w_up),
            w_down: to_mat(w_down),
        };
        let t0 = Instant::now();
        engine.gpu_forward_deltanet_layer(&dn_params)?;
        return Ok(LayerForwardReport {
            layer_index: layer_idx,
            used_moe: false,
            selected_experts: Vec::new(),
            moe_cache_hits: 0,
            moe_cache_misses: 0,
            attn_duration: t0.elapsed(),
            ffn_duration: Duration::ZERO,
        });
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
    let wo = find_2d_tensor(index, layer, LayerTensorRole::AttnOutput).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnOutput,
        },
    )?;

    let has_q_gate = wq.n_rows == n_heads.saturating_mul(head_dim).saturating_mul(2);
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
        has_q_gate,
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
        use_geglu: arch.uses_geglu(),
        attn_post_norm,
        ffn_post_norm,
        attn_scale: arch.attn_scale,
        attn_softcap: arch.attn_logit_softcapping,
        sliding_window: arch.layer_sliding_window(layer_idx),
    };

    let t0 = Instant::now();
    if let Some((block_tables, start_positions, token_counts)) = paged {
        engine.gpu_forward_dense_layer_paged(&params, block_tables, start_positions, token_counts)?;
    } else if let Some((kv_bases, positions)) = multi_slot {
        engine.gpu_forward_dense_layer_multi_slot(&params, kv_bases, positions)?;
    } else if kv_base_offset > 0 {
        engine.gpu_forward_dense_layer_with_kv_offset(&params, kv_base_offset)?;
    } else {
        engine.gpu_forward_dense_layer(&params)?;
    }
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

/// Executes a complete GPU-resident MoE Transformer block (`OLMoE`, `Mixtral`, `Qwen2-MoE`, `Qwen3-MoE`):
/// runs Attention + Pre-FFN RMSNorm + Router in VRAM with 1 router-logit sync, then runs all active Top-K
/// SwiGLU experts + optional shared expert in a single zero-sync GPU stream.
#[allow(clippy::too_many_arguments)]
pub fn forward_layer_gpu_resident_moe(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    start_pos: usize,
    batch_size: usize,
    moe_store: &mut MoeExpertStore,
    scratch: &mut TransformerScratch,
) -> Result<LayerForwardReport> {
    if batch_size == 0 {
        return Ok(LayerForwardReport {
            layer_index: layer.layer_index,
            used_moe: true,
            selected_experts: Vec::new(),
            moe_cache_hits: 0,
            moe_cache_misses: 0,
            attn_duration: Duration::ZERO,
            ffn_duration: Duration::ZERO,
        });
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
    let head_dim = arch.effective_head_dim().ok_or(ComputeError::InvalidConfig(
        "embedding_length must be divisible by head_count or key_length must be set",
    ))?;
    let layer_idx = layer.layer_index;
    let eps = arch.rms_norm_eps.unwrap_or(1e-5);
    let freq_base = arch.layer_rope_freq_base(layer_idx);
    let rope_scaling = rope_scaling_for_arch(arch);
    let rope_dim = arch.layer_rope_dim(layer_idx, head_dim);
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
    let ffn_norm = find_1d_tensor(index, layer, LayerTensorRole::FfnNorm, false)
        .or_else(|| find_1d_tensor(index, layer, LayerTensorRole::AttnPostNorm, false))
        .ok_or(ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::FfnNorm,
        })?;
    let w_router = find_2d_tensor(index, layer, LayerTensorRole::FfnGateInp).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::FfnGateInp,
        },
    )?;
    let shexp_gate = find_any_vector_tensor(index, layer, LayerTensorRole::FfnGateInpShexp, None);

    let t0 = Instant::now();
    let n_experts = w_router.n_rows;
    scratch.router_logits.resize(batch_size * n_experts, 0.0);
    let mut shexp_scales = shexp_gate.map(|_| vec![0.0f32; batch_size]);

    if is_gated_delta_net_layer(index, arch, layer) {
        let ssm_hd = arch.ssm_state_size.unwrap_or(128) as usize;
        let n_k_heads = arch.ssm_group_count.unwrap_or(16) as usize;
        let n_v_heads = arch.ssm_time_step_rank.unwrap_or(32) as usize;
        let d_conv = arch.ssm_conv_kernel.unwrap_or(4) as usize;
        let (wqkv_or_fused, has_fused_qkv_gate, w_gate_z) = if let Some(fused) =
            find_2d_tensor(index, layer, LayerTensorRole::AttnQkvGate)
                .or_else(|| find_2d_tensor(index, layer, LayerTensorRole::SsmIn))
        {
            (to_mat(fused), true, None)
        } else {
            let wqkv = find_2d_tensor(index, layer, LayerTensorRole::AttnQkv).ok_or(
                ComputeError::MissingTensor {
                    layer_index: layer_idx,
                    role: LayerTensorRole::AttnQkv,
                },
            )?;
            let w_gate_z = find_2d_tensor(index, layer, LayerTensorRole::AttnGate).ok_or(
                ComputeError::MissingTensor {
                    layer_index: layer_idx,
                    role: LayerTensorRole::AttnGate,
                },
            )?;
            (to_mat(wqkv), false, Some(to_mat(w_gate_z)))
        };
        let (w_beta_or_fused, has_fused_beta_alpha, w_alpha) =
            if let Some(fused) = find_2d_tensor(index, layer, LayerTensorRole::SsmBetaAlpha) {
                (to_mat(fused), true, None)
            } else {
                let w_beta = find_2d_tensor(index, layer, LayerTensorRole::SsmBeta).ok_or(
                    ComputeError::MissingTensor {
                        layer_index: layer_idx,
                        role: LayerTensorRole::SsmBeta,
                    },
                )?;
                let w_alpha = find_2d_tensor(index, layer, LayerTensorRole::SsmAlpha).ok_or(
                    ComputeError::MissingTensor {
                        layer_index: layer_idx,
                        role: LayerTensorRole::SsmAlpha,
                    },
                )?;
                (to_mat(w_beta), false, Some(to_mat(w_alpha)))
            };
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
        let conv_weight =
            find_any_vector_tensor(index, layer, LayerTensorRole::SsmConv1d, Some(".weight"))
                .or_else(|| find_any_vector_tensor(index, layer, LayerTensorRole::SsmConv1d, None))
                .ok_or(ComputeError::MissingTensor {
                    layer_index: layer_idx,
                    role: LayerTensorRole::SsmConv1d,
                })?;
        let ssm_out = find_2d_tensor(index, layer, LayerTensorRole::SsmOut).ok_or(
            ComputeError::MissingTensor {
                layer_index: layer_idx,
                role: LayerTensorRole::SsmOut,
            },
        )?;
        let dn_params = GpuDeltaNetMoeRouterParams {
            layer_idx: layer_idx as usize,
            batch_size,
            hidden_dim,
            head_dim: ssm_hd,
            n_k_heads,
            n_v_heads,
            d_conv,
            eps,
            attn_norm: to_vec(attn_norm),
            wqkv_or_fused,
            has_fused_qkv_gate,
            w_gate_z,
            w_beta_or_fused,
            has_fused_beta_alpha,
            w_alpha,
            dt_bias: to_vec(dt_bias),
            ssm_a: to_vec(ssm_a),
            conv_weight: to_vec(conv_weight),
            conv_bias: find_1d_tensor(index, layer, LayerTensorRole::SsmConv1d, true).map(to_vec),
            ssm_norm: find_any_vector_tensor(index, layer, LayerTensorRole::SsmNorm, None)
                .map(to_vec),
            ssm_out: to_mat(ssm_out),
            ffn_norm: to_vec(ffn_norm),
            w_router: to_mat(w_router),
            b_router: find_1d_tensor(index, layer, LayerTensorRole::FfnGateInp, true).map(to_vec),
            shexp_gate: shexp_gate.map(to_vec),
        };
        engine.gpu_forward_deltanet_attn_and_router(
            &dn_params,
            &mut scratch.router_logits,
            shexp_scales.as_deref_mut(),
        )?;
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
        let wo = find_2d_tensor(index, layer, LayerTensorRole::AttnOutput).ok_or(
            ComputeError::MissingTensor {
                layer_index: layer_idx,
                role: LayerTensorRole::AttnOutput,
            },
        )?;
        let has_q_gate = wq.n_rows == n_heads.saturating_mul(head_dim).saturating_mul(2);
        let attn_params = GpuMoeAttnRouterParams {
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
            has_q_gate,
            bq: find_1d_tensor(index, layer, LayerTensorRole::AttnQ, true).map(to_vec),
            bk: find_1d_tensor(index, layer, LayerTensorRole::AttnK, true).map(to_vec),
            bv: find_1d_tensor(index, layer, LayerTensorRole::AttnV, true).map(to_vec),
            q_norm: find_1d_tensor(index, layer, LayerTensorRole::AttnQNorm, false).map(to_vec),
            k_norm: find_1d_tensor(index, layer, LayerTensorRole::AttnKNorm, false).map(to_vec),
            wo: to_mat(wo),
            bo: find_1d_tensor(index, layer, LayerTensorRole::AttnOutput, true).map(to_vec),
            ffn_norm: to_vec(ffn_norm),
            w_router: to_mat(w_router),
            b_router: find_1d_tensor(index, layer, LayerTensorRole::FfnGateInp, true).map(to_vec),
            shexp_gate: shexp_gate.map(to_vec),
        };
        engine.gpu_forward_moe_attn_and_router_ex(
            &attn_params,
            &mut scratch.router_logits,
            shexp_scales.as_deref_mut(),
        )?;
    }
    let attn_duration = t0.elapsed();

    let t_ffn = Instant::now();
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
    if weight_before_ffn || arch.uses_geglu() || arch.architecture == "gpt-oss" {
        return Err(ComputeError::InvalidConfig(
            "forward_layer_gpu_resident_moe only supports standard SwiGLU MoE routing",
        ));
    }
    let top_k = arch.expert_used_count.unwrap_or(2) as usize;
    let (next_layer, next_next_layer) = next_two_moe_layers(arch.block_count, layer_idx);

    maybe_apply_cache_route_affinity(
        moe_store,
        layer_idx,
        &mut scratch.router_logits,
        batch_size,
        n_experts,
    );

    let mut hits = 0usize;
    let mut misses = 0usize;
    let mut selected_last: Vec<SelectedExpert> = Vec::new();
    fn to_exp_mat(m: crate::moe::ExpertMatrixView<'_>) -> GpuMatrixRef<'_> {
        GpuMatrixRef {
            bytes: m.bytes,
            ggml_type: m.ggml_type,
            n_rows: m.n_rows,
            n_cols: m.n_cols,
        }
    }

    engine.gpu_begin_moe_ffn_resident(batch_size, hidden_dim, None)?;

    if batch_size == 1 {
        let sel_list = route_top_k_ex(
            &scratch.router_logits[..n_experts],
            exp_probs_b,
            top_k,
            gating,
            normalize_w,
            weight_scale,
        );
        let selected_ids: Vec<u32> = sel_list.iter().map(|s| s.expert_id).collect();
        moe_store.hint_layer_routed_ext(layer_idx, &selected_ids, next_layer, next_next_layer);
        for sel in &sel_list {
            let w_arr = [sel.weight];
            if engine.gpu_try_accumulate_packed_moe_expert_resident(
                layer_idx,
                sel.expert_id,
                1,
                hidden_dim,
                None,
                &w_arr,
            )? {
                hits += 1;
                continue;
            }
            let loaded_exp = moe_store.load_expert(layer_idx, sel.expert_id)?;
            if loaded_exp.cache_hit {
                hits += 1;
            } else {
                misses += 1;
            }
            let exp_w = resolve_expert_ffn_weights(index, loaded_exp.payload)?;
            let gate_w = exp_w.gate.ok_or(ComputeError::InvalidConfig(
                "GPU-resident MoE expert missing gate projection",
            ))?;
            if exp_w.gate_bias.is_some() || exp_w.up_bias.is_some() || exp_w.down_bias.is_some()
            {
                return Err(ComputeError::InvalidConfig(
                    "GPU-resident MoE does not support expert biases",
                ));
            }
            engine.gpu_accumulate_moe_expert_resident(
                1,
                hidden_dim,
                to_exp_mat(gate_w),
                to_exp_mat(exp_w.up),
                to_exp_mat(exp_w.down),
                None,
                &w_arr,
            )?;
        }
        selected_last = sel_list;
    } else {
        let mut buckets: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n_experts];
        let use_gpu_topk = batch_size >= 16
            && (32..=256).contains(&n_experts)
            && top_k <= 16
            && matches!(gating, ExpertGatingFunc::Softmax | ExpertGatingFunc::Sigmoid);
        if use_gpu_topk
            && let Ok((gpu_ids, gpu_weights)) = engine.gpu_route_moe_topk(
                &scratch.router_logits[..batch_size * n_experts],
                exp_probs_b,
                batch_size,
                n_experts,
                top_k,
                if gating == ExpertGatingFunc::Sigmoid {
                    1
                } else {
                    0
                },
                normalize_w,
                weight_scale,
            )
        {
            for b in 0..batch_size {
                let row_ids = &gpu_ids[b * top_k..(b + 1) * top_k];
                let row_w = &gpu_weights[b * top_k..(b + 1) * top_k];
                let mut sel_last = Vec::with_capacity(top_k);
                for (&eid, &w) in row_ids.iter().zip(row_w.iter()) {
                    if let Some(bucket) = buckets.get_mut(eid as usize) {
                        bucket.push((b as u32, w));
                    }
                    if b + 1 == batch_size {
                        sel_last.push(SelectedExpert {
                            expert_id: eid,
                            weight: w,
                        });
                    }
                }
                if b + 1 == batch_size {
                    selected_last = sel_last;
                }
            }
        } else {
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
                        bucket.push((b as u32, sel.weight));
                    }
                }
                if b + 1 == batch_size {
                    selected_last = sel_list;
                }
            }
        }
        let unique_active_ids: Vec<u32> = buckets
            .iter()
            .enumerate()
            .filter_map(|(eid, list)| (!list.is_empty()).then_some(eid as u32))
            .collect();
        moe_store.hint_layer_routed_ext(
            layer_idx,
            &unique_active_ids,
            next_layer,
            next_next_layer,
        );

        let mut tok_ids: Vec<u32> = Vec::new();
        let mut weights_buf: Vec<f32> = Vec::new();
        for (eid, assigns) in buckets.iter().enumerate() {
            if assigns.is_empty() {
                continue;
            }
            tok_ids.clear();
            weights_buf.clear();
            for &(tid, w) in assigns {
                tok_ids.push(tid);
                weights_buf.push(w);
            }
            if engine.gpu_try_accumulate_packed_moe_expert_resident(
                layer_idx,
                eid as u32,
                batch_size,
                hidden_dim,
                Some(&tok_ids),
                &weights_buf,
            )? {
                hits += 1;
                continue;
            }
            let loaded_exp = moe_store.load_expert(layer_idx, eid as u32)?;
            if loaded_exp.cache_hit {
                hits += 1;
            } else {
                misses += 1;
            }
            let exp_w = resolve_expert_ffn_weights(index, loaded_exp.payload)?;
            let gate_w = exp_w.gate.ok_or(ComputeError::InvalidConfig(
                "GPU-resident MoE expert missing gate projection",
            ))?;
            if exp_w.gate_bias.is_some() || exp_w.up_bias.is_some() || exp_w.down_bias.is_some()
            {
                return Err(ComputeError::InvalidConfig(
                    "GPU-resident MoE does not support expert biases",
                ));
            }
            engine.gpu_accumulate_moe_expert_resident(
                batch_size,
                hidden_dim,
                to_exp_mat(gate_w),
                to_exp_mat(exp_w.up),
                to_exp_mat(exp_w.down),
                Some(&tok_ids),
                &weights_buf,
            )?;
        }
    }

    if let Some((Some(sg), su, sd)) = find_shared_expert_tensors(index, layer) {
        if batch_size == 1 {
            let weights = [shexp_scales.as_deref().map_or(1.0f32, |s| s[0])];
            engine.gpu_accumulate_moe_expert_resident(
                1,
                hidden_dim,
                to_mat(sg),
                to_mat(su),
                to_mat(sd),
                None,
                &weights,
            )?;
        } else {
            let tok_ids: Vec<u32> = (0..batch_size as u32).collect();
            let weights = shexp_scales
                .unwrap_or_else(|| vec![1.0f32; batch_size]);
            engine.gpu_accumulate_moe_expert_resident(
                batch_size,
                hidden_dim,
                to_mat(sg),
                to_mat(su),
                to_mat(sd),
                Some(&tok_ids),
                &weights,
            )?;
        }
    }

    engine.gpu_finish_moe_ffn_resident(batch_size, hidden_dim, None)?;
    let ffn_duration = t_ffn.elapsed();

    Ok(LayerForwardReport {
        layer_index: layer_idx,
        used_moe: true,
        selected_experts: selected_last,
        moe_cache_hits: hits,
        moe_cache_misses: misses,
        attn_duration,
        ffn_duration,
    })
}

/// Checks whether a dense Pre-Norm Transformer layer can execute via Megatron-LM Tensor Parallelism
/// across `engine.tensor_parallel_size() >= 2` GPUs (or CPU worker ranks).
pub fn can_use_tensor_parallel_layer(
    engine: &ComputeEngine,
    index: &GgufIndex,
    arch: &ModelArchMeta,
    layer: &LoadedLayer,
    ctx: &ForwardLayerContext<'_>,
) -> bool {
    let tp = engine.tensor_parallel_size();
    if tp < 2
        || ctx.loop_pass != 0
        || ctx.lora.is_some_and(|l| !l.is_empty())
        || is_mamba_or_nemotron_arch(arch)
        || is_deepseek_mla_layer(index, layer)
        || is_gated_delta_net_layer(index, arch, layer)
        || uses_nextgen_layer_path(index, arch, layer)
        || find_2d_tensor(index, layer, LayerTensorRole::FfnGateInp).is_some()
        || find_2d_tensor(index, layer, LayerTensorRole::AttnQkv).is_some()
    {
        return false;
    }
    let layer_idx = layer.layer_index;
    let Some(n_heads) = arch.head_count.filter(|&v| v > 0).map(|v| v as usize) else {
        return false;
    };
    let n_kv_heads = arch
        .layer_head_count_kv(layer_idx)
        .filter(|&v| v > 0)
        .unwrap_or(n_heads);
    let Some(head_dim) = arch.layer_head_dim(layer_idx) else {
        return false;
    };
    let (Some(wq), Some(wk), Some(wv), Some(wo), Some(w_gate), Some(w_up), Some(w_down)) = (
        find_2d_tensor(index, layer, LayerTensorRole::AttnQ),
        find_2d_tensor(index, layer, LayerTensorRole::AttnK),
        find_2d_tensor(index, layer, LayerTensorRole::AttnV),
        find_2d_tensor(index, layer, LayerTensorRole::AttnOutput),
        find_2d_tensor(index, layer, LayerTensorRole::FfnGate),
        find_2d_tensor(index, layer, LayerTensorRole::FfnUp),
        find_2d_tensor(index, layer, LayerTensorRole::FfnDown),
    ) else {
        return false;
    };
    if wq.n_rows != n_heads * head_dim
        || wk.n_rows != n_kv_heads * head_dim
        || wv.n_rows != n_kv_heads * head_dim
    {
        return false;
    }
    TpShardPlan::new(tp, n_heads, n_kv_heads, w_gate.n_rows).is_ok()
        && w_up.n_rows == w_gate.n_rows
        && can_tp_shard_quant(wo.ggml_type, wo.n_cols, tp)
        && can_tp_shard_quant(w_down.ggml_type, w_down.n_cols, tp)
}

/// Executes a dense Pre-Norm Transformer layer via Megatron-LM style Tensor Parallelism across
/// `engine.tensor_parallel_size()` GPUs (or CPU worker ranks) using Column-Parallel `Wq/Wk/Wv`
/// & `Wgate/Wup` and Row-Parallel `Wo/Wdown` + NCCL/host `AllReduce`.
#[allow(clippy::too_many_arguments)]
pub fn forward_layer_tensor_parallel(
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
    let tp_size = engine.tensor_parallel_size().max(2);
    let hidden_dim = arch
        .embedding_length
        .ok_or(ComputeError::InvalidConfig("ModelArchMeta missing embedding_length"))?
        as usize;
    if hidden_batch.len() != batch_size * hidden_dim {
        return Err(ComputeError::DimensionMismatch {
            context: "forward_layer_tensor_parallel hidden_batch",
            expected: batch_size * hidden_dim,
            actual: hidden_batch.len(),
        });
    }
    let layer_idx = layer.layer_index;
    let eps = arch.rms_norm_eps.unwrap_or(1e-5);
    let n_heads = arch
        .head_count
        .ok_or(ComputeError::InvalidConfig("ModelArchMeta missing head_count"))? as usize;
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
    let wo = find_2d_tensor(index, layer, LayerTensorRole::AttnOutput).ok_or(
        ComputeError::MissingTensor {
            layer_index: layer_idx,
            role: LayerTensorRole::AttnOutput,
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

    let ffn_dim = w_gate.n_rows;
    let plan = TpShardPlan::new(tp_size, n_heads, n_kv_heads, ffn_dim)?;
    let local_q_dim = q_dim / tp_size;

    // 1. Column-Parallel Q / K / V projections
    let q_shards = engine.tp_column_parallel_matmul(
        wq.bytes,
        wq.ggml_type,
        wq.n_rows,
        wq.n_cols,
        &scratch.normed,
        batch_size,
        tp_size,
    )?;
    scratch.q.resize(batch_size * q_dim, 0.0);
    for (rank, q_local) in q_shards.iter().enumerate() {
        for b in 0..batch_size {
            scratch.q[b * q_dim + rank * local_q_dim..b * q_dim + (rank + 1) * local_q_dim]
                .copy_from_slice(&q_local[b * local_q_dim..(b + 1) * local_q_dim]);
        }
    }

    scratch.k.resize(batch_size * kv_dim, 0.0);
    scratch.v.resize(batch_size * kv_dim, 0.0);
    if !plan.replicated_kv {
        let local_kv_dim = kv_dim / tp_size;
        let k_shards = engine.tp_column_parallel_matmul(
            wk.bytes,
            wk.ggml_type,
            wk.n_rows,
            wk.n_cols,
            &scratch.normed,
            batch_size,
            tp_size,
        )?;
        let v_shards = engine.tp_column_parallel_matmul(
            wv.bytes,
            wv.ggml_type,
            wv.n_rows,
            wv.n_cols,
            &scratch.normed,
            batch_size,
            tp_size,
        )?;
        for rank in 0..tp_size {
            for b in 0..batch_size {
                scratch.k
                    [b * kv_dim + rank * local_kv_dim..b * kv_dim + (rank + 1) * local_kv_dim]
                    .copy_from_slice(&k_shards[rank][b * local_kv_dim..(b + 1) * local_kv_dim]);
                scratch.v
                    [b * kv_dim + rank * local_kv_dim..b * kv_dim + (rank + 1) * local_kv_dim]
                    .copy_from_slice(&v_shards[rank][b * local_kv_dim..(b + 1) * local_kv_dim]);
            }
        }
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
        engine.matmul(
            wv.bytes,
            wv.ggml_type,
            wv.n_rows,
            wv.n_cols,
            &scratch.normed,
            batch_size,
            &mut scratch.v,
        )?;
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
    let kv_slot = ctx.kv_layer_override.unwrap_or(layer_idx as usize);
    for b in 0..batch_size {
        let pos = start_pos + b;
        let q_b = &mut scratch.q[b * q_dim..(b + 1) * q_dim];
        let k_b = &mut scratch.k[b * kv_dim..(b + 1) * kv_dim];
        let v_b = &mut scratch.v[b * kv_dim..(b + 1) * kv_dim];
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
        kv_cache.append(kv_slot, pos, k_b, v_b)?;
        engine.flash_attention_gqa_with_scale(
            kv_cache,
            kv_slot,
            pos,
            q_b,
            n_heads,
            arch.attn_logit_softcapping,
            arch.layer_sliding_window(layer_idx),
            arch.attn_scale,
            &mut scratch.attn_out[b * q_dim..(b + 1) * q_dim],
        )?;
    }

    // 2. Row-Parallel Wo + NCCL / host AllReduce sum across ranks
    let mut rank_attn: Vec<Vec<f32>> = vec![vec![0.0f32; batch_size * local_q_dim]; tp_size];
    for (rank, rank_buf) in rank_attn.iter_mut().enumerate().take(tp_size) {
        for b in 0..batch_size {
            rank_buf[b * local_q_dim..(b + 1) * local_q_dim].copy_from_slice(
                &scratch.attn_out[b * q_dim + rank * local_q_dim..b * q_dim + (rank + 1) * local_q_dim],
            );
        }
    }
    scratch.proj_out = engine.tp_row_parallel_matmul_allreduce(
        wo.bytes,
        wo.ggml_type,
        wo.n_rows,
        wo.n_cols,
        &rank_attn,
        batch_size,
        tp_size,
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

    // 3. Replicated Pre-FFN RMSNorm + Column-Parallel Gate/Up -> Activation -> Row-Parallel Down + AllReduce
    let ffn_start = Instant::now();
    let ffn_norm_w = ffn_norm_opt.or(attn_post_norm_opt).ok_or(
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

    let mut gate_shards = engine.tp_column_parallel_matmul(
        w_gate.bytes,
        w_gate.ggml_type,
        w_gate.n_rows,
        w_gate.n_cols,
        &scratch.normed,
        batch_size,
        tp_size,
    )?;
    let up_shards = engine.tp_column_parallel_matmul(
        w_up.bytes,
        w_up.ggml_type,
        w_up.n_rows,
        w_up.n_cols,
        &scratch.normed,
        batch_size,
        tp_size,
    )?;
    let local_ffn_dim = ffn_dim / tp_size;
    if let Some(bg) = find_1d_tensor(index, layer, LayerTensorRole::FfnGate, true) {
        dequantize_1d_into(bg, &mut scratch.tmp_1d)?;
        for (rank, gate_buf) in gate_shards.iter_mut().enumerate().take(tp_size) {
            let bias_slice = &scratch.tmp_1d[rank * local_ffn_dim..(rank + 1) * local_ffn_dim];
            for b in 0..batch_size {
                add_assign(
                    &mut gate_buf[b * local_ffn_dim..(b + 1) * local_ffn_dim],
                    bias_slice,
                )?;
            }
        }
    }
    let up_bias = if let Some(bu) = find_1d_tensor(index, layer, LayerTensorRole::FfnUp, true) {
        dequantize_1d_into(bu, &mut scratch.tmp_1d)?;
        Some(scratch.tmp_1d.clone())
    } else {
        None
    };

    let use_geglu = arch.uses_geglu();
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(tp_size);
        for (rank, (g_local, u_local)) in gate_shards.iter_mut().zip(up_shards.iter()).enumerate() {
            let ub = up_bias.as_deref();
            handles.push(s.spawn(move || -> Result<()> {
                if let Some(u_bias_all) = ub {
                    let b_slice = &u_bias_all[rank * local_ffn_dim..(rank + 1) * local_ffn_dim];
                    let mut u_buf = u_local.clone();
                    for b in 0..batch_size {
                        add_assign(
                            &mut u_buf[b * local_ffn_dim..(b + 1) * local_ffn_dim],
                            b_slice,
                        )?;
                    }
                    if use_geglu {
                        geglu_inplace(g_local, &u_buf)?;
                    } else {
                        swiglu_inplace(g_local, &u_buf)?;
                    }
                } else if use_geglu {
                    geglu_inplace(g_local, u_local)?;
                } else {
                    swiglu_inplace(g_local, u_local)?;
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().expect("TP activation worker panicked")?;
        }
        Ok::<(), ComputeError>(())
    })?;

    scratch.ffn_out = engine.tp_row_parallel_matmul_allreduce(
        w_down.bytes,
        w_down.ggml_type,
        w_down.n_rows,
        w_down.n_cols,
        &gate_shards,
        batch_size,
        tp_size,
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
