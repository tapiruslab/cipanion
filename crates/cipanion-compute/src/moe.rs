//! Mixture-of-Experts (MoE) top-K router and expert weight slice resolution.

use std::sync::OnceLock;

use cipanion_core::{GgmlType, GgufIndex};
use cipanion_io_streamer::{ExpertPayload, MoeExpertStore};

/// Returns the optional Colibri `CACHE_ROUTE` resident-expert logit tie-breaking bias
/// configured via `CIPANION_CACHE_ROUTE_BIAS` (clamped to `[0.0, 0.25]`, default `0.0`).
#[inline]
pub fn cache_route_bias() -> f32 {
    static BIAS: OnceLock<f32> = OnceLock::new();
    *BIAS.get_or_init(|| {
        std::env::var("CIPANION_CACHE_ROUTE_BIAS")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| v.clamp(0.0, 0.25))
            .unwrap_or(0.0)
    })
}

/// Applies soft resident-expert logit affinity (`bias`) so borderline router ties favor experts
/// already hot in DDR5/VRAM without overriding dominant non-resident experts.
#[inline]
pub fn apply_cache_route_affinity(
    router_logits: &mut [f32],
    resident_expert_ids: &[u32],
    bias: f32,
) {
    if !bias.is_finite() || bias <= 0.0 {
        return;
    }
    let clamped = bias.clamp(0.0, 0.25);
    for &eid in resident_expert_ids {
        if let Some(slot) = router_logits.get_mut(eid as usize) {
            *slot += clamped;
        }
    }
}

/// Returns the next two lookahead layer indices `(L+1, L+2)` bounded by `block_count`.
#[inline]
pub fn next_two_moe_layers(block_count: Option<u32>, layer_idx: u32) -> (Option<u32>, Option<u32>) {
    let next = block_count
        .filter(|&bc| layer_idx + 1 < bc)
        .map(|_| layer_idx + 1);
    let next_next = block_count
        .filter(|&bc| layer_idx + 2 < bc)
        .map(|_| layer_idx + 2);
    (next, next_next)
}

/// Applies Colibri `CACHE_ROUTE` affinity across `[batch_size, n_experts]` logits when
/// `CIPANION_CACHE_ROUTE_BIAS > 0.0`.
#[inline]
pub fn maybe_apply_cache_route_affinity(
    moe_store: &MoeExpertStore,
    layer_idx: u32,
    router_logits: &mut [f32],
    batch_size: usize,
    n_experts: usize,
) {
    let bias = cache_route_bias();
    if bias <= 0.0 || n_experts == 0 {
        return;
    }
    let resident = moe_store.resident_expert_ids_for_layer(layer_idx);
    if resident.is_empty() {
        return;
    }
    for b in 0..batch_size {
        let start = b * n_experts;
        let end = start + n_experts;
        if end <= router_logits.len() {
            apply_cache_route_affinity(&mut router_logits[start..end], &resident, bias);
        }
    }
}

use crate::error::{ComputeError, Result};
use crate::ops::{sigmoid, softmax_inplace};

/// Expert router activation/gating strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertGatingFunc {
    /// Standard Mixtral / Qwen / Gemma 4 softmax over all experts before top-K selection.
    Softmax,
    /// DeepSeek-V3 / Nemotron-H sigmoid over all experts before top-K selection.
    Sigmoid,
    /// OpenAI `gpt-oss`: select top-K raw logits first, then apply softmax across the top-K weights.
    SoftmaxWeight,
    /// Meta Llama 4: select top-K raw logits first, then apply sigmoid to the chosen weights.
    Llama4Sigmoid,
}

/// A single expert chosen by the MoE gating router with its normalized gating weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelectedExpert {
    pub expert_id: u32,
    pub weight: f32,
}

/// Computes softmax over `router_logits`, selects the `top_k` highest-scoring experts,
/// and optionally re-normalizes their weights to sum to `1.0`.
pub fn route_top_k(
    router_logits: &[f32],
    top_k: usize,
    normalize_weights: bool,
) -> Vec<SelectedExpert> {
    route_top_k_ex(
        router_logits,
        None,
        top_k,
        ExpertGatingFunc::Softmax,
        normalize_weights,
        1.0,
    )
}

/// Extended MoE router supporting Softmax, Sigmoid, Top-K Softmax (`gpt-oss`), Llama 4 Sigmoid,
/// DeepSeek-V3/Nemotron-H `exp_probs_b` selection bias, optional re-normalization, and scaling.
pub fn route_top_k_ex(
    router_logits: &[f32],
    exp_probs_bias: Option<&[f32]>,
    top_k: usize,
    gating: ExpertGatingFunc,
    normalize_weights: bool,
    weight_scale: f32,
) -> Vec<SelectedExpert> {
    if router_logits.is_empty() || top_k == 0 {
        return Vec::new();
    }

    let probs: Vec<f32> = match gating {
        ExpertGatingFunc::Softmax => {
            let mut p = router_logits.to_vec();
            softmax_inplace(&mut p);
            p
        }
        ExpertGatingFunc::Sigmoid => router_logits.iter().map(|&v| sigmoid(v)).collect(),
        ExpertGatingFunc::SoftmaxWeight | ExpertGatingFunc::Llama4Sigmoid => router_logits.to_vec(),
    };

    let mut ranked: Vec<(u32, f32, f32)> = probs
        .iter()
        .enumerate()
        .map(|(idx, &p)| {
            let bias = exp_probs_bias
                .and_then(|b| b.get(idx).copied())
                .unwrap_or(0.0);
            let sel_score = match gating {
                ExpertGatingFunc::Llama4Sigmoid => router_logits[idx] + bias,
                _ => p + bias,
            };
            (idx as u32, sel_score, p)
        })
        .collect();

    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(top_k.min(ranked.len()));

    let mut weights: Vec<f32> = match gating {
        ExpertGatingFunc::SoftmaxWeight => {
            let mut w: Vec<f32> = ranked.iter().map(|&(_, _, raw)| raw).collect();
            softmax_inplace(&mut w);
            w
        }
        ExpertGatingFunc::Llama4Sigmoid => ranked.iter().map(|&(_, _, raw)| sigmoid(raw)).collect(),
        ExpertGatingFunc::Softmax | ExpertGatingFunc::Sigmoid => {
            ranked.iter().map(|&(_, _, p)| p).collect()
        }
    };

    if normalize_weights {
        let sum: f32 = weights.iter().copied().sum();
        let denom = sum.max(6.1035156e-5);
        for w in &mut weights {
            *w /= denom;
        }
    }

    let scale = if weight_scale.is_finite() && weight_scale != 0.0 {
        weight_scale
    } else {
        1.0
    };

    ranked
        .into_iter()
        .zip(weights)
        .map(|((expert_id, _, _), w)| SelectedExpert {
            expert_id,
            weight: w * scale,
        })
        .collect()
}

/// Resolved matrix slice for one projection (`gate`, `up`, or `down`) of a single MoE expert.
#[derive(Debug, Clone, Copy)]
pub struct ExpertMatrixView<'a> {
    pub bytes: &'a [u8],
    pub ggml_type: GgmlType,
    pub n_rows: usize,
    pub n_cols: usize,
}

/// Resolved 1D bias slice for one projection of a single MoE expert (used by OpenAI `gpt-oss`).
#[derive(Debug, Clone, Copy)]
pub struct ExpertVectorView<'a> {
    pub bytes: &'a [u8],
    pub ggml_type: GgmlType,
    pub len: usize,
}

/// FFN weight and optional bias matrices (`gate`, `up`, `down`) for an active MoE expert.
///
/// `gate` is `None` for non-gated MoE architectures such as Nemotron-H (`RELU_SQR`).
#[derive(Debug, Clone, Copy)]
pub struct ExpertFfnWeights<'a> {
    pub gate: Option<ExpertMatrixView<'a>>,
    pub up: ExpertMatrixView<'a>,
    pub down: ExpertMatrixView<'a>,
    pub gate_bias: Option<ExpertVectorView<'a>>,
    pub up_bias: Option<ExpertVectorView<'a>>,
    pub down_bias: Option<ExpertVectorView<'a>>,
}

/// Extracts `(gate, up, down)` weight and optional bias views from a cached [`ExpertPayload`].
///
/// Supports stacked 3D tensors (`blk.{i}.ffn_*_exps.weight`), fused `ffn_gate_up_exps.weight`,
/// per-expert stacked bias tensors (`blk.{i}.ffn_*_exps.bias`), and indexed expert tensors.
pub fn resolve_expert_ffn_weights<'a>(
    index: &GgufIndex,
    payload: &'a ExpertPayload,
) -> Result<ExpertFfnWeights<'a>> {
    let mut gate = None;
    let mut up = None;
    let mut down = None;
    let mut gate_bias = None;
    let mut up_bias = None;
    let mut down_bias = None;

    for (idx, slice) in payload.slices().iter().enumerate() {
        let tensor = &index.tensors[slice.tensor_index];
        let bytes = payload.slice_bytes(idx).ok_or(ComputeError::InvalidConfig(
            "ExpertPayload slice bytes out of bounds",
        ))?;
        let shape = tensor.shape();

        if tensor.name.ends_with(".bias") {
            let len = shape.first().copied().unwrap_or(0) as usize;
            if len == 0 {
                continue;
            }
            if tensor.name.contains("ffn_gate_up") {
                let half_len = len / 2;
                let half_bytes = bytes.len() / 2;
                gate_bias = Some(ExpertVectorView {
                    bytes: &bytes[..half_bytes],
                    ggml_type: tensor.dtype,
                    len: half_len,
                });
                up_bias = Some(ExpertVectorView {
                    bytes: &bytes[half_bytes..],
                    ggml_type: tensor.dtype,
                    len: half_len,
                });
            } else {
                let vec_view = ExpertVectorView {
                    bytes,
                    ggml_type: tensor.dtype,
                    len,
                };
                if tensor.name.contains("ffn_gate") {
                    gate_bias = Some(vec_view);
                } else if tensor.name.contains("ffn_up") {
                    up_bias = Some(vec_view);
                } else if tensor.name.contains("ffn_down") {
                    down_bias = Some(vec_view);
                }
            }
            continue;
        }

        if shape.len() < 2 {
            return Err(ComputeError::InvalidConfig(
                "MoE expert weight tensor must have at least 2 dimensions",
            ));
        }

        if tensor.name.contains("ffn_gate_up") {
            let n_cols = shape[0] as usize;
            let total_rows = shape[1] as usize;
            let half_rows = total_rows / 2;
            let half_bytes = bytes.len() / 2;
            gate = Some(ExpertMatrixView {
                bytes: &bytes[..half_bytes],
                ggml_type: tensor.dtype,
                n_rows: half_rows,
                n_cols,
            });
            up = Some(ExpertMatrixView {
                bytes: &bytes[half_bytes..],
                ggml_type: tensor.dtype,
                n_rows: half_rows,
                n_cols,
            });
            continue;
        }

        let view = ExpertMatrixView {
            bytes,
            ggml_type: tensor.dtype,
            n_cols: shape[0] as usize,
            n_rows: shape[1] as usize,
        };

        if tensor.name.contains("ffn_gate") {
            gate = Some(view);
        } else if tensor.name.contains("ffn_up") {
            up = Some(view);
        } else if tensor.name.contains("ffn_down") {
            down = Some(view);
        }
    }

    let key = payload.key;
    Ok(ExpertFfnWeights {
        gate,
        up: up.ok_or(ComputeError::MissingExpertTensor {
            layer_index: key.layer_index,
            expert_id: key.expert_id,
            kind: "ffn_up",
        })?,
        down: down.ok_or(ComputeError::MissingExpertTensor {
            layer_index: key.layer_index,
            expert_id: key.expert_id,
            kind: "ffn_down",
        })?,
        gate_bias,
        up_bias,
        down_bias,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_route_affinity_breaks_borderline_ties_without_overriding_dominant() {
        // Expert 0 is slightly behind Expert 1 by 0.03 (borderline tie), while Expert 2 is clearly dominant.
        let mut logits = vec![1.00f32, 1.03, 2.50, 0.20];
        // Resident experts in RAM/VRAM: [0, 3]
        apply_cache_route_affinity(&mut logits, &[0, 3], 0.05);

        let selected = route_top_k(&logits, 2, true);
        let ids: Vec<u32> = selected.iter().map(|s| s.expert_id).collect();
        // Dominant Expert 2 stays #1, while resident Expert 0 beats borderline non-resident Expert 1;
        // Expert 3 (resident but low score 0.25) never overrides dominant candidates.
        assert_eq!(ids, vec![2, 0]);
    }
}
