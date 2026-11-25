//! Mixture-of-Experts (MoE) top-K router and expert weight slice resolution.

use cipanion_core::{GgmlType, GgufIndex};
use cipanion_io_streamer::ExpertPayload;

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
