//! Mixture-of-Experts (MoE) top-K router and expert weight slice resolution.

use cipanion_core::{GgmlType, GgufIndex};
use cipanion_io_streamer::ExpertPayload;

use crate::error::{ComputeError, Result};
use crate::ops::softmax_inplace;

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
    if router_logits.is_empty() || top_k == 0 {
        return Vec::new();
    }

    let mut probs = router_logits.to_vec();
    softmax_inplace(&mut probs);

    let mut ranked: Vec<(u32, f32)> = probs
        .into_iter()
        .enumerate()
        .map(|(idx, p)| (idx as u32, p))
        .collect();

    // Sort descending by probability; break ties deterministically by lower expert_id.
    ranked.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.0.cmp(&b.0))
    });

    let k = top_k.min(ranked.len());
    ranked.truncate(k);

    let weight_sum: f32 = if normalize_weights {
        ranked.iter().map(|&(_, w)| w).sum()
    } else {
        1.0
    };

    let inv_sum = if normalize_weights && weight_sum > 0.0 {
        1.0 / weight_sum
    } else {
        1.0
    };

    ranked
        .into_iter()
        .map(|(expert_id, w)| SelectedExpert {
            expert_id,
            weight: w * inv_sum,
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

/// The three SwiGLU FFN weight matrices (`gate`, `up`, `down`) for an active MoE expert.
#[derive(Debug, Clone, Copy)]
pub struct ExpertFfnWeights<'a> {
    pub gate: ExpertMatrixView<'a>,
    pub up: ExpertMatrixView<'a>,
    pub down: ExpertMatrixView<'a>,
}

/// Extracts `(gate, up, down)` weight views from a cached [`ExpertPayload`].
///
/// Works identically for both stacked 3D tensors (`blk.{i}.ffn_*_exps.weight`) and
/// legacy per-expert indexed tensors (`blk.{i}.ffn_*.{e}.weight`).
pub fn resolve_expert_ffn_weights<'a>(
    index: &GgufIndex,
    payload: &'a ExpertPayload,
) -> Result<ExpertFfnWeights<'a>> {
    let mut gate = None;
    let mut up = None;
    let mut down = None;

    for (idx, slice) in payload.slices().iter().enumerate() {
        let tensor = &index.tensors[slice.tensor_index];
        if tensor.name.ends_with(".bias") {
            continue;
        }
        let shape = tensor.shape();
        if shape.len() < 2 {
            return Err(ComputeError::InvalidConfig(
                "MoE expert weight tensor must have at least 2 dimensions",
            ));
        }
        let bytes = payload.slice_bytes(idx).ok_or(ComputeError::InvalidConfig(
            "ExpertPayload slice bytes out of bounds",
        ))?;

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
        gate: gate.ok_or(ComputeError::MissingExpertTensor {
            layer_index: key.layer_index,
            expert_id: key.expert_id,
            kind: "ffn_gate",
        })?,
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
    })
}
