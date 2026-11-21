use cipanion_core::{GgufIndex, LayerOffsetMap, LayerTensorRole};

use crate::error::{Result, StreamError};

/// Storage convention used for MoE expert weights inside a GGUF file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertLayoutKind {
    /// Stacked 3D tensor (`blk.{i}.ffn_gate_exps.weight` with outer dim `n_experts`).
    Stacked3D,
    /// Per-expert indexed tensor (`blk.{i}.ffn_gate.{e}.weight`).
    Indexed,
}

/// Exact disk byte range for one tensor belonging to a single MoE expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertTensorSlice {
    pub tensor_index: usize,
    pub role: LayerTensorRole,
    pub shard_index: u16,
    pub file_offset: u64,
    pub byte_len: u64,
    pub kind: ExpertLayoutKind,
}

/// Complete disk read plan for a single `(layer_index, expert_id)` pair.
#[derive(Debug, Clone)]
pub struct ExpertReadPlan {
    pub layer_index: u32,
    pub expert_id: u32,
    pub slices: Vec<ExpertTensorSlice>,
    pub total_bytes: u64,
}

/// Resolves the exact byte slices on disk belonging ONLY to `expert_id` in `layer`.
///
/// Supports both modern stacked 3D GGUF expert tensors (`ffn_*_exps`) and legacy per-expert
/// indexed tensors (`ffn_gate.0`, `ffn_up.0`, `ffn_down.0`), avoiding reading inactive experts.
pub fn resolve_expert_slices(
    index: &GgufIndex,
    layer: &LayerOffsetMap,
    expert_id: u32,
    declared_expert_count: Option<u32>,
) -> Result<ExpertReadPlan> {
    if !layer.has_moe_experts() {
        return Err(StreamError::NoExpertsInLayer {
            layer_index: layer.layer_index,
        });
    }

    if let Some(count) = declared_expert_count
        && expert_id >= count
    {
        return Err(StreamError::ExpertOutOfRange {
            layer_index: layer.layer_index,
            expert_id,
            expert_count: count,
        });
    }

    let mut slices = Vec::new();
    let mut total_bytes = 0u64;
    let mut inferred_max_indexed_id: Option<u32> = None;

    for r in &layer.tensors {
        if !r.role.is_moe_expert() {
            continue;
        }
        let tensor = &index.tensors[r.tensor_index];

        if let Some(parsed_id) = parse_indexed_expert_id(&tensor.name) {
            inferred_max_indexed_id = Some(
                inferred_max_indexed_id.map_or(parsed_id, |prev| prev.max(parsed_id)),
            );
            if parsed_id == expert_id {
                slices.push(ExpertTensorSlice {
                    tensor_index: r.tensor_index,
                    role: r.role,
                    shard_index: tensor.shard_index,
                    file_offset: tensor.abs_offset,
                    byte_len: tensor.byte_size,
                    kind: ExpertLayoutKind::Indexed,
                });
                total_bytes = total_bytes.saturating_add(tensor.byte_size);
            }
            continue;
        }

        // Stacked expert tensor (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`).
        // In GGML column-major order, the outermost dimension `shape[n_dims - 1]` is `n_experts`.
        let shape = tensor.shape();
        if shape.len() < 2 {
            return Err(StreamError::InvalidExpertTensorLayout {
                tensor: tensor.name.clone(),
                reason: "stacked expert tensor must have at least 2 dimensions",
            });
        }
        let n_experts_u64 = shape[shape.len() - 1];
        if n_experts_u64 == 0 {
            return Err(StreamError::InvalidExpertTensorLayout {
                tensor: tensor.name.clone(),
                reason: "outer expert dimension is zero",
            });
        }
        let n_experts = u32::try_from(n_experts_u64).map_err(|_| {
            StreamError::InvalidExpertTensorLayout {
                tensor: tensor.name.clone(),
                reason: "expert count exceeds u32",
            }
        })?;
        if expert_id >= n_experts {
            return Err(StreamError::ExpertOutOfRange {
                layer_index: layer.layer_index,
                expert_id,
                expert_count: n_experts,
            });
        }
        if tensor.byte_size % n_experts_u64 != 0 {
            return Err(StreamError::InvalidExpertTensorLayout {
                tensor: tensor.name.clone(),
                reason: "stacked expert tensor byte_size is not evenly divisible by n_experts",
            });
        }

        let slice_bytes = tensor.byte_size / n_experts_u64;
        let file_offset = tensor
            .abs_offset
            .saturating_add((expert_id as u64).saturating_mul(slice_bytes));

        slices.push(ExpertTensorSlice {
            tensor_index: r.tensor_index,
            role: r.role,
            shard_index: tensor.shard_index,
            file_offset,
            byte_len: slice_bytes,
            kind: ExpertLayoutKind::Stacked3D,
        });
        total_bytes = total_bytes.saturating_add(slice_bytes);
    }

    if slices.is_empty() {
        let count = declared_expert_count
            .or_else(|| inferred_max_indexed_id.map(|m| m + 1))
            .unwrap_or(0);
        return Err(StreamError::ExpertOutOfRange {
            layer_index: layer.layer_index,
            expert_id,
            expert_count: count,
        });
    }

    slices.sort_by_key(|s| (s.shard_index, s.file_offset));

    Ok(ExpertReadPlan {
        layer_index: layer.layer_index,
        expert_id,
        slices,
        total_bytes,
    })
}

fn parse_indexed_expert_id(tensor_name: &str) -> Option<u32> {
    // Matches `blk.{layer}.ffn_{gate|up|down}.{expert_id}[.weight|.bias]`
    let rest = tensor_name.strip_prefix("blk.")?;
    let (_, suffix) = rest.split_once('.')?;
    let stem = suffix
        .strip_suffix(".weight")
        .or_else(|| suffix.strip_suffix(".bias"))
        .unwrap_or(suffix);
    let (prefix, id_str) = stem.split_once('.')?;
    if !matches!(prefix, "ffn_gate" | "ffn_up" | "ffn_down") {
        return None;
    }
    id_str.parse::<u32>().ok()
}
