use std::collections::BTreeMap;

use crate::gguf::{GgufIndex, TensorInfo};

/// High-level Transformer hyperparameters extracted from GGUF metadata.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ModelArchMeta {
    pub architecture: String,
    pub model_name: Option<String>,
    pub block_count: Option<u32>,
    pub context_length: Option<u32>,
    pub embedding_length: Option<u32>,
    pub head_count: Option<u32>,
    pub head_count_kv: Option<u32>,
    /// Explicit per-head dimension (`{arch}.attention.key_length`, used when `n_heads * head_dim != embedding_length`, e.g., Gemma 2/3 & Qwen3).
    pub head_dim_override: Option<u32>,
    pub feed_forward_length: Option<u32>,
    pub expert_count: Option<u32>,
    pub expert_used_count: Option<u32>,
    pub rope_freq_base: Option<f32>,
    /// Local sliding-window RoPE base frequency (`{arch}.rope.local_freq_base` in Gemma 3).
    pub rope_freq_base_local: Option<f32>,
    /// Sliding window global-attention layer stride (`{arch}.attention.sliding_window_pattern`, default 6 for Gemma 3).
    pub sliding_window_pattern: Option<u32>,
    /// Sliding window span (`{arch}.attention.sliding_window`) for local-attention layers.
    pub sliding_window: Option<u32>,
    pub rope_dimension_count: Option<u32>,
    pub rope_freq_scale: Option<f32>,
    /// RoPE scaling strategy (`{arch}.rope.scaling.type`, e.g., `"linear"`, `"yarn"`).
    pub rope_scaling_type: Option<String>,
    /// Original training context length for YaRN (`{arch}.rope.scaling.original_context_length`).
    pub rope_orig_ctx_len: Option<u32>,
    /// YaRN extrapolation mix factor (`{arch}.rope.scaling.ext_factor`, default 1.0 for YaRN).
    pub rope_yarn_ext_factor: Option<f32>,
    /// YaRN attention magnitude scale (`{arch}.rope.scaling.attn_factor`, default 1.0).
    pub rope_yarn_attn_factor: Option<f32>,
    /// YaRN high-frequency beta parameter (`{arch}.rope.scaling.beta_fast`, default 32.0).
    pub rope_yarn_beta_fast: Option<f32>,
    /// YaRN low-frequency beta parameter (`{arch}.rope.scaling.beta_slow`, default 1.0).
    pub rope_yarn_beta_slow: Option<f32>,
    /// Custom query attention scale override (`{arch}.attention.scale`, e.g., Gemma-2 27B).
    pub attn_scale: Option<f32>,
    pub rms_norm_eps: Option<f32>,
    pub attn_logit_softcapping: Option<f32>,
    pub final_logit_softcapping: Option<f32>,
}

impl ModelArchMeta {
    pub fn from_gguf(gguf: &GgufIndex) -> Self {
        let arch = gguf
            .get_str("general.architecture")
            .unwrap_or("unknown")
            .to_owned();
        let model_name = gguf.get_str("general.name").map(str::to_owned);

        let key = |suffix: &str| format!("{arch}.{suffix}");
        let rope_freq_scale = gguf
            .get_f32(&key("rope.scaling.factor"))
            .or_else(|| gguf.get_f32(&key("rope.scale_linear")));

        Self {
            block_count: gguf.get_u32(&key("block_count")),
            context_length: gguf.get_u32(&key("context_length")),
            embedding_length: gguf.get_u32(&key("embedding_length")),
            head_count: gguf.get_u32(&key("attention.head_count")),
            head_count_kv: gguf.get_u32(&key("attention.head_count_kv")),
            head_dim_override: gguf.get_u32(&key("attention.key_length")),
            feed_forward_length: gguf.get_u32(&key("feed_forward_length")),
            expert_count: gguf.get_u32(&key("expert_count")),
            expert_used_count: gguf.get_u32(&key("expert_used_count")),
            rope_freq_base: gguf.get_f32(&key("rope.freq_base")),
            rope_freq_base_local: gguf.get_f32(&key("rope.local_freq_base")),
            sliding_window_pattern: gguf.get_u32(&key("attention.sliding_window_pattern")),
            sliding_window: gguf.get_u32(&key("attention.sliding_window")),
            rope_dimension_count: gguf.get_u32(&key("rope.dimension_count")),
            rope_freq_scale,
            rope_scaling_type: gguf.get_str(&key("rope.scaling.type")).map(str::to_owned),
            rope_orig_ctx_len: gguf.get_u32(&key("rope.scaling.original_context_length")),
            rope_yarn_ext_factor: gguf.get_f32(&key("rope.scaling.ext_factor")),
            rope_yarn_attn_factor: gguf.get_f32(&key("rope.scaling.attn_factor")),
            rope_yarn_beta_fast: gguf.get_f32(&key("rope.scaling.beta_fast")),
            rope_yarn_beta_slow: gguf.get_f32(&key("rope.scaling.beta_slow")),
            attn_scale: gguf.get_f32(&key("attention.scale")),
            rms_norm_eps: gguf.get_f32(&key("attention.layer_norm_rms_epsilon")),
            attn_logit_softcapping: gguf.get_f32(&key("attention.logit_softcapping")),
            final_logit_softcapping: gguf.get_f32(&key("final_logit_softcapping")),
            architecture: arch,
            model_name,
        }
    }

    #[inline]
    pub fn is_moe(&self) -> bool {
        self.expert_count.is_some_and(|n| n > 1)
    }

    /// Returns explicit `{arch}.attention.scale` when valid, or `1.0 / sqrt(head_dim)`.
    #[inline]
    pub fn effective_attn_scale(&self, head_dim: usize) -> f32 {
        match self.attn_scale {
            Some(s) if s.is_finite() && s > 0.0 => s,
            _ => 1.0 / (head_dim.max(1) as f32).sqrt(),
        }
    }

    /// Returns `true` when `{arch}.rope.scaling.type` selects YaRN NTK-by-parts scaling.
    #[inline]
    pub fn has_yarn_rope(&self) -> bool {
        self.rope_scaling_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("yarn"))
    }

    /// Returns the effective attention `head_dim`, honoring explicit `{arch}.attention.key_length`
    /// when `n_heads * head_dim != embedding_length` (Gemma 2/3, Qwen3).
    #[inline]
    pub fn effective_head_dim(&self) -> Option<usize> {
        if let Some(kd) = self.head_dim_override
            && kd > 0
        {
            return Some(kd as usize);
        }
        let embd = self.embedding_length? as usize;
        let heads = self.head_count? as usize;
        if heads == 0 || embd % heads != 0 {
            return None;
        }
        Some(embd / heads)
    }

    /// Returns `true` for architectures using GeGLU (`gelu_tanh(gate) * up`) instead of SwiGLU.
    #[inline]
    pub fn uses_geglu(&self) -> bool {
        matches!(
            self.architecture.as_str(),
            "gemma" | "gemma2" | "gemma3" | "gemma-embedding"
        )
    }

    /// Returns `true` for architectures that scale token embeddings by `sqrt(embedding_length)`.
    #[inline]
    pub fn scales_embeddings(&self) -> bool {
        matches!(
            self.architecture.as_str(),
            "gemma" | "gemma2" | "gemma3" | "gemma-embedding"
        )
    }

    /// Returns the RoPE base frequency for `layer_idx`, supporting Gemma 3 alternating local/global layers.
    #[inline]
    pub fn layer_rope_freq_base(&self, layer_idx: u32) -> f32 {
        let global_base = self.rope_freq_base.unwrap_or(10_000.0);
        if self.architecture == "gemma3" {
            let pattern = self.sliding_window_pattern.unwrap_or(6).max(1);
            let is_global = (layer_idx + 1) % pattern == 0;
            if is_global {
                global_base
            } else {
                self.rope_freq_base_local.unwrap_or(10_000.0)
            }
        } else {
            global_base
        }
    }

    /// Returns the causal attention sliding window for `layer_idx` (`None` = full global attention).
    ///
    /// - `gemma3`: every `sliding_window_pattern`-th layer (1-based, default 6: layers 5, 11, 17, …)
    ///   uses full global attention; all other layers attend within `sliding_window`.
    /// - `gemma2`: alternating local (even) / global (odd) layers.
    #[inline]
    pub fn layer_sliding_window(&self, layer_idx: u32) -> Option<usize> {
        let sw = self.sliding_window.filter(|&w| w > 0)? as usize;
        if self.architecture == "gemma3" {
            let pattern = self.sliding_window_pattern.unwrap_or(6).max(1);
            let is_global = (layer_idx + 1) % pattern == 0;
            if is_global { None } else { Some(sw) }
        } else if self.architecture == "gemma2" {
            if layer_idx % 2 == 0 {
                Some(sw)
            } else {
                None
            }
        } else {
            Some(sw)
        }
    }
}

/// Semantic role of a tensor within a Transformer block (`blk.{i}.*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerTensorRole {
    AttnNorm,
    AttnQ,
    AttnK,
    AttnV,
    AttnQkv,
    /// Per-head or full-projection Query RMSNorm (`attn_q_norm` in Qwen3 / Gemma-3 / Cohere).
    AttnQNorm,
    /// Per-head or full-projection Key RMSNorm (`attn_k_norm` in Qwen3 / Gemma-3 / Cohere).
    AttnKNorm,
    AttnOutput,
    /// Optional Post-Attention RMSNorm (`attn_post_norm` in Gemma-2).
    AttnPostNorm,
    FfnNorm,
    /// Optional Post-FFN RMSNorm (`ffn_post_norm` / `post_ffw_norm` in Gemma-2).
    FfnPostNorm,
    FfnGate,
    FfnUp,
    FfnDown,
    /// MoE router gating projection (`ffn_gate_inp`).
    FfnGateInp,
    /// Stacked or indexed MoE expert weights (`ffn_*_exps` or `ffn_*.{expert}`).
    FfnExpert,
    /// Shared MoE expert weights (`ffn_*_shexp`).
    FfnSharedExpert,
    Other,
}

impl LayerTensorRole {
    pub fn classify(suffix: &str) -> Self {
        let stem = suffix
            .strip_suffix(".weight")
            .or_else(|| suffix.strip_suffix(".bias"))
            .unwrap_or(suffix);

        match stem {
            "attn_norm" => Self::AttnNorm,
            "attn_q" => Self::AttnQ,
            "attn_k" => Self::AttnK,
            "attn_v" => Self::AttnV,
            "attn_qkv" => Self::AttnQkv,
            "attn_q_norm" => Self::AttnQNorm,
            "attn_k_norm" => Self::AttnKNorm,
            "attn_output" => Self::AttnOutput,
            "attn_post_norm" | "post_attention_norm" => Self::AttnPostNorm,
            "ffn_norm" => Self::FfnNorm,
            "ffn_post_norm" | "post_ffw_norm" => Self::FfnPostNorm,
            "ffn_gate" => Self::FfnGate,
            "ffn_up" => Self::FfnUp,
            "ffn_down" => Self::FfnDown,
            "ffn_gate_inp" => Self::FfnGateInp,
            s if s.contains("_shexp") => Self::FfnSharedExpert,
            s if s.contains("_exps") || is_indexed_expert_stem(s) => Self::FfnExpert,
            _ => Self::Other,
        }
    }

    #[inline]
    pub const fn is_moe_expert(self) -> bool {
        matches!(self, Self::FfnExpert)
    }
}

fn is_indexed_expert_stem(stem: &str) -> bool {
    // Matches patterns like `ffn_gate.0`, `ffn_up.15`, `ffn_down.3`.
    if let Some((prefix, rest)) = stem.split_once('.') {
        matches!(prefix, "ffn_gate" | "ffn_up" | "ffn_down")
            && !rest.is_empty()
            && rest.bytes().all(|b| b.is_ascii_digit())
    } else {
        false
    }
}

/// Reference to a single tensor within [`GgufIndex::tensors`] plus its classified role.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerTensorRef {
    pub tensor_index: usize,
    pub role: LayerTensorRole,
}

/// SSD byte-offset map for a single Transformer layer (`blk.{layer_index}.*`).
#[derive(Debug, Clone)]
pub struct LayerOffsetMap {
    pub layer_index: u32,
    pub tensors: Vec<LayerTensorRef>,
    /// Earliest absolute file byte offset among all tensors in this layer.
    pub min_abs_offset: u64,
    /// Latest exclusive ending byte offset among all tensors in this layer.
    pub max_end_offset: u64,
    /// Exact sum of tensor byte sizes in this layer (without alignment gaps).
    pub exact_bytes: u64,
    /// `max_end_offset - min_abs_offset` (contiguous prefetch span on SSD).
    pub contiguous_span_bytes: u64,
    /// Bytes belonging to attention, norms, and MoE router (resident tier in MoE mode).
    pub non_expert_bytes: u64,
    /// Bytes belonging to MoE expert weights (streamed/LRU-cached in MoE mode).
    pub moe_expert_bytes: u64,
}

impl LayerOffsetMap {
    #[inline]
    pub fn has_moe_experts(&self) -> bool {
        self.moe_expert_bytes > 0
    }
}

/// Full layer-by-layer SSD layout derived from a [`GgufIndex`] without loading weights.
#[derive(Debug, Clone)]
pub struct ModelLayout {
    pub arch: ModelArchMeta,
    /// Non-layer tensor indices (`token_embd.weight`, `output_norm.weight`, `output.weight`, etc.).
    pub global_tensor_indices: Vec<usize>,
    pub layers: Vec<LayerOffsetMap>,
    pub total_weight_bytes: u64,
    pub max_layer_bytes: u64,
    pub avg_layer_bytes: u64,
}

impl ModelLayout {
    /// Groups all tensors in `gguf` into global tensors and per-layer SSD offset maps.
    pub fn from_gguf(gguf: &GgufIndex) -> Self {
        let arch = ModelArchMeta::from_gguf(gguf);
        let mut global_tensor_indices = Vec::new();
        let mut per_layer: BTreeMap<u32, Vec<LayerTensorRef>> = BTreeMap::new();

        for (idx, tensor) in gguf.tensors.iter().enumerate() {
            if let Some((layer_idx, suffix)) = parse_block_tensor_name(&tensor.name) {
                let role = LayerTensorRole::classify(suffix);
                per_layer.entry(layer_idx).or_default().push(LayerTensorRef {
                    tensor_index: idx,
                    role,
                });
            } else {
                global_tensor_indices.push(idx);
            }
        }

        let mut layers = Vec::with_capacity(per_layer.len());
        let mut max_layer_bytes = 0u64;
        let mut sum_layer_bytes = 0u64;

        for (layer_index, mut refs) in per_layer {
            // Sort tensors within a layer by SSD offset for sequential disk prefetching.
            refs.sort_by_key(|r| gguf.tensors[r.tensor_index].abs_offset);

            let mut min_abs_offset = u64::MAX;
            let mut max_end_offset = 0u64;
            let mut exact_bytes = 0u64;
            let mut non_expert_bytes = 0u64;
            let mut moe_expert_bytes = 0u64;

            for r in &refs {
                let t: &TensorInfo = &gguf.tensors[r.tensor_index];
                min_abs_offset = min_abs_offset.min(t.abs_offset);
                max_end_offset = max_end_offset.max(t.abs_end_offset());
                exact_bytes = exact_bytes.saturating_add(t.byte_size);
                if r.role.is_moe_expert() {
                    moe_expert_bytes = moe_expert_bytes.saturating_add(t.byte_size);
                } else {
                    non_expert_bytes = non_expert_bytes.saturating_add(t.byte_size);
                }
            }

            if min_abs_offset == u64::MAX {
                min_abs_offset = 0;
            }
            let contiguous_span_bytes = max_end_offset.saturating_sub(min_abs_offset);

            max_layer_bytes = max_layer_bytes.max(exact_bytes);
            sum_layer_bytes = sum_layer_bytes.saturating_add(exact_bytes);

            layers.push(LayerOffsetMap {
                layer_index,
                tensors: refs,
                min_abs_offset,
                max_end_offset,
                exact_bytes,
                contiguous_span_bytes,
                non_expert_bytes,
                moe_expert_bytes,
            });
        }

        let avg_layer_bytes = if layers.is_empty() {
            0
        } else {
            sum_layer_bytes / layers.len() as u64
        };

        Self {
            arch,
            global_tensor_indices,
            layers,
            total_weight_bytes: gguf.total_tensor_bytes(),
            max_layer_bytes,
            avg_layer_bytes,
        }
    }
}

fn parse_block_tensor_name(name: &str) -> Option<(u32, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (idx_str, suffix) = rest.split_once('.')?;
    let layer_idx = idx_str.parse::<u32>().ok()?;
    Some((layer_idx, suffix))
}
