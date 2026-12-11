use std::collections::BTreeMap;

use crate::gguf::{GgufIndex, TensorInfo};

/// High-level Transformer & Hybrid SSM hyperparameters extracted from GGUF metadata.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ModelArchMeta {
    pub architecture: String,
    pub model_name: Option<String>,
    pub block_count: Option<u32>,
    pub context_length: Option<u32>,
    pub embedding_length: Option<u32>,
    pub head_count: Option<u32>,
    pub head_count_kv: Option<u32>,
    /// Per-layer KV head count (`{arch}.attention.head_count_kv` when stored as an array, e.g. Gemma 4 / EmbeddingGemma 2 / Nemotron-H).
    pub head_count_kv_by_layer: Vec<u32>,
    /// Explicit per-head dimension (`{arch}.attention.key_length`, used when `n_heads * head_dim != embedding_length`, e.g., Gemma 2/3/4 & Qwen3).
    pub head_dim_override: Option<u32>,
    /// Explicit per-head value dimension (`{arch}.attention.value_length`).
    pub value_dim_override: Option<u32>,
    /// Per-head key dimension on sliding-window layers (`{arch}.attention.key_length_swa` in Gemma 4 / EmbeddingGemma 2).
    pub head_dim_swa: Option<u32>,
    /// Per-head value dimension on sliding-window layers (`{arch}.attention.value_length_swa` in Gemma 4 / EmbeddingGemma 2).
    pub value_dim_swa: Option<u32>,
    pub feed_forward_length: Option<u32>,
    /// Per-layer feed-forward length array when `{arch}.feed_forward_length` is stored per block (e.g. Gemma 4 / Nemotron-H).
    pub feed_forward_length_by_layer: Vec<u32>,
    pub expert_feed_forward_length: Option<u32>,
    pub expert_shared_feed_forward_length: Option<u32>,
    pub expert_count: Option<u32>,
    pub expert_used_count: Option<u32>,
    pub expert_shared_count: Option<u32>,
    pub expert_weights_scale: Option<f32>,
    pub expert_weights_norm: Option<bool>,
    pub expert_gating_func: Option<u32>,
    pub interleave_moe_layer_step: Option<u32>,
    pub leading_dense_block_count: Option<u32>,
    pub moe_latent_size: Option<u32>,
    pub rope_freq_base: Option<f32>,
    /// Local sliding-window RoPE base frequency (`{arch}.rope.local_freq_base` or `{arch}.rope.freq_base_swa` in Gemma 3/4 & gpt-oss).
    pub rope_freq_base_local: Option<f32>,
    /// Sliding window global-attention layer stride (`{arch}.attention.sliding_window_pattern` when scalar u32, default 6 for Gemma 3).
    pub sliding_window_pattern: Option<u32>,
    /// Per-layer sliding-window boolean pattern (`{arch}.attention.sliding_window_pattern` when bool array in Gemma 4 / EmbeddingGemma 2).
    pub sliding_window_by_layer: Vec<bool>,
    /// Sliding window span (`{arch}.attention.sliding_window`) for local-attention layers.
    pub sliding_window: Option<u32>,
    /// Number of trailing layers that reuse earlier layers' KV-caches (`{arch}.attention.shared_kv_layers` in Gemma 4).
    pub shared_kv_layers: Option<u32>,
    pub rope_dimension_count: Option<u32>,
    /// RoPE dimension count on sliding-window layers (`{arch}.rope.dimension_count_swa` in Gemma 4 / EmbeddingGemma 2).
    pub rope_dimension_count_swa: Option<u32>,
    pub rope_freq_scale: Option<f32>,
    /// RoPE scaling strategy (`{arch}.rope.scaling.type`, e.g., `"linear"`, `"yarn"`).
    pub rope_scaling_type: Option<String>,
    /// Original training context length for YaRN (`{arch}.rope.scaling.original_context_length`).
    pub rope_orig_ctx_len: Option<u32>,
    /// YaRN extrapolation mix factor (`{arch}.rope.scaling.ext_factor` or `yarn_ext_factor`, default 1.0 for YaRN).
    pub rope_yarn_ext_factor: Option<f32>,
    /// YaRN attention magnitude scale (`{arch}.rope.scaling.attn_factor` or `yarn_attn_factor`, default 1.0).
    pub rope_yarn_attn_factor: Option<f32>,
    /// YaRN log multiplier (`{arch}.rope.scaling.yarn_log_multiplier` in DeepSeek-V2/V3/R1).
    pub rope_yarn_log_mul: Option<f32>,
    /// YaRN high-frequency beta parameter (`{arch}.rope.scaling.beta_fast`, default 32.0).
    pub rope_yarn_beta_fast: Option<f32>,
    /// YaRN low-frequency beta parameter (`{arch}.rope.scaling.beta_slow`, default 1.0).
    pub rope_yarn_beta_slow: Option<f32>,
    /// Custom query attention scale override (`{arch}.attention.scale`, e.g., Gemma-2 27B).
    pub attn_scale: Option<f32>,
    pub attn_temp_scale: Option<f32>,
    pub attn_temp_length: Option<u32>,
    pub rms_norm_eps: Option<f32>,
    pub layer_norm_eps: Option<f32>,
    pub attn_logit_softcapping: Option<f32>,
    pub final_logit_softcapping: Option<f32>,
    /// Gemma 4 / EmbeddingGemma 2 Per-Layer Embedding input width (`{arch}.embedding_length_per_layer_input`).
    pub embedding_length_per_layer: Option<u32>,
    /// Final projected embedding dimension (`{arch}.embedding_length_out`, e.g. 768 in EmbeddingGemma 2).
    pub embedding_length_out: Option<u32>,
    /// SentenceTransformers dense projection dimensions (`{arch}.dense_2_feat_out`, `{arch}.dense_3_feat_out` in EmbeddingGemma).
    pub dense_2_feat_out: Option<u32>,
    pub dense_3_feat_out: Option<u32>,
    /// Explicit causal attention flag (`{arch}.attention.causal`, `false` for bidirectional embedding models).
    pub causal_attn: Option<bool>,
    /// Embedding pooling strategy (`{arch}.pooling_type`: `1` = Mean, `2` = CLS, `3` = Last).
    pub pooling_type: Option<u32>,
    /// DeepSeek MLA Query LoRA rank (`{arch}.attention.q_lora_rank`).
    pub q_lora_rank: Option<u32>,
    /// DeepSeek MLA KV LoRA rank (`{arch}.attention.kv_lora_rank`).
    pub kv_lora_rank: Option<u32>,
    /// DeepSeek MLA decompressed key head length (`{arch}.attention.key_length_mla`).
    pub key_length_mla: Option<u32>,
    /// DeepSeek MLA decompressed value head length (`{arch}.attention.value_length_mla`).
    pub value_length_mla: Option<u32>,
    /// Hybrid SSM / Gated DeltaNet conv1d kernel size (`{arch}.ssm.conv_kernel`).
    pub ssm_conv_kernel: Option<u32>,
    /// Hybrid SSM / Gated DeltaNet inner state width (`{arch}.ssm.inner_size`).
    pub ssm_inner_size: Option<u32>,
    /// Hybrid SSM / Gated DeltaNet head/group state size (`{arch}.ssm.state_size`).
    pub ssm_state_size: Option<u32>,
    /// Hybrid SSM / Gated DeltaNet time-step rank / V-head count (`{arch}.ssm.time_step_rank`).
    pub ssm_time_step_rank: Option<u32>,
    /// Hybrid SSM / Gated DeltaNet group / K-head count (`{arch}.ssm.group_count`).
    pub ssm_group_count: Option<u32>,
    /// Qwen 3.5 / Qwen3-Next full-attention layer interval (`{arch}.full_attention_interval`, default 4).
    pub full_attention_interval: Option<u32>,
    /// Explicit per-layer recurrent/SSM flag array (`{arch}.attention.recurrent_layers`).
    pub recurrent_layers: Vec<bool>,
    /// Number of trailing NextN / Multi-Token Prediction draft blocks (`{arch}.nextn_predict_layers`).
    pub nextn_predict_layers: Option<u32>,
    /// Looped Transformer recurrence count (`{arch}.loop.count` or `{arch}.num_loops`, e.g. 3 for Inkling 2 Mini).
    pub loop_count: Option<u32>,
    /// Inclusive starting physical layer index of the looped core (`{arch}.loop.start` / `{arch}.num_prelude_layers`).
    pub loop_start: Option<u32>,
    /// Exclusive ending physical layer index of the looped core (`{arch}.loop.end`).
    pub loop_end: Option<u32>,
    /// Hyper-Connections stream count (`{arch}.hyper_connection.count`, e.g. 4 for Qwen4 / DeepSeek-V4).
    pub hc_count: Option<u32>,
    /// Hyper-Connections low-rank bottleneck dimension (`{arch}.hyper_connection.low_rank`).
    pub hc_low_rank: Option<u32>,
    /// Hyper-Connections Sinkhorn-Knopp normalization iterations (`{arch}.hyper_connection.sinkhorn_iterations`).
    pub hc_sinkhorn_iters: Option<u32>,
    /// Hyper-Connections pre-gate epsilon (`{arch}.hyper_connection.epsilon`).
    pub hc_eps: Option<f32>,
    /// Hyper-Connections magnitude bound (`{arch}.hyper_connection.magnitude`).
    pub hc_magnitude: Option<f32>,
    /// Hyper-Connections single-pass mode flag (`{arch}.hyper_connection.single_pass`).
    pub hc_single_pass: Option<bool>,
    /// Sparse attention indexer head count (`{arch}.attention.indexer.head_count`).
    pub indexer_head_count: Option<u32>,
    /// Sparse attention indexer key/query dimension (`{arch}.attention.indexer.key_length`).
    pub indexer_key_length: Option<u32>,
    /// Sparse attention indexer selected token/KV budget (`{arch}.attention.indexer.top_k`).
    pub indexer_top_k: Option<u32>,
    /// Per-layer QSA compression ratios (`{arch}.attention.compress_ratios`).
    pub indexer_compress_ratios: Vec<u32>,
    /// Per-layer sparse indexer type flags (`{arch}.attention.indexer.types`: 1 = full indexer, 0 = reuse/skip).
    pub indexer_types: Vec<u32>,
    /// Sparse attention indexer key pool block size (`{arch}.attention.indexer.kpool`).
    pub indexer_kpool: Option<u32>,
    /// Whether QSA always retains trailing incomplete pool cells (`{arch}.attention.indexer.kpool_select_tail`).
    pub indexer_kpool_select_tail: Option<bool>,
    /// Physical layer indices that inject Per-Layer N-gram Hash embeddings (`{arch}.ple.layers`).
    pub ple_layers: Vec<u32>,
    /// Maximum N-gram span for hashed PLE lookups (`{arch}.ple.ngram_size`).
    pub ple_ngram_size: Option<u32>,
    /// Number of hash heads per N-gram order (`{arch}.ple.heads_per_ngram`).
    pub ple_heads_per_ngram: Option<u32>,
    /// Dilated causal depthwise convolution kernel width for PLE (`{arch}.ple.conv_kernel`).
    pub ple_conv_kernel: Option<u32>,
    /// EOS token ID used to cut N-gram hash windows (`{arch}.ple.eos_token_id`).
    pub ple_eos_token_id: Option<u32>,
    /// Substitute token ID for multimodal image embeddings during PLE hashing (`{arch}.ple.image_token_id`).
    pub ple_image_token_id: Option<u32>,
    /// Odd integer multipliers for rolling XOR N-gram hashing (`{arch}.ple.layer_multipliers`).
    pub ple_layer_multipliers: Vec<u64>,
    /// Row offsets inside `per_layer_token_embd.weight` per PLE head (`{arch}.ple.head_offsets`).
    pub ple_head_offsets: Vec<u64>,
    /// Virtual table sizes per PLE head (`{arch}.ple.head_vocab_sizes`).
    pub ple_head_vocab_sizes: Vec<u64>,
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

        let head_count_kv_by_layer = gguf
            .get_u32_array(&key("attention.head_count_kv"))
            .unwrap_or_default();
        let head_count_kv = gguf
            .get_u32(&key("attention.head_count_kv"))
            .or_else(|| head_count_kv_by_layer.iter().copied().max().filter(|&v| v > 0))
            .or_else(|| head_count_kv_by_layer.first().copied());

        let feed_forward_length_by_layer = gguf
            .get_u32_array(&key("feed_forward_length"))
            .unwrap_or_default();
        let feed_forward_length = gguf
            .get_u32(&key("feed_forward_length"))
            .or_else(|| feed_forward_length_by_layer.iter().copied().max());

        let expert_ff_arr = gguf
            .get_u32_array(&key("expert_feed_forward_length"))
            .unwrap_or_default();
        let expert_feed_forward_length = gguf
            .get_u32(&key("expert_feed_forward_length"))
            .or_else(|| expert_ff_arr.iter().copied().find(|&v| v > 0));

        let sliding_window_pattern = gguf.get_u32(&key("attention.sliding_window_pattern"));
        let sliding_window_by_layer = if sliding_window_pattern.is_none() {
            gguf.get_bool_array(&key("attention.sliding_window_pattern"))
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        let rope_freq_base_local = gguf
            .get_f32(&key("rope.local_freq_base"))
            .or_else(|| gguf.get_f32(&key("rope.freq_base_swa")));

        let rms_norm_eps = gguf
            .get_f32(&key("attention.layer_norm_rms_epsilon"))
            .or_else(|| gguf.get_f32(&key("attention.layer_norm_epsilon")));
        let block_count = gguf.get_u32(&key("block_count"));
        let layer_len = block_count.unwrap_or(0) as usize;

        Self {
            block_count,
            context_length: gguf.get_u32(&key("context_length")),
            embedding_length: gguf.get_u32(&key("embedding_length")),
            head_count: gguf
                .get_u32(&key("attention.head_count"))
                .or_else(|| {
                    gguf.get_u32_array(&key("attention.head_count"))
                        .and_then(|v| v.into_iter().max())
                }),
            head_count_kv,
            head_count_kv_by_layer,
            head_dim_override: gguf.get_u32(&key("attention.key_length")),
            value_dim_override: gguf.get_u32(&key("attention.value_length")),
            head_dim_swa: gguf.get_u32(&key("attention.key_length_swa")),
            value_dim_swa: gguf.get_u32(&key("attention.value_length_swa")),
            feed_forward_length,
            feed_forward_length_by_layer,
            expert_feed_forward_length,
            expert_shared_feed_forward_length: gguf
                .get_u32(&key("expert_shared_feed_forward_length")),
            expert_count: gguf.get_u32(&key("expert_count")),
            expert_used_count: gguf
                .get_u32(&key("expert_used_count"))
                .or_else(|| {
                    gguf.get_u32_array(&key("expert_used_count"))
                        .and_then(|v| v.into_iter().find(|&x| x > 0))
                }),
            expert_shared_count: gguf.get_u32(&key("expert_shared_count")),
            expert_weights_scale: gguf.get_f32(&key("expert_weights_scale")),
            expert_weights_norm: gguf.get_bool(&key("expert_weights_norm")),
            expert_gating_func: gguf.get_u32(&key("expert_gating_func")),
            interleave_moe_layer_step: gguf.get_u32(&key("interleave_moe_layer_step")),
            leading_dense_block_count: gguf.get_u32(&key("leading_dense_block_count")),
            moe_latent_size: gguf.get_u32(&key("moe_latent_size")),
            rope_freq_base: gguf.get_f32(&key("rope.freq_base")),
            rope_freq_base_local,
            sliding_window_pattern,
            sliding_window_by_layer,
            sliding_window: gguf.get_u32(&key("attention.sliding_window")),
            shared_kv_layers: gguf.get_u32(&key("attention.shared_kv_layers")),
            rope_dimension_count: gguf.get_u32(&key("rope.dimension_count")),
            rope_dimension_count_swa: gguf.get_u32(&key("rope.dimension_count_swa")),
            rope_freq_scale,
            rope_scaling_type: gguf.get_str(&key("rope.scaling.type")).map(str::to_owned),
            rope_orig_ctx_len: gguf.get_u32(&key("rope.scaling.original_context_length")),
            rope_yarn_ext_factor: gguf
                .get_f32(&key("rope.scaling.ext_factor"))
                .or_else(|| gguf.get_f32(&key("rope.scaling.yarn_ext_factor"))),
            rope_yarn_attn_factor: gguf
                .get_f32(&key("rope.scaling.attn_factor"))
                .or_else(|| gguf.get_f32(&key("rope.scaling.yarn_attn_factor"))),
            rope_yarn_log_mul: gguf.get_f32(&key("rope.scaling.yarn_log_multiplier")),
            rope_yarn_beta_fast: gguf
                .get_f32(&key("rope.scaling.beta_fast"))
                .or_else(|| gguf.get_f32(&key("rope.scaling.yarn_beta_fast"))),
            rope_yarn_beta_slow: gguf
                .get_f32(&key("rope.scaling.beta_slow"))
                .or_else(|| gguf.get_f32(&key("rope.scaling.yarn_beta_slow"))),
            attn_scale: gguf.get_f32(&key("attention.scale")),
            attn_temp_scale: gguf.get_f32(&key("attention.temperature_scale")),
            attn_temp_length: gguf.get_u32(&key("attention.temperature_length")),
            rms_norm_eps,
            layer_norm_eps: gguf.get_f32(&key("attention.layer_norm_epsilon")),
            attn_logit_softcapping: gguf.get_f32(&key("attn_logit_softcapping")),
            final_logit_softcapping: gguf.get_f32(&key("final_logit_softcapping")),
            embedding_length_per_layer: gguf.get_u32(&key("embedding_length_per_layer_input")),
            embedding_length_out: gguf.get_u32(&key("embedding_length_out")),
            dense_2_feat_out: gguf.get_u32(&key("dense_2_feat_out")),
            dense_3_feat_out: gguf.get_u32(&key("dense_3_feat_out")),
            causal_attn: gguf.get_bool(&key("attention.causal")),
            pooling_type: gguf.get_u32(&key("pooling_type")),
            q_lora_rank: gguf.get_u32(&key("attention.q_lora_rank")),
            kv_lora_rank: gguf.get_u32(&key("attention.kv_lora_rank")),
            key_length_mla: gguf.get_u32(&key("attention.key_length_mla")),
            value_length_mla: gguf.get_u32(&key("attention.value_length_mla")),
            ssm_conv_kernel: gguf.get_u32(&key("ssm.conv_kernel")),
            ssm_inner_size: gguf.get_u32(&key("ssm.inner_size")),
            ssm_state_size: gguf.get_u32(&key("ssm.state_size")),
            ssm_time_step_rank: gguf.get_u32(&key("ssm.time_step_rank")),
            ssm_group_count: gguf.get_u32(&key("ssm.group_count")),
            full_attention_interval: gguf.get_u32(&key("full_attention_interval")),
            recurrent_layers: gguf
                .get_bool_array(&key("attention.recurrent_layers"))
                .unwrap_or_default(),
            nextn_predict_layers: gguf.get_u32(&key("nextn_predict_layers")),
            loop_count: gguf
                .get_u32(&key("loop.count"))
                .or_else(|| gguf.get_u32(&key("num_loops")))
                .or_else(|| gguf.get_u32("loop.count")),
            loop_start: gguf
                .get_u32(&key("loop.start"))
                .or_else(|| gguf.get_u32(&key("num_prelude_layers")))
                .or_else(|| gguf.get_u32("loop.start")),
            loop_end: gguf
                .get_u32(&key("loop.end"))
                .or_else(|| gguf.get_u32("loop.end")),
            hc_count: gguf.get_u32(&key("hyper_connection.count")),
            hc_low_rank: gguf.get_u32(&key("hyper_connection.low_rank")),
            hc_sinkhorn_iters: gguf.get_u32(&key("hyper_connection.sinkhorn_iterations")),
            hc_eps: gguf.get_f32(&key("hyper_connection.epsilon")),
            hc_magnitude: gguf.get_f32(&key("hyper_connection.magnitude")),
            hc_single_pass: gguf.get_bool(&key("hyper_connection.single_pass")),
            indexer_head_count: gguf.get_u32(&key("attention.indexer.head_count")),
            indexer_key_length: gguf.get_u32(&key("attention.indexer.key_length")),
            indexer_top_k: gguf.get_u32(&key("attention.indexer.top_k")),
            indexer_compress_ratios: gguf.get_u32_or_array(&key("attention.compress_ratios"), layer_len),
            indexer_types: gguf.get_u32_or_array(&key("attention.indexer.types"), layer_len),
            indexer_kpool: gguf.get_u32(&key("attention.indexer.kpool")),
            indexer_kpool_select_tail: gguf.get_bool(&key("attention.indexer.kpool_select_tail")),
            ple_layers: gguf.get_u32_array(&key("ple.layers")).unwrap_or_default(),
            ple_ngram_size: gguf.get_u32(&key("ple.ngram_size")),
            ple_heads_per_ngram: gguf.get_u32(&key("ple.heads_per_ngram")),
            ple_conv_kernel: gguf.get_u32(&key("ple.conv_kernel")),
            ple_eos_token_id: gguf.get_u32(&key("ple.eos_token_id")),
            ple_image_token_id: gguf.get_u32(&key("ple.image_token_id")),
            ple_layer_multipliers: gguf
                .get_u64_array(&key("ple.layer_multipliers"))
                .unwrap_or_default(),
            ple_head_offsets: gguf
                .get_u64_array(&key("ple.head_offsets"))
                .unwrap_or_default(),
            ple_head_vocab_sizes: gguf
                .get_u64_array(&key("ple.head_vocab_sizes"))
                .unwrap_or_default(),
            architecture: arch,
            model_name,
        }
    }

    #[inline]
    pub fn is_moe(&self) -> bool {
        self.expert_count.is_some_and(|n| n > 1)
    }

    /// Returns `true` if this model uses recurrent looped transformer layers (`inkling2_loop` or `loop_count >= 2`).
    #[inline]
    pub fn is_looped(&self) -> bool {
        self.loop_count.is_some_and(|c| c > 1) || self.architecture == "inkling2_loop"
    }

    /// Expands `physical_layers` into logical execution steps `(physical_layer_id, loop_pass_idx)`.
    ///
    /// - Standard non-looped architectures map 1:1 `(layer_id, 0)`.
    /// - Looped architectures (`inkling2_loop` or `loop_count >= 2`) expand as:
    ///   `prelude [0..start] -> (core [start..end] × loop_count) -> coda [end..N]`,
    ///   where each logical step receives its own independent KV-cache slot.
    pub fn logical_layer_schedule(&self, physical_layers: &[u32]) -> Vec<(u32, usize)> {
        if !self.is_looped() || physical_layers.is_empty() {
            return physical_layers.iter().map(|&id| (id, 0)).collect();
        }
        let n = physical_layers.len();
        let loops = self.loop_count.unwrap_or(3).max(1) as usize;
        if loops <= 1 {
            return physical_layers.iter().map(|&id| (id, 0)).collect();
        }
        let default_start = if n >= 24 { n / 4 } else { 0 };
        let default_end = if n >= 24 { n - n / 4 } else { n };
        let start = (self.loop_start.map(|v| v as usize).unwrap_or(default_start)).min(n);
        let end = (self.loop_end.map(|v| v as usize).unwrap_or(default_end)).clamp(start, n);
        if start >= end {
            return physical_layers.iter().map(|&id| (id, 0)).collect();
        }

        let mut schedule = Vec::with_capacity(start + (end - start) * loops + (n - end));
        for &id in &physical_layers[..start] {
            schedule.push((id, 0));
        }
        for pass in 0..loops {
            for &id in &physical_layers[start..end] {
                schedule.push((id, pass));
            }
        }
        for &id in &physical_layers[end..] {
            schedule.push((id, 0));
        }
        schedule
    }

    /// Returns explicit `{arch}.attention.scale` when valid, `1.0` for Gemma 4 / EmbeddingGemma 2
    /// (`q_norm` absorbs pre-attention scaling), or `1.0 / sqrt(head_dim)`.
    #[inline]
    pub fn effective_attn_scale(&self, head_dim: usize) -> f32 {
        match self.attn_scale {
            Some(s) if s.is_finite() && s > 0.0 => s,
            _ if matches!(
                self.architecture.as_str(),
                "gemma4" | "gemma4-assistant" | "gemma-embedding2"
            ) =>
            {
                1.0
            }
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

    /// Returns `true` if `layer_idx` is a local sliding-window attention layer.
    #[inline]
    pub fn is_swa_layer(&self, layer_idx: u32) -> bool {
        if let Some(&b) = self.sliding_window_by_layer.get(layer_idx as usize) {
            return b;
        }
        match self.architecture.as_str() {
            "gemma3" | "gemma4" | "gemma4-assistant" | "gemma-embedding" | "gemma-embedding2" => {
                let pattern = self.sliding_window_pattern.unwrap_or(6).max(1);
                (layer_idx + 1) % pattern != 0
            }
            "gemma2" | "gpt-oss" => layer_idx % 2 == 0,
            "llama4" => {
                if self.sliding_window == Some(0) {
                    false
                } else {
                    let pattern = self.sliding_window_pattern.unwrap_or(4).max(1);
                    (layer_idx + 1) % pattern != 0
                }
            }
            _ => self.sliding_window.is_some_and(|w| w > 0),
        }
    }

    /// Returns the KV head count for `layer_idx`, honoring per-layer arrays (`gemma4`, `gemma-embedding2`, `nemotron_h`).
    #[inline]
    pub fn layer_head_count_kv(&self, layer_idx: u32) -> Option<usize> {
        if let Some(&kv) = self.head_count_kv_by_layer.get(layer_idx as usize) {
            return Some(kv as usize);
        }
        self.head_count_kv
            .or(self.head_count)
            .map(|v| v as usize)
    }

    /// Returns the feed-forward length for `layer_idx`, honoring per-layer arrays (`gemma4`, `nemotron_h`).
    #[inline]
    pub fn layer_feed_forward_length(&self, layer_idx: u32) -> Option<usize> {
        if let Some(&ff) = self.feed_forward_length_by_layer.get(layer_idx as usize) {
            return Some(ff as usize);
        }
        self.feed_forward_length.map(|v| v as usize)
    }

    /// Returns the effective attention `head_dim` (max across layers for KV-cache allocation),
    /// honoring explicit `{arch}.attention.key_length` when `n_heads * head_dim != embedding_length`.
    #[inline]
    pub fn effective_head_dim(&self) -> Option<usize> {
        if let Some(kd) = self.head_dim_override
            && kd > 0
        {
            let swa = self.head_dim_swa.unwrap_or(0);
            return Some(kd.max(swa) as usize);
        }
        if let Some(mla_k) = self.key_length_mla
            && mla_k > 0
        {
            return Some(mla_k as usize);
        }
        let embd = self.embedding_length? as usize;
        let heads = self.head_count? as usize;
        if heads == 0 || embd % heads != 0 {
            return None;
        }
        Some(embd / heads)
    }

    /// Returns the attention `head_dim` for a specific `layer_idx` (supporting dual SWA/global `key_length` in Gemma 4 / EmbeddingGemma 2).
    #[inline]
    pub fn layer_head_dim(&self, layer_idx: u32) -> Option<usize> {
        if self.is_swa_layer(layer_idx)
            && let Some(swa_kd) = self.head_dim_swa
            && swa_kd > 0
        {
            return Some(swa_kd as usize);
        }
        if let Some(kd) = self.head_dim_override
            && kd > 0
        {
            return Some(kd as usize);
        }
        self.effective_head_dim()
    }

    /// Returns the RoPE rotary dimension count for `layer_idx`.
    #[inline]
    pub fn layer_rope_dim(&self, layer_idx: u32, head_dim: usize) -> usize {
        if self.is_swa_layer(layer_idx)
            && let Some(d_swa) = self.rope_dimension_count_swa
            && d_swa > 0
        {
            return (d_swa as usize).clamp(2, head_dim);
        }
        self.rope_dimension_count
            .filter(|&d| d > 0)
            .map(|d| (d as usize).clamp(2, head_dim))
            .unwrap_or(head_dim)
    }

    /// Returns `true` if `layer_idx` applies RoPE (in `llama4` iRoPE, every 4th layer is a NoPE layer).
    #[inline]
    pub fn layer_uses_rope(&self, layer_idx: u32) -> bool {
        if self.architecture == "llama4" && self.sliding_window != Some(0) {
            let step = self.sliding_window_pattern.unwrap_or(4).max(1);
            (layer_idx + 1) % step != 0
        } else {
            true
        }
    }

    /// Returns `true` if `layer_idx` is a recurrent linear-attention / SSM layer (`qwen35`, `qwen3next`, `qwen4exp`, `kimi-*`, `glm5-next`, `nemotron_h`, `mamba2`).
    #[inline]
    pub fn is_recurrent_layer(&self, layer_idx: u32) -> bool {
        if let Some(&b) = self.recurrent_layers.get(layer_idx as usize) {
            return b;
        }
        match self.architecture.as_str() {
            "mamba" | "mamba2" => true,
            "qwen35" | "qwen35moe" | "qwen3next" | "qwen4exp" | "kimi-linear" | "kimi-k3"
            | "kimi-k31" | "glm5-next" => {
                let interval = self.full_attention_interval.unwrap_or(4).max(1);
                (layer_idx + 1) % interval != 0
            }
            "nemotron_h" | "nemotron_h_moe" => {
                self.layer_head_count_kv(layer_idx) == Some(0)
                    && self.layer_feed_forward_length(layer_idx).unwrap_or(0) == 0
            }
            _ => false,
        }
    }

    /// Returns `true` if the architecture maintains `hc_count > 1` Hyper-Connection residual streams.
    #[inline]
    pub fn uses_hyper_connections(&self) -> bool {
        self.hc_count.unwrap_or(1) > 1
    }

    /// Returns the Hyper-Connections residual stream multiplicity (`>= 1`).
    #[inline]
    pub fn hc_mult(&self) -> usize {
        self.hc_count.unwrap_or(1).max(1) as usize
    }

    /// Returns `true` if `layer_idx` injects hashed Per-Layer N-gram Embeddings (`qwen4exp` / `deepseek41`).
    #[inline]
    pub fn is_ple_hash_layer(&self, layer_idx: u32) -> bool {
        self.ple_layers.contains(&layer_idx) && !self.ple_head_vocab_sizes.is_empty()
    }

    /// Total PLE N-gram hash heads gathered per token (`(ngram_size - 1) * heads_per_ngram`).
    #[inline]
    pub fn ple_n_heads(&self) -> usize {
        let ng = self.ple_ngram_size.unwrap_or(0) as usize;
        let hpg = self.ple_heads_per_ngram.unwrap_or(0) as usize;
        ng.saturating_sub(1).saturating_mul(hpg)
    }

    /// Returns `true` for Gated DeltaNet variants using a `sigmoid(z)` output gate (`qwen4exp`) rather than `silu(z)`.
    #[inline]
    pub fn uses_sigmoid_gdn_gate(&self) -> bool {
        self.architecture == "qwen4exp"
    }

    /// Returns the QSA key-pool block size for `layer_idx` (`0` = token-level DSA or dense attention).
    #[inline]
    pub fn qsa_compress_ratio(&self, layer_idx: u32) -> usize {
        self.indexer_compress_ratios
            .get(layer_idx as usize)
            .copied()
            .filter(|&v| v > 0)
            .or(self.indexer_kpool)
            .unwrap_or(0) as usize
    }

    /// Returns `true` if `layer_idx` uses QSA or DSA sparse token/block selection over KV history.
    #[inline]
    pub fn is_sparse_indexer_layer(&self, layer_idx: u32) -> bool {
        if self.indexer_head_count.unwrap_or(0) == 0
            || self.indexer_key_length.unwrap_or(0) == 0
            || self.indexer_top_k.unwrap_or(0) == 0
            || self.is_recurrent_layer(layer_idx)
        {
            return false;
        }
        if self.indexer_types.is_empty() {
            true
        } else {
            self.indexer_types.get(layer_idx as usize).copied().unwrap_or(1) != 0
        }
    }

    /// Returns the source layer index whose KV-cache should be read by `layer_idx`
    /// (supporting Gemma 4 `{arch}.attention.shared_kv_layers`).
    #[inline]
    pub fn kv_source_layer(&self, layer_idx: u32) -> u32 {
        if let Some(shared) = self.shared_kv_layers
            && shared > 0
            && let Some(total) = self.block_count
            && total > shared + 1
        {
            let kv_from_start = total - shared;
            if layer_idx >= kv_from_start {
                let offset = if self.is_swa_layer(layer_idx) { 2 } else { 1 };
                return kv_from_start.saturating_sub(offset);
            }
        }
        layer_idx
    }

    /// Returns `true` if `layer_idx` computes and writes its own K/V projections.
    #[inline]
    pub fn layer_has_own_kv(&self, layer_idx: u32) -> bool {
        self.kv_source_layer(layer_idx) == layer_idx
    }

    /// Returns `true` for architectures using GeGLU (`gelu_tanh(gate) * up`) instead of SwiGLU.
    #[inline]
    pub fn uses_geglu(&self) -> bool {
        matches!(
            self.architecture.as_str(),
            "gemma"
                | "gemma2"
                | "gemma3"
                | "gemma3n"
                | "gemma4"
                | "gemma4-assistant"
                | "gemma-embedding"
                | "gemma-embedding2"
        )
    }

    /// Returns `true` for architectures that scale token embeddings by `sqrt(embedding_length)`.
    #[inline]
    pub fn scales_embeddings(&self) -> bool {
        matches!(
            self.architecture.as_str(),
            "gemma"
                | "gemma2"
                | "gemma3"
                | "gemma3n"
                | "gemma4"
                | "gemma4-assistant"
                | "gemma-embedding"
                | "gemma-embedding2"
        )
    }

    /// Returns `true` for bidirectional embedding architectures (`attention.causal == false`).
    #[inline]
    pub fn is_bidirectional_embedding(&self) -> bool {
        if is_auxiliary_draft_arch(&self.architecture) {
            return false;
        }
        self.causal_attn == Some(false)
            || matches!(
                self.architecture.as_str(),
                "gemma-embedding" | "gemma-embedding2"
            )
    }

    /// Returns the RoPE base frequency for `layer_idx`, supporting alternating SWA/global layers.
    #[inline]
    pub fn layer_rope_freq_base(&self, layer_idx: u32) -> f32 {
        let global_base = self.rope_freq_base.unwrap_or(10_000.0);
        if matches!(
            self.architecture.as_str(),
            "gemma3"
                | "gemma4"
                | "gemma4-assistant"
                | "gemma-embedding"
                | "gemma-embedding2"
                | "gpt-oss"
                | "llama4"
                | "mimo2"
                | "step35"
        ) && self.is_swa_layer(layer_idx)
        {
            self.rope_freq_base_local.unwrap_or(if matches!(
                self.architecture.as_str(),
                "gpt-oss" | "llama4" | "mimo2" | "step35"
            ) {
                global_base
            } else {
                10_000.0
            })
        } else {
            global_base
        }
    }

    /// Returns the causal attention sliding window for `layer_idx` (`None` = full global attention).
    #[inline]
    pub fn layer_sliding_window(&self, layer_idx: u32) -> Option<usize> {
        if self.architecture == "llama4" {
            if self.sliding_window == Some(0) {
                return None;
            }
            let sw = self.sliding_window.unwrap_or(8192) as usize;
            return if self.is_swa_layer(layer_idx) {
                Some(sw)
            } else {
                None
            };
        }
        let sw = self.sliding_window.filter(|&w| w > 0)? as usize;
        if matches!(
            self.architecture.as_str(),
            "gemma3"
                | "gemma4"
                | "gemma4-assistant"
                | "gemma-embedding"
                | "gemma-embedding2"
                | "gemma2"
                | "gpt-oss"
                | "mimo2"
                | "step35"
        ) {
            if self.is_swa_layer(layer_idx) {
                Some(sw)
            } else {
                None
            }
        } else {
            Some(sw)
        }
    }
}

/// Semantic role of a tensor within a Transformer or Hybrid SSM block (`blk.{i}.*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerTensorRole {
    AttnNorm,
    AttnQ,
    AttnK,
    AttnV,
    AttnQkv,
    /// Fused Q+K+V+Gate projection (`attn_qkv_gate` in Qwen 3.5 Gated DeltaNet).
    AttnQkvGate,
    /// Separate linear-attention gate projection (`attn_gate` in Qwen 3.5 / Qwen3-Next).
    AttnGate,
    /// Per-head or full-projection Query RMSNorm (`attn_q_norm` in Qwen3 / Gemma-3/4 / Cohere).
    AttnQNorm,
    /// Per-head or full-projection Key RMSNorm (`attn_k_norm` in Qwen3 / Gemma-3/4 / Cohere).
    AttnKNorm,
    /// Learned attention sink logits per head (`attn_sinks` in OpenAI `gpt-oss`).
    AttnSinks,
    /// DeepSeek MLA Query LoRA down-projection (`attn_q_a`).
    AttnQA,
    /// DeepSeek MLA Query LoRA RMSNorm (`attn_q_a_norm`).
    AttnQANorm,
    /// DeepSeek MLA Query LoRA up-projection (`attn_q_b`).
    AttnQB,
    /// DeepSeek MLA compressed KV + K_pe projection (`attn_kv_a_mqa`).
    AttnKvAMqa,
    /// DeepSeek MLA compressed KV RMSNorm (`attn_kv_a_norm`).
    AttnKvANorm,
    /// DeepSeek MLA unsplit KV up-projection (`attn_kv_b`).
    AttnKvB,
    /// DeepSeek MLA absorbed Key up-projection (`attn_k_b`).
    AttnKB,
    /// DeepSeek MLA Value up-projection (`attn_v_b`).
    AttnVB,
    AttnOutput,
    /// Optional Post-Attention RMSNorm (`attn_post_norm` / `post_attention_norm`).
    AttnPostNorm,
    FfnNorm,
    /// Gemma 4 MoE pre-expert RMSNorm (`pre_ffw_norm_2`).
    FfnPreNorm2,
    /// Optional Post-FFN RMSNorm (`ffn_post_norm` / `post_ffw_norm`).
    FfnPostNorm,
    /// Gemma 4 MoE shared-MLP post-norm (`post_ffw_norm_1`).
    FfnPostNorm1,
    /// Gemma 4 MoE expert-branch post-norm (`post_ffw_norm_2`).
    FfnPostNorm2,
    FfnGate,
    FfnUp,
    FfnDown,
    /// MoE router gating projection (`ffn_gate_inp`, plus `.scale` in Gemma 4).
    FfnGateInp,
    /// DeepSeek V3 / Nemotron-H expert selection probability bias (`exp_probs_b`).
    FfnExpProbsB,
    /// Qwen 3.5 MoE / Qwen3-Next shared-expert scalar gate (`ffn_gate_inp_shexp`).
    FfnGateInpShexp,
    /// Nemotron-H MoE latent down/up projections (`ffn_latent_down`, `ffn_latent_up`).
    FfnLatentDown,
    FfnLatentUp,
    /// Stacked or indexed MoE expert weights (`ffn_*_exps` or `ffn_*.{expert}`).
    FfnExpert,
    /// Shared MoE expert weights (`ffn_*_shexp`).
    FfnSharedExpert,
    /// Gemma 4 / EmbeddingGemma 2 Per-Layer Embedding input gate (`inp_gate`).
    PerLayerInpGate,
    /// Gemma 4 / EmbeddingGemma 2 Per-Layer Embedding output projection (`proj`).
    PerLayerProj,
    /// Gemma 4 / EmbeddingGemma 2 Per-Layer Embedding post-norm (`post_norm`).
    PerLayerPostNorm,
    /// Gemma 4 / EmbeddingGemma 2 per-block residual output scalar (`layer_output_scale`).
    LayerOutScale,
    /// Mamba-2 / Qwen3-Next SSM input projection (`ssm_in`).
    SsmIn,
    /// Mamba-2 / Qwen 3.5 causal 1D depthwise convolution (`ssm_conv1d`).
    SsmConv1d,
    /// Mamba-2 / Qwen 3.5 time-step bias (`ssm_dt`).
    SsmDt,
    /// Mamba-2 / Qwen 3.5 state decay parameter (`ssm_a`).
    SsmA,
    /// Mamba-2 skip multiplier (`ssm_d`).
    SsmD,
    /// Qwen 3.5 / Qwen3-Next concatenated beta+alpha projection (`ssm_ba` / `ssm_beta_alpha`).
    SsmBetaAlpha,
    /// Qwen 3.5 DeltaNet beta projection (`ssm_beta`).
    SsmBeta,
    /// Qwen 3.5 DeltaNet alpha projection (`ssm_alpha`).
    SsmAlpha,
    /// Mamba-2 / Qwen 3.5 gated output RMSNorm (`ssm_norm`).
    SsmNorm,
    /// Mamba-2 / Qwen 3.5 output projection (`ssm_out`).
    SsmOut,
    /// Native Multi-Token Prediction (NextN / MTP) embedding+hidden projection (`nextn.eh_proj`).
    NextnEhProj,
    /// Native Multi-Token Prediction token embedding RMSNorm (`nextn.enorm`).
    NextnEnorm,
    /// Native Multi-Token Prediction previous-hidden RMSNorm (`nextn.hnorm`).
    NextnHnorm,
    /// Native Multi-Token Prediction shared head RMSNorm (`nextn.shared_head_norm`).
    NextnSharedHeadNorm,
    /// Native Multi-Token Prediction optional dedicated embedding table (`nextn.embed_tokens`).
    NextnEmbedTokens,
    /// Native Multi-Token Prediction optional dedicated output head (`nextn.shared_head_output`).
    NextnSharedHeadOutput,
    /// Looped Transformer (`inkling2_loop`) recurrent attention/MLP control & gating projections.
    LoopAttnDown,
    LoopAttnForget,
    LoopAttnGain,
    LoopMlpDown,
    LoopMlpForget,
    LoopMlpGain,
    LoopQCtrl,
    LoopKCtrl,
    LoopVCtrl,
    LoopFfnCtrl,
    /// Low-rank Hyper-Connections attention/FFN mixer tensors (`qwen4exp`).
    HcAttnNorm,
    HcAttnDown,
    HcAttnUp,
    HcAttnInject,
    HcAttnDownInject,
    HcFfnNorm,
    HcFfnDown,
    HcFfnUp,
    HcFfnInject,
    HcFfnDownInject,
    NextnHcHeadNorm,
    NextnHcHeadDown,
    NextnHcHeadUp,
    /// Full-rank / Sinkhorn Hyper-Connections mixer tensors (`deepseek4`, `deepseek41`, `glm5-next`, `kimi-k3`).
    HcAttnFn,
    HcAttnBase,
    HcAttnScale,
    HcFfnFn,
    HcFfnBase,
    HcFfnScale,
    HcAttnMix,
    HcAttnRead,
    HcAttnWrite,
    HcFfnMix,
    HcFfnRead,
    HcFfnWrite,
    /// Hashed Per-Layer N-gram Embedding (PLE / Engram) block tensors (`qwen4exp`, `deepseek41`).
    PleKey,
    PleValue,
    PleNormKey,
    PleNormQuery,
    PleNormConv,
    PleConv1d,
    /// Sparse Attention Indexer tensors (QSA & DSA).
    IndexerQProj,
    IndexerKProj,
    IndexerQNorm,
    IndexerKNorm,
    IndexerProj,
    IndexerAttnK,
    IndexerAttnQB,
    IndexerSsmax,
    IndexerCompWkv,
    IndexerCompWgate,
    IndexerCompApe,
    IndexerCompNorm,
    IndexerKpoolValue,
    Other,
}

impl LayerTensorRole {
    pub fn classify(suffix: &str) -> Self {
        let stem = suffix
            .strip_suffix(".weight")
            .or_else(|| suffix.strip_suffix(".bias"))
            .or_else(|| suffix.strip_suffix(".scale"))
            .unwrap_or(suffix);

        match stem {
            "attn_norm" => Self::AttnNorm,
            "attn_q" => Self::AttnQ,
            "attn_k" => Self::AttnK,
            "attn_v" => Self::AttnV,
            "attn_qkv" => Self::AttnQkv,
            "attn_qkv_gate" => Self::AttnQkvGate,
            "attn_gate" => Self::AttnGate,
            "attn_q_norm" => Self::AttnQNorm,
            "attn_k_norm" => Self::AttnKNorm,
            "attn_sinks" => Self::AttnSinks,
            "attn_q_a" => Self::AttnQA,
            "attn_q_a_norm" => Self::AttnQANorm,
            "attn_q_b" => Self::AttnQB,
            "attn_kv_a_mqa" => Self::AttnKvAMqa,
            "attn_kv_a_norm" => Self::AttnKvANorm,
            "attn_kv_b" => Self::AttnKvB,
            "attn_k_b" => Self::AttnKB,
            "attn_v_b" => Self::AttnVB,
            "attn_output" => Self::AttnOutput,
            "attn_post_norm" | "post_attention_norm" => Self::AttnPostNorm,
            "ffn_norm" => Self::FfnNorm,
            "pre_ffw_norm_2" => Self::FfnPreNorm2,
            "ffn_post_norm" | "post_ffw_norm" => Self::FfnPostNorm,
            "post_ffw_norm_1" => Self::FfnPostNorm1,
            "post_ffw_norm_2" => Self::FfnPostNorm2,
            "ffn_gate" => Self::FfnGate,
            "ffn_up" => Self::FfnUp,
            "ffn_down" => Self::FfnDown,
            "ffn_gate_inp" => Self::FfnGateInp,
            "exp_probs_b" => Self::FfnExpProbsB,
            "ffn_gate_inp_shexp" => Self::FfnGateInpShexp,
            "ffn_latent_down" => Self::FfnLatentDown,
            "ffn_latent_up" => Self::FfnLatentUp,
            "inp_gate" => Self::PerLayerInpGate,
            "proj" => Self::PerLayerProj,
            "post_norm" => Self::PerLayerPostNorm,
            "layer_output_scale" => Self::LayerOutScale,
            "ssm_in" => Self::SsmIn,
            "ssm_conv1d" => Self::SsmConv1d,
            "ssm_dt" => Self::SsmDt,
            "ssm_a" => Self::SsmA,
            "ssm_d" => Self::SsmD,
            "ssm_ba" | "ssm_beta_alpha" => Self::SsmBetaAlpha,
            "ssm_beta" => Self::SsmBeta,
            "ssm_alpha" => Self::SsmAlpha,
            "ssm_norm" => Self::SsmNorm,
            "ssm_out" => Self::SsmOut,
            "nextn.eh_proj" => Self::NextnEhProj,
            "nextn.enorm" => Self::NextnEnorm,
            "nextn.hnorm" => Self::NextnHnorm,
            "nextn.shared_head_norm" => Self::NextnSharedHeadNorm,
            "nextn.embed_tokens" => Self::NextnEmbedTokens,
            "nextn.shared_head_output" => Self::NextnSharedHeadOutput,
            "nextn.hc_head_norm" => Self::NextnHcHeadNorm,
            "nextn.hc_head_down" => Self::NextnHcHeadDown,
            "nextn.hc_head_up" => Self::NextnHcHeadUp,
            "hc_attn_norm" => Self::HcAttnNorm,
            "hc_attn_down" => Self::HcAttnDown,
            "hc_attn_up" => Self::HcAttnUp,
            "hc_attn_inject" => Self::HcAttnInject,
            "hc_attn_down_inject" => Self::HcAttnDownInject,
            "hc_ffn_norm" => Self::HcFfnNorm,
            "hc_ffn_down" => Self::HcFfnDown,
            "hc_ffn_up" => Self::HcFfnUp,
            "hc_ffn_inject" => Self::HcFfnInject,
            "hc_ffn_down_inject" => Self::HcFfnDownInject,
            "hc_attn_fn" => Self::HcAttnFn,
            "hc_attn_base" => Self::HcAttnBase,
            "hc_attn_scale" => Self::HcAttnScale,
            "hc_ffn_fn" => Self::HcFfnFn,
            "hc_ffn_base" => Self::HcFfnBase,
            "hc_ffn_scale" => Self::HcFfnScale,
            "hc_attn_mix" => Self::HcAttnMix,
            "hc_attn_read" => Self::HcAttnRead,
            "hc_attn_write" => Self::HcAttnWrite,
            "hc_ffn_mix" => Self::HcFfnMix,
            "hc_ffn_read" => Self::HcFfnRead,
            "hc_ffn_write" => Self::HcFfnWrite,
            "ple_key" => Self::PleKey,
            "ple_value" => Self::PleValue,
            "ple_norm_key" => Self::PleNormKey,
            "ple_norm_query" => Self::PleNormQuery,
            "ple_norm_conv" => Self::PleNormConv,
            "ple_conv1d" => Self::PleConv1d,
            "indexer.q_proj" => Self::IndexerQProj,
            "indexer.k_proj" => Self::IndexerKProj,
            "indexer.q_norm" => Self::IndexerQNorm,
            "indexer.k_norm" => Self::IndexerKNorm,
            "indexer.proj" => Self::IndexerProj,
            "indexer.attn_k" => Self::IndexerAttnK,
            "indexer.attn_q_b" => Self::IndexerAttnQB,
            "indexer.ssmax" => Self::IndexerSsmax,
            "indexer_compressor_kv" => Self::IndexerCompWkv,
            "indexer_compressor_gate" => Self::IndexerCompWgate,
            "indexer_compressor_ape" => Self::IndexerCompApe,
            "indexer_compressor_norm" => Self::IndexerCompNorm,
            "indexer_compressor_value" => Self::IndexerKpoolValue,
            "loop_attn_down" => Self::LoopAttnDown,
            "loop_attn_forget" => Self::LoopAttnForget,
            "loop_attn_gain" => Self::LoopAttnGain,
            "loop_mlp_down" => Self::LoopMlpDown,
            "loop_mlp_forget" => Self::LoopMlpForget,
            "loop_mlp_gain" => Self::LoopMlpGain,
            s if s.starts_with("loop_q_ctrl") => Self::LoopQCtrl,
            s if s.starts_with("loop_k_ctrl") => Self::LoopKCtrl,
            s if s.starts_with("loop_v_ctrl") => Self::LoopVCtrl,
            s if s.starts_with("loop_ffn_ctrl") => Self::LoopFfnCtrl,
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
    /// Total bytes of oversized auxiliary global lookup tables (> 512 MiB, e.g. `per_layer_token_embd.weight`)
    /// streamed lazily from disk rather than preloaded into VRAM/RAM.
    pub oversized_global_streaming_bytes: u64,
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

        let total_weight_bytes = gguf.total_tensor_bytes();
        let oversized_global_streaming_bytes: u64 = global_tensor_indices
            .iter()
            .filter_map(|&idx| gguf.tensors.get(idx))
            .filter(|t| {
                t.name == "per_layer_token_embd.weight" && t.byte_size > 512 * 1024 * 1024
            })
            .map(|t| t.byte_size)
            .sum();

        Self {
            arch,
            global_tensor_indices,
            layers,
            total_weight_bytes,
            oversized_global_streaming_bytes,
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

/// Compatibility classification of a GGUF `general.architecture` string against the current
/// Cipanion inference engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchSupportTier {
    /// Natively supported and verified in the Cipanion forward pass.
    Supported,
    /// Unknown or emerging transformer derivative; may work if standard GQA/SwiGLU, test cautiously.
    Experimental,
    /// Known non-standard or non-LLM architecture (e.g., looped-layer MoE, RWKV, legacy Mamba-1,
    /// media/diffusion checkpoints) requiring an engine update before inference will work.
    RequiresEngineUpdate,
}

/// Engine compatibility report used by both local preflight validation and live Model Hub discovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArchSupportInfo {
    pub tier: ArchSupportTier,
    pub status_str: &'static str,
    pub reason_en: &'static str,
    pub reason_bm: &'static str,
}

/// Returns `true` for auxiliary speculative-decoding draft-head architectures
/// (DFlash, EAGLE, Medusa) that lack `token_embd.weight` and cannot run standalone.
#[inline]
pub fn is_auxiliary_draft_arch(arch: &str) -> bool {
    matches!(
        arch.trim().to_ascii_lowercase().as_str(),
        "dflash" | "eagle" | "eagle2" | "eagle3" | "medusa"
    )
}

/// Classifies whether a GGUF `general.architecture` value is natively supported by Cipanion.
pub fn classify_architecture_support(arch: &str) -> ArchSupportInfo {
    let a = arch.trim().to_ascii_lowercase();
    if a.is_empty() || a == "unknown" || a == "gguf" {
        return ArchSupportInfo {
            tier: ArchSupportTier::Experimental,
            status_str: "experimental",
            reason_en: "Architecture metadata not listed by HuggingFace yet; inspect GGUF quants or test cautiously.",
            reason_bm: "Metadata seni bina belum disenaraikan di HuggingFace; semak fail GGUF dahulu.",
        };
    }

    if matches!(
        a.as_str(),
        "llama"
            | "llama4"
            | "mistral"
            | "mistral3"
            | "mixtral"
            | "smollm3"
            | "qwen2"
            | "qwen2moe"
            | "qwen2vl"
            | "qwen25vl"
            | "qwen3"
            | "qwen3moe"
            | "qwen3vl"
            | "qwen3vlmoe"
            | "qwen35"
            | "qwen35moe"
            | "qwen3next"
            | "qwen4exp"
            | "gemma"
            | "gemma2"
            | "gemma3"
            | "gemma3n"
            | "gemma4"
            | "gemma4-assistant"
            | "gemma-embedding"
            | "gemma-embedding2"
            | "deepseek"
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
            | "gpt-oss"
            | "gpt_oss"
            | "nemotron"
            | "nemotron_h"
            | "nemotron_h_moe"
            | "mamba2"
            | "phi3"
            | "phimoe"
            | "starcoder2"
            | "olmo2"
            | "olmoe"
            | "granite"
            | "granitemoe"
            | "internlm2"
            | "minicpm"
            | "minicpm3"
            | "yi"
            | "solar"
            | "seed_oss"
            | "inkling2"
            | "inkling2_loop"
    ) {
        return ArchSupportInfo {
            tier: ArchSupportTier::Supported,
            status_str: "supported",
            reason_en: "Natively supported by the Cipanion zero-dependency engine.",
            reason_bm: "Disokong secara asli oleh enjin Cipanion tanpa kebergantungan.",
        };
    }

    if a.contains("inkling") || a.contains("loop") {
        return ArchSupportInfo {
            tier: ArchSupportTier::RequiresEngineUpdate,
            status_str: "unsupported",
            reason_en: "Uses looped transformer layers (e.g. Inkling 2 Mini) which require a future Cipanion engine update.",
            reason_bm: "Menggunakan seni bina lapisan berulang (Looped Transformer seperti Inkling 2 Mini) — perlukan kemas kini enjin Cipanion.",
        };
    }

    if matches!(
        a.as_str(),
        "qwen38" | "qwen38moe" | "qwen3_8"
    ) || a.starts_with("qwen38")
        || a.starts_with("qwen9")
        || a.starts_with("deepseek9")
    {
        return ArchSupportInfo {
            tier: ArchSupportTier::RequiresEngineUpdate,
            status_str: "unsupported",
            reason_en: "Next-gen architecture not yet enabled in this Cipanion release.",
            reason_bm: "Seni bina generasi baharu belum diaktifkan dalam versi Cipanion ini.",
        };
    }

    if is_auxiliary_draft_arch(&a) {
        return ArchSupportInfo {
            tier: ArchSupportTier::RequiresEngineUpdate,
            status_str: "unsupported",
            reason_en: "Auxiliary speculative draft head (DFlash/EAGLE/Medusa) without token embeddings — not standalone; attach via --draft-model alongside a matching base model.",
            reason_bm: "Kepala draf spekulatif sampingan (DFlash/EAGLE/Medusa) tanpa token embedding — bukan model chat kendiri; lampirkan melalui --draft-model bersama model asas.",
        };
    }

    if a.contains("image") || a.contains("diffusion") {
        return ArchSupportInfo {
            tier: ArchSupportTier::RequiresEngineUpdate,
            status_str: "unsupported",
            reason_en: "Image or media generation checkpoint (not a text LLM).",
            reason_bm: "Checkpoint penjanaan imej/media (bukan LLM teks).",
        };
    }

    if matches!(
        a.as_str(),
        "mamba"
            | "rwkv"
            | "rwkv6"
            | "rwkv7"
            | "xrwkv"
            | "jamba"
            | "gpt2"
            | "gptj"
            | "bloom"
            | "bert"
            | "nomic-bert"
            | "jina-bert-v2"
            | "xlm-roberta"
            | "t5"
            | "t5encoder"
            | "falcon"
            | "command-r"
            | "cohere2"
            | "clip"
            | "whisper"
            | "flux"
            | "sd3"
            | "wan"
            | "ltxv"
    ) {
        return ArchSupportInfo {
            tier: ArchSupportTier::RequiresEngineUpdate,
            status_str: "unsupported",
            reason_en: "Architecture is not supported by the current Cipanion inference engine.",
            reason_bm: "Seni bina ini belum disokong oleh enjin inferens Cipanion semasa.",
        };
    }

    ArchSupportInfo {
        tier: ArchSupportTier::Experimental,
        status_str: "experimental",
        reason_en: "Unverified GGUF architecture; may work if standard GQA/SwiGLU, otherwise requires an engine update.",
        reason_bm: "Seni bina GGUF belum disahkan; mungkin berfungsi jika GQA/SwiGLU standard, atau perlukan kemas kini enjin.",
    }
}
