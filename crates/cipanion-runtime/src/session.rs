//! End-to-end streaming inference session wiring GGUF index, 3-tier scheduler, NVMe prefetcher,
//! MoE expert store, CPU SIMD compute engine, KV-cache, tokenizer, and sampler.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use cipanion_compute::{
    ComputeConfig, ComputeEngine, GgmlType, KvCache, KvCacheConfig, KvCachePrecision,
    TransformerScratch, dequantize_embedding_row, dequantize_row, forward_layer,
    forward_layer_batch, forward_lm_head_with_softcap, rms_norm,
};
use cipanion_core::{GgufIndex, ModelArchMeta, ModelLayout, ParseOptions, TensorInfo};
use cipanion_io_streamer::{
    AccessPattern, GgufFileReader, LayerPrefetcher, LayerReadFilter, MoeExpertStore,
    PrefetchConfig, StreamTelemetry,
};
use cipanion_scheduler::{ExecutionPlan, HardwareProfile, SchedulerConfig, plan_execution};

use crate::error::{Result, RuntimeError};
use crate::model_hub::find_companion_mmproj;
use crate::sampler::{JsonConstraint, Sampler, SamplingParams};
use crate::tokenizer::{
    ChatMessage, IMAGE_PLACEHOLDER_SENTINEL, MultimodalMessage, Tokenizer, Utf8StreamDecoder,
};
use crate::vision::{VisionProjector, VisionProjectorMeta};

/// Edition / hardware tuning profile controlling memory headroom, KV-cache precision,
/// NVMe streaming aggressiveness, and GPU offload thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RuntimeProfile {
    /// **Cipanion Lite / Eco** for everyday 4–8 GB RAM PCs without discrete GPUs:
    /// `Q8_0` KV-cache (75% savings), 2048 default context, strict 2-slot NVMe ring, 30% OS RAM headroom.
    Eco,
    /// **Cipanion Universal / Balanced** (default):
    /// `F16` KV-cache, 4096 default context, auto 3-tier VRAM/RAM/NVMe + GPU offload.
    #[default]
    Balanced,
    /// **Cipanion Enterprise / HPC** for workstations, servers, and data centers:
    /// up to 8192 default context, 4 parallel NVMe I/O workers, warm OS cache, aggressive GPU offload.
    Hpc,
}

impl RuntimeProfile {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "eco" | "lite" | "low-ram" | "portable" => Some(Self::Eco),
            "balanced" | "universal" | "default" | "standard" => Some(Self::Balanced),
            "hpc" | "enterprise" | "perf" | "datacenter" | "performance" => Some(Self::Hpc),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eco => "eco",
            Self::Balanced => "balanced",
            Self::Hpc => "hpc",
        }
    }
}

impl std::fmt::Display for RuntimeProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Configuration for initializing a [`CipanionRuntime`] inference engine.
#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    /// Active edition / tuning profile (`eco`, `balanced`, `hpc`).
    pub profile: RuntimeProfile,
    /// Active context length (KV-cache capacity). `None` chooses profile default clamped to model ctx.
    pub context_len: Option<usize>,
    /// KV-cache storage precision (`F16` default halves memory vs `F32`; `Q8_0` quarters it).
    pub kv_precision: KvCachePrecision,
    /// CPU compute worker thread count (`0` = auto-detect logical cores).
    pub num_threads: usize,
    /// Enable dynamic CUDA/Vulkan GPU acceleration when available.
    pub use_gpu: bool,
    /// Minimum multiply-add element count (`n_rows * n_cols`) before GPU offload.
    pub gpu_min_ops: usize,
    /// Optional override for staging ring buffer slots (`None` follows [`ExecutionPlan`]).
    pub ring_slots: Option<usize>,
    /// Background NVMe I/O worker threads (clamped to `1..=8`).
    pub io_workers: usize,
    /// Optional override for MoE LRU expert cache RAM budget in bytes.
    pub moe_cache_bytes: Option<u64>,
    /// Evict cold OS page cache slices after streaming layers when not keeping layers warm.
    pub evict_os_page_cache: bool,
    /// Optional path to a companion multimodal vision projector (`mmproj-*.gguf`).
    /// When `None`, Cipanion automatically discovers a matching sibling `mmproj` file if present.
    pub mmproj_path: Option<PathBuf>,
    /// Scheduler configuration (optional VRAM/RAM overrides).
    pub scheduler: SchedulerConfig,
}

impl RuntimeConfig {
    /// Builds a tuned [`RuntimeConfig`] for the selected [`RuntimeProfile`].
    pub fn for_profile(profile: RuntimeProfile) -> Self {
        match profile {
            RuntimeProfile::Eco => {
                let scheduler = SchedulerConfig {
                    ram_headroom_ratio: 0.30,
                    vram_headroom_ratio: 0.20,
                    kv_cache_bytes_per_elem: 1,
                    ..SchedulerConfig::default()
                };
                Self {
                    profile,
                    context_len: Some(2048),
                    kv_precision: KvCachePrecision::Q8_0,
                    num_threads: 0,
                    use_gpu: true,
                    gpu_min_ops: 32_768,
                    ring_slots: Some(2),
                    io_workers: 2,
                    moe_cache_bytes: None,
                    evict_os_page_cache: true,
                    mmproj_path: None,
                    scheduler,
                }
            }
            RuntimeProfile::Balanced => Self {
                profile,
                context_len: None,
                kv_precision: KvCachePrecision::F16,
                num_threads: 0,
                use_gpu: true,
                gpu_min_ops: 32_768,
                ring_slots: None,
                io_workers: 2,
                moe_cache_bytes: None,
                evict_os_page_cache: true,
                mmproj_path: None,
                scheduler: SchedulerConfig::default(),
            },
            RuntimeProfile::Hpc => {
                let scheduler = SchedulerConfig {
                    ram_headroom_ratio: 0.10,
                    vram_headroom_ratio: 0.10,
                    kv_cache_bytes_per_elem: 2,
                    ..SchedulerConfig::default()
                };
                Self {
                    profile,
                    context_len: Some(8192),
                    kv_precision: KvCachePrecision::F16,
                    num_threads: 0,
                    use_gpu: true,
                    gpu_min_ops: 32_768,
                    ring_slots: None,
                    io_workers: 4,
                    moe_cache_bytes: None,
                    evict_os_page_cache: false,
                    mmproj_path: None,
                    scheduler,
                }
            }
        }
    }
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self::for_profile(RuntimeProfile::Balanced)
    }
}

/// Parameters controlling a single text generation request.
#[derive(Debug, Clone)]
pub struct GenerationParams {
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub stop_sequences: Vec<String>,
    /// Override whether BOS token is prepended (`None` uses tokenizer default).
    pub add_bos: Option<bool>,
    /// Enforce valid JSON object/array output via incremental grammar masking (`response_format: json_object`).
    pub json_mode: bool,
}

impl Default for GenerationParams {
    fn default() -> Self {
        Self {
            max_tokens: 128,
            sampling: SamplingParams::default(),
            stop_sequences: Vec::new(),
            add_bos: None,
            json_mode: false,
        }
    }
}

/// Reason why autoregressive generation terminated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    EndOfSequence,
    MaxTokens,
    StopSequence,
    ContextLimit,
    Cancelled,
}

impl StopReason {
    /// OpenAI API `finish_reason` string.
    pub fn as_openai_reason(self) -> &'static str {
        match self {
            Self::EndOfSequence | Self::StopSequence | Self::Cancelled => "stop",
            Self::MaxTokens | Self::ContextLimit => "length",
        }
    }
}

/// Incremental token event delivered to streaming callbacks.
#[derive(Debug, Clone)]
pub struct GeneratedToken {
    pub id: u32,
    pub text: String,
    pub index: usize,
}

/// End-to-end performance and I/O telemetry for one generation call.
#[derive(Debug, Clone)]
pub struct GenerationStats {
    pub text: String,
    pub prompt_tokens: usize,
    /// Number of prompt tokens served directly from the prefix KV-cache without re-computing.
    pub prefix_cache_tokens: usize,
    pub generated_tokens: usize,
    pub stop_reason: StopReason,
    pub prefill_duration: Duration,
    pub decode_duration: Duration,
    pub total_duration: Duration,
    pub nvme_bytes_read: u64,
    pub moe_cache_hits: u64,
    pub moe_cache_misses: u64,
}

impl GenerationStats {
    pub fn prefill_tok_per_sec(&self) -> f64 {
        let secs = self.prefill_duration.as_secs_f64();
        let evaluated = self.prompt_tokens.saturating_sub(self.prefix_cache_tokens);
        if secs <= 0.0 {
            0.0
        } else {
            evaluated.max(1) as f64 / secs
        }
    }

    pub fn decode_tok_per_sec(&self) -> f64 {
        let secs = self.decode_duration.as_secs_f64();
        if secs <= 0.0 {
            0.0
        } else {
            self.generated_tokens as f64 / secs
        }
    }
}

struct GlobalWeights {
    token_embd_bytes: Vec<u8>,
    token_embd_type: GgmlType,
    output_norm_bytes: Vec<u8>,
    output_norm_type: GgmlType,
    /// `None` indicates weight tying (`output.weight` shares `token_embd.weight`).
    output_bytes: Option<Vec<u8>>,
    output_type: GgmlType,
    vocab_size: usize,
    hidden_dim: usize,
    tied_embeddings: bool,
}

impl GlobalWeights {
    fn lm_head_bytes(&self) -> &[u8] {
        self.output_bytes
            .as_deref()
            .unwrap_or(self.token_embd_bytes.as_slice())
    }
}

/// Complete end-to-end Cipanion inference runtime for dense and MoE GGUF models.
pub struct CipanionRuntime {
    profile: RuntimeProfile,
    model_path: PathBuf,
    model_id: String,
    index: Arc<GgufIndex>,
    layout: Arc<ModelLayout>,
    hardware: HardwareProfile,
    plan: ExecutionPlan,
    tokenizer: Tokenizer,
    globals: GlobalWeights,
    layer_ids: Vec<u32>,
    keep_layers_warm: bool,
    prefetcher: LayerPrefetcher,
    moe_store: Option<MoeExpertStore>,
    vision: Option<VisionProjector>,
    engine: ComputeEngine,
    kv_cache: KvCache,
    cached_tokens: Vec<u32>,
    scratch: TransformerScratch,
    hidden: Vec<f32>,
    logits: Vec<f32>,
    max_seq_len: usize,
}

impl CipanionRuntime {
    /// Opens a GGUF model, auto-profiles host hardware, plans 3-tier memory placement,
    /// loads tokenizer & global tensors, and initializes async NVMe/MoE streamers.
    pub fn open<P: AsRef<Path>>(path: P, config: RuntimeConfig) -> Result<Self> {
        let model_path = path.as_ref().to_path_buf();
        let index = Arc::new(GgufIndex::from_file(&model_path, &ParseOptions::default())?);
        let layout = Arc::new(ModelLayout::from_gguf(&index));

        if layout.layers.is_empty() {
            return Err(RuntimeError::InvalidConfig(
                "GGUF file contains no Transformer blocks (`blk.{i}.*`)",
            ));
        }

        let arch = &layout.arch;
        let hidden_dim = arch
            .embedding_length
            .ok_or(RuntimeError::InvalidConfig(
                "GGUF missing `{arch}.embedding_length`",
            ))? as usize;
        let n_heads = arch
            .head_count
            .ok_or(RuntimeError::InvalidConfig(
                "GGUF missing `{arch}.attention.head_count`",
            ))? as usize;
        let n_kv_heads = arch.head_count_kv.unwrap_or(n_heads as u32) as usize;
        let head_dim = arch.effective_head_dim().ok_or(RuntimeError::InvalidConfig(
            "embedding_length must be divisible by head_count or key_length must be set",
        ))?;

        let model_ctx = arch.context_length.unwrap_or(4096) as usize;
        let max_seq_len = config
            .context_len
            .unwrap_or_else(|| model_ctx.min(4096))
            .clamp(1, model_ctx.max(1));

        let mut sched_cfg = config.scheduler.clone();
        sched_cfg.kv_cache_context_len = Some(max_seq_len as u32);
        let hardware = HardwareProfile::detect();
        let plan = plan_execution(&layout, &hardware, &sched_cfg);

        // Load global tensors (`token_embd.weight`, `output_norm.weight`, optional `output.weight`).
        let reader = GgufFileReader::open(&model_path, AccessPattern::Sequential)?;
        let globals = load_global_weights(&reader, &index, hidden_dim)?;

        // Load tokenizer from GGUF metadata (or fallback if absent in minimal/synthetic models).
        let tokenizer = match Tokenizer::from_gguf_file(&model_path, &index) {
            Ok(tok) => tok,
            Err(_) => Tokenizer::fallback(globals.vocab_size)?,
        };

        let layer_ids: Vec<u32> = layout.layers.iter().map(|l| l.layer_index).collect();
        let has_moe_layers = layout.layers.iter().any(|l| l.has_moe_experts());

        let effective_ring_slots = match config.ring_slots {
            Some(s) => s.max(1),
            None if plan.vram_ring_slots == 0 => layer_ids.len().max(1),
            None => plan.vram_ring_slots.max(2),
        };
        let keep_layers_warm = effective_ring_slots >= layer_ids.len();

        let prefetch_cfg = PrefetchConfig {
            ring_slots: effective_ring_slots,
            io_workers: config.io_workers.clamp(1, 8),
            evict_os_page_cache: config.evict_os_page_cache && !keep_layers_warm,
            read_filter: if has_moe_layers {
                LayerReadFilter::NonExpertOnly
            } else {
                LayerReadFilter::All
            },
            ..PrefetchConfig::default()
        };
        let prefetcher = LayerPrefetcher::open(&model_path, &index, &layout, prefetch_cfg)?;

        let moe_store = if has_moe_layers {
            let default_budget = if plan.moe_cache_budget_bytes > 0 {
                plan.moe_cache_budget_bytes
            } else {
                256 * 1024 * 1024
            };
            let budget = config.moe_cache_bytes.unwrap_or(default_budget);
            Some(MoeExpertStore::open(
                &model_path,
                Arc::clone(&index),
                Arc::clone(&layout),
                budget,
            )?)
        } else {
            None
        };

        let engine = ComputeEngine::new(ComputeConfig {
            num_threads: config.num_threads,
            use_gpu: config.use_gpu,
            gpu_min_ops: config.gpu_min_ops,
            ..ComputeConfig::default()
        });

        let kv_cache = KvCache::new(KvCacheConfig {
            n_layers: layer_ids.len(),
            n_kv_heads,
            head_dim,
            max_seq_len,
            precision: config.kv_precision,
        })?;

        let vocab_size = globals.vocab_size;
        let scratch = TransformerScratch::for_arch(arch, max_seq_len);
        let model_id = arch
            .model_name
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                model_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("cipanion-model")
                    .to_owned()
            });

        let vision = match config.mmproj_path.or_else(|| find_companion_mmproj(&model_path)) {
            Some(mm_path) => VisionProjector::open(&mm_path).ok(),
            None => None,
        };

        Ok(Self {
            profile: config.profile,
            model_path,
            model_id,
            index,
            layout,
            hardware,
            plan,
            tokenizer,
            globals,
            layer_ids,
            keep_layers_warm,
            prefetcher,
            moe_store,
            vision,
            engine,
            kv_cache,
            cached_tokens: Vec::with_capacity(max_seq_len),
            scratch,
            hidden: vec![0.0; hidden_dim],
            logits: vec![0.0; vocab_size],
            max_seq_len,
        })
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn vision_meta(&self) -> Option<&VisionProjectorMeta> {
        self.vision.as_ref().map(VisionProjector::meta)
    }

    pub fn attach_vision_projector<P: AsRef<Path>>(&mut self, path: P) -> Result<()> {
        self.vision = Some(VisionProjector::open(path)?);
        Ok(())
    }

    pub fn profile(&self) -> RuntimeProfile {
        self.profile
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn arch(&self) -> &ModelArchMeta {
        &self.layout.arch
    }

    pub fn hardware(&self) -> &HardwareProfile {
        &self.hardware
    }

    pub fn execution_plan(&self) -> &ExecutionPlan {
        &self.plan
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn compute_engine(&self) -> &ComputeEngine {
        &self.engine
    }

    pub fn kv_cache_bytes(&self) -> usize {
        self.kv_cache.memory_bytes()
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn tied_embeddings(&self) -> bool {
        self.globals.tied_embeddings
    }

    pub fn keep_layers_warm(&self) -> bool {
        self.keep_layers_warm
    }

    pub fn stream_telemetry(&self) -> StreamTelemetry {
        self.prefetcher.telemetry()
    }

    /// Number of token positions currently resident in the prefix KV-cache.
    pub fn cached_token_count(&self) -> usize {
        self.cached_tokens.len()
    }

    /// Clears the KV-cache and prefix token history.
    pub fn clear_kv_cache(&mut self) {
        self.kv_cache.clear();
        self.cached_tokens.clear();
    }

    /// Runs one forward pass for `token_id` at sequence position `pos`.
    ///
    /// When `compute_logits` is `false` (intermediate prompt prefill tokens), skips the final
    /// `output.weight` projection while still populating every layer's KV-cache.
    pub fn forward_token(&mut self, token_id: u32, pos: usize, compute_logits: bool) -> Result<()> {
        if pos < self.cached_tokens.len() {
            self.cached_tokens.truncate(pos);
            self.kv_cache.truncate(pos);
        }

        let clamped_id = if (token_id as usize) < self.globals.vocab_size {
            token_id as usize
        } else {
            0
        };

        dequantize_embedding_row(
            &self.globals.token_embd_bytes,
            self.globals.token_embd_type,
            self.globals.hidden_dim,
            clamped_id,
            &mut self.hidden,
        )?;
        if self.layout.arch.scales_embeddings() {
            let scale = (self.globals.hidden_dim as f32).sqrt();
            for v in &mut self.hidden {
                *v *= scale;
            }
        }

        if let Some(&first_layer) = self.layer_ids.first() {
            let _ = self.prefetcher.prefetch_layer(first_layer)?;
        }

        let arch = &self.layout.arch;
        let eps = arch.rms_norm_eps.unwrap_or(1e-5);

        for (step, &layer_id) in self.layer_ids.iter().enumerate() {
            let loaded = self.prefetcher.take_layer(layer_id)?;
            if let Some(&next_id) = self.layer_ids.get(step + 1) {
                let _ = self.prefetcher.prefetch_layer(next_id)?;
            }

            let res = forward_layer(
                &self.engine,
                &self.index,
                arch,
                &loaded,
                pos,
                &mut self.hidden,
                &mut self.kv_cache,
                self.moe_store.as_mut(),
                &mut self.scratch,
            );
            let release_res = self.prefetcher.release_layer(loaded, self.keep_layers_warm);
            res?;
            release_res?;
        }

        if compute_logits {
            forward_lm_head_with_softcap(
                &self.engine,
                &self.hidden,
                &self.globals.output_norm_bytes,
                self.globals.output_norm_type,
                self.globals.lm_head_bytes(),
                self.globals.output_type,
                self.globals.vocab_size,
                eps,
                arch.final_logit_softcapping,
                &mut self.scratch,
                &mut self.logits,
            )?;
        }

        if pos == self.cached_tokens.len() {
            self.cached_tokens.push(token_id);
        }

        Ok(())
    }

    /// Runs the Transformer block stack over a precomputed embedding matrix
    /// `hidden_batch` (`batch_size * hidden_dim`) at sequence positions `start_pos..start_pos + batch_size`.
    ///
    /// Used by both text batched prefill and multimodal vision embedding injection.
    pub fn forward_embeddings_batch(
        &mut self,
        hidden_batch: &mut [f32],
        start_pos: usize,
        compute_last_logits: bool,
    ) -> Result<()> {
        let hidden_dim = self.globals.hidden_dim;
        if hidden_batch.is_empty() || hidden_dim == 0 || hidden_batch.len() % hidden_dim != 0 {
            return Err(RuntimeError::InvalidConfig(
                "hidden_batch length must be a positive multiple of hidden_dim",
            ));
        }
        let batch_size = hidden_batch.len() / hidden_dim;

        if start_pos < self.cached_tokens.len() {
            self.cached_tokens.truncate(start_pos);
            self.kv_cache.truncate(start_pos);
        }

        if let Some(&first_layer) = self.layer_ids.first() {
            let _ = self.prefetcher.prefetch_layer(first_layer)?;
        }

        let arch = &self.layout.arch;
        let eps = arch.rms_norm_eps.unwrap_or(1e-5);

        for (step, &layer_id) in self.layer_ids.iter().enumerate() {
            let loaded = self.prefetcher.take_layer(layer_id)?;
            if let Some(&next_id) = self.layer_ids.get(step + 1) {
                let _ = self.prefetcher.prefetch_layer(next_id)?;
            }

            let res = forward_layer_batch(
                &self.engine,
                &self.index,
                arch,
                &loaded,
                start_pos,
                batch_size,
                hidden_batch,
                &mut self.kv_cache,
                self.moe_store.as_mut(),
                &mut self.scratch,
            );
            let release_res = self.prefetcher.release_layer(loaded, self.keep_layers_warm);
            res?;
            release_res?;
        }

        let last_hidden = &hidden_batch[(batch_size - 1) * hidden_dim..batch_size * hidden_dim];
        self.hidden.copy_from_slice(last_hidden);

        if compute_last_logits {
            forward_lm_head_with_softcap(
                &self.engine,
                &self.hidden,
                &self.globals.output_norm_bytes,
                self.globals.output_norm_type,
                self.globals.lm_head_bytes(),
                self.globals.output_type,
                self.globals.vocab_size,
                eps,
                arch.final_logit_softcapping,
                &mut self.scratch,
                &mut self.logits,
            )?;
        }

        Ok(())
    }

    /// Executes a Layer-Major Batched Prefill pass for `tokens` at sequence positions
    /// `start_pos..start_pos + tokens.len()`.
    ///
    /// Streams each Transformer layer from NVMe/RAM **once** across the entire token batch and
    /// uses [`ComputeEngine::matmul`] to amortize weight memory bandwidth and thread syncs.
    pub fn forward_tokens_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        compute_last_logits: bool,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        if tokens.len() == 1 {
            return self.forward_token(tokens[0], start_pos, compute_last_logits);
        }

        let batch_size = tokens.len();
        let hidden_dim = self.globals.hidden_dim;
        let mut hidden_batch = vec![0.0f32; batch_size * hidden_dim];
        self.embed_tokens_into(tokens, &mut hidden_batch)?;
        self.forward_embeddings_batch(&mut hidden_batch, start_pos, compute_last_logits)?;

        if start_pos == self.cached_tokens.len() {
            self.cached_tokens.extend_from_slice(tokens);
        }

        Ok(())
    }

    fn embed_tokens_into(&self, tokens: &[u32], dst_batch: &mut [f32]) -> Result<()> {
        let hidden_dim = self.globals.hidden_dim;
        let embd_scale = if self.layout.arch.scales_embeddings() {
            (hidden_dim as f32).sqrt()
        } else {
            1.0
        };
        for (b, &token_id) in tokens.iter().enumerate() {
            let clamped_id = if (token_id as usize) < self.globals.vocab_size {
                token_id as usize
            } else {
                0
            };
            let dst = &mut dst_batch[b * hidden_dim..(b + 1) * hidden_dim];
            dequantize_embedding_row(
                &self.globals.token_embd_bytes,
                self.globals.token_embd_type,
                hidden_dim,
                clamped_id,
                dst,
            )?;
            if embd_scale != 1.0 {
                for v in dst {
                    *v *= embd_scale;
                }
            }
        }
        Ok(())
    }

    /// Generates text from a raw `prompt`, invoking `on_token` for every emitted piece.
    ///
    /// Return `false` from `on_token` to cancel generation early (e.g., client disconnect).
    pub fn generate<F>(
        &mut self,
        prompt: &str,
        params: &GenerationParams,
        on_token: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(&GeneratedToken) -> bool,
    {
        let mut prompt_tokens = self.tokenizer.encode(prompt, params.add_bos);
        if prompt_tokens.is_empty() {
            prompt_tokens.push(self.tokenizer.bos_token_id().unwrap_or(0));
        }
        self.generate_from_tokens(&prompt_tokens, params, on_token)
    }

    /// Formats OpenAI-style chat messages using the model's template and runs generation.
    pub fn generate_chat<F>(
        &mut self,
        messages: &[ChatMessage],
        params: &GenerationParams,
        on_token: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(&GeneratedToken) -> bool,
    {
        let prompt = self
            .tokenizer
            .format_chat_prompt(&self.layout.arch.architecture, messages);
        self.generate(&prompt, params, on_token)
    }

    /// Formats multimodal OpenAI-style chat messages (text + base64 images), encodes attached
    /// images on-demand through the companion `mmproj.gguf` Vision Encoder, injects their visual
    /// embeddings into the prefill pass, and generates text autoregressively.
    pub fn generate_multimodal_chat<F>(
        &mut self,
        messages: &[MultimodalMessage],
        params: &GenerationParams,
        on_token: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(&GeneratedToken) -> bool,
    {
        let has_images = messages.iter().any(|m| !m.images.is_empty());
        if !has_images {
            let text_only: Vec<ChatMessage> = messages
                .iter()
                .map(|m| ChatMessage {
                    role: m.role,
                    content: m.content.clone(),
                })
                .collect();
            return self.generate_chat(&text_only, params, on_token);
        }

        let Some(vision) = self.vision.as_ref() else {
            return Err(RuntimeError::Http(
                "active model has no vision projector (mmproj.gguf) loaded; switch to a Vision model (e.g. SmolVLM 256M/500M or Gemma 3 4B Vision) in Model Hub"
                    .to_owned(),
            ));
        };

        let total_start = Instant::now();
        let io_before = self.total_nvme_bytes();
        let (moe_hits_before, moe_misses_before) = self.moe_cache_counters();

        let (formatted, image_urls) = self
            .tokenizer
            .format_multimodal_prompt(&self.layout.arch.architecture, messages);

        // 1. Encode all attached images on-demand (streams mmproj weights, then releases RAM/VRAM).
        let hidden_dim = self.globals.hidden_dim;
        let mut encoded_images: Vec<(Vec<f32>, usize)> = Vec::with_capacity(image_urls.len());
        for url in &image_urls {
            let (emb, n_vis) = vision.encode_data_url(&self.engine, url, hidden_dim)?;
            encoded_images.push((emb, n_vis));
        }

        // 2. Interleave text token embeddings and visual embeddings at sentinel boundaries.
        let mut combined_embds: Vec<f32> = Vec::new();
        let mut combined_ids: Vec<u32> = Vec::new();
        let mut segments = formatted.split(IMAGE_PLACEHOLDER_SENTINEL);
        let mut is_first_seg = true;

        for (img_idx, (vis_emb, n_vis)) in encoded_images.into_iter().enumerate() {
            if let Some(seg) = segments.next() {
                let add_bos = if is_first_seg { params.add_bos } else { Some(false) };
                is_first_seg = false;
                let toks = self.tokenizer.encode(seg, add_bos);
                if !toks.is_empty() {
                    let start = combined_embds.len();
                    combined_embds.resize(start + toks.len() * hidden_dim, 0.0);
                    self.embed_tokens_into(&toks, &mut combined_embds[start..])?;
                    combined_ids.extend_from_slice(&toks);
                }
            }
            combined_embds.extend_from_slice(&vis_emb);
            // Sentinel ID so repeat-penalty & prefix cache don't collide with real vocab tokens.
            combined_ids.resize(combined_ids.len() + n_vis, u32::MAX - (img_idx as u32));
        }
        for tail_seg in segments {
            let add_bos = if is_first_seg { params.add_bos } else { Some(false) };
            is_first_seg = false;
            let toks = self.tokenizer.encode(tail_seg, add_bos);
            if !toks.is_empty() {
                let start = combined_embds.len();
                combined_embds.resize(start + toks.len() * hidden_dim, 0.0);
                self.embed_tokens_into(&toks, &mut combined_embds[start..])?;
                combined_ids.extend_from_slice(&toks);
            }
        }

        let mut total_positions = combined_ids.len();
        if total_positions == 0 {
            return Err(RuntimeError::InvalidConfig(
                "multimodal prompt produced zero tokens",
            ));
        }
        if total_positions > self.max_seq_len {
            let drop_n = total_positions - self.max_seq_len;
            combined_embds.drain(0..drop_n * hidden_dim);
            combined_ids.drain(0..drop_n);
            total_positions = self.max_seq_len;
        }

        // 3. Clear KV-cache and run chunked Layer-Major Batched Prefill over the multimodal embeddings.
        self.clear_kv_cache();
        let prefill_start = Instant::now();
        const PREFILL_BATCH_CHUNK: usize = 64;
        let mut chunk_start = 0usize;
        while chunk_start < total_positions {
            let chunk_end = (chunk_start + PREFILL_BATCH_CHUNK).min(total_positions);
            let is_last = chunk_end == total_positions;
            let slice = &mut combined_embds[chunk_start * hidden_dim..chunk_end * hidden_dim];
            self.forward_embeddings_batch(slice, chunk_start, is_last)?;
            self.cached_tokens
                .extend_from_slice(&combined_ids[chunk_start..chunk_end]);
            chunk_start = chunk_end;
        }
        let prefill_duration = prefill_start.elapsed();

        // 4. Autoregressive text decode from the populated multimodal KV-cache.
        let text_history: Vec<u32> = combined_ids
            .into_iter()
            .filter(|&id| (id as usize) < self.globals.vocab_size)
            .collect();
        self.run_decode_loop(
            text_history,
            total_positions,
            0,
            prefill_duration,
            total_start,
            io_before,
            moe_hits_before,
            moe_misses_before,
            params,
            on_token,
        )
    }

    /// Computes an L2-normalized dense text embedding vector (`Vec<f32>`) and prompt token count
    /// for `text` (supporting OpenAI `POST /v1/embeddings` on EmbeddingGemma, Qwen3-Embedding, or
    /// any loaded GGUF model).
    pub fn embed(&mut self, text: &str) -> Result<(Vec<f32>, usize)> {
        let mut tokens = self.tokenizer.encode(text, None);
        if tokens.is_empty() {
            tokens.push(self.tokenizer.bos_token_id().unwrap_or(0));
        }
        if tokens.len() > self.max_seq_len {
            tokens.truncate(self.max_seq_len);
        }
        let prompt_len = tokens.len();
        self.clear_kv_cache();
        self.forward_tokens_batch(&tokens, 0, false)?;

        let hidden_dim = self.globals.hidden_dim;
        let eps = self.layout.arch.rms_norm_eps.unwrap_or(1e-5);
        self.scratch.tmp_1d.resize(hidden_dim, 0.0);
        dequantize_row(
            &self.globals.output_norm_bytes,
            self.globals.output_norm_type,
            &mut self.scratch.tmp_1d,
        )?;
        let mut out = vec![0.0f32; hidden_dim];
        rms_norm(&mut out, &self.hidden, &self.scratch.tmp_1d, eps)?;

        let norm = out.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for v in &mut out {
                *v *= inv;
            }
        }
        self.clear_kv_cache();
        Ok((out, prompt_len))
    }

    /// Generates autoregressive tokens starting from pre-tokenized `prompt_tokens`.
    ///
    /// Automatically detects and reuses any common prefix already present in the KV-cache,
    /// evaluating at least the final prompt token to produce fresh vocabulary logits.
    pub fn generate_from_tokens<F>(
        &mut self,
        prompt_tokens: &[u32],
        params: &GenerationParams,
        on_token: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(&GeneratedToken) -> bool,
    {
        let total_start = Instant::now();
        let io_before = self.total_nvme_bytes();
        let (moe_hits_before, moe_misses_before) = self.moe_cache_counters();

        // Keep the tail of the prompt if it exceeds max_seq_len.
        let prompt_slice = if prompt_tokens.len() > self.max_seq_len {
            &prompt_tokens[prompt_tokens.len() - self.max_seq_len..]
        } else {
            prompt_tokens
        };
        if prompt_slice.is_empty() {
            return Err(RuntimeError::InvalidConfig(
                "prompt token sequence cannot be empty",
            ));
        }

        // Prefix KV-cache matching: reuse `0..prefix_reuse` and always evaluate at least the last prompt token.
        let common_prefix = self
            .cached_tokens
            .iter()
            .zip(prompt_slice.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let prefix_reuse = common_prefix.min(prompt_slice.len().saturating_sub(1));
        self.cached_tokens.truncate(prefix_reuse);
        self.kv_cache.truncate(prefix_reuse);

        // 1. Layer-Major Batched Prompt Prefill for uncached suffix tokens.
        let prefill_start = Instant::now();
        let uncached = &prompt_slice[prefix_reuse..];
        const PREFILL_BATCH_CHUNK: usize = 64;
        let mut chunk_start = 0usize;
        while chunk_start < uncached.len() {
            let chunk_end = (chunk_start + PREFILL_BATCH_CHUNK).min(uncached.len());
            let is_last_chunk = chunk_end == uncached.len();
            self.forward_tokens_batch(
                &uncached[chunk_start..chunk_end],
                prefix_reuse + chunk_start,
                is_last_chunk,
            )?;
            chunk_start = chunk_end;
        }
        let prefill_duration = prefill_start.elapsed();

        // 2. Autoregressive decode loop.
        self.run_decode_loop(
            prompt_slice.to_vec(),
            prompt_slice.len(),
            prefix_reuse,
            prefill_duration,
            total_start,
            io_before,
            moe_hits_before,
            moe_misses_before,
            params,
            on_token,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_decode_loop<F>(
        &mut self,
        mut all_tokens: Vec<u32>,
        prompt_tokens: usize,
        prefix_reuse: usize,
        prefill_duration: Duration,
        total_start: Instant,
        io_before: u64,
        moe_hits_before: u64,
        moe_misses_before: u64,
        params: &GenerationParams,
        mut on_token: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(&GeneratedToken) -> bool,
    {
        let decode_start = Instant::now();
        let mut sampler = Sampler::new(params.sampling);
        let mut json_constraint = if params.json_mode {
            Some(JsonConstraint::new())
        } else {
            None
        };
        let mut masked_logits: Vec<f32> = Vec::new();
        let mut decoder = Utf8StreamDecoder::new();
        let mut generated_text = String::new();
        let mut generated_tokens = 0usize;
        let mut pos = prompt_tokens;
        let mut stop_reason = StopReason::MaxTokens;

        while generated_tokens < params.max_tokens {
            if pos >= self.max_seq_len {
                stop_reason = StopReason::ContextLimit;
                break;
            }

            let next_tok = if let Some(ref jc) = json_constraint {
                if jc.is_complete() {
                    stop_reason = StopReason::EndOfSequence;
                    break;
                }
                masked_logits.resize(self.logits.len(), f32::NEG_INFINITY);
                let mut any_valid = false;
                for (tid, (&logit, dst)) in self.logits.iter().zip(masked_logits.iter_mut()).enumerate()
                {
                    let tid_u32 = tid as u32;
                    if self.tokenizer.is_stop_token(tid_u32) {
                        *dst = if jc.is_complete() {
                            logit
                        } else {
                            f32::NEG_INFINITY
                        };
                    } else {
                        let bytes = self.tokenizer.token_to_bytes(tid_u32, true);
                        if !bytes.is_empty() && jc.accepts_bytes(&bytes) {
                            *dst = logit;
                            any_valid = true;
                        } else {
                            *dst = f32::NEG_INFINITY;
                        }
                    }
                }
                if any_valid {
                    sampler.sample(&masked_logits, &all_tokens)
                } else {
                    sampler.sample(&self.logits, &all_tokens)
                }
            } else {
                sampler.sample(&self.logits, &all_tokens)
            };
            if self.tokenizer.is_stop_token(next_tok) {
                stop_reason = StopReason::EndOfSequence;
                break;
            }

            let raw_bytes = self.tokenizer.token_to_bytes(next_tok, true);
            if let Some(ref mut jc) = json_constraint {
                jc.advance(&raw_bytes);
            }
            let mut delta = decoder.push_bytes(&raw_bytes);

            let mut matched_stop = false;
            if !params.stop_sequences.is_empty() && !delta.is_empty() {
                let candidate = format!("{generated_text}{delta}");
                for stop in &params.stop_sequences {
                    if !stop.is_empty() && candidate.ends_with(stop.as_str()) {
                        let keep_len = candidate.len().saturating_sub(stop.len());
                        let trimmed_delta = if keep_len >= generated_text.len() {
                            candidate[generated_text.len()..keep_len].to_owned()
                        } else {
                            String::new()
                        };
                        delta = trimmed_delta;
                        matched_stop = true;
                        break;
                    }
                }
            }

            generated_text.push_str(&delta);
            all_tokens.push(next_tok);
            let token_index = generated_tokens;
            generated_tokens += 1;

            if !delta.is_empty() {
                let event = GeneratedToken {
                    id: next_tok,
                    text: delta,
                    index: token_index,
                };
                if !on_token(&event) {
                    stop_reason = StopReason::Cancelled;
                    break;
                }
            }

            if matched_stop {
                stop_reason = StopReason::StopSequence;
                break;
            }

            if generated_tokens >= params.max_tokens {
                stop_reason = StopReason::MaxTokens;
                break;
            }
            if pos >= self.max_seq_len {
                stop_reason = StopReason::ContextLimit;
                break;
            }

            self.forward_token(next_tok, pos, true)?;
            pos += 1;
        }

        let tail = decoder.flush();
        if !tail.is_empty() {
            generated_text.push_str(&tail);
            let event = GeneratedToken {
                id: all_tokens.last().copied().unwrap_or(0),
                text: tail,
                index: generated_tokens,
            };
            let _ = on_token(&event);
        }

        let decode_duration = decode_start.elapsed();
        let total_duration = total_start.elapsed();
        let io_after = self.total_nvme_bytes();
        let (moe_hits_after, moe_misses_after) = self.moe_cache_counters();

        Ok(GenerationStats {
            text: generated_text,
            prompt_tokens,
            prefix_cache_tokens: prefix_reuse,
            generated_tokens,
            stop_reason,
            prefill_duration,
            decode_duration,
            total_duration,
            nvme_bytes_read: io_after.saturating_sub(io_before),
            moe_cache_hits: moe_hits_after.saturating_sub(moe_hits_before),
            moe_cache_misses: moe_misses_after.saturating_sub(moe_misses_before),
        })
    }

    fn total_nvme_bytes(&self) -> u64 {
        let layer_bytes = self.prefetcher.telemetry().total_bytes_read;
        let moe_bytes = self
            .moe_store
            .as_ref()
            .map_or(0, |s| s.io_stats().bytes_read_from_disk);
        layer_bytes.saturating_add(moe_bytes)
    }

    fn moe_cache_counters(&self) -> (u64, u64) {
        self.moe_store.as_ref().map_or((0, 0), |s| {
            let stats = s.io_stats();
            (stats.cache_hits, stats.disk_reads)
        })
    }
}

fn load_global_weights(
    reader: &GgufFileReader,
    index: &GgufIndex,
    expected_hidden: usize,
) -> Result<GlobalWeights> {
    let embd_t = index
        .tensor("token_embd.weight")
        .ok_or(RuntimeError::MissingTensor("token_embd.weight"))?;
    let embd_shape = embd_t.shape();
    if embd_shape.len() < 2 {
        return Err(RuntimeError::InvalidConfig(
            "token_embd.weight must be a 2D tensor [hidden_dim, vocab_size]",
        ));
    }
    let hidden_dim = embd_shape[0] as usize;
    let vocab_size = embd_shape[1] as usize;
    if hidden_dim != expected_hidden {
        return Err(RuntimeError::InvalidConfig(
            "token_embd.weight dimension 0 does not match embedding_length",
        ));
    }
    let token_embd_bytes = read_tensor_vec(reader, embd_t)?;

    let norm_t = index
        .tensor("output_norm.weight")
        .ok_or(RuntimeError::MissingTensor("output_norm.weight"))?;
    let output_norm_bytes = read_tensor_vec(reader, norm_t)?;

    let (output_bytes, output_type, tied_embeddings) = if let Some(out_t) =
        index.tensor("output.weight")
    {
        (Some(read_tensor_vec(reader, out_t)?), out_t.dtype, false)
    } else {
        (None, embd_t.dtype, true)
    };

    Ok(GlobalWeights {
        token_embd_bytes,
        token_embd_type: embd_t.dtype,
        output_norm_bytes,
        output_norm_type: norm_t.dtype,
        output_bytes,
        output_type,
        vocab_size,
        hidden_dim,
        tied_embeddings,
    })
}

fn read_tensor_vec(reader: &GgufFileReader, tensor: &TensorInfo) -> Result<Vec<u8>> {
    let len = usize::try_from(tensor.byte_size)
        .map_err(|_| RuntimeError::InvalidConfig("global tensor byte_size exceeds usize"))?;
    let mut buf = vec![0u8; len];
    reader.read_tensor(tensor, &mut buf)?;
    Ok(buf)
}
