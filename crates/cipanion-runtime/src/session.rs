//! End-to-end streaming inference session wiring GGUF index, 3-tier scheduler, NVMe prefetcher,
//! MoE expert store, CPU SIMD compute engine, KV-cache, tokenizer, and sampler.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use cipanion_compute::{
    ComputeConfig, ComputeEngine, CudaHpcStats, ForwardLayerContext, GgmlType, GpuKvMode,
    GpuLmHeadParams, GpuMatrixRef, GpuVectorRef, KvCache, KvCacheConfig, KvCachePrecision,
    KvShiftRopeParams, LoraAdapter, LoraAdapterStack, RadixCacheStats, RadixPrefixKvCache,
    RecurrentStateCache, RopeStyle, SparseIndexerCache, TransformerScratch,
    can_use_multi_slot_dense_batch, compute_ple_ngram_row_indices, dequantize_embedding_row,
    dequantize_row, forward_bidirectional_layer, forward_bidirectional_layer_packed,
    forward_layer_batch_ex, forward_layer_ex,
    forward_layer_gpu_resident, forward_layer_gpu_resident_at_kv_base,
    forward_layer_gpu_resident_moe, forward_layer_gpu_resident_multi_slot,
    forward_layer_multi_slot_batch, forward_lm_head_with_softcap, hc_apply_head_low_rank,
    hc_apply_head_sinkhorn, is_supported_quant, quant::row_byte_size,
    resolve_expert_ffn_weights, rms_norm, rope_scaling_for_arch, softcap_logits_inplace,
};
use cipanion_core::{
    GgufIndex, LayerTensorRole, ModelArchMeta, ModelLayout, ParseOptions, TensorInfo,
    is_auxiliary_draft_arch,
};
use cipanion_io_streamer::{
    AccessPattern, GgufFileReader, HotExpertProfile, LayerPrefetcher, LayerReadFilter,
    MoeExpertStore, MoeStoreIoStats, PrefetchConfig, StreamTelemetry,
};
use cipanion_scheduler::{ExecutionPlan, HardwareProfile, SchedulerConfig, plan_execution};

use crate::dflash::DFlashDraftEngine;
use crate::error::{Result, RuntimeError};

/// Outcome of the intelligent KV-preserving LLM RAG query router & formalizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RagRewriteOutcome {
    /// The message is casual chitchat, emotion, reaction, or general conversation that does NOT
    /// require searching project documents (e.g. `"malas"`, `"penat la"`, `"ok faham"`).
    SkipRag,
    /// The message is a project-relevant question rewritten into formal search terms.
    Rewritten(String),
    /// No rewrite was needed or produced.
    Unchanged,
}
use crate::grammar::{JsonSchemaConstraint, StructuredOutputConstraint};
use crate::json::JsonValue;
use crate::model_hub::find_companion_mmproj;
use crate::mtp::NativeMtpEngine;
use crate::sampler::{JsonConstraint, Sampler, SamplingParams};
use crate::tokenizer::{
    ChatMessage, ChatRole, IMAGE_PLACEHOLDER_SENTINEL, MultimodalMessage, Tokenizer,
    Utf8StreamDecoder,
};
use crate::vision::{VisionProjector, VisionProjectorMeta};

/// Edition / hardware tuning profile controlling memory headroom, KV-cache precision,
/// NVMe streaming aggressiveness, and GPU offload thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RuntimeProfile {
    /// **Cipanion Edge / Tiny** for robotics, Jetson, Raspberry Pi, and constrained memory:
    /// `Q4_0` KV-cache, 1024 default context, 1-slot NVMe ring, 1 I/O worker, 35% OS RAM headroom.
    Edge,
    /// **Cipanion Lite / Eco** for everyday 4–8 GB RAM PCs without discrete GPUs:
    /// `Q8_0` KV-cache (75% savings), 2048 default context, strict 2-slot NVMe ring, 30% OS RAM headroom.
    Eco,
    /// **Cipanion Universal / Balanced** (default):
    /// `F16` KV-cache, 4096 default context, auto 3-tier VRAM/RAM/NVMe + GPU offload.
    #[default]
    Balanced,
    /// **Cipanion Enterprise / HPC / Server** for workstations, servers, and data centers:
    /// up to 8192 default context, 4 parallel NVMe I/O workers, warm OS cache, aggressive GPU offload.
    Hpc,
}

impl RuntimeProfile {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "edge" | "tiny" | "robot" | "embedded" => Some(Self::Edge),
            "eco" | "lite" | "low-ram" | "portable" => Some(Self::Eco),
            "balanced" | "universal" | "default" | "standard" => Some(Self::Balanced),
            "hpc" | "enterprise" | "perf" | "datacenter" | "performance" | "server"
            | "mega" | "workstation" | "vllm" => Some(Self::Hpc),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Edge => "edge",
            Self::Eco => "eco",
            Self::Balanced => "balanced",
            Self::Hpc => "hpc",
        }
    }

    /// Selects the safest, fastest runtime profile automatically for `hw`, protecting low-RAM
    /// and GPU-less devices (e.g., 4 GB RAM laptops -> `Edge`, 8 GB GPU-less laptops -> `Eco`).
    pub fn recommended_for_hardware(hw: &HardwareProfile) -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        if hw.total_vram_bytes() == 0 {
            if hw.ram_total_bytes <= 5 * GIB {
                Self::Edge
            } else if hw.ram_total_bytes <= 9 * GIB {
                Self::Eco
            } else {
                Self::Balanced
            }
        } else if hw.ram_total_bytes <= 5 * GIB {
            Self::Eco
        } else {
            Self::Balanced
        }
    }

    /// Probes the current host hardware and returns [`Self::recommended_for_hardware`].
    pub fn recommended_for_current_hardware() -> Self {
        Self::recommended_for_hardware(&HardwareProfile::detect())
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
    /// CPU compute worker thread count for prefill (`0` = auto-detect logical cores).
    pub num_threads: usize,
    /// CPU compute worker thread count for single-token decode (`0` = auto physical cores).
    pub decode_threads: usize,
    /// Enable dynamic CUDA/Vulkan GPU acceleration when available.
    pub use_gpu: bool,
    /// Minimum multiply-add element count (`n_rows * n_cols`) before GPU offload.
    pub gpu_min_ops: usize,
    /// Multi-GPU / multi-rank Tensor Parallel degree (`1` = disabled, `0` = auto all GPUs power-of-2).
    pub tp_size: usize,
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
    /// Optional path to a lightweight resident draft `.gguf` model for lossless Speculative
    /// Decoding (drafts `K` tokens in VRAM/RAM and verifies all `K+1` positions in a single
    /// batched NVMe layer pass, multiplying 70B+ NVMe streaming throughput by 3x–5x).
    pub draft_model_path: Option<PathBuf>,
    /// Number of candidate tokens drafted per speculative verification round (default: 5, clamped 1..=16).
    pub draft_tokens: usize,
    /// Enable zero-RAM N-gram / prompt-lookup speculative decoding with adaptive draft length `K`
    /// when no external draft model is attached (lossless acceleration for RAG, FIM, and code edits).
    pub ngram_speculative: bool,
    /// Number of leading Attention Sink tokens preserved during automatic in-place StreamingLLM
    /// KV-cache context shifting when generation reaches `max_seq_len` (`4` default, `0` disables).
    pub kv_shift_sinks: usize,
    /// Enable NVMe Prefix Disk Swap on [`RadixPrefixKvCache`] when long-context prompts overflow RAM.
    pub prefix_disk_swap: bool,
    /// Scheduler configuration (optional VRAM/RAM overrides).
    pub scheduler: SchedulerConfig,
}

impl RuntimeConfig {
    /// Builds a tuned [`RuntimeConfig`] for the selected [`RuntimeProfile`].
    pub fn for_profile(profile: RuntimeProfile) -> Self {
        match profile {
            RuntimeProfile::Edge => {
                let scheduler = SchedulerConfig {
                    ram_headroom_ratio: 0.35,
                    vram_headroom_ratio: 0.25,
                    kv_cache_bytes_per_elem: 1,
                    ring_buffer_slots: 1,
                    ..SchedulerConfig::default()
                };
                Self {
                    profile,
                    context_len: Some(1024),
                    kv_precision: KvCachePrecision::Q4_0,
                    num_threads: 0,
                    decode_threads: 0,
                    use_gpu: true,
                    gpu_min_ops: 32_768,
                    tp_size: ComputeConfig::default().tp_size,
                    ring_slots: Some(1),
                    io_workers: 1,
                    moe_cache_bytes: None,
                    evict_os_page_cache: true,
                    mmproj_path: None,
                    draft_model_path: None,
                    draft_tokens: 4,
                    ngram_speculative: false,
                    kv_shift_sinks: 4,
                    prefix_disk_swap: true,
                    scheduler,
                }
            }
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
                    decode_threads: 0,
                    use_gpu: true,
                    gpu_min_ops: 32_768,
                    tp_size: ComputeConfig::default().tp_size,
                    ring_slots: None,
                    io_workers: 2,
                    moe_cache_bytes: None,
                    evict_os_page_cache: true,
                    mmproj_path: None,
                    draft_model_path: None,
                    draft_tokens: 5,
                    ngram_speculative: true,
                    kv_shift_sinks: 4,
                    prefix_disk_swap: true,
                    scheduler,
                }
            }
            RuntimeProfile::Balanced => Self {
                profile,
                context_len: None,
                kv_precision: KvCachePrecision::F16,
                num_threads: 0,
                decode_threads: 0,
                use_gpu: true,
                gpu_min_ops: 32_768,
                tp_size: ComputeConfig::default().tp_size,
                ring_slots: None,
                io_workers: 2,
                moe_cache_bytes: None,
                evict_os_page_cache: true,
                mmproj_path: None,
                draft_model_path: None,
                draft_tokens: 5,
                ngram_speculative: true,
                kv_shift_sinks: 4,
                prefix_disk_swap: true,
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
                    decode_threads: 0,
                    use_gpu: true,
                    gpu_min_ops: 32_768,
                    tp_size: ComputeConfig::default().tp_size,
                    ring_slots: None,
                    io_workers: 4,
                    moe_cache_bytes: None,
                    evict_os_page_cache: false,
                    mmproj_path: None,
                    draft_model_path: None,
                    draft_tokens: 5,
                    ngram_speculative: true,
                    kv_shift_sinks: 4,
                    prefix_disk_swap: true,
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

impl RuntimeConfig {
    /// Builds a hardware-aware [`RuntimeConfig`] using [`RuntimeProfile::recommended_for_hardware`],
    /// capping MoE host RAM cache safely on constrained 4 GB GPU-less devices.
    pub fn auto_for_hardware(hw: &HardwareProfile) -> Self {
        let profile = RuntimeProfile::recommended_for_hardware(hw);
        let mut cfg = Self::for_profile(profile);
        if hw.total_vram_bytes() == 0 && hw.ram_total_bytes <= 5 * 1024 * 1024 * 1024 {
            cfg.moe_cache_bytes = Some(hw.usable_ram_bytes(0.35).min(512 * 1024 * 1024));
        }
        cfg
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
    /// Optional strict JSON Schema enforced at decoder level (`response_format: json_schema` / Ollama `format: {...}`).
    pub json_schema: Option<JsonValue>,
    /// When `json_schema` is active, permit a single-pass `<think>...</think>` reasoning prefix before JSON starts.
    pub allow_thinking_in_schema: bool,
    /// Optional explicit toggle for native thinking templates (e.g., Qwen3/Qwen3.5/DeepSeek).
    /// `Some(false)` suppresses chain-of-thought thinking; `Some(true)` enables it; `None` uses model default.
    pub enable_thinking: Option<bool>,
}

impl Default for GenerationParams {
    fn default() -> Self {
        Self {
            max_tokens: 128,
            sampling: SamplingParams::default(),
            stop_sequences: Vec::new(),
            add_bos: None,
            json_mode: false,
            json_schema: None,
            allow_thinking_in_schema: true,
            enable_thinking: None,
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

/// Perplexity evaluation report produced by [`CipanionRuntime::evaluate_perplexity`].
#[derive(Debug, Clone)]
pub struct PerplexityReport {
    /// Standard language-modeling perplexity `exp(mean_nll)` (lower is better).
    pub perplexity: f64,
    /// Mean negative log-likelihood in nats across `evaluated_tokens`.
    pub mean_nll: f64,
    /// Number of next-token predictions scored.
    pub evaluated_tokens: usize,
    /// Total input tokens in the corpus.
    pub total_tokens: usize,
    /// Active context window used per evaluation chunk.
    pub context_len: usize,
    /// Resident KV-cache footprint in bytes.
    pub kv_cache_bytes: usize,
    /// Wall-clock duration of perplexity evaluation.
    pub eval_duration: Duration,
    /// Effective evaluation throughput in tokens/sec.
    pub tokens_per_sec: f64,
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
    /// Number of speculative verification batches executed (0 when standard autoregressive).
    pub speculative_rounds: usize,
    /// Total candidate tokens proposed by the draft model or N-gram drafter.
    pub speculative_drafted: usize,
    /// Total candidate tokens accepted losslessly by the target model.
    pub speculative_accepted: usize,
    /// Number of in-place StreamingLLM KV-cache context shifts executed during long generation.
    pub kv_context_shifts: usize,
}

impl GenerationStats {
    pub fn speculative_acceptance_rate(&self) -> f64 {
        if self.speculative_drafted == 0 {
            0.0
        } else {
            self.speculative_accepted as f64 / self.speculative_drafted as f64
        }
    }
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

struct GlobalMatrix {
    bytes: Vec<u8>,
    ggml_type: GgmlType,
    n_rows: usize,
    n_cols: usize,
}

struct GlobalVector {
    bytes: Vec<u8>,
    ggml_type: GgmlType,
    len: usize,
}

const MAX_IN_MEMORY_PLE_BYTES: u64 = 512 * 1024 * 1024;

enum PleRowTable {
    InMemory(GlobalMatrix),
    LazyDisk {
        tensor: TensorInfo,
        n_cols: usize,
        n_rows: usize,
        row_bytes: usize,
    },
}

impl PleRowTable {
    fn n_cols(&self) -> usize {
        match self {
            Self::InMemory(m) => m.n_cols,
            Self::LazyDisk { n_cols, .. } => *n_cols,
        }
    }

    fn n_rows(&self) -> usize {
        match self {
            Self::InMemory(m) => m.n_rows,
            Self::LazyDisk { n_rows, .. } => *n_rows,
        }
    }

    fn read_row_into(
        &self,
        reader: &GgufFileReader,
        row_idx: usize,
        raw_scratch: &mut Vec<u8>,
        dst: &mut [f32],
    ) -> Result<()> {
        match self {
            Self::InMemory(m) => {
                let r = row_idx.min(m.n_rows.saturating_sub(1));
                dequantize_embedding_row(&m.bytes, m.ggml_type, m.n_cols, r, dst)?;
            }
            Self::LazyDisk {
                tensor,
                n_cols,
                n_rows,
                row_bytes,
            } => {
                let r = row_idx.min(n_rows.saturating_sub(1));
                if raw_scratch.len() != *row_bytes {
                    raw_scratch.resize(*row_bytes, 0);
                }
                let off = tensor
                    .abs_offset
                    .saturating_add((r as u64).saturating_mul(*row_bytes as u64));
                reader.read_exact_at_shard(tensor.shard_index, off, raw_scratch)?;
                dequantize_row(raw_scratch, tensor.dtype, &mut dst[..*n_cols])?;
            }
        }
        Ok(())
    }
}

pub(crate) struct GlobalWeights {
    pub(crate) token_embd_bytes: Vec<u8>,
    pub(crate) token_embd_type: GgmlType,
    pub(crate) output_norm_bytes: Vec<u8>,
    pub(crate) output_norm_type: GgmlType,
    /// `None` indicates weight tying (`output.weight` shares `token_embd.weight`).
    output_bytes: Option<Vec<u8>>,
    pub(crate) output_type: GgmlType,
    /// Optional non-vocab output embedding projection (e.g. `output.weight` `[512, 768]` in `gemma-embedding2`).
    output_embd_proj: Option<GlobalMatrix>,
    /// Optional SentenceTransformers dense projections (`dense_2.weight`, `dense_3.weight` in `gemma-embedding`).
    dense_2: Option<GlobalMatrix>,
    dense_3: Option<GlobalMatrix>,
    /// Optional Gemma 4 / Qwen4 Per-Layer Token Embeddings (`per_layer_token_embd.weight`, in-RAM or lazy SSD stream).
    per_layer_tok_embd: Option<PleRowTable>,
    /// Optional Gemma 4 / EmbeddingGemma 2 Per-Layer Model Projection (`per_layer_model_proj.weight`).
    per_layer_model_proj: Option<GlobalMatrix>,
    /// Optional Gemma 4 / EmbeddingGemma 2 Per-Layer Projection Norm (`per_layer_proj_norm.weight`).
    per_layer_proj_norm: Option<GlobalVector>,
    /// Optional Low-Rank Hyper-Connection final head (`output_hc_norm`, `output_hc_down`, `output_hc_up` for `qwen4exp`).
    output_hc_norm: Option<GlobalVector>,
    output_hc_down: Option<GlobalMatrix>,
    output_hc_up: Option<GlobalMatrix>,
    /// Optional Sinkhorn Hyper-Connection final head (`output_hc_fn`, `output_hc_base`, `output_hc_scale` for `deepseek4`/`glm5-next`).
    output_hc_fn: Option<GlobalMatrix>,
    output_hc_base: Option<GlobalVector>,
    output_hc_scale: Option<GlobalVector>,
    pub(crate) vocab_size: usize,
    pub(crate) hidden_dim: usize,
    tied_embeddings: bool,
}

impl GlobalWeights {
    pub(crate) fn lm_head_bytes(&self) -> &[u8] {
        self.output_bytes
            .as_deref()
            .unwrap_or(self.token_embd_bytes.as_slice())
    }
}

/// Complete end-to-end Cipanion inference runtime for dense, MoE, MLA, and hybrid SSM GGUF models.
pub struct CipanionRuntime {
    profile: RuntimeProfile,
    model_path: PathBuf,
    pub(crate) model_id: String,
    pub(crate) index: Arc<GgufIndex>,
    pub(crate) layout: Arc<ModelLayout>,
    hardware: HardwareProfile,
    plan: ExecutionPlan,
    pub(crate) tokenizer: Tokenizer,
    pub(crate) globals: GlobalWeights,
    pub(crate) layer_ids: Vec<u32>,
    /// Expanded logical execution steps `(physical_layer_id, loop_pass_idx)`.
    /// Equal to `layer_ids` 1:1 on standard models; expands Prelude -> Core × K -> Coda on `inkling2_loop`.
    pub(crate) logical_steps: Vec<(u32, usize)>,
    pub(crate) is_looped_arch: bool,
    pub(crate) keep_layers_warm: bool,
    pub(crate) pinned_resident_layers: usize,
    pub(crate) prefetcher: LayerPrefetcher,
    reader: GgufFileReader,
    pub(crate) moe_store: Option<MoeExpertStore>,
    moe_vram_budget: usize,
    pinned_packed_moe_keys: HashSet<(u32, u32)>,
    hot_profile_path: Option<PathBuf>,
    pub(crate) total_tokens_processed: u64,
    mtp: Option<NativeMtpEngine>,
    dflash: Option<DFlashDraftEngine>,
    vision: Option<VisionProjector>,
    pub(crate) lora_adapters: LoraAdapterStack,
    draft_runtime: Option<Box<CipanionRuntime>>,
    dflash_path: Option<PathBuf>,
    draft_tokens: usize,
    ngram_speculative: bool,
    kv_shift_sinks: usize,
    pub(crate) engine: ComputeEngine,
    pub(crate) gpu_resident_active: bool,
    gpu_resident_status: &'static str,
    gpu_full_graph_warmed: bool,
    pub(crate) kv_cache: KvCache,
    pub(crate) radix_kv: RadixPrefixKvCache,
    recurrent: RecurrentStateCache,
    hc_state: Vec<f32>,
    sparse_indexer: SparseIndexerCache,
    ple_ngram_buf: Vec<f32>,
    ple_row_scratch: Vec<u8>,
    ple_rows_idx: Vec<usize>,
    cached_tokens: Vec<u32>,
    pub(crate) scratch: TransformerScratch,
    hidden: Vec<f32>,
    logits: Vec<f32>,
    pub(crate) max_seq_len: usize,
    cancel_flag: Option<Arc<AtomicBool>>,
}

impl CipanionRuntime {
    /// Opens a GGUF model, auto-profiles host hardware, plans 3-tier memory placement,
    /// loads tokenizer & global tensors, and initializes async NVMe/MoE streamers.
    pub fn open<P: AsRef<Path>>(path: P, config: RuntimeConfig) -> Result<Self> {
        let model_path = path.as_ref().to_path_buf();
        let index = Arc::new(GgufIndex::from_file(&model_path, &ParseOptions::default())?);
        let layout = Arc::new(ModelLayout::from_gguf(&index));

        validate_model_compatibility(&index, &layout)?;
        if DFlashDraftEngine::is_auxiliary_draft_file(&model_path) {
            return Err(RuntimeError::UnsupportedModel(format!(
                "`{}` is an auxiliary speculative draft head (DFlash/EAGLE/Medusa), not a standalone chat model. Load your base model first and attach it via `--draft-model` or Studio Draft Adapter.",
                model_path.display()
            )));
        }

        let arch = &layout.arch;
        let hidden_dim = arch
            .embedding_length
            .ok_or(RuntimeError::InvalidConfig(
                "GGUF missing `{arch}.embedding_length`",
            ))? as usize;
        let is_pure_mamba = arch.architecture.eq_ignore_ascii_case("mamba2");
        let n_heads = if is_pure_mamba {
            arch.head_count.unwrap_or(1).max(1) as usize
        } else {
            arch.head_count
                .ok_or(RuntimeError::InvalidConfig(
                    "GGUF missing `{arch}.attention.head_count`",
                ))? as usize
        };

        // Determine KV-cache dimensions covering standard GQA, variable-KV Gemma 4 / Nemotron-H,
        // and DeepSeek Native MLA (absorbed MQA `[kv_lora_rank + n_rot]` or unsplit MHA).
        let first_layer_has_mla_absorbed = layout.layers.first().is_some_and(|l| {
            l.tensors
                .iter()
                .any(|t| t.role == LayerTensorRole::AttnKB)
        });
        let first_layer_has_mla_unsplit = layout.layers.first().is_some_and(|l| {
            l.tensors
                .iter()
                .any(|t| t.role == LayerTensorRole::AttnKvB)
        });
        let (n_kv_heads, head_dim) = if is_pure_mamba {
            (1usize, arch.effective_head_dim().unwrap_or(64).max(2))
        } else if first_layer_has_mla_absorbed {
            let kv_rank = arch.kv_lora_rank.unwrap_or(512) as usize;
            let n_rot = arch.rope_dimension_count.unwrap_or(64) as usize;
            let k_mla = arch.key_length_mla.unwrap_or(0) as usize;
            (1usize, (kv_rank + n_rot).max(k_mla).max(2))
        } else if first_layer_has_mla_unsplit {
            let k_mla = arch
                .key_length_mla
                .map(|v| v as usize)
                .or_else(|| arch.effective_head_dim())
                .unwrap_or(128);
            let v_mla = arch.value_length_mla.unwrap_or(0) as usize;
            (n_heads.max(1), k_mla.max(v_mla).max(2))
        } else {
            let max_kv = arch
                .head_count_kv_by_layer
                .iter()
                .copied()
                .max()
                .filter(|&v| v > 0)
                .or(arch.head_count_kv.filter(|&v| v > 0))
                .unwrap_or(n_heads as u32) as usize;
            let hd = arch.effective_head_dim().ok_or(RuntimeError::InvalidConfig(
                "embedding_length must be divisible by head_count or key_length must be set",
            ))?;
            (max_kv.max(1), hd)
        };

        let hardware = HardwareProfile::detect();
        let is_tiny_no_gpu =
            hardware.total_vram_bytes() == 0 && hardware.ram_total_bytes <= 5 * 1024 * 1024 * 1024;
        let auto_tiny_guard = config.profile == RuntimeProfile::Balanced && is_tiny_no_gpu;

        let model_ctx = arch.context_length.unwrap_or(4096) as usize;
        let default_ctx_cap = if auto_tiny_guard { 1024 } else { 4096 };
        let mut max_seq_len = config
            .context_len
            .unwrap_or_else(|| model_ctx.min(default_ctx_cap))
            .clamp(1, model_ctx.max(1));

        let mut kv_precision = if auto_tiny_guard && config.kv_precision == KvCachePrecision::F16 {
            KvCachePrecision::Q4_0
        } else {
            config.kv_precision
        };
        let mut sched_cfg = config.scheduler.clone();
        if auto_tiny_guard {
            sched_cfg.ram_headroom_ratio = sched_cfg.ram_headroom_ratio.max(0.35);
        }
        sched_cfg.kv_cache_context_len = Some(max_seq_len as u32);
        sched_cfg.kv_cache_bytes_per_elem = match kv_precision {
            KvCachePrecision::F32 => 4,
            KvCachePrecision::F16 => 2,
            KvCachePrecision::Fp8 | KvCachePrecision::Q8_0 | KvCachePrecision::Q4_0 | KvCachePrecision::TurboQuant => 1,
        };
        sched_cfg.kv_cache_bits_per_elem = Some(kv_precision.bits_per_elem());
        let mut plan = plan_execution(&layout, &hardware, &sched_cfg);

        // Telemetry-Driven Auto-Context: in `Balanced` profile without an explicit `context_len`,
        // step up to 8192 or 16384 when VRAM/RAM headroom supports it with zero layer spill penalty.
        if config.context_len.is_none() && config.profile == RuntimeProfile::Balanced && !auto_tiny_guard {
            let (auto_ctx, auto_plan, auto_kv) = choose_auto_context_len(
                model_ctx,
                auto_tiny_guard,
                &layout,
                &hardware,
                &sched_cfg,
                &plan,
            );
            if auto_ctx > max_seq_len {
                max_seq_len = auto_ctx;
                sched_cfg.kv_cache_context_len = Some(max_seq_len as u32);
                plan = auto_plan;
                if let Some(new_kv) = auto_kv {
                    kv_precision = new_kv;
                    sched_cfg.kv_cache_bytes_per_elem = 1;
                    sched_cfg.kv_cache_bits_per_elem = Some(new_kv.bits_per_elem());
                }
            }
        }

        // Smart KV-Cache Auto-Quantization: in `Balanced` profile, evaluate compressed KV tiers (`Fp8`
        // / `TurboQuant`) when F16 KV spills layers out of VRAM/RAM or for ultra-long contexts.
        if config.profile == RuntimeProfile::Balanced && kv_precision == KvCachePrecision::F16 {
            let (vram_f16, ram_f16, nvme_f16) = plan.layer_tier_counts();
            if max_seq_len >= 16384 || nvme_f16 > 0 || vram_f16 < layout.layers.len() {
                let mut fp8_sched = sched_cfg.clone();
                fp8_sched.kv_cache_bytes_per_elem = 1;
                fp8_sched.kv_cache_bits_per_elem = Some(KvCachePrecision::Fp8.bits_per_elem());
                let fp8_plan = plan_execution(&layout, &hardware, &fp8_sched);
                let (vram_fp8, ram_fp8, nvme_fp8) = fp8_plan.layer_tier_counts();
                if nvme_fp8 < nvme_f16 || vram_fp8 > vram_f16 || ram_fp8 > ram_f16 {
                    kv_precision = KvCachePrecision::Fp8;
                    plan = fp8_plan;
                }
                let (vram_cur, ram_cur, nvme_cur) = plan.layer_tier_counts();
                if head_dim % 32 == 0
                    && (nvme_cur > 0 || vram_cur < layout.layers.len() || max_seq_len >= 32768)
                {
                    let mut tq_sched = sched_cfg.clone();
                    tq_sched.kv_cache_bytes_per_elem = 1;
                    tq_sched.kv_cache_bits_per_elem =
                        Some(KvCachePrecision::TurboQuant.bits_per_elem());
                    let tq_plan = plan_execution(&layout, &hardware, &tq_sched);
                    let (vram_tq, ram_tq, nvme_tq) = tq_plan.layer_tier_counts();
                    if nvme_tq < nvme_cur
                        || vram_tq > vram_cur
                        || ram_tq > ram_cur
                        || max_seq_len >= 32768
                    {
                        kv_precision = KvCachePrecision::TurboQuant;
                        plan = tq_plan;
                    }
                }
            }
        }

        // Load global tensors (`token_embd.weight`, `output_norm.weight`, optional `output.weight`).
        let (_, _, initial_nvme_layers) = plan.layer_tier_counts();
        let reader = GgufFileReader::open_with_mmap(
            &model_path,
            AccessPattern::Sequential,
            initial_nvme_layers == 0,
        )?;
        let globals = load_global_weights(&reader, &index, hidden_dim)?;

        // Load tokenizer from GGUF metadata (or fallback if absent in minimal/synthetic models).
        let tokenizer = match Tokenizer::from_gguf_file(&model_path, &index) {
            Ok(tok) => tok,
            Err(_) => Tokenizer::fallback(globals.vocab_size)?,
        };

        // Skip appended NextN/MTP draft blocks (`layer_index >= block_count`) during normal forward pass.
        let active_blocks = arch.block_count.unwrap_or(layout.layers.len() as u32);
        let layer_ids: Vec<u32> = layout
            .layers
            .iter()
            .map(|l| l.layer_index)
            .filter(|&id| id < active_blocks)
            .collect();
        let logical_steps = arch.logical_layer_schedule(&layer_ids);
        let is_looped_arch = arch.is_looped() && logical_steps.len() > layer_ids.len();
        let has_moe_layers = layout
            .layers
            .iter()
            .filter(|l| l.layer_index < active_blocks)
            .any(|l| l.has_moe_experts());

        // Pin all resident layers (VRAM/RAM) that fit safely in host RAM alongside the 2 double-buffered
        // NVMe streaming slots so resident layers are NEVER re-read from SSD on every token!
        let (vram_layers, ram_layers, nvme_layers) = plan.layer_tier_counts();
        let (effective_ring_slots, pinned_resident_layers) = match config.ring_slots {
            Some(s) => {
                let slots = s.max(1);
                let pinned = if slots >= layer_ids.len() {
                    layer_ids.len()
                } else {
                    0
                };
                (slots, pinned)
            }
            None if nvme_layers == 0 => {
                (layer_ids.len().max(1), layer_ids.len())
            }
            None => {
                let stream_slots = plan.vram_ring_slots.max(2);
                let max_layer_b = layout.max_layer_bytes.max(1);
                let host_ram_slots = (plan.usable_ram_bytes / max_layer_b) as usize;
                let resident_desired = vram_layers.saturating_add(ram_layers);
                let pinned = resident_desired
                    .min(host_ram_slots.saturating_sub(stream_slots))
                    .min(layer_ids.len().saturating_sub(1));
                let total_slots = (pinned + stream_slots).min(layer_ids.len().max(1));
                (total_slots, pinned)
            }
        };
        let keep_layers_warm = pinned_resident_layers >= layer_ids.len();

        let effective_evict_os_page_cache = config.evict_os_page_cache || auto_tiny_guard;
        let prefetch_cfg = PrefetchConfig {
            ring_slots: effective_ring_slots,
            io_workers: config.io_workers.clamp(1, 8),
            evict_os_page_cache: effective_evict_os_page_cache && !keep_layers_warm,
            use_mmap: keep_layers_warm,
            read_filter: if has_moe_layers {
                LayerReadFilter::NonExpertOnly
            } else {
                LayerReadFilter::All
            },
            ..PrefetchConfig::default()
        };
        let prefetcher = LayerPrefetcher::open(&model_path, &index, &layout, prefetch_cfg)?;

        let mut hot_profile_path: Option<PathBuf> = None;
        let (mut moe_store, moe_vram_budget) = if has_moe_layers {
            let default_budget: u64 = if plan.moe_cache_budget_bytes > 0 {
                plan.moe_cache_budget_bytes
            } else {
                layout
                    .total_weight_bytes
                    .min(((plan.usable_ram_bytes as f64) * 0.75) as u64)
                    .max(256 * 1024 * 1024)
            };
            let budget = config.moe_cache_bytes.unwrap_or(default_budget);
            let shared_non_expert: u64 = layout.layers.iter().map(|l| l.non_expert_bytes).sum();
            let reserved_vram = shared_non_expert
                .saturating_add(plan.kv_cache_budget_bytes)
                .saturating_add(plan.global_tensors_bytes);
            let moe_vram_budget = if config.use_gpu {
                plan.usable_vram_bytes.saturating_sub(reserved_vram)
            } else {
                0
            };
            let mut store = MoeExpertStore::open_tiered(
                &model_path,
                Arc::clone(&index),
                Arc::clone(&layout),
                budget,
                moe_vram_budget,
            )?;
            // Auto-warm & pin top learned hot experts from persistent `CIPHOT01` profile (if present),
            // and promote hottest experts into the VRAM hot tier when VRAM headroom permits.
            if let Some(prof_path) = HotExpertProfile::default_path_for_layout(&layout) {
                let fp = HotExpertProfile::model_fingerprint(&layout);
                if let Some(prof) = HotExpertProfile::load(&prof_path, fp) {
                    let _ = store.warm_and_pin_from_profile(&prof, 0.55);
                    let _ = store.promote_hot_to_vram(1);
                }
                hot_profile_path = Some(prof_path);
            }
            (Some(store), moe_vram_budget as usize)
        } else {
            (None, 0)
        };

        let engine = ComputeEngine::new(ComputeConfig {
            num_threads: config.num_threads,
            decode_threads: config.decode_threads,
            use_gpu: config.use_gpu,
            gpu_min_ops: config.gpu_min_ops,
            tp_size: config.tp_size,
            ..ComputeConfig::default()
        });
        if let Some(cached) = cipanion_compute::load_cached_autotune(&engine) {
            cached.apply_to_engine(&engine);
        }
        if let (Some(store), Some(pinner)) =
            (moe_store.as_mut(), engine.make_pinned_host_ram_pinner())
        {
            store.attach_host_ram_pinner(pinner);
        }

        let is_deltanet_arch = matches!(
            arch.architecture.as_str(),
            "qwen35" | "qwen35moe" | "qwen3next"
        );
        let is_nextgen_arch = arch.uses_hyper_connections()
            || arch.indexer_head_count.unwrap_or(0) > 0
            || !arch.ple_layers.is_empty()
            || matches!(
                arch.architecture.as_str(),
                "llama4"
                    | "gpt-oss"
                    | "gemma4"
                    | "gemma4-assistant"
                    | "gemma-embedding"
                    | "gemma-embedding2"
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
                    | "qwen4exp"
                    | "nemotron_h"
                    | "nemotron_h_moe"
                    | "mamba2"
            );
        let q_dim = (arch.head_count.unwrap_or(1) as usize).saturating_mul(head_dim);
        let dn_hd = arch.ssm_state_size.unwrap_or(128) as usize;
        let dn_nk = arch.ssm_group_count.unwrap_or(16) as usize;
        let dn_nv = arch.ssm_time_step_rank.unwrap_or(32) as usize;
        let dn_d_conv = arch.ssm_conv_kernel.unwrap_or(4) as usize;
        let dn_key_dim = dn_hd.saturating_mul(dn_nk);
        let dn_val_dim = arch
            .ssm_inner_size
            .map(|v| v as usize)
            .unwrap_or(dn_hd.saturating_mul(dn_nv));
        let dn_head_v_dim = dn_val_dim / dn_nv.max(1);
        let dn_conv_dim = dn_key_dim.saturating_mul(2).saturating_add(dn_val_dim);

        let all_layers_gpu_eligible = engine.has_cuda_gpu()
            && !is_nextgen_arch
            && !is_looped_arch
            && !arch.has_yarn_rope()
            && head_dim > 0
            && head_dim <= 256
            && (head_dim & 1) == 0
            && engine.supports_gpu_type(globals.output_type)
            && layout.layers.iter().enumerate().all(|(idx, l)| {
                if l.layer_index as usize != idx {
                    return false;
                }
                let mut has_q = false;
                let mut has_q_gate_rows = false;
                let mut has_k = false;
                let mut has_v = false;
                let mut has_o = false;
                let mut has_gate = false;
                let mut has_up = false;
                let mut has_down = false;
                let mut has_router = false;
                let mut has_expert_tensors = false;
                let mut has_expert_bias = false;
                let mut has_unsupported_expert_dtype = false;
                let mut has_attn_norm = false;
                let mut has_ffn_norm = false;
                let mut has_attn_post_norm = false;
                let mut has_ssm_out = false;
                let mut has_qkv_gate_or_in = false;
                let mut has_dn_qkv = false;
                let mut has_dn_gate = false;
                let mut has_beta_alpha = false;
                let mut has_beta = false;
                let mut has_alpha = false;
                let mut has_ssm_dt = false;
                let mut has_ssm_a = false;
                let mut has_ssm_conv = false;
                let mut ssm_norm_ok = true;
                for tref in &l.tensors {
                    let t = &index.tensors[tref.tensor_index];
                    let is_bias = t.name.ends_with(".bias");
                    let is_scale = t.name.ends_with(".scale");
                    let is_2d = !is_bias && !is_scale && t.shape().len() >= 2;
                    let n_rows = if is_2d { t.shape()[1] as usize } else { 0 };
                    let total_elems = t
                        .shape()
                        .iter()
                        .copied()
                        .fold(1u64, |a, b| a.saturating_mul(b)) as usize;
                    match tref.role {
                        LayerTensorRole::FfnPreNorm2
                        | LayerTensorRole::AttnKvAMqa
                        | LayerTensorRole::AttnSinks
                        | LayerTensorRole::PerLayerInpGate => return false,
                        LayerTensorRole::FfnGateInpShexp => {
                            if !is_bias && !is_scale && !engine.supports_gpu_type(t.dtype) {
                                return false;
                            }
                        }
                        LayerTensorRole::FfnPostNorm => {}
                        LayerTensorRole::FfnGateInp if is_2d => {
                            if !engine.supports_gpu_type(t.dtype) {
                                return false;
                            }
                            has_router = true;
                        }
                        LayerTensorRole::FfnExpert => {
                            if is_bias {
                                has_expert_bias = true;
                            } else if !is_scale && total_elems > 0 {
                                if !engine.supports_gpu_type(t.dtype) {
                                    has_unsupported_expert_dtype = true;
                                }
                                has_expert_tensors = true;
                            }
                        }
                        LayerTensorRole::AttnNorm if !is_bias => has_attn_norm = true,
                        LayerTensorRole::FfnNorm if !is_bias => has_ffn_norm = true,
                        LayerTensorRole::AttnPostNorm if !is_bias => has_attn_post_norm = true,
                        LayerTensorRole::AttnQ if is_2d => {
                            if !engine.supports_gpu_type(t.dtype) {
                                return false;
                            }
                            if n_rows == q_dim {
                                has_q = true;
                            } else if is_deltanet_arch && n_rows == q_dim.saturating_mul(2) {
                                has_q = true;
                                has_q_gate_rows = true;
                            } else {
                                return false;
                            }
                        }
                        LayerTensorRole::AttnK if is_2d => {
                            if !engine.supports_gpu_type(t.dtype) {
                                return false;
                            }
                            has_k = true;
                        }
                        LayerTensorRole::AttnV if is_2d => {
                            if !engine.supports_gpu_type(t.dtype) {
                                return false;
                            }
                            has_v = true;
                        }
                        LayerTensorRole::AttnOutput if is_2d => {
                            if !engine.supports_gpu_type(t.dtype) {
                                return false;
                            }
                            has_o = true;
                        }
                        LayerTensorRole::AttnQkvGate | LayerTensorRole::SsmIn if is_2d => {
                            if is_deltanet_arch
                                && n_rows == dn_conv_dim.saturating_add(dn_val_dim)
                                && engine.supports_gpu_type(t.dtype)
                            {
                                has_qkv_gate_or_in = true;
                            }
                        }
                        LayerTensorRole::AttnQkv if is_2d => {
                            if !is_deltanet_arch {
                                return false;
                            }
                            if n_rows == dn_conv_dim && engine.supports_gpu_type(t.dtype) {
                                has_dn_qkv = true;
                            }
                        }
                        LayerTensorRole::AttnGate if is_2d => {
                            if is_deltanet_arch
                                && n_rows == dn_val_dim
                                && engine.supports_gpu_type(t.dtype)
                            {
                                has_dn_gate = true;
                            }
                        }
                        LayerTensorRole::SsmBetaAlpha if is_2d => {
                            if is_deltanet_arch
                                && n_rows == dn_nv.saturating_mul(2)
                                && engine.supports_gpu_type(t.dtype)
                            {
                                has_beta_alpha = true;
                            }
                        }
                        LayerTensorRole::SsmBeta if is_2d => {
                            if is_deltanet_arch
                                && n_rows == dn_nv
                                && engine.supports_gpu_type(t.dtype)
                            {
                                has_beta = true;
                            }
                        }
                        LayerTensorRole::SsmAlpha if is_2d => {
                            if is_deltanet_arch
                                && n_rows == dn_nv
                                && engine.supports_gpu_type(t.dtype)
                            {
                                has_alpha = true;
                            }
                        }
                        LayerTensorRole::SsmDt if total_elems > 0 => has_ssm_dt = true,
                        LayerTensorRole::SsmA if total_elems > 0 => has_ssm_a = true,
                        LayerTensorRole::SsmConv1d if !is_bias && total_elems > 0 => {
                            has_ssm_conv = true
                        }
                        LayerTensorRole::SsmNorm if total_elems > 0 => {
                            if total_elems != dn_head_v_dim {
                                ssm_norm_ok = false;
                            }
                        }
                        LayerTensorRole::SsmOut if is_2d => {
                            if !engine.supports_gpu_type(t.dtype) {
                                return false;
                            }
                            has_ssm_out = true;
                        }
                        LayerTensorRole::FfnGate if is_2d => {
                            if !engine.supports_gpu_type(t.dtype) {
                                return false;
                            }
                            has_gate = true;
                        }
                        LayerTensorRole::FfnUp if is_2d => {
                            if !engine.supports_gpu_type(t.dtype) {
                                return false;
                            }
                            has_up = true;
                        }
                        LayerTensorRole::FfnDown if is_2d => {
                            if !engine.supports_gpu_type(t.dtype) {
                                return false;
                            }
                            has_down = true;
                        }
                        _ => {}
                    }
                }
                let has_pre_ffn_norm =
                    has_ffn_norm || (is_deltanet_arch && has_attn_post_norm);
                let is_dn_layer =
                    is_deltanet_arch && (arch.is_recurrent_layer(l.layer_index) || has_ssm_out);
                let is_moe_layer = has_router && has_expert_tensors && !has_expert_bias && !has_unsupported_expert_dtype && moe_store.is_some();
                let dense_ffn_ok = has_gate && has_up && has_down;
                let ffn_ok = has_attn_norm && has_pre_ffn_norm && (dense_ffn_ok || is_moe_layer);
                if is_dn_layer {
                    let dn_dims_ok = dn_hd > 0
                        && dn_hd <= 256
                        && dn_nk > 0
                        && dn_nv > 0
                        && dn_head_v_dim == dn_hd
                        && dn_d_conv > 0;
                    ffn_ok
                        && dn_dims_ok
                        && has_ssm_out
                        && (has_qkv_gate_or_in || (has_dn_qkv && has_dn_gate))
                        && (has_beta_alpha || (has_beta && has_alpha))
                        && has_ssm_dt
                        && has_ssm_a
                        && has_ssm_conv
                        && ssm_norm_ok
                } else {
                    ffn_ok
                        && (!has_router || is_moe_layer)
                        && has_q
                        && has_k
                        && has_v
                        && has_o
                        && !has_dn_qkv
                        && (!has_q_gate_rows || is_deltanet_arch)
                }
            });

        let preserve_long_compressed_kv = matches!(
            kv_precision,
            KvCachePrecision::TurboQuant | KvCachePrecision::Q4_0
        ) && max_seq_len >= 16384;
        let (gpu_resident_active, gpu_resident_status) = if !engine.has_cuda_gpu() {
            (false, "no-cuda")
        } else if head_dim == 0 || head_dim > 256 || (head_dim & 1) != 0 {
            (false, "unsupported-head-dim")
        } else if !engine.supports_gpu_type(globals.output_type) {
            (false, "unsupported-lm-head-dtype")
        } else if !all_layers_gpu_eligible {
            (false, "layer-ineligible")
        } else {
            let kv_layer_mask: Vec<bool> = layer_ids
                .iter()
                .map(|&l| !arch.is_recurrent_layer(l))
                .collect();
            let force_f16_kv = arch.attn_logit_softcapping.is_some()
                || arch.attn_scale.is_some()
                || layer_ids
                    .iter()
                    .any(|&l| arch.layer_sliding_window(l).is_some());
            let gpu_kv_mode = if force_f16_kv || (head_dim % 32 != 0) {
                GpuKvMode::F16
            } else {
                match kv_precision {
                    KvCachePrecision::TurboQuant if head_dim <= 128 => GpuKvMode::TurboQuant,
                    KvCachePrecision::Q4_0 if head_dim <= 128 => GpuKvMode::Q4_0,
                    KvCachePrecision::Q8_0
                    | KvCachePrecision::Fp8
                    | KvCachePrecision::TurboQuant
                    | KvCachePrecision::Q4_0 => GpuKvMode::Q8_0,
                    KvCachePrecision::F16 | KvCachePrecision::F32 => GpuKvMode::F16,
                }
            };
            if engine.init_gpu_resident_kv_with_mode(
                layer_ids.len(),
                n_kv_heads,
                head_dim,
                max_seq_len,
                Some(&kv_layer_mask),
                gpu_kv_mode,
            ) {
                (true, "active")
            } else if preserve_long_compressed_kv {
                (false, "compressed-long-ctx")
            } else {
                // Self-healing context auto-scaling: halve max_seq_len down to >= 512
                // when initial KV VRAM allocation fails on tight-VRAM GPUs.
                let mut healed = false;
                let mut try_ctx = max_seq_len / 2;
                while try_ctx >= 512 {
                    if engine.init_gpu_resident_kv_with_mode(
                        layer_ids.len(),
                        n_kv_heads,
                        head_dim,
                        try_ctx,
                        Some(&kv_layer_mask),
                        gpu_kv_mode,
                    ) {
                        max_seq_len = try_ctx;
                        healed = true;
                        break;
                    }
                    try_ctx /= 2;
                }
                if healed {
                    (true, "active-auto-ctx")
                } else {
                    (false, "kv-vram-alloc-failed")
                }
            }
        };

        let kv_layer_count = logical_steps.len().max(1);
        let kv_cache = KvCache::new(KvCacheConfig {
            n_layers: kv_layer_count,
            n_kv_heads,
            head_dim,
            max_seq_len: if gpu_resident_active { 1 } else { max_seq_len },
            precision: kv_precision,
        })?;

        let mtp = NativeMtpEngine::try_load(
            &reader,
            &index,
            &layout,
            hidden_dim,
            max_seq_len,
            kv_precision,
        );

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

        let draft_tokens = config.draft_tokens.clamp(1, 16);
        let ngram_speculative = config.ngram_speculative;
        let kv_shift_sinks = config.kv_shift_sinks;
        let mut dflash: Option<DFlashDraftEngine> = None;
        let mut dflash_path: Option<PathBuf> = None;
        let draft_runtime = if let Some(draft_path) = config.draft_model_path {
            if DFlashDraftEngine::is_auxiliary_draft_file(&draft_path) {
                dflash = Some(DFlashDraftEngine::try_load(
                    &draft_path,
                    hidden_dim,
                    max_seq_len,
                    config.kv_precision,
                )?);
                dflash_path = Some(draft_path);
                None
            } else {
                let mut draft_cfg = RuntimeConfig::for_profile(config.profile);
                draft_cfg.context_len = Some(max_seq_len);
                draft_cfg.kv_precision = config.kv_precision;
                draft_cfg.num_threads = config.num_threads;
                draft_cfg.decode_threads = config.decode_threads;
                draft_cfg.use_gpu = config.use_gpu;
                draft_cfg.draft_model_path = None;
                draft_cfg.ngram_speculative = false;
                draft_cfg.kv_shift_sinks = kv_shift_sinks;
                Some(Box::new(CipanionRuntime::open(&draft_path, draft_cfg)?))
            }
        } else {
            None
        };

        let mut radix_kv = RadixPrefixKvCache::new(if gpu_resident_active {
            0
        } else {
            let cap = if auto_tiny_guard {
                4 * 1024 * 1024
            } else {
                32 * 1024 * 1024
            };
            kv_cache.memory_bytes().saturating_mul(2).min(cap)
        });
        if config.prefix_disk_swap && !gpu_resident_active {
            static SWAP_NONCE: AtomicU64 = AtomicU64::new(1);
            let nonce = SWAP_NONCE.fetch_add(1, Ordering::Relaxed);
            let swap_root = std::env::var("USERPROFILE")
                .or_else(|_| std::env::var("HOME"))
                .map(PathBuf::from)
                .unwrap_or_else(|_| std::env::temp_dir())
                .join(".cipanion")
                .join("kv_swap")
                .join(format!("session_{}_{}", std::process::id(), nonce));
            let disk_cap = if auto_tiny_guard {
                512 * 1024 * 1024
            } else {
                2 * 1024 * 1024 * 1024
            };
            radix_kv.enable_disk_swap(swap_root, disk_cap);
        }

        let mut rt = Self {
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
            logical_steps,
            is_looped_arch,
            keep_layers_warm,
            pinned_resident_layers,
            prefetcher,
            reader,
            moe_store,
            moe_vram_budget,
            pinned_packed_moe_keys: HashSet::new(),
            hot_profile_path,
            total_tokens_processed: 0,
            mtp,
            dflash,
            vision,
            lora_adapters: LoraAdapterStack::new(),
            draft_runtime,
            dflash_path,
            draft_tokens,
            ngram_speculative,
            kv_shift_sinks,
            engine,
            gpu_resident_active,
            gpu_resident_status,
            gpu_full_graph_warmed: false,
            radix_kv,
            kv_cache,
            recurrent: RecurrentStateCache::new(),
            hc_state: Vec::new(),
            sparse_indexer: SparseIndexerCache::new(),
            ple_ngram_buf: Vec::new(),
            ple_row_scratch: Vec::new(),
            ple_rows_idx: Vec::new(),
            cached_tokens: Vec::with_capacity(max_seq_len),
            scratch,
            hidden: vec![0.0; hidden_dim],
            logits: vec![0.0; vocab_size],
            max_seq_len,
            cancel_flag: None,
        };
        rt.sync_vram_hot_moe_experts();
        rt.prewarm_gpu_resident_weights();
        Ok(rt)
    }

    /// Attaches an optional external cancellation flag checked between layers and tokens so UI or
    /// HTTP stop requests interrupt even long prefill passes immediately.
    pub fn set_cancel_flag(&mut self, flag: Option<Arc<AtomicBool>>) {
        self.cancel_flag = flag;
    }

    #[inline]
    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancel_flag
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
    }

    pub fn shard_count(&self) -> usize {
        self.index.shard_count()
    }

    pub fn has_draft_model(&self) -> bool {
        self.draft_runtime.is_some() || self.dflash.is_some()
    }

    /// Returns `true` if this GGUF model carries an active Native Multi-Token Prediction (MTP/NextN) draft head.
    pub fn has_native_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Returns `true` when an auxiliary DFlash / EAGLE / Medusa drafter is attached.
    pub fn has_dflash_drafter(&self) -> bool {
        self.dflash.is_some()
    }

    /// Number of active Native MTP / NextN draft blocks loaded from this GGUF model.
    pub fn mtp_block_count(&self) -> usize {
        self.mtp.as_ref().map_or(0, NativeMtpEngine::block_count)
    }

    /// Returns `true` when executing a Looped Transformer (`inkling2_loop`) logical layer schedule.
    pub fn is_looped_arch(&self) -> bool {
        self.is_looped_arch
    }

    /// Total logical transformer layer visits per token (equals physical layers for standard models;
    /// expanded Prelude + Core × K + Coda count for looped transformers).
    pub fn logical_layer_count(&self) -> usize {
        self.logical_steps.len()
    }

    /// Returns live I/O, async lookahead prefetch, and profile-pinning telemetry for MoE models.
    pub fn moe_io_stats(&self) -> Option<MoeStoreIoStats> {
        self.moe_store.as_ref().map(MoeExpertStore::io_stats)
    }

    /// Atomically persists the learned MoE hot-expert usage profile (`CIPHOT01`) to disk.
    pub fn save_hot_expert_profile(&self) -> bool {
        let (Some(store), Some(path)) = (self.moe_store.as_ref(), self.hot_profile_path.as_ref())
        else {
            return false;
        };
        let prof = store.export_hot_profile(self.total_tokens_processed);
        if prof.entries.is_empty() {
            return false;
        }
        prof.save_atomic(path).is_ok()
    }

    /// Returns telemetry for the SGLang-style Radix Prefix KV-Cache Tree.
    pub fn radix_kv_stats(&self) -> RadixCacheStats {
        self.radix_kv.stats()
    }

    /// Returns the active KV-cache precision mode (`F32`, `F16`, `Fp8`, `Q8_0`, `Q4_0`, or `TurboQuant`).
    #[inline]
    pub fn kv_precision(&self) -> KvCachePrecision {
        self.kv_cache.config().precision
    }

    /// Uploads and pins promoted `VramHot` MoE experts (`gate`, `up`, `down`) into packed persistent
    /// CUDA VRAM slabs, and unpins any experts demoted out of `VramHot`.
    pub fn sync_vram_hot_moe_experts(&mut self) {
        if !self.engine.has_cuda_gpu() || self.moe_vram_budget == 0 {
            return;
        }
        let Some(ref mut store) = self.moe_store else {
            return;
        };
        let hot_keys = store.vram_hot_experts();
        let hot_set: HashSet<(u32, u32)> =
            hot_keys.iter().map(|k| (k.layer_index, k.expert_id)).collect();
        let demoted: Vec<(u32, u32)> = self
            .pinned_packed_moe_keys
            .difference(&hot_set)
            .copied()
            .collect();
        for (l, e) in demoted {
            self.engine.unpin_packed_moe_expert(l, e);
            self.pinned_packed_moe_keys.remove(&(l, e));
        }
        for key in hot_keys {
            let pair = (key.layer_index, key.expert_id);
            if self.pinned_packed_moe_keys.contains(&pair) {
                continue;
            }
            if let Ok(loaded) = store.load_expert(key.layer_index, key.expert_id)
                && let Ok(exp_w) = resolve_expert_ffn_weights(&self.index, loaded.payload)
            {
                #[inline]
                fn to_mat(m: cipanion_compute::ExpertMatrixView<'_>) -> GpuMatrixRef<'_> {
                    GpuMatrixRef {
                        bytes: m.bytes,
                        ggml_type: m.ggml_type,
                        n_rows: m.n_rows,
                        n_cols: m.n_cols,
                    }
                }
                if self.engine.pin_packed_moe_expert_typed(
                    key.layer_index,
                    key.expert_id,
                    exp_w.gate.map(to_mat),
                    to_mat(exp_w.up),
                    to_mat(exp_w.down),
                    self.moe_vram_budget,
                ) {
                    self.pinned_packed_moe_keys.insert(pair);
                }
            }
        }
    }

    pub fn draft_model_id(&self) -> Option<&str> {
        self.dflash
            .as_ref()
            .map(DFlashDraftEngine::model_id)
            .or_else(|| self.draft_runtime.as_deref().map(CipanionRuntime::model_id))
    }

    pub fn draft_tokens(&self) -> usize {
        self.draft_tokens
    }

    /// Whether zero-RAM N-gram / prompt-lookup speculative decoding is enabled.
    pub fn ngram_speculative(&self) -> bool {
        self.ngram_speculative
    }

    /// Number of leading Attention Sink tokens preserved during StreamingLLM KV-cache context shifts (`0` = disabled).
    pub fn kv_shift_sinks(&self) -> usize {
        self.kv_shift_sinks
    }

    /// Active CPU thread count dedicated to memory-bandwidth-bound single-token decode (`batch_size == 1`).
    pub fn decode_threads(&self) -> usize {
        self.engine.decode_threads()
    }

    /// Returns true if this model architecture supports exact in-place StreamingLLM KV-cache shifting
    /// (pure RoPE/NoPE attention layers; excludes recurrent SSM / Gated DeltaNet and compressed MLA caches).
    fn supports_kv_context_shift(&self) -> bool {
        if self.kv_shift_sinks == 0 || self.max_seq_len < 16 || self.uses_sequential_token_state_path() {
            return false;
        }
        let arch = &self.layout.arch;
        if matches!(
            arch.architecture.as_str(),
            "qwen35" | "qwen35moe" | "qwen3next" | "nemotron_h" | "nemotron_h_moe" | "mamba2"
        ) {
            return false;
        }
        if self.layer_ids.iter().any(|&l| arch.is_recurrent_layer(l)) {
            return false;
        }
        let has_mla = self.layout.layers.first().is_some_and(|l| {
            l.tensors
                .iter()
                .any(|t| t.role == LayerTensorRole::AttnKB || t.role == LayerTensorRole::AttnKvB)
        });
        !has_mla
    }

    /// Shifts the active KV-cache in-place using StreamingLLM Attention Sinks (`0..keep_sinks`)
    /// and exact per-layer RoPE delta rotation when generation reaches `max_seq_len`.
    /// Works identically for both host KV-cache and GPU-resident CUDA FP16 KV-cache.
    /// Returns `Ok(Some(new_pos))` if shifted, or `Ok(None)` if shifting is disabled/unsupported.
    fn try_shift_kv_context(&mut self) -> Result<Option<usize>> {
        if !self.supports_kv_context_shift() {
            return Ok(None);
        }
        let cur_len = self.cached_tokens.len();
        if cur_len < self.max_seq_len {
            return Ok(None);
        }
        let keep_sinks = self.kv_shift_sinks.min(self.max_seq_len / 4).max(1);
        let discard = ((cur_len.saturating_sub(keep_sinks)) / 2).max(1);
        let new_len = cur_len.saturating_sub(discard);
        if new_len <= keep_sinks || new_len >= cur_len {
            return Ok(None);
        }

        let arch = &self.layout.arch;
        let rope_scaling = rope_scaling_for_arch(arch);
        let rope_style = RopeStyle::for_architecture(&arch.architecture);
        let base_cfg = self.kv_cache.config();
        let layer_ids = &self.layer_ids;

        let make_layer_rope = |l_slot: usize| -> Option<KvShiftRopeParams> {
            let layer_idx = layer_ids.get(l_slot).copied().unwrap_or(l_slot as u32);
            if !arch.layer_uses_rope(layer_idx) {
                return None;
            }
            let hd = arch.layer_head_dim(layer_idx).unwrap_or(base_cfg.head_dim);
            if hd != base_cfg.head_dim || hd == 0 || (hd & 1) != 0 {
                return None;
            }
            Some(KvShiftRopeParams {
                rope_dim: arch.layer_rope_dim(layer_idx, hd),
                freq_base: arch.layer_rope_freq_base(layer_idx),
                scaling: rope_scaling,
                style: rope_style,
            })
        };

        if self.gpu_resident_active && self.kv_cache.config().max_seq_len < self.max_seq_len {
            let tmp_cfg = KvCacheConfig {
                n_layers: base_cfg.n_layers,
                n_kv_heads: base_cfg.n_kv_heads,
                head_dim: base_cfg.head_dim,
                max_seq_len: cur_len.max(1),
                precision: KvCachePrecision::F16,
            };
            let mut tmp_kv = KvCache::new(tmp_cfg)?;
            self.engine.gpu_sync_kv_to_host(&mut tmp_kv, cur_len)?;
            tmp_kv.shift_context_with_sinks_per_layer(keep_sinks, discard, make_layer_rope)?;
            self.engine.gpu_sync_kv_from_host(&tmp_kv)?;
        } else {
            self.kv_cache
                .shift_context_with_sinks_per_layer(keep_sinks, discard, make_layer_rope)?;
        }

        // Shift `cached_tokens` in lockstep (`[0..keep_sinks]` + `[keep_sinks+discard..cur_len]`).
        let tail_start = keep_sinks + discard;
        if tail_start <= self.cached_tokens.len() {
            self.cached_tokens.drain(keep_sinks..tail_start);
        }

        Ok(Some(self.cached_tokens.len()))
    }

    /// Attaches a lightweight resident draft GGUF model (full draft LLM or auxiliary DFlash/EAGLE/Medusa head)
    /// for lossless Speculative Decoding.
    pub fn attach_draft_model<P: AsRef<Path>>(
        &mut self,
        path: P,
        draft_tokens: usize,
    ) -> Result<()> {
        let p = path.as_ref();
        if DFlashDraftEngine::is_auxiliary_draft_file(p) {
            let dflash = DFlashDraftEngine::try_load(
                p,
                self.globals.hidden_dim,
                self.max_seq_len,
                self.kv_cache.config().precision,
            )?;
            self.draft_runtime = None;
            self.dflash = Some(dflash);
            self.dflash_path = Some(p.to_path_buf());
            self.draft_tokens = draft_tokens.clamp(1, 16);
            return Ok(());
        }
        let mut draft_cfg = RuntimeConfig::for_profile(self.profile);
        draft_cfg.context_len = Some(self.max_seq_len);
        draft_cfg.kv_precision = self.kv_cache.config().precision;
        draft_cfg.num_threads = self.engine.num_threads();
        draft_cfg.use_gpu = self.engine.has_cuda_gpu();
        draft_cfg.draft_model_path = None;
        let draft = CipanionRuntime::open(p, draft_cfg)?;
        if draft.globals.vocab_size != self.globals.vocab_size {
            return Err(RuntimeError::InvalidConfig(
                "draft model vocabulary size must match target model for lossless speculative decoding",
            ));
        }
        self.dflash = None;
        self.dflash_path = None;
        self.draft_runtime = Some(Box::new(draft));
        self.draft_tokens = draft_tokens.clamp(1, 16);
        Ok(())
    }

    /// Detaches any active speculative decoding draft model.
    pub fn detach_draft_model(&mut self) {
        self.draft_runtime = None;
        self.dflash = None;
        self.dflash_path = None;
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

    pub fn draft_model_path(&self) -> Option<&Path> {
        self.dflash_path
            .as_deref()
            .or_else(|| self.draft_runtime.as_deref().map(CipanionRuntime::model_path))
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
        if self.gpu_resident_active {
            self.engine.gpu_resident_kv_bytes()
        } else {
            self.kv_cache.memory_bytes()
        }
    }

    /// Returns `true` when the zero-sync single-stream GPU-resident CUDA pipeline is active.
    pub fn is_gpu_resident(&self) -> bool {
        self.gpu_resident_active
    }

    /// Returns `true` when requests should run directly on this runtime's single-stream
    /// GPU-resident pipeline rather than delegating to the continuous-batcher fallback
    /// (e.g., hybrid DeltaNet / Qwen 3.5 models that cannot use PagedAttention batching).
    pub fn prefers_direct_gpu_resident(&self) -> bool {
        let arch = &self.layout.arch;
        self.gpu_resident_active
            && (self.moe_store.is_some()
                || arch.uses_geglu()
                || arch.attn_logit_softcapping.is_some()
                || arch.final_logit_softcapping.is_some()
                || arch.attn_scale.is_some()
                || self.layer_ids.iter().any(|&l| {
                    arch.is_recurrent_layer(l) || arch.layer_sliding_window(l).is_some()
                })
                || matches!(
                    arch.architecture.as_str(),
                    "qwen35" | "qwen35moe" | "qwen3next"
                ))
    }

    /// Diagnostic reason string describing why GPU-resident mode is active or inactive.
    pub fn gpu_resident_status(&self) -> &'static str {
        self.gpu_resident_status
    }

    /// Returns `(graph_captures, graph_launches)` telemetry for full-model CUDA Graph decode.
    pub fn cuda_graph_stats(&self) -> (u64, u64) {
        self.engine.cuda_graph_stats()
    }

    /// Returns detailed CUDA HPC telemetry (active KV compression mode, graphs, argmax, fused kernels, cluster stats).
    pub fn cuda_hpc_stats(&self) -> Option<CudaHpcStats> {
        self.engine.cuda_hpc_stats()
    }

    #[inline]
    fn is_cuda_graph_ineligible(&self) -> bool {
        let arch = &self.layout.arch;
        self.moe_store.is_some()
            || arch.uses_hyper_connections()
            || arch.indexer_head_count.unwrap_or(0) > 0
            || !arch.ple_layers.is_empty()
            || arch.attn_logit_softcapping.is_some()
            || arch.attn_scale.is_some()
            || matches!(arch.architecture.as_str(), "qwen35moe" | "qwen4exp")
            || self
                .layer_ids
                .iter()
                .any(|&l| arch.layer_sliding_window(l).is_some())
    }

    #[inline]
    fn uses_sequential_token_state_path(&self) -> bool {
        let arch = &self.layout.arch;
        arch.uses_hyper_connections()
            || !arch.ple_layers.is_empty()
            || arch.indexer_head_count.unwrap_or(0) > 0
    }

    fn truncate_state(&mut self, new_len: usize) {
        self.cached_tokens.truncate(new_len);
        self.kv_cache.truncate(new_len);
        self.sparse_indexer.truncate(new_len);
        self.recurrent.truncate_tokens(new_len);
        if new_len == 0 {
            self.kv_cache.clear();
            self.recurrent.clear();
            self.sparse_indexer.clear();
            self.engine.gpu_clear_recurrent_state();
        }
    }

    fn apply_final_norm(
        &self,
        hidden: &[f32],
        hc_state: Option<&[f32]>,
        eps: f32,
        scratch: &mut TransformerScratch,
        normed_out: &mut [f32],
    ) -> Result<()> {
        let hidden_dim = self.globals.hidden_dim;
        if let (Some(hc_buf), Some(hnorm), Some(hdown), Some(hup)) = (
            hc_state,
            self.globals.output_hc_norm.as_ref(),
            self.globals.output_hc_down.as_ref(),
            self.globals.output_hc_up.as_ref(),
        ) {
            let hc = self.layout.arch.hc_mult();
            hc_apply_head_low_rank(
                &self.engine,
                hc_buf,
                hidden_dim,
                hc,
                eps,
                &hnorm.bytes,
                hnorm.ggml_type,
                &hdown.bytes,
                hdown.ggml_type,
                hdown.n_rows,
                hdown.n_cols,
                &hup.bytes,
                hup.ggml_type,
                hup.n_rows,
                hup.n_cols,
                normed_out,
            )?;
            return Ok(());
        }

        if let (Some(hc_buf), Some(hfn), Some(hbase), Some(hscale)) = (
            hc_state,
            self.globals.output_hc_fn.as_ref(),
            self.globals.output_hc_base.as_ref(),
            self.globals.output_hc_scale.as_ref(),
        ) {
            let hc = self.layout.arch.hc_mult();
            let hc_eps = self.layout.arch.hc_eps.unwrap_or(1e-4);
            let iters = self.layout.arch.hc_sinkhorn_iters.unwrap_or(20) as usize;
            scratch.aux_e.resize(hidden_dim, 0.0);
            hc_apply_head_sinkhorn(
                &self.engine,
                hc_buf,
                hidden_dim,
                hc,
                eps,
                hc_eps,
                iters,
                &hfn.bytes,
                hfn.ggml_type,
                hfn.n_rows,
                hfn.n_cols,
                &hbase.bytes,
                hbase.ggml_type,
                &hscale.bytes,
                hscale.ggml_type,
                &mut scratch.aux_e,
            )?;
            if !self.globals.output_norm_bytes.is_empty() {
                scratch.tmp_1d.resize(hidden_dim, 0.0);
                dequantize_row(
                    &self.globals.output_norm_bytes,
                    self.globals.output_norm_type,
                    &mut scratch.tmp_1d,
                )?;
                rms_norm(normed_out, &scratch.aux_e, &scratch.tmp_1d, eps)?;
            } else {
                normed_out.copy_from_slice(&scratch.aux_e);
            }
            return Ok(());
        }

        scratch.tmp_1d.resize(hidden_dim, 0.0);
        dequantize_row(
            &self.globals.output_norm_bytes,
            self.globals.output_norm_type,
            &mut scratch.tmp_1d,
        )?;
        rms_norm(normed_out, hidden, &scratch.tmp_1d, eps)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_final_logits(
        &self,
        hidden: &[f32],
        hc_state: Option<&[f32]>,
        vocab_size: usize,
        eps: f32,
        final_softcap: Option<f32>,
        scratch: &mut TransformerScratch,
        out_logits: &mut [f32],
    ) -> Result<()> {
        if hc_state.is_some()
            && (self.globals.output_hc_norm.is_some() || self.globals.output_hc_fn.is_some())
        {
            let hidden_dim = self.globals.hidden_dim;
            scratch.normed.resize(hidden_dim, 0.0);
            let mut normed_head = vec![0.0f32; hidden_dim];
            self.apply_final_norm(hidden, hc_state, eps, scratch, &mut normed_head)?;
            scratch.normed.copy_from_slice(&normed_head);
            let out_slice = &mut out_logits[..vocab_size];
            self.engine.matvec(
                self.globals.lm_head_bytes(),
                self.globals.output_type,
                vocab_size,
                hidden_dim,
                &scratch.normed,
                out_slice,
            )?;
            if let Some(cap) = final_softcap {
                softcap_logits_inplace(out_slice, cap);
            }
            Ok(())
        } else {
            forward_lm_head_with_softcap(
                &self.engine,
                hidden,
                &self.globals.output_norm_bytes,
                self.globals.output_norm_type,
                self.globals.lm_head_bytes(),
                self.globals.output_type,
                vocab_size,
                eps,
                final_softcap,
                scratch,
                out_logits,
            )?;
            Ok(())
        }
    }

    /// Pre-warms Full-VRAM model layer matrices, norms, `output_norm`, and `lm_head` into CUDA VRAM
    /// at model load so decode token 0 captures the full-model CUDA Graph immediately.
    fn prewarm_gpu_resident_weights(&mut self) {
        let (vram_l, ram_l, nvme_l) = self.plan.layer_tier_counts();
        if !self.gpu_resident_active
            || !self.keep_layers_warm
            || self.is_cuda_graph_ineligible()
            || self.is_looped_arch
            || self.globals.per_layer_model_proj.is_some()
            || !matches!(self.profile, RuntimeProfile::Hpc | RuntimeProfile::Balanced)
            || vram_l == 0
            || ram_l > 0
            || nvme_l > 0
        {
            return;
        }
        let mut all_warmed = true;
        let layer_ids = self.layer_ids.clone();
        for &layer_id in &layer_ids {
            let Ok(loaded) = self.prefetcher.take_layer(layer_id) else {
                all_warmed = false;
                break;
            };
            let mut layer_ok = true;
            for (slice, bytes) in loaded.iter_tensors() {
                let info = &self.index.tensors[slice.tensor_index];
                let shape = info.shape();
                if shape.len() == 1
                    && matches!(info.dtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
                {
                    let ok = self
                        .engine
                        .prewarm_f32_vec(GpuVectorRef {
                            bytes,
                            ggml_type: info.dtype,
                            len: shape[0] as usize,
                        })
                        .unwrap_or(false);
                    if !ok {
                        layer_ok = false;
                        break;
                    }
                } else if shape.len() == 2 && self.engine.supports_gpu_type(info.dtype) {
                    let ok = self
                        .engine
                        .prewarm_weight(GpuMatrixRef {
                            bytes,
                            ggml_type: info.dtype,
                            n_rows: shape[1] as usize,
                            n_cols: shape[0] as usize,
                        })
                        .unwrap_or(false);
                    if !ok {
                        layer_ok = false;
                        break;
                    }
                }
            }
            let _ = self.prefetcher.release_layer(loaded, true);
            if !layer_ok {
                all_warmed = false;
                break;
            }
        }
        if all_warmed {
            let hidden_dim = self.globals.hidden_dim;
            let norm_ok = self
                .engine
                .prewarm_f32_vec(GpuVectorRef {
                    bytes: &self.globals.output_norm_bytes,
                    ggml_type: self.globals.output_norm_type,
                    len: hidden_dim,
                })
                .unwrap_or(false);
            let head_ok = self
                .engine
                .prewarm_weight(GpuMatrixRef {
                    bytes: self.globals.lm_head_bytes(),
                    ggml_type: self.globals.output_type,
                    n_rows: self.globals.vocab_size,
                    n_cols: hidden_dim,
                })
                .unwrap_or(false);
            all_warmed = norm_ok && head_ok;
        }
        if all_warmed {
            self.gpu_full_graph_warmed = true;
        }
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn tied_embeddings(&self) -> bool {
        self.globals.tied_embeddings
    }

    /// Returns `true` if this loaded model is a dedicated vector-embedding encoder (not a Chat LLM).
    pub fn is_embedding_only(&self) -> bool {
        self.layout.arch.is_bidirectional_embedding()
            || crate::model_hub::is_embedding_only_model(
                &self.model_id,
                &self.layout.arch.architecture,
            )
            || self
                .model_path
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|fname| {
                    crate::model_hub::is_embedding_only_model(
                        fname,
                        &self.layout.arch.architecture,
                    )
                })
    }

    pub fn keep_layers_warm(&self) -> bool {
        self.keep_layers_warm
    }

    pub fn stream_telemetry(&self) -> StreamTelemetry {
        self.prefetcher.telemetry()
    }

    /// Returns the most recently computed vocabulary logit vector from [`Self::forward_token`]
    /// or [`Self::forward_tokens_batch`].
    pub fn last_logits(&self) -> &[f32] {
        &self.logits
    }

    /// Number of token positions currently resident in the prefix KV-cache.
    pub fn cached_token_count(&self) -> usize {
        self.cached_tokens.len()
    }

    /// Clears the KV-cache, recurrent SSM/DeltaNet states, sparse indexer cache, and prefix token history.
    pub fn clear_kv_cache(&mut self) {
        self.truncate_state(0);
        self.gpu_full_graph_warmed = false;
        self.engine.gpu_invalidate_decode_graph();
        if let Some(ref mut mtp) = self.mtp {
            mtp.clear_kv();
        }
        if let Some(ref mut dflash) = self.dflash {
            dflash.clear_kv();
        }
        if let Some(ref mut draft) = self.draft_runtime {
            draft.clear_kv_cache();
        }
    }

    /// Computes a stable 64-bit model fingerprint used to validate persistent `.ckv` KV snapshots.
    pub fn kv_model_fingerprint(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, data: &[u8]| {
            for &b in data {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        mix(&mut h, self.model_id.as_bytes());
        mix(&mut h, self.layout.arch.architecture.as_bytes());
        mix(&mut h, &(self.layout.layers.len() as u64).to_le_bytes());
        mix(&mut h, &(self.kv_cache.config().n_kv_heads as u64).to_le_bytes());
        mix(&mut h, &(self.kv_cache.config().head_dim as u64).to_le_bytes());
        mix(&mut h, &(self.globals.vocab_size as u64).to_le_bytes());
        h
    }

    /// Persists the active prefix KV-cache and token history to a verified `.ckv` file on NVMe SSD,
    /// enabling instant `< 100 ms` TTFT restoration across restarts or project switches.
    ///
    /// When GPU-resident FP16 KV-cache is active on CUDA (where the host `kv_cache` is a 1-token
    /// stub to save RAM), automatically exports GPU VRAM KV layers into a transient F16 host buffer
    /// before serializing the `.ckv` snapshot.
    pub fn save_kv_snapshot<P: AsRef<Path>>(&mut self, path: P) -> Result<usize> {
        let path = path.as_ref();
        let fp = self.kv_model_fingerprint();
        let bytes = if self.gpu_resident_active && self.kv_cache.seq_len() < self.cached_tokens.len()
        {
            let base_cfg = self.kv_cache.config();
            let tmp_cfg = KvCacheConfig {
                n_layers: base_cfg.n_layers,
                n_kv_heads: base_cfg.n_kv_heads,
                head_dim: base_cfg.head_dim,
                max_seq_len: self.cached_tokens.len().max(1),
                precision: KvCachePrecision::F16,
            };
            let mut tmp_kv = KvCache::new(tmp_cfg)?;
            self.engine
                .gpu_sync_kv_to_host(&mut tmp_kv, self.cached_tokens.len())?;
            tmp_kv.to_ckv_snapshot(&self.cached_tokens, fp)?
        } else {
            self.kv_cache.to_ckv_snapshot(&self.cached_tokens, fp)?
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(path, &bytes)?;
        Ok(bytes.len())
    }

    /// Loads a verified `.ckv` snapshot from NVMe SSD directly into the active KV-cache (or directly
    /// into GPU-resident FP16 VRAM when CUDA resident mode is active) and commits full pages into
    /// the in-RAM Radix Prefix Tree. Returns the restored token count.
    pub fn load_kv_snapshot<P: AsRef<Path>>(&mut self, path: P) -> Result<usize> {
        let bytes = std::fs::read(path.as_ref())?;
        let fp = self.kv_model_fingerprint();
        let tokens = if self.gpu_resident_active
            && self.kv_cache.config().max_seq_len < self.max_seq_len
        {
            let base_cfg = self.kv_cache.config();
            let tmp_cfg = KvCacheConfig {
                n_layers: base_cfg.n_layers,
                n_kv_heads: base_cfg.n_kv_heads,
                head_dim: base_cfg.head_dim,
                max_seq_len: self.max_seq_len.max(1),
                precision: KvCachePrecision::F16,
            };
            let mut tmp_kv = KvCache::new(tmp_cfg)?;
            let toks = tmp_kv.load_ckv_snapshot(&bytes, fp)?;
            if !toks.is_empty() {
                self.engine.gpu_sync_kv_from_host(&tmp_kv)?;
            }
            toks
        } else {
            let toks = self.kv_cache.load_ckv_snapshot(&bytes, fp)?;
            if self.gpu_resident_active && !toks.is_empty() {
                self.engine.gpu_sync_kv_from_host(&self.kv_cache)?;
            }
            toks
        };
        self.recurrent.clear();
        self.sparse_indexer.clear();
        self.engine.gpu_clear_recurrent_state();
        self.cached_tokens = tokens;
        let restored = self.cached_tokens.len();
        if !self.gpu_resident_active && restored >= cipanion_compute::KV_PAGE_TOKENS {
            self.radix_kv
                .commit_from_kv(&self.cached_tokens, &self.kv_cache);
        }
        Ok(restored)
    }

    /// Intelligently classifies whether `raw_query` requires project document retrieval and, if so,
    /// rewrites colloquial/slang/abbreviated/follow-up text into a formal search query **without
    /// erasing the conversation's Prefix KV-Cache**.
    ///
    /// - Returns [`RagRewriteOutcome::SkipRag`] when the user message is casual chitchat, an
    ///   emotional reaction (`"malas"`, `"penat la"`), or general conversation unrelated to
    ///   document lookup.
    /// - Returns [`RagRewriteOutcome::Rewritten`] when rewritten into formal search keywords.
    /// - Always restores `cached_tokens` + `kv_cache` to `saved_kv_len` (**0% KV-cache loss**).
    pub fn rewrite_rag_query_preserving_kv(
        &mut self,
        raw_query: &str,
        project_name: Option<&str>,
        recent_context: Option<&str>,
    ) -> Result<RagRewriteOutcome> {
        self.rewrite_rag_query_with_scope_preserving_kv(raw_query, project_name, None, recent_context)
    }

    /// Scope-aware variant of [`Self::rewrite_rag_query_preserving_kv`] that also incorporates a
    /// concise workspace scope/system-prompt hint when judging off-topic vs document queries.
    pub fn rewrite_rag_query_with_scope_preserving_kv(
        &mut self,
        raw_query: &str,
        project_name: Option<&str>,
        project_scope: Option<&str>,
        recent_context: Option<&str>,
    ) -> Result<RagRewriteOutcome> {
        let q = raw_query.trim();
        if q.is_empty() {
            return Ok(RagRewriteOutcome::SkipRag);
        }

        let saved_kv_len = self.cached_tokens.len();
        let proj_hint = project_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|p| format!(" in workspace \"{p}\""))
            .unwrap_or_default();
        let scope_hint = project_scope
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| {
                let clipped: String = s.chars().take(140).collect();
                format!(" (Scope: {clipped})")
            })
            .unwrap_or_default();
        // Never risk evicting a nearly-full conversation KV-cache just for a query rewrite.
        if saved_kv_len > 0 && saved_kv_len.saturating_add(160) >= self.max_seq_len {
            return Ok(RagRewriteOutcome::Unchanged);
        }

        let sys_instruction = format!(
            "Task:\n1. If the user message is casual chitchat, greetings, emotions, thanks, or banter unrelated to searching project documents{proj_hint}{scope_hint}, reply with one word only: NONE\n2. Otherwise, rewrite it using prior context into a clear, formal standalone search query in the user's own language (resolving pronouns, typos, or shorthand). If the message is NOT in English and documents may also be in English or technical terms apply, append ` || <concise English search query>` on the same single line. Reply with one line only and no explanation."
        );

        let branch_res: Result<String> = (|| {
            let mut pos = if saved_kv_len > 0 {
                // In-place KV-preserving branch: the model sees the entire prior conversation
                // already resident in GPU/CPU KV-cache with ZERO re-prefill of previous turns!
                let user_msg = format!("{sys_instruction}\nUser message: {q}");
                let suffix = self.tokenizer.format_branch_turn(
                    &self.layout.arch.architecture,
                    &user_msg,
                    true,
                );
                let branch_tokens = self.tokenizer.encode(&suffix, Some(false));
                if branch_tokens.is_empty()
                    || saved_kv_len + branch_tokens.len() + 44 >= self.max_seq_len
                {
                    return Ok(String::new());
                }
                self.forward_tokens_batch(&branch_tokens, saved_kv_len, true)?;
                saved_kv_len + branch_tokens.len()
            } else {
                // Cold Turn 1: standalone compact normalizer + chitchat classifier prompt.
                let ctx_block = recent_context
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|c| {
                        let clipped: String = c.chars().take(480).collect();
                        format!("Previous context (use only if this is a follow-up; if the user switched topics, keep the new topic):\n{clipped}\n\n")
                    })
                    .unwrap_or_default();
                let msgs = [
                    ChatMessage {
                        role: ChatRole::System,
                        content: sys_instruction,
                    },
                    ChatMessage {
                        role: ChatRole::User,
                        content: format!("{ctx_block}User message: {q}"),
                    },
                ];
                let prompt = self.tokenizer.format_chat_prompt_with_options(
                    &self.layout.arch.architecture,
                    &msgs,
                    Some(false),
                );
                let mut prompt_tokens = self.tokenizer.encode(&prompt, None);
                if prompt_tokens.is_empty() {
                    return Ok(String::new());
                }
                let max_p = self.max_seq_len.saturating_sub(44).max(1);
                if prompt_tokens.len() > max_p {
                    prompt_tokens.truncate(max_p);
                }
                self.forward_tokens_batch(&prompt_tokens, 0, true)?;
                prompt_tokens.len()
            };

            let mut sampler = Sampler::new(SamplingParams {
                temperature: 0.0,
                top_k: 1,
                top_p: 1.0,
                repeat_penalty: 1.05,
                repeat_last_n: 32,
                seed: 42,
                ..SamplingParams::default()
            });
            let mut decoder = Utf8StreamDecoder::new();
            let mut history: Vec<u32> = Vec::with_capacity(40);
            let mut raw_out = String::new();
            const MAX_REWRITE_TOKENS: usize = 36;

            for step in 0..MAX_REWRITE_TOKENS {
                let tok = sampler.sample(&self.logits, &history);
                if self.tokenizer.is_stop_token(tok) {
                    break;
                }
                let piece = decoder.push_bytes(&self.tokenizer.token_to_bytes(tok, true));
                raw_out.push_str(&piece);
                history.push(tok);

                let trimmed = raw_out.trim_start();
                let cleaned_early = trimmed
                    .trim_matches(|c: char| matches!(c, '`' | '*' | '"' | '\'' | '-' | ' ' | '\t' | '.'))
                    .to_ascii_lowercase();
                // Stop immediately if the model emitted `NONE` (saves an extra 36-layer forward_token pass)
                // or finished the first line of the rewritten query.
                if trimmed.contains('\n')
                    || matches!(cleaned_early.as_str(), "none" | "tiada")
                {
                    break;
                }
                if step + 1 < MAX_REWRITE_TOKENS && pos < self.max_seq_len {
                    self.forward_token(tok, pos, true)?;
                    pos += 1;
                }
            }
            raw_out.push_str(&decoder.flush());
            Ok(raw_out)
        })();

        // Always restore the exact pre-branch KV-cache boundary (0% KV-cache loss!).
        if saved_kv_len == 0 {
            self.clear_kv_cache();
        } else {
            self.cached_tokens.truncate(saved_kv_len);
            self.kv_cache.truncate(saved_kv_len);
        }

        let raw_text = branch_res?;
        Ok(classify_or_sanitize_rag_rewrite(&raw_text, q))
    }

    /// Runs one forward pass for `token_id` at sequence position `pos`.
    ///
    /// When `compute_logits` is `false` (intermediate prompt prefill tokens), skips the final
    /// `output.weight` projection while still populating every layer's KV-cache.
    pub fn forward_token(&mut self, token_id: u32, pos: usize, compute_logits: bool) -> Result<()> {
        if pos < self.cached_tokens.len() {
            self.truncate_state(pos);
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

        let ple_per_layer =
            self.compute_ple_inputs(&self.hidden, Some(&[clamped_id as u32]), 1)?;

        // Prepare hashed PLE N-gram row gathers (`qwen4exp` / `deepseek41`) before layer loop.
        let has_ple_ngram = if !self.layout.arch.ple_layers.is_empty()
            && let Some(ref ple_table) = self.globals.per_layer_tok_embd
        {
            self.recurrent.truncate_tokens(pos);
            compute_ple_ngram_row_indices(
                &self.layout.arch,
                clamped_id as u32,
                self.recurrent.prev_tokens_before(pos),
                &mut self.ple_rows_idx,
            )?;
            let row_dim = ple_table.n_cols();
            let total_dim = row_dim.saturating_mul(self.ple_rows_idx.len());
            self.ple_ngram_buf.resize(total_dim, 0.0);
            for (h, &row_id) in self.ple_rows_idx.iter().enumerate() {
                let dst = &mut self.ple_ngram_buf[h * row_dim..(h + 1) * row_dim];
                ple_table.read_row_into(&self.reader, row_id, &mut self.ple_row_scratch, dst)?;
            }
            self.recurrent.push_token(clamped_id as u32);
            !self.ple_ngram_buf.is_empty()
        } else {
            false
        };

        let uses_hc = self.layout.arch.uses_hyper_connections();
        if uses_hc {
            let hc = self.layout.arch.hc_mult();
            let hidden_dim = self.globals.hidden_dim;
            self.hc_state.resize(hidden_dim * hc, 0.0);
            for c in 0..hc {
                self.hc_state[c * hidden_dim..(c + 1) * hidden_dim].copy_from_slice(&self.hidden);
            }
        }

        let arch = &self.layout.arch;
        let eps = arch.rms_norm_eps.unwrap_or(1e-5);

        if self.gpu_resident_active && self.lora_adapters.is_empty() {
            let hidden_dim = self.globals.hidden_dim;
            let is_hybrid_or_moe = self.is_cuda_graph_ineligible();
            // Ultra-fast single-launch full-model CUDA Graph decode replay: skips ALL 28-layer
            // host prefetcher lookups, weight fingerprinting, and ~300 WDDM kernel submissions!
            let mut ran_full_graph = false;
            if compute_logits
                && !is_hybrid_or_moe
                && self.engine.gpu_try_replay_decode_graph(
                    &mut self.hidden,
                    pos,
                    &mut self.logits,
                )?
            {
                ran_full_graph = true;
            } else if compute_logits && !is_hybrid_or_moe && self.gpu_full_graph_warmed {
                let n_heads = arch.head_count.unwrap_or(1) as usize;
                let n_kv_heads = arch.head_count_kv.unwrap_or(n_heads as u32) as usize;
                let head_dim = arch.effective_head_dim().unwrap_or(hidden_dim / n_heads.max(1));
                let q_dim = n_heads * head_dim;
                let kv_dim = n_kv_heads * head_dim;
                let ffn_dim = arch.feed_forward_length.unwrap_or(hidden_dim as u32 * 4) as usize;
                if self.engine.gpu_begin_decode_graph_capture(
                    &self.hidden,
                    pos,
                    hidden_dim,
                    q_dim,
                    kv_dim,
                    ffn_dim,
                    self.globals.vocab_size,
                )? {
                    if let Some(&first_layer) = self.layer_ids.first() {
                        let _ = self.prefetcher.prefetch_layer(first_layer)?;
                    }
                    for (step, &layer_id) in self.layer_ids.iter().enumerate() {
                        let loaded = self.prefetcher.take_layer(layer_id)?;
                        if let Some(&next_id) = self.layer_ids.get(step + 1) {
                            let _ = self.prefetcher.prefetch_layer(next_id)?;
                        }
                        let res = forward_layer_gpu_resident(
                            &self.engine,
                            &self.index,
                            arch,
                            &loaded,
                            pos,
                            1,
                        );
                        let keep_this_warm =
                            self.keep_layers_warm || step < self.pinned_resident_layers;
                        let release_res = self.prefetcher.release_layer(loaded, keep_this_warm);
                        res?;
                        release_res?;
                    }
                    let lm_head = GpuLmHeadParams {
                        output_norm: GpuVectorRef {
                            bytes: &self.globals.output_norm_bytes,
                            ggml_type: self.globals.output_norm_type,
                            len: hidden_dim,
                        },
                        lm_head: GpuMatrixRef {
                            bytes: self.globals.lm_head_bytes(),
                            ggml_type: self.globals.output_type,
                            n_rows: self.globals.vocab_size,
                            n_cols: hidden_dim,
                        },
                        eps,
                        final_logit_softcap: arch.final_logit_softcapping,
                        logits_out: &mut self.logits,
                    };
                    ran_full_graph = self.engine.gpu_finish_decode_graph_capture(
                        hidden_dim,
                        &mut self.hidden,
                        lm_head,
                    )?;
                }
            }

            if !ran_full_graph {
                if let Some(&first_layer) = self.layer_ids.first() {
                    let _ = self.prefetcher.prefetch_layer(first_layer)?;
                }
                self.engine.gpu_begin_forward(&self.hidden, 1, hidden_dim)?;

                for (step, &layer_id) in self.layer_ids.iter().enumerate() {
                    let loaded = self.prefetcher.take_layer(layer_id)?;
                    if let Some(&next_id) = self.layer_ids.get(step + 1) {
                        let _ = self.prefetcher.prefetch_layer(next_id)?;
                    }
                    let is_moe_layer = loaded
                        .iter_tensors()
                        .any(|(s, _)| s.role == LayerTensorRole::FfnGateInp);
                    let res = if is_moe_layer
                        && let Some(ref mut store) = self.moe_store
                    {
                        forward_layer_gpu_resident_moe(
                            &self.engine,
                            &self.index,
                            arch,
                            &loaded,
                            pos,
                            1,
                            store,
                            &mut self.scratch,
                        )
                    } else {
                        forward_layer_gpu_resident(
                            &self.engine,
                            &self.index,
                            arch,
                            &loaded,
                            pos,
                            1,
                        )
                    };
                    let keep_this_warm =
                        self.keep_layers_warm || step < self.pinned_resident_layers;
                    let release_res = self.prefetcher.release_layer(loaded, keep_this_warm);
                    res?;
                    release_res?;
                }

                let lm_head = if compute_logits {
                    Some(GpuLmHeadParams {
                        output_norm: GpuVectorRef {
                            bytes: &self.globals.output_norm_bytes,
                            ggml_type: self.globals.output_norm_type,
                            len: hidden_dim,
                        },
                        lm_head: GpuMatrixRef {
                            bytes: self.globals.lm_head_bytes(),
                            ggml_type: self.globals.output_type,
                            n_rows: self.globals.vocab_size,
                            n_cols: hidden_dim,
                        },
                        eps,
                        final_logit_softcap: arch.final_logit_softcapping,
                        logits_out: &mut self.logits,
                    })
                } else {
                    None
                };
                self.engine
                    .gpu_finish_forward(1, hidden_dim, &mut self.hidden, lm_head)?;
                if compute_logits && !is_hybrid_or_moe {
                    self.gpu_full_graph_warmed = true;
                }
            }
        } else {
            if let Some(&first_layer) = self.layer_ids.first() {
                let _ = self.prefetcher.prefetch_layer(first_layer)?;
            }
            for (step, &(layer_id, loop_pass)) in self.logical_steps.iter().enumerate() {
                if self.is_cancelled() {
                    return Err(RuntimeError::Http("generation cancelled".to_owned()));
                }
                let loaded = self.prefetcher.take_layer(layer_id)?;
                if let Some(&(next_id, _)) = self.logical_steps.get(step + 1)
                    && next_id != layer_id
                {
                    let _ = self.prefetcher.prefetch_layer(next_id)?;
                }

                let mut ctx = ForwardLayerContext {
                    recurrent: Some(&mut self.recurrent),
                    ple_input: ple_per_layer
                        .as_ref()
                        .and_then(|p| p.get(layer_id as usize))
                        .map(Vec::as_slice),
                    ple_ngram_emb: has_ple_ngram.then_some(self.ple_ngram_buf.as_slice()),
                    hc_state: uses_hc.then_some(&mut self.hc_state),
                    sparse_indexer: Some(&mut self.sparse_indexer),
                    lora: (!self.lora_adapters.is_empty()).then_some(&self.lora_adapters),
                    kv_layer_override: self.is_looped_arch.then_some(step),
                    loop_pass,
                };
                let res = forward_layer_ex(
                    &self.engine,
                    &self.index,
                    arch,
                    &loaded,
                    pos,
                    &mut self.hidden,
                    &mut self.kv_cache,
                    self.moe_store.as_mut(),
                    &mut ctx,
                    &mut self.scratch,
                );
                let keep_this_warm = self.keep_layers_warm
                    || self.is_looped_arch
                    || (layer_id as usize) < self.pinned_resident_layers;
                let release_res = self.prefetcher.release_layer(loaded, keep_this_warm);
                res?;
                release_res?;
            }

            if compute_logits {
                let hc_opt = uses_hc.then_some(self.hc_state.as_slice());
                let hidden_copy = self.hidden.clone();
                let mut scratch_tmp = std::mem::take(&mut self.scratch);
                let mut logits_tmp = std::mem::take(&mut self.logits);
                let res = self.compute_final_logits(
                    &hidden_copy,
                    hc_opt,
                    self.globals.vocab_size,
                    eps,
                    arch.final_logit_softcapping,
                    &mut scratch_tmp,
                    &mut logits_tmp,
                );
                self.scratch = scratch_tmp;
                self.logits = logits_tmp;
                res?;
                if !self.lora_adapters.is_empty() {
                    self.lora_adapters.apply_all(
                        "output.weight",
                        &self.scratch.normed,
                        &mut self.logits,
                        &mut self.scratch.aux_f,
                    );
                }
            }
        }

        if pos == self.cached_tokens.len() {
            self.cached_tokens.push(token_id);
        }

        Ok(())
    }

    /// Executes one autoregressive decode step via the captured full-model CUDA Graph + in-graph GPU
    /// argmax (`cuda_hpc_ptx`), returning the next greedy token directly without copying full logits
    /// back to host memory. Returns `Ok(None)` when graph replay is unavailable or not yet captured.
    pub fn forward_token_greedy_gpu_graph(
        &mut self,
        token_id: u32,
        pos: usize,
    ) -> Result<Option<u32>> {
        if !self.gpu_resident_active
            || !self.lora_adapters.is_empty()
            || self.is_looped_arch
            || self.globals.per_layer_model_proj.is_some()
            || self.is_cuda_graph_ineligible()
            || pos < self.cached_tokens.len()
        {
            return Ok(None);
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
        let Some(next_tok) = self
            .engine
            .gpu_try_replay_decode_graph_argmax(&self.hidden, pos)?
        else {
            return Ok(None);
        };
        if pos == self.cached_tokens.len() {
            self.cached_tokens.push(token_id);
        }
        Ok(Some(next_tok))
    }

    /// Computes Gemma 4 / EmbeddingGemma 2 Per-Layer Embedding (PLE) inputs (`[n_layers][batch_size * ple_dim]`).
    pub(crate) fn compute_ple_inputs(
        &self,
        hidden_batch: &[f32],
        tokens: Option<&[u32]>,
        batch_size: usize,
    ) -> Result<Option<Vec<Vec<f32>>>> {
        let Some(ref proj) = self.globals.per_layer_model_proj else {
            return Ok(None);
        };
        let n_layers = self.layer_ids.len();
        let ple_dim = self
            .layout
            .arch
            .embedding_length_per_layer
            .map(|v| v as usize)
            .filter(|&v| v > 0)
            .unwrap_or_else(|| proj.n_rows / n_layers.max(1));
        if ple_dim == 0 || n_layers == 0 {
            return Ok(None);
        }

        let hidden_dim = self.globals.hidden_dim;
        let eps = self.layout.arch.rms_norm_eps.unwrap_or(1e-6);
        let inv_sqrt_embd = 1.0 / (hidden_dim.max(1) as f32).sqrt();
        let inv_sqrt_2 = std::f32::consts::FRAC_1_SQRT_2;

        let proj_norm_w = if let Some(ref pn) = self.globals.per_layer_proj_norm {
            let mut v = vec![0.0f32; pn.len];
            dequantize_row(&pn.bytes, pn.ggml_type, &mut v)?;
            Some(v)
        } else {
            None
        };

        let mut scaled_batch = vec![0.0f32; batch_size * hidden_dim];
        for (d, &v) in scaled_batch.iter_mut().zip(hidden_batch.iter()) {
            *d = v * inv_sqrt_embd;
        }
        let mut proj_batch = vec![0.0f32; batch_size * proj.n_rows];
        if batch_size > 0 {
            self.engine.matmul(
                &proj.bytes,
                proj.ggml_type,
                proj.n_rows,
                proj.n_cols,
                &scaled_batch,
                batch_size,
                &mut proj_batch,
            )?;
        }

        let mut per_layer: Vec<Vec<f32>> = vec![vec![0.0f32; batch_size * ple_dim]; n_layers];
        let mut normed_slice = vec![0.0f32; ple_dim];
        let has_tok_ple = self.globals.per_layer_tok_embd.is_some();
        let mut tok_ple_row = if has_tok_ple {
            vec![0.0f32; proj.n_rows]
        } else {
            Vec::new()
        };
        let tok_embd_scale = (ple_dim as f32).sqrt() * inv_sqrt_2;

        let mut tok_ple_raw = Vec::new();
        for b in 0..batch_size {
            let proj_out = &proj_batch[b * proj.n_rows..(b + 1) * proj.n_rows];

            let use_tok = if let (Some(tok_ple), Some(toks)) =
                (self.globals.per_layer_tok_embd.as_ref(), tokens)
            {
                let tid = (toks[b] as usize).min(tok_ple.n_rows().saturating_sub(1));
                tok_ple.read_row_into(&self.reader, tid, &mut tok_ple_raw, &mut tok_ple_row)?;
                true
            } else {
                false
            };

            for il in 0..n_layers {
                let src = &proj_out[il * ple_dim..(il + 1) * ple_dim];
                if let Some(ref nw) = proj_norm_w {
                    rms_norm(&mut normed_slice, src, nw, eps)?;
                } else {
                    normed_slice.copy_from_slice(src);
                }
                let dst = &mut per_layer[il][b * ple_dim..(b + 1) * ple_dim];
                if use_tok {
                    let t_src = &tok_ple_row[il * ple_dim..(il + 1) * ple_dim];
                    for i in 0..ple_dim {
                        dst[i] = normed_slice[i] * inv_sqrt_2 + t_src[i] * tok_embd_scale;
                    }
                } else {
                    dst.copy_from_slice(&normed_slice);
                }
            }
        }
        Ok(Some(per_layer))
    }

    /// Runs the Transformer block stack over a precomputed embedding matrix
    /// `hidden_batch` (`batch_size * hidden_dim`) at sequence positions `start_pos..start_pos + batch_size`.
    pub fn forward_embeddings_batch(
        &mut self,
        hidden_batch: &mut [f32],
        start_pos: usize,
        compute_last_logits: bool,
    ) -> Result<()> {
        self.forward_embeddings_batch_inner(hidden_batch, None, start_pos, compute_last_logits)
    }

    fn forward_embeddings_batch_inner(
        &mut self,
        hidden_batch: &mut [f32],
        tokens: Option<&[u32]>,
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
            self.truncate_state(start_pos);
        }

        let ple_per_layer = self.compute_ple_inputs(hidden_batch, tokens, batch_size)?;

        if let Some(&first_layer) = self.layer_ids.first() {
            let _ = self.prefetcher.prefetch_layer(first_layer)?;
        }

        let arch = &self.layout.arch;
        let eps = arch.rms_norm_eps.unwrap_or(1e-5);

        if self.gpu_resident_active && self.lora_adapters.is_empty() {
            self.engine
                .gpu_begin_forward(hidden_batch, batch_size, hidden_dim)?;

            for (step, &layer_id) in self.layer_ids.iter().enumerate() {
                if self.is_cancelled() {
                    return Err(RuntimeError::Http("generation cancelled".to_owned()));
                }
                let loaded = self.prefetcher.take_layer(layer_id)?;
                if let Some(&next_id) = self.layer_ids.get(step + 1) {
                    let _ = self.prefetcher.prefetch_layer(next_id)?;
                }

                let is_moe_layer = loaded
                    .iter_tensors()
                    .any(|(s, _)| s.role == LayerTensorRole::FfnGateInp);
                let res = if is_moe_layer
                    && let Some(ref mut store) = self.moe_store
                {
                    forward_layer_gpu_resident_moe(
                        &self.engine,
                        &self.index,
                        arch,
                        &loaded,
                        start_pos,
                        batch_size,
                        store,
                        &mut self.scratch,
                    )
                } else {
                    forward_layer_gpu_resident(
                        &self.engine,
                        &self.index,
                        arch,
                        &loaded,
                        start_pos,
                        batch_size,
                    )
                };
                let keep_this_warm =
                    self.keep_layers_warm || step < self.pinned_resident_layers;
                let release_res = self.prefetcher.release_layer(loaded, keep_this_warm);
                res?;
                release_res?;
            }

            if compute_last_logits {
                let lm_head = GpuLmHeadParams {
                    output_norm: GpuVectorRef {
                        bytes: &self.globals.output_norm_bytes,
                        ggml_type: self.globals.output_norm_type,
                        len: hidden_dim,
                    },
                    lm_head: GpuMatrixRef {
                        bytes: self.globals.lm_head_bytes(),
                        ggml_type: self.globals.output_type,
                        n_rows: self.globals.vocab_size,
                        n_cols: hidden_dim,
                    },
                    eps,
                    final_logit_softcap: arch.final_logit_softcapping,
                    logits_out: &mut self.logits,
                };
                self.engine.gpu_finish_forward(
                    batch_size,
                    hidden_dim,
                    &mut self.hidden,
                    Some(lm_head),
                )?;
                let is_hybrid_or_moe = self.moe_store.is_some()
                    || arch.attn_logit_softcapping.is_some()
                    || arch.attn_scale.is_some()
                    || matches!(arch.architecture.as_str(), "qwen35moe")
                    || self
                        .layer_ids
                        .iter()
                        .any(|&l| arch.layer_sliding_window(l).is_some());
                if !is_hybrid_or_moe {
                    self.gpu_full_graph_warmed = true;
                }
            } else {
                self.engine
                    .gpu_finish_forward(batch_size, hidden_dim, hidden_batch, None)?;
                let last_hidden =
                    &hidden_batch[(batch_size - 1) * hidden_dim..batch_size * hidden_dim];
                self.hidden.copy_from_slice(last_hidden);
            }
        } else {
            if let Some(&first_layer) = self.layer_ids.first() {
                let _ = self.prefetcher.prefetch_layer(first_layer)?;
            }
            for (step, &(layer_id, loop_pass)) in self.logical_steps.iter().enumerate() {
                if self.is_cancelled() {
                    return Err(RuntimeError::Http("generation cancelled".to_owned()));
                }
                let loaded = self.prefetcher.take_layer(layer_id)?;
                if let Some(&(next_id, _)) = self.logical_steps.get(step + 1)
                    && next_id != layer_id
                {
                    let _ = self.prefetcher.prefetch_layer(next_id)?;
                }

                let mut ctx = ForwardLayerContext {
                    recurrent: Some(&mut self.recurrent),
                    ple_input: ple_per_layer
                        .as_ref()
                        .and_then(|p| p.get(layer_id as usize))
                        .map(Vec::as_slice),
                    lora: (!self.lora_adapters.is_empty()).then_some(&self.lora_adapters),
                    kv_layer_override: self.is_looped_arch.then_some(step),
                    loop_pass,
                    ..Default::default()
                };
                let res = forward_layer_batch_ex(
                    &self.engine,
                    &self.index,
                    arch,
                    &loaded,
                    start_pos,
                    batch_size,
                    hidden_batch,
                    &mut self.kv_cache,
                    self.moe_store.as_mut(),
                    &mut ctx,
                    &mut self.scratch,
                );
                let keep_this_warm = self.keep_layers_warm
                    || self.is_looped_arch
                    || (layer_id as usize) < self.pinned_resident_layers;
                let release_res = self.prefetcher.release_layer(loaded, keep_this_warm);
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
                if !self.lora_adapters.is_empty() {
                    self.lora_adapters.apply_all(
                        "output.weight",
                        &self.scratch.normed,
                        &mut self.logits,
                        &mut self.scratch.aux_f,
                    );
                }
            }
        }

        Ok(())
    }

    /// Executes a Layer-Major Batched Prefill pass for `tokens` at sequence positions
    /// `start_pos..start_pos + tokens.len()`.
    pub fn forward_tokens_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        compute_last_logits: bool,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        if tokens.len() == 1 || self.uses_sequential_token_state_path() {
            for (i, &tok) in tokens.iter().enumerate() {
                self.forward_token(
                    tok,
                    start_pos + i,
                    compute_last_logits && i + 1 == tokens.len(),
                )?;
            }
            return Ok(());
        }

        let batch_size = tokens.len();
        let hidden_dim = self.globals.hidden_dim;
        let mut hidden_batch = vec![0.0f32; batch_size * hidden_dim];
        self.embed_tokens_into(tokens, &mut hidden_batch)?;
        self.forward_embeddings_batch_inner(
            &mut hidden_batch,
            Some(tokens),
            start_pos,
            compute_last_logits,
        )?;

        if start_pos == self.cached_tokens.len() {
            self.cached_tokens.extend_from_slice(tokens);
        }

        Ok(())
    }

    /// Executes a single-pass Layer-Major Batched forward over `tokens` (`start_pos..start_pos + B`),
    /// streaming each NVMe layer **once**, and computes vocabulary logits for **every** token position
    /// in the batch (`Vec<Vec<f32>>` of length `B`).
    ///
    /// Core primitive for lossless Speculative Decoding: verifies `K` drafted tokens + produces
    /// 1 bonus token from a single NVMe layer pass.
    pub fn forward_tokens_batch_all_logits(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let (logits, _) = self.forward_tokens_batch_all_logits_and_hiddens(tokens, start_pos)?;
        Ok(logits)
    }

    fn forward_tokens_batch_all_logits_and_hiddens(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<(Vec<Vec<f32>>, Vec<f32>)> {
        if tokens.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        if self.uses_sequential_token_state_path() {
            let hidden_dim = self.globals.hidden_dim;
            let mut all_logits = Vec::with_capacity(tokens.len());
            let mut hiddens = Vec::with_capacity(tokens.len() * hidden_dim);
            for (i, &tok) in tokens.iter().enumerate() {
                self.forward_token(tok, start_pos + i, true)?;
                all_logits.push(self.logits.clone());
                hiddens.extend_from_slice(&self.hidden);
            }
            return Ok((all_logits, hiddens));
        }
        let batch_size = tokens.len();
        let hidden_dim = self.globals.hidden_dim;
        let vocab_size = self.globals.vocab_size;

        let mut hidden_batch = vec![0.0f32; batch_size * hidden_dim];
        self.embed_tokens_into(tokens, &mut hidden_batch)?;
        self.forward_embeddings_batch(&mut hidden_batch, start_pos, false)?;

        if start_pos == self.cached_tokens.len() {
            self.cached_tokens.extend_from_slice(tokens);
        }

        let arch = &self.layout.arch;
        let eps = arch.rms_norm_eps.unwrap_or(1e-5);
        let mut all_logits = Vec::with_capacity(batch_size);
        for b in 0..batch_size {
            let h_slice = &hidden_batch[b * hidden_dim..(b + 1) * hidden_dim];
            let mut row_logits = vec![0.0f32; vocab_size];
            forward_lm_head_with_softcap(
                &self.engine,
                h_slice,
                &self.globals.output_norm_bytes,
                self.globals.output_norm_type,
                self.globals.lm_head_bytes(),
                self.globals.output_type,
                vocab_size,
                eps,
                arch.final_logit_softcapping,
                &mut self.scratch,
                &mut row_logits,
            )?;
            all_logits.push(row_logits);
        }

        if let Some(last) = all_logits.last() {
            self.logits.copy_from_slice(last);
        }

        Ok((all_logits, hidden_batch))
    }

    /// Synchronizes this runtime's KV-cache with `prefix_tokens` (reusing any matching cached prefix)
    /// and computes logits after the final token in `prefix_tokens`.
    fn sync_prefix_and_logits(&mut self, prefix_tokens: &[u32]) -> Result<()> {
        if prefix_tokens.is_empty() {
            return Ok(());
        }
        let common = self
            .cached_tokens
            .iter()
            .zip(prefix_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let reuse = common.min(prefix_tokens.len().saturating_sub(1));
        self.truncate_state(reuse);

        let uncached = &prefix_tokens[reuse..];
        // Larger prefill chunks amortize weight dequantization & PCIe/NVMe streaming passes across
        // up to 512 tokens at once (matching llama.cpp `-ub 512` for peak Tensor Core GEMM & FlashAttn).
        let chunk = if self.gpu_resident_active {
            if self.layout.arch.feed_forward_length.unwrap_or(0) > 16_384 {
                256
            } else {
                512
            }
        } else {
            128
        };
        let mut offset = 0usize;
        while offset < uncached.len() {
            let end = (offset + chunk).min(uncached.len());
            let is_last = end == uncached.len();
            self.forward_tokens_batch(&uncached[offset..end], reuse + offset, is_last)?;
            offset = end;
        }
        Ok(())
    }

    pub(crate) fn embed_tokens_into(&self, tokens: &[u32], dst_batch: &mut [f32]) -> Result<()> {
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
        let prompt = self.tokenizer.format_chat_prompt_with_options(
            &self.layout.arch.architecture,
            messages,
            params.enable_thinking,
        );
        let mut effective_params = params.clone();
        self.tokenizer.merge_default_chat_stops(
            &self.layout.arch.architecture,
            &mut effective_params.stop_sequences,
        );
        self.generate(&prompt, &effective_params, on_token)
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

        let (formatted, image_urls) = self.tokenizer.format_multimodal_prompt_with_options(
            &self.layout.arch.architecture,
            messages,
            params.enable_thinking,
        );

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

        self.run_embedded_prefill_and_decode(
            combined_embds,
            combined_ids,
            total_start,
            io_before,
            moe_hits_before,
            moe_misses_before,
            params,
            on_token,
        )
    }

    /// Prefills interleaved text segments and custom hidden-state embeddings (used by Vision & Qwen3-ASR)
    /// and decodes generated tokens.
    pub(crate) fn prefill_interleaved_embeddings_and_decode<F>(
        &mut self,
        pre_text: &str,
        custom_embeds: &[f32],
        n_custom_tokens: usize,
        post_text: &str,
        params: &GenerationParams,
        on_token: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(&GeneratedToken) -> bool,
    {
        let total_start = Instant::now();
        let io_before = self.total_nvme_bytes();
        let (moe_hits_before, moe_misses_before) = self.moe_cache_counters();
        let hidden_dim = self.globals.hidden_dim;
        if custom_embeds.len() != n_custom_tokens.saturating_mul(hidden_dim) {
            return Err(RuntimeError::InvalidConfig(
                "custom embedding length mismatch for hidden_dim",
            ));
        }

        let pre_toks = self.tokenizer.encode(pre_text, params.add_bos);
        let post_toks = self.tokenizer.encode(post_text, Some(false));
        let mut combined_embds = Vec::with_capacity(
            (pre_toks.len() + n_custom_tokens + post_toks.len()) * hidden_dim,
        );
        let mut combined_ids =
            Vec::with_capacity(pre_toks.len() + n_custom_tokens + post_toks.len());

        if !pre_toks.is_empty() {
            combined_embds.resize(pre_toks.len() * hidden_dim, 0.0);
            self.embed_tokens_into(&pre_toks, &mut combined_embds)?;
            combined_ids.extend_from_slice(&pre_toks);
        }
        if n_custom_tokens > 0 {
            combined_embds.extend_from_slice(custom_embeds);
            combined_ids.resize(combined_ids.len() + n_custom_tokens, u32::MAX);
        }
        if !post_toks.is_empty() {
            let start = combined_embds.len();
            combined_embds.resize(start + post_toks.len() * hidden_dim, 0.0);
            self.embed_tokens_into(&post_toks, &mut combined_embds[start..])?;
            combined_ids.extend_from_slice(&post_toks);
        }

        self.run_embedded_prefill_and_decode(
            combined_embds,
            combined_ids,
            total_start,
            io_before,
            moe_hits_before,
            moe_misses_before,
            params,
            on_token,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_embedded_prefill_and_decode<F>(
        &mut self,
        mut combined_embds: Vec<f32>,
        mut combined_ids: Vec<u32>,
        total_start: Instant,
        io_before: u64,
        moe_hits_before: u64,
        moe_misses_before: u64,
        params: &GenerationParams,
        on_token: F,
    ) -> Result<GenerationStats>
    where
        F: FnMut(&GeneratedToken) -> bool,
    {
        let hidden_dim = self.globals.hidden_dim;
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

        let text_history: Vec<u32> = combined_ids
            .into_iter()
            .filter(|&id| (id as usize) < self.globals.vocab_size)
            .collect();
        let mut effective_params = params.clone();
        self.tokenizer.merge_default_chat_stops(
            &self.layout.arch.architecture,
            &mut effective_params.stop_sequences,
        );
        self.run_decode_loop(
            text_history,
            total_positions,
            0,
            prefill_duration,
            total_start,
            io_before,
            moe_hits_before,
            moe_misses_before,
            &effective_params,
            on_token,
        )
    }

    fn tokenize_for_embed(&self, text: &str) -> Vec<u32> {
        let mut tokens = self.tokenizer.encode(text, None);
        let add_eos = self.index.get_bool("tokenizer.ggml.add_eos_token") == Some(true);
        let eos_opt = self.tokenizer.eos_token_id();
        let needs_eos = add_eos && eos_opt.is_some_and(|eos| tokens.last().copied() != Some(eos));
        let limit = if needs_eos {
            self.max_seq_len.saturating_sub(1).max(1)
        } else {
            self.max_seq_len
        };
        if tokens.len() > limit {
            tokens.truncate(limit);
        }
        if needs_eos
            && tokens.len() < self.max_seq_len
            && let Some(eos) = eos_opt
        {
            tokens.push(eos);
        }
        if tokens.is_empty() {
            tokens.push(self.tokenizer.bos_token_id().unwrap_or(0));
        }
        tokens
    }

    /// Computes an L2-normalized dense text embedding vector (`Vec<f32>`) and prompt token count
    /// for `text` (supporting OpenAI `POST /v1/embeddings` on EmbeddingGemma 1 & 2, Qwen3-Embedding,
    /// or any loaded GGUF model).
    pub fn embed(&mut self, text: &str) -> Result<(Vec<f32>, usize)> {
        let tokens = self.tokenize_for_embed(text);
        let prompt_len = tokens.len();
        let hidden_dim = self.globals.hidden_dim;
        let eps = self.layout.arch.rms_norm_eps.unwrap_or(1e-5);
        self.clear_kv_cache();

        let mut pooled = vec![0.0f32; hidden_dim];
        if self.layout.arch.is_bidirectional_embedding() {
            let mut hidden_batch = vec![0.0f32; prompt_len * hidden_dim];
            self.embed_tokens_into(&tokens, &mut hidden_batch)?;
            let ple_per_layer = self.compute_ple_inputs(&hidden_batch, Some(&tokens), prompt_len)?;

            if let Some(&first_layer) = self.layer_ids.first() {
                let _ = self.prefetcher.prefetch_layer(first_layer)?;
            }
            let arch = &self.layout.arch;
            for (step, &layer_id) in self.layer_ids.iter().enumerate() {
                if self.is_cancelled() {
                    return Err(RuntimeError::Http("generation cancelled".to_owned()));
                }
                let loaded = self.prefetcher.take_layer(layer_id)?;
                if let Some(&next_id) = self.layer_ids.get(step + 1) {
                    let _ = self.prefetcher.prefetch_layer(next_id)?;
                }
                let ple_slice = ple_per_layer
                    .as_ref()
                    .and_then(|p| p.get(layer_id as usize))
                    .map(Vec::as_slice);
                let res = forward_bidirectional_layer(
                    &self.engine,
                    &self.index,
                    arch,
                    &loaded,
                    prompt_len,
                    &mut hidden_batch,
                    &mut self.kv_cache,
                    ple_slice,
                    &mut self.scratch,
                );
                let keep_this_warm =
                    self.keep_layers_warm || step < self.pinned_resident_layers;
                let release_res = self.prefetcher.release_layer(loaded, keep_this_warm);
                res?;
                release_res?;
            }

            self.scratch.tmp_1d.resize(hidden_dim, 0.0);
            dequantize_row(
                &self.globals.output_norm_bytes,
                self.globals.output_norm_type,
                &mut self.scratch.tmp_1d,
            )?;

            let pooling = self.layout.arch.pooling_type.unwrap_or(1);
            let mut normed_row = vec![0.0f32; hidden_dim];
            match pooling {
                2 => {
                    // CLS pooling (token 0)
                    rms_norm(
                        &mut pooled,
                        &hidden_batch[..hidden_dim],
                        &self.scratch.tmp_1d,
                        eps,
                    )?;
                }
                3 => {
                    // Last-token pooling
                    rms_norm(
                        &mut pooled,
                        &hidden_batch[(prompt_len - 1) * hidden_dim..],
                        &self.scratch.tmp_1d,
                        eps,
                    )?;
                }
                _ => {
                    // Mean pooling across all tokens (default for EmbeddingGemma 1 & 2)
                    for t in 0..prompt_len {
                        rms_norm(
                            &mut normed_row,
                            &hidden_batch[t * hidden_dim..(t + 1) * hidden_dim],
                            &self.scratch.tmp_1d,
                            eps,
                        )?;
                        for (dst, &v) in pooled.iter_mut().zip(normed_row.iter()) {
                            *dst += v;
                        }
                    }
                    let inv = 1.0 / (prompt_len as f32);
                    for v in &mut pooled {
                        *v *= inv;
                    }
                }
            }
        } else {
            self.forward_tokens_batch(&tokens, 0, false)?;
            let hidden_copy = self.hidden.clone();
            let hc_opt = self
                .layout
                .arch
                .uses_hyper_connections()
                .then_some(self.hc_state.as_slice());
            let mut scratch_tmp = std::mem::take(&mut self.scratch);
            let res = self.apply_final_norm(&hidden_copy, hc_opt, eps, &mut scratch_tmp, &mut pooled);
            self.scratch = scratch_tmp;
            res?;
        }

        // Apply optional SentenceTransformers dense projections (`dense_2` -> `dense_3` for EmbeddingGemma v1)
        // or final embedding projection (`output.weight` `[512 -> 768]` for EmbeddingGemma 2).
        let mut out = pooled;
        if let Some(ref d2) = self.globals.dense_2 {
            let mut next = vec![0.0f32; d2.n_rows];
            self.engine.matvec(
                &d2.bytes,
                d2.ggml_type,
                d2.n_rows,
                d2.n_cols,
                &out,
                &mut next,
            )?;
            out = next;
        }
        if let Some(ref d3) = self.globals.dense_3 {
            let mut next = vec![0.0f32; d3.n_rows];
            self.engine.matvec(
                &d3.bytes,
                d3.ggml_type,
                d3.n_rows,
                d3.n_cols,
                &out,
                &mut next,
            )?;
            out = next;
        }
        if let Some(ref embd_proj) = self.globals.output_embd_proj {
            let mut next = vec![0.0f32; embd_proj.n_rows];
            self.engine.matvec(
                &embd_proj.bytes,
                embd_proj.ggml_type,
                embd_proj.n_rows,
                embd_proj.n_cols,
                &out,
                &mut next,
            )?;
            out = next;
        }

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

    /// Computes L2-normalized dense text embeddings for multiple texts in packed batched passes
    /// whenever a bidirectional embedding model (`gemma-embedding`, `gemma-embedding2`, etc.) is
    /// loaded, reading layer weights once per macro-batch rather than once per chunk.
    pub fn embed_batch(&mut self, texts: &[&str]) -> Result<Vec<(Vec<f32>, usize)>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        if texts.len() == 1 || !self.layout.arch.is_bidirectional_embedding() {
            let mut out = Vec::with_capacity(texts.len());
            for &text in texts {
                out.push(self.embed(text)?);
            }
            return Ok(out);
        }

        let tokenized: Vec<Vec<u32>> = texts.iter().map(|t| self.tokenize_for_embed(t)).collect();
        let hidden_dim = self.globals.hidden_dim;
        let eps = self.layout.arch.rms_norm_eps.unwrap_or(1e-5);
        let pooling = self.layout.arch.pooling_type.unwrap_or(1);
        let kv_cap = self.kv_cache.config().max_seq_len;
        let max_pack_tokens = kv_cap.min(self.max_seq_len).clamp(1, 2048);
        const MAX_PACK_CHUNKS: usize = 32;

        let mut results: Vec<(Vec<f32>, usize)> = Vec::with_capacity(texts.len());
        let mut cursor = 0usize;
        while cursor < tokenized.len() {
            if tokenized[cursor].len() > max_pack_tokens {
                results.push(self.embed(texts[cursor])?);
                cursor += 1;
                continue;
            }
            let mut batch_end = cursor;
            let mut packed_tokens = Vec::new();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            while batch_end < tokenized.len() && spans.len() < MAX_PACK_CHUNKS {
                let tlen = tokenized[batch_end].len();
                if !spans.is_empty() && packed_tokens.len() + tlen > max_pack_tokens {
                    break;
                }
                let start = packed_tokens.len();
                packed_tokens.extend_from_slice(&tokenized[batch_end]);
                spans.push((start, start + tlen));
                batch_end += 1;
            }

            let total_tokens = packed_tokens.len();
            let k = spans.len();
            self.clear_kv_cache();

            let mut hidden_batch = vec![0.0f32; total_tokens * hidden_dim];
            self.embed_tokens_into(&packed_tokens, &mut hidden_batch)?;
            let ple_per_layer =
                self.compute_ple_inputs(&hidden_batch, Some(&packed_tokens), total_tokens)?;

            if let Some(&first_layer) = self.layer_ids.first() {
                let _ = self.prefetcher.prefetch_layer(first_layer)?;
            }
            let arch = &self.layout.arch;
            for (step, &layer_id) in self.layer_ids.iter().enumerate() {
                if self.is_cancelled() {
                    self.clear_kv_cache();
                    return Err(RuntimeError::Http("generation cancelled".to_owned()));
                }
                let loaded = self.prefetcher.take_layer(layer_id)?;
                if let Some(&next_id) = self.layer_ids.get(step + 1) {
                    let _ = self.prefetcher.prefetch_layer(next_id)?;
                }
                let ple_slice = ple_per_layer
                    .as_ref()
                    .and_then(|p| p.get(layer_id as usize))
                    .map(Vec::as_slice);
                let res = forward_bidirectional_layer_packed(
                    &self.engine,
                    &self.index,
                    arch,
                    &loaded,
                    &spans,
                    &mut hidden_batch,
                    &mut self.kv_cache,
                    ple_slice,
                    &mut self.scratch,
                );
                let keep_this_warm = self.keep_layers_warm || step < self.pinned_resident_layers;
                let release_res = self.prefetcher.release_layer(loaded, keep_this_warm);
                res?;
                release_res?;
            }

            self.scratch.tmp_1d.resize(hidden_dim, 0.0);
            dequantize_row(
                &self.globals.output_norm_bytes,
                self.globals.output_norm_type,
                &mut self.scratch.tmp_1d,
            )?;

            let mut pooled_batch = vec![0.0f32; k * hidden_dim];
            let mut normed_row = vec![0.0f32; hidden_dim];
            for (s_idx, &(span_start, span_end)) in spans.iter().enumerate() {
                let dst = &mut pooled_batch[s_idx * hidden_dim..(s_idx + 1) * hidden_dim];
                match pooling {
                    2 => {
                        rms_norm(
                            dst,
                            &hidden_batch[span_start * hidden_dim..(span_start + 1) * hidden_dim],
                            &self.scratch.tmp_1d,
                            eps,
                        )?;
                    }
                    3 => {
                        rms_norm(
                            dst,
                            &hidden_batch[(span_end - 1) * hidden_dim..span_end * hidden_dim],
                            &self.scratch.tmp_1d,
                            eps,
                        )?;
                    }
                    _ => {
                        for t in span_start..span_end {
                            rms_norm(
                                &mut normed_row,
                                &hidden_batch[t * hidden_dim..(t + 1) * hidden_dim],
                                &self.scratch.tmp_1d,
                                eps,
                            )?;
                            for (acc, &v) in dst.iter_mut().zip(normed_row.iter()) {
                                *acc += v;
                            }
                        }
                        let inv = 1.0 / ((span_end - span_start) as f32);
                        for v in dst.iter_mut() {
                            *v *= inv;
                        }
                    }
                }
            }

            let mut out_batch = pooled_batch;
            let mut cur_dim = hidden_dim;
            if let Some(ref d2) = self.globals.dense_2 {
                let mut next = vec![0.0f32; k * d2.n_rows];
                self.engine.matmul(
                    &d2.bytes,
                    d2.ggml_type,
                    d2.n_rows,
                    d2.n_cols,
                    &out_batch,
                    k,
                    &mut next,
                )?;
                out_batch = next;
                cur_dim = d2.n_rows;
            }
            if let Some(ref d3) = self.globals.dense_3 {
                let mut next = vec![0.0f32; k * d3.n_rows];
                self.engine.matmul(
                    &d3.bytes,
                    d3.ggml_type,
                    d3.n_rows,
                    d3.n_cols,
                    &out_batch,
                    k,
                    &mut next,
                )?;
                out_batch = next;
                cur_dim = d3.n_rows;
            }
            if let Some(ref embd_proj) = self.globals.output_embd_proj {
                let mut next = vec![0.0f32; k * embd_proj.n_rows];
                self.engine.matmul(
                    &embd_proj.bytes,
                    embd_proj.ggml_type,
                    embd_proj.n_rows,
                    embd_proj.n_cols,
                    &out_batch,
                    k,
                    &mut next,
                )?;
                out_batch = next;
                cur_dim = embd_proj.n_rows;
            }

            for (s_idx, &(span_start, span_end)) in spans.iter().enumerate() {
                let mut vec = out_batch[s_idx * cur_dim..(s_idx + 1) * cur_dim].to_vec();
                let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
                if norm > 1e-12 {
                    let inv = 1.0 / norm;
                    for v in &mut vec {
                        *v *= inv;
                    }
                }
                results.push((vec, span_end - span_start));
            }

            self.clear_kv_cache();
            cursor = batch_end;
        }
        Ok(results)
    }

    /// Evaluates standard sliding-window language-modeling perplexity (`exp(mean_nll)`) over `tokens`.
    ///
    /// Uses layer-major batched passes (`forward_tokens_batch_all_logits`) so every model layer is
    /// read once per evaluation chunk, measuring both model quality (PPL) and throughput (tok/s).
    pub fn evaluate_perplexity(
        &mut self,
        tokens: &[u32],
        stride: usize,
    ) -> Result<PerplexityReport> {
        if tokens.len() < 2 {
            return Err(RuntimeError::InvalidConfig(
                "evaluate_perplexity requires at least 2 tokens",
            ));
        }
        let ctx_len = self.max_seq_len.max(2);
        let step = stride.clamp(1, ctx_len.saturating_sub(1).max(1));
        let start = Instant::now();
        let mut total_nll = 0.0f64;
        let mut evaluated = 0usize;
        let mut win_start = 0usize;
        let mut prev_scored_end = 0usize;

        while win_start + 1 < tokens.len() {
            let win_end = (win_start + ctx_len).min(tokens.len());
            let window = &tokens[win_start..win_end];
            self.clear_kv_cache();

            // Feed window in chunks of up to 128 tokens so peak scratch memory stays bounded.
            const CHUNK: usize = 128;
            let mut off = 0usize;
            while off < window.len() {
                let end = (off + CHUNK).min(window.len());
                let chunk_logits = self.forward_tokens_batch_all_logits(&window[off..end], off)?;
                for (j, logits) in chunk_logits.iter().enumerate() {
                    let abs_src = win_start + off + j;
                    let abs_target = abs_src + 1;
                    if abs_target >= win_end || abs_target <= prev_scored_end {
                        continue;
                    }
                    let target_id = tokens[abs_target] as usize;
                    if target_id >= logits.len() {
                        continue;
                    }
                    let max_l = logits
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    let sum_exp: f64 = logits
                        .iter()
                        .map(|&v| ((v - max_l) as f64).exp())
                        .sum();
                    let log_prob = (logits[target_id] - max_l) as f64 - sum_exp.ln();
                    total_nll += -log_prob;
                    evaluated += 1;
                }
                off = end;
            }

            prev_scored_end = win_end - 1;
            if win_end >= tokens.len() {
                break;
            }
            win_start = win_start.saturating_add(step);
        }

        self.clear_kv_cache();
        let eval_duration = start.elapsed();
        let mean_nll = if evaluated > 0 {
            total_nll / evaluated as f64
        } else {
            0.0
        };
        let perplexity = mean_nll.exp();
        let secs = eval_duration.as_secs_f64();
        let tokens_per_sec = if secs > 0.0 {
            evaluated as f64 / secs
        } else {
            0.0
        };

        Ok(PerplexityReport {
            perplexity,
            mean_nll,
            evaluated_tokens: evaluated,
            total_tokens: tokens.len(),
            context_len: ctx_len,
            kv_cache_bytes: self.kv_cache_bytes(),
            eval_duration,
            tokens_per_sec,
        })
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

        // Reserve genuine generation headroom up to `min(max_tokens, 1024, max_seq_len / 2)` so
        // long conversations never silently starve replies down to tiny fragments when context fills.
        // If `prompt_tokens` genuinely overflows `max_prompt_tokens`, keep the cached head (system
        // prompt + initial grounding) and trim the middle so the prompt + reply fit cleanly.
        let min_reserve = 32usize.min(self.max_seq_len / 4).max(1);
        let max_reserve = (self.max_seq_len / 2)
            .max(min_reserve)
            .min(self.max_seq_len.saturating_sub(1).max(1));
        let reserve_gen = params.max_tokens.min(1024).clamp(min_reserve, max_reserve);
        let max_prompt_tokens = self.max_seq_len.saturating_sub(reserve_gen).max(1);
        let owned_trimmed: Vec<u32>;
        let prompt_slice: &[u32] = if prompt_tokens.len() > max_prompt_tokens {
            let head_match = self
                .cached_tokens
                .iter()
                .zip(prompt_tokens.iter())
                .take_while(|(a, b)| a == b)
                .count();
            let keep_head = head_match.min(max_prompt_tokens / 3).max(64.min(max_prompt_tokens / 2));
            let keep_tail = max_prompt_tokens.saturating_sub(keep_head);
            owned_trimmed = prompt_tokens[..keep_head]
                .iter()
                .chain(prompt_tokens[prompt_tokens.len() - keep_tail..].iter())
                .copied()
                .collect();
            &owned_trimmed
        } else {
            prompt_tokens
        };
        if prompt_slice.is_empty() {
            return Err(RuntimeError::InvalidConfig(
                "prompt token sequence cannot be empty",
            ));
        }

        // Radix Prefix KV-Cache Tree + Linear Prefix matching:
        // 1. Before mutating the active KV-cache on a branch switch, snapshot completed 16-token pages
        //    of `cached_tokens` into the SGLang-style Radix Tree (pure-attention host KV only).
        let is_recurrent_model = self
            .layer_ids
            .iter()
            .any(|&l| self.layout.arch.is_recurrent_layer(l))
            || self.uses_sequential_token_state_path()
            || matches!(
                self.layout.arch.architecture.as_str(),
                "qwen35" | "qwen35moe" | "qwen3next" | "qwen4exp" | "nemotron_h" | "nemotron_h_moe" | "mamba2"
            );
        let can_use_radix = !self.gpu_resident_active && !is_recurrent_model;
        let mut common_prefix = self
            .cached_tokens
            .iter()
            .zip(prompt_slice.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let max_reusable = prompt_slice.len().saturating_sub(1);
        if can_use_radix && common_prefix < max_reusable {
            self.radix_kv
                .commit_from_kv(&self.cached_tokens, &self.kv_cache);
            let radix_match = self.radix_kv.match_prefix_len(prompt_slice).min(max_reusable);
            if radix_match > common_prefix {
                let restored = self.radix_kv.restore_prefix_into_kv(
                    prompt_slice,
                    max_reusable,
                    &mut self.kv_cache,
                );
                if restored > 0 {
                    self.cached_tokens.clear();
                    self.cached_tokens
                        .extend_from_slice(&prompt_slice[..restored]);
                    common_prefix = restored;
                }
            }
        }
        let prefix_reuse = if is_recurrent_model {
            if !self.cached_tokens.is_empty()
                && common_prefix == self.cached_tokens.len()
                && common_prefix <= max_reusable
            {
                common_prefix
            } else {
                self.truncate_state(0);
                0
            }
        } else {
            common_prefix.min(max_reusable)
        };
        self.truncate_state(prefix_reuse);

        // 1. Layer-Major Batched Prompt Prefill for uncached suffix tokens.
        let prefill_start = Instant::now();
        let uncached = &prompt_slice[prefix_reuse..];
        let prefill_batch_chunk: usize = if self.gpu_resident_active {
            if self.layout.arch.feed_forward_length.unwrap_or(0) > 16_384 {
                256
            } else {
                512
            }
        } else {
            128
        };
        let cancelled_stats = |rt: &Self, prefill_elapsed: Duration| GenerationStats {
            text: String::new(),
            prompt_tokens: prompt_slice.len(),
            prefix_cache_tokens: prefix_reuse,
            generated_tokens: 0,
            stop_reason: StopReason::Cancelled,
            prefill_duration: prefill_elapsed,
            decode_duration: Duration::ZERO,
            total_duration: total_start.elapsed(),
            nvme_bytes_read: rt.total_nvme_bytes().saturating_sub(io_before),
            moe_cache_hits: 0,
            moe_cache_misses: 0,
            speculative_rounds: 0,
            speculative_drafted: 0,
            speculative_accepted: 0,
            kv_context_shifts: 0,
        };
        let mut chunk_start = 0usize;
        while chunk_start < uncached.len() {
            if self.is_cancelled() {
                self.truncate_state(prefix_reuse);
                return Ok(cancelled_stats(self, prefill_start.elapsed()));
            }
            let chunk_end = (chunk_start + prefill_batch_chunk).min(uncached.len());
            let is_last_chunk = chunk_end == uncached.len();
            match self.forward_tokens_batch(
                &uncached[chunk_start..chunk_end],
                prefix_reuse + chunk_start,
                is_last_chunk,
            ) {
                Ok(()) => {}
                Err(RuntimeError::Http(ref msg)) if msg == "generation cancelled" => {
                    self.truncate_state(prefix_reuse);
                    return Ok(cancelled_stats(self, prefill_start.elapsed()));
                }
                Err(e) => return Err(e),
            }
            chunk_start = chunk_end;
        }
        let prefill_duration = prefill_start.elapsed();

        // 2. Speculative Decode (when a compatible resident draft model is attached) or standard decode.
        let use_speculative = !params.json_mode
            && params.json_schema.is_none()
            && self.draft_runtime.as_deref().is_some_and(|d| {
                d.globals.vocab_size == self.globals.vocab_size && d.max_seq_len >= self.max_seq_len
            });
        if use_speculative {
            return self.run_speculative_decode_loop(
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
            );
        }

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

    /// Hot-loads and attaches a GGUF LoRA adapter (`scale` defaults to `1.0`) onto this runtime.
    pub fn attach_lora_adapter<P: AsRef<Path>>(&mut self, path: P, scale: f32) -> Result<usize> {
        let adapter = LoraAdapter::open(path, scale)?;
        let count = adapter.num_adapted_tensors();
        self.lora_adapters.push(adapter);
        self.clear_kv_cache();
        Ok(count)
    }

    /// Removes all attached runtime LoRA adapters.
    pub fn clear_lora_adapters(&mut self) {
        self.lora_adapters.clear();
        self.clear_kv_cache();
    }

    /// Returns a reference to active hot-swappable runtime LoRA adapters.
    pub fn lora_adapters(&self) -> &LoraAdapterStack {
        &self.lora_adapters
    }

    /// Executes `N` independent generation requests in true lock-step multi-slot continuous batching
    /// with isolated per-slot KV & recurrent caches while sharing the loaded Transformer weights
    /// (1 single layer load per decode step across all active slots!) and [`RadixPrefixKvCache`].
    ///
    /// For NVMe-streamed or MoE models, this reduces layer I/O bandwidth by up to `N×` compared to
    /// serial execution, while producing bit-identical greedy outputs per slot.
    pub fn generate_batch_concurrent(
        &mut self,
        requests: &[(&[u32], GenerationParams)],
    ) -> Result<Vec<GenerationStats>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        if requests.len() == 1 {
            let (prompt_tokens, params) = &requests[0];
            return Ok(vec![self.generate_from_tokens(prompt_tokens, params, |_| true)?]);
        }

        // Ultra-fast 100% GPU-Resident Multi-Slot Batched Prefill + Decode path!
        // Partitions the already-allocated VRAM KV-cache across all concurrent requests with zero
        // PCIe KV bounce, Tensor Core WMMA prefill, and 1x padded-b8 weight reads across up to 8+ users!
        if self.gpu_resident_active
            && self.lora_adapters.is_empty()
            && !self.is_looped_arch
            && self.moe_store.is_none()
            && !self.layout.arch.uses_geglu()
            && self.layout.arch.attn_logit_softcapping.is_none()
            && self.layout.arch.final_logit_softcapping.is_none()
            && self.layout.arch.attn_scale.is_none()
            && !matches!(
                self.layout.arch.architecture.as_str(),
                "qwen35" | "qwen35moe" | "qwen3next"
            )
            && !self.layer_ids.iter().any(|&l| {
                self.layout.arch.is_recurrent_layer(l)
                    || self.layout.arch.layer_sliding_window(l).is_some()
            })
        {
            let gpu_kv_cap = self.engine.gpu_resident_kv_max_seq_len();
            let mut total_needed = 0usize;
            let mut slot_caps = Vec::with_capacity(requests.len());
            let mut all_valid = true;
            for (raw_prompt, params) in requests {
                if raw_prompt.is_empty() {
                    all_valid = false;
                    break;
                }
                let need = raw_prompt.len().saturating_add(params.max_tokens).saturating_add(2);
                slot_caps.push(need);
                total_needed = total_needed.saturating_add(need);
            }
            if all_valid && total_needed <= gpu_kv_cap {
                return self.generate_batch_concurrent_gpu_resident(requests, &slot_caps);
            }
        }

        let total_start = Instant::now();
        let io_before = self.prefetcher.telemetry().total_bytes_read;
        let base_kv_cfg = self.kv_cache.config();
        let hidden_dim = self.globals.hidden_dim;
        let vocab_size = self.globals.vocab_size;
        let eps = self.layout.arch.rms_norm_eps.unwrap_or(1e-5);
        let scales_embd = self.layout.arch.scales_embeddings();
        let final_softcap = self.layout.arch.final_logit_softcapping;

        struct BatchSlot {
            kv_cache: KvCache,
            recurrent: RecurrentStateCache,
            sampler: Sampler,
            decoder: Utf8StreamDecoder,
            json_constraint: Option<StructuredOutputConstraint>,
            all_tokens: Vec<u32>,
            prompt_tokens: usize,
            prefix_reuse: usize,
            pos: usize,
            hidden: Vec<f32>,
            logits: Vec<f32>,
            text: String,
            generated_tokens: usize,
            stop_reason: StopReason,
            prefill_duration: Duration,
            done: bool,
        }

        // 1. Allocate isolated per-slot state & run Radix-shared prefill for each slot.
        let mut slots = Vec::with_capacity(requests.len());
        for (raw_prompt, params) in requests {
            let slot_prefill_start = Instant::now();
            if raw_prompt.is_empty() {
                return Err(RuntimeError::InvalidConfig(
                    "prompt produced zero tokens for batch slot",
                ));
            }
            let prompt_len = raw_prompt.len().min(self.max_seq_len.saturating_sub(1).max(1));
            let prompt_slice = &raw_prompt[raw_prompt.len() - prompt_len..];
            let slot_max_seq = (prompt_len + params.max_tokens + 1)
                .min(self.max_seq_len)
                .max(prompt_len + 1);
            let mut slot_kv = KvCache::new(KvCacheConfig {
                max_seq_len: slot_max_seq,
                ..base_kv_cfg
            })?;
            let mut slot_rec = RecurrentStateCache::new();

            // Attempt shared prefix KV reuse from RadixPrefixKvCache across concurrent slots.
            let has_recurrent = self
                .layer_ids
                .iter()
                .any(|&l| self.layout.arch.is_recurrent_layer(l));
            let max_reusable = prompt_slice.len().saturating_sub(1);
            let mut prefix_reuse = 0usize;
            if max_reusable > 0 && !has_recurrent {
                let r_match = self.radix_kv.match_prefix_len(prompt_slice).min(max_reusable);
                if r_match > 0 {
                    prefix_reuse =
                        self.radix_kv
                            .restore_prefix_into_kv(prompt_slice, r_match, &mut slot_kv);
                }
            }

            let mut slot_hidden = vec![0.0f32; hidden_dim];
            let mut slot_logits = vec![0.0f32; vocab_size];

            // Prefill remaining uncached prompt suffix into `slot_kv` using chunked batched GEMM
            // (Tensor Core WMMA / batched QKV & FFN instead of slow token-by-token prefill!).
            let suffix = &prompt_slice[prefix_reuse..];
            let prefill_chunk = 256usize;
            let mut off = 0usize;
            while off < suffix.len() {
                let end = (off + prefill_chunk).min(suffix.len());
                let chunk_toks = &suffix[off..end];
                let cb = chunk_toks.len();
                let mut chunk_hidden = vec![0.0f32; cb * hidden_dim];
                self.embed_tokens_into(chunk_toks, &mut chunk_hidden)?;
                let ple = self.compute_ple_inputs(&chunk_hidden, Some(chunk_toks), cb)?;
                if let Some(&first_l) = self.layer_ids.first() {
                    let _ = self.prefetcher.prefetch_layer(first_l)?;
                }
                for (step, &(layer_id, loop_pass)) in self.logical_steps.iter().enumerate() {
                    if self.is_cancelled() {
                        return Err(RuntimeError::Http("generation cancelled".to_owned()));
                    }
                    let loaded = self.prefetcher.take_layer(layer_id)?;
                    if let Some(&(next_id, _)) = self.logical_steps.get(step + 1)
                        && next_id != layer_id
                    {
                        let _ = self.prefetcher.prefetch_layer(next_id)?;
                    }
                    let mut ctx = ForwardLayerContext {
                        recurrent: Some(&mut slot_rec),
                        ple_input: ple
                            .as_ref()
                            .and_then(|p| p.get(layer_id as usize))
                            .map(Vec::as_slice),
                        lora: (!self.lora_adapters.is_empty()).then_some(&self.lora_adapters),
                        kv_layer_override: self.is_looped_arch.then_some(step),
                        loop_pass,
                        ..Default::default()
                    };
                    let res = forward_layer_batch_ex(
                        &self.engine,
                        &self.index,
                        &self.layout.arch,
                        &loaded,
                        prefix_reuse + off,
                        cb,
                        &mut chunk_hidden,
                        &mut slot_kv,
                        self.moe_store.as_mut(),
                        &mut ctx,
                        &mut self.scratch,
                    );
                    let keep_warm = self.keep_layers_warm
                        || self.is_looped_arch
                        || (layer_id as usize) < self.pinned_resident_layers;
                    let rel = self.prefetcher.release_layer(loaded, keep_warm);
                    res?;
                    rel?;
                }
                if end == suffix.len() {
                    slot_hidden.copy_from_slice(&chunk_hidden[(cb - 1) * hidden_dim..]);
                }
                off = end;
            }

            // Commit this slot's prefix pages to RadixPrefixKvCache so subsequent slots reuse them!
            if !has_recurrent {
                self.radix_kv.commit_from_kv(prompt_slice, &slot_kv);
            }

            forward_lm_head_with_softcap(
                &self.engine,
                &slot_hidden,
                &self.globals.output_norm_bytes,
                self.globals.output_norm_type,
                self.globals.lm_head_bytes(),
                self.globals.output_type,
                vocab_size,
                eps,
                final_softcap,
                &mut self.scratch,
                &mut slot_logits,
            )?;
            if !self.lora_adapters.is_empty() {
                self.lora_adapters.apply_all(
                    "output.weight",
                    &self.scratch.normed,
                    &mut slot_logits,
                    &mut self.scratch.aux_f,
                );
            }

            let json_constraint = if let Some(ref schema) = params.json_schema {
                Some(StructuredOutputConstraint::JsonSchema(Box::new(
                    JsonSchemaConstraint::from_schema(schema, params.allow_thinking_in_schema),
                )))
            } else if params.json_mode {
                Some(StructuredOutputConstraint::JsonObject(JsonConstraint::new()))
            } else {
                None
            };

            slots.push(BatchSlot {
                kv_cache: slot_kv,
                recurrent: slot_rec,
                sampler: Sampler::new(params.sampling),
                decoder: Utf8StreamDecoder::new(),
                json_constraint,
                all_tokens: prompt_slice.to_vec(),
                prompt_tokens: prompt_slice.len(),
                prefix_reuse,
                pos: prompt_slice.len(),
                hidden: slot_hidden,
                logits: slot_logits,
                text: String::new(),
                generated_tokens: 0,
                stop_reason: StopReason::MaxTokens,
                prefill_duration: slot_prefill_start.elapsed(),
                done: params.max_tokens == 0,
            });
        }

        // 2. True Layer-Major Interleaved Multi-Slot Decode Loop:
        //    Each Transformer layer is loaded ONCE per decode step and applied to ALL active slots!
        let decode_start = Instant::now();
        let mut masked_logits = Vec::new();
        let mut active_indices: Vec<usize> = Vec::with_capacity(slots.len());
        let mut active_ple: Vec<Option<Vec<Vec<f32>>>> = Vec::with_capacity(slots.len());

        loop {
            if self.is_cancelled() {
                for slot in &mut slots {
                    if !slot.done {
                        slot.stop_reason = StopReason::Cancelled;
                        slot.done = true;
                    }
                }
                break;
            }
            active_indices.clear();
            active_ple.clear();

            for (si, (slot, (_, params))) in slots.iter_mut().zip(requests.iter()).enumerate() {
                if slot.done {
                    continue;
                }
                if slot.generated_tokens >= params.max_tokens {
                    slot.stop_reason = StopReason::MaxTokens;
                    slot.done = true;
                    continue;
                }
                if slot.pos >= slot.kv_cache.config().max_seq_len {
                    slot.stop_reason = StopReason::ContextLimit;
                    slot.done = true;
                    continue;
                }

                let next_tok = if let Some(ref jc) = slot.json_constraint {
                    if jc.is_complete() {
                        slot.stop_reason = StopReason::EndOfSequence;
                        slot.done = true;
                        continue;
                    }
                    masked_logits.resize(slot.logits.len(), f32::NEG_INFINITY);
                    let mut any_valid = false;
                    for (tid, (&l, dst)) in
                        slot.logits.iter().zip(masked_logits.iter_mut()).enumerate()
                    {
                        let tid_u32 = tid as u32;
                        if self.tokenizer.is_stop_token(tid_u32) {
                            *dst = if jc.is_complete() { l } else { f32::NEG_INFINITY };
                        } else {
                            let bytes = self.tokenizer.token_to_bytes(tid_u32, true);
                            if !bytes.is_empty() && jc.accepts_bytes(&bytes) {
                                *dst = l;
                                any_valid = true;
                            } else {
                                *dst = f32::NEG_INFINITY;
                            }
                        }
                    }
                    if any_valid {
                        slot.sampler.sample(&masked_logits, &slot.all_tokens)
                    } else {
                        slot.sampler.sample(&slot.logits, &slot.all_tokens)
                    }
                } else {
                    slot.sampler.sample(&slot.logits, &slot.all_tokens)
                };

                if self.tokenizer.is_stop_token(next_tok) {
                    slot.stop_reason = StopReason::EndOfSequence;
                    slot.done = true;
                    continue;
                }

                let raw_bytes = self.tokenizer.token_to_bytes(next_tok, true);
                if let Some(ref mut jc) = slot.json_constraint {
                    jc.advance(&raw_bytes);
                }
                let mut delta = slot.decoder.push_bytes(&raw_bytes);
                let mut matched_stop = false;
                if !params.stop_sequences.is_empty() && !delta.is_empty() {
                    let cand = format!("{}{delta}", slot.text);
                    for stop in &params.stop_sequences {
                        if !stop.is_empty() && cand.ends_with(stop.as_str()) {
                            let keep = cand.len().saturating_sub(stop.len());
                            delta = if keep >= slot.text.len() {
                                cand[slot.text.len()..keep].to_owned()
                            } else {
                                String::new()
                            };
                            matched_stop = true;
                            break;
                        }
                    }
                }
                slot.text.push_str(&delta);
                slot.all_tokens.push(next_tok);
                slot.generated_tokens += 1;

                if matched_stop
                    || slot.json_constraint.as_ref().is_some_and(|jc| jc.is_complete())
                    || slot.generated_tokens >= params.max_tokens
                {
                    slot.stop_reason = if matched_stop {
                        StopReason::StopSequence
                    } else if slot.generated_tokens >= params.max_tokens {
                        StopReason::MaxTokens
                    } else {
                        StopReason::EndOfSequence
                    };
                    slot.done = true;
                    continue;
                }

                // Embed `next_tok` for this slot so it participates in the shared layer sweep.
                let clamped = (next_tok as usize).min(vocab_size.saturating_sub(1));
                dequantize_embedding_row(
                    &self.globals.token_embd_bytes,
                    self.globals.token_embd_type,
                    hidden_dim,
                    clamped,
                    &mut slot.hidden,
                )?;
                if scales_embd {
                    let s = (hidden_dim as f32).sqrt();
                    for v in &mut slot.hidden {
                        *v *= s;
                    }
                }
                let ple = self.compute_ple_inputs(&slot.hidden, Some(&[clamped as u32]), 1)?;
                active_indices.push(si);
                active_ple.push(ple);
            }

            if active_indices.is_empty() {
                break;
            }

            // Load EVERY layer ONCE and run batched multi-slot GEMM across all active slots in lock-step!
            if let Some(&first_l) = self.layer_ids.first() {
                let _ = self.prefetcher.prefetch_layer(first_l)?;
            }
            let m_active = active_indices.len();
            let mut multi_hidden = if m_active >= 2 {
                let mut buf = vec![0.0f32; m_active * hidden_dim];
                for (ai, &si) in active_indices.iter().enumerate() {
                    buf[ai * hidden_dim..(ai + 1) * hidden_dim]
                        .copy_from_slice(&slots[si].hidden);
                }
                buf
            } else {
                Vec::new()
            };
            let slot_positions: Vec<usize> = active_indices.iter().map(|&si| slots[si].pos).collect();
            let lora_ref = (!self.lora_adapters.is_empty()).then_some(&self.lora_adapters);

            for (step, &(layer_id, loop_pass)) in self.logical_steps.iter().enumerate() {
                if self.is_cancelled() {
                    return Err(RuntimeError::Http("generation cancelled".to_owned()));
                }
                let loaded = self.prefetcher.take_layer(layer_id)?;
                if let Some(&(next_id, _)) = self.logical_steps.get(step + 1)
                    && next_id != layer_id
                {
                    let _ = self.prefetcher.prefetch_layer(next_id)?;
                }
                let mut step_err: Option<RuntimeError> = None;
                let use_multi_batched = m_active >= 2
                    && loop_pass == 0
                    && can_use_multi_slot_dense_batch(&self.index, &self.layout.arch, &loaded);
                if use_multi_batched {
                    let mut slot_kvs: Vec<&mut KvCache> = Vec::with_capacity(m_active);
                    for (idx, s) in slots.iter_mut().enumerate() {
                        if active_indices.contains(&idx) {
                            slot_kvs.push(&mut s.kv_cache);
                        }
                    }
                    if let Err(e) = forward_layer_multi_slot_batch(
                        &self.engine,
                        &self.index,
                        &self.layout.arch,
                        &loaded,
                        &slot_positions,
                        &mut multi_hidden,
                        &mut slot_kvs,
                        lora_ref,
                        self.is_looped_arch.then_some(step),
                        &mut self.scratch,
                    ) {
                        step_err = Some(e.into());
                    }
                } else {
                    if m_active >= 2 {
                        for (ai, &si) in active_indices.iter().enumerate() {
                            slots[si]
                                .hidden
                                .copy_from_slice(&multi_hidden[ai * hidden_dim..(ai + 1) * hidden_dim]);
                        }
                    }
                    for (ai, &si) in active_indices.iter().enumerate() {
                        let slot = &mut slots[si];
                        let mut ctx = ForwardLayerContext {
                            recurrent: Some(&mut slot.recurrent),
                            ple_input: active_ple[ai]
                                .as_ref()
                                .and_then(|p| p.get(layer_id as usize))
                                .map(Vec::as_slice),
                            lora: lora_ref,
                            kv_layer_override: self.is_looped_arch.then_some(step),
                            loop_pass,
                            ..Default::default()
                        };
                        if let Err(e) = forward_layer_ex(
                            &self.engine,
                            &self.index,
                            &self.layout.arch,
                            &loaded,
                            slot.pos,
                            &mut slot.hidden,
                            &mut slot.kv_cache,
                            self.moe_store.as_mut(),
                            &mut ctx,
                            &mut self.scratch,
                        ) {
                            step_err = Some(e.into());
                            break;
                        }
                    }
                    if m_active >= 2 && step_err.is_none() {
                        for (ai, &si) in active_indices.iter().enumerate() {
                            multi_hidden[ai * hidden_dim..(ai + 1) * hidden_dim]
                                .copy_from_slice(&slots[si].hidden);
                        }
                    }
                }
                let keep_warm = self.keep_layers_warm
                    || self.is_looped_arch
                    || (layer_id as usize) < self.pinned_resident_layers;
                let rel = self.prefetcher.release_layer(loaded, keep_warm);
                if let Some(e) = step_err {
                    return Err(e);
                }
                rel?;
            }

            if m_active >= 2 {
                for (ai, &si) in active_indices.iter().enumerate() {
                    slots[si]
                        .hidden
                        .copy_from_slice(&multi_hidden[ai * hidden_dim..(ai + 1) * hidden_dim]);
                }
                // Batched LM head: reads the giant `output.weight` matrix ONCE across all active users!
                self.scratch.tmp_1d.resize(hidden_dim, 0.0);
                dequantize_row(
                    &self.globals.output_norm_bytes,
                    self.globals.output_norm_type,
                    &mut self.scratch.tmp_1d,
                )?;
                let mut batch_normed = vec![0.0f32; m_active * hidden_dim];
                for ai in 0..m_active {
                    rms_norm(
                        &mut batch_normed[ai * hidden_dim..(ai + 1) * hidden_dim],
                        &multi_hidden[ai * hidden_dim..(ai + 1) * hidden_dim],
                        &self.scratch.tmp_1d,
                        eps,
                    )?;
                }
                let mut batch_logits = vec![0.0f32; m_active * vocab_size];
                self.engine.matmul(
                    self.globals.lm_head_bytes(),
                    self.globals.output_type,
                    vocab_size,
                    hidden_dim,
                    &batch_normed,
                    m_active,
                    &mut batch_logits,
                )?;
                for (ai, &si) in active_indices.iter().enumerate() {
                    let slot = &mut slots[si];
                    slot.logits
                        .copy_from_slice(&batch_logits[ai * vocab_size..(ai + 1) * vocab_size]);
                    if let Some(cap) = final_softcap {
                        softcap_logits_inplace(&mut slot.logits, cap);
                    }
                    if !self.lora_adapters.is_empty() {
                        self.lora_adapters.apply_all(
                            "output.weight",
                            &batch_normed[ai * hidden_dim..(ai + 1) * hidden_dim],
                            &mut slot.logits,
                            &mut self.scratch.aux_f,
                        );
                    }
                    slot.pos += 1;
                }
            } else {
                for &si in &active_indices {
                    let slot = &mut slots[si];
                    forward_lm_head_with_softcap(
                        &self.engine,
                        &slot.hidden,
                        &self.globals.output_norm_bytes,
                        self.globals.output_norm_type,
                        self.globals.lm_head_bytes(),
                        self.globals.output_type,
                        vocab_size,
                        eps,
                        final_softcap,
                        &mut self.scratch,
                        &mut slot.logits,
                    )?;
                    if !self.lora_adapters.is_empty() {
                        self.lora_adapters.apply_all(
                            "output.weight",
                            &self.scratch.normed,
                            &mut slot.logits,
                            &mut self.scratch.aux_f,
                        );
                    }
                    slot.pos += 1;
                }
            }
        }

        let decode_duration = decode_start.elapsed();
        let batch_toks: u64 = slots
            .iter()
            .map(|s| (s.prompt_tokens + s.generated_tokens) as u64)
            .sum();
        self.total_tokens_processed = self.total_tokens_processed.saturating_add(batch_toks);
        let total_duration = total_start.elapsed();
        let io_delta = self
            .prefetcher
            .telemetry()
            .total_bytes_read
            .saturating_sub(io_before);
        let per_slot_io = io_delta / slots.len().max(1) as u64;

        let mut results = Vec::with_capacity(slots.len());
        for mut slot in slots {
            let tail = slot.decoder.flush();
            if !tail.is_empty() {
                slot.text.push_str(&tail);
            }
            results.push(GenerationStats {
                text: slot.text,
                prompt_tokens: slot.prompt_tokens,
                prefix_cache_tokens: slot.prefix_reuse,
                generated_tokens: slot.generated_tokens,
                stop_reason: slot.stop_reason,
                prefill_duration: slot.prefill_duration,
                decode_duration,
                total_duration,
                nvme_bytes_read: per_slot_io,
                moe_cache_hits: 0,
                moe_cache_misses: 0,
                speculative_rounds: 0,
                speculative_drafted: 0,
                speculative_accepted: 0,
                kv_context_shifts: 0,
            });
        }
        Ok(results)
    }

    /// 100% GPU-resident multi-slot concurrent batched generation sharing one VRAM weight pass
    /// across all active concurrent users with partitioned VRAM KV-cache regions.
    fn generate_batch_concurrent_gpu_resident(
        &mut self,
        requests: &[(&[u32], GenerationParams)],
        slot_caps: &[usize],
    ) -> Result<Vec<GenerationStats>> {
        let total_start = Instant::now();
        let io_before = self.prefetcher.telemetry().total_bytes_read;
        let hidden_dim = self.globals.hidden_dim;
        let vocab_size = self.globals.vocab_size;
        let eps = self.layout.arch.rms_norm_eps.unwrap_or(1e-5);
        let scales_embd = self.layout.arch.scales_embeddings();

        // Invalidate single-user prefix tracker since we partition the shared VRAM KV-cache.
        self.clear_kv_cache();

        struct GpuSlot {
            kv_base: usize,
            kv_cap: usize,
            sampler: Sampler,
            decoder: Utf8StreamDecoder,
            json_constraint: Option<StructuredOutputConstraint>,
            all_tokens: Vec<u32>,
            prompt_tokens: usize,
            pos: usize,
            hidden: Vec<f32>,
            logits: Vec<f32>,
            text: String,
            generated_tokens: usize,
            stop_reason: StopReason,
            prefill_duration: Duration,
            done: bool,
        }

        let mut slots = Vec::with_capacity(requests.len());
        let mut cursor = 0usize;

        // 1. Prefill each concurrent slot directly in VRAM at full Tensor Core WMMA + FA2 speed!
        for ((raw_prompt, params), &cap) in requests.iter().zip(slot_caps.iter()) {
            let slot_prefill_start = Instant::now();
            let kv_base = cursor;
            cursor += cap;

            let prompt_len = raw_prompt.len().min(cap.saturating_sub(1).max(1));
            let prompt_slice = &raw_prompt[raw_prompt.len() - prompt_len..];
            let mut slot_hidden = vec![0.0f32; hidden_dim];
            let mut slot_logits = vec![0.0f32; vocab_size];

            let prefill_chunk = 512usize;
            let mut off = 0usize;
            while off < prompt_slice.len() {
                let end = (off + prefill_chunk).min(prompt_slice.len());
                let chunk_toks = &prompt_slice[off..end];
                let cb = chunk_toks.len();
                let is_last_chunk = end == prompt_slice.len();
                let mut chunk_hidden = vec![0.0f32; cb * hidden_dim];
                self.embed_tokens_into(chunk_toks, &mut chunk_hidden)?;
                self.engine.gpu_begin_forward(&chunk_hidden, cb, hidden_dim)?;

                if let Some(&first_l) = self.layer_ids.first() {
                    let _ = self.prefetcher.prefetch_layer(first_l)?;
                }
                for (step, &layer_id) in self.layer_ids.iter().enumerate() {
                    let loaded = self.prefetcher.take_layer(layer_id)?;
                    if let Some(&next_id) = self.layer_ids.get(step + 1) {
                        let _ = self.prefetcher.prefetch_layer(next_id)?;
                    }
                    let res = forward_layer_gpu_resident_at_kv_base(
                        &self.engine,
                        &self.index,
                        &self.layout.arch,
                        &loaded,
                        off,
                        cb,
                        kv_base,
                    );
                    let keep_warm = self.keep_layers_warm || step < self.pinned_resident_layers;
                    let rel = self.prefetcher.release_layer(loaded, keep_warm);
                    res?;
                    rel?;
                }
                if is_last_chunk {
                    let lm_head = GpuLmHeadParams {
                        output_norm: GpuVectorRef {
                            bytes: &self.globals.output_norm_bytes,
                            ggml_type: self.globals.output_norm_type,
                            len: hidden_dim,
                        },
                        lm_head: GpuMatrixRef {
                            bytes: self.globals.lm_head_bytes(),
                            ggml_type: self.globals.output_type,
                            n_rows: vocab_size,
                            n_cols: hidden_dim,
                        },
                        eps,
                        final_logit_softcap: self.layout.arch.final_logit_softcapping,
                        logits_out: &mut slot_logits,
                    };
                    self.engine.gpu_finish_forward(cb, hidden_dim, &mut slot_hidden, Some(lm_head))?;
                } else {
                    self.engine.gpu_finish_forward(cb, hidden_dim, &mut slot_hidden, None)?;
                }
                off = end;
            }

            let json_constraint = if let Some(ref schema) = params.json_schema {
                Some(StructuredOutputConstraint::JsonSchema(Box::new(
                    JsonSchemaConstraint::from_schema(schema, params.allow_thinking_in_schema),
                )))
            } else if params.json_mode {
                Some(StructuredOutputConstraint::JsonObject(JsonConstraint::new()))
            } else {
                None
            };

            slots.push(GpuSlot {
                kv_base,
                kv_cap: cap,
                sampler: Sampler::new(params.sampling),
                decoder: Utf8StreamDecoder::new(),
                json_constraint,
                all_tokens: prompt_slice.to_vec(),
                prompt_tokens: prompt_slice.len(),
                pos: prompt_slice.len(),
                hidden: slot_hidden,
                logits: slot_logits,
                text: String::new(),
                generated_tokens: 0,
                stop_reason: StopReason::MaxTokens,
                prefill_duration: slot_prefill_start.elapsed(),
                done: params.max_tokens == 0,
            });
        }

        // 2. Zero-sync GPU-resident lock-step batched multi-slot decode!
        let decode_start = Instant::now();
        let mut masked_logits = Vec::new();
        let mut active_indices: Vec<usize> = Vec::with_capacity(slots.len());
        let mut active_kv_bases: Vec<usize> = Vec::with_capacity(slots.len());
        let mut active_positions: Vec<usize> = Vec::with_capacity(slots.len());
        let mut multi_hidden: Vec<f32> = Vec::new();
        let mut multi_logits: Vec<f32> = Vec::new();

        loop {
            active_indices.clear();
            active_kv_bases.clear();
            active_positions.clear();

            for (si, (slot, (_, params))) in slots.iter_mut().zip(requests.iter()).enumerate() {
                if slot.done {
                    continue;
                }
                if slot.generated_tokens >= params.max_tokens {
                    slot.stop_reason = StopReason::MaxTokens;
                    slot.done = true;
                    continue;
                }
                if slot.pos >= slot.kv_cap {
                    slot.stop_reason = StopReason::ContextLimit;
                    slot.done = true;
                    continue;
                }

                let next_tok = if let Some(ref jc) = slot.json_constraint {
                    if jc.is_complete() {
                        slot.stop_reason = StopReason::EndOfSequence;
                        slot.done = true;
                        continue;
                    }
                    masked_logits.resize(slot.logits.len(), f32::NEG_INFINITY);
                    let mut any_valid = false;
                    for (tid, (&l, dst)) in slot.logits.iter().zip(masked_logits.iter_mut()).enumerate() {
                        let tid_u32 = tid as u32;
                        if self.tokenizer.is_stop_token(tid_u32) {
                            *dst = if jc.is_complete() { l } else { f32::NEG_INFINITY };
                        } else {
                            let bytes = self.tokenizer.token_to_bytes(tid_u32, true);
                            if !bytes.is_empty() && jc.accepts_bytes(&bytes) {
                                *dst = l;
                                any_valid = true;
                            } else {
                                *dst = f32::NEG_INFINITY;
                            }
                        }
                    }
                    if any_valid {
                        slot.sampler.sample(&masked_logits, &slot.all_tokens)
                    } else {
                        slot.sampler.sample(&slot.logits, &slot.all_tokens)
                    }
                } else {
                    slot.sampler.sample(&slot.logits, &slot.all_tokens)
                };

                if self.tokenizer.is_stop_token(next_tok) {
                    slot.stop_reason = StopReason::EndOfSequence;
                    slot.done = true;
                    continue;
                }

                let raw_bytes = self.tokenizer.token_to_bytes(next_tok, true);
                if let Some(ref mut jc) = slot.json_constraint {
                    jc.advance(&raw_bytes);
                }
                let mut delta = slot.decoder.push_bytes(&raw_bytes);
                let mut matched_stop = false;
                if !params.stop_sequences.is_empty() && !delta.is_empty() {
                    let cand = format!("{}{delta}", slot.text);
                    for stop in &params.stop_sequences {
                        if !stop.is_empty() && cand.ends_with(stop.as_str()) {
                            let keep = cand.len().saturating_sub(stop.len());
                            delta = if keep >= slot.text.len() {
                                cand[slot.text.len()..keep].to_owned()
                            } else {
                                String::new()
                            };
                            matched_stop = true;
                            break;
                        }
                    }
                }
                slot.text.push_str(&delta);
                slot.all_tokens.push(next_tok);
                slot.generated_tokens += 1;

                if matched_stop
                    || slot.json_constraint.as_ref().is_some_and(|jc| jc.is_complete())
                    || slot.generated_tokens >= params.max_tokens
                {
                    slot.stop_reason = if matched_stop {
                        StopReason::StopSequence
                    } else if slot.generated_tokens >= params.max_tokens {
                        StopReason::MaxTokens
                    } else {
                        StopReason::EndOfSequence
                    };
                    slot.done = true;
                    continue;
                }

                let clamped = (next_tok as usize).min(vocab_size.saturating_sub(1));
                dequantize_embedding_row(
                    &self.globals.token_embd_bytes,
                    self.globals.token_embd_type,
                    hidden_dim,
                    clamped,
                    &mut slot.hidden,
                )?;
                if scales_embd {
                    let s = (hidden_dim as f32).sqrt();
                    for v in &mut slot.hidden {
                        *v *= s;
                    }
                }
                active_indices.push(si);
                active_kv_bases.push(slot.kv_base);
                active_positions.push(slot.pos);
            }

            if active_indices.is_empty() {
                break;
            }

            let m = active_indices.len();
            multi_hidden.resize(m * hidden_dim, 0.0);
            for (ai, &si) in active_indices.iter().enumerate() {
                multi_hidden[ai * hidden_dim..(ai + 1) * hidden_dim]
                    .copy_from_slice(&slots[si].hidden);
            }
            self.engine.gpu_begin_forward(&multi_hidden, m, hidden_dim)?;

            if let Some(&first_l) = self.layer_ids.first() {
                let _ = self.prefetcher.prefetch_layer(first_l)?;
            }
            for (step, &layer_id) in self.layer_ids.iter().enumerate() {
                if self.is_cancelled() {
                    return Err(RuntimeError::Http("generation cancelled".to_owned()));
                }
                let loaded = self.prefetcher.take_layer(layer_id)?;
                if let Some(&next_id) = self.layer_ids.get(step + 1) {
                    let _ = self.prefetcher.prefetch_layer(next_id)?;
                }
                let res = forward_layer_gpu_resident_multi_slot(
                    &self.engine,
                    &self.index,
                    &self.layout.arch,
                    &loaded,
                    &active_kv_bases,
                    &active_positions,
                );
                let keep_warm = self.keep_layers_warm || step < self.pinned_resident_layers;
                let rel = self.prefetcher.release_layer(loaded, keep_warm);
                res?;
                rel?;
            }

            multi_logits.resize(m * vocab_size, 0.0);
            let lm_head = GpuLmHeadParams {
                output_norm: GpuVectorRef {
                    bytes: &self.globals.output_norm_bytes,
                    ggml_type: self.globals.output_norm_type,
                    len: hidden_dim,
                },
                lm_head: GpuMatrixRef {
                    bytes: self.globals.lm_head_bytes(),
                    ggml_type: self.globals.output_type,
                    n_rows: vocab_size,
                    n_cols: hidden_dim,
                },
                eps,
                final_logit_softcap: self.layout.arch.final_logit_softcapping,
                logits_out: &mut multi_logits,
            };
            self.engine
                .gpu_finish_forward_multi_lm(m, hidden_dim, &mut multi_hidden, lm_head)?;

            for (ai, &si) in active_indices.iter().enumerate() {
                let slot = &mut slots[si];
                slot.hidden
                    .copy_from_slice(&multi_hidden[ai * hidden_dim..(ai + 1) * hidden_dim]);
                slot.logits
                    .copy_from_slice(&multi_logits[ai * vocab_size..(ai + 1) * vocab_size]);
                slot.pos += 1;
            }
        }

        let decode_duration = decode_start.elapsed();
        let batch_toks: u64 = slots
            .iter()
            .map(|s| (s.prompt_tokens + s.generated_tokens) as u64)
            .sum();
        self.total_tokens_processed = self.total_tokens_processed.saturating_add(batch_toks);
        let total_duration = total_start.elapsed();
        let io_delta = self
            .prefetcher
            .telemetry()
            .total_bytes_read
            .saturating_sub(io_before);
        let per_slot_io = io_delta / slots.len().max(1) as u64;

        let mut results = Vec::with_capacity(slots.len());
        for mut slot in slots {
            let tail = slot.decoder.flush();
            if !tail.is_empty() {
                slot.text.push_str(&tail);
            }
            results.push(GenerationStats {
                text: slot.text,
                prompt_tokens: slot.prompt_tokens,
                prefix_cache_tokens: 0,
                generated_tokens: slot.generated_tokens,
                stop_reason: slot.stop_reason,
                prefill_duration: slot.prefill_duration,
                decode_duration,
                total_duration,
                nvme_bytes_read: per_slot_io,
                moe_cache_hits: 0,
                moe_cache_misses: 0,
                speculative_drafted: 0,
                speculative_accepted: 0,
                speculative_rounds: 0,
                kv_context_shifts: 0,
            });
        }
        Ok(results)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_speculative_decode_loop<F>(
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
        let mut draft_sampler = Sampler::new(params.sampling);
        let is_greedy = params.sampling.temperature <= 0.0 || params.sampling.top_k == 1;
        let mut decoder = Utf8StreamDecoder::new();
        let mut generated_text = String::new();
        let mut generated_tokens = 0usize;
        let mut stop_reason = StopReason::MaxTokens;
        let mut speculative_rounds = 0usize;
        let mut speculative_drafted = 0usize;
        let mut speculative_accepted = 0usize;
        let mut kv_context_shifts = 0usize;
        let mut adaptive = AdaptiveDraftController::new(self.draft_tokens, 16, false);

        // Temporarily take ownership of `draft_runtime` so we can mutably borrow both target & draft cleanly.
        let mut draft = self
            .draft_runtime
            .take()
            .expect("draft_runtime verified present");

        // Helper closure to emit a single accepted token, handling stop tokens, stop sequences & cancellation.
        enum EmitStatus {
            Continue,
            Stop(StopReason),
        }

        let mut emit_token = |tok: u32,
                              tokenizer: &Tokenizer,
                              decoder: &mut Utf8StreamDecoder,
                              generated_text: &mut String,
                              all_tokens: &mut Vec<u32>,
                              generated_tokens: &mut usize|
         -> EmitStatus {
            if tokenizer.is_stop_token(tok) {
                return EmitStatus::Stop(StopReason::EndOfSequence);
            }
            let raw_bytes = tokenizer.token_to_bytes(tok, true);
            let mut delta = decoder.push_bytes(&raw_bytes);
            let mut matched_stop = false;
            if !params.stop_sequences.is_empty() && !delta.is_empty() {
                let candidate = format!("{generated_text}{delta}");
                for stop in &params.stop_sequences {
                    if !stop.is_empty() && candidate.ends_with(stop.as_str()) {
                        let keep_len = candidate.len().saturating_sub(stop.len());
                        delta = if keep_len >= generated_text.len() {
                            candidate[generated_text.len()..keep_len].to_owned()
                        } else {
                            String::new()
                        };
                        matched_stop = true;
                        break;
                    }
                }
            }
            generated_text.push_str(&delta);
            all_tokens.push(tok);
            let token_index = *generated_tokens;
            *generated_tokens += 1;

            if !delta.is_empty() {
                let event = GeneratedToken {
                    id: tok,
                    text: delta,
                    index: token_index,
                };
                if !on_token(&event) {
                    return EmitStatus::Stop(StopReason::Cancelled);
                }
            }
            if matched_stop {
                return EmitStatus::Stop(StopReason::StopSequence);
            }
            if *generated_tokens >= params.max_tokens {
                return EmitStatus::Stop(StopReason::MaxTokens);
            }
            EmitStatus::Continue
        };

        let loop_res: Result<()> = (|| {
            if generated_tokens >= params.max_tokens {
                return Ok(());
            }
            if prompt_tokens >= self.max_seq_len {
                stop_reason = StopReason::ContextLimit;
                return Ok(());
            }

            // 1. Emit the first token directly from prefill's target logits (`self.logits`).
            let first_tok = sampler.sample(&self.logits, &all_tokens);
            match emit_token(
                first_tok,
                &self.tokenizer,
                &mut decoder,
                &mut generated_text,
                &mut all_tokens,
                &mut generated_tokens,
            ) {
                EmitStatus::Continue => {}
                EmitStatus::Stop(reason) => {
                    stop_reason = reason;
                    return Ok(());
                }
            }

            let mut base_pos = prompt_tokens;
            let mut last_accepted_tok = first_tok;

            // 2. Speculative Decode Rounds: Draft K tokens in VRAM -> Verify K+1 tokens in 1 NVMe pass.
            while generated_tokens < params.max_tokens {
                if self.is_cancelled() {
                    stop_reason = StopReason::Cancelled;
                    break;
                }
                if base_pos >= self.max_seq_len {
                    if let Some(new_pos) = self.try_shift_kv_context()? {
                        kv_context_shifts += 1;
                        base_pos = new_pos;
                        draft.clear_kv_cache();
                    } else {
                        stop_reason = StopReason::ContextLimit;
                        break;
                    }
                }

                let rem_tokens = params.max_tokens - generated_tokens;
                let rem_ctx = self.max_seq_len.saturating_sub(base_pos + 1);
                let rem_draft_ctx = draft.max_seq_len.saturating_sub(base_pos + 1);
                let k = adaptive
                    .current_k()
                    .min(rem_tokens)
                    .min(rem_ctx)
                    .min(rem_draft_ctx);

                if k == 0 {
                    // Single remaining slot: standard target step.
                    self.forward_token(last_accepted_tok, base_pos, true)?;
                    base_pos += 1;
                    let next_tok = sampler.sample(&self.logits, &all_tokens);
                    match emit_token(
                        next_tok,
                        &self.tokenizer,
                        &mut decoder,
                        &mut generated_text,
                        &mut all_tokens,
                        &mut generated_tokens,
                    ) {
                        EmitStatus::Continue => last_accepted_tok = next_tok,
                        EmitStatus::Stop(r) => {
                            stop_reason = r;
                            break;
                        }
                    }
                    continue;
                }

                // 2a. Sync Draft KV-cache up through current active context (`cached_tokens` + `last_accepted_tok`).
                let mut draft_prefix = Vec::with_capacity(self.cached_tokens.len() + 1);
                draft_prefix.extend_from_slice(&self.cached_tokens);
                draft_prefix.push(last_accepted_tok);
                draft.sync_prefix_and_logits(&draft_prefix)?;

                // 2b. Draft `k` candidate tokens quickly in VRAM/RAM.
                let mut draft_ids: Vec<u32> = Vec::with_capacity(k);
                let mut draft_probs: Vec<Vec<f32>> = if is_greedy {
                    Vec::new()
                } else {
                    Vec::with_capacity(k)
                };
                let mut draft_history = all_tokens.clone();

                for j in 0..k {
                    let cand = if is_greedy {
                        draft_sampler.sample(&draft.logits, &draft_history)
                    } else {
                        let q_dist = draft_sampler.probabilities(&draft.logits, &draft_history);
                        let tok = draft_sampler.sample_from_probs(&q_dist);
                        draft_probs.push(q_dist);
                        tok
                    };
                    draft_ids.push(cand);
                    draft_history.push(cand);

                    if self.tokenizer.is_stop_token(cand) {
                        break;
                    }
                    if j + 1 < k {
                        draft.forward_token(cand, base_pos + 1 + j, true)?;
                    }
                }

                let actual_k = draft_ids.len();
                speculative_rounds += 1;
                speculative_drafted += actual_k;

                // 2c. Single-Pass Batched Target Verification: streams each NVMe layer ONCE for all `actual_k + 1` tokens!
                let mut verify_batch = Vec::with_capacity(actual_k + 1);
                verify_batch.push(last_accepted_tok);
                verify_batch.extend_from_slice(&draft_ids);
                let target_logits = self.forward_tokens_batch_all_logits(&verify_batch, base_pos)?;

                // 2d. Lossless Acceptance / Rejection Sampling (mathematically identical to Target alone).
                let mut accepted = 0usize;
                let mut rejected_or_bonus_tok: Option<u32> = None;
                let mut stopped = false;

                for j in 0..actual_k {
                    let cand = draft_ids[j];
                    let accept = if is_greedy {
                        let target_tok = sampler.sample(&target_logits[j], &all_tokens);
                        if target_tok == cand {
                            true
                        } else {
                            rejected_or_bonus_tok = Some(target_tok);
                            false
                        }
                    } else {
                        let p_dist = sampler.probabilities(&target_logits[j], &all_tokens);
                        let q_dist = &draft_probs[j];
                        let p_x = p_dist.get(cand as usize).copied().unwrap_or(0.0);
                        let q_x = q_dist.get(cand as usize).copied().unwrap_or(0.0);
                        if q_x <= 0.0 || sampler.next_uniform() * q_x <= p_x {
                            true
                        } else {
                            // Sample from residual distribution norm(max(0, p - q)).
                            let mut residual = vec![0.0f32; p_dist.len()];
                            let mut res_sum = 0.0f32;
                            for (r, (&pv, &qv)) in residual
                                .iter_mut()
                                .zip(p_dist.iter().zip(q_dist.iter()))
                            {
                                let d = (pv - qv).max(0.0);
                                *r = d;
                                res_sum += d;
                            }
                            let corrected = if res_sum > 1e-9 {
                                sampler.sample_from_probs(&residual)
                            } else {
                                sampler.sample(&target_logits[j], &all_tokens)
                            };
                            rejected_or_bonus_tok = Some(corrected);
                            false
                        }
                    };

                    if accept {
                        accepted += 1;
                        speculative_accepted += 1;
                        match emit_token(
                            cand,
                            &self.tokenizer,
                            &mut decoder,
                            &mut generated_text,
                            &mut all_tokens,
                            &mut generated_tokens,
                        ) {
                            EmitStatus::Continue => {}
                            EmitStatus::Stop(r) => {
                                stop_reason = r;
                                stopped = true;
                                break;
                            }
                        }
                    } else {
                        break;
                    }
                }

                // Adapt future draft length dynamically based on live acceptance rate.
                adaptive.record_round(actual_k, accepted);

                // If every drafted token was accepted (and we didn't hit stop/max_tokens), emit the BONUS token!
                if !stopped && accepted == actual_k && rejected_or_bonus_tok.is_none() {
                    let bonus = sampler.sample(&target_logits[actual_k], &all_tokens);
                    rejected_or_bonus_tok = Some(bonus);
                }

                // 2e. Rewind Target & Draft KV-caches to exact verified boundary `base_pos + 1 + accepted`.
                let valid_kv_len = base_pos + 1 + accepted;
                self.kv_cache.truncate(valid_kv_len);
                self.cached_tokens.truncate(valid_kv_len);
                draft.kv_cache.truncate(valid_kv_len);
                draft.cached_tokens.truncate(valid_kv_len);

                if stopped {
                    break;
                }

                if let Some(next_tok) = rejected_or_bonus_tok {
                    match emit_token(
                        next_tok,
                        &self.tokenizer,
                        &mut decoder,
                        &mut generated_text,
                        &mut all_tokens,
                        &mut generated_tokens,
                    ) {
                        EmitStatus::Continue => {
                            base_pos = valid_kv_len;
                            last_accepted_tok = next_tok;
                        }
                        EmitStatus::Stop(r) => {
                            stop_reason = r;
                            break;
                        }
                    }
                } else {
                    break;
                }
            }

            Ok(())
        })();

        // Always restore `draft_runtime` even if an error occurred.
        self.draft_runtime = Some(draft);
        loop_res?;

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
        self.total_tokens_processed = self
            .total_tokens_processed
            .saturating_add((prompt_tokens + generated_tokens) as u64);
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
            speculative_rounds,
            speculative_drafted,
            speculative_accepted,
            kv_context_shifts,
        })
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
        let mut eff_sampling = params.sampling;
        let is_greedy = eff_sampling.temperature <= 0.0 || eff_sampling.top_k == 1;
        // Adaptive small-model guard: sub-1.2 GiB models (e.g. 135M–1B) are far more prone to
        // phrase-level degeneration loops, so enforce a slightly stronger DRY floor automatically
        // while keeping gentle defaults for 3B–700B+ models and untouched bit-exact greedy mode.
        if !is_greedy
            && eff_sampling.dry_multiplier > 0.0
            && self.layout.total_weight_bytes < 1_200 * 1024 * 1024
        {
            eff_sampling.dry_multiplier = eff_sampling.dry_multiplier.max(1.0);
        }
        let enable_loop_guard = !is_greedy && eff_sampling.dry_multiplier > 0.0;
        let mut sampler = Sampler::new(eff_sampling);
        let mut json_constraint: Option<StructuredOutputConstraint> =
            if let Some(ref schema) = params.json_schema {
                Some(StructuredOutputConstraint::JsonSchema(Box::new(
                    JsonSchemaConstraint::from_schema(schema, params.allow_thinking_in_schema),
                )))
            } else if params.json_mode {
                Some(StructuredOutputConstraint::JsonObject(JsonConstraint::new()))
            } else {
                None
            };
        let mut masked_logits: Vec<f32> = Vec::new();
        let mut decoder = Utf8StreamDecoder::new();
        let mut generated_text = String::new();
        let mut generated_tokens = 0usize;
        let mut pos = prompt_tokens;
        let mut stop_reason = StopReason::MaxTokens;
        let mut speculative_rounds = 0usize;
        let mut speculative_drafted = 0usize;
        let mut speculative_accepted = 0usize;
        let mut kv_context_shifts = 0usize;

        // Zero-RAM N-gram / Prompt-Lookup Speculative Decoding is enabled when no structured JSON
        // constraint is active and the model has pure-attention rewindable KV-cache.
        let has_recurrent = self
            .layer_ids
            .iter()
            .any(|&l| self.layout.arch.is_recurrent_layer(l))
            || self.uses_sequential_token_state_path()
            || matches!(
                self.layout.arch.architecture.as_str(),
                "qwen35" | "qwen35moe" | "qwen3next" | "nemotron_h" | "nemotron_h_moe" | "mamba2"
            );
        let allow_ngram_spec = self.ngram_speculative
            && json_constraint.is_none()
            && !has_recurrent;
        let mut adaptive = AdaptiveDraftController::new(self.draft_tokens, 16, true);
        let mut pending_forced_tok: Option<u32> = None;
        let mut pending_gpu_argmax_tok: Option<u32> = None;
        let mut last_step_used_gpu_argmax = false;
        let allow_gpu_argmax_fast_path = self.gpu_resident_active
            && self.lora_adapters.is_empty()
            && !self.is_cuda_graph_ineligible()
            && !self.is_looped_arch
            && self.globals.per_layer_model_proj.is_none()
            && sampler.is_pure_greedy()
            && json_constraint.is_none()
            && self.dflash.is_none()
            && self.mtp.is_none()
            && !allow_ngram_spec
            && self.draft_runtime.is_none();

        enum EmitOutcome {
            Continue,
            Stop(StopReason),
        }

        let mut emit_token = |tok: u32,
                              tokenizer: &Tokenizer,
                              json_constraint: &mut Option<StructuredOutputConstraint>,
                              decoder: &mut Utf8StreamDecoder,
                              generated_text: &mut String,
                              all_tokens: &mut Vec<u32>,
                              generated_tokens: &mut usize|
         -> EmitOutcome {
            if tokenizer.is_stop_token(tok) {
                return EmitOutcome::Stop(StopReason::EndOfSequence);
            }
            let raw_bytes = tokenizer.token_to_bytes(tok, true);
            if let Some(jc) = json_constraint.as_mut() {
                jc.advance(&raw_bytes);
            }
            let mut delta = decoder.push_bytes(&raw_bytes);
            let mut matched_stop = false;
            if !params.stop_sequences.is_empty() && !delta.is_empty() {
                let candidate = format!("{generated_text}{delta}");
                for stop in &params.stop_sequences {
                    if !stop.is_empty() && candidate.ends_with(stop.as_str()) {
                        let keep_len = candidate.len().saturating_sub(stop.len());
                        delta = if keep_len >= generated_text.len() {
                            candidate[generated_text.len()..keep_len].to_owned()
                        } else {
                            String::new()
                        };
                        matched_stop = true;
                        break;
                    }
                }
            }
            generated_text.push_str(&delta);
            all_tokens.push(tok);
            let token_index = *generated_tokens;
            *generated_tokens += 1;

            if !delta.is_empty() {
                let event = GeneratedToken {
                    id: tok,
                    text: delta,
                    index: token_index,
                };
                if !on_token(&event) {
                    return EmitOutcome::Stop(StopReason::Cancelled);
                }
            }
            if matched_stop {
                return EmitOutcome::Stop(StopReason::StopSequence);
            }
            if *generated_tokens >= params.max_tokens {
                return EmitOutcome::Stop(StopReason::MaxTokens);
            }
            if enable_loop_guard && json_constraint.is_none() {
                let gen_start = all_tokens.len().saturating_sub(*generated_tokens);
                if has_degenerate_repeat_cycle(&all_tokens[gen_start..]) {
                    return EmitOutcome::Stop(StopReason::EndOfSequence);
                }
            }
            EmitOutcome::Continue
        };

        while generated_tokens < params.max_tokens {
            if self.is_cancelled() {
                stop_reason = StopReason::Cancelled;
                break;
            }
            if pos >= self.max_seq_len {
                if let Some(new_pos) = self.try_shift_kv_context()? {
                    kv_context_shifts += 1;
                    pos = new_pos;
                } else {
                    stop_reason = StopReason::ContextLimit;
                    break;
                }
            }

            let next_tok = if let Some(forced) = pending_forced_tok
                .take()
                .or_else(|| pending_gpu_argmax_tok.take())
            {
                forced
            } else if let Some(ref jc) = json_constraint {
                if jc.is_complete() {
                    stop_reason = StopReason::EndOfSequence;
                    break;
                }
                masked_logits.resize(self.logits.len(), f32::NEG_INFINITY);
                let mut any_valid = false;
                for (tid, (&logit, dst)) in
                    self.logits.iter().zip(masked_logits.iter_mut()).enumerate()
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

            match emit_token(
                next_tok,
                &self.tokenizer,
                &mut json_constraint,
                &mut decoder,
                &mut generated_text,
                &mut all_tokens,
                &mut generated_tokens,
            ) {
                EmitOutcome::Continue => {}
                EmitOutcome::Stop(r) => {
                    stop_reason = r;
                    break;
                }
            }

            if pos >= self.max_seq_len {
                if let Some(new_pos) = self.try_shift_kv_context()? {
                    kv_context_shifts += 1;
                    pos = new_pos;
                } else {
                    stop_reason = StopReason::ContextLimit;
                    break;
                }
            }

            // Try Native Multi-Token Prediction (MTP / NextN) first when embedded in the GGUF,
            // falling back to Zero-RAM N-Gram / Prompt-Lookup Speculative Verification when absent.
            let rem_tokens = params.max_tokens.saturating_sub(generated_tokens);
            let rem_ctx = self.max_seq_len.saturating_sub(pos + 1);
            let max_draft = adaptive.current_k().min(rem_tokens).min(rem_ctx);
            let allow_dflash =
                self.dflash.is_some() && json_constraint.is_none() && !has_recurrent;
            let allow_native_mtp =
                self.mtp.is_some() && json_constraint.is_none() && !has_recurrent;
            let draft_candidates = if allow_dflash && max_draft >= 1 && adaptive.can_probe() {
                let scales_embd = self.layout.arch.scales_embeddings();
                if let Some(ref mut dflash) = self.dflash {
                    dflash.draft_candidates(
                        &self.engine,
                        &self.layout.arch,
                        &self.globals.token_embd_bytes,
                        self.globals.token_embd_type,
                        &self.globals.output_norm_bytes,
                        self.globals.output_norm_type,
                        self.globals.lm_head_bytes(),
                        self.globals.output_type,
                        self.globals.vocab_size,
                        scales_embd,
                        &self.tokenizer,
                        next_tok,
                        &self.hidden,
                        pos,
                        max_draft,
                    )?
                } else {
                    Vec::new()
                }
            } else if allow_native_mtp && max_draft >= 1 && adaptive.can_probe() {
                let scales_embd = self.layout.arch.scales_embeddings();
                if let Some(ref mut mtp) = self.mtp {
                    mtp.draft_candidates(
                        &self.engine,
                        &self.index,
                        &self.layout.arch,
                        &mut self.prefetcher,
                        self.moe_store.as_mut(),
                        &self.globals.token_embd_bytes,
                        self.globals.token_embd_type,
                        &self.globals.output_norm_bytes,
                        self.globals.output_norm_type,
                        self.globals.lm_head_bytes(),
                        self.globals.output_type,
                        self.globals.vocab_size,
                        scales_embd,
                        &self.tokenizer,
                        next_tok,
                        &self.hidden,
                        pos,
                        max_draft,
                    )?
                } else {
                    Vec::new()
                }
            } else if allow_ngram_spec && max_draft >= 1 && adaptive.can_probe() {
                draft_ngram_candidates(&all_tokens, max_draft, 3, 5, &self.tokenizer)
            } else {
                Vec::new()
            };

            if !draft_candidates.is_empty() {
                last_step_used_gpu_argmax = false;
                let actual_k = draft_candidates.len();
                speculative_rounds += 1;
                speculative_drafted += actual_k;

                let mut verify_batch = Vec::with_capacity(actual_k + 1);
                verify_batch.push(next_tok);
                verify_batch.extend_from_slice(&draft_candidates);
                let (target_logits, batch_hiddens) =
                    self.forward_tokens_batch_all_logits_and_hiddens(&verify_batch, pos)?;

                let mut accepted = 0usize;
                let mut stopped = false;

                for (j, &cand) in draft_candidates.iter().enumerate() {
                    let accept = if is_greedy {
                        let target_tok = sampler.sample(&target_logits[j], &all_tokens);
                        if target_tok == cand {
                            true
                        } else {
                            pending_forced_tok = Some(target_tok);
                            false
                        }
                    } else {
                        // Provably unbiased delta-distribution rejection sampling:
                        // q(cand) = 1, q(v != cand) = 0 -> accept with prob p(cand), else sample from p \ {cand}.
                        let mut p_dist = sampler.probabilities(&target_logits[j], &all_tokens);
                        let p_x = p_dist.get(cand as usize).copied().unwrap_or(0.0);
                        if sampler.next_uniform() <= p_x {
                            true
                        } else {
                            if let Some(slot) = p_dist.get_mut(cand as usize) {
                                *slot = 0.0;
                            }
                            let res_sum: f32 = p_dist.iter().copied().sum();
                            let corrected = if res_sum > 1e-9 {
                                sampler.sample_from_probs(&p_dist)
                            } else {
                                sampler.sample(&target_logits[j], &all_tokens)
                            };
                            pending_forced_tok = Some(corrected);
                            false
                        }
                    };

                    if accept {
                        accepted += 1;
                        speculative_accepted += 1;
                        match emit_token(
                            cand,
                            &self.tokenizer,
                            &mut json_constraint,
                            &mut decoder,
                            &mut generated_text,
                            &mut all_tokens,
                            &mut generated_tokens,
                        ) {
                            EmitOutcome::Continue => {}
                            EmitOutcome::Stop(r) => {
                                stop_reason = r;
                                stopped = true;
                                break;
                            }
                        }
                    } else {
                        break;
                    }
                }

                adaptive.record_round(actual_k, accepted);

                let valid_kv_len = pos + 1 + accepted;
                self.kv_cache.truncate(valid_kv_len);
                self.cached_tokens.truncate(valid_kv_len);
                if let Some(ref mut mtp) = self.mtp {
                    mtp.truncate_kv(valid_kv_len);
                }
                if let Some(ref mut dflash) = self.dflash {
                    dflash.truncate_kv(valid_kv_len);
                }
                // Preserve exact final hidden state of the last accepted token for seamless MTP chaining.
                let hdim = self.globals.hidden_dim;
                let h_off = accepted.saturating_mul(hdim);
                if h_off + hdim <= batch_hiddens.len() {
                    self.hidden.copy_from_slice(&batch_hiddens[h_off..h_off + hdim]);
                }
                pos = valid_kv_len;

                if !stopped && accepted == actual_k {
                    // Every drafted token matched: next iteration samples the free bonus token directly!
                    self.logits.copy_from_slice(&target_logits[actual_k]);
                }

                if stopped {
                    break;
                }
            } else {
                if allow_gpu_argmax_fast_path {
                    if let Some(gpu_next) = self.forward_token_greedy_gpu_graph(next_tok, pos)? {
                        pending_gpu_argmax_tok = Some(gpu_next);
                        last_step_used_gpu_argmax = true;
                    } else {
                        last_step_used_gpu_argmax = false;
                        self.forward_token(next_tok, pos, true)?;
                    }
                } else {
                    last_step_used_gpu_argmax = false;
                    self.forward_token(next_tok, pos, true)?;
                }
                pos += 1;
            }
            if generated_tokens > 0
                && generated_tokens % 64 == 0
                && self.moe_store.is_some()
            {
                if let Some(ref mut store) = self.moe_store {
                    let _ = store.promote_hot_to_vram(2);
                }
                self.sync_vram_hot_moe_experts();
            }
        }
        if last_step_used_gpu_argmax {
            let _ = self.engine.gpu_download_last_logits(&mut self.logits);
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
        self.total_tokens_processed = self
            .total_tokens_processed
            .saturating_add((prompt_tokens + generated_tokens) as u64);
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
            speculative_rounds,
            speculative_drafted,
            speculative_accepted,
            kv_context_shifts,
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
        let direct_hits = self
            .engine
            .cuda_hpc_stats()
            .map_or(0, |s| s.packed_moe_direct_hits);
        self.moe_store.as_ref().map_or((direct_hits, 0), |s| {
            let stats = s.io_stats();
            (stats.cache_hits.saturating_add(direct_hits), stats.disk_reads)
        })
    }
}

impl Drop for CipanionRuntime {
    fn drop(&mut self) {
        if self.total_tokens_processed > 0 {
            let _ = self.save_hot_expert_profile();
        }
    }
}

/// Detects severe degenerate token loops (e.g., an identical 8..=80 token span repeating
/// 3 consecutive times, or a 1..=2 token oscillation repeating 12+ times) so tiny models
/// stop cleanly instead of filling `max_tokens` with infinite spam.
fn has_degenerate_repeat_cycle(tokens: &[u32]) -> bool {
    let n = tokens.len();
    if n >= 24 {
        // 1-token stuck spam (24 identical tokens) or 2-token oscillation (12 cycles).
        for period in 1..=2usize {
            let tail = &tokens[n - period..];
            let mut reps = 1usize;
            let mut off = n - period;
            while off >= period && &tokens[off - period..off] == tail {
                reps += 1;
                off -= period;
                if reps * period >= 24 {
                    return true;
                }
            }
        }
    }
    // Phrase/block loop: exact same 8..=80 token block repeating 3 consecutive times.
    if n >= 24 {
        let max_p = (n / 3).min(80);
        for p in 8..=max_p {
            let a = &tokens[n - p..n];
            let b = &tokens[n - 2 * p..n - p];
            let c = &tokens[n - 3 * p..n - 2 * p];
            if a == b && b == c {
                return true;
            }
        }
    }
    false
}

/// Performs fast header-only GGUF compatibility validation (without allocating weights or VRAM)
/// so unsupported architectures, missing block tensors, or unimplemented quantizations fail clearly.
pub fn preflight_validate_gguf<P: AsRef<Path>>(path: P) -> Result<()> {
    let index = GgufIndex::from_file(path.as_ref(), &ParseOptions::default())?;
    let layout = ModelLayout::from_gguf(&index);
    validate_model_compatibility(&index, &layout)
}

pub(crate) fn validate_model_compatibility(index: &GgufIndex, layout: &ModelLayout) -> Result<()> {
    let arch_raw = layout.arch.architecture.trim();
    let arch_lower = arch_raw.to_ascii_lowercase();

    if index.get_str("clip.projector_type").is_some()
        || (arch_lower == "clip" && index.tensor("token_embd.weight").is_none())
    {
        return Err(RuntimeError::UnsupportedModel(
            "file appears to be a multimodal vision projector (mmproj), not a standalone text LLM; attach it alongside a Vision model".to_owned(),
        ));
    }

    let missing_token_embd = index.tensor("token_embd.weight").is_none();
    let is_aux_draft = is_auxiliary_draft_arch(&arch_lower)
        || (missing_token_embd
            && (index.tensor("fc.weight").is_some()
                || index.get_u32("dflash.block_size").is_some()
                || index.get_str("dflash.block_size").is_some()));
    if is_aux_draft {
        let base_hint = index
            .get_str("general.base_model.0.name")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|b| format!(" Download and load the full base model ({b}) instead."))
            .unwrap_or_else(|| " Download and load the full base model instead.".to_owned());
        return Err(RuntimeError::UnsupportedModel(format!(
            "`{arch_raw}` is an auxiliary speculative draft head (no `token_embd.weight`), not a standalone chat model.{base_hint}"
        )));
    }

    if matches!(
        arch_lower.as_str(),
        "mamba"
            | "rwkv"
            | "rwkv6"
            | "rwkv7"
            | "jamba"
            | "gpt2"
            | "gptj"
            | "bloom"
            | "bert"
            | "nomic-bert"
            | "t5"
            | "falcon"
            | "command-r"
            | "cohere2"
            | "clip"
    ) {
        return Err(RuntimeError::UnsupportedModel(format!(
            "architecture `{arch_raw}` is not supported yet; Cipanion supports Llama 1-4, Mistral, SmolLM, Qwen2/2.5/3/3.5/Next, Gemma 1-4 & EmbeddingGemma 1-2, OpenAI gpt-oss, DeepSeek Native MLA/R1, Nemotron-H/Mamba-2, Phi-3/4, StarCoder2, and OLMo2 GGUFs"
        )));
    }

    if layout.layers.is_empty() {
        return Err(RuntimeError::UnsupportedModel(format!(
            "`{arch_raw}` GGUF contains no Transformer or SSM blocks (`blk.{{i}}.*`)"
        )));
    }

    let Some(embd) = layout.arch.embedding_length else {
        return Err(RuntimeError::UnsupportedModel(format!(
            "missing `{arch_raw}.embedding_length` metadata"
        )));
    };
    let is_pure_mamba = arch_lower == "mamba2";
    if embd == 0 {
        return Err(RuntimeError::UnsupportedModel(format!(
            "invalid `{arch_raw}` embedding_length ({embd})"
        )));
    }
    if !is_pure_mamba {
        let Some(heads) = layout.arch.head_count else {
            return Err(RuntimeError::UnsupportedModel(format!(
                "missing `{arch_raw}.attention.head_count` metadata"
            )));
        };
        if heads == 0 {
            return Err(RuntimeError::UnsupportedModel(format!(
                "invalid `{arch_raw}` attention dimensions (embedding_length={embd}, head_count={heads})"
            )));
        }
        let is_mla = layout.arch.kv_lora_rank.unwrap_or(0) > 0
            || matches!(
                arch_lower.as_str(),
                "deepseek2"
                    | "deepseek32"
                    | "deepseek4"
                    | "deepseek41"
                    | "glm-dsa"
                    | "glm5-next"
                    | "kimi-k3"
                    | "kimi-k31"
                    | "mistral4"
                    | "mistral-large4"
            );
        if !is_mla {
            let Some(head_dim) = layout.arch.effective_head_dim() else {
                return Err(RuntimeError::UnsupportedModel(format!(
                    "`{arch_raw}` embedding_length ({embd}) is not divisible by head_count ({heads}) and key_length is missing"
                )));
            };
            if head_dim == 0 || head_dim % 2 != 0 {
                return Err(RuntimeError::UnsupportedModel(format!(
                    "`{arch_raw}` head_dim ({head_dim}) must be a positive even integer for RoPE"
                )));
            }
        }
    }

    let embd_t = index
        .tensor("token_embd.weight")
        .ok_or(RuntimeError::MissingTensor("token_embd.weight"))?;
    if embd_t.shape().len() < 2 {
        return Err(RuntimeError::UnsupportedModel(
            "`token_embd.weight` must be a 2D tensor".to_owned(),
        ));
    }
    let has_hc_head = (index.tensor("output_hc_norm.weight").is_some()
        && index.tensor("output_hc_down.weight").is_some()
        && index.tensor("output_hc_up.weight").is_some())
        || (index.tensor("output_hc_fn.weight").is_some()
            && index.tensor("output_hc_base.weight").is_some()
            && index.tensor("output_hc_scale.weight").is_some());
    if index.tensor("output_norm.weight").is_none() && !has_hc_head {
        return Err(RuntimeError::MissingTensor("output_norm.weight"));
    }

    let mut unsupported_quants: Vec<&'static str> = Vec::new();
    for t in &index.tensors {
        if !is_supported_quant(t.dtype) {
            let name = t.dtype.as_str();
            if !unsupported_quants.contains(&name) {
                unsupported_quants.push(name);
            }
        }
    }
    if !unsupported_quants.is_empty() {
        return Err(RuntimeError::UnsupportedModel(format!(
            "quantization type(s) [{}] are not supported; please use a standard GGUF quant (Q2_K..Q8_0, IQ1..IQ4, TQ1_0/TQ2_0, MXFP4, F16/BF16/F32)",
            unsupported_quants.join(", ")
        )));
    }

    let active_blocks = layout.arch.block_count.unwrap_or(layout.layers.len() as u32);
    let is_single_sublayer_arch =
        matches!(arch_lower.as_str(), "mamba2" | "nemotron_h" | "nemotron_h_moe");
    let allows_optional_v = matches!(
        arch_lower.as_str(),
        "gemma4" | "gemma4-assistant" | "gemma-embedding2"
    );

    for layer in &layout.layers {
        if layer.layer_index >= active_blocks {
            // Skip appended NextN / Multi-Token Prediction draft blocks.
            continue;
        }
        let mut has_attn_norm = false;
        let mut has_hc_attn_norm = false;
        let mut has_hc_attn_up = false;
        let mut has_hc_attn_fn = false;
        let mut has_attn_post_norm = false;
        let mut has_qkv = false;
        let mut has_qkv_gate = false;
        let mut has_q = false;
        let mut has_k = false;
        let mut has_v = false;
        let mut has_o = false;
        let mut has_mla_kv_a = false;
        let mut has_mla_k_b = false;
        let mut has_mla_v_b = false;
        let mut has_mla_kv_b = false;
        let mut has_ssm_in = false;
        let mut has_ssm_out = false;
        let mut has_ffn_norm = false;
        let mut has_hc_ffn_norm = false;
        let mut has_hc_ffn_up = false;
        let mut has_hc_ffn_fn = false;
        let mut has_router = false;
        let mut has_expert = false;
        let mut has_gate = false;
        let mut has_up = false;
        let mut has_down = false;

        for tref in &layer.tensors {
            let t = &index.tensors[tref.tensor_index];
            let is_bias = t.name.ends_with(".bias");
            let is_scale = t.name.ends_with(".scale");
            let is_2d = !is_bias && !is_scale && t.shape().len() >= 2;
            match tref.role {
                LayerTensorRole::AttnNorm if !is_bias => has_attn_norm = true,
                LayerTensorRole::HcAttnNorm if !is_bias => has_hc_attn_norm = true,
                LayerTensorRole::HcAttnUp if is_2d => has_hc_attn_up = true,
                LayerTensorRole::HcAttnFn if is_2d => has_hc_attn_fn = true,
                LayerTensorRole::AttnPostNorm if !is_bias => has_attn_post_norm = true,
                LayerTensorRole::AttnQkv if is_2d => has_qkv = true,
                LayerTensorRole::AttnQkvGate if is_2d => has_qkv_gate = true,
                LayerTensorRole::AttnQ if is_2d => has_q = true,
                LayerTensorRole::AttnK if is_2d => has_k = true,
                LayerTensorRole::AttnV if is_2d => has_v = true,
                LayerTensorRole::AttnOutput if is_2d => has_o = true,
                LayerTensorRole::AttnKvAMqa if is_2d => has_mla_kv_a = true,
                LayerTensorRole::AttnKB if !is_bias => has_mla_k_b = true,
                LayerTensorRole::AttnVB if !is_bias => has_mla_v_b = true,
                LayerTensorRole::AttnKvB if is_2d => has_mla_kv_b = true,
                LayerTensorRole::SsmIn if is_2d => has_ssm_in = true,
                LayerTensorRole::SsmOut if is_2d => has_ssm_out = true,
                LayerTensorRole::FfnNorm if !is_bias => has_ffn_norm = true,
                LayerTensorRole::HcFfnNorm if !is_bias => has_hc_ffn_norm = true,
                LayerTensorRole::HcFfnUp if is_2d => has_hc_ffn_up = true,
                LayerTensorRole::HcFfnFn if is_2d => has_hc_ffn_fn = true,
                LayerTensorRole::FfnGateInp if is_2d => has_router = true,
                LayerTensorRole::FfnExpert if !is_bias => has_expert = true,
                LayerTensorRole::FfnGate if is_2d => has_gate = true,
                LayerTensorRole::FfnUp if is_2d => has_up = true,
                LayerTensorRole::FfnDown if is_2d => has_down = true,
                _ => {}
            }
        }
        let has_hc_attn = (has_hc_attn_norm && has_hc_attn_up) || has_hc_attn_fn;
        let has_hc_ffn = (has_hc_ffn_norm && has_hc_ffn_up) || has_hc_ffn_fn;

        let li = layer.layer_index;
        if !has_attn_norm && !has_hc_attn {
            return Err(RuntimeError::UnsupportedModel(format!(
                "`{arch_raw}` layer blk.{li} is missing required `attn_norm.weight` (or Hyper-Connection mixer)"
            )));
        }

        if is_single_sublayer_arch {
            let ssm_ok = has_ssm_in && has_ssm_out;
            let attn_ok = (has_qkv || (has_q && has_k && has_v)) && has_o;
            let ffn_ok = (has_router && has_expert) || (has_up && has_down);
            if !ssm_ok && !attn_ok && !ffn_ok {
                return Err(RuntimeError::UnsupportedModel(format!(
                    "`{arch_raw}` layer blk.{li} lacks valid Mamba-2 SSM, GQA attention, or ReLU² FFN/MoE tensors"
                )));
            }
            continue;
        }

        let is_delta_net = has_ssm_out && (has_qkv_gate || has_qkv || has_ssm_in);
        let is_mla_layer = has_mla_kv_a && ((has_mla_k_b && has_mla_v_b) || has_mla_kv_b);
        let is_shared_kv_layer = !layout.arch.layer_has_own_kv(li) && has_q;
        let is_std_attn = has_qkv || (has_q && has_k && (has_v || allows_optional_v));

        if !is_delta_net && !is_mla_layer && !is_shared_kv_layer && !is_std_attn {
            return Err(RuntimeError::UnsupportedModel(format!(
                "`{arch_raw}` layer blk.{li} lacks supported Q/K/V, MLA, or Gated DeltaNet attention projections"
            )));
        }
        if !is_delta_net && !has_o {
            return Err(RuntimeError::UnsupportedModel(format!(
                "`{arch_raw}` layer blk.{li} is missing required `attn_output.weight`"
            )));
        }
        if !has_ffn_norm && !has_attn_post_norm && !has_hc_ffn {
            return Err(RuntimeError::UnsupportedModel(format!(
                "`{arch_raw}` layer blk.{li} is missing required `ffn_norm.weight` (or `attn_post_norm.weight` / HC FFN mixer)"
            )));
        }
        let ffn_ok = (has_router && has_expert)
            || (has_gate && has_up && has_down)
            || (!has_gate && has_up && has_down);
        if !ffn_ok {
            return Err(RuntimeError::UnsupportedModel(format!(
                "`{arch_raw}` layer blk.{li} is missing standard SwiGLU/GeGLU FFN or MoE expert tensors"
            )));
        }
    }

    Ok(())
}

fn load_optional_global_matrix(
    reader: &GgufFileReader,
    index: &GgufIndex,
    name: &str,
) -> Result<Option<GlobalMatrix>> {
    let Some(t) = index.tensor(name) else {
        return Ok(None);
    };
    let shape = t.shape();
    if shape.len() < 2 {
        return Ok(None);
    }
    Ok(Some(GlobalMatrix {
        bytes: read_tensor_vec(reader, t)?,
        ggml_type: t.dtype,
        n_cols: shape[0] as usize,
        n_rows: shape[1] as usize,
    }))
}

fn load_optional_global_vector(
    reader: &GgufFileReader,
    index: &GgufIndex,
    name: &str,
) -> Result<Option<GlobalVector>> {
    let Some(t) = index.tensor(name) else {
        return Ok(None);
    };
    let len = t.shape().iter().copied().product::<u64>() as usize;
    if len == 0 {
        return Ok(None);
    }
    Ok(Some(GlobalVector {
        bytes: read_tensor_vec(reader, t)?,
        ggml_type: t.dtype,
        len,
    }))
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

    let output_hc_norm = load_optional_global_vector(reader, index, "output_hc_norm.weight")?;
    let output_hc_down = load_optional_global_matrix(reader, index, "output_hc_down.weight")?;
    let output_hc_up = load_optional_global_matrix(reader, index, "output_hc_up.weight")?;
    let output_hc_fn = load_optional_global_matrix(reader, index, "output_hc_fn.weight")?;
    let output_hc_base = load_optional_global_vector(reader, index, "output_hc_base.weight")?;
    let output_hc_scale = load_optional_global_vector(reader, index, "output_hc_scale.weight")?;
    let has_hc_head = (output_hc_norm.is_some()
        && output_hc_down.is_some()
        && output_hc_up.is_some())
        || (output_hc_fn.is_some() && output_hc_base.is_some() && output_hc_scale.is_some());

    let (output_norm_bytes, output_norm_type) =
        if let Some(norm_t) = index.tensor("output_norm.weight") {
            (read_tensor_vec(reader, norm_t)?, norm_t.dtype)
        } else if has_hc_head {
            (Vec::new(), GgmlType::F32)
        } else {
            return Err(RuntimeError::MissingTensor("output_norm.weight"));
        };

    // Distinguish standard LM head (`output.weight` `[hidden_dim, vocab_size]`) from
    // EmbeddingGemma 2 output embedding projection (`output.weight` `[hidden_dim, embd_out]`).
    let mut output_embd_proj = None;
    let (output_bytes, output_type, tied_embeddings) =
        if let Some(out_t) = index.tensor("output.weight") {
            let out_shape = out_t.shape();
            let out_rows = out_shape.get(1).copied().unwrap_or(0) as usize;
            if out_shape.len() >= 2 && out_rows != vocab_size && out_rows > 0 {
                output_embd_proj = Some(GlobalMatrix {
                    bytes: read_tensor_vec(reader, out_t)?,
                    ggml_type: out_t.dtype,
                    n_cols: out_shape[0] as usize,
                    n_rows: out_rows,
                });
                (None, embd_t.dtype, true)
            } else {
                (Some(read_tensor_vec(reader, out_t)?), out_t.dtype, false)
            }
        } else {
            (None, embd_t.dtype, true)
        };

    let dense_2 = load_optional_global_matrix(reader, index, "dense_2.weight")?;
    let dense_3 = load_optional_global_matrix(reader, index, "dense_3.weight")?;
    let per_layer_tok_embd = if let Some(ple_t) = index.tensor("per_layer_token_embd.weight") {
        let shape = ple_t.shape();
        if shape.len() >= 2 {
            let n_cols = shape[0] as usize;
            let n_rows = shape[1] as usize;
            if ple_t.byte_size > MAX_IN_MEMORY_PLE_BYTES {
                let row_bytes = row_byte_size(ple_t.dtype, n_cols)?;
                Some(PleRowTable::LazyDisk {
                    tensor: ple_t.clone(),
                    n_cols,
                    n_rows,
                    row_bytes,
                })
            } else {
                Some(PleRowTable::InMemory(GlobalMatrix {
                    bytes: read_tensor_vec(reader, ple_t)?,
                    ggml_type: ple_t.dtype,
                    n_cols,
                    n_rows,
                }))
            }
        } else {
            None
        }
    } else {
        None
    };
    let per_layer_model_proj =
        load_optional_global_matrix(reader, index, "per_layer_model_proj.weight")?;
    let per_layer_proj_norm =
        load_optional_global_vector(reader, index, "per_layer_proj_norm.weight")?;

    Ok(GlobalWeights {
        token_embd_bytes,
        token_embd_type: embd_t.dtype,
        output_norm_bytes,
        output_norm_type,
        output_bytes,
        output_type,
        output_embd_proj,
        dense_2,
        dense_3,
        per_layer_tok_embd,
        per_layer_model_proj,
        per_layer_proj_norm,
        output_hc_norm,
        output_hc_down,
        output_hc_up,
        output_hc_fn,
        output_hc_base,
        output_hc_scale,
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

fn classify_or_sanitize_rag_rewrite(raw: &str, original: &str) -> RagRewriteOutcome {
    // Strip any accidental `<think>...</think>` block first.
    let mut text = raw.to_owned();
    while let Some(s) = text.find("<think>") {
        if let Some(e_rel) = text[s..].find("</think>") {
            text.replace_range(s..s + e_rel + "</think>".len(), " ");
        } else {
            text.truncate(s);
            break;
        }
    }

    let first_line = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    if first_line.is_empty() {
        return RagRewriteOutcome::Unchanged;
    }

    let mut cleaned = first_line
        .trim_start_matches(|c: char| matches!(c, '-' | '*' | '•' | '>' | '1'..='9' | '.' | ')'))
        .trim();
    if let Some(after_arrow) = cleaned.strip_prefix("->") {
        cleaned = after_arrow.trim();
    }
    for prefix in [
        "keywords:",
        "search keywords:",
        "search query:",
        "query:",
        "kata kunci:",
        "carian:",
        "soalan formal:",
        "jawapan:",
    ] {
        if let Some(head) = cleaned.get(..prefix.len())
            && head.eq_ignore_ascii_case(prefix)
        {
            cleaned = cleaned[prefix.len()..].trim();
        }
    }
    let cleaned = cleaned
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '[' | ']' | '(' | ')' | '?' | '!' | '.'))
        .replace([',', ';', '"', '`'], " ");

    let words: Vec<&str> = cleaned.split_whitespace().take(18).collect();
    if words.is_empty() {
        return RagRewriteOutcome::Unchanged;
    }
    let first_word_alnum: String = words[0]
        .chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect();
    if first_word_alnum == "none"
        || (words.len() <= 6 && matches!(first_word_alnum.as_str(), "tiada" | "null" | "skip" | "bukan"))
    {
        return RagRewriteOutcome::SkipRag;
    }
    let joined = words.join(" ");
    let clipped: String = joined.chars().take(180).collect();
    let final_q = clipped.trim();
    let lower_q = final_q.to_ascii_lowercase();
    if final_q.chars().count() < 3
        || final_q.eq_ignore_ascii_case(original.trim())
        || lower_q.starts_with("task:")
        || lower_q.starts_with("user message:")
        || lower_q.starts_with("balas tepat")
        || lower_q.starts_with("jawab tepat")
        || lower_q.starts_with("tugas anda")
        || lower_q.starts_with("tugas penormalan")
        || lower_q.starts_with("hanya jika")
    {
        return RagRewriteOutcome::Unchanged;
    }
    RagRewriteOutcome::Rewritten(final_q.to_owned())
}

/// Dynamically adapts speculative draft length `K` (`1..=max_k`) based on live acceptance rate,
/// growing `K` when drafts match completely and shrinking / backing off on misses so creative prose
/// never pays wasted verification overhead.
struct AdaptiveDraftController {
    cur_k: usize,
    max_k: usize,
    use_backoff: bool,
    backoff_steps: usize,
    consecutive_misses: usize,
    total_drafted: usize,
    total_accepted: usize,
}

impl AdaptiveDraftController {
    fn new(initial_k: usize, max_k: usize, use_backoff: bool) -> Self {
        let cap = max_k.max(1);
        Self {
            cur_k: initial_k.clamp(1, cap),
            max_k: cap,
            use_backoff,
            backoff_steps: 0,
            consecutive_misses: 0,
            total_drafted: 0,
            total_accepted: 0,
        }
    }

    #[inline]
    fn current_k(&self) -> usize {
        self.cur_k
    }

    #[inline]
    fn can_probe(&mut self) -> bool {
        if self.backoff_steps > 0 {
            self.backoff_steps -= 1;
            false
        } else {
            true
        }
    }

    fn record_round(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        self.total_drafted = self.total_drafted.saturating_add(drafted);
        self.total_accepted = self.total_accepted.saturating_add(accepted.min(drafted));
        if accepted >= drafted {
            self.consecutive_misses = 0;
            self.backoff_steps = 0;
            self.cur_k = (self.cur_k + 1).min(self.max_k);
        } else if accepted == 0 {
            self.consecutive_misses = self.consecutive_misses.saturating_add(1);
            self.cur_k = (self.cur_k / 2).max(1);
            if self.use_backoff {
                let low_acceptance_window =
                    self.total_drafted >= 12 && self.total_accepted * 100 < self.total_drafted * 15;
                self.backoff_steps = if self.consecutive_misses >= 3 || low_acceptance_window {
                    (self.consecutive_misses * 2).min(16)
                } else {
                    self.consecutive_misses.min(3)
                };
            }
        } else {
            self.consecutive_misses = 0;
            self.backoff_steps = 0;
            self.cur_k = (accepted + 1).clamp(1, self.max_k);
        }
    }
}

/// Zero-RAM N-gram / Prompt-Lookup speculative drafter:
/// Searches backwards through `history` (preferring the most recent occurrence for RAG / code-edit
/// locality) for the longest matching suffix of length `n` in `min_n..=max_n` and proposes up to
/// `max_k` subsequent tokens. Returns an empty `Vec` when no matching n-gram exists.
fn draft_ngram_candidates(
    history: &[u32],
    max_k: usize,
    min_n: usize,
    max_n: usize,
    tokenizer: &Tokenizer,
) -> Vec<u32> {
    let len = history.len();
    if max_k == 0 || min_n == 0 || len <= min_n {
        return Vec::new();
    }
    // Bound backward scan to the most recent 8,192 tokens so lookup stays <5 microseconds even on 32K contexts.
    let scan_start = len.saturating_sub(8192);
    let hi_n = max_n.min(len.saturating_sub(1));

    for n in (min_n..=hi_n).rev() {
        let suffix = &history[len - n..len];
        let search_end = len - n;
        if search_end <= scan_start {
            continue;
        }
        let mut i = search_end - 1;
        loop {
            if &history[i..i + n] == suffix {
                let start = i + n;
                let avail = (len - start).min(max_k);
                if avail > 0 {
                    let mut out = Vec::with_capacity(avail);
                    for &tok in &history[start..start + avail] {
                        out.push(tok);
                        if tokenizer.is_stop_token(tok) {
                            break;
                        }
                    }
                    return out;
                }
            }
            if i == scan_start {
                break;
            }
            i -= 1;
        }
    }

    Vec::new()
}

/// Evaluates whether the Balanced profile can step auto-context up from `4096` to `8192` or
/// `16384` within detected VRAM/RAM telemetry without causing any additional layer spill to
/// slower tiers.
pub(crate) fn choose_auto_context_len(
    model_ctx: usize,
    auto_tiny_guard: bool,
    layout: &ModelLayout,
    hardware: &HardwareProfile,
    base_sched: &SchedulerConfig,
    base_plan: &ExecutionPlan,
) -> (usize, ExecutionPlan, Option<KvCachePrecision>) {
    let baseline = model_ctx.min(if auto_tiny_guard { 1024 } else { 4096 }).max(1);
    let low_vram = hardware.total_vram_bytes() < 4 * 1024 * 1024 * 1024;
    let low_ram = hardware.ram_total_bytes < 16 * 1024 * 1024 * 1024;
    if auto_tiny_guard || model_ctx <= 4096 || (low_vram && low_ram) {
        return (baseline, base_plan.clone(), None);
    }

    let (base_vram, _, base_nvme) = base_plan.layer_tier_counts();
    let mut best_ctx = baseline;
    let mut best_plan = base_plan.clone();
    let mut best_kv: Option<KvCachePrecision> = None;

    for cand_ctx in [8192usize, 16384usize] {
        if cand_ctx > model_ctx {
            break;
        }
        let mut cand_sched = base_sched.clone();
        cand_sched.kv_cache_context_len = Some(cand_ctx as u32);
        if let Some(prev_kv) = best_kv {
            cand_sched.kv_cache_bytes_per_elem = 1;
            cand_sched.kv_cache_bits_per_elem = Some(prev_kv.bits_per_elem());
        }
        let cand_plan = plan_execution(layout, hardware, &cand_sched);
        let (cand_vram, _, cand_nvme) = cand_plan.layer_tier_counts();
        if cand_nvme <= base_nvme && cand_vram >= base_vram {
            best_ctx = cand_ctx;
            best_plan = cand_plan;
            continue;
        }
        if best_kv.is_none() {
            let mut fp8_sched = cand_sched;
            fp8_sched.kv_cache_bytes_per_elem = 1;
            fp8_sched.kv_cache_bits_per_elem = Some(KvCachePrecision::Fp8.bits_per_elem());
            let fp8_plan = plan_execution(layout, hardware, &fp8_sched);
            let (fp8_vram, _, fp8_nvme) = fp8_plan.layer_tier_counts();
            if fp8_nvme <= base_nvme && fp8_vram >= base_vram {
                best_ctx = cand_ctx;
                best_plan = fp8_plan;
                best_kv = Some(KvCachePrecision::Fp8);
                continue;
            }
        }
        break;
    }

    (best_ctx, best_plan, best_kv)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_draft_controller_scales_k_and_backs_off() {
        let mut ctrl = AdaptiveDraftController::new(4, 12, true);
        assert_eq!(ctrl.current_k(), 4);
        assert!(ctrl.can_probe());

        // Full acceptance grows K.
        ctrl.record_round(4, 4);
        assert_eq!(ctrl.current_k(), 5);
        ctrl.record_round(5, 5);
        assert_eq!(ctrl.current_k(), 6);

        // Partial acceptance tracks accepted + 1.
        ctrl.record_round(6, 2);
        assert_eq!(ctrl.current_k(), 3);

        // Complete miss halves K and activates brief backoff.
        ctrl.record_round(3, 0);
        assert_eq!(ctrl.current_k(), 1);
        assert!(!ctrl.can_probe());
        assert!(ctrl.can_probe());
    }

    #[test]
    fn ngram_drafter_finds_most_recent_longest_match() {
        let tok = Tokenizer::fallback(64).unwrap();
        // Pattern [10, 11, 12] appears twice: earlier followed by [20, 21], recently followed by [30, 31, 32].
        let history = vec![
            10, 11, 12, 20, 21, 5, 6, 10, 11, 12, 30, 31, 32, 7, 10, 11, 12,
        ];
        let draft = draft_ngram_candidates(&history, 4, 3, 5, &tok);
        assert_eq!(draft, vec![30, 31, 32, 7]);

        // Unseen suffix returns empty with zero allocations.
        let unique = vec![1, 2, 3, 4, 5, 6, 7, 8];
        assert!(draft_ngram_candidates(&unique, 4, 3, 5, &tok).is_empty());
    }

    #[test]
    fn rag_rewrite_classifier_distinguishes_chitchat_from_formal_queries() {
        assert_eq!(
            classify_or_sanitize_rag_rewrite("NONE", "malas"),
            RagRewriteOutcome::SkipRag
        );
        assert_eq!(
            classify_or_sanitize_rag_rewrite("None (casual reaction)", "penat la"),
            RagRewriteOutcome::SkipRag
        );
        assert_eq!(
            classify_or_sanitize_rag_rewrite("<think>reasoning</think>\nNONE.", "ok tq"),
            RagRewriteOutcome::SkipRag
        );
        assert_eq!(
            classify_or_sanitize_rag_rewrite("Tiada", "ok"),
            RagRewriteOutcome::SkipRag
        );
        assert_eq!(
            classify_or_sanitize_rag_rewrite("Tiada kaitan dengan dokumen projek", "hukum makan zirafah"),
            RagRewriteOutcome::SkipRag
        );
        assert_eq!(
            classify_or_sanitize_rag_rewrite("`NONE`", "hukum makan zirafah"),
            RagRewriteOutcome::SkipRag
        );
        assert_eq!(
            classify_or_sanitize_rag_rewrite(
                "Soalan formal: Apakah hak isteri kedua dalam pembahagian harta pusaka faraid?",
                "bini no 2 dpt x faraid"
            ),
            RagRewriteOutcome::Rewritten(
                "Apakah hak isteri kedua dalam pembahagian harta pusaka faraid".to_owned()
            )
        );
        // Must never panic when a multi-byte UTF-8 character straddles prefix lengths (e.g. byte index 6).
        let multibyte = "abcde\u{B51B}xyz";
        assert_eq!(
            classify_or_sanitize_rag_rewrite(multibyte, "apa kabar"),
            RagRewriteOutcome::Rewritten(multibyte.to_owned())
        );
    }

    #[test]
    fn adaptive_draft_controller_backs_off_on_low_acceptance_and_recovers() {
        let mut ctrl = AdaptiveDraftController::new(4, 6, true);
        // Three consecutive zero-acceptance rounds trigger deeper backoff (<= 16 steps).
        ctrl.record_round(4, 0);
        ctrl.record_round(4, 0);
        ctrl.record_round(4, 0);
        assert_eq!(ctrl.current_k(), 1);
        let mut skipped = 0usize;
        while !ctrl.can_probe() {
            skipped += 1;
        }
        assert!(
            (4..=16).contains(&skipped),
            "expected escalated speculative backoff in 4..=16, got {skipped}"
        );
        // Once draft acceptance recovers, backoff clears and cur_k ramps back up.
        ctrl.record_round(2, 2);
        assert!(ctrl.can_probe());
        assert_eq!(ctrl.current_k(), 2);
    }

    fn test_layout(n_layers: u32, layer_mib: u64, context_length: u32) -> ModelLayout {
        use cipanion_core::LayerOffsetMap;
        const MIB: u64 = 1024 * 1024;
        let layer_bytes = layer_mib * MIB;
        let layers = (0..n_layers)
            .map(|i| {
                let start = 128 * MIB + (i as u64) * layer_bytes;
                LayerOffsetMap {
                    layer_index: i,
                    tensors: Vec::new(),
                    min_abs_offset: start,
                    max_end_offset: start + layer_bytes,
                    exact_bytes: layer_bytes,
                    contiguous_span_bytes: layer_bytes,
                    non_expert_bytes: layer_bytes,
                    moe_expert_bytes: 0,
                }
            })
            .collect();
        ModelLayout {
            arch: ModelArchMeta {
                architecture: "llama".to_owned(),
                model_name: Some("Test-Dense".to_owned()),
                block_count: Some(n_layers),
                context_length: Some(context_length),
                embedding_length: Some(4096),
                head_count: Some(32),
                head_count_kv: Some(8),
                feed_forward_length: Some(14336),
                ..ModelArchMeta::default()
            },
            global_tensor_indices: Vec::new(),
            layers,
            total_weight_bytes: (n_layers as u64) * layer_bytes + 128 * MIB,
            oversized_global_streaming_bytes: 0,
            max_layer_bytes: layer_bytes,
            avg_layer_bytes: layer_bytes,
        }
    }

    #[test]
    fn choose_auto_context_len_scales_with_headroom_and_respects_tight_bounds() {
        use cipanion_scheduler::{GpuInfo, GpuVendor};
        const GIB: u64 = 1024 * 1024 * 1024;

        let layout = test_layout(24, 150, 32768);
        let roomy_hw = HardwareProfile::custom(
            16,
            32 * GIB,
            24 * GIB,
            vec![GpuInfo {
                name: "NVIDIA RTX 4080".to_owned(),
                vendor: GpuVendor::Nvidia,
                vram_total_bytes: 16 * GIB,
                vram_free_bytes: 14 * GIB,
                unified_memory: false,
            }],
        );
        let mut base_sched = SchedulerConfig {
            kv_cache_context_len: Some(4096),
            kv_cache_bytes_per_elem: 2,
            kv_cache_bits_per_elem: Some(16),
            ..SchedulerConfig::default()
        };
        let base_plan = plan_execution(&layout, &roomy_hw, &base_sched);
        let (auto_ctx, _, _) =
            choose_auto_context_len(32768, false, &layout, &roomy_hw, &base_sched, &base_plan);
        assert_eq!(auto_ctx, 16384);

        // Tight hardware (< 4 GiB VRAM and < 16 GiB RAM) stays at baseline.
        let tight_hw = HardwareProfile::custom(8, 8 * GIB, 6 * GIB, Vec::new());
        let tight_plan = plan_execution(&layout, &tight_hw, &base_sched);
        let (tight_ctx, _, _) =
            choose_auto_context_len(32768, false, &layout, &tight_hw, &base_sched, &tight_plan);
        assert_eq!(tight_ctx, 4096);

        // `auto_tiny_guard` pins baseline to 1024.
        base_sched.kv_cache_context_len = Some(1024);
        let tiny_plan = plan_execution(&layout, &tight_hw, &base_sched);
        let (tiny_ctx, _, _) =
            choose_auto_context_len(32768, true, &layout, &tight_hw, &base_sched, &tiny_plan);
        assert_eq!(tiny_ctx, 1024);
    }
}
