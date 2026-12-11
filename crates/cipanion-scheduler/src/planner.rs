use std::fmt;

use cipanion_core::{ModelArchMeta, ModelLayout};

use crate::hardware::HardwareProfile;

/// Physical memory tier assigned to a tensor group or Transformer layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryTier {
    /// Pinned directly in GPU VRAM for zero-copy compute access.
    VramResident,
    /// Pinned in host RAM (streamed over PCIe/UMA without disk I/O).
    RamResident,
    /// Streamed on demand from NVMe SSD through the VRAM ring buffer or MoE LRU cache.
    NvmeStream,
}

impl fmt::Display for MemoryTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VramResident => f.write_str("VRAM"),
            Self::RamResident => f.write_str("RAM"),
            Self::NvmeStream => f.write_str("NVMe-Stream"),
        }
    }
}

/// High-level execution strategy selected automatically by [`plan_execution`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExecutionStrategy {
    /// Entire model weights + KV-cache fit inside GPU VRAM.
    FullVram,
    /// Hot layers sit in VRAM; remainder reside in host RAM (zero NVMe streaming).
    HybridVramRam,
    /// Model exceeds VRAM + RAM; hot layers stay resident while cold layers stream from NVMe via ring buffer.
    ThreeTierStreaming,
    /// MoE model with Attention/Norms/Routers pinned in VRAM/RAM and experts served via Smart MoE LRU Cache + NVMe.
    MoeSmartCaching,
}

impl fmt::Display for ExecutionStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FullVram => f.write_str("Full-VRAM"),
            Self::HybridVramRam => f.write_str("Hybrid-VRAM+RAM"),
            Self::ThreeTierStreaming => f.write_str("3-Tier-NVMe-Streaming"),
            Self::MoeSmartCaching => f.write_str("MoE-Smart-LRU-Caching"),
        }
    }
}

/// Tunable policy knobs for the 3-tier memory scheduler (defaults are zero-config).
#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    /// Fraction of free VRAM kept reserved for display, activations, and workspace scratchpad.
    pub vram_headroom_ratio: f64,
    /// Fraction of available host RAM kept reserved for OS stability (prevents swap thrashing).
    pub ram_headroom_ratio: f64,
    /// Target context window for KV-cache budgeting (`None` auto-clamps model context to 4096).
    pub kv_cache_context_len: Option<u32>,
    /// Bytes per KV-cache scalar element (`2` for F16, `1` for Q8_0/Fp8 KV-cache).
    pub kv_cache_bytes_per_elem: u32,
    /// Optional sub-byte bit width override per KV scalar element (e.g. `5` for 4-bit Q4_0/TurboQuant).
    pub kv_cache_bits_per_elem: Option<u32>,
    /// Desired number of VRAM ring buffer slots for async compute/IO overlap (default: 2 = double buffering).
    pub ring_buffer_slots: usize,
    /// Optional explicit VRAM budget override (useful for simulation / `--vram-gb`).
    pub vram_override_bytes: Option<u64>,
    /// Optional explicit host RAM budget override (useful for simulation / `--ram-gb`).
    pub ram_override_bytes: Option<u64>,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            vram_headroom_ratio: 0.15,
            ram_headroom_ratio: 0.20,
            kv_cache_context_len: None,
            kv_cache_bytes_per_elem: 2,
            kv_cache_bits_per_elem: None,
            ring_buffer_slots: 2,
            vram_override_bytes: None,
            ram_override_bytes: None,
        }
    }
}

/// Memory tier placement decision for one Transformer layer (`blk.{layer_index}.*`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerPlacement {
    pub layer_index: u32,
    /// Tier for Attention, Norms, FFN (dense), or MoE Router + Shared Experts.
    pub non_expert_tier: MemoryTier,
    /// Tier for MoE expert weights (`None` for dense layers).
    pub expert_tier: Option<MemoryTier>,
    pub non_expert_bytes: u64,
    pub moe_expert_bytes: u64,
    pub prefetch_span_bytes: u64,
}

/// Complete deterministic 3-tier memory execution plan produced by [`plan_execution`].
#[derive(Debug, Clone)]
pub struct ExecutionPlan {
    pub strategy: ExecutionStrategy,
    pub usable_vram_bytes: u64,
    pub usable_ram_bytes: u64,
    pub kv_cache_context_len: u32,
    pub kv_cache_budget_bytes: u64,
    pub kv_cache_tier: MemoryTier,
    pub global_tensors_tier: MemoryTier,
    pub global_tensors_bytes: u64,
    pub vram_ring_slots: usize,
    pub vram_ring_slot_bytes: u64,
    pub vram_ring_tier: Option<MemoryTier>,
    pub moe_cache_budget_bytes: u64,
    pub moe_cache_tier: Option<MemoryTier>,
    pub vram_used_bytes: u64,
    pub ram_used_bytes: u64,
    /// Estimated weight bytes read from NVMe per generated token pass (before MoE cache hits).
    pub nvme_stream_bytes_per_token: u64,
    pub layers: Vec<LayerPlacement>,
    pub warnings: Vec<String>,
}

impl ExecutionPlan {
    /// Counts how many layers have their primary (`non_expert`) weights in each tier.
    pub fn layer_tier_counts(&self) -> (usize, usize, usize) {
        let mut vram = 0;
        let mut ram = 0;
        let mut nvme = 0;
        for l in &self.layers {
            match l.non_expert_tier {
                MemoryTier::VramResident => vram += 1,
                MemoryTier::RamResident => ram += 1,
                MemoryTier::NvmeStream => nvme += 1,
            }
        }
        (vram, ram, nvme)
    }

    /// Counts how many MoE layers stream experts via LRU cache / NVMe.
    pub fn moe_streamed_layer_count(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| l.expert_tier == Some(MemoryTier::NvmeStream))
            .count()
    }
}

/// Estimates KV-cache byte footprint for `context_len` tokens from GGUF architecture metadata.
pub fn estimate_kv_cache_bytes(
    arch: &ModelArchMeta,
    fallback_layer_count: usize,
    context_len: u32,
    bytes_per_elem: u32,
) -> u64 {
    estimate_kv_cache_bytes_bits(
        arch,
        fallback_layer_count,
        context_len,
        bytes_per_elem.max(1).saturating_mul(8),
    )
}

/// Estimates KV-cache byte footprint using sub-byte precision bit width (`bits_per_elem`).
pub fn estimate_kv_cache_bytes_bits(
    arch: &ModelArchMeta,
    fallback_layer_count: usize,
    context_len: u32,
    bits_per_elem: u32,
) -> u64 {
    let n_layers = arch.block_count.unwrap_or(fallback_layer_count as u32) as u64;
    let embd = arch.embedding_length.unwrap_or(4096) as u64;
    let heads = arch.head_count.unwrap_or(32).max(1) as u64;
    let kv_heads = arch.head_count_kv.unwrap_or(heads as u32).max(1) as u64;
    let head_dim = (embd / heads).max(1);
    let kv_dim = kv_heads.saturating_mul(head_dim);

    // 2 tensors (K + V) * n_layers * context_len * kv_dim * bits_per_elem / 8
    let total_bits = 2u64
        .saturating_mul(n_layers)
        .saturating_mul(context_len as u64)
        .saturating_mul(kv_dim)
        .saturating_mul(bits_per_elem.max(1) as u64);
    total_bits.div_ceil(8)
}

/// Computes a deterministic zero-config 3-tier execution plan for `layout` on `hw`.
pub fn plan_execution(
    layout: &ModelLayout,
    hw: &HardwareProfile,
    cfg: &SchedulerConfig,
) -> ExecutionPlan {
    let mut warnings = Vec::new();

    let usable_vram = cfg
        .vram_override_bytes
        .unwrap_or_else(|| hw.usable_vram_bytes(cfg.vram_headroom_ratio));
    let mut usable_ram = cfg
        .ram_override_bytes
        .unwrap_or_else(|| hw.usable_ram_bytes(cfg.ram_headroom_ratio));

    // On unified memory systems (Apple Silicon / iGPU), avoid double-counting VRAM and RAM.
    if hw.is_unified_memory() && cfg.ram_override_bytes.is_none() {
        usable_ram = usable_ram.saturating_sub(usable_vram);
    }

    let default_ctx = layout.arch.context_length.unwrap_or(4096).min(4096);
    let kv_ctx = cfg.kv_cache_context_len.unwrap_or(default_ctx).max(1);
    let bits_per_elem = cfg
        .kv_cache_bits_per_elem
        .unwrap_or_else(|| cfg.kv_cache_bytes_per_elem.max(1).saturating_mul(8));
    let kv_cache_bytes = estimate_kv_cache_bytes_bits(
        &layout.arch,
        layout.layers.len(),
        kv_ctx,
        bits_per_elem,
    );

    let layer_bytes_total: u64 = layout
        .layers
        .iter()
        .map(|l| l.exact_bytes)
        .fold(0u64, u64::saturating_add);
    let global_tensors_bytes = layout
        .total_weight_bytes
        .saturating_sub(layer_bytes_total)
        .saturating_sub(layout.oversized_global_streaming_bytes);

    let mut vram_rem = usable_vram;
    let mut ram_rem = usable_ram;

    // 1. Place KV-cache (always prioritize VRAM, else RAM).
    let kv_cache_tier = if kv_cache_bytes <= vram_rem {
        vram_rem = vram_rem.saturating_sub(kv_cache_bytes);
        MemoryTier::VramResident
    } else if kv_cache_bytes <= ram_rem {
        ram_rem = ram_rem.saturating_sub(kv_cache_bytes);
        MemoryTier::RamResident
    } else {
        warnings.push(format!(
            "KV-cache ({:.2} MiB for ctx={kv_ctx}) exceeds available VRAM and RAM; reduce context length or quantize KV-cache.",
            kv_cache_bytes as f64 / (1024.0 * 1024.0)
        ));
        MemoryTier::RamResident
    };

    // 2. Place global tensors (token embeddings + output norm + lm_head).
    let global_tensors_tier = if global_tensors_bytes <= vram_rem {
        vram_rem = vram_rem.saturating_sub(global_tensors_bytes);
        MemoryTier::VramResident
    } else if global_tensors_bytes <= ram_rem {
        ram_rem = ram_rem.saturating_sub(global_tensors_bytes);
        MemoryTier::RamResident
    } else {
        MemoryTier::NvmeStream
    };

    let is_moe = layout.arch.is_moe() || layout.layers.iter().any(|l| l.has_moe_experts());

    if is_moe {
        plan_moe_model(
            layout,
            cfg,
            usable_vram,
            usable_ram,
            vram_rem,
            ram_rem,
            kv_ctx,
            kv_cache_bytes,
            kv_cache_tier,
            global_tensors_tier,
            global_tensors_bytes,
            warnings,
        )
    } else {
        plan_dense_model(
            layout,
            cfg,
            usable_vram,
            usable_ram,
            vram_rem,
            ram_rem,
            kv_ctx,
            kv_cache_bytes,
            kv_cache_tier,
            global_tensors_tier,
            global_tensors_bytes,
            warnings,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_dense_model(
    layout: &ModelLayout,
    cfg: &SchedulerConfig,
    usable_vram: u64,
    usable_ram: u64,
    mut vram_rem: u64,
    mut ram_rem: u64,
    kv_ctx: u32,
    kv_cache_bytes: u64,
    kv_cache_tier: MemoryTier,
    global_tensors_tier: MemoryTier,
    global_tensors_bytes: u64,
    mut warnings: Vec<String>,
) -> ExecutionPlan {
    let total_layer_bytes: u64 = layout
        .layers
        .iter()
        .map(|l| l.exact_bytes)
        .fold(0u64, u64::saturating_add);

    let needs_nvme_streaming =
        total_layer_bytes > vram_rem.saturating_add(ram_rem) || global_tensors_tier == MemoryTier::NvmeStream;

    // Reserve VRAM (or RAM fallback) ring buffer slots upfront when NVMe streaming is required.
    let mut vram_ring_slots = 0usize;
    let mut vram_ring_slot_bytes = 0u64;
    let mut vram_ring_tier = None;

    if needs_nvme_streaming && layout.max_layer_bytes > 0 {
        let desired_slots = cfg.ring_buffer_slots.max(1);
        let slot_size = layout.max_layer_bytes;

        let vram_fit_slots = (vram_rem / slot_size) as usize;
        if vram_fit_slots >= 1 {
            let slots = vram_fit_slots.min(desired_slots);
            let reserve = slot_size.saturating_mul(slots as u64);
            vram_rem = vram_rem.saturating_sub(reserve);
            vram_ring_slots = slots;
            vram_ring_slot_bytes = slot_size;
            vram_ring_tier = Some(MemoryTier::VramResident);
            if slots < desired_slots {
                warnings.push(format!(
                    "VRAM fits {slots} ring slot(s) instead of {desired_slots}; compute/IO overlap may be reduced."
                ));
            }
        } else {
            let ram_fit_slots = (ram_rem / slot_size) as usize;
            if ram_fit_slots >= 1 {
                let slots = ram_fit_slots.min(desired_slots);
                let reserve = slot_size.saturating_mul(slots as u64);
                ram_rem = ram_rem.saturating_sub(reserve);
                vram_ring_slots = slots;
                vram_ring_slot_bytes = slot_size;
                vram_ring_tier = Some(MemoryTier::RamResident);
                warnings.push(
                    "GPU VRAM smaller than one layer; falling back to RAM-backed streaming ring buffer."
                        .to_owned(),
                );
            } else {
                warnings.push(format!(
                    "Single layer size ({:.2} MiB) exceeds both usable VRAM and usable RAM.",
                    slot_size as f64 / (1024.0 * 1024.0)
                ));
            }
        }
    }

    let mut placements = Vec::with_capacity(layout.layers.len());
    let mut nvme_stream_bytes_per_token = if global_tensors_tier == MemoryTier::NvmeStream {
        global_tensors_bytes
    } else {
        0
    };

    for layer in &layout.layers {
        let tier = if layer.exact_bytes <= vram_rem {
            vram_rem = vram_rem.saturating_sub(layer.exact_bytes);
            MemoryTier::VramResident
        } else if layer.exact_bytes <= ram_rem {
            ram_rem = ram_rem.saturating_sub(layer.exact_bytes);
            MemoryTier::RamResident
        } else {
            nvme_stream_bytes_per_token =
                nvme_stream_bytes_per_token.saturating_add(layer.exact_bytes);
            MemoryTier::NvmeStream
        };

        placements.push(LayerPlacement {
            layer_index: layer.layer_index,
            non_expert_tier: tier,
            expert_tier: None,
            non_expert_bytes: layer.exact_bytes,
            moe_expert_bytes: 0,
            prefetch_span_bytes: layer.contiguous_span_bytes,
        });
    }

    let any_nvme = global_tensors_tier == MemoryTier::NvmeStream
        || placements
            .iter()
            .any(|p| p.non_expert_tier == MemoryTier::NvmeStream);
    let any_ram = kv_cache_tier == MemoryTier::RamResident
        || global_tensors_tier == MemoryTier::RamResident
        || placements
            .iter()
            .any(|p| p.non_expert_tier == MemoryTier::RamResident);

    let strategy = if any_nvme {
        ExecutionStrategy::ThreeTierStreaming
    } else if any_ram {
        ExecutionStrategy::HybridVramRam
    } else {
        ExecutionStrategy::FullVram
    };

    ExecutionPlan {
        strategy,
        usable_vram_bytes: usable_vram,
        usable_ram_bytes: usable_ram,
        kv_cache_context_len: kv_ctx,
        kv_cache_budget_bytes: kv_cache_bytes,
        kv_cache_tier,
        global_tensors_tier,
        global_tensors_bytes,
        vram_ring_slots,
        vram_ring_slot_bytes,
        vram_ring_tier,
        moe_cache_budget_bytes: 0,
        moe_cache_tier: None,
        vram_used_bytes: usable_vram.saturating_sub(vram_rem),
        ram_used_bytes: usable_ram.saturating_sub(ram_rem),
        nvme_stream_bytes_per_token,
        layers: placements,
        warnings,
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_moe_model(
    layout: &ModelLayout,
    cfg: &SchedulerConfig,
    usable_vram: u64,
    usable_ram: u64,
    mut vram_rem: u64,
    mut ram_rem: u64,
    kv_ctx: u32,
    kv_cache_bytes: u64,
    kv_cache_tier: MemoryTier,
    global_tensors_tier: MemoryTier,
    global_tensors_bytes: u64,
    mut warnings: Vec<String>,
) -> ExecutionPlan {
    // Phase A: Pin non-expert tensors (Attention, Norms, MoE Routers, Shared Experts) first.
    let mut non_expert_tiers = Vec::with_capacity(layout.layers.len());
    let mut nvme_stream_bytes_per_token = if global_tensors_tier == MemoryTier::NvmeStream {
        global_tensors_bytes
    } else {
        0
    };

    for layer in &layout.layers {
        let tier = if layer.non_expert_bytes <= vram_rem {
            vram_rem = vram_rem.saturating_sub(layer.non_expert_bytes);
            MemoryTier::VramResident
        } else if layer.non_expert_bytes <= ram_rem {
            ram_rem = ram_rem.saturating_sub(layer.non_expert_bytes);
            MemoryTier::RamResident
        } else {
            nvme_stream_bytes_per_token =
                nvme_stream_bytes_per_token.saturating_add(layer.non_expert_bytes);
            MemoryTier::NvmeStream
        };
        non_expert_tiers.push(tier);
    }

    // Phase B: Evaluate if all MoE experts fit in remaining VRAM + RAM, or activate Smart MoE LRU Cache.
    let total_expert_bytes: u64 = layout
        .layers
        .iter()
        .map(|l| l.moe_expert_bytes)
        .fold(0u64, u64::saturating_add);
    let active_ratio = match (layout.arch.expert_used_count, layout.arch.expert_count) {
        (Some(used), Some(total)) if total > 0 => (used as f64 / total as f64).clamp(0.05, 1.0),
        _ => 0.25,
    };

    let all_experts_fit_vram = total_expert_bytes <= vram_rem;
    let all_experts_fit_vram_ram = total_expert_bytes <= vram_rem.saturating_add(ram_rem);

    let mut placements = Vec::with_capacity(layout.layers.len());
    let mut moe_cache_budget_bytes = 0u64;
    let mut moe_cache_tier = None;
    let mut vram_ring_slots = 0usize;
    let mut vram_ring_slot_bytes = 0u64;
    let mut vram_ring_tier = None;

    if all_experts_fit_vram || all_experts_fit_vram_ram {
        for (layer, non_expert_tier) in layout.layers.iter().zip(non_expert_tiers) {
            let expert_tier = if layer.has_moe_experts() {
                if layer.moe_expert_bytes <= vram_rem {
                    vram_rem = vram_rem.saturating_sub(layer.moe_expert_bytes);
                    Some(MemoryTier::VramResident)
                } else {
                    ram_rem = ram_rem.saturating_sub(layer.moe_expert_bytes);
                    Some(MemoryTier::RamResident)
                }
            } else {
                None
            };

            placements.push(LayerPlacement {
                layer_index: layer.layer_index,
                non_expert_tier,
                expert_tier,
                non_expert_bytes: layer.non_expert_bytes,
                moe_expert_bytes: layer.moe_expert_bytes,
                prefetch_span_bytes: layer.contiguous_span_bytes,
            });
        }
    } else {
        // Reserve active-expert staging ring slots in VRAM (for active experts of current + next layer).
        let max_active_expert_bytes = layout
            .layers
            .iter()
            .map(|l| ((l.moe_expert_bytes as f64) * active_ratio).ceil() as u64)
            .max()
            .unwrap_or(0);

        if let Some(fit_vram_u64) = vram_rem.checked_div(max_active_expert_bytes) {
            let desired_slots = cfg.ring_buffer_slots.max(1);
            let fit_vram = fit_vram_u64 as usize;
            if fit_vram >= 1 {
                let slots = fit_vram.min(desired_slots);
                let reserve = max_active_expert_bytes.saturating_mul(slots as u64);
                vram_rem = vram_rem.saturating_sub(reserve);
                vram_ring_slots = slots;
                vram_ring_slot_bytes = max_active_expert_bytes;
                vram_ring_tier = Some(MemoryTier::VramResident);
            }
        }

        // Dedicate remaining VRAM + RAM pool to Smart MoE LRU Cache.
        if vram_rem >= ram_rem && vram_rem > 0 {
            moe_cache_budget_bytes = vram_rem;
            moe_cache_tier = Some(MemoryTier::VramResident);
            vram_rem = 0;
        } else if ram_rem > 0 {
            moe_cache_budget_bytes = ram_rem;
            moe_cache_tier = Some(MemoryTier::RamResident);
            ram_rem = 0;
        } else {
            warnings.push(
                "No remaining VRAM or RAM for MoE expert LRU cache; every active expert will stream directly from NVMe."
                    .to_owned(),
            );
        }

        for (layer, non_expert_tier) in layout.layers.iter().zip(non_expert_tiers) {
            let expert_tier = if layer.has_moe_experts() {
                let est_active = ((layer.moe_expert_bytes as f64) * active_ratio).ceil() as u64;
                nvme_stream_bytes_per_token = nvme_stream_bytes_per_token.saturating_add(est_active);
                Some(MemoryTier::NvmeStream)
            } else {
                None
            };

            placements.push(LayerPlacement {
                layer_index: layer.layer_index,
                non_expert_tier,
                expert_tier,
                non_expert_bytes: layer.non_expert_bytes,
                moe_expert_bytes: layer.moe_expert_bytes,
                prefetch_span_bytes: layer.contiguous_span_bytes,
            });
        }
    }

    let any_streamed_experts = placements
        .iter()
        .any(|p| p.expert_tier == Some(MemoryTier::NvmeStream));
    let any_non_expert_nvme = placements
        .iter()
        .any(|p| p.non_expert_tier == MemoryTier::NvmeStream);
    let any_ram = kv_cache_tier == MemoryTier::RamResident
        || global_tensors_tier == MemoryTier::RamResident
        || placements.iter().any(|p| {
            p.non_expert_tier == MemoryTier::RamResident
                || p.expert_tier == Some(MemoryTier::RamResident)
        });

    let strategy = if any_streamed_experts {
        ExecutionStrategy::MoeSmartCaching
    } else if any_non_expert_nvme {
        ExecutionStrategy::ThreeTierStreaming
    } else if any_ram {
        ExecutionStrategy::HybridVramRam
    } else {
        ExecutionStrategy::FullVram
    };

    ExecutionPlan {
        strategy,
        usable_vram_bytes: usable_vram,
        usable_ram_bytes: usable_ram,
        kv_cache_context_len: kv_ctx,
        kv_cache_budget_bytes: kv_cache_bytes,
        kv_cache_tier,
        global_tensors_tier,
        global_tensors_bytes,
        vram_ring_slots,
        vram_ring_slot_bytes,
        vram_ring_tier,
        moe_cache_budget_bytes,
        moe_cache_tier,
        vram_used_bytes: usable_vram.saturating_sub(vram_rem),
        ram_used_bytes: usable_ram.saturating_sub(ram_rem),
        nvme_stream_bytes_per_token,
        layers: placements,
        warnings,
    }
}
