//! Zero-config hardware auto-profiler, 3-tier memory scheduler, VRAM ring buffer,
//! and Smart MoE LRU cache (`Phase 2`).

pub mod hardware;
pub mod moe_cache;
pub mod planner;
pub mod ring_buffer;

pub use cipanion_core::ModelLayout;
pub use hardware::{GpuInfo, GpuVendor, HardwareProfile};
pub use moe_cache::{
    AdmitOutcome, ExpertCacheEntry, ExpertKey, ExpertTier, MoeCacheStats, MoeExpertCache,
};
pub use planner::{
    ExecutionPlan, ExecutionStrategy, LayerPlacement, MemoryTier, SchedulerConfig,
    estimate_kv_cache_bytes, estimate_kv_cache_bytes_bits, plan_execution,
};
pub use ring_buffer::{
    PrefetchTicket, RingBufferError, RingBufferStats, RingSlot, SlotState, VramRingBuffer,
};

#[cfg(test)]
mod tests {
    use super::*;
    use cipanion_core::{LayerOffsetMap, ModelArchMeta};

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;

    fn synthetic_dense_layout(n_layers: u32, layer_mib: u64, global_mib: u64) -> ModelLayout {
        let mut layers = Vec::with_capacity(n_layers as usize);
        let layer_bytes = layer_mib * MIB;
        for i in 0..n_layers {
            let start = global_mib * MIB + (i as u64) * layer_bytes;
            layers.push(LayerOffsetMap {
                layer_index: i,
                tensors: Vec::new(),
                min_abs_offset: start,
                max_end_offset: start + layer_bytes,
                exact_bytes: layer_bytes,
                contiguous_span_bytes: layer_bytes,
                non_expert_bytes: layer_bytes,
                moe_expert_bytes: 0,
            });
        }
        ModelLayout {
            arch: ModelArchMeta {
                architecture: "llama".to_owned(),
                model_name: Some("Synthetic-Dense".to_owned()),
                block_count: Some(n_layers),
                context_length: Some(8192),
                embedding_length: Some(4096),
                head_count: Some(32),
                head_count_kv: Some(8),
                feed_forward_length: Some(14336),
                expert_count: None,
                expert_used_count: None,
                rope_freq_base: Some(500_000.0),
                rms_norm_eps: Some(1e-5),
                ..ModelArchMeta::default()
            },
            global_tensor_indices: Vec::new(),
            layers,
            total_weight_bytes: global_mib * MIB + (n_layers as u64) * layer_bytes,
            oversized_global_streaming_bytes: 0,
            max_layer_bytes: layer_bytes,
            avg_layer_bytes: layer_bytes,
        }
    }

    fn synthetic_moe_layout(
        n_layers: u32,
        non_expert_mib: u64,
        expert_mib: u64,
        global_mib: u64,
    ) -> ModelLayout {
        let mut layers = Vec::with_capacity(n_layers as usize);
        let ne_bytes = non_expert_mib * MIB;
        let ex_bytes = expert_mib * MIB;
        let layer_bytes = ne_bytes + ex_bytes;
        for i in 0..n_layers {
            let start = global_mib * MIB + (i as u64) * layer_bytes;
            layers.push(LayerOffsetMap {
                layer_index: i,
                tensors: Vec::new(),
                min_abs_offset: start,
                max_end_offset: start + layer_bytes,
                exact_bytes: layer_bytes,
                contiguous_span_bytes: layer_bytes,
                non_expert_bytes: ne_bytes,
                moe_expert_bytes: ex_bytes,
            });
        }
        ModelLayout {
            arch: ModelArchMeta {
                architecture: "mixtral".to_owned(),
                model_name: Some("Synthetic-MoE-8x7B".to_owned()),
                block_count: Some(n_layers),
                context_length: Some(32768),
                embedding_length: Some(4096),
                head_count: Some(32),
                head_count_kv: Some(8),
                feed_forward_length: Some(14336),
                expert_count: Some(8),
                expert_used_count: Some(2),
                rope_freq_base: Some(1_000_000.0),
                rms_norm_eps: Some(1e-5),
                ..ModelArchMeta::default()
            },
            global_tensor_indices: Vec::new(),
            layers,
            total_weight_bytes: global_mib * MIB + (n_layers as u64) * layer_bytes,
            oversized_global_streaming_bytes: 0,
            max_layer_bytes: layer_bytes,
            avg_layer_bytes: layer_bytes,
        }
    }

    fn gpu(name: &str, vram_gib: u64) -> GpuInfo {
        GpuInfo {
            name: name.to_owned(),
            vendor: GpuVendor::from_name(name),
            vram_total_bytes: vram_gib * GIB,
            vram_free_bytes: vram_gib * GIB,
            unified_memory: false,
        }
    }

    #[test]
    fn plans_full_vram_when_model_and_kv_fit() {
        // ~4.5 GiB model on a 12 GiB RTX GPU.
        let layout = synthetic_dense_layout(32, 130, 300);
        let hw = HardwareProfile::custom(16, 32 * GIB, 24 * GIB, vec![gpu("NVIDIA RTX 4070", 12)]);
        let plan = plan_execution(&layout, &hw, &SchedulerConfig::default());

        assert_eq!(plan.strategy, ExecutionStrategy::FullVram);
        assert_eq!(plan.kv_cache_tier, MemoryTier::VramResident);
        assert_eq!(plan.global_tensors_tier, MemoryTier::VramResident);
        assert_eq!(plan.layer_tier_counts(), (32, 0, 0));
        assert_eq!(plan.nvme_stream_bytes_per_token, 0);
        assert_eq!(plan.vram_ring_slots, 0);
    }

    #[test]
    fn plans_hybrid_vram_ram_without_nvme_streaming() {
        // ~12.5 GiB model on 6 GiB VRAM + 32 GiB RAM.
        let layout = synthetic_dense_layout(40, 300, 512);
        let hw = HardwareProfile::custom(12, 32 * GIB, 24 * GIB, vec![gpu("NVIDIA RTX 3060", 6)]);
        let plan = plan_execution(&layout, &hw, &SchedulerConfig::default());

        assert_eq!(plan.strategy, ExecutionStrategy::HybridVramRam);
        let (vram, ram, nvme) = plan.layer_tier_counts();
        assert!(vram > 0);
        assert!(ram > 0);
        assert_eq!(nvme, 0);
        assert_eq!(plan.nvme_stream_bytes_per_token, 0);
    }

    #[test]
    fn plans_three_tier_nvme_streaming_with_double_buffered_vram_ring() {
        // 70B-class Q4 model (~40 GiB: 80 layers * 500 MiB) on consumer laptop (4 GiB VRAM + 16 GiB RAM).
        let layout = synthetic_dense_layout(80, 500, 600);
        let hw = HardwareProfile::custom(8, 16 * GIB, 10 * GIB, vec![gpu("NVIDIA RTX 3050", 4)]);
        let plan = plan_execution(&layout, &hw, &SchedulerConfig::default());

        assert_eq!(plan.strategy, ExecutionStrategy::ThreeTierStreaming);
        assert_eq!(plan.vram_ring_slots, 2);
        assert_eq!(plan.vram_ring_slot_bytes, 500 * MIB);
        assert_eq!(plan.vram_ring_tier, Some(MemoryTier::VramResident));

        let (vram, ram, nvme) = plan.layer_tier_counts();
        assert!(vram + ram > 0, "hot prefix layers should stay resident");
        assert!(nvme > 0, "tail layers should stream from NVMe");
        assert!(plan.nvme_stream_bytes_per_token > 0);
    }

    #[test]
    fn plans_moe_smart_caching_pinning_attention_and_streaming_experts() {
        // Mixtral-class MoE: 32 layers, 40 MiB non-expert (total 1.25 GiB) + 800 MiB experts (total 25 GiB)
        // Running on 6 GiB VRAM + 16 GiB RAM.
        let layout = synthetic_moe_layout(32, 40, 800, 400);
        let hw = HardwareProfile::custom(12, 16 * GIB, 12 * GIB, vec![gpu("NVIDIA RTX 4060", 6)]);
        let plan = plan_execution(&layout, &hw, &SchedulerConfig::default());

        assert_eq!(plan.strategy, ExecutionStrategy::MoeSmartCaching);
        // All 32 layers' Attention/Norms/Routers fit inside VRAM and stay pinned.
        assert_eq!(plan.layer_tier_counts(), (32, 0, 0));
        assert_eq!(plan.moe_streamed_layer_count(), 32);
        assert!(plan.moe_cache_budget_bytes > 0);
        assert!(plan.moe_cache_tier.is_some());
        assert_eq!(plan.vram_ring_slots, 2);
        assert_eq!(plan.vram_ring_slot_bytes, 200 * MIB); // 2/8 active experts = 25% of 800 MiB
    }

    #[test]
    fn vram_ring_buffer_double_buffer_overlap_and_lru_eviction() {
        let mut ring = VramRingBuffer::new(2, 512 * MIB);

        // Prefetch L0 -> slot 0, mark ready, enter compute.
        let t0 = ring.begin_prefetch(0, 400 * MIB).unwrap();
        let PrefetchTicket::Allocated {
            slot_id: s0,
            evicted_layer: None,
        } = t0
        else {
            panic!("expected Allocated for L0");
        };
        ring.mark_ready(s0).unwrap();
        assert_eq!(ring.acquire_for_compute(0).unwrap(), s0);

        // While L0 is InCompute in slot 0, prefetch L1 into slot 1.
        let t1 = ring.begin_prefetch(1, 400 * MIB).unwrap();
        let PrefetchTicket::Allocated {
            slot_id: s1,
            evicted_layer: None,
        } = t1
        else {
            panic!("expected Allocated for L1");
        };
        assert_ne!(s0, s1);

        // Both slots busy (InCompute + Prefetching) -> L2 must return NoAvailableSlot.
        assert_eq!(
            ring.begin_prefetch(2, 400 * MIB).unwrap_err(),
            RingBufferError::NoAvailableSlot
        );

        // L1 finishes prefetching, L0 finishes compute (kept warm as Ready), L1 enters compute.
        ring.mark_ready(s1).unwrap();
        ring.release_compute(s0, true).unwrap();
        assert_eq!(ring.acquire_for_compute(1).unwrap(), s1);

        // Now L2 evicts Ready slot s0 (L0) without disturbing InCompute slot s1 (L1).
        let t2 = ring.begin_prefetch(2, 400 * MIB).unwrap();
        assert_eq!(
            t2,
            PrefetchTicket::Allocated {
                slot_id: s0,
                evicted_layer: Some(0)
            }
        );

        let stats = ring.stats();
        assert_eq!(stats.misses, 3);
        assert_eq!(stats.evictions, 1);
        assert_eq!(stats.active_compute_slots, 1);
        assert_eq!(stats.active_prefetch_slots, 1);
    }

    #[test]
    fn moe_expert_cache_enforces_budget_lru_eviction_and_pinning() {
        // Budget = 250 MiB; each expert = 100 MiB (fits 2 experts max).
        let mut cache = MoeExpertCache::new(250 * MIB);

        let k0 = ExpertKey::new(0, 1);
        let k1 = ExpertKey::new(0, 2);
        let k2 = ExpertKey::new(1, 3);

        assert!(cache.admit(k0, 100 * MIB).admitted);
        assert!(cache.admit(k1, 100 * MIB).admitted);
        assert_eq!(cache.used_bytes(), 200 * MIB);

        // Touch k0 so k1 becomes LRU.
        assert!(cache.get(k0).is_some());

        // Pin k1 so LRU eviction skips k1 and evicts k0 instead!
        assert!(cache.pin(k1));
        let outcome = cache.admit(k2, 100 * MIB);
        assert!(outcome.admitted);
        assert_eq!(outcome.evicted, vec![k0]);
        assert!(cache.contains(k1));
        assert!(cache.contains(k2));
        assert!(!cache.contains(k0));

        // Miss on k0 updates hit rate telemetry.
        assert!(cache.get(k0).is_none());
        let stats = cache.stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.evictions, 1);
        assert!((stats.hit_rate() - 0.5).abs() < f64::EPSILON);

        // Reject oversized admission that exceeds unpinned capacity.
        let too_big = cache.admit(ExpertKey::new(2, 0), 200 * MIB);
        assert!(!too_big.admitted);
        assert!(too_big.evicted.is_empty());
    }
}
