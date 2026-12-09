//! Async NVMe-to-RAM prefetching, MoE expert slice streaming, zero-churn aligned staging buffers,
//! and OS page-cache hinting (`Phase 3`).

pub mod aligned_buf;
pub mod error;
pub mod moe_profile;
pub mod moe_slice;
pub mod moe_store;
pub mod prefetcher;
pub mod reader;

pub use aligned_buf::{
    AlignedBuffer, CACHE_LINE_ALIGN, PAGE_ALIGN, PoolStats, PooledBuffer, StagingBufferPool,
};
pub use cipanion_core::{LayerOffsetMap, TensorInfo};
pub use error::{Result, StreamError};
pub use moe_profile::{
    HOT_PROFILE_MAGIC, HotExpertProfile, HotExpertRecord, LookaheadExpertPredictor,
};
pub use moe_slice::{
    ExpertLayoutKind, ExpertReadPlan, ExpertTensorSlice, resolve_expert_slices,
};
pub use moe_store::{
    ExpertLoadResult, ExpertPayload, ExpertTensorView, HostRamPinFactory, MoeExpertStore,
    MoeStoreIoStats,
};
pub use prefetcher::{
    LayerPrefetcher, LoadedLayer, PrefetchConfig, PrefetchStatus, StreamTelemetry,
};
pub use reader::{
    AccessPattern, CoalescedSpan, DEFAULT_MAX_COALESCE_GAP_BYTES, DEFAULT_MAX_READ_CHUNK_BYTES,
    DIRECT_IO_SECTOR_ALIGN, GgufFileReader, IoHint, LayerReadFilter, LayerReadPlan, ReadMetrics,
    TensorSlice, build_layer_read_plan,
};

#[cfg(test)]
mod tests {
    use super::*;
    use cipanion_core::{
        GGUF_MAGIC, GgmlType, GgufIndex, LayerTensorRole, MetadataValueType, ModelLayout,
        ParseOptions,
    };
    use cipanion_scheduler::ExpertKey;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    static TEST_FILE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    struct TempFile {
        path: PathBuf,
    }

    impl TempFile {
        fn create(tag: &str, bytes: &[u8]) -> Self {
            let seq = TEST_FILE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "cipanion_p3_{tag}_{}_{}_{}.gguf",
                std::process::id(),
                seq,
                nanos
            ));
            std::fs::write(&path, bytes).unwrap();
            Self { path }
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    struct TestGgufBuilder {
        buf: Vec<u8>,
    }

    impl TestGgufBuilder {
        fn new(tensor_count: u64, kv_count: u64) -> Self {
            let mut buf = Vec::new();
            buf.extend_from_slice(&GGUF_MAGIC);
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&tensor_count.to_le_bytes());
            buf.extend_from_slice(&kv_count.to_le_bytes());
            Self { buf }
        }

        fn push_str(&mut self, s: &str) {
            self.buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            self.buf.extend_from_slice(s.as_bytes());
        }

        fn push_kv_str(&mut self, key: &str, val: &str) {
            self.push_str(key);
            self.buf
                .extend_from_slice(&(MetadataValueType::String as u32).to_le_bytes());
            self.push_str(val);
        }

        fn push_kv_u32(&mut self, key: &str, val: u32) {
            self.push_str(key);
            self.buf
                .extend_from_slice(&(MetadataValueType::U32 as u32).to_le_bytes());
            self.buf.extend_from_slice(&val.to_le_bytes());
        }

        fn push_tensor(&mut self, name: &str, dims: &[u64], dtype: GgmlType, rel_offset: u64) {
            self.push_str(name);
            self.buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                self.buf.extend_from_slice(&d.to_le_bytes());
            }
            self.buf.extend_from_slice(&(dtype as u32).to_le_bytes());
            self.buf.extend_from_slice(&rel_offset.to_le_bytes());
        }

        fn pad_to_alignment(&mut self, alignment: usize) {
            let rem = self.buf.len() % alignment;
            if rem != 0 {
                self.buf.resize(self.buf.len() + (alignment - rem), 0);
            }
        }
    }

    fn build_synthetic_dense_gguf(n_layers: u32) -> (TempFile, Vec<Vec<u8>>) {
        // Each layer has 2 tensors: attn_norm (F32 [64] = 256 B) and attn_q (Q4_0 [32, 32] = 576 B)
        let norm_bytes = GgmlType::F32.tensor_byte_size("norm", &[64]).unwrap();
        let q_bytes = GgmlType::Q4_0.tensor_byte_size("q", &[32, 32]).unwrap();
        let alignment = 64u64;

        let mut b = TestGgufBuilder::new((n_layers as u64) * 2, 3);
        b.push_kv_str("general.architecture", "llama");
        b.push_kv_u32("general.alignment", alignment as u32);
        b.push_kv_u32("llama.block_count", n_layers);

        let mut rel = 0u64;
        let mut layout_offsets = Vec::new();
        for l in 0..n_layers {
            let r_norm = rel;
            rel = (rel + norm_bytes).next_multiple_of(alignment);
            let r_q = rel;
            rel = (rel + q_bytes).next_multiple_of(alignment);
            b.push_tensor(&format!("blk.{l}.attn_norm.weight"), &[64], GgmlType::F32, r_norm);
            b.push_tensor(&format!("blk.{l}.attn_q.weight"), &[32, 32], GgmlType::Q4_0, r_q);
            layout_offsets.push((r_norm, r_q));
        }

        b.pad_to_alignment(alignment as usize);
        let data_start = b.buf.len();
        b.buf.resize(data_start + rel as usize, 0);

        let mut expected_q = Vec::with_capacity(n_layers as usize);
        for (l, &(r_norm, r_q)) in layout_offsets.iter().enumerate() {
            let norm_fill = (0x10u8).wrapping_add(l as u8);
            b.buf[data_start + r_norm as usize..data_start + r_norm as usize + norm_bytes as usize]
                .fill(norm_fill);

            let q_data: Vec<u8> = (0..q_bytes as usize)
                .map(|i| ((l * 31 + i * 7) & 0xFF) as u8)
                .collect();
            b.buf[data_start + r_q as usize..data_start + r_q as usize + q_bytes as usize]
                .copy_from_slice(&q_data);
            expected_q.push(q_data);
        }

        (TempFile::create("dense", &b.buf), expected_q)
    }

    fn build_synthetic_moe_stacked_gguf(n_layers: u32, n_experts: u32) -> TempFile {
        // Per layer: attn_norm (F32 [64]=256 B), ffn_gate_inp (F32 [64, n_experts]),
        // ffn_gate_exps (Q4_0 [32, 16, n_experts]), ffn_down_exps (Q4_0 [32, 16, n_experts]).
        let norm_bytes = GgmlType::F32.tensor_byte_size("norm", &[64]).unwrap();
        let router_bytes = GgmlType::F32
            .tensor_byte_size("router", &[64, n_experts as u64])
            .unwrap();
        let exps_bytes = GgmlType::Q4_0
            .tensor_byte_size("exps", &[32, 16, n_experts as u64])
            .unwrap();
        let single_exp_bytes = (exps_bytes / n_experts as u64) as usize;
        let alignment = 64u64;

        let mut b = TestGgufBuilder::new((n_layers as u64) * 4, 5);
        b.push_kv_str("general.architecture", "mixtral");
        b.push_kv_u32("general.alignment", alignment as u32);
        b.push_kv_u32("mixtral.block_count", n_layers);
        b.push_kv_u32("mixtral.expert_count", n_experts);
        b.push_kv_u32("mixtral.expert_used_count", 2);

        let mut rel = 0u64;
        let mut offsets = Vec::new();
        for l in 0..n_layers {
            let r_norm = rel;
            rel = (rel + norm_bytes).next_multiple_of(alignment);
            let r_router = rel;
            rel = (rel + router_bytes).next_multiple_of(alignment);
            let r_gate = rel;
            rel = (rel + exps_bytes).next_multiple_of(alignment);
            let r_down = rel;
            rel = (rel + exps_bytes).next_multiple_of(alignment);

            b.push_tensor(&format!("blk.{l}.attn_norm.weight"), &[64], GgmlType::F32, r_norm);
            b.push_tensor(
                &format!("blk.{l}.ffn_gate_inp.weight"),
                &[64, n_experts as u64],
                GgmlType::F32,
                r_router,
            );
            b.push_tensor(
                &format!("blk.{l}.ffn_gate_exps.weight"),
                &[32, 16, n_experts as u64],
                GgmlType::Q4_0,
                r_gate,
            );
            b.push_tensor(
                &format!("blk.{l}.ffn_down_exps.weight"),
                &[32, 16, n_experts as u64],
                GgmlType::Q4_0,
                r_down,
            );
            offsets.push((r_gate, r_down));
        }

        b.pad_to_alignment(alignment as usize);
        let data_start = b.buf.len();
        b.buf.resize(data_start + rel as usize, 0);

        // Stamp each (layer, expert) slice with a unique deterministic byte signature.
        for (l, &(r_gate, r_down)) in offsets.iter().enumerate() {
            for e in 0..n_experts as usize {
                let gate_tag = ((l * 16 + e) as u8).wrapping_add(1);
                let down_tag = ((l * 16 + e) as u8).wrapping_add(101);
                let g_off = data_start + r_gate as usize + e * single_exp_bytes;
                let d_off = data_start + r_down as usize + e * single_exp_bytes;
                b.buf[g_off..g_off + single_exp_bytes].fill(gate_tag);
                b.buf[d_off..d_off + single_exp_bytes].fill(down_tag);
            }
        }

        TempFile::create("moe_stacked", &b.buf)
    }

    #[test]
    fn aligned_buffer_respects_64_byte_alignment_and_reuses_pool_slots() {
        let pool = StagingBufferPool::new(2, 4096);
        {
            let b0 = pool.acquire();
            let b1 = pool.acquire();
            assert_eq!(b0.as_ptr() as usize % CACHE_LINE_ALIGN, 0);
            assert_eq!(b1.as_ptr() as usize % CACHE_LINE_ALIGN, 0);
            assert!(pool.try_acquire().is_none());
        }
        // After dropping both handles, pool reuses existing allocations without new heap allocs.
        let b2 = pool.acquire();
        assert_eq!(b2.as_ptr() as usize % CACHE_LINE_ALIGN, 0);
        let stats = pool.stats();
        assert_eq!(stats.heap_allocations, 2);
        assert_eq!(stats.total_acquires, 3);
        assert_eq!(stats.buffer_reuses, 1);
    }

    #[test]
    fn coalesces_adjacent_layer_tensors_and_streams_double_buffered_with_zero_churn() {
        let n_layers = 6u32;
        let (tmp, expected_q) = build_synthetic_dense_gguf(n_layers);
        let index = GgufIndex::from_file(&tmp.path, &ParseOptions::default()).unwrap();
        let layout = ModelLayout::from_gguf(&index);

        let mut prefetcher = LayerPrefetcher::open(
            &tmp.path,
            &index,
            &layout,
            PrefetchConfig {
                ring_slots: 2,
                io_workers: 2,
                ..PrefetchConfig::default()
            },
        )
        .unwrap();

        // Each layer's 2 tensors are 64-byte aligned (< 256 KiB gap), so each layer coalesces to 1 span!
        let plan0 = prefetcher.layer_plan(0).unwrap();
        assert_eq!(plan0.spans.len(), 1);
        assert_eq!(plan0.slices.len(), 2);

        // Kick off layer 0 prefetch before entering the layer loop.
        assert!(matches!(
            prefetcher.prefetch_layer(0).unwrap(),
            PrefetchStatus::Scheduled { .. }
        ));

        for l in 0..n_layers {
            let loaded = prefetcher.take_layer(l).unwrap();

            // Overlap: while computing layer `l`, asynchronously prefetch `l + 1` into the other ring slot.
            if l + 1 < n_layers {
                let status = prefetcher.prefetch_layer(l + 1).unwrap();
                assert!(matches!(status, PrefetchStatus::Scheduled { .. }));
            }

            // Verify byte-exact tensor integrity.
            let norm = loaded.tensor_by_role(LayerTensorRole::AttnNorm).unwrap();
            assert_eq!(norm.len(), 256);
            assert!(norm.iter().all(|&b| b == 0x10u8.wrapping_add(l as u8)));

            let q = loaded.tensor_by_role(LayerTensorRole::AttnQ).unwrap();
            assert_eq!(q, expected_q[l as usize].as_slice());

            // Simulate GPU compute work overlapping with background NVMe read of l + 1.
            thread::sleep(Duration::from_millis(2));

            prefetcher.release_layer(loaded, false).unwrap();
        }

        let telem = prefetcher.telemetry();
        assert_eq!(telem.layers_loaded, n_layers as u64);
        assert_eq!(telem.total_read_syscalls, n_layers as u64);
        assert_eq!(telem.pool_stats.heap_allocations, 2);
        assert!(telem.pool_stats.buffer_reuses >= 4);
    }

    #[test]
    fn resolves_and_caches_stacked_3d_moe_expert_slices_with_strict_lru_budget() {
        let tmp = build_synthetic_moe_stacked_gguf(2, 4);
        let index = Arc::new(GgufIndex::from_file(&tmp.path, &ParseOptions::default()).unwrap());
        let layout = Arc::new(ModelLayout::from_gguf(&index));

        // Each expert has gate + down = 2 * (32*16 / 32 * 18) = 2 * 288 = 576 bytes.
        let plan = resolve_expert_slices(&index, &layout.layers[0], 2, Some(4)).unwrap();
        assert_eq!(plan.slices.len(), 2);
        assert_eq!(plan.total_bytes, 576);
        assert!(plan.slices.iter().all(|s| s.kind == ExpertLayoutKind::Stacked3D));

        // Cache budget = 1200 B -> holds at most 2 experts (2 * 576 = 1152 B <= 1200 B).
        let mut store =
            MoeExpertStore::open(&tmp.path, Arc::clone(&index), Arc::clone(&layout), 1200).unwrap();

        let gate_t0 = index.tensor_index("blk.0.ffn_gate_exps.weight").unwrap();
        let down_t0 = index.tensor_index("blk.0.ffn_down_exps.weight").unwrap();

        // Load (L0, E1) -> miss, verify exact tag bytes (0*16 + 1 + 1 = 2, down = 102).
        {
            let r = store.load_expert(0, 1).unwrap();
            assert!(!r.cache_hit);
            assert!(r.payload.tensor_bytes(gate_t0).unwrap().iter().all(|&b| b == 2));
            assert!(r.payload.tensor_bytes(down_t0).unwrap().iter().all(|&b| b == 102));
        }

        // Load (L0, E3) -> miss, admitted (used = 1152 B).
        {
            let r = store.load_expert(0, 3).unwrap();
            assert!(!r.cache_hit);
            assert!(r.payload.tensor_bytes(gate_t0).unwrap().iter().all(|&b| b == 4));
            assert!(r.payload.tensor_bytes(down_t0).unwrap().iter().all(|&b| b == 104));
        }

        // Re-load (L0, E1) -> cache HIT (zero disk I/O), promotes E1 to MRU.
        {
            let r = store.load_expert(0, 1).unwrap();
            assert!(r.cache_hit);
            assert_eq!(r.io_duration, Duration::ZERO);
        }

        // Load (L1, E0) -> miss, evicts LRU (L0, E3), keeps (L0, E1).
        let gate_t1 = index.tensor_index("blk.1.ffn_gate_exps.weight").unwrap();
        {
            let r = store.load_expert(1, 0).unwrap();
            assert!(!r.cache_hit);
            assert_eq!(r.evicted, vec![ExpertKey::new(0, 3)]);
            assert!(r.payload.tensor_bytes(gate_t1).unwrap().iter().all(|&b| b == 17));
        }

        assert!(store.contains(ExpertKey::new(0, 1)));
        assert!(store.contains(ExpertKey::new(1, 0)));
        assert!(!store.contains(ExpertKey::new(0, 3)));

        let io = store.io_stats();
        assert_eq!(io.disk_reads, 3);
        assert_eq!(io.cache_hits, 1);
        assert_eq!(io.bytes_read_from_disk, 3 * 576);
        assert_eq!(io.bytes_served_from_cache, 576);
    }

    #[test]
    fn resolves_indexed_per_expert_moe_tensors() {
        let single_bytes = GgmlType::Q4_0.tensor_byte_size("e", &[32, 8]).unwrap();
        let alignment = 64u64;
        let mut b = TestGgufBuilder::new(4, 3);
        b.push_kv_str("general.architecture", "mixtral");
        b.push_kv_u32("general.alignment", alignment as u32);
        b.push_kv_u32("mixtral.expert_count", 2);

        let mut rel = 0u64;
        let r0g = rel;
        rel = (rel + single_bytes).next_multiple_of(alignment);
        let r0d = rel;
        rel = (rel + single_bytes).next_multiple_of(alignment);
        let r1g = rel;
        rel = (rel + single_bytes).next_multiple_of(alignment);
        let r1d = rel;
        rel = (rel + single_bytes).next_multiple_of(alignment);

        b.push_tensor("blk.0.ffn_gate.0.weight", &[32, 8], GgmlType::Q4_0, r0g);
        b.push_tensor("blk.0.ffn_down.0.weight", &[32, 8], GgmlType::Q4_0, r0d);
        b.push_tensor("blk.0.ffn_gate.1.weight", &[32, 8], GgmlType::Q4_0, r1g);
        b.push_tensor("blk.0.ffn_down.1.weight", &[32, 8], GgmlType::Q4_0, r1d);

        b.pad_to_alignment(alignment as usize);
        let data_start = b.buf.len();
        b.buf.resize(data_start + rel as usize, 0);
        b.buf[data_start + r1g as usize..data_start + r1g as usize + single_bytes as usize]
            .fill(0x7A);
        b.buf[data_start + r1d as usize..data_start + r1d as usize + single_bytes as usize]
            .fill(0x7B);

        let tmp = TempFile::create("moe_indexed", &b.buf);
        let index = Arc::new(GgufIndex::from_file(&tmp.path, &ParseOptions::default()).unwrap());
        let layout = Arc::new(ModelLayout::from_gguf(&index));

        let plan = resolve_expert_slices(&index, &layout.layers[0], 1, Some(2)).unwrap();
        assert_eq!(plan.slices.len(), 2);
        assert!(plan.slices.iter().all(|s| s.kind == ExpertLayoutKind::Indexed));

        let mut store =
            MoeExpertStore::open(&tmp.path, Arc::clone(&index), Arc::clone(&layout), 4096).unwrap();
        let res = store.load_expert(0, 1).unwrap();
        assert_eq!(res.payload.slices().len(), 2);
        assert!(res.payload.slice_bytes(0).unwrap().iter().all(|&x| x == 0x7A));
        assert!(res.payload.slice_bytes(1).unwrap().iter().all(|&x| x == 0x7B));
    }

    #[test]
    fn non_expert_filter_streams_only_attention_and_router_weights() {
        let tmp = build_synthetic_moe_stacked_gguf(1, 4);
        let index = GgufIndex::from_file(&tmp.path, &ParseOptions::default()).unwrap();
        let layout = ModelLayout::from_gguf(&index);

        let plan = build_layer_read_plan(
            &index,
            &layout.layers[0],
            DEFAULT_MAX_COALESCE_GAP_BYTES,
            LayerReadFilter::NonExpertOnly,
        )
        .unwrap();

        assert_eq!(plan.slices.len(), 2);
        assert!(plan.slices.iter().all(|s| !s.role.is_moe_expert()));
    }

    #[test]
    fn warm_ring_slot_serves_repeat_layer_with_zero_extra_disk_io() {
        let (tmp, expected_q) = build_synthetic_dense_gguf(3);
        let index = GgufIndex::from_file(&tmp.path, &ParseOptions::default()).unwrap();
        let layout = ModelLayout::from_gguf(&index);

        let mut prefetcher = LayerPrefetcher::open(
            &tmp.path,
            &index,
            &layout,
            PrefetchConfig {
                ring_slots: 2,
                io_workers: 1,
                ..PrefetchConfig::default()
            },
        )
        .unwrap();

        // First load of layer 0 reads from disk; release with keep_warm=true.
        let l0 = prefetcher.take_layer(0).unwrap();
        assert!(!l0.warm_hit);
        assert_eq!(
            l0.tensor_by_role(LayerTensorRole::AttnQ).unwrap(),
            expected_q[0].as_slice()
        );
        prefetcher.release_layer(l0, true).unwrap();

        // Second load of layer 0 hits the warm ring slot with zero extra disk I/O!
        let l0_again = prefetcher.take_layer(0).unwrap();
        assert!(l0_again.warm_hit);
        assert_eq!(l0_again.bytes_read, 0);
        assert_eq!(
            l0_again.tensor_by_role(LayerTensorRole::AttnQ).unwrap(),
            expected_q[0].as_slice()
        );
        prefetcher.release_layer(l0_again, true).unwrap();

        let telem = prefetcher.telemetry();
        assert_eq!(telem.layers_loaded, 2);
        assert_eq!(telem.warm_hits, 1);
        assert_eq!(telem.total_read_syscalls, 1);
    }

    #[test]
    fn streams_multi_shard_split_gguf_across_shard_boundaries() {
        let dir = std::env::temp_dir().join(format!(
            "cipanion_p3_split_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let p1 = dir.join("Split70B-00001-of-00002.gguf");
        let p2 = dir.join("Split70B-00002-of-00002.gguf");

        let norm_bytes = GgmlType::F32.tensor_byte_size("norm", &[64]).unwrap();
        let q_bytes = GgmlType::Q4_0.tensor_byte_size("q", &[32, 32]).unwrap();
        let align = 64u64;

        // Shard 1 holds blk.0.attn_norm.weight (0xAA) and blk.0.attn_q.weight (0xBB)
        let mut b1 = TestGgufBuilder::new(2, 3);
        b1.push_kv_str("general.architecture", "llama");
        b1.push_kv_u32("general.alignment", align as u32);
        b1.push_kv_u32("llama.block_count", 2);
        let off_q0 = norm_bytes.next_multiple_of(align);
        b1.push_tensor("blk.0.attn_norm.weight", &[64], GgmlType::F32, 0);
        b1.push_tensor("blk.0.attn_q.weight", &[32, 32], GgmlType::Q4_0, off_q0);
        b1.pad_to_alignment(align as usize);
        let d1 = b1.buf.len();
        b1.buf.resize(d1 + (off_q0 + q_bytes) as usize, 0);
        b1.buf[d1..d1 + norm_bytes as usize].fill(0xAA);
        b1.buf[d1 + off_q0 as usize..d1 + (off_q0 + q_bytes) as usize].fill(0xBB);

        // Shard 2 holds blk.1.attn_norm.weight (0xCC) and blk.1.attn_q.weight (0xDD)
        let mut b2 = TestGgufBuilder::new(2, 1);
        b2.push_kv_u32("general.alignment", align as u32);
        let off_q1 = norm_bytes.next_multiple_of(align);
        b2.push_tensor("blk.1.attn_norm.weight", &[64], GgmlType::F32, 0);
        b2.push_tensor("blk.1.attn_q.weight", &[32, 32], GgmlType::Q4_0, off_q1);
        b2.pad_to_alignment(align as usize);
        let d2 = b2.buf.len();
        b2.buf.resize(d2 + (off_q1 + q_bytes) as usize, 0);
        b2.buf[d2..d2 + norm_bytes as usize].fill(0xCC);
        b2.buf[d2 + off_q1 as usize..d2 + (off_q1 + q_bytes) as usize].fill(0xDD);

        std::fs::write(&p1, &b1.buf).unwrap();
        std::fs::write(&p2, &b2.buf).unwrap();

        let index = GgufIndex::from_file(&p1, &ParseOptions::default()).unwrap();
        let layout = ModelLayout::from_gguf(&index);
        let mut prefetcher = LayerPrefetcher::open(
            &p1,
            &index,
            &layout,
            PrefetchConfig {
                ring_slots: 2,
                io_workers: 2,
                ..PrefetchConfig::default()
            },
        )
        .unwrap();

        let l0 = prefetcher.take_layer(0).unwrap();
        assert!(l0.tensor_by_role(LayerTensorRole::AttnNorm).unwrap().iter().all(|&x| x == 0xAA));
        assert!(l0.tensor_by_role(LayerTensorRole::AttnQ).unwrap().iter().all(|&x| x == 0xBB));
        prefetcher.release_layer(l0, false).unwrap();

        let l1 = prefetcher.take_layer(1).unwrap();
        assert!(l1.tensor_by_role(LayerTensorRole::AttnNorm).unwrap().iter().all(|&x| x == 0xCC));
        assert!(l1.tensor_by_role(LayerTensorRole::AttnQ).unwrap().iter().all(|&x| x == 0xDD));
        prefetcher.release_layer(l1, false).unwrap();

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hybrid_mmap_reader_serves_zero_syscall_exact_slices() {
        let (tmp, _expected) = build_synthetic_dense_gguf(2);
        let index = GgufIndex::from_file(&tmp.path, &ParseOptions::default()).unwrap();
        let layout = ModelLayout::from_gguf(&index);

        let reader = GgufFileReader::open_with_mmap(&tmp.path, AccessPattern::Sequential, true)
            .unwrap();
        assert!(reader.is_mmap_active());

        let t0 = &index.tensors[0];
        let zero_copy = reader.mapped_tensor_slice(t0).expect("mmap slice present");
        let mut read_buf = vec![0u8; t0.byte_size as usize];
        let m = reader.read_tensor(t0, &mut read_buf).unwrap();
        assert_eq!(m.read_syscalls, 0);
        assert_eq!(zero_copy, read_buf.as_slice());

        let mut prefetcher = LayerPrefetcher::open(
            &tmp.path,
            &index,
            &layout,
            PrefetchConfig {
                ring_slots: 2,
                io_workers: 2,
                use_mmap: true,
                evict_os_page_cache: false,
                ..PrefetchConfig::default()
            },
        )
        .unwrap();
        let l0 = prefetcher.take_layer(0).unwrap();
        assert_eq!(l0.read_syscalls, 0);
        assert!(!l0.raw_bytes().is_empty());
        prefetcher.release_layer(l0, true).unwrap();
    }

    #[test]
    fn moe_hot_profile_persistence_and_async_lookahead_prefetch() {
        let tmp = build_synthetic_moe_stacked_gguf(2, 4);
        let index = Arc::new(GgufIndex::from_file(&tmp.path, &ParseOptions::default()).unwrap());
        let layout = Arc::new(ModelLayout::from_gguf(&index));

        // 1. Exercise LookaheadExpertPredictor (cross-layer Markov + temporal locality).
        let mut pred = LookaheadExpertPredictor::new();
        let _ = pred.observe_and_predict(0, &[1, 3], Some(1), 2);
        let _ = pred.observe_and_predict(1, &[2, 0], None, 2);
        let next = pred.observe_and_predict(0, &[1, 3], Some(1), 2);
        assert_eq!(next.len(), 2);
        assert!(next.contains(&ExpertKey::new(1, 2)));
        assert!(next.contains(&ExpertKey::new(1, 0)));

        // 2. Run async 2-stage lookahead prefetch in MoeExpertStore.
        let one_exp_bytes =
            GgmlType::Q4_0.tensor_byte_size("e", &[32, 16]).unwrap() * 2;
        let budget = one_exp_bytes * 6;
        let mut store =
            MoeExpertStore::open(&tmp.path, Arc::clone(&index), Arc::clone(&layout), budget)
                .unwrap();

        // Hint layer 0 routed [0, 2]; worker prefetches expert (0, 2) asynchronously!
        store.hint_layer_routed(0, &[0, 2], Some(1));
        let e0 = store.load_expert(0, 0).unwrap();
        assert!(e0.payload.slice_bytes(0).unwrap().iter().all(|&b| b == 1));
        thread::sleep(Duration::from_millis(30));

        let e2 = store.load_expert(0, 2).unwrap();
        assert!(e2.payload.slice_bytes(0).unwrap().iter().all(|&b| b == 3));
        assert!(
            store.io_stats().prefetch_issued >= 1,
            "expected async prefetch to be issued"
        );
        assert!(
            store.io_stats().prefetch_hits >= 1,
            "expected expert (0, 2) to be served from async prefetch"
        );

        // Simulate hot usage on (0, 0) and (1, 3), export profile, save atomically, and reload.
        for _ in 0..5 {
            let _ = store.load_expert(0, 0).unwrap();
            let _ = store.load_expert(1, 3).unwrap();
        }
        let prof = store.export_hot_profile(42);
        assert_eq!(prof.total_tokens, 42);
        assert!(prof.entries.len() >= 3);

        let prof_path = tmp.path.with_extension("cipanion_hot");
        prof.save_atomic(&prof_path).unwrap();
        let fp = HotExpertProfile::model_fingerprint(&layout);
        let reloaded = HotExpertProfile::load(&prof_path, fp).expect("profile reload");
        assert_eq!(reloaded, prof);
        // Wrong fingerprint must be rejected safely.
        assert!(HotExpertProfile::load(&prof_path, fp ^ 0xdead_beef).is_none());

        // 3. Re-open a cold store and warm+pin from profile — top experts must be pinned in RAM!
        let mut cold_store =
            MoeExpertStore::open(&tmp.path, Arc::clone(&index), Arc::clone(&layout), budget)
                .unwrap();
        let pinned = cold_store.warm_and_pin_from_profile(&reloaded, 0.55);
        assert!(pinned >= 2, "expected at least 2 hot experts pinned from profile, got {pinned}");
        assert!(cold_store.contains(ExpertKey::new(0, 0)));
        assert!(cold_store.contains(ExpertKey::new(1, 3)));
        assert_eq!(cold_store.io_stats().pinned_from_profile, pinned);

        let _ = std::fs::remove_file(&prof_path);
    }

    #[test]
    fn direct_io_reader_handles_unaligned_offsets_and_eof_accurately() {
        let mut raw = vec![0u8; 10_000]; // deliberately non-multiple of 4096 at EOF
        for (i, b) in raw.iter_mut().enumerate() {
            *b = ((i * 31 + 7) & 0xff) as u8;
        }
        let tmp = TempFile::create("direct_io_unaligned", &raw);
        let reader =
            GgufFileReader::open_with_options(&tmp.path, AccessPattern::Random, false, true)
                .expect("open direct io reader");

        // 1. Unaligned mid-file read straddling multiple 4 KiB sectors
        let mut out1 = vec![0u8; 5000];
        reader.read_exact_at(137, &mut out1).unwrap();
        assert_eq!(&out1[..], &raw[137..5137]);

        // 2. Unaligned read touching non-sector-aligned EOF
        let mut out2 = vec![0u8; 1500];
        reader.read_exact_at(8500, &mut out2).unwrap();
        assert_eq!(&out2[..], &raw[8500..10_000]);

        if reader.is_direct_io_active() {
            let (reads, bytes) = reader.direct_io_stats();
            assert!(reads >= 2 && bytes >= 6500, "direct_io stats: reads={reads} bytes={bytes}");
        }
    }

    #[test]
    fn cache_route_predictor_tracks_two_hop_lookahead_and_hit_rate() {
        let mut pred = LookaheadExpertPredictor::new();
        // Warm 1-hop & 2-hop chain across 2 steps: L0=[2,5] -> L1=[4,7] -> L2=[1,3]
        let _ = pred.observe_and_predict_two_hop(0, &[2, 5], Some(1), Some(2), 4);
        let _ = pred.observe_and_predict_two_hop(1, &[4, 7], Some(2), None, 4);
        let _ = pred.observe_and_predict_two_hop(2, &[1, 3], None, None, 4);

        // Next pass: observing L0=[2,5] must predict BOTH L1=[4,7] (1-hop) and L2=[1,3] (2-hop)!
        let preds = pred.observe_and_predict_two_hop(0, &[2, 5], Some(1), Some(2), 4);
        assert!(preds.contains(&ExpertKey::new(1, 4)));
        assert!(preds.contains(&ExpertKey::new(2, 1)));

        // Observing L1=[4,7] verifies the pending prediction and records hits > 0.
        let _ = pred.observe_and_predict_two_hop(1, &[4, 7], Some(2), None, 4);
        let (hits, total) = pred.prediction_stats();
        assert!(hits >= 2 && total >= 2, "expected CACHE_ROUTE hits>=2, got {hits}/{total}");
    }

    #[test]
    fn moe_store_invokes_raii_host_ram_pinner_on_admit_and_eviction() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let tmp = build_synthetic_moe_stacked_gguf(1, 4);
        let index = Arc::new(GgufIndex::from_file(&tmp.path, &ParseOptions::default()).unwrap());
        let layout = Arc::new(ModelLayout::from_gguf(&index));

        // Budget holds 2 experts cleanly so 3rd/4th trigger eviction + Drop of pin guard.
        let e0_bytes = resolve_expert_slices(&index, &layout.layers[0], 0, Some(4))
            .unwrap()
            .total_bytes;
        let mut store =
            MoeExpertStore::open_tiered(&tmp.path, Arc::clone(&index), Arc::clone(&layout), e0_bytes * 2, 0)
                .unwrap()
                .with_prefetch_workers(0);

        let active_pins = Arc::new(AtomicUsize::new(0));
        let total_pins = Arc::new(AtomicUsize::new(0));
        struct PinRec(Arc<AtomicUsize>);
        impl Drop for PinRec {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }
        let act_c = Arc::clone(&active_pins);
        let tot_c = Arc::clone(&total_pins);
        let pinner: HostRamPinFactory = Arc::new(move |ptr, cap| {
            assert!(!ptr.is_null() && cap % PAGE_ALIGN == 0);
            act_c.fetch_add(1, Ordering::SeqCst);
            tot_c.fetch_add(1, Ordering::SeqCst);
            Some(Box::new(PinRec(Arc::clone(&act_c))))
        });
        store.attach_host_ram_pinner(pinner);

        assert!(store.load_expert(0, 0).unwrap().payload.is_host_pinned());
        assert!(store.load_expert(0, 1).unwrap().payload.is_host_pinned());
        assert_eq!(active_pins.load(Ordering::SeqCst), 2);
        assert_eq!(store.io_stats().pinned_host_ram_experts, 2);

        // Loading expert 2 & 3 evicts older experts and drops their pin guards synchronously.
        assert!(store.load_expert(0, 2).unwrap().payload.is_host_pinned());
        assert!(store.load_expert(0, 3).unwrap().payload.is_host_pinned());
        assert_eq!(active_pins.load(Ordering::SeqCst), 2);
        assert_eq!(total_pins.load(Ordering::SeqCst), 4);
        assert_eq!(store.io_stats().pinned_host_ram_experts, 2);

        drop(store);
        assert_eq!(active_pins.load(Ordering::SeqCst), 0, "all RAII host pin guards must unpin on drop");
    }
}
