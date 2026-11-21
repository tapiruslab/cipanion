use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use cipanion_core::{GgufIndex, LayerTensorRole, ModelLayout};
use cipanion_scheduler::{ExpertKey, MoeCacheStats, MoeExpertCache};

use crate::aligned_buf::{AlignedBuffer, CACHE_LINE_ALIGN};
use crate::error::{Result, StreamError};
use crate::moe_slice::{ExpertLayoutKind, resolve_expert_slices};
use crate::reader::{AccessPattern, GgufFileReader, IoHint};

/// Slice metadata for one tensor inside a cached [`ExpertPayload`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertTensorView {
    pub tensor_index: usize,
    pub role: LayerTensorRole,
    pub kind: ExpertLayoutKind,
    pub buf_offset: usize,
    pub byte_len: usize,
}

/// In-memory weights for a single MoE `(layer_index, expert_id)` stored inside [`MoeExpertStore`].
#[derive(Debug)]
pub struct ExpertPayload {
    pub key: ExpertKey,
    exact_bytes: u64,
    buffer: AlignedBuffer,
    slices: Vec<ExpertTensorView>,
}

impl ExpertPayload {
    #[inline]
    pub fn slices(&self) -> &[ExpertTensorView] {
        &self.slices
    }

    /// Exact sum of tensor slice bytes belonging to this expert (excluding inter-slice alignment padding).
    #[inline]
    pub fn exact_bytes(&self) -> u64 {
        self.exact_bytes
    }

    /// Total aligned backing buffer length in bytes.
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.buffer.len()
    }

    /// Returns the raw quantized bytes for a specific tensor index within this expert.
    pub fn tensor_bytes(&self, tensor_index: usize) -> Option<&[u8]> {
        let s = self
            .slices
            .iter()
            .find(|s| s.tensor_index == tensor_index)?;
        let raw = self.buffer.as_slice();
        raw.get(s.buf_offset..s.buf_offset + s.byte_len)
    }

    /// Returns raw bytes for a slice by position (`0..slices.len()`).
    pub fn slice_bytes(&self, idx: usize) -> Option<&[u8]> {
        let s = self.slices.get(idx)?;
        let raw = self.buffer.as_slice();
        raw.get(s.buf_offset..s.buf_offset + s.byte_len)
    }
}

/// Outcome of requesting an expert from [`MoeExpertStore`].
#[derive(Debug)]
pub struct ExpertLoadResult<'a> {
    pub payload: &'a ExpertPayload,
    pub cache_hit: bool,
    pub io_duration: Duration,
    pub evicted: Vec<ExpertKey>,
}

/// I/O and cache-savings telemetry for [`MoeExpertStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MoeStoreIoStats {
    pub disk_reads: u64,
    pub cache_hits: u64,
    pub bytes_read_from_disk: u64,
    pub bytes_served_from_cache: u64,
    pub total_io_duration: Duration,
}

/// Byte-budgeted Smart MoE Expert Store backed by [`MoeExpertCache`] and targeted NVMe slice reads.
///
/// On a cache hit, returns the active expert weights directly from RAM with zero disk I/O.
/// On a cache miss, streams ONLY the selected expert's slices from NVMe, admits the payload into
/// the LRU cache, and frees evicted cold experts so RAM usage stays strictly bounded.
pub struct MoeExpertStore {
    reader: GgufFileReader,
    index: Arc<GgufIndex>,
    layout: Arc<ModelLayout>,
    cache: MoeExpertCache,
    payloads: HashMap<ExpertKey, ExpertPayload>,
    /// Transient slot for an expert that exceeded the unpinned cache capacity.
    bypass_slot: Option<ExpertPayload>,
    evict_os_page_cache: bool,
    io_stats: MoeStoreIoStats,
}

impl MoeExpertStore {
    /// Creates a new MoE expert store bounded to `cache_capacity_bytes` of resident RAM.
    pub fn open<P: AsRef<Path>>(
        path: P,
        index: Arc<GgufIndex>,
        layout: Arc<ModelLayout>,
        cache_capacity_bytes: u64,
    ) -> Result<Self> {
        let reader = GgufFileReader::open(path, AccessPattern::Random)?;
        Ok(Self {
            reader,
            index,
            layout,
            cache: MoeExpertCache::new(cache_capacity_bytes),
            payloads: HashMap::new(),
            bypass_slot: None,
            evict_os_page_cache: true,
            io_stats: MoeStoreIoStats::default(),
        })
    }

    pub fn with_evict_os_page_cache(mut self, enabled: bool) -> Self {
        self.evict_os_page_cache = enabled;
        self
    }

    /// Loads `(layer_index, expert_id)`, serving from RAM on LRU hit or reading only that expert
    /// from NVMe on miss.
    pub fn load_expert(
        &mut self,
        layer_index: u32,
        expert_id: u32,
    ) -> Result<ExpertLoadResult<'_>> {
        let key = ExpertKey::new(layer_index, expert_id);

        if self.cache.get(key).is_some() && self.payloads.contains_key(&key) {
            let payload = &self.payloads[&key];
            self.io_stats.cache_hits = self.io_stats.cache_hits.saturating_add(1);
            self.io_stats.bytes_served_from_cache = self
                .io_stats
                .bytes_served_from_cache
                .saturating_add(payload.exact_bytes());
            return Ok(ExpertLoadResult {
                payload,
                cache_hit: true,
                io_duration: Duration::ZERO,
                evicted: Vec::new(),
            });
        }

        let layer = self
            .layout
            .layers
            .iter()
            .find(|l| l.layer_index == layer_index)
            .ok_or(StreamError::LayerOutOfRange {
                layer_index,
                layer_count: self.layout.layers.len(),
            })?;

        let plan = resolve_expert_slices(
            &self.index,
            layer,
            expert_id,
            self.layout.arch.expert_count,
        )?;

        let mut total_aligned = 0usize;
        let mut views = Vec::with_capacity(plan.slices.len());
        for s in &plan.slices {
            total_aligned = total_aligned.next_multiple_of(CACHE_LINE_ALIGN);
            let len = usize::try_from(s.byte_len)
                .map_err(|_| StreamError::InvalidConfig("expert slice exceeds usize"))?;
            views.push(ExpertTensorView {
                tensor_index: s.tensor_index,
                role: s.role,
                kind: s.kind,
                buf_offset: total_aligned,
                byte_len: len,
            });
            total_aligned = total_aligned.saturating_add(len);
        }

        let mut buffer = AlignedBuffer::with_capacity(total_aligned);
        buffer.resize_len(total_aligned);

        let start = Instant::now();
        {
            let raw = buffer.as_mut_slice();
            for (s, view) in plan.slices.iter().zip(views.iter()) {
                self.reader.read_exact_at_shard(
                    s.shard_index,
                    s.file_offset,
                    &mut raw[view.buf_offset..view.buf_offset + view.byte_len],
                )?;
                if self.evict_os_page_cache {
                    self.reader
                        .advise_shard(s.shard_index, s.file_offset, s.byte_len, IoHint::DontNeed);
                }
            }
        }
        let io_duration = start.elapsed();

        self.io_stats.disk_reads = self.io_stats.disk_reads.saturating_add(1);
        self.io_stats.bytes_read_from_disk = self
            .io_stats
            .bytes_read_from_disk
            .saturating_add(plan.total_bytes);
        self.io_stats.total_io_duration += io_duration;

        let payload = ExpertPayload {
            key,
            exact_bytes: plan.total_bytes,
            buffer,
            slices: views,
        };

        let outcome = self.cache.admit(key, plan.total_bytes);
        for evicted_key in &outcome.evicted {
            self.payloads.remove(evicted_key);
        }

        if outcome.admitted {
            self.bypass_slot = None;
            self.payloads.insert(key, payload);
            let stored = self
                .payloads
                .get(&key)
                .expect("just-inserted expert payload missing");
            Ok(ExpertLoadResult {
                payload: stored,
                cache_hit: false,
                io_duration,
                evicted: outcome.evicted,
            })
        } else {
            // Expert is larger than remaining unpinned cache budget; serve via transient bypass slot.
            self.bypass_slot = Some(payload);
            let stored = self
                .bypass_slot
                .as_ref()
                .expect("just-stored bypass expert missing");
            Ok(ExpertLoadResult {
                payload: stored,
                cache_hit: false,
                io_duration,
                evicted: outcome.evicted,
            })
        }
    }

    pub fn pin_expert(&mut self, key: ExpertKey) -> bool {
        self.cache.pin(key)
    }

    pub fn unpin_expert(&mut self, key: ExpertKey) -> bool {
        self.cache.unpin(key)
    }

    #[inline]
    pub fn contains(&self, key: ExpertKey) -> bool {
        self.payloads.contains_key(&key)
    }

    #[inline]
    pub fn cache_stats(&self) -> MoeCacheStats {
        self.cache.stats()
    }

    #[inline]
    pub fn io_stats(&self) -> MoeStoreIoStats {
        self.io_stats
    }
}
