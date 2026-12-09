use std::any::Any;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use cipanion_core::{GgufIndex, LayerTensorRole, ModelLayout};
use cipanion_scheduler::{ExpertKey, MoeCacheStats, MoeExpertCache};

use crate::aligned_buf::{AlignedBuffer, CACHE_LINE_ALIGN, PAGE_ALIGN};
use crate::error::{Result, StreamError};
use crate::moe_profile::{HotExpertProfile, LookaheadExpertPredictor};
use crate::moe_slice::{ExpertLayoutKind, resolve_expert_slices};
use crate::reader::{AccessPattern, GgufFileReader, IoHint};

/// Maximum completed prefetched payloads buffered before workers pause to avoid RAM bloat.
const MAX_PREFETCH_COMPLETED: usize = 32;
/// Maximum pending prefetch requests queued ahead of workers.
const MAX_PREFETCH_QUEUE: usize = 32;

/// Callback registering a 4 KiB page-aligned host expert buffer for zero-copy CUDA PCIe DMA,
/// returning a RAII guard dropped strictly before the backing `AlignedBuffer` is freed.
pub type HostRamPinFactory =
    Arc<dyn Fn(*const u8, usize) -> Option<Box<dyn Any + Send + Sync>> + Send + Sync>;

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
    // IMPORTANT: `pin_guard` MUST be declared before `buffer` so `cuMemHostUnregister` runs before `dealloc`.
    pin_guard: Option<Box<dyn Any + Send + Sync>>,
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

    /// Returns `(ptr, page_aligned_capacity)` of the backing host buffer for pinned DMA registration.
    #[inline]
    pub fn raw_buffer_ptr_cap(&self) -> (*const u8, usize) {
        (self.buffer.as_ptr(), self.buffer.capacity())
    }

    /// Returns `true` when this payload's host memory is page-locked for zero-copy GPU DMA.
    #[inline]
    pub fn is_host_pinned(&self) -> bool {
        self.pin_guard.is_some()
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

/// I/O, async lookahead prefetch, and profile-pinning telemetry for [`MoeExpertStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MoeStoreIoStats {
    pub disk_reads: u64,
    pub cache_hits: u64,
    pub bytes_read_from_disk: u64,
    pub bytes_served_from_cache: u64,
    pub total_io_duration: Duration,
    /// Number of async lookahead expert prefetch jobs enqueued on background NVMe workers.
    pub prefetch_issued: u64,
    /// Number of `load_expert` requests served directly from a completed async prefetch.
    pub prefetch_hits: u64,
    /// Bytes whose NVMe read stall was overlapped behind GPU/CPU compute via async prefetch.
    pub prefetch_bytes_saved: u64,
    /// Number of hot experts pre-warmed and pinned from a persistent `CIPHOT01` usage profile.
    pub pinned_from_profile: usize,
    /// `true` when raw unbuffered NVMe Direct I/O (`FILE_FLAG_NO_BUFFERING` / `O_DIRECT`) is active.
    pub direct_io_active: bool,
    /// Number of NVMe Direct I/O read syscalls completed.
    pub direct_io_reads: u64,
    /// Bytes read through raw unbuffered NVMe Direct I/O.
    pub direct_io_bytes: u64,
    /// Resident cold/warm experts page-locked in DDR5 RAM (`cuMemHostRegister`) for zero-copy DMA.
    pub pinned_host_ram_experts: usize,
    /// Total bytes page-locked in DDR5 RAM for zero-copy GPU DMA.
    pub pinned_host_ram_bytes: usize,
    /// `CACHE_ROUTE` verified lookahead routing predictions evaluated.
    pub route_predictions_total: u64,
    /// `CACHE_ROUTE` lookahead predictions that accurately matched runtime routing.
    pub route_predictions_hit: u64,
}

/// Shared state coordinating background async MoE expert prefetch worker threads.
struct PrefetchShared {
    queue: VecDeque<ExpertKey>,
    in_flight: HashSet<ExpertKey>,
    completed: HashMap<ExpertKey, (ExpertPayload, Duration)>,
    evict_os_page_cache: bool,
    shutdown: bool,
}

struct MoePrefetchPool {
    shared: Arc<(Mutex<PrefetchShared>, Condvar)>,
    workers: Vec<JoinHandle<()>>,
}

impl MoePrefetchPool {
    fn spawn(
        path: &Path,
        index: Arc<GgufIndex>,
        layout: Arc<ModelLayout>,
        num_workers: usize,
        evict_os_page_cache: bool,
        enable_direct_io: bool,
    ) -> Option<Self> {
        if num_workers == 0 {
            return None;
        }
        let shared = Arc::new((
            Mutex::new(PrefetchShared {
                queue: VecDeque::with_capacity(MAX_PREFETCH_QUEUE),
                in_flight: HashSet::new(),
                completed: HashMap::new(),
                evict_os_page_cache,
                shutdown: false,
            }),
            Condvar::new(),
        ));

        let mut workers = Vec::with_capacity(num_workers);
        for w_idx in 0..num_workers {
            let Ok(reader) =
                GgufFileReader::open_with_options(path, AccessPattern::Random, false, enable_direct_io)
            else {
                continue;
            };
            let shared_c = Arc::clone(&shared);
            let index_c = Arc::clone(&index);
            let layout_c = Arc::clone(&layout);
            let builder = thread::Builder::new().name(format!("cipanion-moe-io-{w_idx}"));
            let handle = builder.spawn(move || {
                Self::worker_loop(reader, index_c, layout_c, shared_c);
            });
            if let Ok(h) = handle {
                workers.push(h);
            }
        }

        if workers.is_empty() {
            return None;
        }
        Some(Self { shared, workers })
    }

    fn worker_loop(
        reader: GgufFileReader,
        index: Arc<GgufIndex>,
        layout: Arc<ModelLayout>,
        shared: Arc<(Mutex<PrefetchShared>, Condvar)>,
    ) {
        let (lock, cv) = &*shared;
        loop {
            let (key, evict_page_cache) = {
                let mut guard = match lock.lock() {
                    Ok(g) => g,
                    Err(_) => return,
                };
                loop {
                    if guard.shutdown {
                        return;
                    }
                    if guard.completed.len() < MAX_PREFETCH_COMPLETED
                        && let Some(k) = guard.queue.pop_front()
                    {
                        guard.in_flight.insert(k);
                        break (k, guard.evict_os_page_cache);
                    }
                    guard = match cv.wait(guard) {
                        Ok(g) => g,
                        Err(_) => return,
                    };
                }
            };

            let read_res = read_expert_payload(
                &reader,
                &index,
                &layout,
                key.layer_index,
                key.expert_id,
                evict_page_cache,
            );

            let mut guard = match lock.lock() {
                Ok(g) => g,
                Err(_) => return,
            };
            guard.in_flight.remove(&key);
            if let Ok((payload, io_dur)) = read_res
                && !guard.shutdown
            {
                guard.completed.insert(key, (payload, io_dur));
            }
            cv.notify_all();
        }
    }

    fn set_evict_os_page_cache(&self, enabled: bool) {
        if let Ok(mut guard) = self.shared.0.lock() {
            guard.evict_os_page_cache = enabled;
        }
    }

    /// Enqueues `key` if not already queued, in-flight, or completed. Returns `true` if queued.
    fn enqueue(&self, key: ExpertKey) -> bool {
        let (lock, cv) = &*self.shared;
        let Ok(mut guard) = lock.lock() else {
            return false;
        };
        if guard.shutdown
            || guard.queue.len() >= MAX_PREFETCH_QUEUE
            || guard.in_flight.contains(&key)
            || guard.completed.contains_key(&key)
            || guard.queue.contains(&key)
        {
            return false;
        }
        guard.queue.push_back(key);
        cv.notify_one();
        true
    }

    /// Drains all completed async prefetched payloads without blocking.
    fn drain_completed(&self) -> Vec<(ExpertKey, ExpertPayload, Duration)> {
        let (lock, cv) = &*self.shared;
        let Ok(mut guard) = lock.lock() else {
            return Vec::new();
        };
        if guard.completed.is_empty() {
            return Vec::new();
        }
        let drained: Vec<_> = guard
            .completed
            .drain()
            .map(|(k, (p, d))| (k, p, d))
            .collect();
        cv.notify_all();
        drained
    }

    /// If `key` is already completed or currently in-flight on a worker thread, waits for its
    /// completion and returns `(payload, io_duration)`. Returns `None` if not tracked.
    fn take_or_wait_in_flight(&self, key: ExpertKey) -> Option<(ExpertPayload, Duration)> {
        let (lock, cv) = &*self.shared;
        let mut guard = lock.lock().ok()?;
        loop {
            if let Some(done) = guard.completed.remove(&key) {
                cv.notify_all();
                return Some(done);
            }
            if !guard.in_flight.contains(&key) {
                // If still sitting unstarted in the queue, remove it so the caller reads it directly
                // without duplicating disk I/O later.
                if let Some(pos) = guard.queue.iter().position(|&k| k == key) {
                    guard.queue.remove(pos);
                }
                return None;
            }
            guard = cv.wait(guard).ok()?;
        }
    }
}

impl Drop for MoePrefetchPool {
    fn drop(&mut self) {
        let (lock, cv) = &*self.shared;
        if let Ok(mut guard) = lock.lock() {
            guard.shutdown = true;
            guard.queue.clear();
            guard.completed.clear();
            cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Reads all tensor slices belonging to `(layer_index, expert_id)` from `reader` into an aligned
/// [`ExpertPayload`].
fn read_expert_payload(
    reader: &GgufFileReader,
    index: &GgufIndex,
    layout: &ModelLayout,
    layer_index: u32,
    expert_id: u32,
    evict_os_page_cache: bool,
) -> Result<(ExpertPayload, Duration)> {
    let layer = layout
        .layers
        .iter()
        .find(|l| l.layer_index == layer_index)
        .ok_or(StreamError::LayerOutOfRange {
            layer_index,
            layer_count: layout.layers.len(),
        })?;

    let plan = resolve_expert_slices(index, layer, expert_id, layout.arch.expert_count)?;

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

    let page_aligned_cap = total_aligned.max(1).next_multiple_of(PAGE_ALIGN);
    let mut buffer = AlignedBuffer::with_capacity_aligned(page_aligned_cap, PAGE_ALIGN);
    buffer.resize_len(total_aligned);

    let start = Instant::now();
    {
        let raw = buffer.as_mut_slice();
        for (s, view) in plan.slices.iter().zip(views.iter()) {
            reader.read_exact_at_shard(
                s.shard_index,
                s.file_offset,
                &mut raw[view.buf_offset..view.buf_offset + view.byte_len],
            )?;
            if evict_os_page_cache && !reader.is_direct_io_active() {
                reader.advise_shard(s.shard_index, s.file_offset, s.byte_len, IoHint::DontNeed);
            }
        }
    }
    let io_duration = start.elapsed();

    let payload = ExpertPayload {
        key: ExpertKey::new(layer_index, expert_id),
        exact_bytes: plan.total_bytes,
        pin_guard: None,
        buffer,
        slices: views,
    };
    Ok((payload, io_duration))
}

/// Byte-budgeted Smart MoE Expert Store backed by [`MoeExpertCache`], targeted NVMe slice reads,
/// persistent `CIPHOT01` hot-expert profiles, and an async 2-stage lookahead prefetch worker pool.
///
/// - **Cache hit:** returns active expert weights directly from RAM with zero disk I/O.
/// - **Async Lookahead Prefetch:** overlaps NVMe reads for remaining same-layer experts (`e1..ek`)
///   and predicted next-layer experts behind GPU/CPU matmul compute.
/// - **Hot-Expert Auto-Pinning:** pre-warms and pins frequently-used experts across sessions via
///   [`HotExpertProfile`].
pub struct MoeExpertStore {
    model_path: PathBuf,
    reader: GgufFileReader,
    index: Arc<GgufIndex>,
    layout: Arc<ModelLayout>,
    cache: MoeExpertCache,
    payloads: HashMap<ExpertKey, ExpertPayload>,
    /// Tracks keys admitted from background async prefetch so first real consumption records a
    /// `prefetch_hit` in telemetry.
    prefetched_unconsumed: HashSet<ExpertKey>,
    /// Cumulative activation count per `(layer_index, expert_id)` across the full session
    /// (seeded from any loaded [`HotExpertProfile`] and preserved across LRU evictions).
    usage_counts: HashMap<ExpertKey, u64>,
    /// Online cross-layer Markov + temporal router predictor for next-layer expert lookahead.
    predictor: LookaheadExpertPredictor,
    /// Optional background NVMe prefetch worker pool.
    prefetch_pool: Option<MoePrefetchPool>,
    /// Transient slot for an expert that exceeded the unpinned cache capacity.
    bypass_slot: Option<ExpertPayload>,
    /// Optional host-RAM pinning callback registering resident cold/warm experts for zero-copy DMA.
    host_ram_pinner: Option<HostRamPinFactory>,
    evict_os_page_cache: bool,
    enable_direct_io: bool,
    prefetch_workers: usize,
    io_stats: MoeStoreIoStats,
}

impl MoeExpertStore {
    /// Creates a new MoE expert store bounded to `cache_capacity_bytes` of resident RAM,
    /// with 2 background async lookahead NVMe prefetch workers enabled by default.
    pub fn open<P: AsRef<Path>>(
        path: P,
        index: Arc<GgufIndex>,
        layout: Arc<ModelLayout>,
        cache_capacity_bytes: u64,
    ) -> Result<Self> {
        Self::open_tiered(path, index, layout, cache_capacity_bytes, 0)
    }

    /// Creates a 3-tier MoE expert store bounded to `ram_budget_bytes` of RAM and
    /// `vram_budget_bytes` of hot VRAM residency, backed by NVMe streaming.
    pub fn open_tiered<P: AsRef<Path>>(
        path: P,
        index: Arc<GgufIndex>,
        layout: Arc<ModelLayout>,
        ram_budget_bytes: u64,
        vram_budget_bytes: u64,
    ) -> Result<Self> {
        let model_path = path.as_ref().to_path_buf();
        let enable_direct_io = match std::env::var("CIPANION_DIRECT_IO") {
            Ok(v) if matches!(v.trim(), "1" | "true" | "yes") => true,
            Ok(v) if matches!(v.trim(), "0" | "false" | "no") => false,
            _ => layout.total_weight_bytes > ram_budget_bytes,
        };
        let reader = GgufFileReader::open_with_options(
            &model_path,
            AccessPattern::Random,
            false,
            enable_direct_io,
        )?;
        let direct_active = reader.is_direct_io_active();
        let prefetch_workers = 2usize;
        let prefetch_pool = MoePrefetchPool::spawn(
            &model_path,
            Arc::clone(&index),
            Arc::clone(&layout),
            prefetch_workers,
            true,
            enable_direct_io,
        );
        let io_stats = MoeStoreIoStats {
            direct_io_active: direct_active,
            ..MoeStoreIoStats::default()
        };
        Ok(Self {
            model_path,
            reader,
            index,
            layout,
            cache: MoeExpertCache::with_vram_budget(ram_budget_bytes, vram_budget_bytes),
            payloads: HashMap::new(),
            prefetched_unconsumed: HashSet::new(),
            usage_counts: HashMap::new(),
            predictor: LookaheadExpertPredictor::new(),
            prefetch_pool,
            bypass_slot: None,
            host_ram_pinner: None,
            evict_os_page_cache: true,
            enable_direct_io,
            prefetch_workers,
            io_stats,
        })
    }

    /// Explicitly toggles raw unbuffered NVMe Direct I/O (`FILE_FLAG_NO_BUFFERING` / `O_DIRECT`).
    pub fn with_direct_io(mut self, enabled: bool) -> Result<Self> {
        self.enable_direct_io = enabled;
        self.reader = GgufFileReader::open_with_options(
            &self.model_path,
            AccessPattern::Random,
            false,
            enabled,
        )?;
        self.io_stats.direct_io_active = self.reader.is_direct_io_active();
        self.prefetch_pool = MoePrefetchPool::spawn(
            &self.model_path,
            Arc::clone(&self.index),
            Arc::clone(&self.layout),
            self.prefetch_workers,
            self.evict_os_page_cache,
            enabled,
        );
        Ok(self)
    }

    /// Attaches a zero-copy host-RAM pinner (e.g. CUDA `cuMemHostRegister`) and pins existing
    /// resident experts immediately so async PCIe DMA bypasses staging copies.
    pub fn attach_host_ram_pinner(&mut self, pinner: HostRamPinFactory) {
        self.host_ram_pinner = Some(Arc::clone(&pinner));
        let mut pinned_experts = 0usize;
        let mut pinned_bytes = 0usize;
        for payload in self.payloads.values_mut() {
            if payload.pin_guard.is_none() {
                let (ptr, cap) = payload.raw_buffer_ptr_cap();
                if let Some(g) = pinner(ptr, cap) {
                    payload.pin_guard = Some(g);
                }
            }
            if payload.pin_guard.is_some() {
                pinned_experts += 1;
                pinned_bytes = pinned_bytes.saturating_add(payload.raw_buffer_ptr_cap().1);
            }
        }
        self.io_stats.pinned_host_ram_experts = pinned_experts;
        self.io_stats.pinned_host_ram_bytes = pinned_bytes;
    }

    fn try_pin_payload(&mut self, payload: &mut ExpertPayload) {
        if payload.pin_guard.is_none()
            && let Some(ref pinner) = self.host_ram_pinner
        {
            let (ptr, cap) = payload.raw_buffer_ptr_cap();
            if let Some(g) = pinner(ptr, cap) {
                payload.pin_guard = Some(g);
                self.io_stats.pinned_host_ram_experts =
                    self.io_stats.pinned_host_ram_experts.saturating_add(1);
                self.io_stats.pinned_host_ram_bytes =
                    self.io_stats.pinned_host_ram_bytes.saturating_add(cap);
            }
        }
    }

    fn remove_evicted_payloads(&mut self, evicted: &[ExpertKey]) {
        for evicted_key in evicted {
            if let Some(old) = self.payloads.remove(evicted_key) {
                if old.is_host_pinned() {
                    self.io_stats.pinned_host_ram_experts =
                        self.io_stats.pinned_host_ram_experts.saturating_sub(1);
                    self.io_stats.pinned_host_ram_bytes = self
                        .io_stats
                        .pinned_host_ram_bytes
                        .saturating_sub(old.raw_buffer_ptr_cap().1);
                }
            }
            self.prefetched_unconsumed.remove(evicted_key);
        }
    }

    pub fn with_evict_os_page_cache(mut self, enabled: bool) -> Self {
        self.evict_os_page_cache = enabled;
        if let Some(ref pool) = self.prefetch_pool {
            pool.set_evict_os_page_cache(enabled);
        }
        self
    }

    /// Reconfigures the number of background async MoE prefetch worker threads (`0` disables async prefetch).
    pub fn with_prefetch_workers(mut self, num_workers: usize) -> Self {
        self.prefetch_workers = num_workers;
        self.prefetch_pool = MoePrefetchPool::spawn(
            &self.model_path,
            Arc::clone(&self.index),
            Arc::clone(&self.layout),
            num_workers,
            self.evict_os_page_cache,
            self.enable_direct_io,
        );
        self
    }

    /// Advises the async lookahead pool immediately after a MoE layer routes `selected_ids`.
    pub fn hint_layer_routed(
        &mut self,
        layer_index: u32,
        selected_ids: &[u32],
        next_layer_index: Option<u32>,
    ) {
        self.hint_layer_routed_ext(layer_index, selected_ids, next_layer_index, None);
    }

    /// 2-stage + 2-hop `CACHE_ROUTE` lookahead hint scheduling same-layer remaining experts and
    /// predicted active experts for `next_layer_index` (`L+1`) and `next_next_layer_index` (`L+2`).
    pub fn hint_layer_routed_ext(
        &mut self,
        layer_index: u32,
        selected_ids: &[u32],
        next_layer_index: Option<u32>,
        next_next_layer_index: Option<u32>,
    ) {
        if selected_ids.is_empty() {
            return;
        }
        self.drain_completed_prefetches();

        let predicted_next = self.predictor.observe_and_predict_two_hop(
            layer_index,
            selected_ids,
            next_layer_index,
            next_next_layer_index,
            selected_ids.len().clamp(1, 8),
        );
        let (hits, total) = self.predictor.prediction_stats();
        self.io_stats.route_predictions_hit = hits;
        self.io_stats.route_predictions_total = total;

        let Some(ref pool) = self.prefetch_pool else {
            return;
        };

        // Stage 1: Exact remaining experts in the current layer (`selected_ids[1..]`).
        for &eid in selected_ids.iter().skip(1) {
            let key = ExpertKey::new(layer_index, eid);
            if !self.payloads.contains_key(&key) && pool.enqueue(key) {
                self.io_stats.prefetch_issued = self.io_stats.prefetch_issued.saturating_add(1);
            }
        }

        // Stage 2: Predicted top-K experts across L+1 and L+2.
        for key in predicted_next {
            if !self.payloads.contains_key(&key) && pool.enqueue(key) {
                self.io_stats.prefetch_issued = self.io_stats.prefetch_issued.saturating_add(1);
            }
        }
    }

    /// Returns expert IDs already resident in RAM/VRAM for `layer_index` (for optional soft `CACHE_ROUTE`).
    pub fn resident_expert_ids_for_layer(&self, layer_index: u32) -> Vec<u32> {
        self.payloads
            .keys()
            .filter(|k| k.layer_index == layer_index)
            .map(|k| k.expert_id)
            .collect()
    }

    /// Admits any completed background async prefetches into the bounded LRU cache.
    fn drain_completed_prefetches(&mut self) {
        let completed = match self.prefetch_pool {
            Some(ref pool) => pool.drain_completed(),
            None => return,
        };
        for (key, mut payload, io_dur) in completed {
            if self.payloads.contains_key(&key) {
                continue;
            }
            let exact = payload.exact_bytes();
            let outcome = self.cache.admit(key, exact);
            self.remove_evicted_payloads(&outcome.evicted);
            if outcome.admitted {
                self.try_pin_payload(&mut payload);
                self.payloads.insert(key, payload);
                self.prefetched_unconsumed.insert(key);
                self.io_stats.disk_reads = self.io_stats.disk_reads.saturating_add(1);
                self.io_stats.bytes_read_from_disk =
                    self.io_stats.bytes_read_from_disk.saturating_add(exact);
                self.io_stats.total_io_duration += io_dur;
            }
        }
    }

    /// Pre-warms and pins the hottest experts from a saved [`HotExpertProfile`], using at most
    /// `max_pin_fraction` (clamped `0.0..=0.80`) of the RAM cache capacity so dynamic LRU
    /// headroom is always preserved. Returns the number of experts pinned.
    pub fn warm_and_pin_from_profile(
        &mut self,
        profile: &HotExpertProfile,
        max_pin_fraction: f64,
    ) -> usize {
        // Seed cumulative usage counts even for experts that do not fit into the pin budget.
        for rec in &profile.entries {
            let entry = self.usage_counts.entry(rec.key).or_insert(0);
            *entry = (*entry).max(rec.hit_count);
        }

        let frac = max_pin_fraction.clamp(0.0, 0.80);
        let max_pin_bytes = ((self.cache.capacity_bytes() as f64) * frac) as u64;
        if max_pin_bytes == 0 {
            return 0;
        }

        let mut pinned_count = 0usize;
        for rec in &profile.entries {
            if self.cache.stats().pinned_bytes >= max_pin_bytes {
                break;
            }
            // Validate slice size before reading so we never exceed `max_pin_bytes`.
            let Some(layer) = self
                .layout
                .layers
                .iter()
                .find(|l| l.layer_index == rec.key.layer_index && l.has_moe_experts())
            else {
                continue;
            };
            let Ok(plan) = resolve_expert_slices(
                &self.index,
                layer,
                rec.key.expert_id,
                self.layout.arch.expert_count,
            ) else {
                continue;
            };
            if self.cache.stats().pinned_bytes.saturating_add(plan.total_bytes) > max_pin_bytes {
                continue;
            }
            if self.load_expert_internal(rec.key.layer_index, rec.key.expert_id, false).is_ok()
                && self.cache.pin(rec.key)
            {
                pinned_count += 1;
            }
        }
        self.io_stats.pinned_from_profile = pinned_count;
        pinned_count
    }

    /// Exports the current learned hot-expert profile (`CIPHOT01`) for persistence across sessions.
    pub fn export_hot_profile(&self, total_tokens: u64) -> HotExpertProfile {
        let fp = HotExpertProfile::model_fingerprint(&self.layout);
        HotExpertProfile::from_counts(fp, total_tokens, &self.usage_counts)
    }

    /// Returns the cumulative session activation count observed for `key`.
    #[inline]
    pub fn usage_count(&self, key: ExpertKey) -> u64 {
        self.usage_counts.get(&key).copied().unwrap_or(0)
    }

    /// Loads `(layer_index, expert_id)`, serving from RAM on LRU/prefetch hit or reading only
    /// that expert from NVMe on miss.
    pub fn load_expert(
        &mut self,
        layer_index: u32,
        expert_id: u32,
    ) -> Result<ExpertLoadResult<'_>> {
        self.load_expert_internal(layer_index, expert_id, true)
    }

    fn load_expert_internal(
        &mut self,
        layer_index: u32,
        expert_id: u32,
        record_usage: bool,
    ) -> Result<ExpertLoadResult<'_>> {
        let key = ExpertKey::new(layer_index, expert_id);
        if record_usage {
            let count = self.usage_counts.entry(key).or_insert(0);
            *count = count.saturating_add(1);
        }

        // First drain any background async prefetches that have finished.
        self.drain_completed_prefetches();

        if self.cache.get(key).is_some() && self.payloads.contains_key(&key) {
            let payload = &self.payloads[&key];
            let exact = payload.exact_bytes();
            if self.prefetched_unconsumed.remove(&key) {
                self.io_stats.prefetch_hits = self.io_stats.prefetch_hits.saturating_add(1);
                self.io_stats.prefetch_bytes_saved =
                    self.io_stats.prefetch_bytes_saved.saturating_add(exact);
            }
            self.io_stats.cache_hits = self.io_stats.cache_hits.saturating_add(1);
            self.io_stats.bytes_served_from_cache =
                self.io_stats.bytes_served_from_cache.saturating_add(exact);
            return Ok(ExpertLoadResult {
                payload,
                cache_hit: true,
                io_duration: Duration::ZERO,
                evicted: Vec::new(),
            });
        }

        // If a background worker is already reading this exact expert from NVMe, wait for it
        // instead of issuing a duplicate disk read.
        let (mut payload, io_duration, from_prefetch) = if let Some(ref pool) = self.prefetch_pool
            && let Some((p, dur)) = pool.take_or_wait_in_flight(key)
        {
            (p, dur, true)
        } else {
            let (p, dur) = read_expert_payload(
                &self.reader,
                &self.index,
                &self.layout,
                layer_index,
                expert_id,
                self.evict_os_page_cache,
            )?;
            (p, dur, false)
        };

        let exact = payload.exact_bytes();
        self.io_stats.disk_reads = self.io_stats.disk_reads.saturating_add(1);
        self.io_stats.bytes_read_from_disk =
            self.io_stats.bytes_read_from_disk.saturating_add(exact);
        self.io_stats.total_io_duration += io_duration;
        if from_prefetch {
            self.io_stats.prefetch_hits = self.io_stats.prefetch_hits.saturating_add(1);
            self.io_stats.prefetch_bytes_saved =
                self.io_stats.prefetch_bytes_saved.saturating_add(exact);
        }

        let outcome = self.cache.admit(key, exact);
        self.remove_evicted_payloads(&outcome.evicted);

        if outcome.admitted {
            self.bypass_slot = None;
            self.try_pin_payload(&mut payload);
            self.payloads.insert(key, payload);
            let stored = self
                .payloads
                .get(&key)
                .expect("just-inserted expert payload missing");
            Ok(ExpertLoadResult {
                payload: stored,
                cache_hit: from_prefetch,
                io_duration: if from_prefetch {
                    Duration::ZERO
                } else {
                    io_duration
                },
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
                cache_hit: from_prefetch,
                io_duration: if from_prefetch {
                    Duration::ZERO
                } else {
                    io_duration
                },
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

    /// Promotes the hottest resident experts (`access_count >= min_access_count`) into
    /// the VRAM hot-tier budget and returns the active `VramHot` expert keys.
    pub fn promote_hot_to_vram(&mut self, min_access_count: u64) -> Vec<ExpertKey> {
        self.cache.promote_hot_experts(min_access_count)
    }

    /// Returns all expert keys currently tracked in the `VramHot` tier.
    #[inline]
    pub fn vram_hot_experts(&self) -> Vec<ExpertKey> {
        self.cache.vram_hot_keys()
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
        let mut s = self.io_stats;
        let (dio_reads, dio_bytes) = self.reader.direct_io_stats();
        s.direct_io_active = self.reader.is_direct_io_active();
        s.direct_io_reads = dio_reads;
        s.direct_io_bytes = dio_bytes;
        let (hits, total) = self.predictor.prediction_stats();
        s.route_predictions_hit = hits;
        s.route_predictions_total = total;
        s
    }
}
