use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use cipanion_core::{GgufIndex, LayerTensorRole, ModelLayout};
use cipanion_scheduler::{
    PrefetchTicket, RingBufferError, RingBufferStats, VramRingBuffer,
};

use crate::aligned_buf::{PoolStats, PooledBuffer, StagingBufferPool};
use crate::error::{Result, StreamError};
use crate::reader::{
    AccessPattern, DEFAULT_MAX_COALESCE_GAP_BYTES, GgufFileReader, IoHint, LayerReadFilter,
    LayerReadPlan, TensorSlice, build_layer_read_plan,
};

/// Tuning parameters for [`LayerPrefetcher`].
#[derive(Debug, Clone)]
pub struct PrefetchConfig {
    /// Number of double/triple-buffered staging slots (default: 2).
    pub ring_slots: usize,
    /// Number of dedicated OS I/O worker threads (default: 2, clamped to 1..=8).
    pub io_workers: usize,
    /// Maximum inter-tensor gap merged into a single NVMe read syscall (default: 256 KiB).
    pub max_coalesce_gap_bytes: u64,
    /// Hint `POSIX_FADV_DONTNEED` after releasing cold streamed layers to avoid OS page-cache bloat.
    pub evict_os_page_cache: bool,
    /// Use read-only OS `mmap` for instant zero-syscall loading when the model fits in RAM/VRAM.
    /// Leave `false` for `ThreeTierStreaming` (model > RAM) to avoid virtual page-table bloat.
    pub use_mmap: bool,
    /// Which tensor subset to stream per layer (default: `All`).
    pub read_filter: LayerReadFilter,
}

impl Default for PrefetchConfig {
    fn default() -> Self {
        Self {
            ring_slots: 2,
            io_workers: 2,
            max_coalesce_gap_bytes: DEFAULT_MAX_COALESCE_GAP_BYTES,
            evict_os_page_cache: true,
            use_mmap: false,
            read_filter: LayerReadFilter::All,
        }
    }
}

/// Immediate outcome of calling [`LayerPrefetcher::prefetch_layer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefetchStatus {
    /// Background NVMe read enqueued into `slot_id`.
    Scheduled {
        slot_id: usize,
        evicted_layer: Option<u32>,
    },
    /// Layer is already warm in `slot_id`; no disk I/O required.
    AlreadyReady { slot_id: usize },
    /// Layer is already being read in the background into `slot_id`.
    AlreadyInFlight { slot_id: usize },
    /// All ring slots are currently busy (`InCompute` or `Prefetching`); retry after release.
    Deferred,
}

/// Cumulative streaming telemetry reported by [`LayerPrefetcher::telemetry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StreamTelemetry {
    pub layers_loaded: u64,
    pub warm_hits: u64,
    pub total_bytes_read: u64,
    pub total_read_syscalls: u64,
    pub total_io_duration: Duration,
    /// Time the compute thread actually spent blocked waiting for an in-flight prefetch.
    /// Lower than `total_io_duration` when async prefetching hides NVMe latency behind compute.
    pub total_wait_duration: Duration,
    pub ring_stats: RingBufferStats,
    pub pool_stats: PoolStats,
}

/// A Transformer layer's weights loaded into a 64-byte aligned staging buffer and ready for compute.
///
/// Must be handed back via [`LayerPrefetcher::release_layer`] once the compute kernel finishes.
pub struct LoadedLayer {
    pub layer_index: u32,
    pub ring_slot_id: usize,
    buffer: PooledBuffer,
    slices: Vec<TensorSlice>,
    min_file_offset: u64,
    max_file_end_offset: u64,
    pub bytes_read: u64,
    pub read_syscalls: usize,
    pub io_duration: Duration,
    pub wait_duration: Duration,
    pub warm_hit: bool,
}

impl LoadedLayer {
    #[inline]
    pub fn slices(&self) -> &[TensorSlice] {
        &self.slices
    }

    /// Entire contiguous staging buffer slice for this layer.
    #[inline]
    pub fn raw_bytes(&self) -> &[u8] {
        self.buffer.as_slice()
    }

    /// Returns the exact quantized bytes for `tensor_index` within `GgufIndex::tensors`.
    pub fn tensor_bytes(&self, tensor_index: usize) -> Option<&[u8]> {
        let s = self.slices.iter().find(|s| s.tensor_index == tensor_index)?;
        self.buffer
            .as_slice()
            .get(s.buf_offset..s.buf_offset + s.byte_len)
    }

    /// Returns the first tensor slice matching `role` (e.g., `LayerTensorRole::AttnQ`).
    pub fn tensor_by_role(&self, role: LayerTensorRole) -> Option<&[u8]> {
        let s = self.slices.iter().find(|s| s.role == role)?;
        self.buffer
            .as_slice()
            .get(s.buf_offset..s.buf_offset + s.byte_len)
    }

    /// Iterates over every `(TensorSlice, &[u8])` loaded for this layer.
    pub fn iter_tensors(&self) -> impl Iterator<Item = (&TensorSlice, &[u8])> {
        let raw = self.buffer.as_slice();
        self.slices
            .iter()
            .map(move |s| (s, &raw[s.buf_offset..s.buf_offset + s.byte_len]))
    }
}

struct IoJob {
    layer_index: u32,
    slot_id: usize,
    plan: Arc<LayerReadPlan>,
    buffer: PooledBuffer,
}

struct CompletedPayload {
    buffer: PooledBuffer,
    slices: Vec<TensorSlice>,
    min_file_offset: u64,
    max_file_end_offset: u64,
    bytes_read: u64,
    read_syscalls: usize,
    io_duration: Duration,
}

struct IoCompletion {
    layer_index: u32,
    slot_id: usize,
    result: Result<CompletedPayload>,
}

struct JobQueue {
    jobs: Mutex<VecDeque<IoJob>>,
    available: Condvar,
    shutdown: Mutex<bool>,
}

impl JobQueue {
    fn new() -> Self {
        Self {
            jobs: Mutex::new(VecDeque::new()),
            available: Condvar::new(),
            shutdown: Mutex::new(false),
        }
    }

    fn push(&self, job: IoJob) {
        let mut q = self.jobs.lock().expect("job queue mutex poisoned");
        q.push_back(job);
        self.available.notify_one();
    }

    fn pop(&self) -> Option<IoJob> {
        let mut q = self.jobs.lock().expect("job queue mutex poisoned");
        loop {
            if let Some(job) = q.pop_front() {
                return Some(job);
            }
            if *self.shutdown.lock().expect("shutdown mutex poisoned") {
                return None;
            }
            q = self.available.wait(q).expect("job queue condvar poisoned");
        }
    }

    fn shutdown(&self) {
        *self.shutdown.lock().expect("shutdown mutex poisoned") = true;
        self.available.notify_all();
    }
}

/// Asynchronous NVMe-to-RAM layer prefetcher coordinated with [`VramRingBuffer`].
///
/// Runs dedicated OS I/O worker threads (each with its own file handle for parallel NVMe queue
/// depth) and reuses pre-allocated 64-byte aligned buffers from [`StagingBufferPool`].
pub struct LayerPrefetcher {
    _path: PathBuf,
    hint_reader: GgufFileReader,
    plans: HashMap<u32, Arc<LayerReadPlan>>,
    layer_count: usize,
    config: PrefetchConfig,
    ring: VramRingBuffer,
    pool: StagingBufferPool,
    warm_slots: Vec<Option<CompletedPayload>>,
    in_flight_layers: HashMap<u32, usize>,
    queue: Arc<JobQueue>,
    completion_rx: Receiver<IoCompletion>,
    workers: Vec<JoinHandle<()>>,
    layers_loaded: u64,
    warm_hits: u64,
    total_bytes_read: u64,
    total_read_syscalls: u64,
    total_io_duration: Duration,
    total_wait_duration: Duration,
}

impl LayerPrefetcher {
    /// Opens `path` and spawns background NVMe prefetch workers sized according to `config`.
    pub fn open<P: AsRef<Path>>(
        path: P,
        index: &GgufIndex,
        layout: &ModelLayout,
        config: PrefetchConfig,
    ) -> Result<Self> {
        if config.ring_slots == 0 {
            return Err(StreamError::InvalidConfig(
                "ring_slots must be at least 1",
            ));
        }

        let path_buf = path.as_ref().to_path_buf();
        let hint_reader = GgufFileReader::open(&path_buf, AccessPattern::Sequential)?;

        let mut plans = HashMap::with_capacity(layout.layers.len());
        let mut max_plan_bytes = 0usize;
        for layer in &layout.layers {
            let plan = build_layer_read_plan(
                index,
                layer,
                config.max_coalesce_gap_bytes,
                config.read_filter,
            )?;
            max_plan_bytes = max_plan_bytes.max(plan.total_buffer_bytes);
            plans.insert(layer.layer_index, Arc::new(plan));
        }

        let slot_capacity_u64 = max_plan_bytes.max(1) as u64;
        let ring = VramRingBuffer::new(config.ring_slots, slot_capacity_u64);
        let pool = StagingBufferPool::new(config.ring_slots, max_plan_bytes);
        let warm_slots = (0..config.ring_slots).map(|_| None).collect();

        let queue = Arc::new(JobQueue::new());
        let (completion_tx, completion_rx): (Sender<IoCompletion>, Receiver<IoCompletion>) =
            mpsc::channel();

        let worker_count = config.io_workers.clamp(1, 8);
        let mut workers = Vec::with_capacity(worker_count);
        let shared_mmap_reader = if config.use_mmap {
            Some(Arc::new(GgufFileReader::open_with_mmap(
                &path_buf,
                AccessPattern::Sequential,
                true,
            )?))
        } else {
            None
        };
        for worker_id in 0..worker_count {
            let worker_reader = match &shared_mmap_reader {
                Some(r) => Arc::clone(r),
                None => Arc::new(GgufFileReader::open(&path_buf, AccessPattern::Sequential)?),
            };
            let q = Arc::clone(&queue);
            let tx = completion_tx.clone();
            let handle = thread::Builder::new()
                .name(format!("cipanion-io-{worker_id}"))
                .spawn(move || io_worker_loop(worker_reader, q, tx))?;
            workers.push(handle);
        }

        Ok(Self {
            _path: path_buf,
            hint_reader,
            plans,
            layer_count: layout.layers.len(),
            config,
            ring,
            pool,
            warm_slots,
            in_flight_layers: HashMap::new(),
            queue,
            completion_rx,
            workers,
            layers_loaded: 0,
            warm_hits: 0,
            total_bytes_read: 0,
            total_read_syscalls: 0,
            total_io_duration: Duration::ZERO,
            total_wait_duration: Duration::ZERO,
        })
    }

    /// Returns the precomputed read plan for `layer_index`.
    pub fn layer_plan(&self, layer_index: u32) -> Option<&LayerReadPlan> {
        self.plans.get(&layer_index).map(Arc::as_ref)
    }

    /// Drains any background completions that have already finished without blocking.
    fn drain_ready_completions(&mut self) -> Result<()> {
        while let Ok(done) = self.completion_rx.try_recv() {
            self.apply_completion(done)?;
        }
        Ok(())
    }

    fn apply_completion(&mut self, done: IoCompletion) -> Result<()> {
        self.in_flight_layers.remove(&done.layer_index);
        match done.result {
            Ok(payload) => {
                self.ring.mark_ready(done.slot_id)?;
                self.total_bytes_read = self
                    .total_bytes_read
                    .saturating_add(payload.bytes_read);
                self.total_read_syscalls = self
                    .total_read_syscalls
                    .saturating_add(payload.read_syscalls as u64);
                self.total_io_duration += payload.io_duration;
                self.warm_slots[done.slot_id] = Some(payload);
                Ok(())
            }
            Err(err) => {
                // Transition slot cleanly out of Prefetching -> Ready -> InCompute -> Empty so it isn't leaked.
                let _ = self.ring.mark_ready(done.slot_id);
                if let Ok(s) = self.ring.acquire_for_compute(done.layer_index) {
                    let _ = self.ring.release_compute(s, false);
                }
                Err(err)
            }
        }
    }

    /// Enqueues a non-blocking background NVMe read of `layer_index` into an available ring slot.
    pub fn prefetch_layer(&mut self, layer_index: u32) -> Result<PrefetchStatus> {
        self.drain_ready_completions()?;

        let plan = self
            .plans
            .get(&layer_index)
            .cloned()
            .ok_or(StreamError::LayerOutOfRange {
                layer_index,
                layer_count: self.layer_count,
            })?;

        let plan_bytes = plan.total_buffer_bytes as u64;
        match self.ring.begin_prefetch(layer_index, plan_bytes) {
            Ok(PrefetchTicket::AlreadyResident { slot_id }) => {
                Ok(PrefetchStatus::AlreadyReady { slot_id })
            }
            Ok(PrefetchTicket::AlreadyPrefetching { slot_id }) => {
                Ok(PrefetchStatus::AlreadyInFlight { slot_id })
            }
            Ok(PrefetchTicket::Allocated {
                slot_id,
                evicted_layer,
            }) => {
                // Reuse the evicted slot's buffer directly (zero pool contention) or acquire a free one.
                let mut buffer = if let Some(evicted_payload) = self.warm_slots[slot_id].take() {
                    if self.config.evict_os_page_cache {
                        let span_len = evicted_payload
                            .max_file_end_offset
                            .saturating_sub(evicted_payload.min_file_offset);
                        self.hint_reader.advise(
                            evicted_payload.min_file_offset,
                            span_len,
                            IoHint::DontNeed,
                        );
                    }
                    evicted_payload.buffer
                } else {
                    self.pool.acquire()
                };
                buffer.ensure_capacity(plan.total_buffer_bytes);

                // Advise OS page cache ahead of the worker's positioned read.
                let span_len = plan
                    .max_file_end_offset
                    .saturating_sub(plan.min_file_offset);
                self.hint_reader
                    .advise(plan.min_file_offset, span_len, IoHint::WillNeed);

                self.in_flight_layers.insert(layer_index, slot_id);
                self.queue.push(IoJob {
                    layer_index,
                    slot_id,
                    plan,
                    buffer,
                });

                Ok(PrefetchStatus::Scheduled {
                    slot_id,
                    evicted_layer,
                })
            }
            Err(RingBufferError::NoAvailableSlot) => Ok(PrefetchStatus::Deferred),
            Err(other) => Err(StreamError::RingBuffer(other)),
        }
    }

    /// Acquires `layer_index` for compute, awaiting its background prefetch if still in flight.
    ///
    /// If `prefetch_layer(layer_index)` was not called beforehand, automatically initiates the read.
    pub fn take_layer(&mut self, layer_index: u32) -> Result<LoadedLayer> {
        let wait_start = Instant::now();
        self.drain_ready_completions()?;

        // Already Ready in a warm slot?
        if let Ok(slot_id) = self.ring.acquire_for_compute(layer_index) {
            let payload = self.warm_slots[slot_id]
                .take()
                .ok_or(StreamError::WorkerDisconnected)?;
            let wait_duration = wait_start.elapsed();
            self.layers_loaded = self.layers_loaded.saturating_add(1);
            self.total_wait_duration += wait_duration;
            // Distinguish a true warm hit from a fresh prefetch completion by checking if we waited.
            let warm_hit = payload.io_duration == Duration::ZERO;
            if warm_hit {
                self.warm_hits = self.warm_hits.saturating_add(1);
            }
            return Ok(LoadedLayer {
                layer_index,
                ring_slot_id: slot_id,
                buffer: payload.buffer,
                slices: payload.slices,
                min_file_offset: payload.min_file_offset,
                max_file_end_offset: payload.max_file_end_offset,
                bytes_read: payload.bytes_read,
                read_syscalls: payload.read_syscalls,
                io_duration: payload.io_duration,
                wait_duration,
                warm_hit,
            });
        }

        // Not ready yet: schedule if not already in flight.
        if !self.in_flight_layers.contains_key(&layer_index) {
            match self.prefetch_layer(layer_index)? {
                PrefetchStatus::Scheduled { .. }
                | PrefetchStatus::AlreadyInFlight { .. }
                | PrefetchStatus::AlreadyReady { .. } => {}
                PrefetchStatus::Deferred => {
                    return Err(StreamError::RingBuffer(RingBufferError::NoAvailableSlot));
                }
            }
        }

        // Wait on worker completions until `layer_index` finishes.
        while self.in_flight_layers.contains_key(&layer_index) {
            let done = self
                .completion_rx
                .recv()
                .map_err(|_| StreamError::WorkerDisconnected)?;
            self.apply_completion(done)?;
        }

        let slot_id = self.ring.acquire_for_compute(layer_index)?;
        let payload = self.warm_slots[slot_id]
            .take()
            .ok_or(StreamError::WorkerDisconnected)?;
        let wait_duration = wait_start.elapsed();

        self.layers_loaded = self.layers_loaded.saturating_add(1);
        self.total_wait_duration += wait_duration;

        Ok(LoadedLayer {
            layer_index,
            ring_slot_id: slot_id,
            buffer: payload.buffer,
            slices: payload.slices,
            min_file_offset: payload.min_file_offset,
            max_file_end_offset: payload.max_file_end_offset,
            bytes_read: payload.bytes_read,
            read_syscalls: payload.read_syscalls,
            io_duration: payload.io_duration,
            wait_duration,
            warm_hit: false,
        })
    }

    /// Releases a finished [`LoadedLayer`] back into the ring buffer and staging pool.
    ///
    /// - `keep_warm = true`: retains the layer's aligned buffer in `Ready` state until evicted by a future prefetch.
    /// - `keep_warm = false`: immediately returns the buffer to [`StagingBufferPool`] and optionally
    ///   advises `POSIX_FADV_DONTNEED` to keep OS page-cache memory flat.
    pub fn release_layer(&mut self, layer: LoadedLayer, keep_warm: bool) -> Result<()> {
        let slot_id = layer.ring_slot_id;
        self.ring.release_compute(slot_id, keep_warm)?;

        if keep_warm {
            self.warm_slots[slot_id] = Some(CompletedPayload {
                buffer: layer.buffer,
                slices: layer.slices,
                min_file_offset: layer.min_file_offset,
                max_file_end_offset: layer.max_file_end_offset,
                bytes_read: 0,
                read_syscalls: 0,
                io_duration: Duration::ZERO,
            });
        } else {
            if self.config.evict_os_page_cache {
                let span_len = layer
                    .max_file_end_offset
                    .saturating_sub(layer.min_file_offset);
                self.hint_reader
                    .advise(layer.min_file_offset, span_len, IoHint::DontNeed);
            }
            drop(layer.buffer);
        }

        Ok(())
    }

    /// Snapshot of streaming I/O, latency-hiding, ring-buffer, and buffer-pool telemetry.
    pub fn telemetry(&self) -> StreamTelemetry {
        StreamTelemetry {
            layers_loaded: self.layers_loaded,
            warm_hits: self.warm_hits,
            total_bytes_read: self.total_bytes_read,
            total_read_syscalls: self.total_read_syscalls,
            total_io_duration: self.total_io_duration,
            total_wait_duration: self.total_wait_duration,
            ring_stats: self.ring.stats(),
            pool_stats: self.pool.stats(),
        }
    }
}

impl Drop for LayerPrefetcher {
    fn drop(&mut self) {
        self.queue.shutdown();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn io_worker_loop(
    reader: Arc<GgufFileReader>,
    queue: Arc<JobQueue>,
    tx: Sender<IoCompletion>,
) {
    while let Some(mut job) = queue.pop() {
        let res = reader.execute_read_plan(&job.plan, &mut job.buffer).map(|m| {
            CompletedPayload {
                buffer: job.buffer,
                slices: job.plan.slices.clone(),
                min_file_offset: job.plan.min_file_offset,
                max_file_end_offset: job.plan.max_file_end_offset,
                bytes_read: m.bytes_read,
                read_syscalls: m.read_syscalls,
                io_duration: m.duration,
            }
        });

        let completion = IoCompletion {
            layer_index: job.layer_index,
            slot_id: job.slot_id,
            result: res,
        };
        if tx.send(completion).is_err() {
            break;
        }
    }
}
