//! Multi-threaded CPU SIMD compute engine with a persistent zero-spawn worker thread pool.

use std::cell::Cell;
use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

thread_local! {
    /// Scoped `(layer_idx, n_layers)` hint used by [`ComputeEngine`] to route matvec/matmul
    /// operations across multiple CUDA devices via [`CudaMultiGpuPool::gpu_for_layer`].
    static ACTIVE_LAYER_GPU_HINT: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

struct LayerScopeGuard(Option<(usize, usize)>);
impl Drop for LayerScopeGuard {
    fn drop(&mut self) {
        ACTIVE_LAYER_GPU_HINT.with(|c| c.set(self.0));
    }
}

use cipanion_core::GgmlType;

use crate::cuda::{
    CudaAccelerator, CudaMatmulTask, CudaMultiGpuPool, GpuDeltaNetLayerParams,
    GpuDeltaNetMoeRouterParams, GpuDenseLayerParams, GpuLmHeadParams, GpuMoeAttnRouterParams,
};
use crate::distributed::{CublasLtProbe, DistributedCapabilities, NcclProbe};
use crate::error::{ComputeError, Result};
use crate::kv_cache::{KvCache, KvCachePrecision};
use crate::metal::MetalAccelerator;
use crate::quant::{
    QuantizedActivationQ8, row_byte_size, vec_dot_q8_activated_unchecked, vec_dot_row_unchecked,
};
use crate::rocm::RocmAccelerator;
use crate::vulkan::VulkanAccelerator;

/// Detected CPU SIMD instruction set acceleration path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdIsa {
    Scalar,
    Avx2Fma,
    Avx512F,
    Neon,
}

impl SimdIsa {
    /// Detects the best SIMD instruction set available on the current CPU at runtime.
    pub fn detect() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("fma") {
                return Self::Avx512F;
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                return Self::Avx2Fma;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            return Self::Neon;
        }
        Self::Scalar
    }
}

impl fmt::Display for SimdIsa {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scalar => f.write_str("Scalar-Unrolled"),
            Self::Avx2Fma => f.write_str("x86_64 AVX2+FMA"),
            Self::Avx512F => f.write_str("x86_64 AVX-512F+FMA"),
            Self::Neon => f.write_str("ARM64 NEON"),
        }
    }
}

/// Configuration for [`ComputeEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputeConfig {
    /// Worker thread count for compute-bound batched prefill (`0` = auto-detect logical CPU cores).
    pub num_threads: usize,
    /// Worker thread count for memory-bandwidth-bound single-token decode (`batch_size == 1`).
    /// When `0` and `num_threads == 0`, auto-detects physical CPU cores (excluding SMT siblings)
    /// to eliminate Hyper-Threading cache thrashing and barrier overhead during decode.
    /// When `0` and `num_threads > 0`, inherits `num_threads`.
    pub decode_threads: usize,
    /// Minimum multiply-add element count (`n_rows * n_cols`) before fanning out across threads.
    pub parallel_min_ops: usize,
    /// Automatically offload large supported `matvec` projections to CUDA GPU VRAM when available.
    pub use_gpu: bool,
    /// Minimum multiply-add element count (`n_rows * n_cols`) before offloading to GPU.
    pub gpu_min_ops: usize,
    /// Tensor Parallel rank count (`1` = disabled, `2`/`4`/`8` = multi-GPU/NUMA TP, `0` = auto all GPUs power-of-2).
    pub tp_size: usize,
    /// Enable NCCL NVLink/PCIe P2P AllReduce when multi-GPU Tensor Parallelism is active (`tp_size >= 2`).
    pub tp_use_nccl: bool,
}

impl Default for ComputeConfig {
    fn default() -> Self {
        let tp_size = match std::env::var("CIPANION_TP_SIZE") {
            Ok(v) if v.trim().eq_ignore_ascii_case("auto") => 0,
            Ok(v) => v.trim().parse::<usize>().unwrap_or(1).max(1),
            Err(_) => 1,
        };
        let tp_use_nccl = !std::env::var("CIPANION_TP_NCCL")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "0" | "false" | "no"));
        Self {
            num_threads: 0,
            decode_threads: 0,
            parallel_min_ops: 32_768,
            use_gpu: true,
            gpu_min_ops: 32_768,
            tp_size,
            tp_use_nccl,
        }
    }
}

/// Snapshot of cumulative compute kernel execution metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ComputeTelemetry {
    pub matvec_calls: u64,
    pub flash_attn_calls: u64,
    pub total_flops: u64,
    pub total_matvec_duration: Duration,
}

#[derive(Clone, Copy)]
struct MatvecJob {
    generation: u64,
    shutdown: bool,
    weight_ptr: usize,
    row_stride: usize,
    weight_type: GgmlType,
    x_ptr: usize,
    x_q8_ptr: usize,
    n_cols: usize,
    out_ptr: usize,
    n_rows: usize,
    batch_size: usize,
    rows_per_chunk: usize,
    active_workers: usize,
    remaining_bg: usize,
}

impl Default for MatvecJob {
    fn default() -> Self {
        Self {
            generation: 0,
            shutdown: false,
            weight_ptr: 0,
            row_stride: 0,
            weight_type: GgmlType::F32,
            x_ptr: 0,
            x_q8_ptr: 0,
            n_cols: 0,
            out_ptr: 0,
            n_rows: 0,
            batch_size: 1,
            rows_per_chunk: 0,
            active_workers: 0,
            remaining_bg: 0,
        }
    }
}

struct PoolShared {
    job: Mutex<MatvecJob>,
    work_cv: Condvar,
    done_cv: Condvar,
}

/// Persistent worker pool that keeps `num_threads - 1` background threads parked across `matvec`
/// calls (with the caller acting as worker `0`), eliminating per-layer OS thread spawn overhead.
struct PersistentWorkerPool {
    dispatch_lock: Mutex<()>,
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

struct FinishGuard<'a> {
    shared: &'a PoolShared,
}

impl Drop for FinishGuard<'_> {
    fn drop(&mut self) {
        let mut guard = self
            .shared
            .job
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.remaining_bg = guard.remaining_bg.saturating_sub(1);
        if guard.remaining_bg == 0 {
            self.shared.done_cv.notify_one();
        }
    }
}

#[inline]
unsafe fn execute_worker_chunk(job: &MatvecJob, worker_id: usize) {
    let start_row = worker_id * job.rows_per_chunk;
    if start_row >= job.n_rows {
        return;
    }
    let end_row = (start_row + job.rows_per_chunk).min(job.n_rows);
    let chunk_rows = end_row - start_row;

    // SAFETY: Caller holds borrows to `weight_bytes`, `x`, and `out` for the full duration of the
    // barrier, and each `worker_id` accesses a strictly disjoint row range `start_row..end_row`
    // (including `b * job.n_rows + (start_row + r)` across all `b in 0..job.batch_size`).
    unsafe {
        let w_base = (job.weight_ptr as *const u8).add(start_row * job.row_stride);
        let x_base = job.x_ptr as *const f32;
        let out_base = job.out_ptr as *mut f32;

        if job.x_q8_ptr != 0 {
            let x_q8_slice =
                std::slice::from_raw_parts(job.x_q8_ptr as *const QuantizedActivationQ8, job.batch_size);
            if job.batch_size == 1 {
                let x_q8 = &x_q8_slice[0];
                let out_slice = std::slice::from_raw_parts_mut(out_base.add(start_row), chunk_rows);
                for (r, slot) in out_slice.iter_mut().enumerate() {
                    let row =
                        std::slice::from_raw_parts(w_base.add(r * job.row_stride), job.row_stride);
                    *slot = vec_dot_q8_activated_unchecked(row, job.weight_type, x_q8);
                }
            } else {
                for r in 0..chunk_rows {
                    let row =
                        std::slice::from_raw_parts(w_base.add(r * job.row_stride), job.row_stride);
                    let global_row = start_row + r;
                    for (b, x_q8) in x_q8_slice.iter().enumerate() {
                        *out_base.add(b * job.n_rows + global_row) =
                            vec_dot_q8_activated_unchecked(row, job.weight_type, x_q8);
                    }
                }
            }
        } else if job.batch_size == 1 {
            let x_slice = std::slice::from_raw_parts(x_base, job.n_cols);
            let out_slice = std::slice::from_raw_parts_mut(out_base.add(start_row), chunk_rows);
            for (r, slot) in out_slice.iter_mut().enumerate() {
                let row =
                    std::slice::from_raw_parts(w_base.add(r * job.row_stride), job.row_stride);
                *slot = vec_dot_row_unchecked(row, job.weight_type, x_slice);
            }
        } else {
            for r in 0..chunk_rows {
                let row =
                    std::slice::from_raw_parts(w_base.add(r * job.row_stride), job.row_stride);
                let global_row = start_row + r;
                for b in 0..job.batch_size {
                    let x_slice =
                        std::slice::from_raw_parts(x_base.add(b * job.n_cols), job.n_cols);
                    *out_base.add(b * job.n_rows + global_row) =
                        vec_dot_row_unchecked(row, job.weight_type, x_slice);
                }
            }
        }
    }
}

impl PersistentWorkerPool {
    fn new(total_threads: usize) -> Self {
        let bg_count = total_threads.saturating_sub(1);
        let shared = Arc::new(PoolShared {
            job: Mutex::new(MatvecJob::default()),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(bg_count);
        for idx in 0..bg_count {
            let worker_id = idx + 1;
            let shared_cl = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("cipanion-compute-{worker_id}"))
                .spawn(move || {
                    let mut seen_gen = 0u64;
                    loop {
                        let snap = {
                            let mut guard = shared_cl
                                .job
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            while guard.generation == seen_gen && !guard.shutdown {
                                guard = shared_cl
                                    .work_cv
                                    .wait(guard)
                                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                            }
                            if guard.shutdown {
                                return;
                            }
                            seen_gen = guard.generation;
                            *guard
                        };

                        if worker_id < snap.active_workers {
                            let _finish = FinishGuard {
                                shared: &shared_cl,
                            };
                            // SAFETY: Synchronized within the active job generation barrier.
                            unsafe {
                                execute_worker_chunk(&snap, worker_id);
                            }
                        }
                    }
                })
                .expect("failed to spawn cipanion compute worker thread");
            workers.push(handle);
        }

        Self {
            dispatch_lock: Mutex::new(()),
            shared,
            workers,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_matvec(
        &self,
        weight_bytes: &[u8],
        weight_type: GgmlType,
        n_rows: usize,
        n_cols: usize,
        row_stride: usize,
        x: &[f32],
        out: &mut [f32],
        batch_size: usize,
        active_workers: usize,
    ) {
        let _dispatch_guard = self
            .dispatch_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let rows_per_chunk = n_rows.div_ceil(active_workers);
        let bg_active = active_workers.saturating_sub(1);

        let local_job = {
            let mut job = self
                .shared
                .job
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            job.generation = job.generation.wrapping_add(1);
            job.weight_ptr = weight_bytes.as_ptr() as usize;
            job.row_stride = row_stride;
            job.weight_type = weight_type;
            job.x_ptr = x.as_ptr() as usize;
            job.x_q8_ptr = 0;
            job.n_cols = n_cols;
            job.out_ptr = out.as_mut_ptr() as usize;
            job.n_rows = n_rows;
            job.batch_size = batch_size;
            job.rows_per_chunk = rows_per_chunk;
            job.active_workers = active_workers;
            job.remaining_bg = bg_active;
            let snap = *job;
            if bg_active > 0 {
                self.shared.work_cv.notify_all();
            }
            snap
        };

        // Caller thread executes chunk 0 directly with zero context-switch overhead.
        // SAFETY: `local_job` points to valid slices held alive until `remaining_bg == 0` below.
        unsafe {
            execute_worker_chunk(&local_job, 0);
        }

        if bg_active > 0 {
            let mut job = self
                .shared
                .job
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            while job.remaining_bg > 0 {
                job = self
                    .shared
                    .done_cv
                    .wait(job)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_matvec_q8(
        &self,
        weight_bytes: &[u8],
        weight_type: GgmlType,
        n_rows: usize,
        n_cols: usize,
        row_stride: usize,
        x_q8: &QuantizedActivationQ8,
        out: &mut [f32],
        active_workers: usize,
    ) {
        self.execute_matvec_q8_batch(
            weight_bytes,
            weight_type,
            n_rows,
            n_cols,
            row_stride,
            std::slice::from_ref(x_q8),
            out,
            active_workers,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_matvec_q8_batch(
        &self,
        weight_bytes: &[u8],
        weight_type: GgmlType,
        n_rows: usize,
        n_cols: usize,
        row_stride: usize,
        x_q8_batch: &[QuantizedActivationQ8],
        out: &mut [f32],
        active_workers: usize,
    ) {
        let _dispatch_guard = self
            .dispatch_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let rows_per_chunk = n_rows.div_ceil(active_workers);
        let bg_active = active_workers.saturating_sub(1);

        let local_job = {
            let mut job = self
                .shared
                .job
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            job.generation = job.generation.wrapping_add(1);
            job.weight_ptr = weight_bytes.as_ptr() as usize;
            job.row_stride = row_stride;
            job.weight_type = weight_type;
            job.x_ptr = 0;
            job.x_q8_ptr = x_q8_batch.as_ptr() as usize;
            job.n_cols = n_cols;
            job.out_ptr = out.as_mut_ptr() as usize;
            job.n_rows = n_rows;
            job.batch_size = x_q8_batch.len().max(1);
            job.rows_per_chunk = rows_per_chunk;
            job.active_workers = active_workers;
            job.remaining_bg = bg_active;
            let snap = *job;
            if bg_active > 0 {
                self.shared.work_cv.notify_all();
            }
            snap
        };

        // SAFETY: `local_job` points to valid `x_q8_batch`, `weight_bytes`, and `out` held alive until barrier completes.
        unsafe {
            execute_worker_chunk(&local_job, 0);
        }

        if bg_active > 0 {
            let mut job = self
                .shared
                .job
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            while job.remaining_bg > 0 {
                job = self
                    .shared
                    .done_cv
                    .wait(job)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        }
    }
}

impl Drop for PersistentWorkerPool {
    fn drop(&mut self) {
        {
            let mut job = self
                .shared
                .job
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            job.shutdown = true;
            self.shared.work_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Multi-threaded CPU SIMD, dynamic NVIDIA CUDA PTX, & Vulkan Compute engine executing fused quantized matrix projections.
pub struct ComputeEngine {
    num_threads: usize,
    decode_threads: usize,
    tuned_decode_threads: AtomicUsize,
    tuned_rows_per_chunk: AtomicUsize,
    parallel_min_ops: usize,
    use_gpu: bool,
    gpu_min_ops: usize,
    tp_size: usize,
    simd_isa: SimdIsa,
    pool: Option<PersistentWorkerPool>,
    cuda_pool: Option<CudaMultiGpuPool>,
    rocm: Option<RocmAccelerator>,
    vulkan: Option<VulkanAccelerator>,
    metal: Option<MetalAccelerator>,
    matvec_calls: AtomicU64,
    flash_attn_calls: AtomicU64,
    total_flops: AtomicU64,
    total_matvec_ns: AtomicU64,
    autotune_profile: Mutex<Option<crate::autotune::AutoTuneProfile>>,
    tp_col_shard_cache: Mutex<TpColShardCache>,
}

type TpColShardCache = std::collections::HashMap<(usize, usize, usize), std::sync::Arc<Vec<u8>>>;

impl ComputeEngine {
    /// Creates a new compute engine using `cfg`, initializes the persistent worker thread pool,
    /// and probes both the dynamic NVIDIA CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) and
    /// cross-platform Vulkan Compute loader (`vulkan-1.dll` / `libvulkan.so.1`).
    pub fn new(cfg: ComputeConfig) -> Self {
        let detected_threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let num_threads = if cfg.num_threads == 0 {
            detected_threads
        } else {
            cfg.num_threads
        }
        .max(1);
        let decode_threads = if cfg.decode_threads > 0 {
            cfg.decode_threads.min(num_threads).max(1)
        } else if cfg.num_threads == 0 {
            detect_physical_cpu_cores(detected_threads)
                .min(num_threads)
                .max(1)
        } else {
            num_threads
        };

        let pool = if num_threads > 1 {
            Some(PersistentWorkerPool::new(num_threads))
        } else {
            None
        };

        let mut cuda_pool = if cfg.use_gpu {
            CudaAccelerator::try_init().map(CudaMultiGpuPool::from_primary_and_probe_extras)
        } else {
            None
        };
        let requested_tp = if cfg.tp_size == 0 {
            let devs = cuda_pool.as_ref().map_or(1, |p| p.device_count());
            let mut pow2 = 1usize;
            while pow2 * 2 <= devs {
                pow2 *= 2;
            }
            pow2
        } else {
            cfg.tp_size.max(1)
        };
        let tp_size = if let Some(ref mut cpool) = cuda_pool {
            cpool.configure_tensor_parallel(requested_tp, cfg.tp_use_nccl)
        } else {
            requested_tp
        };
        let rocm = if cfg.use_gpu && cuda_pool.is_none() {
            RocmAccelerator::try_init()
        } else {
            None
        };
        let vulkan = if cfg.use_gpu {
            VulkanAccelerator::try_init()
        } else {
            None
        };
        let metal = if cfg.use_gpu {
            MetalAccelerator::try_init()
        } else {
            None
        };

        Self {
            num_threads,
            decode_threads,
            tuned_decode_threads: AtomicUsize::new(decode_threads),
            tuned_rows_per_chunk: AtomicUsize::new(0),
            parallel_min_ops: cfg.parallel_min_ops,
            use_gpu: cfg.use_gpu,
            gpu_min_ops: cfg.gpu_min_ops,
            tp_size,
            simd_isa: SimdIsa::detect(),
            pool,
            cuda_pool,
            rocm,
            vulkan,
            metal,
            matvec_calls: AtomicU64::new(0),
            flash_attn_calls: AtomicU64::new(0),
            total_flops: AtomicU64::new(0),
            total_matvec_ns: AtomicU64::new(0),
            autotune_profile: Mutex::new(None),
            tp_col_shard_cache: Mutex::new(std::collections::HashMap::new()),
        }
    }

    #[inline]
    pub const fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Active CPU thread count used for memory-bandwidth-bound single-token decode (`batch_size == 1`).
    #[inline]
    pub fn decode_threads(&self) -> usize {
        self.tuned_decode_threads.load(Ordering::Relaxed)
    }

    /// Updates tuned single-token CPU decode thread budget (clamped `1..=num_threads`).
    #[inline]
    pub fn set_tuned_decode_threads(&self, threads: usize) {
        self.tuned_decode_threads
            .store(threads.clamp(1, self.num_threads.max(1)), Ordering::Relaxed);
    }

    /// Sets minimum rows-per-worker chunk granularity (`0` = balanced default).
    #[inline]
    pub fn set_tuned_rows_per_chunk(&self, rows: usize) {
        self.tuned_rows_per_chunk.store(rows, Ordering::Relaxed);
    }

    #[inline]
    pub fn tuned_rows_per_chunk(&self) -> usize {
        self.tuned_rows_per_chunk.load(Ordering::Relaxed)
    }

    #[inline]
    pub const fn use_gpu(&self) -> bool {
        self.use_gpu
    }

    #[inline]
    pub const fn gpu_min_ops(&self) -> usize {
        self.gpu_min_ops
    }

    pub fn set_autotune_profile(&self, profile: crate::autotune::AutoTuneProfile) {
        if let Ok(mut guard) = self.autotune_profile.lock() {
            *guard = Some(profile);
        }
    }

    pub fn autotune_profile(&self) -> Option<crate::autotune::AutoTuneProfile> {
        self.autotune_profile
            .lock()
            .ok()
            .and_then(|g| g.clone())
    }

    /// Returns a concise human-readable label for the highest-priority active compute backend.
    pub fn active_backend_label(&self) -> String {
        if self.use_gpu {
            if let Some(cuda) = self.cuda_accelerator() {
                return format!("CUDA ({})", cuda.device_name());
            }
            if let Some(rocm) = &self.rocm {
                return format!("ROCm ({})", rocm.device_info().device_name);
            }
            if let Some(metal) = &self.metal {
                return format!("Metal ({})", metal.device_info().device_name);
            }
            if let Some(vk) = &self.vulkan
                && vk.has_compute_pipeline()
            {
                let name = vk.primary_device().map_or("Vulkan GPU", |d| d.device_name.as_str());
                return format!("Vulkan ({name})");
            }
        }
        format!("CPU ({})", self.simd_isa)
    }

    #[inline]
    pub const fn simd_isa(&self) -> SimdIsa {
        self.simd_isa
    }

    /// Returns a reference to the active NVIDIA CUDA PTX GPU accelerator for the current layer
    /// (routing across GPUs via [`CudaMultiGpuPool::gpu_for_layer`] when 2+ GPUs are active).
    #[inline]
    pub fn cuda_accelerator(&self) -> Option<&CudaAccelerator> {
        let pool = self.cuda_pool.as_ref()?;
        if pool.device_count() > 1
            && let Some((layer_idx, n_layers)) = ACTIVE_LAYER_GPU_HINT.with(|c| c.get())
        {
            return Some(pool.gpu_for_layer(layer_idx, n_layers));
        }
        pool.devices().first()
    }

    /// Executes `f` with a scoped `(layer_idx, n_layers)` hint so multi-GPU CUDA systems
    /// automatically distribute Transformer layers proportionally across available VRAM.
    #[inline]
    pub fn with_layer_scope<R>(&self, layer_idx: usize, n_layers: usize, f: impl FnOnce() -> R) -> R {
        let prev = ACTIVE_LAYER_GPU_HINT.with(|c| c.replace(Some((layer_idx, n_layers.max(1)))));
        let _guard = LayerScopeGuard(prev);
        f()
    }

    /// Returns a reference to the live multi-GPU CUDA pool (1..N GPUs with VRAM-proportional splitting).
    #[inline]
    pub fn cuda_multi_gpu(&self) -> Option<&CudaMultiGpuPool> {
        self.cuda_pool.as_ref()
    }

    /// Returns a reference to the live NVIDIA CUDA GPU accelerator when available.
    #[inline]
    pub fn has_cuda_gpu(&self) -> bool {
        self.cuda_accelerator().is_some()
    }

    /// Uploads and pins a hot MoE expert tensor pack (`gate`, `up`, `down`) into a packed
    /// persistent CUDA VRAM slab, eliminating per-layer weight transfers on decode.
    pub fn pin_packed_moe_expert(
        &self,
        layer_idx: u32,
        expert_id: u32,
        tensors: &[&[u8]],
        max_moe_vram_budget: usize,
    ) -> bool {
        let Some(cuda) = self.cuda_accelerator() else {
            return false;
        };
        cuda.pin_packed_moe_expert(layer_idx, expert_id, tensors, max_moe_vram_budget)
            .unwrap_or(false)
    }

    /// Uploads and pins a hot MoE expert with typed projection metadata (`gate`, `up`, `down`)
    /// enabling O(1) zero-hash direct VRAM dispatch.
    pub fn pin_packed_moe_expert_typed(
        &self,
        layer_idx: u32,
        expert_id: u32,
        gate: Option<crate::cuda::GpuMatrixRef<'_>>,
        up: crate::cuda::GpuMatrixRef<'_>,
        down: crate::cuda::GpuMatrixRef<'_>,
        max_moe_vram_budget: usize,
    ) -> bool {
        let Some(cuda) = self.cuda_accelerator() else {
            return false;
        };
        cuda.pin_packed_moe_expert_typed(layer_idx, expert_id, gate, up, down, max_moe_vram_budget)
            .unwrap_or(false)
    }

    /// Pre-warms a 2D weight matrix into VRAM / GPU buffer cache (CUDA, ROCm, or Metal).
    pub fn prewarm_weight(&self, w: crate::cuda::GpuMatrixRef<'_>) -> Result<bool> {
        if let Some(cuda) = self.cuda_accelerator() {
            return cuda.prewarm_weight(w);
        }
        if let Some(rocm) = &self.rocm {
            return rocm.prewarm_weight(w.bytes);
        }
        if let Some(metal) = &self.metal {
            return metal.prewarm_weight(w.bytes);
        }
        Ok(false)
    }

    /// Returns `(cached_tensors, cached_bytes)` across CUDA, ROCm, or Metal weight caches.
    pub fn gpu_weight_cache_stats(&self) -> (usize, usize) {
        if let Some(cuda) = self.cuda_accelerator() {
            let (hits, _misses, bytes) = cuda.vram_cache_stats();
            return (hits as usize, bytes);
        }
        if let Some(rocm) = &self.rocm {
            return rocm.weight_cache_stats();
        }
        if let Some(metal) = &self.metal {
            return metal.weight_cache_stats();
        }
        (0, 0)
    }

    /// Pre-warms a 1D F32 vector into VRAM cache without running compute.
    pub fn prewarm_f32_vec(&self, v: crate::cuda::GpuVectorRef<'_>) -> Result<bool> {
        let Some(cuda) = self.cuda_accelerator() else {
            return Ok(false);
        };
        cuda.prewarm_f32_vec(v)
    }

    /// Returns active GPU-resident / HPC runtime telemetry when CUDA is initialized.
    pub fn cuda_hpc_stats(&self) -> Option<crate::cuda::CudaHpcStats> {
        self.cuda_accelerator().map(|c| {
            let mut s = c.hpc_stats();
            s.tp_size = self.tp_size;
            s.nccl_comm_active = self.nccl_comm_active();
            s
        })
    }

    /// Returns a page-locking RAII factory backed by the active CUDA context's `PinnedHostBank`
    /// so `MoeExpertStore` can lock DDR5 expert buffers for zero-copy PCIe DMA.
    pub fn make_pinned_host_ram_pinner(&self) -> Option<cipanion_io_streamer::HostRamPinFactory> {
        self.cuda_accelerator()
            .map(|c| c.make_pinned_host_ram_pinner())
    }

    /// Configured Tensor Parallel rank count (`1` = single-rank, `>= 2` = multi-GPU / multi-rank TP).
    #[inline]
    pub const fn tensor_parallel_size(&self) -> usize {
        self.tp_size
    }

    /// Returns `true` when multi-GPU `NcclCommunicator` P2P AllReduce is active.
    #[inline]
    pub fn nccl_comm_active(&self) -> bool {
        self.cuda_pool
            .as_ref()
            .is_some_and(|p| p.nccl_comm_active())
    }

    /// Column-Parallel quantized matrix multiplication across `tp_size` GPUs (or CPU workers),
    /// returning one `[batch, n_rows / tp_size]` output vector per rank.
    #[allow(clippy::too_many_arguments)]
    pub fn tp_column_parallel_matmul(
        &self,
        weight_bytes: &[u8],
        weight_type: GgmlType,
        n_rows: usize,
        n_cols: usize,
        x_batch: &[f32],
        batch_size: usize,
        tp_size: usize,
    ) -> Result<Vec<Vec<f32>>> {
        if let Some(ref cpool) = self.cuda_pool
            && cpool.device_count() >= tp_size
            && tp_size >= 2
        {
            return cpool.tp_column_parallel_matmul(
                crate::cuda::GpuMatrixRef {
                    bytes: weight_bytes,
                    ggml_type: weight_type,
                    n_rows,
                    n_cols,
                },
                x_batch,
                batch_size,
                tp_size,
            );
        }
        if tp_size == 0 || n_rows % tp_size != 0 {
            return Err(ComputeError::InvalidConfig(
                "ComputeEngine::tp_column_parallel_matmul invalid tp_size or row alignment",
            ));
        }
        let local_out = n_rows / tp_size;
        let res: Result<Vec<Vec<f32>>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(tp_size);
            for rank in 0..tp_size {
                handles.push(s.spawn(move || -> Result<Vec<f32>> {
                    let row_shard = crate::distributed::slice_quantized_rows(
                        weight_bytes,
                        weight_type,
                        n_rows,
                        n_cols,
                        rank * local_out,
                        local_out,
                    )?;
                    let mut out = vec![0.0f32; batch_size * local_out];
                    let stride = crate::quant::row_byte_size(weight_type, n_cols)?;
                    for b in 0..batch_size {
                        let x = &x_batch[b * n_cols..(b + 1) * n_cols];
                        let y = &mut out[b * local_out..(b + 1) * local_out];
                        for r in 0..local_out {
                            y[r] = crate::quant::vec_dot_row(
                                &row_shard[r * stride..(r + 1) * stride],
                                weight_type,
                                x,
                            )?;
                        }
                    }
                    Ok(out)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("CPU TP column rank panicked"))
                .collect()
        });
        res
    }

    /// Row-Parallel quantized matrix multiplication across `tp_size` GPUs (or CPU workers) +
    /// AllReduce sum returning `[batch, n_rows]`.
    #[allow(clippy::too_many_arguments)]
    pub fn tp_row_parallel_matmul_allreduce(
        &self,
        weight_bytes: &[u8],
        weight_type: GgmlType,
        n_rows: usize,
        n_cols: usize,
        rank_inputs: &[Vec<f32>],
        batch_size: usize,
        tp_size: usize,
    ) -> Result<Vec<f32>> {
        if let Some(ref cpool) = self.cuda_pool
            && cpool.device_count() >= tp_size
            && tp_size >= 2
        {
            return cpool.tp_row_parallel_matmul_allreduce(
                crate::cuda::GpuMatrixRef {
                    bytes: weight_bytes,
                    ggml_type: weight_type,
                    n_rows,
                    n_cols,
                },
                rank_inputs,
                batch_size,
                tp_size,
            );
        }
        if tp_size == 0 || n_cols % tp_size != 0 || rank_inputs.len() != tp_size {
            return Err(ComputeError::InvalidConfig(
                "ComputeEngine::tp_row_parallel_matmul_allreduce invalid tp_size or rank_inputs",
            ));
        }
        let local_in = n_cols / tp_size;
        let weight_addr = weight_bytes.as_ptr() as usize;
        let mut shards: Vec<std::sync::Arc<Vec<u8>>> = Vec::with_capacity(tp_size);
        {
            let mut cache = self
                .tp_col_shard_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for rank in 0..tp_size {
                let key = (weight_addr, rank, tp_size);
                if let Some(hit) = cache.get(&key) {
                    shards.push(std::sync::Arc::clone(hit));
                } else {
                    let s = std::sync::Arc::new(crate::distributed::slice_quantized_cols(
                        weight_bytes,
                        weight_type,
                        n_rows,
                        n_cols,
                        rank * local_in,
                        local_in,
                    )?);
                    if cache.len() < 4096 {
                        cache.insert(key, std::sync::Arc::clone(&s));
                    }
                    shards.push(s);
                }
            }
        }
        let partials: Result<Vec<Vec<f32>>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(tp_size);
            for (rank, x_local) in rank_inputs.iter().enumerate() {
                let shard_ref = shards[rank].as_slice();
                handles.push(s.spawn(move || -> Result<Vec<f32>> {
                    let mut out = vec![0.0f32; batch_size * n_rows];
                    let stride = crate::quant::row_byte_size(weight_type, local_in)?;
                    for b in 0..batch_size {
                        let x = &x_local[b * local_in..(b + 1) * local_in];
                        let y = &mut out[b * n_rows..(b + 1) * n_rows];
                        for r in 0..n_rows {
                            y[r] = crate::quant::vec_dot_row(
                                &shard_ref[r * stride..(r + 1) * stride],
                                weight_type,
                                x,
                            )?;
                        }
                    }
                    Ok(out)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("CPU TP row rank panicked"))
                .collect()
        });
        crate::distributed::all_reduce_sum_f32(&partials?)
    }

    /// Unpins and frees a previously pinned packed MoE VRAM slab.
    pub fn unpin_packed_moe_expert(&self, layer_idx: u32, expert_id: u32) -> usize {
        self.cuda_accelerator()
            .map_or(0, |cuda| cuda.unpin_packed_moe_expert(layer_idx, expert_id))
    }

    /// Returns `(pinned_packed_experts, pinned_packed_moe_vram_bytes)` across the active CUDA GPU.
    pub fn packed_moe_vram_stats(&self) -> (usize, usize) {
        self.cuda_accelerator()
            .map_or((0, 0), |cuda| cuda.packed_moe_vram_stats())
    }

    /// Reports single-node multi-GPU Tensor Parallelism and optional `cublasLt` / `NCCL` availability.
    pub fn distributed_capabilities(&self) -> DistributedCapabilities {
        let gpu_count = self
            .cuda_pool
            .as_ref()
            .map_or(0, |pool| pool.device_count());
        DistributedCapabilities {
            gpu_count,
            tp_supported: gpu_count >= 2,
            cublaslt_available: CublasLtProbe::probe().is_some(),
            nccl_available: NcclProbe::probe().is_some(),
        }
    }

    /// Returns a reference to the live AMD ROCm/HIP GPU accelerator when available.
    #[inline]
    pub fn rocm_accelerator(&self) -> Option<&RocmAccelerator> {
        self.rocm.as_ref()
    }

    /// Returns a reference to the live Vulkan Compute accelerator (AMD/Intel/NVIDIA/Apple).
    #[inline]
    pub fn vulkan_accelerator(&self) -> Option<&VulkanAccelerator> {
        self.vulkan.as_ref()
    }

    /// Returns a reference to the live Apple Silicon Metal Compute accelerator (macOS).
    #[inline]
    pub fn metal_accelerator(&self) -> Option<&MetalAccelerator> {
        self.metal.as_ref()
    }

    /// Executes `out = W * x` using hardware AVX2 integer dot-product instructions
    /// (`_mm256_maddubs_epi16` / `vpmaddubsw`) by quantizing `x` to `Q8_0` once per call.
    ///
    /// Supported weight types: `GgmlType::Q8_0`, `GgmlType::Q4_0`, `GgmlType::IQ4_NL`
    /// (automatically falls back to `matvec` for other formats).
    pub fn matvec_int8(
        &self,
        weight_bytes: &[u8],
        weight_type: GgmlType,
        n_rows: usize,
        n_cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        if !QuantizedActivationQ8::supports_q8_activated(weight_type, n_cols) {
            return self.matvec(weight_bytes, weight_type, n_rows, n_cols, x, out);
        }
        if x.len() != n_cols {
            return Err(ComputeError::DimensionMismatch {
                context: "ComputeEngine::matvec_int8 input x",
                expected: n_cols,
                actual: x.len(),
            });
        }
        if out.len() != n_rows {
            return Err(ComputeError::DimensionMismatch {
                context: "ComputeEngine::matvec_int8 output",
                expected: n_rows,
                actual: out.len(),
            });
        }

        let row_stride = row_byte_size(weight_type, n_cols)?;
        let expected_bytes = n_rows
            .checked_mul(row_stride)
            .ok_or(ComputeError::InvalidConfig("matvec_int8 weight byte size overflow"))?;
        if weight_bytes.len() != expected_bytes {
            return Err(ComputeError::InvalidBufferSize {
                context: "ComputeEngine::matvec_int8 weight_bytes",
                expected: expected_bytes,
                actual: weight_bytes.len(),
            });
        }

        let start = Instant::now();
        let x_q8 = QuantizedActivationQ8::from_f32_slice(x)?;
        let ops = n_rows.saturating_mul(n_cols);

        let decode_threads = self.decode_threads();
        if let Some(pool) = &self.pool
            && decode_threads > 1
            && n_rows >= 8
            && ops >= self.parallel_min_ops
        {
            let tuned_chunk = self.tuned_rows_per_chunk.load(Ordering::Relaxed);
            let active_workers = if tuned_chunk > 0 {
                n_rows.div_ceil(tuned_chunk).min(decode_threads).max(1)
            } else {
                let rows_per_chunk = n_rows.div_ceil(decode_threads);
                n_rows.div_ceil(rows_per_chunk).min(decode_threads)
            };
            pool.execute_matvec_q8(
                weight_bytes,
                weight_type,
                n_rows,
                n_cols,
                row_stride,
                &x_q8,
                out,
                active_workers,
            );
        } else {
            for (r, slot) in out.iter_mut().enumerate() {
                let row = &weight_bytes[r * row_stride..(r + 1) * row_stride];
                *slot = vec_dot_q8_activated_unchecked(row, weight_type, &x_q8);
            }
        }

        let elapsed_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.matvec_calls.fetch_add(1, Ordering::Relaxed);
        self.total_flops
            .fetch_add((ops as u64).saturating_mul(2), Ordering::Relaxed);
        self.total_matvec_ns
            .fetch_add(elapsed_ns, Ordering::Relaxed);

        Ok(())
    }

    /// Executes `out = W * x` directly on the NVIDIA CUDA GPU in physical VRAM using PTX warp-shuffle
    /// kernels (when `has_cuda_gpu()` is true and `weight_type` is `F32`, `Q8_0`, or `Q4_0`),
    /// falling back to CPU SIMD otherwise.
    pub fn matvec_gpu(
        &self,
        weight_bytes: &[u8],
        weight_type: GgmlType,
        n_rows: usize,
        n_cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        if let Some(cuda) = self.cuda_accelerator()
            && cuda.supports_type(weight_type)
        {
            let start = Instant::now();
            cuda.matvec(weight_bytes, weight_type, n_rows, n_cols, x, out)?;
            let ops = n_rows.saturating_mul(n_cols);
            let elapsed_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            self.matvec_calls.fetch_add(1, Ordering::Relaxed);
            self.total_flops
                .fetch_add((ops as u64).saturating_mul(2), Ordering::Relaxed);
            self.total_matvec_ns
                .fetch_add(elapsed_ns, Ordering::Relaxed);
            return Ok(());
        }
        if let Some(rocm) = &self.rocm
            && rocm.supports_type(weight_type)
        {
            let start = Instant::now();
            if rocm
                .matvec(weight_bytes, weight_type, n_rows, n_cols, x, out)
                .is_ok()
            {
                let ops = n_rows.saturating_mul(n_cols);
                let elapsed_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                self.matvec_calls.fetch_add(1, Ordering::Relaxed);
                self.total_flops
                    .fetch_add((ops as u64).saturating_mul(2), Ordering::Relaxed);
                self.total_matvec_ns
                    .fetch_add(elapsed_ns, Ordering::Relaxed);
                return Ok(());
            }
        }
        if let Some(metal) = &self.metal
            && metal.supports_type(weight_type)
        {
            let start = Instant::now();
            metal.matvec(weight_bytes, weight_type, n_rows, n_cols, x, out)?;
            let ops = n_rows.saturating_mul(n_cols);
            let elapsed_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            self.matvec_calls.fetch_add(1, Ordering::Relaxed);
            self.total_flops
                .fetch_add((ops as u64).saturating_mul(2), Ordering::Relaxed);
            self.total_matvec_ns
                .fetch_add(elapsed_ns, Ordering::Relaxed);
            return Ok(());
        }
        if let Some(vk) = &self.vulkan
            && vk.has_compute_pipeline()
            && vk.supports_type(weight_type)
        {
            let start = Instant::now();
            if vk
                .matvec(weight_bytes, weight_type, n_rows, n_cols, x, out)
                .is_ok()
            {
                let ops = n_rows.saturating_mul(n_cols);
                let elapsed_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                self.matvec_calls.fetch_add(1, Ordering::Relaxed);
                self.total_flops
                    .fetch_add((ops as u64).saturating_mul(2), Ordering::Relaxed);
                self.total_matvec_ns
                    .fetch_add(elapsed_ns, Ordering::Relaxed);
                return Ok(());
            }
        }
        self.matvec(weight_bytes, weight_type, n_rows, n_cols, x, out)
    }

    /// Computes `out = W * x` where `W` is stored in GGML row-major quantized format
    /// with shape `[n_cols (inner), n_rows (outer)]`.
    ///
    /// Automatically shards rows across the persistent worker thread pool when
    /// `n_rows * n_cols >= parallel_min_ops`.
    pub fn matvec(
        &self,
        weight_bytes: &[u8],
        weight_type: GgmlType,
        n_rows: usize,
        n_cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        self.matmul(weight_bytes, weight_type, n_rows, n_cols, x, 1, out)
    }

    /// Computes batched quantized matrix-matrix multiplication `out_batch[b, r] = dot(W[r, :], x_batch[b, :])`
    /// across `batch_size` input vectors (`x_batch.len() == batch_size * n_cols`,
    /// `out_batch.len() == batch_size * n_rows`).
    ///
    /// Reuses each quantized weight row `W[r, :]` in CPU L1/L2 cache across all `batch_size` tokens
    /// with a single thread-pool barrier synchronization.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul(
        &self,
        weight_bytes: &[u8],
        weight_type: GgmlType,
        n_rows: usize,
        n_cols: usize,
        x_batch: &[f32],
        batch_size: usize,
        out_batch: &mut [f32],
    ) -> Result<()> {
        if batch_size == 0 {
            return Ok(());
        }
        let expected_x = batch_size
            .checked_mul(n_cols)
            .ok_or(ComputeError::InvalidConfig("matmul x_batch length overflow"))?;
        if x_batch.len() != expected_x {
            return Err(ComputeError::DimensionMismatch {
                context: "ComputeEngine::matmul input x_batch",
                expected: expected_x,
                actual: x_batch.len(),
            });
        }
        let expected_out = batch_size
            .checked_mul(n_rows)
            .ok_or(ComputeError::InvalidConfig("matmul out_batch length overflow"))?;
        if out_batch.len() != expected_out {
            return Err(ComputeError::DimensionMismatch {
                context: "ComputeEngine::matmul output",
                expected: expected_out,
                actual: out_batch.len(),
            });
        }

        let row_stride = row_byte_size(weight_type, n_cols)?;
        let expected_bytes = n_rows
            .checked_mul(row_stride)
            .ok_or(ComputeError::InvalidConfig("matmul weight byte size overflow"))?;
        if weight_bytes.len() != expected_bytes {
            return Err(ComputeError::InvalidBufferSize {
                context: "ComputeEngine::matmul weight_bytes",
                expected: expected_bytes,
                actual: weight_bytes.len(),
            });
        }

        let start = Instant::now();
        let matrix_ops = n_rows.saturating_mul(n_cols);
        let ops = matrix_ops.saturating_mul(batch_size);

        if self.use_gpu
            && matrix_ops >= self.gpu_min_ops
            && let Some(cuda) = self.cuda_accelerator()
            && cuda.supports_type(weight_type)
        {
            cuda.matmul(
                weight_bytes,
                weight_type,
                n_rows,
                n_cols,
                x_batch,
                batch_size,
                out_batch,
            )?;
        } else if self.use_gpu
            && matrix_ops >= self.gpu_min_ops
            && let Some(rocm) = &self.rocm
            && rocm.supports_type(weight_type)
            && rocm
                .matmul(
                    weight_bytes,
                    weight_type,
                    n_rows,
                    n_cols,
                    x_batch,
                    batch_size,
                    out_batch,
                )
                .is_ok()
        {
            // Dispatched live via AMD ROCm/HIP 2D batched compute kernel.
        } else if self.use_gpu
            && matrix_ops >= self.gpu_min_ops
            && let Some(metal) = &self.metal
            && metal.supports_type(weight_type)
        {
            metal.matmul(
                weight_bytes,
                weight_type,
                n_rows,
                n_cols,
                x_batch,
                batch_size,
                out_batch,
            )?;
        } else if self.use_gpu
            && matrix_ops >= self.gpu_min_ops
            && let Some(vk) = &self.vulkan
            && vk.has_compute_pipeline()
            && vk.supports_type(weight_type)
            && (0..batch_size).all(|b| {
                let xb = &x_batch[b * n_cols..(b + 1) * n_cols];
                let ob = &mut out_batch[b * n_rows..(b + 1) * n_rows];
                vk.matvec(weight_bytes, weight_type, n_rows, n_cols, xb, ob)
                    .is_ok()
            })
        {
            // Dispatched live via Vulkan 1.1+ SPIR-V compute pipeline.
        } else if n_cols >= 512
            && matrix_ops >= 65_536
            && QuantizedActivationQ8::supports_q8_activated(weight_type, n_cols)
        {
            let mut x_q8_batch = Vec::with_capacity(batch_size);
            for b in 0..batch_size {
                let x_slice = &x_batch[b * n_cols..(b + 1) * n_cols];
                x_q8_batch.push(QuantizedActivationQ8::from_f32_slice(x_slice)?);
            }
            let decode_threads = self.decode_threads();
            if let Some(pool) = &self.pool
                && n_rows >= 8
                && ops >= self.parallel_min_ops
                && (batch_size > 1 || decode_threads > 1)
            {
                let thread_budget = if batch_size == 1 {
                    decode_threads
                } else {
                    self.num_threads
                };
                let tuned_chunk = self.tuned_rows_per_chunk.load(Ordering::Relaxed);
                let active_workers = if tuned_chunk > 0 {
                    n_rows.div_ceil(tuned_chunk).min(thread_budget).max(1)
                } else {
                    let rows_per_chunk = n_rows.div_ceil(thread_budget);
                    n_rows.div_ceil(rows_per_chunk).min(thread_budget)
                };
                pool.execute_matvec_q8_batch(
                    weight_bytes,
                    weight_type,
                    n_rows,
                    n_cols,
                    row_stride,
                    &x_q8_batch,
                    out_batch,
                    active_workers,
                );
            } else if batch_size == 1 {
                let x_q8 = &x_q8_batch[0];
                for (r, slot) in out_batch.iter_mut().enumerate() {
                    let row = &weight_bytes[r * row_stride..(r + 1) * row_stride];
                    *slot = vec_dot_q8_activated_unchecked(row, weight_type, x_q8);
                }
            } else {
                for r in 0..n_rows {
                    let row = &weight_bytes[r * row_stride..(r + 1) * row_stride];
                    for (b, x_q8) in x_q8_batch.iter().enumerate() {
                        out_batch[b * n_rows + r] =
                            vec_dot_q8_activated_unchecked(row, weight_type, x_q8);
                    }
                }
            }
        } else if let Some(pool) = &self.pool
            && n_rows >= 8
            && ops >= self.parallel_min_ops
            && (batch_size > 1 || self.decode_threads() > 1)
        {
            let thread_budget = if batch_size == 1 {
                self.decode_threads()
            } else {
                self.num_threads
            };
            let tuned_chunk = self.tuned_rows_per_chunk.load(Ordering::Relaxed);
            let active_workers = if tuned_chunk > 0 {
                n_rows.div_ceil(tuned_chunk).min(thread_budget).max(1)
            } else {
                let rows_per_chunk = n_rows.div_ceil(thread_budget);
                n_rows.div_ceil(rows_per_chunk).min(thread_budget)
            };
            pool.execute_matvec(
                weight_bytes,
                weight_type,
                n_rows,
                n_cols,
                row_stride,
                x_batch,
                out_batch,
                batch_size,
                active_workers,
            );
        } else if batch_size == 1 {
            for (r, slot) in out_batch.iter_mut().enumerate() {
                let row = &weight_bytes[r * row_stride..(r + 1) * row_stride];
                *slot = vec_dot_row_unchecked(row, weight_type, x_batch);
            }
        } else {
            for r in 0..n_rows {
                let row = &weight_bytes[r * row_stride..(r + 1) * row_stride];
                for b in 0..batch_size {
                    let x_slice = &x_batch[b * n_cols..(b + 1) * n_cols];
                    out_batch[b * n_rows + r] = vec_dot_row_unchecked(row, weight_type, x_slice);
                }
            }
        }

        let elapsed_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.matvec_calls.fetch_add(1, Ordering::Relaxed);
        self.total_flops
            .fetch_add((ops as u64).saturating_mul(2), Ordering::Relaxed);
        self.total_matvec_ns
            .fetch_add(elapsed_ns, Ordering::Relaxed);

        Ok(())
    }

    /// Executes a group of matrix projections sharing the same input `x_batch` (`batch_size * n_cols`).
    ///
    /// When all matrices in `tasks` qualify for CUDA GPU offload, executes the entire group in a
    /// single CUDA stream transaction (one `x_batch` upload and one stream synchronization).
    pub fn matmul_group(
        &self,
        n_cols: usize,
        x_batch: &[f32],
        batch_size: usize,
        tasks: &mut [CudaMatmulTask<'_>],
    ) -> Result<()> {
        if batch_size == 0 || tasks.is_empty() {
            return Ok(());
        }
        if self.use_gpu
            && let Some(cuda) = self.cuda_accelerator()
            && tasks.iter().all(|t| cuda.supports_type(t.weight_type))
            && tasks
                .iter()
                .map(|t| t.n_rows.saturating_mul(n_cols))
                .sum::<usize>()
                >= self.gpu_min_ops
        {
            let start = Instant::now();
            cuda.matmul_group(n_cols, x_batch, batch_size, tasks)?;
            let total_ops: usize = tasks
                .iter()
                .map(|t| t.n_rows.saturating_mul(n_cols).saturating_mul(batch_size))
                .sum();
            let elapsed_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            self.matvec_calls
                .fetch_add(tasks.len() as u64, Ordering::Relaxed);
            self.total_flops
                .fetch_add((total_ops as u64).saturating_mul(2), Ordering::Relaxed);
            self.total_matvec_ns
                .fetch_add(elapsed_ns, Ordering::Relaxed);
            return Ok(());
        }

        for t in tasks.iter_mut() {
            self.matmul(
                t.weight_bytes,
                t.weight_type,
                t.n_rows,
                n_cols,
                x_batch,
                batch_size,
                t.out_batch,
            )?;
        }
        Ok(())
    }

    /// Executes Online-Softmax Tiled FlashAttention over `kv_cache` for query `q` at position `pos`.
    ///
    /// Dispatches to the NVIDIA CUDA PTX SRAM FlashAttention kernel (`cipanion_flash_attn_f32`)
    /// when GPU acceleration is active on long `F32` contexts (`attend_len >= 128`, `head_dim <= 256`),
    /// and otherwise runs multi-threaded CPU SIMD L1-tiled Online-Softmax FlashAttention (`Bc = 64`).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_gqa(
        &self,
        kv_cache: &KvCache,
        layer_idx: usize,
        pos: usize,
        q: &[f32],
        n_heads: usize,
        logit_softcap: Option<f32>,
        sliding_window: Option<usize>,
        out: &mut [f32],
    ) -> Result<()> {
        self.flash_attention_gqa_with_scale(
            kv_cache,
            layer_idx,
            pos,
            q,
            n_heads,
            logit_softcap,
            sliding_window,
            None,
            out,
        )
    }

    /// Executes exact GQA FlashAttention with an optional custom attention scale override
    /// (`{arch}.attention.scale`, e.g., Gemma-2 27B).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_gqa_with_scale(
        &self,
        kv_cache: &KvCache,
        layer_idx: usize,
        pos: usize,
        q: &[f32],
        n_heads: usize,
        logit_softcap: Option<f32>,
        sliding_window: Option<usize>,
        attn_scale: Option<f32>,
        out: &mut [f32],
    ) -> Result<()> {
        let cfg = kv_cache.config();
        let attend_len = pos + 1;
        let start_t = match sliding_window {
            Some(w) if w > 0 => pos.saturating_sub(w - 1),
            _ => 0,
        };
        let active_len = attend_len.saturating_sub(start_t);

        // Host-resident KV-cache: copying K+V over PCIe (~10 GiB/s) + WDDM sync for a single query
        // vector is slower than multi-threaded AVX2+FMA CPU FlashAttention (~40 GiB/s RAM, zero PCIe)
        // for normal context lengths (< 8192). Keep GPU FlashAttention for ultra-long contexts where
        // arithmetic intensity outweighs PCIe transfer overhead.
        if self.use_gpu
            && logit_softcap.is_none()
            && attn_scale.is_none()
            && matches!(cfg.precision, KvCachePrecision::F32 | KvCachePrecision::F16)
            && cfg.head_dim <= 256
            && active_len >= 8192
            && let Some(cuda) = self.cuda_accelerator()
            && let (Some(k_bytes), Some(v_bytes)) = (
                kv_cache.layer_k_bytes(layer_idx, attend_len),
                kv_cache.layer_v_bytes(layer_idx, attend_len),
            )
        {
            let gpu_res = match cfg.precision {
                KvCachePrecision::F32 => cuda.flash_attention_f32(
                    q,
                    k_bytes,
                    v_bytes,
                    n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    start_t,
                    attend_len,
                    out,
                ),
                KvCachePrecision::F16 => cuda.flash_attention_f16(
                    q,
                    k_bytes,
                    v_bytes,
                    n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    start_t,
                    attend_len,
                    out,
                ),
                KvCachePrecision::Q8_0
                | KvCachePrecision::Q4_0
                | KvCachePrecision::Fp8
                | KvCachePrecision::TurboQuant => unreachable!(),
            };
            if gpu_res.is_ok() {
                self.flash_attn_calls.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
        }

        // AMD ROCm/HIP GPU FlashAttention (Wavefront-64 online softmax).
        if self.use_gpu
            && matches!(cfg.precision, KvCachePrecision::F32 | KvCachePrecision::F16)
            && cfg.head_dim <= 256
            && active_len >= 1024
            && let Some(rocm) = &self.rocm
            && let (Some(k_bytes), Some(v_bytes)) = (
                kv_cache.layer_k_bytes(layer_idx, attend_len),
                kv_cache.layer_v_bytes(layer_idx, attend_len),
            )
        {
            let scale = match attn_scale {
                Some(s) if s.is_finite() && s > 0.0 => s,
                _ => 1.0 / (cfg.head_dim.max(1) as f32).sqrt(),
            };
            if rocm
                .flash_attention(
                    cfg.precision == KvCachePrecision::F16,
                    q,
                    k_bytes,
                    v_bytes,
                    n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    start_t,
                    attend_len,
                    scale,
                    logit_softcap,
                    out,
                )
                .is_ok()
            {
                self.flash_attn_calls.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
        }

        // Apple Silicon Metal GPU FlashAttention (zero-copy Unified Memory — benefits from >= 1024 ctx).
        #[cfg(target_os = "macos")]
        if self.use_gpu
            && matches!(cfg.precision, KvCachePrecision::F32 | KvCachePrecision::F16)
            && cfg.head_dim <= 256
            && active_len >= 1024
            && let Some(metal) = &self.metal
            && let (Some(k_bytes), Some(v_bytes)) = (
                kv_cache.layer_k_bytes(layer_idx, attend_len),
                kv_cache.layer_v_bytes(layer_idx, attend_len),
            )
        {
            let scale = match attn_scale {
                Some(s) if s.is_finite() && s > 0.0 => s,
                _ => 1.0 / (cfg.head_dim.max(1) as f32).sqrt(),
            };
            if metal
                .flash_attention(
                    cfg.precision == KvCachePrecision::F16,
                    q,
                    k_bytes,
                    v_bytes,
                    n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    start_t,
                    attend_len,
                    scale,
                    logit_softcap,
                    out,
                )
                .is_ok()
            {
                self.flash_attn_calls.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
        }

        // Vulkan SPIR-V 1.0 GPU FlashAttention (AMD / Intel / NVIDIA / MoltenVK for long contexts >= 4096).
        if self.use_gpu
            && matches!(cfg.precision, KvCachePrecision::F32 | KvCachePrecision::F16)
            && cfg.head_dim > 0
            && (cfg.head_dim & 1) == 0
            && active_len >= 4096
            && let Some(vk) = &self.vulkan
            && vk.has_compute_pipeline()
            && let (Some(k_bytes), Some(v_bytes)) = (
                kv_cache.layer_k_bytes(layer_idx, attend_len),
                kv_cache.layer_v_bytes(layer_idx, attend_len),
            )
        {
            let scale = match attn_scale {
                Some(s) if s.is_finite() && s > 0.0 => s,
                _ => 1.0 / (cfg.head_dim.max(1) as f32).sqrt(),
            };
            if vk
                .flash_attention(
                    cfg.precision == KvCachePrecision::F16,
                    q,
                    k_bytes,
                    v_bytes,
                    n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    start_t,
                    attend_len,
                    scale,
                    logit_softcap,
                    out,
                )
                .is_ok()
            {
                self.flash_attn_calls.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
        }

        kv_cache.compute_flash_attention_gqa_with_scale(
            layer_idx,
            pos,
            q,
            n_heads,
            logit_softcap,
            sliding_window,
            attn_scale,
            self.decode_threads,
            out,
        )?;
        self.flash_attn_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Executes extended GQA/MLA FlashAttention supporting variable per-layer KV head counts,
    /// distinct Key/Value head dimensions (`k_head_dim != v_head_dim`), Gemma 2/4 soft-capping,
    /// sliding-window masking, and optional per-head learned attention sinks (`gpt-oss`).
    ///
    /// Automatically dispatches long `F16` contexts (`active_len >= 4096`) to the fused CUDA PTX
    /// kernel (`cipanion_flash_attn_nextgen_f16`) when an NVIDIA GPU is active.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_gqa_ext(
        &self,
        kv_cache: &KvCache,
        layer_idx: usize,
        pos: usize,
        q: &[f32],
        n_heads: usize,
        n_kv_heads: usize,
        k_head_dim: usize,
        v_head_dim: usize,
        logit_softcap: Option<f32>,
        sliding_window: Option<usize>,
        attn_scale: Option<f32>,
        sinks: Option<&[f32]>,
        out: &mut [f32],
    ) -> Result<()> {
        let cfg = kv_cache.config();
        let attend_len = pos + 1;
        let start_t = match sliding_window {
            Some(w) if w > 0 => pos.saturating_sub(w - 1),
            _ => 0,
        };
        let active_len = attend_len.saturating_sub(start_t);
        let scale = match attn_scale {
            Some(s) if s.is_finite() && s > 0.0 => s,
            _ => 1.0 / (k_head_dim.max(1) as f32).sqrt(),
        };

        if self.use_gpu
            && cfg.precision == KvCachePrecision::F16
            && k_head_dim <= 640
            && v_head_dim <= 640
            && active_len >= 4096
            && let Some(cuda) = self.cuda_accelerator()
            && let (Some(k_bytes), Some(v_bytes)) = (
                kv_cache.layer_k_bytes(layer_idx, attend_len),
                kv_cache.layer_v_bytes(layer_idx, attend_len),
            )
            && cuda
                .flash_attention_nextgen_f16(
                    q,
                    k_bytes,
                    v_bytes,
                    n_heads,
                    n_kv_heads,
                    k_head_dim,
                    v_head_dim,
                    cfg.n_kv_heads * cfg.head_dim,
                    cfg.head_dim,
                    start_t,
                    attend_len,
                    scale,
                    logit_softcap,
                    sinks,
                    out,
                )
                .is_ok()
        {
            self.flash_attn_calls.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }

        kv_cache.compute_flash_attention_gqa_ext_with_positions(
            layer_idx,
            pos,
            q,
            n_heads,
            n_kv_heads,
            k_head_dim,
            v_head_dim,
            logit_softcap,
            sliding_window,
            attn_scale,
            sinks,
            None,
            self.decode_threads,
            out,
        )?;
        self.flash_attn_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Sparse-indexed online-softmax attention over explicit KV positions (`qsa_select_positions` / `dsa_select_positions`).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_gqa_sparse(
        &self,
        kv_cache: &KvCache,
        layer_idx: usize,
        pos: usize,
        q: &[f32],
        n_heads: usize,
        n_kv_heads: usize,
        k_head_dim: usize,
        v_head_dim: usize,
        logit_softcap: Option<f32>,
        sliding_window: Option<usize>,
        attn_scale: Option<f32>,
        sinks: Option<&[f32]>,
        selected_positions: Option<&[usize]>,
        out: &mut [f32],
    ) -> Result<()> {
        if selected_positions.is_none() {
            return self.flash_attention_gqa_ext(
                kv_cache,
                layer_idx,
                pos,
                q,
                n_heads,
                n_kv_heads,
                k_head_dim,
                v_head_dim,
                logit_softcap,
                sliding_window,
                attn_scale,
                sinks,
                out,
            );
        }
        kv_cache.compute_flash_attention_gqa_ext_with_positions(
            layer_idx,
            pos,
            q,
            n_heads,
            n_kv_heads,
            k_head_dim,
            v_head_dim,
            logit_softcap,
            sliding_window,
            attn_scale,
            sinks,
            selected_positions,
            self.decode_threads,
            out,
        )?;
        self.flash_attn_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Returns `true` if `ty` has a native GPU compute kernel (CUDA, Metal, or Vulkan) available on this engine.
    #[inline]
    pub fn supports_gpu_type(&self, ty: GgmlType) -> bool {
        if !self.use_gpu {
            return false;
        }
        if self.cuda_accelerator().is_some_and(|c| c.supports_type(ty)) {
            return true;
        }
        if self.rocm.as_ref().is_some_and(|r| r.supports_type(ty)) {
            return true;
        }
        #[cfg(target_os = "macos")]
        if self.metal.as_ref().is_some_and(|m| m.supports_type(ty)) {
            return true;
        }
        self.vulkan.as_ref().is_some_and(|v| v.supports_type(ty))
    }

    /// Allocates GPU-resident FP16/Q8 KV-cache buffers in physical VRAM for zero-sync Transformer execution.
    pub fn init_gpu_resident_kv(
        &self,
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
    ) -> bool {
        self.init_gpu_resident_kv_masked(n_layers, n_kv_heads, head_dim, max_seq_len, None)
    }

    /// Allocates GPU-resident FP16/Q8 KV-cache buffers only for attention layers where `kv_layer_mask[l]` is `true`
    /// (avoiding wasted VRAM on linear-recurrent / DeltaNet layers).
    pub fn init_gpu_resident_kv_masked(
        &self,
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
        kv_layer_mask: Option<&[bool]>,
    ) -> bool {
        self.init_gpu_resident_kv_masked_ex(
            n_layers,
            n_kv_heads,
            head_dim,
            max_seq_len,
            kv_layer_mask,
            false,
        )
    }

    /// Allocates GPU-resident FP16/Q8 KV-cache buffers only for attention layers where `kv_layer_mask[l]` is `true`
    /// with optional `force_f16_kv` for extended attention features (logit softcap / custom scale / sliding window).
    pub fn init_gpu_resident_kv_masked_ex(
        &self,
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
        kv_layer_mask: Option<&[bool]>,
        force_f16_kv: bool,
    ) -> bool {
        if !self.use_gpu {
            return false;
        }
        self.cuda_accelerator().is_some_and(|c| {
            c.init_gpu_resident_kv_masked_ex(
                n_layers,
                n_kv_heads,
                head_dim,
                max_seq_len,
                kv_layer_mask,
                force_f16_kv,
            )
        })
    }

    /// Allocates GPU-resident KV-cache using explicit [`crate::cuda::GpuKvMode`].
    pub fn init_gpu_resident_kv_with_mode(
        &self,
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
        kv_layer_mask: Option<&[bool]>,
        mode: crate::cuda::GpuKvMode,
    ) -> bool {
        if !self.use_gpu {
            return false;
        }
        self.cuda_accelerator().is_some_and(|c| {
            c.init_gpu_resident_kv_with_mode(
                n_layers,
                n_kv_heads,
                head_dim,
                max_seq_len,
                kv_layer_mask,
                mode,
            )
        })
    }

    /// Returns the active GPU-resident KV-cache storage mode (`F16`, `Q8_0`, `Q4_0`, or `TurboQuant`).
    pub fn gpu_resident_kv_mode(&self) -> crate::cuda::GpuKvMode {
        self.cuda_accelerator()
            .map_or(crate::cuda::GpuKvMode::F16, |c| c.gpu_resident_kv_mode())
    }

    /// Returns `true` if GPU-resident KV-cache is active on this engine.
    pub fn has_gpu_resident_kv(&self) -> bool {
        self.use_gpu
            && self
                .cuda_accelerator()
                .is_some_and(|c| c.has_gpu_resident_kv())
    }

    /// Total bytes allocated in VRAM for the GPU-resident FP16 KV-cache.
    pub fn gpu_resident_kv_bytes(&self) -> usize {
        self.cuda_accelerator()
            .map_or(0, |c| c.gpu_resident_kv_bytes())
    }

    /// Maximum total KV positions allocated in VRAM for GPU-resident execution.
    pub fn gpu_resident_kv_max_seq_len(&self) -> usize {
        self.cuda_accelerator()
            .map_or(0, |c| c.gpu_resident_kv_max_seq_len())
    }

    /// Synchronizes GPU-resident FP16 KV-cache (`0..seq_len`) down to host [`crate::KvCache`].
    pub fn gpu_sync_kv_to_host(&self, kv_cache: &mut crate::KvCache, seq_len: usize) -> Result<()> {
        let cuda = self.cuda_accelerator().ok_or(ComputeError::InvalidConfig(
            "gpu_sync_kv_to_host requires active CUDA accelerator",
        ))?;
        cuda.gpu_sync_kv_to_host(kv_cache, seq_len)
    }

    /// Synchronizes a restored host [`crate::KvCache`] back up into GPU-resident FP16 VRAM.
    pub fn gpu_sync_kv_from_host(&self, kv_cache: &crate::KvCache) -> Result<()> {
        let cuda = self.cuda_accelerator().ok_or(ComputeError::InvalidConfig(
            "gpu_sync_kv_from_host requires active CUDA accelerator",
        ))?;
        cuda.gpu_sync_kv_from_host(kv_cache)
    }

    /// Starts a zero-sync GPU-resident forward pass by uploading `hidden_batch` asynchronously to VRAM.
    pub fn gpu_begin_forward(
        &self,
        hidden_batch: &[f32],
        batch_size: usize,
        hidden_dim: usize,
    ) -> Result<()> {
        let cuda = self.cuda_accelerator().ok_or(ComputeError::InvalidConfig(
            "GPU-resident forward requires active CUDA accelerator",
        ))?;
        cuda.gpu_begin_forward(hidden_batch, batch_size, hidden_dim)
    }

    /// Replays a captured full-model single-token decode CUDA Graph (all layers + LM head in ONE launch).
    pub fn gpu_try_replay_decode_graph(
        &self,
        hidden_in_out: &mut [f32],
        pos: usize,
        logits_out: &mut [f32],
    ) -> Result<bool> {
        let Some(cuda) = self.cuda_accelerator() else {
            return Ok(false);
        };
        cuda.gpu_try_replay_decode_graph(hidden_in_out, pos, logits_out)
    }

    /// Replays a captured full-model decode CUDA Graph for pure greedy decode and downloads ONLY
    /// the 4-byte winning token ID computed on-GPU (`d_argmax_tok`).
    pub fn gpu_try_replay_decode_graph_argmax(
        &self,
        hidden_in: &[f32],
        pos: usize,
    ) -> Result<Option<u32>> {
        let Some(cuda) = self.cuda_accelerator() else {
            return Ok(None);
        };
        cuda.gpu_try_replay_decode_graph_argmax(hidden_in, pos)
    }

    /// Downloads the final resident `d_logits` vector back to `logits_out` (used once at the end
    /// of greedy in-graph decode loops so `last_logits()` remains exact).
    pub fn gpu_download_last_logits(&self, logits_out: &mut [f32]) -> Result<bool> {
        let Some(cuda) = self.cuda_accelerator() else {
            return Ok(false);
        };
        cuda.gpu_download_last_logits(logits_out)
    }

    /// Begins capturing a full-model single-token decode CUDA Graph across all layers + LM head.
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_begin_decode_graph_capture(
        &self,
        hidden_in: &[f32],
        pos: usize,
        hidden_dim: usize,
        q_dim: usize,
        kv_dim: usize,
        ffn_dim: usize,
        vocab_size: usize,
    ) -> Result<bool> {
        let Some(cuda) = self.cuda_accelerator() else {
            return Ok(false);
        };
        cuda.gpu_begin_decode_graph_capture(
            hidden_in,
            pos,
            hidden_dim,
            q_dim,
            kv_dim,
            ffn_dim,
            vocab_size,
        )
    }

    /// Finishes full-model decode CUDA Graph capture, instantiates, launches it once, and downloads outputs.
    pub fn gpu_finish_decode_graph_capture(
        &self,
        hidden_dim: usize,
        hidden_out: &mut [f32],
        lm_head: GpuLmHeadParams<'_>,
    ) -> Result<bool> {
        let Some(cuda) = self.cuda_accelerator() else {
            return Ok(false);
        };
        cuda.gpu_finish_decode_graph_capture(hidden_dim, hidden_out, lm_head)
    }

    /// Invalidates any captured full-model decode CUDA Graph.
    pub fn gpu_invalidate_decode_graph(&self) {
        if let Some(cuda) = self.cuda_accelerator() {
            cuda.gpu_invalidate_decode_graph();
        }
    }

    /// Returns `(graph_captures, graph_launches)` telemetry for CUDA Graph accelerated decode.
    pub fn cuda_graph_stats(&self) -> (u64, u64) {
        self.cuda_accelerator()
            .map_or((0, 0), |c| c.cuda_graph_stats())
    }

    /// Executes Softmax/Sigmoid + optional bias + Top-K expert routing on GPU (`n_experts <= 256`).
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_route_moe_topk(
        &self,
        router_logits: &[f32],
        exp_probs_bias: Option<&[f32]>,
        batch_size: usize,
        n_experts: usize,
        top_k: usize,
        gating_mode: u32,
        normalize_weights: bool,
        weight_scale: f32,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let cuda = self.cuda_accelerator().ok_or(ComputeError::InvalidConfig(
            "gpu_route_moe_topk requires active CUDA accelerator",
        ))?;
        cuda.gpu_route_moe_topk(
            router_logits,
            exp_probs_bias,
            batch_size,
            n_experts,
            top_k,
            gating_mode,
            normalize_weights,
            weight_scale,
        )
    }

    /// Queues a full dense Transformer decoder layer directly in GPU VRAM with zero stream syncs.
    pub fn gpu_forward_dense_layer(&self, params: &GpuDenseLayerParams<'_>) -> Result<()> {
        self.gpu_forward_dense_layer_with_kv_offset(params, 0)
    }

    /// Queues a dense GPU-resident Transformer layer writing/reading KV-cache at `kv_base_offset`.
    pub fn gpu_forward_dense_layer_with_kv_offset(
        &self,
        params: &GpuDenseLayerParams<'_>,
        kv_base_offset: usize,
    ) -> Result<()> {
        let cuda = self.cuda_accelerator().ok_or(ComputeError::InvalidConfig(
            "GPU-resident forward requires active CUDA accelerator",
        ))?;
        let start = Instant::now();
        cuda.gpu_forward_dense_layer_with_kv_offset(params, kv_base_offset)?;
        let b = params.batch_size as u64;
        let layer_ops = ((params.wq.n_rows * params.wq.n_cols)
            + (params.wk.n_rows * params.wk.n_cols)
            + (params.wv.n_rows * params.wv.n_cols)
            + (params.wo.n_rows * params.wo.n_cols)
            + (params.w_gate.n_rows * params.w_gate.n_cols)
            + (params.w_up.n_rows * params.w_up.n_cols)
            + (params.w_down.n_rows * params.w_down.n_cols)) as u64;
        self.matvec_calls.fetch_add(7, Ordering::Relaxed);
        self.flash_attn_calls.fetch_add(b, Ordering::Relaxed);
        self.total_flops
            .fetch_add(layer_ops.saturating_mul(b).saturating_mul(2), Ordering::Relaxed);
        self.total_matvec_ns.fetch_add(
            start.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
        Ok(())
    }

    /// Queues a complete Gated DeltaNet GPU-resident layer directly in VRAM with zero intermediate syncs.
    pub fn gpu_forward_deltanet_layer(&self, params: &GpuDeltaNetLayerParams<'_>) -> Result<()> {
        let cuda = self.cuda_accelerator().ok_or(ComputeError::InvalidConfig(
            "GPU-resident DeltaNet forward requires active CUDA accelerator",
        ))?;
        let start = Instant::now();
        cuda.gpu_forward_deltanet_layer(params)?;
        let b = params.batch_size as u64;
        let qkv_ops = params.wqkv_or_fused.n_rows * params.wqkv_or_fused.n_cols
            + params.w_gate_z.map_or(0, |m| m.n_rows * m.n_cols);
        let ba_ops = params.w_beta_or_fused.n_rows * params.w_beta_or_fused.n_cols
            + params.w_alpha.map_or(0, |m| m.n_rows * m.n_cols);
        let layer_ops = (qkv_ops
            + ba_ops
            + (params.ssm_out.n_rows * params.ssm_out.n_cols)
            + (params.w_gate.n_rows * params.w_gate.n_cols)
            + (params.w_up.n_rows * params.w_up.n_cols)
            + (params.w_down.n_rows * params.w_down.n_cols)) as u64;
        self.matvec_calls.fetch_add(6, Ordering::Relaxed);
        self.total_flops
            .fetch_add(layer_ops.saturating_mul(b).saturating_mul(2), Ordering::Relaxed);
        self.total_matvec_ns.fetch_add(
            start.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
        Ok(())
    }

    /// Zeroes GPU-resident Gated DeltaNet recurrent states so a new sequence begins cleanly.
    pub fn gpu_clear_recurrent_state(&self) {
        if let Some(cuda) = self.cuda_accelerator() {
            cuda.gpu_clear_recurrent_state();
        }
    }

    /// Executes GPU-resident Attention + Pre-FFN RMSNorm + Router projection on VRAM `d_hidden`,
    /// returning `[batch_size, n_experts]` logits cleanly in `router_logits_out`.
    pub fn gpu_forward_moe_attn_and_router(
        &self,
        params: &GpuMoeAttnRouterParams<'_>,
        router_logits_out: &mut [f32],
    ) -> Result<()> {
        self.gpu_forward_moe_attn_and_router_ex(params, router_logits_out, None)
    }

    /// Extended MoE Attention + Router forward that also optionally evaluates `FfnGateInpShexp`.
    pub fn gpu_forward_moe_attn_and_router_ex(
        &self,
        params: &GpuMoeAttnRouterParams<'_>,
        router_logits_out: &mut [f32],
        shexp_scales_out: Option<&mut [f32]>,
    ) -> Result<()> {
        let cuda = self.cuda_accelerator().ok_or(ComputeError::InvalidConfig(
            "GPU-resident MoE requires active CUDA accelerator",
        ))?;
        let start = Instant::now();
        cuda.gpu_forward_moe_attn_and_router_ex(params, router_logits_out, shexp_scales_out)?;
        let b = params.batch_size as u64;
        let ops = ((params.wq.n_rows * params.wq.n_cols)
            + (params.wk.n_rows * params.wk.n_cols)
            + (params.wv.n_rows * params.wv.n_cols)
            + (params.wo.n_rows * params.wo.n_cols)
            + (params.w_router.n_rows * params.w_router.n_cols)) as u64;
        self.matvec_calls.fetch_add(5, Ordering::Relaxed);
        self.flash_attn_calls.fetch_add(b, Ordering::Relaxed);
        self.total_flops
            .fetch_add(ops.saturating_mul(b).saturating_mul(2), Ordering::Relaxed);
        self.total_matvec_ns.fetch_add(
            start.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
        Ok(())
    }

    /// Executes GPU-resident Gated DeltaNet Attention + Pre-FFN RMSNorm + Router + optional `FfnGateInpShexp`.
    pub fn gpu_forward_deltanet_attn_and_router(
        &self,
        params: &GpuDeltaNetMoeRouterParams<'_>,
        router_logits_out: &mut [f32],
        shexp_scales_out: Option<&mut [f32]>,
    ) -> Result<()> {
        let cuda = self.cuda_accelerator().ok_or(ComputeError::InvalidConfig(
            "GPU-resident DeltaNet MoE requires active CUDA accelerator",
        ))?;
        let start = Instant::now();
        cuda.gpu_forward_deltanet_attn_and_router(params, router_logits_out, shexp_scales_out)?;
        let b = params.batch_size as u64;
        let qkv_ops = params.wqkv_or_fused.n_rows * params.wqkv_or_fused.n_cols
            + params.w_gate_z.map_or(0, |m| m.n_rows * m.n_cols);
        let ba_ops = params.w_beta_or_fused.n_rows * params.w_beta_or_fused.n_cols
            + params.w_alpha.map_or(0, |m| m.n_rows * m.n_cols);
        let ops = (qkv_ops
            + ba_ops
            + (params.ssm_out.n_rows * params.ssm_out.n_cols)
            + (params.w_router.n_rows * params.w_router.n_cols)) as u64;
        self.matvec_calls.fetch_add(4, Ordering::Relaxed);
        self.total_flops
            .fetch_add(ops.saturating_mul(b).saturating_mul(2), Ordering::Relaxed);
        self.total_matvec_ns.fetch_add(
            start.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
        Ok(())
    }

    /// Begins a GPU-fused / GPU-resident MoE Top-K expert FFN pass (`d_moe_accum = 0`).
    pub fn gpu_begin_moe_ffn_resident(
        &self,
        batch_size: usize,
        hidden_dim: usize,
        host_normed_in: Option<&[f32]>,
    ) -> Result<()> {
        let cuda = self.cuda_accelerator().ok_or(ComputeError::InvalidConfig(
            "GPU MoE FFN requires active CUDA accelerator",
        ))?;
        cuda.gpu_begin_moe_ffn_resident(batch_size, hidden_dim, host_normed_in)
    }

    /// Attempts O(1) zero-hash execution of a pre-pinned `VramHot` MoE expert directly in VRAM.
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_try_accumulate_packed_moe_expert_resident(
        &self,
        layer_idx: u32,
        expert_id: u32,
        batch_size: usize,
        hidden_dim: usize,
        token_indices: Option<&[u32]>,
        weights: &[f32],
    ) -> Result<bool> {
        let Some(cuda) = self.cuda_accelerator() else {
            return Ok(false);
        };
        let ran = cuda.gpu_try_accumulate_packed_moe_expert_resident(
            layer_idx,
            expert_id,
            batch_size,
            hidden_dim,
            token_indices,
            weights,
        )?;
        if ran {
            self.matvec_calls.fetch_add(3, Ordering::Relaxed);
        }
        Ok(ran)
    }

    /// Accumulates one active SwiGLU expert on GPU (`gate + up -> swiglu -> down -> weighted accum`)
    /// directly in VRAM with zero intermediate syncs.
    #[allow(clippy::too_many_arguments)]
    pub fn gpu_accumulate_moe_expert_resident(
        &self,
        batch_size: usize,
        hidden_dim: usize,
        w_gate: crate::cuda::GpuMatrixRef<'_>,
        w_up: crate::cuda::GpuMatrixRef<'_>,
        w_down: crate::cuda::GpuMatrixRef<'_>,
        token_indices: Option<&[u32]>,
        weights: &[f32],
    ) -> Result<()> {
        let cuda = self.cuda_accelerator().ok_or(ComputeError::InvalidConfig(
            "GPU MoE expert requires active CUDA accelerator",
        ))?;
        let start = Instant::now();
        cuda.gpu_accumulate_moe_expert_resident(
            batch_size,
            hidden_dim,
            w_gate,
            w_up,
            w_down,
            token_indices,
            weights,
        )?;
        let k_tok = token_indices.map_or(1, |ids| ids.len()) as u64;
        let ops = ((w_gate.n_rows * w_gate.n_cols)
            + (w_up.n_rows * w_up.n_cols)
            + (w_down.n_rows * w_down.n_cols)) as u64;
        self.matvec_calls.fetch_add(3, Ordering::Relaxed);
        self.total_flops
            .fetch_add(ops.saturating_mul(k_tok).saturating_mul(2), Ordering::Relaxed);
        self.total_matvec_ns.fetch_add(
            start.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
        Ok(())
    }

    /// Finishes a GPU-fused / GPU-resident MoE Top-K expert pass.
    pub fn gpu_finish_moe_ffn_resident(
        &self,
        batch_size: usize,
        hidden_dim: usize,
        host_out: Option<&mut [f32]>,
    ) -> Result<()> {
        let cuda = self.cuda_accelerator().ok_or(ComputeError::InvalidConfig(
            "GPU MoE finish requires active CUDA accelerator",
        ))?;
        cuda.gpu_finish_moe_ffn_resident(batch_size, hidden_dim, host_out)
    }

    /// Queues a GPU-resident multi-slot batched Transformer layer across `slot_positions.len()` concurrent users.
    pub fn gpu_forward_dense_layer_multi_slot(
        &self,
        params: &GpuDenseLayerParams<'_>,
        slot_kv_bases: &[usize],
        slot_positions: &[usize],
    ) -> Result<()> {
        let cuda = self.cuda_accelerator().ok_or(ComputeError::InvalidConfig(
            "GPU-resident multi-slot forward requires active CUDA accelerator",
        ))?;
        cuda.gpu_forward_dense_layer_multi_slot(params, slot_kv_bases, slot_positions)
    }

    /// Queues a GPU-resident PagedAttention batched Transformer layer across concurrent slots.
    pub fn gpu_forward_dense_layer_paged(
        &self,
        params: &GpuDenseLayerParams<'_>,
        slot_block_tables: &[&[u32]],
        slot_start_positions: &[usize],
        slot_token_counts: &[usize],
    ) -> Result<()> {
        let cuda = self.cuda_accelerator().ok_or(ComputeError::InvalidConfig(
            "GPU-resident paged forward requires active CUDA accelerator",
        ))?;
        cuda.gpu_forward_dense_layer_paged(
            params,
            slot_block_tables,
            slot_start_positions,
            slot_token_counts,
        )
    }

    /// Copies a physical 16-token KV VRAM block (`src_block -> dst_block`) across all layers for CoW.
    pub fn gpu_copy_kv_block(&self, src_block: u32, dst_block: u32) -> Result<()> {
        let cuda = self.cuda_accelerator().ok_or(ComputeError::InvalidConfig(
            "GPU KV block copy requires active CUDA accelerator",
        ))?;
        cuda.gpu_copy_kv_block(src_block, dst_block)
    }

    /// Finalizes a GPU-resident multi-slot decode step computing all slots' LM head logits in one pass.
    pub fn gpu_finish_forward_multi_lm(
        &self,
        batch_size: usize,
        hidden_dim: usize,
        hidden_out: &mut [f32],
        lm_head: GpuLmHeadParams<'_>,
    ) -> Result<()> {
        let cuda = self.cuda_accelerator().ok_or(ComputeError::InvalidConfig(
            "GPU-resident multi-slot forward requires active CUDA accelerator",
        ))?;
        cuda.gpu_finish_forward_multi_lm(batch_size, hidden_dim, hidden_out, lm_head)
    }

    /// Completes a GPU-resident forward pass with optional on-GPU LM head and a single stream sync.
    ///
    /// When a giant `lm_head` (`>= 64 MiB`, e.g., Qwen3 152K vocab `487 MiB`) cannot fit in VRAM
    /// cache and the host has >= 4 physical CPU decode cores (AVX-512/AVX2/NEON), executes final
    /// RMSNorm + LM Head directly out of System RAM (~40 GB/s) instead of streaming 487 MiB over
    /// PCIe (~10 GB/s) on every single token!
    pub fn gpu_finish_forward(
        &self,
        batch_size: usize,
        hidden_dim: usize,
        hidden_out: &mut [f32],
        lm_head: Option<GpuLmHeadParams<'_>>,
    ) -> Result<()> {
        let cuda = self.cuda_accelerator().ok_or(ComputeError::InvalidConfig(
            "GPU-resident forward requires active CUDA accelerator",
        ))?;
        let lm_ops = lm_head
            .as_ref()
            .map(|lm| (lm.lm_head.n_rows * lm.lm_head.n_cols) as u64);
        let start = Instant::now();

        let offload_lm_to_cpu = lm_head.as_ref().is_some_and(|lm| {
            lm.lm_head.bytes.len() >= 64 * 1024 * 1024
                && self.decode_threads >= 4
                && !cuda.can_keep_weight_in_vram(lm.lm_head.bytes)
        });

        if offload_lm_to_cpu && let Some(lm) = lm_head {
            cuda.gpu_finish_forward(batch_size, hidden_dim, hidden_out, None)?;
            let last_hidden = if hidden_out.len() == batch_size.saturating_mul(hidden_dim) {
                &hidden_out[(batch_size - 1) * hidden_dim..batch_size * hidden_dim]
            } else {
                &*hidden_out
            };
            let mut norm_w = vec![0.0f32; hidden_dim];
            crate::quant::dequantize_row(
                lm.output_norm.bytes,
                lm.output_norm.ggml_type,
                &mut norm_w,
            )?;
            let mut normed = vec![0.0f32; hidden_dim];
            crate::ops::rms_norm(&mut normed, last_hidden, &norm_w, lm.eps)?;
            let row_stride = row_byte_size(lm.lm_head.ggml_type, hidden_dim)?;
            let n_rows = lm.lm_head.n_rows;
            if let Some(pool) = &self.pool {
                let workers = self.num_threads.max(self.decode_threads).max(1);
                pool.execute_matvec(
                    lm.lm_head.bytes,
                    lm.lm_head.ggml_type,
                    n_rows,
                    hidden_dim,
                    row_stride,
                    &normed,
                    lm.logits_out,
                    1,
                    workers,
                );
            } else {
                for (r, slot) in lm.logits_out.iter_mut().enumerate() {
                    let row = &lm.lm_head.bytes[r * row_stride..(r + 1) * row_stride];
                    *slot = vec_dot_row_unchecked(row, lm.lm_head.ggml_type, &normed);
                }
            }
            if let Some(cap) = lm.final_logit_softcap && cap > 0.0 {
                crate::ops::softcap_logits_inplace(lm.logits_out, cap);
            }
        } else {
            cuda.gpu_finish_forward(batch_size, hidden_dim, hidden_out, lm_head)?;
        }

        if let Some(ops) = lm_ops {
            self.matvec_calls.fetch_add(1, Ordering::Relaxed);
            self.total_flops
                .fetch_add(ops.saturating_mul(2), Ordering::Relaxed);
        }
        self.total_matvec_ns.fetch_add(
            start.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
        Ok(())
    }

    /// Snapshot of cumulative compute kernel telemetry.
    pub fn telemetry(&self) -> ComputeTelemetry {
        ComputeTelemetry {
            matvec_calls: self.matvec_calls.load(Ordering::Relaxed),
            flash_attn_calls: self.flash_attn_calls.load(Ordering::Relaxed),
            total_flops: self.total_flops.load(Ordering::Relaxed),
            total_matvec_duration: Duration::from_nanos(
                self.total_matvec_ns.load(Ordering::Relaxed),
            ),
        }
    }

    /// Resets telemetry counters to zero.
    pub fn reset_telemetry(&self) {
        self.matvec_calls.store(0, Ordering::Relaxed);
        self.flash_attn_calls.store(0, Ordering::Relaxed);
        self.total_flops.store(0, Ordering::Relaxed);
        self.total_matvec_ns.store(0, Ordering::Relaxed);
    }
}

/// Detects physical CPU core count (excluding SMT / Hyper-Threading siblings) using zero-dependency
/// native OS queries so memory-bandwidth-bound decode avoids SMT cache thrashing.
pub fn detect_physical_cpu_cores(logical_fallback: usize) -> usize {
    let fallback = logical_fallback.max(1);

    #[cfg(target_os = "windows")]
    {
        const RELATION_PROCESSOR_CORE: u32 = 0;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetLogicalProcessorInformationEx(
                relationship_type: u32,
                buffer: *mut u8,
                returned_length: *mut u32,
            ) -> i32;
        }

        let mut needed: u32 = 0;
        unsafe {
            GetLogicalProcessorInformationEx(
                RELATION_PROCESSOR_CORE,
                std::ptr::null_mut(),
                &mut needed,
            );
        }
        if (8..=4 * 1024 * 1024).contains(&needed) {
            let mut buf = vec![0u8; needed as usize];
            let mut len = needed;
            let ok = unsafe {
                GetLogicalProcessorInformationEx(
                    RELATION_PROCESSOR_CORE,
                    buf.as_mut_ptr(),
                    &mut len,
                )
            };
            if ok != 0 && (len as usize) <= buf.len() {
                let total = len as usize;
                let mut off = 0usize;
                let mut cores = 0usize;
                while off + 8 <= total {
                    let rel =
                        u32::from_ne_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
                    let rec_size = u32::from_ne_bytes([
                        buf[off + 4],
                        buf[off + 5],
                        buf[off + 6],
                        buf[off + 7],
                    ]) as usize;
                    if rec_size < 8 || off + rec_size > total {
                        break;
                    }
                    if rel == RELATION_PROCESSOR_CORE {
                        cores += 1;
                    }
                    off += rec_size;
                }
                if cores > 0 {
                    return cores.min(fallback);
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
            let mut pairs = std::collections::HashSet::<(u32, u32)>::new();
            let mut phys_id: Option<u32> = None;
            let mut core_id: Option<u32> = None;
            let mut cpu_cores_field: Option<usize> = None;
            for line in text.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    if let (Some(p), Some(c)) = (phys_id.take(), core_id.take()) {
                        pairs.insert((p, c));
                    }
                    continue;
                }
                if let Some((k, v)) = trimmed.split_once(':') {
                    match k.trim() {
                        "physical id" => phys_id = v.trim().parse::<u32>().ok(),
                        "core id" => core_id = v.trim().parse::<u32>().ok(),
                        "cpu cores" if cpu_cores_field.is_none() => {
                            cpu_cores_field = v.trim().parse::<usize>().ok();
                        }
                        _ => {}
                    }
                }
            }
            if let (Some(p), Some(c)) = (phys_id, core_id) {
                pairs.insert((p, c));
            }
            if !pairs.is_empty() {
                return pairs.len().max(1).min(fallback);
            }
            if let Some(c) = cpu_cores_field.filter(|&c| c > 0) {
                return c.min(fallback);
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("sysctl")
            .args(["-n", "hw.physicalcpu"])
            .output()
            && out.status.success()
            && let Ok(s) = std::str::from_utf8(&out.stdout)
            && let Ok(c) = s.trim().parse::<usize>()
            && c > 0
        {
            return c.min(fallback);
        }
    }

    fallback
}
