//! Multi-threaded CPU SIMD compute engine and telemetry.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use cipanion_core::GgmlType;

use crate::error::{ComputeError, Result};
use crate::quant::{row_byte_size, vec_dot_row_unchecked};

/// Detected CPU SIMD instruction set acceleration path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdIsa {
    Scalar,
    Avx2Fma,
    Neon,
}

impl SimdIsa {
    /// Detects the best SIMD instruction set available on the current CPU at runtime.
    pub fn detect() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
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
            Self::Neon => f.write_str("ARM64 NEON"),
        }
    }
}

/// Configuration for [`ComputeEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputeConfig {
    /// Worker thread count for row-sharded quantized matvec (`0` = auto-detect CPU cores).
    pub num_threads: usize,
    /// Minimum multiply-add element count (`n_rows * n_cols`) before fanning out across threads.
    pub parallel_min_ops: usize,
}

impl Default for ComputeConfig {
    fn default() -> Self {
        Self {
            num_threads: 0,
            parallel_min_ops: 65_536,
        }
    }
}

/// Snapshot of cumulative compute kernel execution metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ComputeTelemetry {
    pub matvec_calls: u64,
    pub total_flops: u64,
    pub total_matvec_duration: Duration,
}

/// Multi-threaded CPU SIMD compute engine executing fused quantized matrix-vector projections.
pub struct ComputeEngine {
    num_threads: usize,
    parallel_min_ops: usize,
    simd_isa: SimdIsa,
    matvec_calls: AtomicU64,
    total_flops: AtomicU64,
    total_matvec_ns: AtomicU64,
}

impl ComputeEngine {
    /// Creates a new compute engine using `cfg`.
    pub fn new(cfg: ComputeConfig) -> Self {
        let detected_threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let num_threads = if cfg.num_threads == 0 {
            detected_threads
        } else {
            cfg.num_threads
        };

        Self {
            num_threads: num_threads.max(1),
            parallel_min_ops: cfg.parallel_min_ops,
            simd_isa: SimdIsa::detect(),
            matvec_calls: AtomicU64::new(0),
            total_flops: AtomicU64::new(0),
            total_matvec_ns: AtomicU64::new(0),
        }
    }

    #[inline]
    pub const fn num_threads(&self) -> usize {
        self.num_threads
    }

    #[inline]
    pub const fn simd_isa(&self) -> SimdIsa {
        self.simd_isa
    }

    /// Computes `out = W * x` where `W` is stored in GGML row-major quantized format
    /// with shape `[n_cols (inner), n_rows (outer)]`.
    ///
    /// Automatically shards rows across worker threads when `n_rows * n_cols >= parallel_min_ops`.
    pub fn matvec(
        &self,
        weight_bytes: &[u8],
        weight_type: GgmlType,
        n_rows: usize,
        n_cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        if x.len() != n_cols {
            return Err(ComputeError::DimensionMismatch {
                context: "ComputeEngine::matvec input x",
                expected: n_cols,
                actual: x.len(),
            });
        }
        if out.len() != n_rows {
            return Err(ComputeError::DimensionMismatch {
                context: "ComputeEngine::matvec output",
                expected: n_rows,
                actual: out.len(),
            });
        }

        let row_stride = row_byte_size(weight_type, n_cols)?;
        let expected_bytes = n_rows
            .checked_mul(row_stride)
            .ok_or(ComputeError::InvalidConfig("matvec weight byte size overflow"))?;
        if weight_bytes.len() != expected_bytes {
            return Err(ComputeError::InvalidBufferSize {
                context: "ComputeEngine::matvec weight_bytes",
                expected: expected_bytes,
                actual: weight_bytes.len(),
            });
        }

        let start = Instant::now();
        let ops = n_rows.saturating_mul(n_cols);

        if self.num_threads > 1 && n_rows >= 8 && ops >= self.parallel_min_ops {
            let threads = self.num_threads.min(n_rows);
            let rows_per_chunk = n_rows.div_ceil(threads);
            let bytes_per_chunk = rows_per_chunk * row_stride;

            thread::scope(|s| {
                for (out_chunk, w_chunk) in out
                    .chunks_mut(rows_per_chunk)
                    .zip(weight_bytes.chunks(bytes_per_chunk))
                {
                    s.spawn(move || {
                        for (r, slot) in out_chunk.iter_mut().enumerate() {
                            let row = &w_chunk[r * row_stride..(r + 1) * row_stride];
                            *slot = vec_dot_row_unchecked(row, weight_type, x);
                        }
                    });
                }
            });
        } else {
            for (r, slot) in out.iter_mut().enumerate() {
                let row = &weight_bytes[r * row_stride..(r + 1) * row_stride];
                *slot = vec_dot_row_unchecked(row, weight_type, x);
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

    /// Snapshot of cumulative compute kernel telemetry.
    pub fn telemetry(&self) -> ComputeTelemetry {
        ComputeTelemetry {
            matvec_calls: self.matvec_calls.load(Ordering::Relaxed),
            total_flops: self.total_flops.load(Ordering::Relaxed),
            total_matvec_duration: Duration::from_nanos(
                self.total_matvec_ns.load(Ordering::Relaxed),
            ),
        }
    }

    /// Resets telemetry counters to zero.
    pub fn reset_telemetry(&self) {
        self.matvec_calls.store(0, Ordering::Relaxed);
        self.total_flops.store(0, Ordering::Relaxed);
        self.total_matvec_ns.store(0, Ordering::Relaxed);
    }
}
