//! Zero-dependency Multi-GPU Tensor Parallelism (`TP`), dynamic `cublasLt` & `NCCL` probing,
//! and Megatron-style Column-Parallel / Row-Parallel AllReduce primitives.

use std::ffi::c_void;
use std::sync::OnceLock;

use crate::error::{ComputeError, Result};
use crate::ops::silu;

/// Configuration for single-node Multi-GPU Tensor Parallelism.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorParallelConfig {
    pub tp_size: usize,
    pub use_nccl: bool,
}

impl Default for TensorParallelConfig {
    fn default() -> Self {
        Self {
            tp_size: 1,
            use_nccl: true,
        }
    }
}

/// Hardware & dynamic library capability report for workstation/server distributed execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DistributedCapabilities {
    pub gpu_count: usize,
    pub tp_supported: bool,
    pub cublaslt_available: bool,
    pub nccl_available: bool,
}

/// Contiguous `[start, start + len)` shard assignment for one Tensor Parallel rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RankSlice {
    pub rank: usize,
    pub start: usize,
    pub len: usize,
}

/// Validated Megatron-style Tensor Parallel shard plan for Transformer attention & FFN blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TpShardPlan {
    pub tp_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub ffn_dim: usize,
    pub replicated_kv: bool,
    pub head_slices: Vec<RankSlice>,
    pub kv_head_slices: Vec<RankSlice>,
    pub ffn_slices: Vec<RankSlice>,
}

impl TpShardPlan {
    /// Computes head-aligned and FFN-aligned rank shard slices for `tp_size` devices.
    pub fn new(tp_size: usize, n_heads: usize, n_kv_heads: usize, ffn_dim: usize) -> Result<Self> {
        if tp_size == 0 {
            return Err(ComputeError::InvalidConfig("tp_size must be >= 1"));
        }
        if n_heads == 0 || n_kv_heads == 0 || ffn_dim == 0 {
            return Err(ComputeError::InvalidConfig(
                "TpShardPlan dimensions (n_heads, n_kv_heads, ffn_dim) must be > 0",
            ));
        }
        if n_heads % tp_size != 0 {
            return Err(ComputeError::InvalidConfig(
                "n_heads must be divisible by tp_size for head-aligned Tensor Parallelism",
            ));
        }
        if ffn_dim % tp_size != 0 {
            return Err(ComputeError::InvalidConfig(
                "ffn_dim must be divisible by tp_size for FFN Tensor Parallelism",
            ));
        }
        let replicated_kv = if n_kv_heads % tp_size == 0 {
            false
        } else if n_kv_heads < tp_size {
            true
        } else {
            return Err(ComputeError::InvalidConfig(
                "n_kv_heads must be divisible by tp_size or smaller than tp_size (replicated)",
            ));
        };

        let q_per_rank = n_heads / tp_size;
        let ffn_per_rank = ffn_dim / tp_size;
        let mut head_slices = Vec::with_capacity(tp_size);
        let mut kv_head_slices = Vec::with_capacity(tp_size);
        let mut ffn_slices = Vec::with_capacity(tp_size);

        for r in 0..tp_size {
            head_slices.push(RankSlice {
                rank: r,
                start: r * q_per_rank,
                len: q_per_rank,
            });
            ffn_slices.push(RankSlice {
                rank: r,
                start: r * ffn_per_rank,
                len: ffn_per_rank,
            });
            if replicated_kv {
                kv_head_slices.push(RankSlice {
                    rank: r,
                    start: 0,
                    len: n_kv_heads,
                });
            } else {
                let kv_per_rank = n_kv_heads / tp_size;
                kv_head_slices.push(RankSlice {
                    rank: r,
                    start: r * kv_per_rank,
                    len: kv_per_rank,
                });
            }
        }

        Ok(Self {
            tp_size,
            n_heads,
            n_kv_heads,
            ffn_dim,
            replicated_kv,
            head_slices,
            kv_head_slices,
            ffn_slices,
        })
    }
}

type CublasLtCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type CublasLtDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CublasLtMatmulFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *const c_void,
    *mut c_void,
    *const c_void,
    *mut c_void,
    usize,
    *mut c_void,
) -> i32;

/// Optional dynamically resolved NVIDIA `cublasLt` shared library symbols (zero build-time links).
#[allow(dead_code)]
pub struct CublasLtHandle {
    _lib: *mut c_void,
    pub cublas_lt_create: CublasLtCreateFn,
    pub cublas_lt_destroy: CublasLtDestroyFn,
    pub cublas_lt_matmul: CublasLtMatmulFn,
}

unsafe impl Send for CublasLtHandle {}
unsafe impl Sync for CublasLtHandle {}

/// Prober for runtime `cublasLt` availability without failing on consumer machines.
pub struct CublasLtProbe;

impl CublasLtProbe {
    pub fn probe() -> Option<&'static CublasLtHandle> {
        static CACHE: OnceLock<Option<CublasLtHandle>> = OnceLock::new();
        CACHE.get_or_init(Self::try_load).as_ref()
    }

    fn try_load() -> Option<CublasLtHandle> {
        let candidates: &[&[u8]] = if cfg!(target_os = "windows") {
            &[b"cublasLt64_12.dll\0", b"cublasLt64_11.dll\0"]
        } else {
            &[
                b"libcublasLt.so.12\0",
                b"libcublasLt.so.11\0",
                b"libcublasLt.so\0",
            ]
        };
        unsafe {
            let lib = try_load_any_library(candidates)?;
            let create_sym = get_symbol(lib, b"cublasLtCreate\0")?;
            let destroy_sym = get_symbol(lib, b"cublasLtDestroy\0")?;
            let matmul_sym = get_symbol(lib, b"cublasLtMatmul\0")?;
            Some(CublasLtHandle {
                _lib: lib,
                cublas_lt_create: std::mem::transmute::<*mut c_void, CublasLtCreateFn>(create_sym),
                cublas_lt_destroy: std::mem::transmute::<*mut c_void, CublasLtDestroyFn>(
                    destroy_sym,
                ),
                cublas_lt_matmul: std::mem::transmute::<*mut c_void, CublasLtMatmulFn>(matmul_sym),
            })
        }
    }
}

type NcclGetVersionFn = unsafe extern "C" fn(*mut i32) -> i32;
type NcclCommInitAllFn = unsafe extern "C" fn(*mut *mut c_void, i32, *const i32) -> i32;
type NcclAllReduceFn =
    unsafe extern "C" fn(*const c_void, *mut c_void, usize, i32, i32, *mut c_void, *mut c_void) -> i32;
type NcclCommDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;

/// Optional dynamically resolved NVIDIA `NCCL` symbols for high-bandwidth multi-GPU AllReduce.
#[allow(dead_code)]
pub struct NcclHandle {
    _lib: *mut c_void,
    pub version: i32,
    pub nccl_get_version: NcclGetVersionFn,
    pub nccl_comm_init_all: NcclCommInitAllFn,
    pub nccl_all_reduce: NcclAllReduceFn,
    pub nccl_comm_destroy: NcclCommDestroyFn,
}

unsafe impl Send for NcclHandle {}
unsafe impl Sync for NcclHandle {}

/// Prober for runtime `NCCL` availability (falls back to P2P/staged CPU reduction when absent).
pub struct NcclProbe;

impl NcclProbe {
    pub fn probe() -> Option<&'static NcclHandle> {
        static CACHE: OnceLock<Option<NcclHandle>> = OnceLock::new();
        CACHE.get_or_init(Self::try_load).as_ref()
    }

    fn try_load() -> Option<NcclHandle> {
        let candidates: &[&[u8]] = if cfg!(target_os = "windows") {
            &[b"nccl64_2.dll\0"]
        } else {
            &[b"libnccl.so.2\0", b"libnccl.so\0"]
        };
        unsafe {
            let lib = try_load_any_library(candidates)?;
            let get_ver_sym = get_symbol(lib, b"ncclGetVersion\0")?;
            let init_all_sym = get_symbol(lib, b"ncclCommInitAll\0")?;
            let all_reduce_sym = get_symbol(lib, b"ncclAllReduce\0")?;
            let destroy_sym = get_symbol(lib, b"ncclCommDestroy\0")?;
            let nccl_get_version =
                std::mem::transmute::<*mut c_void, NcclGetVersionFn>(get_ver_sym);
            let mut version = 0i32;
            let _ = nccl_get_version(&mut version);
            Some(NcclHandle {
                _lib: lib,
                version,
                nccl_get_version,
                nccl_comm_init_all: std::mem::transmute::<*mut c_void, NcclCommInitAllFn>(
                    init_all_sym,
                ),
                nccl_all_reduce: std::mem::transmute::<*mut c_void, NcclAllReduceFn>(
                    all_reduce_sym,
                ),
                nccl_comm_destroy: std::mem::transmute::<*mut c_void, NcclCommDestroyFn>(
                    destroy_sym,
                ),
            })
        }
    }
}

/// Sums rank-local partial vectors across all ranks in-place (`partials[r][i] -> sum[i]`).
pub fn all_reduce_sum_f32(partials: &[Vec<f32>]) -> Result<Vec<f32>> {
    if partials.is_empty() {
        return Ok(Vec::new());
    }
    let len = partials[0].len();
    for p in partials {
        if p.len() != len {
            return Err(ComputeError::InvalidConfig(
                "all_reduce_sum_f32 rank buffers must have equal length",
            ));
        }
    }
    let mut acc = vec![0.0f32; len];
    for p in partials {
        for (dst, &src) in acc.iter_mut().zip(p.iter()) {
            *dst += src;
        }
    }
    Ok(acc)
}

/// Column-Parallel matrix multiplication across `tp_size` shards:
/// splits `weights` (`[out_dim, in_dim]`) evenly across output rows per rank, returning
/// `tp_size` rank-local slices `[batch, out_dim / tp_size]`.
pub fn tp_column_parallel_matmul_f32(
    weights: &[f32],
    out_dim: usize,
    in_dim: usize,
    x_batch: &[f32],
    batch: usize,
    tp_size: usize,
) -> Result<Vec<Vec<f32>>> {
    if tp_size == 0 || out_dim % tp_size != 0 {
        return Err(ComputeError::InvalidConfig(
            "tp_column_parallel_matmul_f32 out_dim must be divisible by tp_size",
        ));
    }
    if weights.len() != out_dim * in_dim || x_batch.len() != batch * in_dim {
        return Err(ComputeError::InvalidConfig(
            "tp_column_parallel_matmul_f32 dimension mismatch",
        ));
    }
    let local_out = out_dim / tp_size;
    let rank_outputs = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(tp_size);
        for rank in 0..tp_size {
            let row_start = rank * local_out;
            let w_slice = &weights[row_start * in_dim..(row_start + local_out) * in_dim];
            handles.push(s.spawn(move || {
                let mut local = vec![0.0f32; batch * local_out];
                for b in 0..batch {
                    let x = &x_batch[b * in_dim..(b + 1) * in_dim];
                    let out = &mut local[b * local_out..(b + 1) * local_out];
                    for r in 0..local_out {
                        let w_row = &w_slice[r * in_dim..(r + 1) * in_dim];
                        let mut sum = 0.0f32;
                        for (wv, xv) in w_row.iter().zip(x.iter()) {
                            sum += wv * xv;
                        }
                        out[r] = sum;
                    }
                }
                local
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("TP column shard thread panicked"))
            .collect::<Vec<_>>()
    });
    Ok(rank_outputs)
}

/// Row-Parallel matrix multiplication + AllReduce across `tp_size` shards:
/// consumes `tp_size` rank-local input activations `[batch, in_dim / tp_size]` and slices each row
/// of `weights` (`[out_dim, in_dim]`) across columns `[col_start..col_end]`, then reduces sums.
pub fn tp_row_parallel_matmul_allreduce_f32(
    weights: &[f32],
    out_dim: usize,
    in_dim: usize,
    rank_inputs: &[Vec<f32>],
    batch: usize,
    tp_size: usize,
) -> Result<Vec<f32>> {
    if tp_size == 0 || in_dim % tp_size != 0 || rank_inputs.len() != tp_size {
        return Err(ComputeError::InvalidConfig(
            "tp_row_parallel_matmul_allreduce_f32 invalid shard count or in_dim",
        ));
    }
    let local_in = in_dim / tp_size;
    if weights.len() != out_dim * in_dim
        || rank_inputs.iter().any(|x| x.len() != batch * local_in)
    {
        return Err(ComputeError::InvalidConfig(
            "tp_row_parallel_matmul_allreduce_f32 tensor dimension mismatch",
        ));
    }

    let partials = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(tp_size);
        for (rank, x_local) in rank_inputs.iter().enumerate() {
            let col_start = rank * local_in;
            handles.push(s.spawn(move || {
                let mut partial = vec![0.0f32; batch * out_dim];
                for b in 0..batch {
                    let x = &x_local[b * local_in..(b + 1) * local_in];
                    let out = &mut partial[b * out_dim..(b + 1) * out_dim];
                    for (r, dst) in out.iter_mut().enumerate() {
                        let row_off = r * in_dim + col_start;
                        let w_seg = &weights[row_off..row_off + local_in];
                        let mut sum = 0.0f32;
                        for (wv, xv) in w_seg.iter().zip(x.iter()) {
                            sum += wv * xv;
                        }
                        *dst = sum;
                    }
                }
                partial
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("TP row shard thread panicked"))
            .collect::<Vec<_>>()
    });

    all_reduce_sum_f32(&partials)
}

/// Complete Megatron-LM style Tensor-Parallel SwiGLU FFN block (`Column Wgate/Wup -> SiLU*Up -> Row Wdown -> AllReduce`).
#[allow(clippy::too_many_arguments)]
pub fn tp_swiglu_ffn_f32(
    w_gate: &[f32],
    w_up: &[f32],
    w_down: &[f32],
    hidden_dim: usize,
    ffn_dim: usize,
    x_batch: &[f32],
    batch: usize,
    tp_size: usize,
) -> Result<Vec<f32>> {
    let gate_shards = tp_column_parallel_matmul_f32(w_gate, ffn_dim, hidden_dim, x_batch, batch, tp_size)?;
    let up_shards = tp_column_parallel_matmul_f32(w_up, ffn_dim, hidden_dim, x_batch, batch, tp_size)?;
    let act_shards: Vec<Vec<f32>> = gate_shards
        .into_iter()
        .zip(up_shards)
        .map(|(mut g, u)| {
            for (gv, uv) in g.iter_mut().zip(u.iter()) {
                *gv = silu(*gv) * (*uv);
            }
            g
        })
        .collect();
    tp_row_parallel_matmul_allreduce_f32(w_down, hidden_dim, ffn_dim, &act_shards, batch, tp_size)
}

#[cfg(target_os = "windows")]
unsafe fn try_load_any_library(candidates: &[&[u8]]) -> Option<*mut c_void> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut c_void;
    }
    for name in candidates {
        let h = unsafe { LoadLibraryA(name.as_ptr()) };
        if !h.is_null() {
            return Some(h);
        }
    }
    None
}

#[cfg(target_os = "windows")]
unsafe fn get_symbol(lib: *mut c_void, name_nul: &[u8]) -> Option<*mut c_void> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
    }
    let p = unsafe { GetProcAddress(lib, name_nul.as_ptr()) };
    if p.is_null() { None } else { Some(p) }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
unsafe fn try_load_any_library(candidates: &[&[u8]]) -> Option<*mut c_void> {
    const RTLD_NOW: i32 = 2;
    unsafe extern "C" {
        fn dlopen(filename: *const u8, flags: i32) -> *mut c_void;
    }
    for name in candidates {
        let h = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
        if !h.is_null() {
            return Some(h);
        }
    }
    None
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
unsafe fn get_symbol(lib: *mut c_void, name_nul: &[u8]) -> Option<*mut c_void> {
    unsafe extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const u8) -> *mut c_void;
    }
    let p = unsafe { dlsym(lib, name_nul.as_ptr()) };
    if p.is_null() { None } else { Some(p) }
}

#[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
unsafe fn try_load_any_library(_candidates: &[&[u8]]) -> Option<*mut c_void> {
    None
}

#[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
unsafe fn get_symbol(_lib: *mut c_void, _name_nul: &[u8]) -> Option<*mut c_void> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense_matmul(w: &[f32], out_dim: usize, in_dim: usize, x: &[f32], batch: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; batch * out_dim];
        for b in 0..batch {
            for r in 0..out_dim {
                let mut sum = 0.0f32;
                for c in 0..in_dim {
                    sum += w[r * in_dim + c] * x[b * in_dim + c];
                }
                out[b * out_dim + r] = sum;
            }
        }
        out
    }

    #[test]
    fn tp_shard_plan_validates_alignment_and_replicated_kv() {
        let plan = TpShardPlan::new(4, 32, 8, 128).unwrap();
        assert!(!plan.replicated_kv);
        assert_eq!(plan.head_slices[2], RankSlice { rank: 2, start: 16, len: 8 });
        assert_eq!(plan.kv_head_slices[3], RankSlice { rank: 3, start: 6, len: 2 });

        let gqa_rep = TpShardPlan::new(4, 16, 2, 64).unwrap();
        assert!(gqa_rep.replicated_kv);
        assert_eq!(gqa_rep.kv_head_slices[1], RankSlice { rank: 1, start: 0, len: 2 });

        assert!(TpShardPlan::new(3, 32, 8, 128).is_err());
    }

    #[test]
    fn tp_swiglu_and_attention_shards_match_unsharded_reference_for_tp2_and_tp4() {
        let hidden = 16usize;
        let ffn = 32usize;
        let batch = 3usize;
        let x: Vec<f32> = (0..batch * hidden).map(|i| ((i as f32) * 0.13).sin()).collect();
        let w_gate: Vec<f32> = (0..ffn * hidden).map(|i| ((i as f32) * 0.07).cos() * 0.4).collect();
        let w_up: Vec<f32> = (0..ffn * hidden).map(|i| ((i as f32) * 0.11).sin() * 0.4).collect();
        let w_down: Vec<f32> = (0..hidden * ffn).map(|i| ((i as f32) * 0.17).cos() * 0.3).collect();

        // Single-rank reference SwiGLU + Column/Row projection
        let ref_g = dense_matmul(&w_gate, ffn, hidden, &x, batch);
        let ref_u = dense_matmul(&w_up, ffn, hidden, &x, batch);
        let ref_act: Vec<f32> = ref_g
            .into_iter()
            .zip(ref_u)
            .map(|(g, u)| silu(g) * u)
            .collect();
        let ref_out = dense_matmul(&w_down, hidden, ffn, &ref_act, batch);

        for tp in [2usize, 4usize] {
            let tp_out =
                tp_swiglu_ffn_f32(&w_gate, &w_up, &w_down, hidden, ffn, &x, batch, tp).unwrap();
            let max_diff = ref_out
                .iter()
                .zip(tp_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "TP={tp} SwiGLU parity failed: max_diff={max_diff:.6}"
            );

            // Column Q + Row Wo AllReduce parity test.
            let q_shards =
                tp_column_parallel_matmul_f32(&w_gate, ffn, hidden, &x, batch, tp).unwrap();
            let wo_ref = dense_matmul(&w_down, hidden, ffn, &dense_matmul(&w_gate, ffn, hidden, &x, batch), batch);
            let wo_tp = tp_row_parallel_matmul_allreduce_f32(
                &w_down, hidden, ffn, &q_shards, batch, tp,
            )
            .unwrap();
            let q_diff = wo_ref
                .iter()
                .zip(wo_tp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(q_diff < 1e-4, "TP={tp} Q/Wo AllReduce mismatch: {q_diff:.6}");
        }
    }

    #[test]
    fn dynamic_cublaslt_and_nccl_probes_do_not_panic() {
        let _lt = CublasLtProbe::probe();
        let _nccl = NcclProbe::probe();
    }
}
