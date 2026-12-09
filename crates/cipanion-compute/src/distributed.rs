//! Zero-dependency Multi-GPU Tensor Parallelism (`TP`), dynamic `cublasLt` & `NCCL` probing,
//! and Megatron-style Column-Parallel / Row-Parallel AllReduce primitives.

use std::ffi::c_void;
use std::sync::OnceLock;

use cipanion_core::GgmlType;

use crate::error::{ComputeError, Result};
use crate::ops::silu;
use crate::quant::{is_supported_quant, row_byte_size};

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

pub const CUDA_R_32F: i32 = 0;
pub const CUDA_R_16F: i32 = 2;
pub const CUBLAS_COMPUTE_32F: i32 = 68;
pub const CUBLAS_OP_N: i32 = 0;
pub const CUBLAS_OP_T: i32 = 1;
const CUBLASLT_MATMUL_DESC_TRANSA: i32 = 3;
const CUBLASLT_MATMUL_DESC_TRANSB: i32 = 4;
const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: i32 = 1;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CublasLtMatmulAlgo {
    pub data: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CublasLtMatmulHeuristicResult {
    pub algo: CublasLtMatmulAlgo,
    pub workspace_size: usize,
    pub state: i32,
    pub waves_count: f32,
    pub reserved: [i32; 4],
}

type CublasLtCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type CublasLtDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CublasLtMatmulDescCreateFn = unsafe extern "C" fn(*mut *mut c_void, i32, i32) -> i32;
type CublasLtMatmulDescDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CublasLtMatmulDescSetAttrFn =
    unsafe extern "C" fn(*mut c_void, i32, *const c_void, usize) -> i32;
type CublasLtMatrixLayoutCreateFn =
    unsafe extern "C" fn(*mut *mut c_void, i32, u64, u64, i64) -> i32;
type CublasLtMatrixLayoutDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CublasLtMatmulPrefCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type CublasLtMatmulPrefDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CublasLtMatmulPrefSetAttrFn =
    unsafe extern "C" fn(*mut c_void, i32, *const c_void, usize) -> i32;
type CublasLtMatmulAlgoGetHeuristicFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    i32,
    *mut CublasLtMatmulHeuristicResult,
    *mut i32,
) -> i32;
type CublasLtMatmulFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *const c_void,
    *mut c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *const CublasLtMatmulAlgo,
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
    pub cublas_lt_matmul_desc_create: CublasLtMatmulDescCreateFn,
    pub cublas_lt_matmul_desc_destroy: CublasLtMatmulDescDestroyFn,
    pub cublas_lt_matmul_desc_set_attribute: CublasLtMatmulDescSetAttrFn,
    pub cublas_lt_matrix_layout_create: CublasLtMatrixLayoutCreateFn,
    pub cublas_lt_matrix_layout_destroy: CublasLtMatrixLayoutDestroyFn,
    pub cublas_lt_matmul_pref_create: CublasLtMatmulPrefCreateFn,
    pub cublas_lt_matmul_pref_destroy: CublasLtMatmulPrefDestroyFn,
    pub cublas_lt_matmul_pref_set_attribute: CublasLtMatmulPrefSetAttrFn,
    pub cublas_lt_matmul_algo_get_heuristic: CublasLtMatmulAlgoGetHeuristicFn,
    pub cublas_lt_matmul: CublasLtMatmulFn,
}

unsafe impl Send for CublasLtHandle {}
unsafe impl Sync for CublasLtHandle {}

struct LtDropGuard<F: FnOnce()> {
    f: Option<F>,
}

impl<F: FnOnce()> LtDropGuard<F> {
    fn new(f: F) -> Self {
        Self { f: Some(f) }
    }
}

impl<F: FnOnce()> Drop for LtDropGuard<F> {
    fn drop(&mut self) {
        if let Some(f) = self.f.take() {
            f();
        }
    }
}

impl CublasLtHandle {
    /// Creates a `cublasLtHandle_t` under the caller's active CUDA context.
    ///
    /// # Safety
    /// Requires an initialized active CUDA context on the calling thread.
    pub unsafe fn create_handle(&self) -> Result<*mut c_void> {
        let mut h: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { (self.cublas_lt_create)(&mut h) };
        if rc != 0 || h.is_null() {
            return Err(ComputeError::InvalidConfig("cublasLtCreate failed"));
        }
        Ok(h)
    }

    /// Destroys a `cublasLtHandle_t` created via [`Self::create_handle`].
    ///
    /// # Safety
    /// `handle` must be null or a valid `cublasLtHandle_t` belonging to the active CUDA context.
    pub unsafe fn destroy_handle(&self, handle: *mut c_void) {
        if !handle.is_null() {
            let _ = unsafe { (self.cublas_lt_destroy)(handle) };
        }
    }

    /// Computes `Y[M, N] = X[M, K] * W^T[K, N]` in row-major order where `X` and `W` are FP16
    /// device matrices (`ld(W) = K`, `ld(X) = K`) and `Y` is an FP32 device matrix with row stride
    /// `ldy >= N`, accumulating in FP32 (`CUBLAS_COMPUTE_32F`) for Tensor Core accuracy.
    ///
    /// # Safety
    /// Device pointers (`d_w_f16`, `d_x_f16`, `d_y_f32`, `d_workspace`), `lt_handle`, and `stream`
    /// must be valid for the active CUDA context and satisfy their declared dimensions and strides.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_f16_tn_f32_out(
        &self,
        lt_handle: *mut c_void,
        stream: *mut c_void,
        d_w_f16: u64,
        d_x_f16: u64,
        d_y_f32: u64,
        m: usize,
        n: usize,
        k: usize,
        ldy: usize,
        d_workspace: u64,
        workspace_bytes: usize,
    ) -> Result<()> {
        if lt_handle.is_null() || m == 0 || n == 0 || k == 0 || ldy < n {
            return Err(ComputeError::InvalidConfig("cublasLt invalid GEMM dimensions"));
        }
        unsafe {
            let mut op_desc: *mut c_void = std::ptr::null_mut();
            if (self.cublas_lt_matmul_desc_create)(&mut op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F)
                != 0
                || op_desc.is_null()
            {
                return Err(ComputeError::InvalidConfig("cublasLtMatmulDescCreate failed"));
            }
            let _op_guard = LtDropGuard::new(|| {
                let _ = (self.cublas_lt_matmul_desc_destroy)(op_desc);
            });
            let op_t = CUBLAS_OP_T;
            let op_n = CUBLAS_OP_N;
            if (self.cublas_lt_matmul_desc_set_attribute)(
                op_desc,
                CUBLASLT_MATMUL_DESC_TRANSA,
                (&op_t as *const i32) as *const c_void,
                std::mem::size_of::<i32>(),
            ) != 0
                || (self.cublas_lt_matmul_desc_set_attribute)(
                    op_desc,
                    CUBLASLT_MATMUL_DESC_TRANSB,
                    (&op_n as *const i32) as *const c_void,
                    std::mem::size_of::<i32>(),
                ) != 0
            {
                return Err(ComputeError::InvalidConfig(
                    "cublasLtMatmulDescSetAttribute failed",
                ));
            }

            let mut a_desc: *mut c_void = std::ptr::null_mut();
            let mut b_desc: *mut c_void = std::ptr::null_mut();
            let mut c_desc: *mut c_void = std::ptr::null_mut();
            if (self.cublas_lt_matrix_layout_create)(
                &mut a_desc,
                CUDA_R_16F,
                k as u64,
                n as u64,
                k as i64,
            ) != 0
                || a_desc.is_null()
            {
                return Err(ComputeError::InvalidConfig(
                    "cublasLtMatrixLayoutCreate A failed",
                ));
            }
            let _a_guard = LtDropGuard::new(|| {
                let _ = (self.cublas_lt_matrix_layout_destroy)(a_desc);
            });

            if (self.cublas_lt_matrix_layout_create)(
                &mut b_desc,
                CUDA_R_16F,
                k as u64,
                m as u64,
                k as i64,
            ) != 0
                || b_desc.is_null()
            {
                return Err(ComputeError::InvalidConfig(
                    "cublasLtMatrixLayoutCreate B failed",
                ));
            }
            let _b_guard = LtDropGuard::new(|| {
                let _ = (self.cublas_lt_matrix_layout_destroy)(b_desc);
            });

            if (self.cublas_lt_matrix_layout_create)(
                &mut c_desc,
                CUDA_R_32F,
                n as u64,
                m as u64,
                ldy as i64,
            ) != 0
                || c_desc.is_null()
            {
                return Err(ComputeError::InvalidConfig(
                    "cublasLtMatrixLayoutCreate C failed",
                ));
            }
            let _c_guard = LtDropGuard::new(|| {
                let _ = (self.cublas_lt_matrix_layout_destroy)(c_desc);
            });

            let mut pref: *mut c_void = std::ptr::null_mut();
            if (self.cublas_lt_matmul_pref_create)(&mut pref) != 0 || pref.is_null() {
                return Err(ComputeError::InvalidConfig(
                    "cublasLtMatmulPreferenceCreate failed",
                ));
            }
            let _pref_guard = LtDropGuard::new(|| {
                let _ = (self.cublas_lt_matmul_pref_destroy)(pref);
            });
            let ws_u64 = workspace_bytes as u64;
            let _ = (self.cublas_lt_matmul_pref_set_attribute)(
                pref,
                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&ws_u64 as *const u64) as *const c_void,
                std::mem::size_of::<u64>(),
            );

            let mut heuristic: CublasLtMatmulHeuristicResult = std::mem::zeroed();
            let mut returned_results: i32 = 0;
            let h_rc = (self.cublas_lt_matmul_algo_get_heuristic)(
                lt_handle,
                op_desc,
                a_desc,
                b_desc,
                c_desc,
                c_desc,
                pref,
                1,
                &mut heuristic,
                &mut returned_results,
            );
            if h_rc != 0 || returned_results <= 0 || heuristic.workspace_size > workspace_bytes {
                return Err(ComputeError::InvalidConfig(
                    "cublasLtMatmulAlgoGetHeuristic returned no matching algo",
                ));
            }

            let alpha: f32 = 1.0;
            let beta: f32 = 0.0;
            let ws_ptr = if workspace_bytes > 0 {
                d_workspace as *mut c_void
            } else {
                std::ptr::null_mut()
            };
            let mm_rc = (self.cublas_lt_matmul)(
                lt_handle,
                op_desc,
                (&alpha as *const f32) as *const c_void,
                d_w_f16 as *const c_void,
                a_desc,
                d_x_f16 as *const c_void,
                b_desc,
                (&beta as *const f32) as *const c_void,
                d_y_f32 as *const c_void,
                c_desc,
                d_y_f32 as *mut c_void,
                c_desc,
                &heuristic.algo,
                ws_ptr,
                workspace_bytes,
                stream,
            );
            if mm_rc != 0 {
                return Err(ComputeError::InvalidConfig("cublasLtMatmul failed"));
            }
            Ok(())
        }
    }
}

/// Prober for runtime `cublasLt` availability without failing on consumer machines.
pub struct CublasLtProbe;

impl CublasLtProbe {
    pub fn probe() -> Option<&'static CublasLtHandle> {
        static CACHE: OnceLock<Option<CublasLtHandle>> = OnceLock::new();
        if std::env::var("CIPANION_DISABLE_CUBLASLT")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "yes"))
        {
            return None;
        }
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
            let desc_create_sym = get_symbol(lib, b"cublasLtMatmulDescCreate\0")?;
            let desc_destroy_sym = get_symbol(lib, b"cublasLtMatmulDescDestroy\0")?;
            let desc_set_sym = get_symbol(lib, b"cublasLtMatmulDescSetAttribute\0")?;
            let layout_create_sym = get_symbol(lib, b"cublasLtMatrixLayoutCreate\0")?;
            let layout_destroy_sym = get_symbol(lib, b"cublasLtMatrixLayoutDestroy\0")?;
            let pref_create_sym = get_symbol(lib, b"cublasLtMatmulPreferenceCreate\0")?;
            let pref_destroy_sym = get_symbol(lib, b"cublasLtMatmulPreferenceDestroy\0")?;
            let pref_set_sym = get_symbol(lib, b"cublasLtMatmulPreferenceSetAttribute\0")?;
            let heur_sym = get_symbol(lib, b"cublasLtMatmulAlgoGetHeuristic\0")?;
            let matmul_sym = get_symbol(lib, b"cublasLtMatmul\0")?;
            Some(CublasLtHandle {
                _lib: lib,
                cublas_lt_create: std::mem::transmute::<*mut c_void, CublasLtCreateFn>(create_sym),
                cublas_lt_destroy: std::mem::transmute::<*mut c_void, CublasLtDestroyFn>(
                    destroy_sym,
                ),
                cublas_lt_matmul_desc_create: std::mem::transmute::<
                    *mut c_void,
                    CublasLtMatmulDescCreateFn,
                >(desc_create_sym),
                cublas_lt_matmul_desc_destroy: std::mem::transmute::<
                    *mut c_void,
                    CublasLtMatmulDescDestroyFn,
                >(desc_destroy_sym),
                cublas_lt_matmul_desc_set_attribute: std::mem::transmute::<
                    *mut c_void,
                    CublasLtMatmulDescSetAttrFn,
                >(desc_set_sym),
                cublas_lt_matrix_layout_create: std::mem::transmute::<
                    *mut c_void,
                    CublasLtMatrixLayoutCreateFn,
                >(layout_create_sym),
                cublas_lt_matrix_layout_destroy: std::mem::transmute::<
                    *mut c_void,
                    CublasLtMatrixLayoutDestroyFn,
                >(layout_destroy_sym),
                cublas_lt_matmul_pref_create: std::mem::transmute::<
                    *mut c_void,
                    CublasLtMatmulPrefCreateFn,
                >(pref_create_sym),
                cublas_lt_matmul_pref_destroy: std::mem::transmute::<
                    *mut c_void,
                    CublasLtMatmulPrefDestroyFn,
                >(pref_destroy_sym),
                cublas_lt_matmul_pref_set_attribute: std::mem::transmute::<
                    *mut c_void,
                    CublasLtMatmulPrefSetAttrFn,
                >(pref_set_sym),
                cublas_lt_matmul_algo_get_heuristic: std::mem::transmute::<
                    *mut c_void,
                    CublasLtMatmulAlgoGetHeuristicFn,
                >(heur_sym),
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
type NcclGroupStartFn = unsafe extern "C" fn() -> i32;
type NcclGroupEndFn = unsafe extern "C" fn() -> i32;

pub const NCCL_FLOAT32: i32 = 7;
pub const NCCL_SUM: i32 = 0;

/// Optional dynamically resolved NVIDIA `NCCL` symbols for high-bandwidth multi-GPU AllReduce.
#[allow(dead_code)]
pub struct NcclHandle {
    _lib: *mut c_void,
    pub version: i32,
    pub nccl_get_version: NcclGetVersionFn,
    pub nccl_comm_init_all: NcclCommInitAllFn,
    pub nccl_all_reduce: NcclAllReduceFn,
    pub nccl_comm_destroy: NcclCommDestroyFn,
    pub nccl_group_start: Option<NcclGroupStartFn>,
    pub nccl_group_end: Option<NcclGroupEndFn>,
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
            let nccl_group_start = get_symbol(lib, b"ncclGroupStart\0")
                .map(|p| std::mem::transmute::<*mut c_void, NcclGroupStartFn>(p));
            let nccl_group_end = get_symbol(lib, b"ncclGroupEnd\0")
                .map(|p| std::mem::transmute::<*mut c_void, NcclGroupEndFn>(p));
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
                nccl_group_start,
                nccl_group_end,
            })
        }
    }
}

/// Active multi-GPU NCCL clique across `device_ordinals`.
pub struct NcclCommunicator {
    comms: Vec<*mut c_void>,
    device_ordinals: Vec<i32>,
    handle: &'static NcclHandle,
}

unsafe impl Send for NcclCommunicator {}
unsafe impl Sync for NcclCommunicator {}

impl NcclCommunicator {
    /// Initializes an intra-node NCCL clique over `device_ordinals` (`len >= 2`).
    pub fn init_all(device_ordinals: &[i32]) -> Result<Self> {
        if device_ordinals.len() < 2 {
            return Err(ComputeError::InvalidConfig(
                "NcclCommunicator::init_all requires >= 2 devices",
            ));
        }
        let handle = NcclProbe::probe()
            .ok_or(ComputeError::InvalidConfig("NCCL library not available"))?;
        let n = device_ordinals.len();
        let mut comms = vec![std::ptr::null_mut(); n];
        let rc = unsafe {
            (handle.nccl_comm_init_all)(comms.as_mut_ptr(), n as i32, device_ordinals.as_ptr())
        };
        if rc != 0 || comms.iter().any(|c| c.is_null()) {
            for c in &comms {
                if !c.is_null() {
                    let _ = unsafe { (handle.nccl_comm_destroy)(*c) };
                }
            }
            return Err(ComputeError::InvalidConfig("ncclCommInitAll failed"));
        }
        Ok(Self {
            comms,
            device_ordinals: device_ordinals.to_vec(),
            handle,
        })
    }

    #[inline]
    pub fn rank_count(&self) -> usize {
        self.comms.len()
    }

    #[inline]
    pub fn device_ordinals(&self) -> &[i32] {
        &self.device_ordinals
    }

    /// Executes an in-place NVLink/PCIe P2P `ncclAllReduce(SUM, FLOAT32)` over device buffers
    /// `[dev_ptrs[r]]` on `streams[r]` for every rank `r` simultaneously.
    ///
    /// # Safety
    /// Every `dev_ptrs[r]` must point to at least `count` `f32` elements on the device matching
    /// communicator rank `r`, and `streams[r]` must be a valid CUDA stream on that device.
    pub unsafe fn all_reduce_sum_f32_device(
        &self,
        dev_ptrs: &[u64],
        count: usize,
        streams: &[*mut c_void],
    ) -> Result<()> {
        let n = self.comms.len();
        if dev_ptrs.len() != n || streams.len() != n {
            return Err(ComputeError::InvalidConfig(
                "NcclCommunicator::all_reduce_sum_f32_device rank count mismatch",
            ));
        }
        if count == 0 {
            return Ok(());
        }
        unsafe {
            if let Some(gs) = self.handle.nccl_group_start
                && gs() != 0
            {
                return Err(ComputeError::InvalidConfig("ncclGroupStart failed"));
            }
            for r in 0..n {
                let ptr = dev_ptrs[r] as *mut c_void;
                let rc = (self.handle.nccl_all_reduce)(
                    ptr as *const c_void,
                    ptr,
                    count,
                    NCCL_FLOAT32,
                    NCCL_SUM,
                    self.comms[r],
                    streams[r],
                );
                if rc != 0 {
                    if let Some(ge) = self.handle.nccl_group_end {
                        let _ = ge();
                    }
                    return Err(ComputeError::InvalidConfig("ncclAllReduce failed"));
                }
            }
            if let Some(ge) = self.handle.nccl_group_end
                && ge() != 0
            {
                return Err(ComputeError::InvalidConfig("ncclGroupEnd failed"));
            }
        }
        Ok(())
    }
}

impl Drop for NcclCommunicator {
    fn drop(&mut self) {
        for &c in &self.comms {
            if !c.is_null() {
                let _ = unsafe { (self.handle.nccl_comm_destroy)(c) };
            }
        }
    }
}

/// Returns `true` if a quantized `[*, n_cols]` matrix can be column-sharded across `tp_size` ranks
/// on block boundaries without breaking GGML quant blocks.
pub fn can_tp_shard_quant(ty: GgmlType, n_cols: usize, tp_size: usize) -> bool {
    if tp_size <= 1 || !is_supported_quant(ty) || n_cols == 0 || n_cols % tp_size != 0 {
        return false;
    }
    let bs = ty.block_size() as usize;
    let shard_cols = n_cols / tp_size;
    bs > 0 && n_cols % bs == 0 && shard_cols % bs == 0
}

/// Zero-copy contiguous row slice for Column-Parallel sharding (`Wq`, `Wk`, `Wv`, `Wgate`, `Wup`).
pub fn slice_quantized_rows(
    bytes: &[u8],
    ty: GgmlType,
    n_rows: usize,
    n_cols: usize,
    row_start: usize,
    row_count: usize,
) -> Result<&[u8]> {
    if row_start.saturating_add(row_count) > n_rows {
        return Err(ComputeError::InvalidConfig(
            "slice_quantized_rows range exceeds n_rows",
        ));
    }
    let row_bytes = row_byte_size(ty, n_cols)?;
    let expected = n_rows.saturating_mul(row_bytes);
    if bytes.len() < expected {
        return Err(ComputeError::InvalidBufferSize {
            context: "slice_quantized_rows",
            expected,
            actual: bytes.len(),
        });
    }
    let off = row_start.saturating_mul(row_bytes);
    let len = row_count.saturating_mul(row_bytes);
    Ok(&bytes[off..off + len])
}

/// Extracts block-aligned contiguous column blocks per row for Row-Parallel sharding (`Wo`, `Wdown`).
pub fn slice_quantized_cols(
    bytes: &[u8],
    ty: GgmlType,
    n_rows: usize,
    n_cols: usize,
    col_start: usize,
    col_count: usize,
) -> Result<Vec<u8>> {
    if col_count == 0 || col_start.saturating_add(col_count) > n_cols {
        return Err(ComputeError::InvalidConfig(
            "slice_quantized_cols range exceeds n_cols",
        ));
    }
    let row_bytes = row_byte_size(ty, n_cols)?;
    let expected = n_rows.saturating_mul(row_bytes);
    if bytes.len() < expected {
        return Err(ComputeError::InvalidBufferSize {
            context: "slice_quantized_cols",
            expected,
            actual: bytes.len(),
        });
    }
    let bs = ty.block_size() as usize;
    let type_sz = ty.type_size() as usize;
    if col_start % bs != 0 || col_count % bs != 0 {
        return Err(ComputeError::DimensionMismatch {
            context: "slice_quantized_cols (must align to quant block_size)",
            expected: bs,
            actual: col_count,
        });
    }
    let byte_off = (col_start / bs) * type_sz;
    let slice_row_bytes = (col_count / bs) * type_sz;
    let mut out = Vec::with_capacity(n_rows.saturating_mul(slice_row_bytes));
    for r in 0..n_rows {
        let src_start = r * row_bytes + byte_off;
        out.extend_from_slice(&bytes[src_start..src_start + slice_row_bytes]);
    }
    Ok(out)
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

    #[test]
    fn cublaslt_c_abi_sizes_and_column_major_strip_mapping_are_exact() {
        assert_eq!(std::mem::size_of::<CublasLtMatmulAlgo>(), 64);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(std::mem::size_of::<CublasLtMatmulHeuristicResult>(), 96);

        // Verify the mathematical equivalence used by `gemm_f16_tn_f32_out`:
        // Row-major Y[M, ldy] = X[M, K] * W[N, K]^T with row strip offset `row_start`
        // equals column-major C[N_strip, M] (ld = ldy) = A[K, N_strip]^T * B[K, M].
        let m = 3usize;
        let n_full = 5usize;
        let k = 4usize;
        let w = [
            1.0f32, 2.0, 0.5, -1.0,
            0.0, 1.5, -0.5, 2.0,
            2.0, -1.0, 1.0, 0.5,
            -1.0, 0.5, 2.0, 1.0,
            0.5, 0.5, 0.5, 0.5,
        ];
        let x = [
            1.0f32, 0.0, 2.0, -1.0,
            0.5, 1.5, -0.5, 2.0,
            -1.0, 2.0, 1.0, 0.0,
        ];
        let ref_full = dense_matmul(&w, n_full, k, &x, m);
        let mut strip_out = vec![0.0f32; m * n_full];
        for (row_start, strip_rows) in [(0usize, 3usize), (3usize, 2usize)] {
            for mi in 0..m {
                for ni in 0..strip_rows {
                    let mut sum = 0.0f32;
                    for ki in 0..k {
                        // A^T[ni, ki] = W[(row_start + ni) * k + ki], B[ki, mi] = X[mi * k + ki]
                        sum += w[(row_start + ni) * k + ki] * x[mi * k + ki];
                    }
                    strip_out[mi * n_full + row_start + ni] = sum;
                }
            }
        }
        assert_eq!(ref_full, strip_out);
    }

    #[test]
    fn quantized_row_and_col_sharding_matches_unsharded_matmul() {
        use crate::quant::{dequantize_row, quantize_f32_to_q4_0, quantize_f32_to_q8_0};

        let n_rows = 8usize;
        let n_cols = 64usize; // 2 Q8_0 / Q4_0 blocks of 32
        let batch = 2usize;
        let w_f32: Vec<f32> = (0..n_rows * n_cols)
            .map(|i| ((i as f32) * 0.091).sin() * 0.5)
            .collect();
        let x: Vec<f32> = (0..batch * n_cols)
            .map(|i| ((i as f32) * 0.17).cos() * 0.8)
            .collect();

        // F32, Q8_0, and Q4_0 sharded parity tests
        let f32_bytes: Vec<u8> = w_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let q8_stride = row_byte_size(GgmlType::Q8_0, n_cols).unwrap();
        let mut q8_bytes = vec![0u8; n_rows * q8_stride];
        let q4_stride = row_byte_size(GgmlType::Q4_0, n_cols).unwrap();
        let mut q4_bytes = vec![0u8; n_rows * q4_stride];
        for r in 0..n_rows {
            quantize_f32_to_q8_0(
                &w_f32[r * n_cols..(r + 1) * n_cols],
                &mut q8_bytes[r * q8_stride..(r + 1) * q8_stride],
            )
            .unwrap();
            quantize_f32_to_q4_0(
                &w_f32[r * n_cols..(r + 1) * n_cols],
                &mut q4_bytes[r * q4_stride..(r + 1) * q4_stride],
            )
            .unwrap();
        }

        for (ty, bytes) in [
            (GgmlType::F32, &f32_bytes),
            (GgmlType::Q8_0, &q8_bytes),
            (GgmlType::Q4_0, &q4_bytes),
        ] {
            assert!(can_tp_shard_quant(ty, n_cols, 2));
            let row_stride = row_byte_size(ty, n_cols).unwrap();
            let mut deq = vec![0.0f32; n_rows * n_cols];
            for r in 0..n_rows {
                dequantize_row(
                    &bytes[r * row_stride..(r + 1) * row_stride],
                    ty,
                    &mut deq[r * n_cols..(r + 1) * n_cols],
                )
                .unwrap();
            }
            let reference = dense_matmul(&deq, n_rows, n_cols, &x, batch);

            // Column-Parallel (slice_quantized_rows) across tp=2
            let r0 = slice_quantized_rows(bytes, ty, n_rows, n_cols, 0, n_rows / 2).unwrap();
            let r1 =
                slice_quantized_rows(bytes, ty, n_rows, n_cols, n_rows / 2, n_rows / 2).unwrap();
            let mut col_concat = vec![0.0f32; batch * n_rows];
            for (rank, shard) in [(0usize, r0), (1usize, r1)] {
                for b in 0..batch {
                    for local_r in 0..(n_rows / 2) {
                        let mut row_f = vec![0.0f32; n_cols];
                        dequantize_row(
                            &shard[local_r * row_stride..(local_r + 1) * row_stride],
                            ty,
                            &mut row_f,
                        )
                        .unwrap();
                        let dot: f32 = row_f
                            .iter()
                            .zip(&x[b * n_cols..(b + 1) * n_cols])
                            .map(|(a, b)| a * b)
                            .sum();
                        col_concat[b * n_rows + rank * (n_rows / 2) + local_r] = dot;
                    }
                }
            }
            let diff_row: f32 = reference
                .iter()
                .zip(col_concat.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(diff_row < 1e-4, "{ty:?} row-slice diff={diff_row}");

            // Row-Parallel (slice_quantized_cols) + AllReduce across tp=2
            let c0 = slice_quantized_cols(bytes, ty, n_rows, n_cols, 0, n_cols / 2).unwrap();
            let c1 = slice_quantized_cols(bytes, ty, n_rows, n_cols, n_cols / 2, n_cols / 2)
                .unwrap();
            let half_stride = row_byte_size(ty, n_cols / 2).unwrap();
            let mut partials = vec![vec![0.0f32; batch * n_rows]; 2];
            for (rank, shard) in [(0usize, &c0), (1usize, &c1)] {
                let col_off = rank * (n_cols / 2);
                for b in 0..batch {
                    for r in 0..n_rows {
                        let mut half_f = vec![0.0f32; n_cols / 2];
                        dequantize_row(
                            &shard[r * half_stride..(r + 1) * half_stride],
                            ty,
                            &mut half_f,
                        )
                        .unwrap();
                        let dot: f32 = half_f
                            .iter()
                            .zip(&x[b * n_cols + col_off..b * n_cols + col_off + n_cols / 2])
                            .map(|(a, b)| a * b)
                            .sum();
                        partials[rank][b * n_rows + r] = dot;
                    }
                }
            }
            let reduced = all_reduce_sum_f32(&partials).unwrap();
            let diff_col: f32 = reference
                .iter()
                .zip(reduced.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(diff_col < 1e-4, "{ty:?} col-slice diff={diff_col}");
        }
    }
}
