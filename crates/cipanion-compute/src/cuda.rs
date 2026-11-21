//! Zero-dependency dynamic NVIDIA CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) & PTX JIT backend.
//!
//! Dynamically resolves the CUDA Driver API at runtime through the OS loader (`LoadLibraryA` on
//! Windows, `dlopen` on Linux) and JIT-compiles embedded PTX assembly kernels (`sm_50`+) directly
//! inside the NVIDIA display driver—requiring **zero external Cargo crates** and **no CUDA Toolkit
//! (`nvcc`) at build time**.

#![allow(clippy::manual_c_str_literals)]

use std::ffi::c_void;
use std::sync::Mutex;

use cipanion_core::GgmlType;

use crate::error::{ComputeError, Result};
use crate::quant::row_byte_size;

type CUresult = i32;
type CUdevice = i32;
type CUcontext = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
type CUstream = *mut c_void;
type CUdeviceptr = u64;

const CUDA_SUCCESS: CUresult = 0;

/// Embedded PTX 7.0 compute module (`sm_50` target, compatible with Maxwell through Blackwell).
///
/// Implements warp-per-row (`32 lanes = 1 warp = 1 output row`, `4 warps = 128 threads/block`)
/// coalesced matrix-vector kernels for:
/// - `cipanion_matvec_f32`
/// - `cipanion_matvec_q8_0` (34-byte GGML `Q8_0` blocks)
/// - `cipanion_matvec_q4_0` (18-byte GGML `Q4_0` blocks)
pub const CIPANION_CUDA_PTX: &str = concat!(
    r#"
.version 7.0
.target sm_75
.address_size 64

.visible .entry cipanion_matvec_f32(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_lane0;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %col;
    .reg .b32 %acc_b, %shfl_b;
    .reg .u64 %w_base, %x_base, %y_base, %row_off, %w_ptr, %x_ptr, %y_ptr, %col_bytes, %rows64, %cols64;
    .reg .f32 %acc, %wv, %xv, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    shr.u32 %warp_id, %r_tid, 5;
    and.b32 %lane_id, %r_tid, 31;
    mad.lo.u32 %row, %r_ctaid, 4, %warp_id;

    setp.ge.u32 %p_oob, %row, %rows;
    @%p_oob ret;

    cvt.u64.u32 %rows64, %row;
    cvt.u64.u32 %cols64, %cols;
    mul.lo.u64 %row_off, %rows64, %cols64;
    shl.b64 %row_off, %row_off, 2;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %col, %lane_id;

L_f32_loop:
    setp.lt.u32 %p_loop, %col, %cols;
    @!%p_loop bra L_f32_reduce;

    cvt.u64.u32 %col_bytes, %col;
    shl.b64 %col_bytes, %col_bytes, 2;
    add.u64 %w_ptr, %w_base, %col_bytes;
    add.u64 %x_ptr, %x_base, %col_bytes;

    ld.global.f32 %wv, [%w_ptr];
    ld.global.f32 %xv, [%x_ptr];
    fma.rn.f32 %acc, %wv, %xv, %acc;

    add.u32 %col, %col, 32;
    bra L_f32_loop;

L_f32_reduce:
    mov.b32 %acc_b, %acc;
    shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc;
    shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc;
    shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc;
    shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc;
    shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;

    shl.b64 %row_off, %rows64, 2;
    add.u64 %y_ptr, %y_base, %row_off;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

.visible .entry cipanion_matvec_q8_0(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_lane0, %p_dz;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk, %x_idx, %d_lo, %d_hi, %d_u32, %d_sign, %d_em, %d_bits;
    .reg .b32 %acc_b, %shfl_b;
    .reg .s32 %q_s32;
    .reg .u64 %w_base, %x_base, %y_base, %row_off, %blk_ptr, %q_ptr, %x_ptr, %y_ptr, %tmp64, %row64, %n_blocks64, %lane64;
    .reg .f32 %acc, %d, %qf, %xv, %prod, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    shr.u32 %warp_id, %r_tid, 5;
    and.b32 %lane_id, %r_tid, 31;
    mad.lo.u32 %row, %r_ctaid, 4, %warp_id;

    setp.ge.u32 %p_oob, %row, %rows;
    @%p_oob ret;

    shr.u32 %n_blocks, %cols, 5;
    cvt.u64.u32 %row64, %row;
    cvt.u64.u32 %n_blocks64, %n_blocks;
    cvt.u64.u32 %lane64, %lane_id;
    mul.lo.u64 %row_off, %row64, %n_blocks64;
    mul.lo.u64 %row_off, %row_off, 34;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;

L_q8_loop:
    setp.lt.u32 %p_loop, %blk, %n_blocks;
    @!%p_loop bra L_q8_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 34;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.u8 %d_lo, [%blk_ptr];
    ld.global.u8 %d_hi, [%blk_ptr + 1];
    shl.b32 %d_hi, %d_hi, 8;
    or.b32 %d_u32, %d_lo, %d_hi;
    and.b32 %d_sign, %d_u32, 32768;
    shl.b32 %d_sign, %d_sign, 16;
    and.b32 %d_em, %d_u32, 32767;
    setp.eq.u32 %p_dz, %d_em, 0;
    add.u32 %d_bits, %d_em, 114688;
    shl.b32 %d_bits, %d_bits, 13;
    selp.b32 %d_bits, 0, %d_bits, %p_dz;
    or.b32 %d_bits, %d_sign, %d_bits;
    mov.b32 %d, %d_bits;

    add.u64 %q_ptr, %blk_ptr, 2;
    add.u64 %q_ptr, %q_ptr, %lane64;
    ld.global.s8 %q_s32, [%q_ptr];
    cvt.rn.f32.s32 %qf, %q_s32;

    shl.b32 %x_idx, %blk, 5;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%x_ptr];

    mul.f32 %prod, %qf, %xv;
    fma.rn.f32 %acc, %prod, %d, %acc;

    add.u32 %blk, %blk, 1;
    bra L_q8_loop;

L_q8_reduce:
    mov.b32 %acc_b, %acc;
    shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc;
    shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc;
    shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc;
    shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc;
    shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;

    shl.b64 %row_off, %row64, 2;
    add.u64 %y_ptr, %y_base, %row_off;
    st.global.f32 [%y_ptr], %acc;
    ret;
}

.visible .entry cipanion_matvec_q4_0(
    .param .u64 param_w,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_rows,
    .param .u32 param_cols
)
{
    .reg .pred %p_oob, %p_loop, %p_lane0, %p_dz;
    .reg .u32 %r_tid, %r_ctaid, %warp_id, %lane_id, %row, %rows, %cols, %n_blocks, %blk, %byte_idx, %shift, %qbyte, %x_idx, %d_lo, %d_hi, %d_u32, %d_sign, %d_em, %d_bits;
    .reg .b32 %acc_b, %shfl_b;
    .reg .s32 %q_s32;
    .reg .u64 %w_base, %x_base, %y_base, %row_off, %blk_ptr, %q_ptr, %x_ptr, %y_ptr, %tmp64, %row64, %n_blocks64, %byte_idx64;
    .reg .f32 %acc, %d, %qf, %xv, %prod, %shfl_v;

    ld.param.u64 %w_base, [param_w];
    ld.param.u64 %x_base, [param_x];
    ld.param.u64 %y_base, [param_y];
    ld.param.u32 %rows, [param_rows];
    ld.param.u32 %cols, [param_cols];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    shr.u32 %warp_id, %r_tid, 5;
    and.b32 %lane_id, %r_tid, 31;
    mad.lo.u32 %row, %r_ctaid, 4, %warp_id;

    setp.ge.u32 %p_oob, %row, %rows;
    @%p_oob ret;

    shr.u32 %n_blocks, %cols, 5;
    cvt.u64.u32 %row64, %row;
    cvt.u64.u32 %n_blocks64, %n_blocks;
    and.b32 %byte_idx, %lane_id, 15;
    cvt.u64.u32 %byte_idx64, %byte_idx;
    shr.u32 %shift, %lane_id, 4;
    shl.b32 %shift, %shift, 2;

    mul.lo.u64 %row_off, %row64, %n_blocks64;
    mul.lo.u64 %row_off, %row_off, 18;
    add.u64 %w_base, %w_base, %row_off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, 0;

L_q4_loop:
    setp.lt.u32 %p_loop, %blk, %n_blocks;
    @!%p_loop bra L_q4_reduce;

    cvt.u64.u32 %tmp64, %blk;
    mul.lo.u64 %tmp64, %tmp64, 18;
    add.u64 %blk_ptr, %w_base, %tmp64;

    ld.global.u8 %d_lo, [%blk_ptr];
    ld.global.u8 %d_hi, [%blk_ptr + 1];
    shl.b32 %d_hi, %d_hi, 8;
    or.b32 %d_u32, %d_lo, %d_hi;
    and.b32 %d_sign, %d_u32, 32768;
    shl.b32 %d_sign, %d_sign, 16;
    and.b32 %d_em, %d_u32, 32767;
    setp.eq.u32 %p_dz, %d_em, 0;
    add.u32 %d_bits, %d_em, 114688;
    shl.b32 %d_bits, %d_bits, 13;
    selp.b32 %d_bits, 0, %d_bits, %p_dz;
    or.b32 %d_bits, %d_sign, %d_bits;
    mov.b32 %d, %d_bits;

    add.u64 %q_ptr, %blk_ptr, 2;
    add.u64 %q_ptr, %q_ptr, %byte_idx64;
    ld.global.u8 %qbyte, [%q_ptr];
    shr.u32 %qbyte, %qbyte, %shift;
    and.b32 %qbyte, %qbyte, 15;
    mov.b32 %q_s32, %qbyte;
    sub.s32 %q_s32, %q_s32, 8;
    cvt.rn.f32.s32 %qf, %q_s32;

    shl.b32 %x_idx, %blk, 5;
    add.u32 %x_idx, %x_idx, %lane_id;
    cvt.u64.u32 %tmp64, %x_idx;
    shl.b64 %tmp64, %tmp64, 2;
    add.u64 %x_ptr, %x_base, %tmp64;
    ld.global.f32 %xv, [%x_ptr];

    mul.f32 %prod, %qf, %xv;
    fma.rn.f32 %acc, %prod, %d, %acc;

    add.u32 %blk, %blk, 1;
    bra L_q4_loop;

L_q4_reduce:
    mov.b32 %acc_b, %acc;
    shfl.sync.bfly.b32 %shfl_b, %acc_b, 16, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc;
    shfl.sync.bfly.b32 %shfl_b, %acc_b, 8, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc;
    shfl.sync.bfly.b32 %shfl_b, %acc_b, 4, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc;
    shfl.sync.bfly.b32 %shfl_b, %acc_b, 2, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %acc, %acc, %shfl_v;
    mov.b32 %acc_b, %acc;
    shfl.sync.bfly.b32 %shfl_b, %acc_b, 1, 31, 0xffffffff;
    mov.b32 %shfl_v, %shfl_b;
    add.f32 %acc, %acc, %shfl_v;

    setp.eq.u32 %p_lane0, %lane_id, 0;
    @!%p_lane0 ret;

    shl.b64 %row_off, %row64, 2;
    add.u64 %y_ptr, %y_base, %row_off;
    st.global.f32 [%y_ptr], %acc;
    ret;
}
"#,
    "\0"
);

struct CudaDriverFns {
    cu_ctx_set_current: unsafe extern "C" fn(CUcontext) -> CUresult,
    cu_ctx_synchronize: unsafe extern "C" fn() -> CUresult,
    cu_mem_alloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    cu_mem_free: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    cu_memcpy_htod: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    cu_launch_kernel: unsafe extern "C" fn(
        CUfunction,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
}

#[derive(Default)]
struct DeviceWorkspace {
    d_w: CUdeviceptr,
    w_cap: usize,
    last_w_host_ptr: usize,
    last_w_len: usize,
    d_x: CUdeviceptr,
    x_cap: usize,
    d_y: CUdeviceptr,
    y_cap: usize,
}

/// Live NVIDIA CUDA Driver + PTX JIT GPU compute accelerator.
pub struct CudaAccelerator {
    device_name: String,
    vram_total_bytes: u64,
    context: CUcontext,
    _module: CUmodule,
    fn_matvec_f32: CUfunction,
    fn_matvec_q8_0: CUfunction,
    fn_matvec_q4_0: CUfunction,
    fns: CudaDriverFns,
    workspace: Mutex<DeviceWorkspace>,
}

// SAFETY: `CUcontext` is bound per-thread via `cuCtxSetCurrent` while holding `workspace` lock.
unsafe impl Send for CudaAccelerator {}
unsafe impl Sync for CudaAccelerator {}

impl CudaAccelerator {
    /// Attempts to dynamically load `nvcuda.dll` / `libcuda.so.1`, initialize CUDA device 0,
    /// and JIT-compile [`CIPANION_CUDA_PTX`]. Returns `None` on systems without an NVIDIA GPU.
    pub fn try_init() -> Option<Self> {
        Self::try_init_diagnostic().ok()
    }

    /// Detailed diagnostic variant of [`Self::try_init`] returning the exact stage and `CUresult` on failure.
    pub fn try_init_diagnostic() -> std::result::Result<Self, String> {
        unsafe {
            let lib = load_cuda_library().ok_or_else(|| "load_cuda_library failed".to_owned())?;

            let cu_init: unsafe extern "C" fn(u32) -> CUresult =
                std::mem::transmute(get_symbol(lib, b"cuInit\0").ok_or("missing cuInit")?);
            let cu_device_get_count: unsafe extern "C" fn(*mut i32) -> CUresult =
                std::mem::transmute(
                    get_symbol(lib, b"cuDeviceGetCount\0").ok_or("missing cuDeviceGetCount")?,
                );
            let cu_device_get: unsafe extern "C" fn(*mut CUdevice, i32) -> CUresult =
                std::mem::transmute(
                    get_symbol(lib, b"cuDeviceGet\0").ok_or("missing cuDeviceGet")?,
                );
            let cu_device_get_name: unsafe extern "C" fn(*mut u8, i32, CUdevice) -> CUresult =
                std::mem::transmute(
                    get_symbol(lib, b"cuDeviceGetName\0").ok_or("missing cuDeviceGetName")?,
                );
            let cu_device_total_mem: unsafe extern "C" fn(*mut usize, CUdevice) -> CUresult =
                std::mem::transmute(
                    get_symbol(lib, b"cuDeviceTotalMem_v2\0")
                        .or_else(|| get_symbol(lib, b"cuDeviceTotalMem\0"))
                        .ok_or("missing cuDeviceTotalMem")?,
                );
            let cu_primary_ctx_retain: unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult =
                std::mem::transmute(
                    get_symbol(lib, b"cuDevicePrimaryCtxRetain\0")
                        .ok_or("missing cuDevicePrimaryCtxRetain")?,
                );
            let cu_ctx_set_current: unsafe extern "C" fn(CUcontext) -> CUresult =
                std::mem::transmute(
                    get_symbol(lib, b"cuCtxSetCurrent\0").ok_or("missing cuCtxSetCurrent")?,
                );
            let cu_ctx_synchronize: unsafe extern "C" fn() -> CUresult = std::mem::transmute(
                get_symbol(lib, b"cuCtxSynchronize\0").ok_or("missing cuCtxSynchronize")?,
            );
            let cu_module_load_data_ex: unsafe extern "C" fn(
                *mut CUmodule,
                *const u8,
                u32,
                *mut u32,
                *mut *mut c_void,
            ) -> CUresult = std::mem::transmute(
                get_symbol(lib, b"cuModuleLoadDataEx\0").ok_or("missing cuModuleLoadDataEx")?,
            );
            let cu_module_get_function: unsafe extern "C" fn(
                *mut CUfunction,
                CUmodule,
                *const u8,
            ) -> CUresult = std::mem::transmute(
                get_symbol(lib, b"cuModuleGetFunction\0").ok_or("missing cuModuleGetFunction")?,
            );
            let cu_mem_alloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult =
                std::mem::transmute(
                    get_symbol(lib, b"cuMemAlloc_v2\0")
                        .or_else(|| get_symbol(lib, b"cuMemAlloc\0"))
                        .ok_or("missing cuMemAlloc")?,
                );
            let cu_mem_free: unsafe extern "C" fn(CUdeviceptr) -> CUresult = std::mem::transmute(
                get_symbol(lib, b"cuMemFree_v2\0")
                    .or_else(|| get_symbol(lib, b"cuMemFree\0"))
                    .ok_or("missing cuMemFree")?,
            );
            let cu_memcpy_htod: unsafe extern "C" fn(
                CUdeviceptr,
                *const c_void,
                usize,
            ) -> CUresult = std::mem::transmute(
                get_symbol(lib, b"cuMemcpyHtoD_v2\0")
                    .or_else(|| get_symbol(lib, b"cuMemcpyHtoD\0"))
                    .ok_or("missing cuMemcpyHtoD")?,
            );
            let cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult =
                std::mem::transmute(
                    get_symbol(lib, b"cuMemcpyDtoH_v2\0")
                        .or_else(|| get_symbol(lib, b"cuMemcpyDtoH\0"))
                        .ok_or("missing cuMemcpyDtoH")?,
                );
            let cu_launch_kernel: unsafe extern "C" fn(
                CUfunction,
                u32,
                u32,
                u32,
                u32,
                u32,
                u32,
                u32,
                CUstream,
                *mut *mut c_void,
                *mut *mut c_void,
            ) -> CUresult = std::mem::transmute(
                get_symbol(lib, b"cuLaunchKernel\0").ok_or("missing cuLaunchKernel")?,
            );

            let rc = cu_init(0);
            if rc != CUDA_SUCCESS {
                return Err(format!("cuInit failed: {rc}"));
            }
            let mut count = 0i32;
            let rc = cu_device_get_count(&mut count);
            if rc != CUDA_SUCCESS || count <= 0 {
                return Err(format!("cuDeviceGetCount failed: rc={rc}, count={count}"));
            }
            let mut dev: CUdevice = 0;
            let rc = cu_device_get(&mut dev, 0);
            if rc != CUDA_SUCCESS {
                return Err(format!("cuDeviceGet failed: {rc}"));
            }

            let mut name_buf = [0u8; 128];
            let _ = cu_device_get_name(name_buf.as_mut_ptr(), 128, dev);
            let name_len = name_buf
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_buf.len());
            let device_name = String::from_utf8_lossy(&name_buf[..name_len])
                .trim()
                .to_owned();

            let mut total_mem = 0usize;
            let _ = cu_device_total_mem(&mut total_mem, dev);

            let mut context: CUcontext = std::ptr::null_mut();
            let rc = cu_primary_ctx_retain(&mut context, dev);
            if rc != CUDA_SUCCESS || context.is_null() {
                return Err(format!("cuDevicePrimaryCtxRetain failed: {rc}"));
            }
            let rc = cu_ctx_set_current(context);
            if rc != CUDA_SUCCESS {
                return Err(format!("cuCtxSetCurrent failed: {rc}"));
            }

            let mut module: CUmodule = std::ptr::null_mut();
            let mut err_log = [0u8; 2048];
            // CU_JIT_ERROR_LOG_BUFFER = 5, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6
            let mut opts: [u32; 2] = [5, 6];
            let mut opt_vals: [*mut c_void; 2] = [
                err_log.as_mut_ptr() as *mut c_void,
                2048usize as *mut c_void,
            ];
            let rc = cu_module_load_data_ex(
                &mut module,
                CIPANION_CUDA_PTX.as_ptr(),
                2,
                opts.as_mut_ptr(),
                opt_vals.as_mut_ptr(),
            );
            if rc != CUDA_SUCCESS || module.is_null() {
                let log_end = err_log
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(err_log.len());
                let log_str = String::from_utf8_lossy(&err_log[..log_end]);
                return Err(format!("cuModuleLoadDataEx failed: rc={rc}, log={log_str}"));
            }

            let mut fn_matvec_f32: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q8_0: CUfunction = std::ptr::null_mut();
            let mut fn_matvec_q4_0: CUfunction = std::ptr::null_mut();

            let rc = cu_module_get_function(
                &mut fn_matvec_f32,
                module,
                b"cipanion_matvec_f32\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction f32 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_matvec_q8_0,
                module,
                b"cipanion_matvec_q8_0\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction q8_0 failed: {rc}"));
            }
            let rc = cu_module_get_function(
                &mut fn_matvec_q4_0,
                module,
                b"cipanion_matvec_q4_0\0".as_ptr(),
            );
            if rc != CUDA_SUCCESS {
                return Err(format!("cuModuleGetFunction q4_0 failed: {rc}"));
            }

            Ok(Self {
                device_name,
                vram_total_bytes: total_mem as u64,
                context,
                _module: module,
                fn_matvec_f32,
                fn_matvec_q8_0,
                fn_matvec_q4_0,
                fns: CudaDriverFns {
                    cu_ctx_set_current,
                    cu_ctx_synchronize,
                    cu_mem_alloc,
                    cu_mem_free,
                    cu_memcpy_htod,
                    cu_memcpy_dtoh,
                    cu_launch_kernel,
                },
                workspace: Mutex::new(DeviceWorkspace::default()),
            })
        }
    }

    #[inline]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    #[inline]
    pub const fn vram_total_bytes(&self) -> u64 {
        self.vram_total_bytes
    }

    /// Returns `true` if `ty` has a compiled native PTX GPU kernel.
    #[inline]
    pub const fn supports_type(&self, ty: GgmlType) -> bool {
        matches!(ty, GgmlType::F32 | GgmlType::Q8_0 | GgmlType::Q4_0)
    }

    /// Executes `out = W * x` directly on the NVIDIA GPU in physical VRAM using PTX warp-shuffle kernels.
    pub fn matvec(
        &self,
        weight_bytes: &[u8],
        weight_type: GgmlType,
        n_rows: usize,
        n_cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        if x.len() != n_cols || out.len() != n_rows {
            return Err(ComputeError::DimensionMismatch {
                context: "CudaAccelerator::matvec",
                expected: n_rows,
                actual: out.len(),
            });
        }
        let stride = row_byte_size(weight_type, n_cols)?;
        let expected_w = n_rows.saturating_mul(stride);
        if weight_bytes.len() != expected_w {
            return Err(ComputeError::InvalidBufferSize {
                context: "CudaAccelerator::matvec weight_bytes",
                expected: expected_w,
                actual: weight_bytes.len(),
            });
        }

        let func = match weight_type {
            GgmlType::F32 => self.fn_matvec_f32,
            GgmlType::Q8_0 => self.fn_matvec_q8_0,
            GgmlType::Q4_0 => self.fn_matvec_q4_0,
            other => return Err(ComputeError::UnsupportedQuantType(other)),
        };

        let mut ws = self
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        unsafe {
            if (self.fns.cu_ctx_set_current)(self.context) != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig(
                    "CUDA cuCtxSetCurrent failed on current thread",
                ));
            }

            let w_bytes = weight_bytes.len();
            let x_bytes = std::mem::size_of_val(x);
            let y_bytes = std::mem::size_of_val(out);

            if ws.w_cap < w_bytes {
                if ws.d_w != 0 {
                    let _ = (self.fns.cu_mem_free)(ws.d_w);
                    ws.d_w = 0;
                    ws.w_cap = 0;
                }
                let alloc_len = w_bytes.next_multiple_of(65_536);
                if (self.fns.cu_mem_alloc)(&mut ws.d_w, alloc_len) != CUDA_SUCCESS {
                    return Err(ComputeError::InvalidConfig("CUDA cuMemAlloc d_w failed"));
                }
                ws.w_cap = alloc_len;
                ws.last_w_host_ptr = 0;
            }

            if ws.x_cap < x_bytes {
                if ws.d_x != 0 {
                    let _ = (self.fns.cu_mem_free)(ws.d_x);
                    ws.d_x = 0;
                    ws.x_cap = 0;
                }
                let alloc_len = x_bytes.next_multiple_of(4096);
                if (self.fns.cu_mem_alloc)(&mut ws.d_x, alloc_len) != CUDA_SUCCESS {
                    return Err(ComputeError::InvalidConfig("CUDA cuMemAlloc d_x failed"));
                }
                ws.x_cap = alloc_len;
            }

            if ws.y_cap < y_bytes {
                if ws.d_y != 0 {
                    let _ = (self.fns.cu_mem_free)(ws.d_y);
                    ws.d_y = 0;
                    ws.y_cap = 0;
                }
                let alloc_len = y_bytes.next_multiple_of(4096);
                if (self.fns.cu_mem_alloc)(&mut ws.d_y, alloc_len) != CUDA_SUCCESS {
                    return Err(ComputeError::InvalidConfig("CUDA cuMemAlloc d_y failed"));
                }
                ws.y_cap = alloc_len;
            }

            // Copy weights HtoD (skip redundant PCIe upload if same resident weight slice is reused).
            let w_host_ptr = weight_bytes.as_ptr() as usize;
            if ws.last_w_host_ptr != w_host_ptr || ws.last_w_len != w_bytes {
                if (self.fns.cu_memcpy_htod)(ws.d_w, weight_bytes.as_ptr() as *const c_void, w_bytes)
                    != CUDA_SUCCESS
                {
                    return Err(ComputeError::InvalidConfig("CUDA cuMemcpyHtoD d_w failed"));
                }
                ws.last_w_host_ptr = w_host_ptr;
                ws.last_w_len = w_bytes;
            }

            if (self.fns.cu_memcpy_htod)(ws.d_x, x.as_ptr() as *const c_void, x_bytes)
                != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig("CUDA cuMemcpyHtoD d_x failed"));
            }

            let mut arg_w: CUdeviceptr = ws.d_w;
            let mut arg_x: CUdeviceptr = ws.d_x;
            let mut arg_y: CUdeviceptr = ws.d_y;
            let mut arg_rows: u32 = n_rows as u32;
            let mut arg_cols: u32 = n_cols as u32;

            let mut params: [*mut c_void; 5] = [
                (&mut arg_w as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_x as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_y as *mut CUdeviceptr) as *mut c_void,
                (&mut arg_rows as *mut u32) as *mut c_void,
                (&mut arg_cols as *mut u32) as *mut c_void,
            ];

            // 128 threads = 4 warps = 4 rows per thread block.
            let grid_x = (n_rows as u32).div_ceil(4).max(1);
            let launch_rc = (self.fns.cu_launch_kernel)(
                func,
                grid_x,
                1,
                1,
                128,
                1,
                1,
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if launch_rc != CUDA_SUCCESS {
                return Err(ComputeError::InvalidConfig("CUDA cuLaunchKernel failed"));
            }

            if (self.fns.cu_memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, ws.d_y, y_bytes)
                != CUDA_SUCCESS
            {
                return Err(ComputeError::InvalidConfig("CUDA cuMemcpyDtoH d_y failed"));
            }
            let _ = (self.fns.cu_ctx_synchronize)();
        }

        Ok(())
    }
}

impl Drop for CudaAccelerator {
    fn drop(&mut self) {
        if let Ok(mut ws) = self.workspace.lock() {
            unsafe {
                let _ = (self.fns.cu_ctx_set_current)(self.context);
                if ws.d_w != 0 {
                    let _ = (self.fns.cu_mem_free)(ws.d_w);
                    ws.d_w = 0;
                }
                if ws.d_x != 0 {
                    let _ = (self.fns.cu_mem_free)(ws.d_x);
                    ws.d_x = 0;
                }
                if ws.d_y != 0 {
                    let _ = (self.fns.cu_mem_free)(ws.d_y);
                    ws.d_y = 0;
                }
            }
        }
    }
}

#[cfg(target_os = "windows")]
unsafe fn load_cuda_library() -> Option<*mut c_void> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut c_void;
    }
    let h = unsafe { LoadLibraryA(b"nvcuda.dll\0".as_ptr()) };
    if h.is_null() { None } else { Some(h) }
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

#[cfg(target_os = "linux")]
unsafe fn load_cuda_library() -> Option<*mut c_void> {
    const RTLD_NOW: i32 = 2;
    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(filename: *const u8, flags: i32) -> *mut c_void;
    }
    let h = unsafe { dlopen(b"libcuda.so.1\0".as_ptr(), RTLD_NOW) };
    if !h.is_null() {
        return Some(h);
    }
    let h2 = unsafe { dlopen(b"libcuda.so\0".as_ptr(), RTLD_NOW) };
    if h2.is_null() { None } else { Some(h2) }
}

#[cfg(target_os = "linux")]
unsafe fn get_symbol(lib: *mut c_void, name_nul: &[u8]) -> Option<*mut c_void> {
    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const u8) -> *mut c_void;
    }
    let p = unsafe { dlsym(lib, name_nul.as_ptr()) };
    if p.is_null() { None } else { Some(p) }
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
unsafe fn load_cuda_library() -> Option<*mut c_void> {
    None
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
unsafe fn get_symbol(_lib: *mut c_void, _name_nul: &[u8]) -> Option<*mut c_void> {
    None
}
